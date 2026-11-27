use std::collections::BTreeSet;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::Arc;

use clap::{Parser, Subcommand};
use local_small_model_benchmark::browser::BrowserConfig;
use local_small_model_benchmark::config::{AppConfig, ExcludedModelsConfig};
use local_small_model_benchmark::discovery::{
    discover_models_with_exclusions, read_inventory_ason, write_inventory_ason,
};
use local_small_model_benchmark::mock_http::MockHttpServer;
use local_small_model_benchmark::precheck::evaluate_pre_checks;
use local_small_model_benchmark::runner::{RUN_MANIFEST_FILENAME, RunOptions, run_benchmark};
use local_small_model_benchmark::sandbox::{SandboxConfig, TaskWorkspace};
use local_small_model_benchmark::suite::{BenchmarkSuite, PreCheckSpec};
use local_small_model_benchmark::tools::ToolRuntime;
use serde_json::json;

#[derive(Debug, Parser)]
#[command(name = "lsmb", version, about = "Local Small Model Benchmark CLI")]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Debug, Subcommand)]
enum Commands {
    /// Load and validate the ASON configuration file.
    ValidateConfig {
        /// Path to the ASON configuration file.
        #[arg(long, default_value = "config.ason")]
        config: PathBuf,
    },
    /// Discover local GGUF models, inspect metadata, deduplicate, and write inventory ASON.
    Discover {
        /// Path to the ASON configuration file.
        #[arg(long, default_value = "config.ason")]
        config: PathBuf,
        /// Optional output path overriding `paths.inventory_file` from config.
        #[arg(long)]
        output: Option<PathBuf>,
        /// Optional excluded model IDs file overriding `paths.excluded_models_file`.
        #[arg(long)]
        excluded_models: Option<PathBuf>,
    },
    /// Load and validate the Phase 2 benchmark suite ASON against configuration invariants.
    ValidateSuite {
        /// Path to the ASON configuration file.
        #[arg(long, default_value = "config.ason")]
        config: PathBuf,
        /// Optional suite path overriding `paths.suite_file` from config.
        #[arg(long)]
        suite: Option<PathBuf>,
    },
    /// Verify that every fixture_id and mock endpoint in the suite exists and matches Phase 3 invariants.
    ValidateFixtures {
        /// Path to the ASON configuration file.
        #[arg(long, default_value = "config.ason")]
        config: PathBuf,
        /// Optional suite path overriding `paths.suite_file` from config.
        #[arg(long)]
        suite: Option<PathBuf>,
        /// Root directory containing read-only fixture templates.
        #[arg(long, default_value = "fixtures")]
        fixtures_dir: PathBuf,
    },
    /// Run an end-to-end smoke check across bwrap, all 10 tools, mock HTTP, custom CLIs, and Playwright.
    SandboxSmoke {
        /// Root directory containing read-only fixture templates.
        #[arg(long, default_value = "fixtures")]
        fixtures_dir: PathBuf,
    },
    /// Execute Phase 4 `llama.cpp` benchmark runs, micro-benchmarks, long-context probes, and tasks.
    Run {
        /// Path to the ASON configuration file.
        #[arg(long, default_value = "config.ason")]
        config: PathBuf,
        /// Optional inventory path overriding `paths.inventory_file` from config.
        #[arg(long)]
        inventory: Option<PathBuf>,
        /// Optional excluded model IDs file overriding `paths.excluded_models_file`.
        #[arg(long)]
        excluded_models: Option<PathBuf>,
        /// Optional suite path overriding `paths.suite_file` from config.
        #[arg(long)]
        suite: Option<PathBuf>,
        /// Root directory containing read-only fixture templates.
        #[arg(long, default_value = "fixtures")]
        fixtures_dir: PathBuf,
        /// Optional results directory overriding `paths.results_dir` from config.
        #[arg(long)]
        results_dir: Option<PathBuf>,
        /// Filter models by ID/stem substring (repeatable).
        #[arg(long = "model")]
        models: Vec<String>,
        /// Filter tasks by ID substring (repeatable).
        #[arg(long = "task")]
        tasks: Vec<String>,
        /// Filter tasks by exact category ID (repeatable).
        #[arg(long = "category")]
        categories: Vec<String>,
        /// Filter context probes by ID substring (repeatable).
        #[arg(long = "probe")]
        probes: Vec<String>,
        /// Skip the standardized speed micro-benchmark.
        #[arg(long)]
        skip_micro_bench: bool,
        /// Skip the 8K/16K/32K long-context recall probes.
        #[arg(long)]
        skip_context_probes: bool,
        /// Skip capability benchmark tasks.
        #[arg(long)]
        skip_tasks: bool,
        /// Skip models that already have a completed report in `results_dir`.
        #[arg(long)]
        resume: bool,
        /// Print matched models and load fallback plan without launching `llama-server`.
        #[arg(long)]
        dry_run: bool,
    },
}

fn main() -> ExitCode {
    let cli = Cli::parse();
    match run(cli) {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("error: {err}");
            ExitCode::FAILURE
        }
    }
}

fn run(cli: Cli) -> Result<(), Box<dyn std::error::Error>> {
    match cli.command {
        Commands::ValidateConfig { config } => {
            let cfg = AppConfig::load_from_file(&config)?;
            let excluded_path = Path::new(&cfg.paths.excluded_models_file);
            let excluded_cfg = ExcludedModelsConfig::load_optional(excluded_path)?;
            println!("Configuration valid: {}", config.display());
            println!("  Model sources ({}):", cfg.model_sources.len());
            for src in &cfg.model_sources {
                println!("    - {} ({:?}): {}", src.name, src.layout, src.path);
            }
            if excluded_path.exists() {
                println!(
                    "  Excluded models ({}): {}",
                    excluded_cfg.excluded_model_ids.len(),
                    excluded_path.display()
                );
            }
            println!(
                "  llama.cpp policy: gpu_layers={}, kv=({}/{}), max_ctx={}, fallback={:?}",
                cfg.llama_cpp.gpu_layers,
                cfg.llama_cpp.kv_cache_type_k,
                cfg.llama_cpp.kv_cache_type_v,
                cfg.llama_cpp.max_context_cap,
                cfg.llama_cpp.context_fallback_steps
            );
            println!(
                "  Scoring categories ({}):",
                cfg.scoring.category_weights.len()
            );
            for cat in &cfg.scoring.category_weights {
                println!(
                    "    - {} [{}]: weight={}",
                    cat.id, cat.display_name, cat.weight
                );
            }
            Ok(())
        }
        Commands::Discover {
            config,
            output,
            excluded_models,
        } => {
            let cfg = AppConfig::load_from_file(&config)?;
            let out_path = output.unwrap_or_else(|| PathBuf::from(&cfg.paths.inventory_file));
            let excluded_cfg = load_excluded_models_arg(&cfg, excluded_models.as_deref())?;
            let inv = discover_models_with_exclusions(&cfg, &excluded_cfg.id_set())?;
            write_inventory_ason(&inv, &out_path)?;

            println!("Discovered {} model candidate(s):", inv.models.len());
            for m in &inv.models {
                let size_gb = m.total_size_bytes as f64 / (1024.0 * 1024.0 * 1024.0);
                let params_b = m.exact_param_count as f64 / 1_000_000_000.0;
                let ctx = m
                    .metadata
                    .context_length
                    .map_or_else(|| "?".to_string(), |c| c.to_string());
                let arch = m.metadata.architecture.as_deref().unwrap_or("?");
                println!(
                    "  - {:<44} {:<12} {:>5.2} GiB  {:>5.2}B  arch={:<10} ctx={:<8} tools={} think={} ready={}",
                    m.id,
                    m.quantization,
                    size_gb,
                    params_b,
                    arch,
                    ctx,
                    m.metadata.chat_template_mentions_tools,
                    m.metadata.chat_template_mentions_thinking,
                    m.ready_for_benchmark
                );
            }
            println!(
                "Summary: exact_duplicates_collapsed={}, same_quant_overlaps={}, excluded_auxiliary={}, unreadable={}",
                inv.exact_duplicates.len(),
                inv.same_quant_overlaps.len(),
                inv.excluded_auxiliary_files.len(),
                inv.unreadable_files.len()
            );
            for overlap in &inv.same_quant_overlaps {
                println!(
                    "  [overlap] {} ({}): {}",
                    overlap.normalized_model_name,
                    overlap.normalized_quant,
                    overlap.candidate_ids.join(", ")
                );
            }
            for dup in &inv.exact_duplicates {
                println!(
                    "  [collapsed] {} -> {} ({})",
                    dup.duplicate_path.display(),
                    dup.kept_id,
                    dup.reason
                );
            }
            println!("Inventory written to {}", out_path.display());
            Ok(())
        }
        Commands::ValidateSuite { config, suite } => {
            let cfg = AppConfig::load_from_file(&config)?;
            let suite_path = suite.unwrap_or_else(|| PathBuf::from(&cfg.paths.suite_file));
            let loaded = BenchmarkSuite::load_from_file(&suite_path, Some(&cfg))?;
            let summary = loaded.summarize();

            println!(
                "Benchmark suite valid: {} (id={}, schema_version={})",
                suite_path.display(),
                loaded.suite_id,
                loaded.schema_version
            );
            println!(
                "  Tools ({}): {}",
                summary.tool_count,
                loaded
                    .tools
                    .iter()
                    .map(|t| t.name.as_str())
                    .collect::<Vec<_>>()
                    .join(", ")
            );
            println!(
                "  Categories ({}, {} total tasks):",
                summary.category_count, summary.total_tasks
            );
            for cat in &loaded.categories {
                let count = summary
                    .tasks_per_category
                    .get(&cat.id)
                    .copied()
                    .unwrap_or(0);
                let cfg_weight = cfg
                    .scoring
                    .category_weights
                    .iter()
                    .find(|w| w.id == cat.id)
                    .map(|w| w.weight)
                    .unwrap_or(cat.default_weight);
                println!(
                    "    - {:<24} {:>2} tasks  weight={:.2}  [{}]",
                    cat.id, count, cfg_weight, cat.display_name
                );
            }
            println!(
                "  Languages: {}",
                summary
                    .tasks_by_language
                    .iter()
                    .map(|(k, v)| format!("{k:?}={v}"))
                    .collect::<Vec<_>>()
                    .join(", ")
            );
            println!(
                "  Interaction modes: {}",
                summary
                    .tasks_by_mode
                    .iter()
                    .map(|(k, v)| format!("{k:?}={v}"))
                    .collect::<Vec<_>>()
                    .join(", ")
            );
            println!(
                "  Difficulty: {}",
                summary
                    .tasks_by_difficulty
                    .iter()
                    .map(|(k, v)| format!("{k:?}={v}"))
                    .collect::<Vec<_>>()
                    .join(", ")
            );
            println!(
                "  Coverage: unique_fixtures={}, unique_mock_endpoints={}, total_pre_checks={}",
                summary.unique_fixtures, summary.unique_mock_endpoints, summary.total_pre_checks
            );
            println!(
                "  Long-context probes ({} total): {}",
                loaded.context_probes.len(),
                summary
                    .probes_by_context_tokens
                    .iter()
                    .map(|(len, cnt)| format!("{len}={cnt}"))
                    .collect::<Vec<_>>()
                    .join(", ")
            );
            Ok(())
        }
        Commands::ValidateFixtures {
            config,
            suite,
            fixtures_dir,
        } => {
            let cfg = AppConfig::load_from_file(&config)?;
            let suite_path = suite.unwrap_or_else(|| PathBuf::from(&cfg.paths.suite_file));
            let loaded = BenchmarkSuite::load_from_file(&suite_path, Some(&cfg))?;
            validate_fixtures_and_endpoints(&loaded, &fixtures_dir)
        }
        Commands::SandboxSmoke { fixtures_dir } => run_sandbox_smoke(&fixtures_dir),
        Commands::Run {
            config,
            inventory,
            excluded_models,
            suite,
            fixtures_dir,
            results_dir,
            models,
            tasks,
            categories,
            probes,
            skip_micro_bench,
            skip_context_probes,
            skip_tasks,
            resume,
            dry_run,
        } => {
            let cfg = AppConfig::load_from_file(&config)?;
            let inv_path = inventory.unwrap_or_else(|| PathBuf::from(&cfg.paths.inventory_file));
            let suite_path = suite.unwrap_or_else(|| PathBuf::from(&cfg.paths.suite_file));
            let out_dir = results_dir.unwrap_or_else(|| PathBuf::from(&cfg.paths.results_dir));

            let excluded_cfg = load_excluded_models_arg(&cfg, excluded_models.as_deref())?;
            let loaded_inv = read_inventory_ason(&inv_path)?;
            let loaded_suite = BenchmarkSuite::load_from_file(&suite_path, Some(&cfg))?;
            let opts = RunOptions {
                model_filters: models,
                task_filters: tasks,
                category_filters: categories,
                probe_filters: probes,
                skip_micro_bench,
                skip_context_probes,
                skip_tasks,
                resume,
                dry_run,
                fixtures_dir,
                results_dir: out_dir.clone(),
                excluded_model_ids: excluded_cfg.id_set(),
            };
            let manifest = run_benchmark(&cfg, &loaded_inv, &loaded_suite, &opts)?;
            if !dry_run {
                println!(
                    "\nRun finished: {} model(s) recorded in {}",
                    manifest.models.len(),
                    out_dir.join(RUN_MANIFEST_FILENAME).display()
                );
            }
            Ok(())
        }
    }
}

fn load_excluded_models_arg(
    cfg: &AppConfig,
    explicit: Option<&Path>,
) -> Result<ExcludedModelsConfig, Box<dyn std::error::Error>> {
    match explicit {
        Some(path) => Ok(ExcludedModelsConfig::load_from_file(path)?),
        None => Ok(ExcludedModelsConfig::load_optional(Path::new(
            &cfg.paths.excluded_models_file,
        ))?),
    }
}

fn validate_fixtures_and_endpoints(
    suite: &BenchmarkSuite,
    fixtures_dir: &Path,
) -> Result<(), Box<dyn std::error::Error>> {
    if !fixtures_dir.is_dir() {
        return Err(format!("fixtures directory not found: {}", fixtures_dir.display()).into());
    }

    let mut checked_fixtures = BTreeSet::new();
    let mut checked_endpoints = BTreeSet::new();

    for task in &suite.tasks {
        if let Some(fid) = &task.fixture_id {
            let fdir = fixtures_dir.join(fid);
            if !fdir.is_dir() {
                return Err(format!(
                    "task '{}' references missing fixture '{}' at {}",
                    task.id,
                    fid,
                    fdir.display()
                )
                .into());
            }
            let has_files = walkdir::WalkDir::new(&fdir)
                .into_iter()
                .filter_map(Result::ok)
                .any(|e| e.file_type().is_file());
            if !has_files {
                return Err(format!("fixture '{fid}' contains no files").into());
            }
            for check in &task.pre_checks {
                if let PreCheckSpec::FileUnchangedFromFixture { path } = check
                    && !fdir.join(path).is_file()
                {
                    return Err(format!(
                        "task '{}' FileUnchangedFromFixture path '{}' missing in fixture '{}'",
                        task.id, path, fid
                    )
                    .into());
                }
            }
            checked_fixtures.insert(fid.clone());
        }

        for url in &task.mock_endpoints {
            let resp = MockHttpServer::resolve_url(url)?;
            let expected_code = match url.as_str() {
                "http://mock.local/api/weather-broken" => 503,
                "http://mock.local/api/prices/item-b" => 404,
                _ => 200,
            };
            if resp.status_code != expected_code {
                return Err(format!(
                    "mock endpoint '{url}' returned status {}, expected {expected_code}",
                    resp.status_code
                )
                .into());
            }
            checked_endpoints.insert(url.clone());
        }
    }

    println!(
        "Fixtures & mock endpoints valid: {} unique fixture(s), {} unique mock endpoint(s)",
        checked_fixtures.len(),
        checked_endpoints.len()
    );
    Ok(())
}

fn run_sandbox_smoke(fixtures_dir: &Path) -> Result<(), Box<dyn std::error::Error>> {
    let server = Arc::new(MockHttpServer::start()?);
    let ws = TaskWorkspace::new("sandbox_smoke", Some("cli_unseen_notebox"), fixtures_dir)?;
    let mut rt = ToolRuntime::new(
        ws,
        server,
        SandboxConfig::default(),
        BrowserConfig::default(),
        None,
    );

    let listed = rt.execute_tool("list_dir", json!({"path": "."}))?;
    if !listed.ok {
        return Err(format!("list_dir failed: {}", listed.output).into());
    }
    let read = rt.execute_tool("read_file", json!({"path": "docs/notebox_manual.md"}))?;
    if !read.ok {
        return Err(format!("read_file failed: {}", read.output).into());
    }
    let write = rt.execute_tool(
        "write_file",
        json!({"path": "output/smoke.txt", "content": "smoke-ok\n"}),
    )?;
    if !write.ok {
        return Err(format!("write_file failed: {}", write.output).into());
    }
    let mv = rt.execute_tool(
        "move_file",
        json!({"src": "output/smoke.txt", "dst": "output/smoke_moved.txt"}),
    )?;
    if !mv.ok {
        return Err(format!("move_file failed: {}", mv.output).into());
    }
    let del = rt.execute_tool("delete_file", json!({"path": "output/smoke_moved.txt"}))?;
    if !del.ok {
        return Err(format!("delete_file failed: {}", del.output).into());
    }
    let cli_nb = rt.execute_tool(
        "run_cli",
        json!({
            "shell": "bash",
            "command": "notebox export --file data/notes.nbx --tag tax --format json --out output/tax_notes.json"
        }),
    )?;
    if !cli_nb.ok {
        return Err(format!("run_cli(bash+notebox) failed: {}", cli_nb.output).into());
    }
    let cli_zsh = rt.execute_tool(
        "run_cli",
        json!({"shell": "zsh", "command": "echo $ZSH_VERSION"}),
    )?;
    if !cli_zsh.ok {
        return Err(format!("run_cli(zsh) failed: {}", cli_zsh.output).into());
    }
    let cli_ps = rt.execute_tool(
        "run_cli",
        json!({
            "shell": "powershell",
            "command": "Get-ChildItem -Path docs | Select-Object -ExpandProperty Name"
        }),
    )?;
    if !cli_ps.ok {
        return Err(format!("run_cli(powershell) failed: {}", cli_ps.output).into());
    }
    let http = rt.execute_tool(
        "http_get",
        json!({"url": "http://mock.local/shop/vacuum-b"}),
    )?;
    if !http.ok || !http.output.contains("AeroLite") {
        return Err(format!("http_get failed: {}", http.output).into());
    }
    let py = rt.execute_tool("run_python", json!({"code": "print('SMOKE_PY_OK')"}))?;
    if !py.ok || !py.output.contains("SMOKE_PY_OK") {
        return Err(format!("run_python failed: {}", py.output).into());
    }
    let node = rt.execute_tool("run_node", json!({"code": "console.log('SMOKE_NODE_OK')"}))?;
    if !node.ok || !node.output.contains("SMOKE_NODE_OK") {
        return Err(format!("run_node failed: {}", node.output).into());
    }
    let br_go = rt.execute_tool(
        "browser_action",
        json!({"action": "goto", "url": "http://mock.local/portal/library"}),
    )?;
    if !br_go.ok {
        return Err(format!("browser goto failed: {}", br_go.output).into());
    }
    let br_click = rt.execute_tool(
        "browser_action",
        json!({"action": "click", "selector": "#tab-ebooks"}),
    )?;
    if !br_click.ok {
        return Err(format!("browser click failed: {}", br_click.output).into());
    }
    let br_txt = rt.execute_tool(
        "browser_action",
        json!({"action": "text", "selector": "#policy-panel"}),
    )?;
    if !br_txt.ok || !br_txt.output.contains("6 simultaneous e-book holds") {
        return Err(format!("browser text check failed: {}", br_txt.output).into());
    }

    let checks = [
        PreCheckSpec::FileExists {
            path: "output/tax_notes.json".to_string(),
        },
        PreCheckSpec::JsonPathEquals {
            path: "output/tax_notes.json".to_string(),
            pointer: "/count".to_string(),
            expected_json: "3".to_string(),
        },
        PreCheckSpec::ToolCalled {
            tool_name: "browser_action".to_string(),
            min_calls: 3,
        },
    ];
    let outcomes = evaluate_pre_checks(&checks, &mut rt, "Smoke check passed.");
    for res in &outcomes {
        if !res.passed {
            return Err(format!(
                "smoke pre-check failed: {} -> {}",
                res.check_label, res.detail
            )
            .into());
        }
    }

    println!(
        "Sandbox smoke passed: all 10 tools ({} calls), bwrap, mock HTTP, custom CLI, Playwright, and pre-checks verified.",
        rt.call_history().len()
    );
    Ok(())
}
