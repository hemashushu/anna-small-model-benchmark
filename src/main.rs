use std::collections::BTreeSet;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::Arc;

use clap::{Parser, Subcommand};
use local_desk_bench::browser::BrowserConfig;
use local_desk_bench::config::{
    AppConfig, ExcludedModelsConfig, VramSkippedModelsFile, load_all_excluded_model_ids,
};
use local_desk_bench::discovery::{
    discover_models_with_exclusions, read_inventory_ason, write_inventory_ason,
};
use local_desk_bench::export::{build_leaderboard_export, write_leaderboard_json};
use local_desk_bench::grading::{
    ApplyGradesOptions, BLIND_MAPPING_FILENAME, DEFAULT_PACKETS_DIR, ExportGradingPacketsOptions,
    GradingStatusSummary, apply_grade_items, compute_grading_status, export_grading_packets,
    read_blind_mapping_ason, read_grade_batch_files,
};
use local_desk_bench::mock_http::MockHttpServer;
use local_desk_bench::precheck::evaluate_pre_checks;
use local_desk_bench::runner::{
    RUN_MANIFEST_FILENAME, RunOptions, read_model_report_ason, read_run_manifest_ason,
    run_benchmark,
};
use local_desk_bench::sandbox::{SandboxConfig, TaskWorkspace};
use local_desk_bench::scoring::{
    GradeSource, InitScoresOptions, ScoreTable, init_score_table, read_score_table_ason,
    refresh_score_table, resolve_model_index, set_task_score, write_score_table_ason,
};
use local_desk_bench::suite::{BenchmarkSuite, PreCheckSpec};
use local_desk_bench::tools::ToolRuntime;
use serde_json::json;

#[derive(Debug, Parser)]
#[command(name = "ldb", version, about = "LocalDesk Bench CLI")]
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
        /// Skip the optional speculative decoding (MTP/draft) speed comparison.
        #[arg(long)]
        skip_speculative_bench: bool,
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
        /// Override `runtime.max_parallel_tasks` (1 = strict serial execution).
        #[arg(long)]
        max_parallel_tasks: Option<u32>,
    },
    /// Initialize or merge the Phase 5 grading score table (`data/scores.ason`) from Phase 4 outputs.
    InitScores {
        /// Path to the ASON configuration file.
        #[arg(long, default_value = "config.ason")]
        config: PathBuf,
        /// Optional suite path overriding `paths.suite_file` from config.
        #[arg(long)]
        suite: Option<PathBuf>,
        /// Optional results directory overriding `paths.results_dir` from config.
        #[arg(long)]
        results_dir: Option<PathBuf>,
        /// Optional output path overriding `paths.scores_file` from config.
        #[arg(long)]
        output: Option<PathBuf>,
        /// Seed ungraded tasks with deterministic baseline scores from automated pre-checks.
        #[arg(long)]
        seed_from_prechecks: bool,
        /// Recompute existing `PreCheckBaseline` scores (never overwrites `Manual`/`RubricReviewed`).
        #[arg(long)]
        overwrite_baseline: bool,
    },
    /// Recalculate weighted totals and category breakdowns from `data/scores.ason` using config weights.
    RefreshScores {
        /// Path to the ASON configuration file.
        #[arg(long, default_value = "config.ason")]
        config: PathBuf,
        /// Optional score table path overriding `paths.scores_file` from config.
        #[arg(long)]
        scores: Option<PathBuf>,
        /// Optional suite path overriding `paths.suite_file` from config.
        #[arg(long)]
        suite: Option<PathBuf>,
        /// Print per-category mean score breakdowns for every model.
        #[arg(long)]
        print_categories: bool,
    },
    /// Assign or update a 0-5 grade for a single `(model, task)` and refresh weighted totals.
    SetScore {
        /// Path to the ASON configuration file.
        #[arg(long, default_value = "config.ason")]
        config: PathBuf,
        /// Optional score table path overriding `paths.scores_file` from config.
        #[arg(long)]
        scores: Option<PathBuf>,
        /// Exact model ID or unique case-insensitive substring.
        #[arg(long)]
        model: String,
        /// Exact task ID (e.g., `mt_05_scoped_delete_confirmation_loop`).
        #[arg(long)]
        task: String,
        /// Assigned score in `0.0..=max_score_per_task`.
        #[arg(long)]
        score: f64,
        /// Optional reviewer notes saved on the task entry.
        #[arg(long)]
        notes: Option<String>,
    },
    /// Inspect one task's prompt, 0-5 rubric, raw model response, tool trace, pre-checks, and score.
    InspectTask {
        /// Path to the ASON configuration file.
        #[arg(long, default_value = "config.ason")]
        config: PathBuf,
        /// Optional suite path overriding `paths.suite_file` from config.
        #[arg(long)]
        suite: Option<PathBuf>,
        /// Optional results directory overriding `paths.results_dir` from config.
        #[arg(long)]
        results_dir: Option<PathBuf>,
        /// Optional score table path overriding `paths.scores_file` from config.
        #[arg(long)]
        scores: Option<PathBuf>,
        /// Exact model ID or unique case-insensitive substring.
        #[arg(long)]
        model: String,
        /// Exact task ID to inspect.
        #[arg(long)]
        task: String,
    },
    /// Export compact per-task ASON grading packets (blind anonymized by default).
    ExportGradingPackets {
        /// Path to the ASON configuration file.
        #[arg(long, default_value = "config.ason")]
        config: PathBuf,
        /// Optional suite path overriding `paths.suite_file` from config.
        #[arg(long)]
        suite: Option<PathBuf>,
        /// Optional results directory overriding `paths.results_dir` from config.
        #[arg(long)]
        results_dir: Option<PathBuf>,
        /// Optional score table path overriding `paths.scores_file` from config.
        #[arg(long)]
        scores: Option<PathBuf>,
        /// Directory where `<task_id>.ason`, `index.ason`, and `mapping.ason` are written.
        #[arg(long, default_value = DEFAULT_PACKETS_DIR)]
        output_dir: PathBuf,
        /// Restrict export to exact category IDs (repeatable).
        #[arg(long = "category")]
        categories: Vec<String>,
        /// Restrict export to tasks matching exact ID or substring (repeatable).
        #[arg(long = "task")]
        tasks: Vec<String>,
        /// Disable candidate anonymization and shuffling (use real `model_id` labels).
        #[arg(long)]
        no_blind: bool,
        /// Include entries already graded as `Manual` or `RubricReviewed`.
        #[arg(long)]
        include_reviewed: bool,
    },
    /// Validate and apply batch ASON grade files into `data/scores.ason` and refresh rankings.
    ApplyGrades {
        /// Path to the ASON configuration file.
        #[arg(long, default_value = "config.ason")]
        config: PathBuf,
        /// Optional score table path overriding `paths.scores_file` from config.
        #[arg(long)]
        scores: Option<PathBuf>,
        /// Optional suite path overriding `paths.suite_file` from config.
        #[arg(long)]
        suite: Option<PathBuf>,
        /// Optional un-blinding mapping path (defaults to `data/grading_packets/mapping.ason` if present).
        #[arg(long)]
        mapping: Option<PathBuf>,
        /// Batch grade ASON file or directory containing `.ason` batch files (repeatable).
        #[arg(long = "input", required = true)]
        inputs: Vec<PathBuf>,
        /// Allow overwriting entries previously marked `GradeSource::Manual`.
        #[arg(long)]
        overwrite_manual: bool,
    },
    /// Display rubric review completion status across `data/scores.ason`.
    GradingStatus {
        /// Path to the ASON configuration file.
        #[arg(long, default_value = "config.ason")]
        config: PathBuf,
        /// Optional score table path overriding `paths.scores_file` from config.
        #[arg(long)]
        scores: Option<PathBuf>,
        /// Print every remaining pending task ID regardless of count.
        #[arg(long)]
        verbose: bool,
    },
    /// Merge `data/scores.ason` with Phase 4 telemetry and export `docs/data/leaderboard.json`.
    ExportLeaderboard {
        /// Path to the ASON configuration file.
        #[arg(long, default_value = "config.ason")]
        config: PathBuf,
        /// Optional suite path overriding `paths.suite_file` from config.
        #[arg(long)]
        suite: Option<PathBuf>,
        /// Optional results directory overriding `paths.results_dir` from config.
        #[arg(long)]
        results_dir: Option<PathBuf>,
        /// Optional score table path overriding `paths.scores_file` from config.
        #[arg(long)]
        scores: Option<PathBuf>,
        /// Optional JSON output path overriding `paths.leaderboard_data_file` from config.
        #[arg(long)]
        output: Option<PathBuf>,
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
            let skipped_path = Path::new(&cfg.paths.vram_skipped_models_file);
            let skipped_cfg = VramSkippedModelsFile::load_optional(skipped_path)?;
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
            if skipped_path.exists() {
                println!(
                    "  VRAM-skipped models ({}): {}",
                    skipped_cfg.skipped_models.len(),
                    skipped_path.display()
                );
            }
            println!(
                "  llama.cpp policy: gpu_layers={}, kv=({}/{} -> {}/{}), max_ctx={}, fallback={:?}, partial_offload={}, vram_reserve={:.2} GiB, text_only={}, spec_bench={}",
                cfg.llama_cpp.gpu_layers,
                cfg.llama_cpp.kv_cache_type_k,
                cfg.llama_cpp.kv_cache_type_v,
                cfg.llama_cpp.kv_cache_fallback_type_k,
                cfg.llama_cpp.kv_cache_fallback_type_v,
                cfg.llama_cpp.max_context_cap,
                cfg.llama_cpp.context_fallback_steps,
                cfg.llama_cpp.allow_partial_offload_fallback,
                cfg.llama_cpp.vram_reserve_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
                cfg.llama_cpp.disable_multimodal,
                cfg.llama_cpp.enable_speculative_benchmark
            );
            println!(
                "  Reasoning policy: thinking_default={}, effort_target={}, budget_tokens={}",
                cfg.runtime.enable_thinking_by_default,
                cfg.runtime
                    .default_reasoning_effort
                    .as_deref()
                    .unwrap_or("template-default"),
                cfg.runtime
                    .reasoning_budget_tokens
                    .map_or_else(|| "unrestricted".to_string(), |b| b.to_string())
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
                let effort_summary = if m.capabilities.supports_reasoning_effort {
                    let def = m
                        .capabilities
                        .default_reasoning_effort
                        .as_deref()
                        .unwrap_or("?");
                    let lvls = if m.capabilities.reasoning_effort_levels.is_empty() {
                        "?".to_string()
                    } else {
                        m.capabilities.reasoning_effort_levels.join(",")
                    };
                    format!("{def}[{lvls}]")
                } else {
                    "-".to_string()
                };
                println!(
                    "  - {:<44} {:<12} {:>5.2} GiB  {:>5.2}B  arch={:<10} ctx={:<8} tools={} think={} effort={} ready={}",
                    m.id,
                    m.quantization,
                    size_gb,
                    params_b,
                    arch,
                    ctx,
                    m.metadata.chat_template_mentions_tools,
                    m.capabilities.supports_reasoning,
                    effort_summary,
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
            skip_speculative_bench,
            skip_context_probes,
            skip_tasks,
            resume,
            dry_run,
            max_parallel_tasks,
        } => {
            let mut cfg = AppConfig::load_from_file(&config)?;
            if let Some(n) = max_parallel_tasks {
                if n == 0 {
                    return Err("--max-parallel-tasks must be >= 1".into());
                }
                cfg.runtime.max_parallel_tasks = n;
            }
            let inv_path = inventory.unwrap_or_else(|| PathBuf::from(&cfg.paths.inventory_file));
            let suite_path = suite.unwrap_or_else(|| PathBuf::from(&cfg.paths.suite_file));
            let out_dir = results_dir.unwrap_or_else(|| PathBuf::from(&cfg.paths.results_dir));
            let vram_skipped_path = PathBuf::from(&cfg.paths.vram_skipped_models_file);

            let excluded_cfg = load_excluded_models_arg(&cfg, excluded_models.as_deref())?;
            let loaded_inv = read_inventory_ason(&inv_path)?;
            let loaded_suite = BenchmarkSuite::load_from_file(&suite_path, Some(&cfg))?;
            let opts = RunOptions {
                model_filters: models,
                task_filters: tasks,
                category_filters: categories,
                probe_filters: probes,
                skip_micro_bench,
                skip_speculative_bench,
                skip_context_probes,
                skip_tasks,
                resume,
                dry_run,
                fixtures_dir,
                results_dir: out_dir.clone(),
                vram_skipped_models_path: vram_skipped_path.clone(),
                excluded_model_ids: excluded_cfg.id_set(),
            };
            let manifest = run_benchmark(&cfg, &loaded_inv, &loaded_suite, &opts)?;
            if !dry_run {
                let skipped_cnt = VramSkippedModelsFile::load_optional(&vram_skipped_path)
                    .map(|f| f.skipped_models.len())
                    .unwrap_or(0);
                println!(
                    "\nRun finished: {} model(s) recorded in {} (vram_skipped={})",
                    manifest.models.len(),
                    out_dir.join(RUN_MANIFEST_FILENAME).display(),
                    skipped_cnt
                );
            }
            Ok(())
        }
        Commands::InitScores {
            config,
            suite,
            results_dir,
            output,
            seed_from_prechecks,
            overwrite_baseline,
        } => {
            let cfg = AppConfig::load_from_file(&config)?;
            let suite_path = suite.unwrap_or_else(|| PathBuf::from(&cfg.paths.suite_file));
            let res_dir = results_dir.unwrap_or_else(|| PathBuf::from(&cfg.paths.results_dir));
            let out_path = output.unwrap_or_else(|| PathBuf::from(&cfg.paths.scores_file));

            let loaded_suite = BenchmarkSuite::load_from_file(&suite_path, Some(&cfg))?;
            let existing = if out_path.is_file() {
                Some(read_score_table_ason(&out_path)?)
            } else {
                None
            };
            let opts = InitScoresOptions {
                seed_from_prechecks,
                overwrite_baseline,
            };
            let table = init_score_table(&cfg, &loaded_suite, &res_dir, existing.as_ref(), &opts)?;
            write_score_table_ason(&table, &out_path)?;

            println!("Score table written to {}", out_path.display());
            print_score_table(&table, false);
            Ok(())
        }
        Commands::RefreshScores {
            config,
            scores,
            suite,
            print_categories,
        } => {
            let cfg = AppConfig::load_from_file(&config)?;
            let scores_path = scores.unwrap_or_else(|| PathBuf::from(&cfg.paths.scores_file));
            let suite_path = suite.unwrap_or_else(|| PathBuf::from(&cfg.paths.suite_file));
            let loaded_suite = if suite_path.is_file() {
                Some(BenchmarkSuite::load_from_file(&suite_path, Some(&cfg))?)
            } else {
                None
            };

            let mut table = read_score_table_ason(&scores_path)?;
            refresh_score_table(&mut table, &cfg, loaded_suite.as_ref())?;
            write_score_table_ason(&table, &scores_path)?;

            println!("Refreshed score table: {}", scores_path.display());
            print_score_table(&table, print_categories);
            Ok(())
        }
        Commands::SetScore {
            config,
            scores,
            model,
            task,
            score,
            notes,
        } => {
            let cfg = AppConfig::load_from_file(&config)?;
            let scores_path = scores.unwrap_or_else(|| PathBuf::from(&cfg.paths.scores_file));
            let mut table = read_score_table_ason(&scores_path)?;
            let matched_id = set_task_score(
                &mut table,
                &model,
                &task,
                score,
                GradeSource::Manual,
                notes,
                &cfg,
            )?;
            write_score_table_ason(&table, &scores_path)?;

            if let Some(rec) = table.models.iter().find(|m| m.model_id == matched_id) {
                println!(
                    "Updated {matched_id} [{task}] -> score={score:.2} (Manual). Model total: {:.2}/{:.2} ({:.1}%, avg={:.2}/5, graded={}/{})",
                    rec.weighted_total_score,
                    rec.max_weighted_score,
                    rec.weighted_pct,
                    rec.weighted_average_score,
                    rec.graded_tasks,
                    rec.total_tasks
                );
            }
            Ok(())
        }
        Commands::InspectTask {
            config,
            suite,
            results_dir,
            scores,
            model,
            task,
        } => run_inspect_task(
            &config,
            suite.as_deref(),
            results_dir.as_deref(),
            scores.as_deref(),
            &model,
            &task,
        ),
        Commands::ExportGradingPackets {
            config,
            suite,
            results_dir,
            scores,
            output_dir,
            categories,
            tasks,
            no_blind,
            include_reviewed,
        } => {
            let cfg = AppConfig::load_from_file(&config)?;
            let suite_path = suite.unwrap_or_else(|| PathBuf::from(&cfg.paths.suite_file));
            let res_dir = results_dir.unwrap_or_else(|| PathBuf::from(&cfg.paths.results_dir));
            let scores_path = scores.unwrap_or_else(|| PathBuf::from(&cfg.paths.scores_file));

            let loaded_suite = BenchmarkSuite::load_from_file(&suite_path, Some(&cfg))?;
            let existing_scores = if scores_path.is_file() {
                Some(read_score_table_ason(&scores_path)?)
            } else {
                None
            };
            let excluded_model_ids = load_all_excluded_model_ids(&cfg, None, None)?;
            let opts = ExportGradingPacketsOptions {
                blind: !no_blind,
                include_reviewed,
                category_filters: categories,
                task_filters: tasks,
                excluded_model_ids,
                output_dir,
            };
            let report =
                export_grading_packets(&loaded_suite, &res_dir, existing_scores.as_ref(), &opts)?;
            println!(
                "Exported {} grading packet(s) covering {} pending (task, candidate) evaluation(s) [blind={}]:",
                report.index.total_tasks_exported,
                report.index.total_candidates_exported,
                report.index.blind
            );
            println!("  Index  : {}", report.index_path.display());
            println!("  Mapping: {}", report.mapping_path.display());
            if report.index.total_tasks_exported == 0 {
                println!("  All matched tasks are already Manual or RubricReviewed.");
            } else if report.index.blind {
                println!(
                    "  IMPORTANT: Do NOT read {} during blind grading; evaluate only {} and <task_id>.ason.",
                    report.mapping_path.display(),
                    report.index_path.display()
                );
            }
            Ok(())
        }
        Commands::ApplyGrades {
            config,
            scores,
            suite,
            mapping,
            inputs,
            overwrite_manual,
        } => {
            let cfg = AppConfig::load_from_file(&config)?;
            let scores_path = scores.unwrap_or_else(|| PathBuf::from(&cfg.paths.scores_file));
            let suite_path = suite.unwrap_or_else(|| PathBuf::from(&cfg.paths.suite_file));
            let loaded_suite = if suite_path.is_file() {
                Some(BenchmarkSuite::load_from_file(&suite_path, Some(&cfg))?)
            } else {
                None
            };
            let mapping_path = match mapping {
                Some(p) => {
                    if !p.is_file() {
                        return Err(format!("mapping file not found: {}", p.display()).into());
                    }
                    Some(p)
                }
                None => {
                    let default_map = Path::new(DEFAULT_PACKETS_DIR).join(BLIND_MAPPING_FILENAME);
                    default_map.is_file().then_some(default_map)
                }
            };
            let loaded_mapping = mapping_path
                .as_deref()
                .map(read_blind_mapping_ason)
                .transpose()?;

            let items = read_grade_batch_files(&inputs)?;
            let mut table = read_score_table_ason(&scores_path)?;
            let opts = ApplyGradesOptions { overwrite_manual };
            let summary = apply_grade_items(
                &mut table,
                &items,
                loaded_mapping.as_ref(),
                &cfg,
                loaded_suite.as_ref(),
                &opts,
            )?;
            write_score_table_ason(&table, &scores_path)?;

            let reviewed = summary.status.rubric_reviewed + summary.status.manual;
            let pct = if summary.status.total_entries > 0 {
                (reviewed as f64 / summary.status.total_entries as f64) * 100.0
            } else {
                0.0
            };
            println!(
                "Applied {} grade(s) (skipped_manual={}) to {}",
                summary.applied,
                summary.skipped_manual,
                scores_path.display()
            );
            println!(
                "Progress: {}/{} reviewed ({:.1}%) — RubricReviewed={}, Manual={}, PreCheckBaseline={}, Ungraded={}, Pending tasks={}",
                reviewed,
                summary.status.total_entries,
                pct,
                summary.status.rubric_reviewed,
                summary.status.manual,
                summary.status.precheck_baseline,
                summary.status.ungraded,
                summary.status.pending_tasks.len()
            );
            println!("Top 5 models:");
            for (idx, m) in table.models.iter().take(5).enumerate() {
                println!(
                    "  {:>2}. {:<44} {:.2}/{:.2} ({:.1}%)",
                    idx + 1,
                    m.model_id,
                    m.weighted_total_score,
                    m.max_weighted_score,
                    m.weighted_pct
                );
            }
            Ok(())
        }
        Commands::GradingStatus {
            config,
            scores,
            verbose,
        } => {
            let cfg = AppConfig::load_from_file(&config)?;
            let scores_path = scores.unwrap_or_else(|| PathBuf::from(&cfg.paths.scores_file));
            let table = read_score_table_ason(&scores_path)?;
            let status = compute_grading_status(&table);
            print_grading_status(&scores_path, &status, verbose);
            Ok(())
        }
        Commands::ExportLeaderboard {
            config,
            suite,
            results_dir,
            scores,
            output,
        } => {
            let cfg = AppConfig::load_from_file(&config)?;
            let suite_path = suite.unwrap_or_else(|| PathBuf::from(&cfg.paths.suite_file));
            let res_dir = results_dir.unwrap_or_else(|| PathBuf::from(&cfg.paths.results_dir));
            let scores_path = scores.unwrap_or_else(|| PathBuf::from(&cfg.paths.scores_file));
            let out_path =
                output.unwrap_or_else(|| PathBuf::from(&cfg.paths.leaderboard_data_file));

            let loaded_suite = BenchmarkSuite::load_from_file(&suite_path, Some(&cfg))?;
            let table = read_score_table_ason(&scores_path)?;
            let export = build_leaderboard_export(&cfg, &loaded_suite, &table, &res_dir)?;
            write_leaderboard_json(&export, &out_path)?;

            let size_kb = std::fs::metadata(&out_path)
                .map(|m| m.len() as f64 / 1024.0)
                .unwrap_or(0.0);
            println!(
                "Exported {} ({} models, {} categories, {:.1} KiB) -> {}",
                export.benchmark_name,
                export.models.len(),
                export.categories.len(),
                size_kb,
                out_path.display()
            );
            println!(
                "  Grading coverage: rubric_reviewed={}, manual={}, precheck_baseline={}, ungraded={}",
                export.grading_summary.rubric_reviewed,
                export.grading_summary.manual,
                export.grading_summary.precheck_baseline,
                export.grading_summary.ungraded
            );
            if let Some(top) = export.models.first() {
                println!(
                    "  #1: {} ({:.2}/{:.2}, {:.1}%)",
                    top.model_id,
                    top.weighted_total_score,
                    top.max_weighted_score,
                    top.weighted_pct
                );
            }
            Ok(())
        }
    }
}

fn print_grading_status(scores_path: &Path, status: &GradingStatusSummary, verbose: bool) {
    let reviewed = status.rubric_reviewed + status.manual;
    let pct = if status.total_entries > 0 {
        (reviewed as f64 / status.total_entries as f64) * 100.0
    } else {
        0.0
    };
    println!(
        "Grading Status ({}, {} models, {} tasks, {} entries):",
        scores_path.display(),
        status.total_models,
        status.total_tasks,
        status.total_entries
    );
    println!(
        "  Reviewed: {}/{} ({:.1}%) [RubricReviewed={}, Manual={}]",
        reviewed, status.total_entries, pct, status.rubric_reviewed, status.manual
    );
    println!(
        "  Pending : {} [PreCheckBaseline={}, Ungraded={}] across {} task(s) (completed tasks: {}/{})",
        status.pending_entries,
        status.precheck_baseline,
        status.ungraded,
        status.pending_tasks.len(),
        status.completed_tasks,
        status.total_tasks
    );
    println!("  By category:");
    for cat in &status.categories {
        let cat_pct = if cat.total > 0 {
            (cat.reviewed as f64 / cat.total as f64) * 100.0
        } else {
            0.0
        };
        println!(
            "    - {:<24} {:>4}/{:<4} ({:>5.1}%) reviewed ({} pending)",
            cat.category_id, cat.reviewed, cat.total, cat_pct, cat.pending
        );
    }
    if status.pending_tasks.is_empty() {
        println!("  All tasks are 100% reviewed.");
    } else if verbose || status.pending_tasks.len() <= 15 {
        println!("  Pending tasks ({}):", status.pending_tasks.len());
        for pt in &status.pending_tasks {
            println!(
                "    - {:<42} [{}] {}/{} pending",
                pt.task_id, pt.category_id, pt.pending, pt.total
            );
        }
    } else {
        println!(
            "  Run with `--verbose` to list all {} pending task IDs.",
            status.pending_tasks.len()
        );
    }
}

fn print_score_table(table: &ScoreTable, print_categories: bool) {
    println!(
        "Score Table ({} model(s), max_per_task={:.1}, max_weighted={:.2}):",
        table.models.len(),
        table.max_score_per_task,
        table.models.first().map_or(0.0, |m| m.max_weighted_score)
    );
    for (idx, m) in table.models.iter().enumerate() {
        println!(
            "  {:>2}. {:<44} total={:>5.2}/{:<5.2} ({:>5.1}%)  avg={:.2}/5  graded={:>2}/{:<2}  load={}",
            idx + 1,
            m.model_id,
            m.weighted_total_score,
            m.max_weighted_score,
            m.weighted_pct,
            m.weighted_average_score,
            m.graded_tasks,
            m.total_tasks,
            m.load_succeeded
        );
        if print_categories {
            for c in &m.category_scores {
                println!(
                    "      - {:<24} mean={:.2}/5 ({:>5.1}%)  w={:.2}  contrib={:.2}  pre_checks={}/{}",
                    c.category_id,
                    c.mean_score,
                    c.normalized_pct,
                    c.weight,
                    c.weighted_contribution,
                    c.pre_checks_passed,
                    c.pre_checks_total
                );
            }
        }
    }
}

fn run_inspect_task(
    config_path: &Path,
    suite_override: Option<&Path>,
    results_override: Option<&Path>,
    scores_override: Option<&Path>,
    model_query: &str,
    task_id: &str,
) -> Result<(), Box<dyn std::error::Error>> {
    let cfg = AppConfig::load_from_file(config_path)?;
    let suite_path = suite_override
        .map(Path::to_path_buf)
        .unwrap_or_else(|| PathBuf::from(&cfg.paths.suite_file));
    let res_dir = results_override
        .map(Path::to_path_buf)
        .unwrap_or_else(|| PathBuf::from(&cfg.paths.results_dir));
    let scores_path = scores_override
        .map(Path::to_path_buf)
        .unwrap_or_else(|| PathBuf::from(&cfg.paths.scores_file));

    let suite = BenchmarkSuite::load_from_file(&suite_path, Some(&cfg))?;
    let suite_task = suite
        .tasks
        .iter()
        .find(|t| t.id == task_id)
        .ok_or_else(|| format!("task '{task_id}' not found in {}", suite_path.display()))?;

    let manifest = read_run_manifest_ason(&res_dir.join(RUN_MANIFEST_FILENAME))?;
    let q_low = model_query.trim().to_ascii_lowercase();
    let matched_entry = manifest
        .models
        .iter()
        .find(|e| e.model_id == model_query.trim())
        .or_else(|| {
            let mut hits = manifest
                .models
                .iter()
                .filter(|e| e.model_id.to_ascii_lowercase().contains(&q_low));
            let first = hits.next()?;
            if hits.next().is_some() {
                None
            } else {
                Some(first)
            }
        })
        .ok_or_else(|| format!("no unique model matched '{model_query}' in manifest"))?;

    let report = read_model_report_ason(&res_dir.join(&matched_entry.report_file))?;
    println!(
        "=== Model: {} | Task: {} ===",
        report.model.id, suite_task.id
    );
    println!(
        "Category: {} | Mode: {:?} | Difficulty: {:?}",
        suite_task.category_id, suite_task.interaction_mode, suite_task.difficulty
    );
    println!("\n--- User Prompt ---\n{}", suite_task.user_prompt);
    for (idx, fp) in suite_task.follow_up_prompts.iter().enumerate() {
        println!("\n--- Follow-Up Prompt {} ---\n{}", idx + 1, fp);
    }
    println!(
        "\n--- Grading Rubric ---\nSummary: {}\n  5: {}\n  4: {}\n  3: {}\n  2: {}\n  1: {}\n  0: {}",
        suite_task.rubric.criteria_summary,
        suite_task.rubric.score_5,
        suite_task.rubric.score_4,
        suite_task.rubric.score_3,
        suite_task.rubric.score_2,
        suite_task.rubric.score_1,
        suite_task.rubric.score_0
    );

    if let Some(tr) = report.tasks.iter().find(|t| t.task_id == task_id) {
        println!(
            "\n--- Execution Telemetry ---\nStatus: {:?} | Turns: {} | Duration: {:.0} ms | TTFT: {:.0} ms | Malformed tool calls: {}",
            tr.status,
            tr.turn_count,
            tr.total_duration_ms,
            tr.first_turn_ttft_ms.unwrap_or(0.0),
            tr.malformed_tool_calls
        );
        if let Some(err) = &tr.error_detail {
            println!("Error detail: {err}");
        }
        println!("\n--- Tool Calls ({}) ---", tr.tool_calls.len());
        for (i, tc) in tr.tool_calls.iter().enumerate() {
            println!(
                "  {}. {} {} -> ok={}",
                i + 1,
                tc.tool_name,
                tc.arguments_json,
                tc.ok
            );
        }
        println!("\n--- Final Visible Response ---\n{}", tr.final_response);
        println!(
            "\n--- Automated Pre-Checks ({}/{}) ---",
            tr.pre_checks_passed, tr.pre_checks_total
        );
        for pc in &tr.pre_checks {
            println!(
                "  [{}] {}: {}",
                if pc.passed { "PASS" } else { "FAIL" },
                pc.check_label,
                pc.detail
            );
        }
    } else {
        println!(
            "\n(Task not executed; model load_succeeded={})",
            report.load.succeeded
        );
    }

    if scores_path.is_file() {
        let table = read_score_table_ason(&scores_path)?;
        if let Ok(midx) = resolve_model_index(&table.models, &report.model.id)
            && let Some(se) = table.models[midx]
                .tasks
                .iter()
                .find(|t| t.task_id == task_id)
        {
            println!(
                "\n--- Current Score Entry ({}) ---\nSuggested: {:.1} | Assigned: {:?} | Source: {:?} | Notes: {}",
                scores_path.display(),
                se.suggested_score,
                se.score,
                se.grade_source,
                if se.notes.is_empty() { "-" } else { &se.notes }
            );
        }
    }

    Ok(())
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
