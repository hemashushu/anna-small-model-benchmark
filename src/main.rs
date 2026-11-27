use std::path::PathBuf;
use std::process::ExitCode;

use clap::{Parser, Subcommand};
use local_small_model_benchmark::config::AppConfig;
use local_small_model_benchmark::discovery::{discover_models, write_inventory_ason};
use local_small_model_benchmark::suite::BenchmarkSuite;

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
            println!("Configuration valid: {}", config.display());
            println!("  Model sources ({}):", cfg.model_sources.len());
            for src in &cfg.model_sources {
                println!("    - {} ({:?}): {}", src.name, src.layout, src.path);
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
        Commands::Discover { config, output } => {
            let cfg = AppConfig::load_from_file(&config)?;
            let out_path = output.unwrap_or_else(|| PathBuf::from(&cfg.paths.inventory_file));
            let inv = discover_models(&cfg)?;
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
    }
}
