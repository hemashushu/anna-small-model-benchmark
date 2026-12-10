//! Phase 6 leaderboard JSON exporter merging capability scores with runtime telemetry.
//!
//! Reads the Phase 5 score table (`data/scores.ason`), Phase 4 per-model reports (`data/runs/*.ason`),
//! suite definitions, and `config.ason` scoring weights to emit `docs/data/leaderboard.json`
//! consumed by the static GitHub Pages frontend (**Anna Small Model Benckmark**).

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fs;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::config::{AppConfig, ConfigError, VramSkippedModelsFile, load_all_excluded_model_ids};
use crate::discovery::ModelCapabilities;
use crate::grading::compute_grading_status;
use crate::llama_server::OffloadMode;
use crate::runner::{ModelRunReport, RunnerError, SpeculativeMode, read_model_report_ason};
use crate::scoring::{ScoreTable, ScoringError, refresh_score_table};
use crate::suite::{BenchmarkSuite, CategoryGroup};
use crate::tool_protocol::ToolCallingMode;

const GIB_BYTES: f64 = 1024.0 * 1024.0 * 1024.0;

/// Errors returned when building or writing `leaderboard.json`.
#[derive(Debug, Error)]
pub enum ExportError {
    /// Filesystem I/O failure reading reports or writing JSON.
    #[error("export I/O error at {path}: {source}")]
    Io {
        /// File path involved.
        path: PathBuf,
        /// Underlying OS error.
        #[source]
        source: std::io::Error,
    },

    /// JSON serialization error.
    #[error("export JSON serialization error: {0}")]
    Json(#[from] serde_json::Error),

    /// Error reading Phase 4 per-model `.ason` run reports.
    #[error(transparent)]
    Runner(#[from] RunnerError),

    /// Error validating or refreshing the Phase 5 score table.
    #[error(transparent)]
    Scoring(#[from] ScoringError),

    /// Configuration or VRAM-skip registry error.
    #[error(transparent)]
    Config(#[from] ConfigError),

    /// Missing or inconsistent data during export assembly.
    #[error("export validation error: {0}")]
    Validation(String),
}

/// Review status counts included in [`LeaderboardExport`].
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ExportGradingSummary {
    /// Total `(model, task)` entries in `data/scores.ason`.
    pub total_entries: usize,
    /// Entries reviewed via `GradeSource::RubricReviewed`.
    pub rubric_reviewed: usize,
    /// Entries manually overridden via `GradeSource::Manual`.
    pub manual: usize,
    /// Entries still on `GradeSource::PreCheckBaseline`.
    pub precheck_baseline: usize,
    /// Unscored entries (`GradeSource::Ungraded`).
    pub ungraded: usize,
}

/// Reference host hardware & runtime baseline observed across benchmarked models.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ExportHostProfile {
    /// Total GPU VRAM in GiB reported by DRM sysfs.
    pub vram_total_gib: Option<f64>,
    /// Total system RAM in GiB reported by `/proc/meminfo`.
    pub ram_total_gib: Option<f64>,
    /// Configured primary KV-cache quantization for K tensors.
    pub kv_cache_type_k: String,
    /// Configured primary KV-cache quantization for V tensors.
    pub kv_cache_type_v: String,
    /// Configured fallback KV-cache quantization for K tensors.
    pub kv_cache_fallback_type_k: String,
    /// Configured fallback KV-cache quantization for V tensors.
    pub kv_cache_fallback_type_v: String,
    /// Configured upper context cap in tokens.
    pub max_context_cap: u32,
    /// Reserved VRAM headroom kept free (in GiB).
    pub vram_reserve_gib: f64,
    /// Whether multimodal projectors (`mmproj`) are disabled so all models are evaluated text-only.
    pub text_only_evaluation: bool,
    /// Count of candidate models excluded because they exceed the VRAM budget.
    pub vram_skipped_count: usize,
    /// Distinct `llama-server --version` banners observed in the dataset.
    pub llama_server_versions: Vec<String>,
}

/// Category definition with UI color/code badge, tier group, and default scoring weight.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ExportCategory {
    /// Machine category identifier matching `config.scoring.category_weights[].id`.
    pub id: String,
    /// Tier group ID (`"basic"`, `"general_knowledge"`, or `"professional"`).
    pub group: String,
    /// Human-readable tier group name.
    pub group_display_name: String,
    /// Two-letter compact column header badge (`BC`, `MT`, ...).
    pub code: String,
    /// Accessible accent hex color (`#2563eb`, etc.).
    pub color: String,
    /// Full category title.
    pub display_name: String,
    /// Scope summary from `suite/benchmark_suite.ason`.
    pub description: String,
    /// Configured default scoring weight.
    pub weight: f64,
    /// Number of capability tasks in this category.
    pub task_count: usize,
}

/// Aggregated weighted score for one capability tier (`basic`, `general_knowledge`, `professional`).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ExportGroupScore {
    /// Tier group ID.
    pub group_id: String,
    /// Tier group display name.
    pub display_name: String,
    /// Weighted mean score on the `0.0..=max_score_per_task` scale across categories in this tier.
    pub weighted_average_score: f64,
    /// Normalized tier percentage (`0.0..=100.0`).
    pub normalized_pct: f64,
    /// Sum of category weights in this tier.
    pub total_weight: f64,
}

/// Optional speculative decoding (MTP / DFlash / Draft) speed & VRAM delta metrics.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ExportSpeculativeBenchmark {
    /// Mode label (`"NativeMtp"`, `"DFlash"`, `"DraftModel"`).
    pub mode: String,
    /// Baseline decode speed (tok/s) at 512p without speculative decoding.
    pub baseline_decode_tok_per_sec: Option<f64>,
    /// Speculative decode speed (tok/s) at 512p.
    pub decode_tok_per_sec: Option<f64>,
    /// Measured decode speedup ratio (`speculative / baseline`).
    pub speedup_x: Option<f64>,
    /// Draft token acceptance rate (`0.0..=1.0`).
    pub draft_accept_rate: Option<f64>,
    /// Extra idle VRAM overhead in GiB when speculative decoding is enabled.
    pub vram_delta_gib: Option<f64>,
    /// Context length loaded during the speculative benchmark.
    pub ctx_loaded_speculative: Option<u32>,
    /// Non-`None` if speculative benchmarking was skipped or failed.
    pub skipped_reason: Option<String>,
}

/// Per-category mean capability score for one exported model.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ExportCategoryScore {
    /// Mean task score on the `0.0..=max_score_per_task` scale.
    pub mean_score: f64,
    /// Normalized percentage (`0.0..=100.0`).
    pub normalized_pct: f64,
    /// Weighted contribution added to `weighted_total_score`.
    pub weighted_contribution: f64,
    /// Passed objective pre-checks across tasks in this category.
    pub pre_checks_passed: usize,
    /// Total objective pre-checks across tasks in this category.
    pub pre_checks_total: usize,
}

/// Standardized speed micro-benchmark metrics at one prompt token length.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ExportSpeedPoint {
    /// Mean prompt prefill speed in tokens/sec.
    pub prefill_tok_per_sec: Option<f64>,
    /// Mean decode speed in tokens/sec.
    pub decode_tok_per_sec: Option<f64>,
    /// Mean Time To First Token in milliseconds.
    pub ttft_ms: Option<f64>,
}

/// Effective long-context needle recall summary at `8K`, `16K`, and `32K`.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ExportContextRecall {
    /// Mean recall fraction (`0.0..=1.0`) at `8192` tokens.
    pub recall_8k: Option<f64>,
    /// Mean recall fraction (`0.0..=1.0`) at `16384` tokens.
    pub recall_16k: Option<f64>,
    /// Mean recall fraction (`0.0..=1.0`) at `32768` tokens.
    pub recall_32k: Option<f64>,
    /// Mean across all measured probe context lengths.
    pub mean_recall: Option<f64>,
}

/// Runtime fault-tolerance and task completion stability counts.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ExportStability {
    /// Tasks completing cleanly with `TaskRunStatus::Completed`.
    pub tasks_completed: usize,
    /// Total tasks attempted.
    pub tasks_attempted: usize,
    /// Tasks aborted by per-turn/per-task timeout.
    pub timeout_count: usize,
    /// Tasks interrupted by repetition loop guard.
    pub loop_interruption_count: usize,
    /// Tasks hitting `max_turns_per_task` without a final visible response.
    pub max_turns_reached_count: usize,
    /// Tasks failing with `ServerError`.
    pub server_error_count: usize,
    /// Total malformed tool calls detected.
    pub malformed_tool_call_count: u32,
}

/// Complete exported leaderboard record for one model/quantization variant.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ExportModelEntry {
    /// 1-based default rank ordered by `weighted_total_score`.
    pub rank: usize,
    /// Full repository identifier (`<publisher>/<model_stem>`).
    pub model_id: String,
    /// Publisher prefix (`unsloth`, `lmstudio-community`, etc.).
    pub publisher: String,
    /// Clean display name stripped of redundant quantization suffix.
    pub display_name: String,
    /// Quantization label (`UD-Q2_K_XL`, `Q4_K_M`, etc.).
    pub quantization: String,
    /// Model family architecture (`qwen35`, `gemma4`, etc.).
    pub architecture: Option<String>,
    /// Whether the model uses a Mixture-of-Experts architecture.
    pub is_moe: bool,
    /// Total MoE experts, if MoE.
    pub expert_count: Option<u64>,
    /// Active MoE experts per token, if MoE.
    pub expert_used_count: Option<u64>,
    /// Exact parameter count from GGUF metadata.
    pub exact_param_count: u64,
    /// Parameter count in billions (`exact_param_count / 1e9`).
    pub params_b: f64,
    /// On-disk GGUF file size in bytes.
    pub total_size_bytes: u64,
    /// On-disk GGUF file size in GiB.
    pub size_gib: f64,
    /// Whether `llama-server` loaded the model cleanly.
    pub load_succeeded: bool,
    /// Number of graded tasks included in score computation.
    pub graded_tasks: usize,
    /// Total tasks in the benchmark suite.
    pub total_tasks: usize,
    /// Weighted sum across all categories.
    pub weighted_total_score: f64,
    /// Theoretical maximum weighted score.
    pub max_weighted_score: f64,
    /// Weighted average score (`0.0..=max_score_per_task`).
    pub weighted_average_score: f64,
    /// Normalized weighted percentage (`0.0..=100.0`).
    pub weighted_pct: f64,
    /// Per-category mean capability breakdowns keyed by category ID.
    pub category_scores: BTreeMap<String, ExportCategoryScore>,
    /// Per-tier aggregated capability scores (`basic`, `general_knowledge`, `professional`).
    pub group_scores: BTreeMap<String, ExportGroupScore>,
    /// Detected multimodal, MTP, reasoning, and tool-calling capabilities.
    pub capabilities: ModelCapabilities,
    /// Standardized speed micro-benchmark metrics at `512` prompt tokens.
    pub speed_512: Option<ExportSpeedPoint>,
    /// Standardized speed micro-benchmark metrics at `4096` prompt tokens.
    pub speed_4096: Option<ExportSpeedPoint>,
    /// Idle loaded GPU VRAM usage in GiB.
    pub vram_idle_gib: Option<f64>,
    /// Peak GPU VRAM usage during inference in GiB.
    pub vram_peak_gib: Option<f64>,
    /// Peak host RAM usage in GiB.
    pub ram_peak_gib: Option<f64>,
    /// Peak `llama-server` RSS in GiB.
    pub server_rss_peak_gib: Option<f64>,
    /// Declared GGUF maximum context length.
    pub ctx_declared: Option<u64>,
    /// Actual loaded `llama-server` context length.
    pub ctx_loaded: Option<u32>,
    /// Effective GPU offload strategy (`FullGpu`, `PartialGpu (...)`, `CpuOnly`).
    pub offload_mode: Option<String>,
    /// Model load duration in milliseconds.
    pub load_time_ms: Option<f64>,
    /// Configured KV-cache types (`f16 / f16` or `q8_0 / q8_0`).
    pub kv_cache: String,
    /// Whether context length had to be downgraded below the primary target to fit VRAM.
    pub ctx_downgraded: bool,
    /// Whether KV-cache dtype had to be downgraded (`f16` -> `q8_0`) to fit VRAM.
    pub kv_cache_downgraded: bool,
    /// Whether reasoning/thinking mode was enabled.
    pub thinking_enabled: Option<bool>,
    /// Whether the model supports configurable `reasoning_effort` levels.
    #[serde(default)]
    pub reasoning_effort_supported: Option<bool>,
    /// Built-in default `reasoning_effort` level detected from the model's chat template.
    #[serde(default)]
    pub reasoning_effort_default: Option<String>,
    /// Effective `reasoning_effort` level applied during evaluation (`None` = template default).
    #[serde(default)]
    pub reasoning_effort_applied: Option<String>,
    /// Supported `reasoning_effort` levels detected for this model.
    #[serde(default)]
    pub reasoning_effort_levels: Vec<String>,
    /// Configured thinking token budget (`--reasoning-budget`), if active.
    #[serde(default)]
    pub reasoning_budget_tokens: Option<u32>,
    /// Active tool calling protocol (`Native` vs `PromptFallback`).
    pub tool_calling_mode: Option<String>,
    /// Optional speculative decoding comparison result (MTP / draft model).
    pub speculative_benchmark: Option<ExportSpeculativeBenchmark>,
    /// `llama-server --version` string recorded for this run.
    pub llama_server_version: Option<String>,
    /// Long-context effective recall summary.
    pub context_recall: ExportContextRecall,
    /// Execution stability counters.
    pub stability: ExportStability,
    /// IDs linking to [`ExportSpecialNote`] entries applicable to this model.
    pub note_ids: Vec<String>,
}

/// Curated callout explaining anomalous runs or hardware/quantization caveats.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ExportSpecialNote {
    /// Stable note identifier referenced by `ExportModelEntry.note_ids`.
    pub id: String,
    /// Severity indicator (`"warning"` or `"info"`).
    pub severity: String,
    /// Short callout title.
    pub title: String,
    /// Concise explanation grounded in observed telemetry.
    pub summary: String,
    /// Affected `model_id` values.
    pub affected_models: Vec<String>,
}

/// Top-level JSON document exported for the static Phase 6 leaderboard site.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct LeaderboardExport {
    /// Export schema version (`1`).
    pub schema_version: u32,
    /// UNIX epoch timestamp when exported.
    pub generated_at_unix_secs: u64,
    /// Suite identifier (`asmb-v2`).
    pub suite_id: String,
    /// Display name for the web leaderboard.
    pub benchmark_name: String,
    /// Maximum score per task (`5.0`).
    pub max_score_per_task: f64,
    /// Theoretical maximum weighted score (`55.5`).
    pub max_weighted_score: f64,
    /// Total tasks in the benchmark suite (`90`).
    pub total_tasks: usize,
    /// Review coverage summary across all `(model, task)` entries.
    pub grading_summary: ExportGradingSummary,
    /// Observed host hardware & `llama.cpp` baseline profile.
    pub host_profile: ExportHostProfile,
    /// Ordered category metadata, weights, and UI styling badges.
    pub categories: Vec<ExportCategory>,
    /// Ranked model entries with capability scores and full runtime telemetry.
    pub models: Vec<ExportModelEntry>,
    /// Telemetry-derived special notes and runtime caveats.
    pub special_notes: Vec<ExportSpecialNote>,
}

/// Strips redundant quantization suffixes from a model stem while keeping distinguishing tags
/// like `-it`, `-mtp`, or size tiers (`-26B-A4B`, `-4B`).
pub fn clean_display_name(model_stem: &str, quantization: &str) -> String {
    let q = quantization.trim();
    if q.is_empty() || q.eq_ignore_ascii_case("unknown") {
        return model_stem.to_string();
    }

    let suffix = format!("-{q}");
    if let Some(stripped) = model_stem.strip_suffix(&suffix)
        && !stripped.is_empty()
    {
        return stripped.to_string();
    }

    let middle = format!("-{q}-");
    if let Some(pos) = model_stem.find(&middle) {
        let mut combined = String::with_capacity(model_stem.len() - q.len() - 1);
        combined.push_str(&model_stem[..pos]);
        combined.push('-');
        combined.push_str(&model_stem[pos + middle.len()..]);
        if !combined.trim_matches('-').is_empty() {
            return combined;
        }
    }

    model_stem.to_string()
}

/// Returns `(code, hex_color)` UI badge metadata for a benchmark category ID.
pub fn category_badge(category_id: &str) -> (&'static str, &'static str) {
    match category_id {
        "basic_communication" | "everyday_communication" => ("BC", "#2563eb"),
        "multi_turn_dialogue" => ("MT", "#7c3aed"),
        "health_everyday_life" => ("HL", "#0d9488"),
        "biology_basics" => ("BI", "#16a34a"),
        "culture_arts_history" => ("CH", "#b45309"),
        "logical_reasoning" => ("LR", "#4f46e5"),
        "mathematics_spatial" => ("MA", "#0284c7"),
        "economics_finance" => ("EF", "#047857"),
        "physics_chemistry" => ("PC", "#9333ea"),
        "astronomy_geography" => ("AG", "#0369a1"),
        "info_gathering" => ("IG", "#0891b2"),
        "office_productivity" => ("OP", "#059669"),
        "file_organization" => ("FO", "#65a30d"),
        "os_app_operations" => ("OS", "#d97706"),
        "cli_operations" | "cross_platform_cli" => ("CL", "#ea580c"),
        "instruction_safety" => ("IS", "#dc2626"),
        "shell_python_coding" | "basic_coding_web" => ("SP", "#334155"),
        "web_development" => ("WD", "#db2777"),
        _ => ("OT", "#6b7280"),
    }
}

/// Merges `ScoreTable`, `BenchmarkSuite`, `AppConfig`, and per-model Phase 4 reports in
/// `results_dir` into a complete [`LeaderboardExport`].
pub fn build_leaderboard_export(
    config: &AppConfig,
    suite: &BenchmarkSuite,
    table: &ScoreTable,
    results_dir: &Path,
) -> Result<LeaderboardExport, ExportError> {
    let mut normalized = table.clone();
    refresh_score_table(&mut normalized, config, Some(suite))?;

    let excluded_ids = load_all_excluded_model_ids(config, None, None)?;
    if !excluded_ids.is_empty() {
        normalized
            .models
            .retain(|m| !excluded_ids.contains(&m.model_id));
    }
    let vram_skipped_reg =
        VramSkippedModelsFile::load_optional(Path::new(&config.paths.vram_skipped_models_file))?;

    if normalized.models.is_empty() {
        return Err(ExportError::Validation(
            "score table contains no models to export".to_string(),
        ));
    }

    let mut reports_by_model: HashMap<String, ModelRunReport> =
        HashMap::with_capacity(normalized.models.len());
    for model_rec in &normalized.models {
        let report_path = results_dir.join(&model_rec.report_file);
        if !report_path.is_file() {
            return Err(ExportError::Validation(format!(
                "missing Phase 4 report '{}' referenced by model '{}'",
                report_path.display(),
                model_rec.model_id
            )));
        }
        let report = read_model_report_ason(&report_path)?;
        reports_by_model.insert(model_rec.model_id.clone(), report);
    }

    let status_summary = compute_grading_status(&normalized);
    let grading_summary = ExportGradingSummary {
        total_entries: status_summary.total_entries,
        rubric_reviewed: status_summary.rubric_reviewed,
        manual: status_summary.manual,
        precheck_baseline: status_summary.precheck_baseline,
        ungraded: status_summary.ungraded,
    };

    let suite_cats_by_id: HashMap<&str, (CategoryGroup, &str, usize)> = suite
        .categories
        .iter()
        .map(|cat| {
            let count = suite
                .tasks
                .iter()
                .filter(|t| t.category_id == cat.id)
                .count();
            (
                cat.id.as_str(),
                (cat.group, cat.description.as_str(), count),
            )
        })
        .collect();

    let categories: Vec<ExportCategory> = config
        .scoring
        .category_weights
        .iter()
        .map(|cw| {
            let (code, color) = category_badge(&cw.id);
            let (group, description, task_count) = suite_cats_by_id
                .get(cw.id.as_str())
                .copied()
                .unwrap_or((CategoryGroup::Professional, "", 0));
            ExportCategory {
                id: cw.id.clone(),
                group: group.id().to_string(),
                group_display_name: group.display_name().to_string(),
                code: code.to_string(),
                color: color.to_string(),
                display_name: cw.display_name.clone(),
                description: description.to_string(),
                weight: cw.weight,
                task_count,
            }
        })
        .collect();

    let mut vram_total_bytes: Option<u64> = None;
    let mut ram_total_bytes: Option<u64> = None;
    let mut llama_versions: BTreeSet<String> = BTreeSet::new();

    for report in reports_by_model.values() {
        if let Some(rt) = &report.runtime {
            if vram_total_bytes.is_none() {
                vram_total_bytes = rt
                    .memory
                    .idle_loaded
                    .vram_total_bytes
                    .or(rt.memory.peak.vram_total_bytes)
                    .or(rt.memory.pre_load.vram_total_bytes);
            }
            if ram_total_bytes.is_none() {
                ram_total_bytes = rt
                    .memory
                    .idle_loaded
                    .system_ram_total_bytes
                    .or(rt.memory.peak.system_ram_total_bytes)
                    .or(rt.memory.pre_load.system_ram_total_bytes);
            }
            if let Some(ver) = &rt.llama_server_version {
                llama_versions.insert(ver.clone());
            }
        }
    }

    let mut models = Vec::with_capacity(normalized.models.len());
    for (idx, mrec) in normalized.models.iter().enumerate() {
        let report = reports_by_model.get(&mrec.model_id).ok_or_else(|| {
            ExportError::Validation(format!("report not loaded for '{}'", mrec.model_id))
        })?;

        let category_scores: BTreeMap<String, ExportCategoryScore> = mrec
            .category_scores
            .iter()
            .map(|cs| {
                (
                    cs.category_id.clone(),
                    ExportCategoryScore {
                        mean_score: cs.mean_score,
                        normalized_pct: cs.normalized_pct,
                        weighted_contribution: cs.weighted_contribution,
                        pre_checks_passed: cs.pre_checks_passed,
                        pre_checks_total: cs.pre_checks_total,
                    },
                )
            })
            .collect();

        let speed_512 = extract_speed_point(report, 512);
        let speed_4096 = extract_speed_point(report, 4096);

        let rt = report.runtime.as_ref();
        let vram_idle_gib = rt.and_then(|r| r.memory.idle_loaded.vram_used_bytes.map(bytes_to_gib));
        let vram_peak_gib = rt.and_then(|r| r.memory.peak.vram_used_bytes.map(bytes_to_gib));
        let ram_peak_gib = rt.and_then(|r| r.memory.peak.system_ram_used_bytes.map(bytes_to_gib));
        let server_rss_peak_gib = rt.and_then(|r| r.memory.peak.server_rss_bytes.map(bytes_to_gib));

        let recall_8k = report.context_recall_summary.get(&8192).copied();
        let recall_16k = report.context_recall_summary.get(&16384).copied();
        let recall_32k = report.context_recall_summary.get(&32768).copied();
        let recall_vals: Vec<f64> = [recall_8k, recall_16k, recall_32k]
            .into_iter()
            .flatten()
            .collect();
        let mean_recall = if recall_vals.is_empty() {
            None
        } else {
            Some(recall_vals.iter().sum::<f64>() / recall_vals.len() as f64)
        };

        let is_moe = report.model.expert_count.is_some_and(|e| e > 1);
        let params_b = report.model.exact_param_count as f64 / 1_000_000_000.0;
        let size_gib = bytes_to_gib(report.model.total_size_bytes);
        let group_scores =
            compute_group_scores(&categories, &category_scores, normalized.max_score_per_task);
        let speculative_benchmark =
            report
                .speculative_benchmark
                .as_ref()
                .map(|sb| ExportSpeculativeBenchmark {
                    mode: match sb.mode {
                        SpeculativeMode::NativeMtp => "NativeMtp".to_string(),
                        SpeculativeMode::DFlash => "DFlash".to_string(),
                        SpeculativeMode::DraftModel => "DraftModel".to_string(),
                    },
                    baseline_decode_tok_per_sec: sb.baseline_decode_tok_per_sec,
                    decode_tok_per_sec: sb.decode_tok_per_sec_speculative,
                    speedup_x: sb.speedup_x,
                    draft_accept_rate: sb.draft_accept_rate,
                    vram_delta_gib: sb.vram_delta_bytes.map(|d| d as f64 / GIB_BYTES),
                    ctx_loaded_speculative: sb.ctx_loaded_speculative,
                    skipped_reason: sb.skipped_reason.clone(),
                });

        let reasoning_effort_supported = rt
            .map(|r| r.reasoning.effort_supported)
            .or(Some(report.model.capabilities.supports_reasoning_effort));
        let reasoning_effort_default = rt
            .and_then(|r| r.reasoning.effort_default.clone())
            .or_else(|| report.model.capabilities.default_reasoning_effort.clone());
        let reasoning_effort_applied = rt.and_then(|r| r.reasoning.effort_applied.clone());
        let reasoning_effort_levels = rt
            .map(|r| r.reasoning.effort_levels.clone())
            .filter(|lvls| !lvls.is_empty())
            .unwrap_or_else(|| report.model.capabilities.reasoning_effort_levels.clone());
        let reasoning_budget_tokens = rt.and_then(|r| r.reasoning.reasoning_budget_tokens);

        models.push(ExportModelEntry {
            rank: idx + 1,
            model_id: mrec.model_id.clone(),
            publisher: report.model.publisher.clone(),
            display_name: clean_display_name(&report.model.model_stem, &report.model.quantization),
            quantization: report.model.quantization.clone(),
            architecture: report.model.architecture.clone(),
            is_moe,
            expert_count: report.model.expert_count,
            expert_used_count: report.model.expert_used_count,
            exact_param_count: report.model.exact_param_count,
            params_b,
            total_size_bytes: report.model.total_size_bytes,
            size_gib,
            load_succeeded: mrec.load_succeeded,
            graded_tasks: mrec.graded_tasks,
            total_tasks: mrec.total_tasks,
            weighted_total_score: mrec.weighted_total_score,
            max_weighted_score: mrec.max_weighted_score,
            weighted_average_score: mrec.weighted_average_score,
            weighted_pct: mrec.weighted_pct,
            category_scores,
            group_scores,
            capabilities: report.model.capabilities.clone(),
            speed_512,
            speed_4096,
            vram_idle_gib,
            vram_peak_gib,
            ram_peak_gib,
            server_rss_peak_gib,
            ctx_declared: report.model.declared_context_length,
            ctx_loaded: report.load.ctx_loaded,
            offload_mode: report.load.offload_mode.as_ref().map(format_offload_mode),
            load_time_ms: report.load.load_time_ms,
            kv_cache: format!(
                "{} / {}",
                report.load.kv_cache_type_k, report.load.kv_cache_type_v
            ),
            ctx_downgraded: report.load.ctx_downgraded,
            kv_cache_downgraded: report.load.kv_cache_downgraded,
            thinking_enabled: rt.map(|r| r.thinking_enabled),
            reasoning_effort_supported,
            reasoning_effort_default,
            reasoning_effort_applied,
            reasoning_effort_levels,
            reasoning_budget_tokens,
            tool_calling_mode: rt.map(|r| format_tool_mode(r.tool_calling.mode)),
            speculative_benchmark,
            llama_server_version: rt.and_then(|r| r.llama_server_version.clone()),
            context_recall: ExportContextRecall {
                recall_8k,
                recall_16k,
                recall_32k,
                mean_recall,
            },
            stability: ExportStability {
                tasks_completed: report.stability.tasks_completed,
                tasks_attempted: report.stability.tasks_attempted,
                timeout_count: report.stability.timeout_count,
                loop_interruption_count: report.stability.loop_interruption_count,
                max_turns_reached_count: report.stability.max_turns_reached_count,
                server_error_count: report.stability.server_error_count,
                malformed_tool_call_count: report.stability.malformed_tool_call_count,
            },
            note_ids: Vec::new(),
        });
    }

    let special_notes = derive_special_notes(&mut models, &llama_versions);
    let max_weighted_score = normalized
        .models
        .first()
        .map_or(0.0, |m| m.max_weighted_score);

    Ok(LeaderboardExport {
        schema_version: 2,
        generated_at_unix_secs: now_unix_secs(),
        suite_id: normalized.suite_id.clone(),
        benchmark_name: "Anna Small Model Benckmark".to_string(),
        max_score_per_task: normalized.max_score_per_task,
        max_weighted_score,
        total_tasks: suite.tasks.len(),
        grading_summary,
        host_profile: ExportHostProfile {
            vram_total_gib: vram_total_bytes.map(bytes_to_gib),
            ram_total_gib: ram_total_bytes.map(bytes_to_gib),
            kv_cache_type_k: config.llama_cpp.kv_cache_type_k.clone(),
            kv_cache_type_v: config.llama_cpp.kv_cache_type_v.clone(),
            kv_cache_fallback_type_k: config.llama_cpp.kv_cache_fallback_type_k.clone(),
            kv_cache_fallback_type_v: config.llama_cpp.kv_cache_fallback_type_v.clone(),
            max_context_cap: config.llama_cpp.max_context_cap,
            vram_reserve_gib: bytes_to_gib(config.llama_cpp.vram_reserve_bytes),
            text_only_evaluation: config.llama_cpp.disable_multimodal,
            vram_skipped_count: vram_skipped_reg.skipped_models.len(),
            llama_server_versions: llama_versions.into_iter().collect(),
        },
        categories,
        models,
        special_notes,
    })
}

fn compute_group_scores(
    categories: &[ExportCategory],
    category_scores: &BTreeMap<String, ExportCategoryScore>,
    max_score_per_task: f64,
) -> BTreeMap<String, ExportGroupScore> {
    let mut accum: BTreeMap<String, (String, f64, f64)> = BTreeMap::new();
    for cat in categories {
        let entry = accum
            .entry(cat.group.clone())
            .or_insert_with(|| (cat.group_display_name.clone(), 0.0, 0.0));
        let mean = category_scores.get(&cat.id).map_or(0.0, |cs| cs.mean_score);
        entry.1 += mean * cat.weight;
        entry.2 += cat.weight;
    }

    accum
        .into_iter()
        .map(|(gid, (display_name, weighted_sum, total_weight))| {
            let avg = if total_weight > 0.0 {
                weighted_sum / total_weight
            } else {
                0.0
            };
            let pct = if max_score_per_task > 0.0 {
                (avg / max_score_per_task) * 100.0
            } else {
                0.0
            };
            (
                gid.clone(),
                ExportGroupScore {
                    group_id: gid,
                    display_name,
                    weighted_average_score: avg,
                    normalized_pct: pct,
                    total_weight,
                },
            )
        })
        .collect()
}

fn extract_speed_point(
    report: &ModelRunReport,
    target_prompt_tokens: u32,
) -> Option<ExportSpeedPoint> {
    let entry = report
        .micro_benchmark
        .as_ref()?
        .entries
        .iter()
        .find(|e| e.prompt_tokens_target == target_prompt_tokens)?;
    if entry.prefill_tok_per_sec_mean.is_none()
        && entry.decode_tok_per_sec_mean.is_none()
        && entry.ttft_ms_mean.is_none()
    {
        return None;
    }
    Some(ExportSpeedPoint {
        prefill_tok_per_sec: entry.prefill_tok_per_sec_mean,
        decode_tok_per_sec: entry.decode_tok_per_sec_mean,
        ttft_ms: entry.ttft_ms_mean,
    })
}

fn derive_special_notes(
    models: &mut [ExportModelEntry],
    llama_versions: &BTreeSet<String>,
) -> Vec<ExportSpecialNote> {
    let mut notes = Vec::new();

    // 0. Context or KV-cache downgrade triggered by the 1 GiB VRAM safety guard
    let downgraded_ids: Vec<String> = models
        .iter()
        .filter(|m| m.ctx_downgraded || m.kv_cache_downgraded)
        .map(|m| m.model_id.clone())
        .collect();
    if !downgraded_ids.is_empty() {
        for m in models.iter_mut() {
            if downgraded_ids.contains(&m.model_id) {
                m.note_ids.push("vram_ctx_kv_downgrade".to_string());
            }
        }
        notes.push(ExportSpecialNote {
            id: "vram_ctx_kv_downgrade".to_string(),
            severity: "info".to_string(),
            title: "VRAM Guard Context / KV-Cache Step-Down".to_string(),
            summary: "To stay strictly within consumer GPU VRAM (keeping at least 1 GiB free without CPU layer spill), these larger models automatically stepped down context length (32K → 16K/8K) and/or KV-cache precision (f16 → q8_0).".to_string(),
            affected_models: downgraded_ids,
        });
    }

    // 1. 27B Dense VRAM spillover + timeouts under 16 GB VRAM / 256K ctx
    let spillover_ids: Vec<String> = models
        .iter()
        .filter(|m| {
            !m.is_moe
                && m.params_b >= 20.0
                && m.stability.timeout_count >= 15
                && m.vram_peak_gib.is_some_and(|v| v >= 15.0)
        })
        .map(|m| m.model_id.clone())
        .collect();
    if !spillover_ids.is_empty() {
        for m in models.iter_mut() {
            if spillover_ids.contains(&m.model_id) {
                m.note_ids.push("vram_spillover_27b".to_string());
            }
        }
        notes.push(ExportSpecialNote {
            id: "vram_spillover_27b".to_string(),
            severity: "warning".to_string(),
            title: "27B Dense VRAM Spillover on 16 GB Host".to_string(),
            summary: "At 256K context with q8_0 KV cache, 27B dense GGUFs fill the 16 GB VRAM envelope and spill buffers into system GTT/RAM (~12 tok/s decode, 55–96s TTFT at 4K), triggering 31–33 task timeouts per model. Rankings reflect consumer 16 GB usability rather than pure model intelligence; higher-VRAM hardware (24+ GB) removes this bottleneck.".to_string(),
            affected_models: spillover_ids,
        });
    }

    // 2. Models requiring a newer llama.cpp build (when multiple engine versions appear)
    if llama_versions.len() > 1 {
        let mut counts: HashMap<&str, usize> = HashMap::new();
        for m in models.iter() {
            if let Some(v) = m.llama_server_version.as_deref() {
                *counts.entry(v).or_insert(0) += 1;
            }
        }
        let majority_ver = counts
            .into_iter()
            .max_by_key(|(_, c)| *c)
            .map(|(v, _)| v.to_string());
        if let Some(majority_ver) = majority_ver {
            let alt_models: Vec<String> = models
                .iter()
                .filter(|m| {
                    m.llama_server_version
                        .as_deref()
                        .is_some_and(|v| v != majority_ver)
                })
                .map(|m| m.model_id.clone())
                .collect();
            if !alt_models.is_empty() {
                for m in models.iter_mut() {
                    if alt_models.contains(&m.model_id) {
                        m.note_ids.push("newer_llama_cpp_engine".to_string());
                    }
                }
                notes.push(ExportSpecialNote {
                    id: "newer_llama_cpp_engine".to_string(),
                    severity: "info".to_string(),
                    title: "Requires Newer llama.cpp Architecture Support".to_string(),
                    summary: format!(
                        "Executed using a newer `llama-server` build because the baseline host binary ({majority_ver}) did not yet recognize the model architecture (e.g., `inkling2_loop`). All suite tasks, prompts, timeouts, and sandbox conditions remained identical."
                    ),
                    affected_models: alt_models,
                });
            }
        }
    }

    // 3. Extreme Q2 quantization degradation on compact dense models vs sparse MoE resilience
    let q2_dense_ids: Vec<String> = models
        .iter()
        .filter(|m| {
            !m.is_moe && m.params_b <= 12.0 && m.quantization.to_ascii_uppercase().contains("Q2")
        })
        .map(|m| m.model_id.clone())
        .collect();
    if !q2_dense_ids.is_empty() {
        for m in models.iter_mut() {
            if q2_dense_ids.contains(&m.model_id) {
                m.note_ids.push("q2_dense_degradation".to_string());
            }
        }
        notes.push(ExportSpecialNote {
            id: "q2_dense_degradation".to_string(),
            severity: "info".to_string(),
            title: "Sub-3-Bit Quantization Sensitivity on Compact Dense Models".to_string(),
            summary: "Compressing 7B–9B dense weights to Q2 (`UD-Q2_K_XL`) saves ~30–40% VRAM compared to Q4_K_M, but incurs a sharp ~15–16% capability drop on multi-step tool use and instruction adherence. By contrast, 24B–35B sparse MoE models retain strong capability even at IQ2/Q2.".to_string(),
            affected_models: q2_dense_ids,
        });
    }

    // 4. Same-model / same-quant variance across packaging providers (e.g. unsloth vs lmstudio-community)
    let mut groups: BTreeMap<(String, String), Vec<&ExportModelEntry>> = BTreeMap::new();
    for m in models.iter() {
        let key = (
            m.display_name.to_ascii_lowercase(),
            m.quantization.to_ascii_lowercase(),
        );
        groups.entry(key).or_default().push(m);
    }
    let dup_ids: Vec<String> = groups
        .into_values()
        .filter(|g| g.len() > 1)
        .flat_map(|g| g.into_iter().map(|m| m.model_id.clone()))
        .collect();
    if !dup_ids.is_empty() {
        for m in models.iter_mut() {
            if dup_ids.contains(&m.model_id) {
                m.note_ids.push("provider_quant_variance".to_string());
            }
        }
        notes.push(ExportSpecialNote {
            id: "provider_quant_variance".to_string(),
            severity: "info".to_string(),
            title: "Same Quantization Across Different GGUF Publishers".to_string(),
            summary: "Entries sharing the same base model and nominal quant label (e.g., `Q4_K_M` from `unsloth` vs `lmstudio-community`) can still differ noticeably in GGUF tensor mix, importance-matrix (imatrix) calibration, and chat-template formatting, producing measurable score differences.".to_string(),
            affected_models: dup_ids,
        });
    }

    notes
}

fn bytes_to_gib(bytes: u64) -> f64 {
    bytes as f64 / GIB_BYTES
}

fn format_offload_mode(mode: &OffloadMode) -> String {
    match mode {
        OffloadMode::FullGpu => "FullGpu".to_string(),
        OffloadMode::PartialGpu {
            gpu_layers,
            total_layers,
        } => match total_layers {
            Some(tot) => format!("PartialGpu ({gpu_layers}/{tot})"),
            None => format!("PartialGpu ({gpu_layers})"),
        },
        OffloadMode::CpuOnly => "CpuOnly".to_string(),
    }
}

fn format_tool_mode(mode: ToolCallingMode) -> String {
    match mode {
        ToolCallingMode::Native => "Native".to_string(),
        ToolCallingMode::PromptFallback => "PromptFallback".to_string(),
    }
}

fn now_unix_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

/// Atomically serializes `export` as pretty-printed JSON to `path` (sole JSON artifact for Phase 6).
pub fn write_leaderboard_json(export: &LeaderboardExport, path: &Path) -> Result<(), ExportError> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent).map_err(|source| ExportError::Io {
            path: path.to_path_buf(),
            source,
        })?;
    }
    let json_text = serde_json::to_string_pretty(export)?;
    let tmp_path = path.with_extension("json.tmp");
    fs::write(&tmp_path, json_text).map_err(|source| ExportError::Io {
        path: tmp_path.clone(),
        source,
    })?;
    fs::rename(&tmp_path, path).map_err(|source| ExportError::Io {
        path: path.to_path_buf(),
        source,
    })?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::llama_server::ModelLoadReport;
    use crate::runner::{
        MicroBenchEntry, MicroBenchmarkReport, ModelMetadataSnapshot, RuntimeTelemetryReport,
        StabilitySummary, TaskRunResult, TaskRunStatus, model_report_filename,
    };
    use crate::scoring::{InitScoresOptions, init_score_table};
    use crate::telemetry::{
        EffectiveSamplingParams, MemorySnapshot, MemoryTelemetry, ReasoningConfigResolution,
    };
    use crate::tool_protocol::ToolCallingSupport;

    #[test]
    fn clean_display_name_strips_quant_suffix_or_inline_quant() {
        assert_eq!(
            clean_display_name("gemma-4-26B-A4B-it-UD-Q2_K_XL", "UD-Q2_K_XL"),
            "gemma-4-26B-A4B-it"
        );
        assert_eq!(
            clean_display_name("Qwen3.5-4B-Q4_K_M", "Q4_K_M"),
            "Qwen3.5-4B"
        );
        assert_eq!(
            clean_display_name("Ternary-Bonsai-2.5-27B-Q2_0-mtp", "Q2_0"),
            "Ternary-Bonsai-2.5-27B-mtp"
        );
        assert_eq!(
            clean_display_name("custom-model", "unknown"),
            "custom-model"
        );
    }

    #[test]
    fn build_and_write_leaderboard_json_merges_scores_and_telemetry() {
        let cfg =
            AppConfig::load_from_file(&Path::new(env!("CARGO_MANIFEST_DIR")).join("config.ason"))
                .expect("load config.ason");
        let suite = BenchmarkSuite::load_from_file(
            &Path::new(env!("CARGO_MANIFEST_DIR")).join("suite/benchmark_suite.ason"),
            Some(&cfg),
        )
        .expect("load suite");

        let base = std::env::temp_dir().join("asmb_phase6_unit_export");
        let _ = fs::remove_dir_all(&base);
        let runs_dir = base.join("runs");
        fs::create_dir_all(&runs_dir).expect("mkdir runs");

        let model_id = "unsloth/demo-moe-26B-A4B-it-UD-Q2_K_XL";
        let report_file = model_report_filename(model_id);
        let mut recall_map = BTreeMap::new();
        recall_map.insert(8192_u32, 1.0);
        recall_map.insert(16384_u32, 0.92);
        recall_map.insert(32768_u32, 0.85);

        let report = ModelRunReport {
            schema_version: 1,
            run_started_at_unix_secs: 100,
            run_finished_at_unix_secs: 200,
            completed: true,
            suite_id: suite.suite_id.clone(),
            model: ModelMetadataSnapshot {
                id: model_id.to_string(),
                source_name: "lmstudio".to_string(),
                publisher: "unsloth".to_string(),
                repo: "demo-moe-GGUF".to_string(),
                model_stem: "demo-moe-26B-A4B-it-UD-Q2_K_XL".to_string(),
                normalized_model_name: "demo-moe-26b-a4b-it".to_string(),
                quantization: "UD-Q2_K_XL".to_string(),
                total_size_bytes: 10 * 1024 * 1024 * 1024,
                exact_param_count: 25_200_000_000,
                architecture: Some("gemma4".to_string()),
                declared_context_length: Some(262_144),
                block_count: Some(30),
                expert_count: Some(128),
                expert_used_count: Some(8),
                primary_path: PathBuf::from("/tmp/demo.gguf"),
                part_paths: vec![PathBuf::from("/tmp/demo.gguf")],
                associated_mmproj: vec![],
                associated_draft_models: vec![],
                capabilities: ModelCapabilities {
                    has_vision: true,
                    has_audio: false,
                    other_modalities: vec![],
                    has_mmproj_files: true,
                    supports_native_mtp: false,
                    has_draft_model: false,
                    supports_reasoning: true,
                    supports_reasoning_effort: false,
                    default_reasoning_effort: None,
                    reasoning_effort_levels: Vec::new(),
                    supports_tool_calling: true,
                },
                chat_template_mentions_tools: true,
                chat_template_mentions_thinking: true,
            },
            load: ModelLoadReport {
                succeeded: true,
                load_time_ms: Some(1500.0),
                ctx_loaded: Some(32_768),
                offload_mode: Some(OffloadMode::FullGpu),
                gpu_layers_loaded: Some(999),
                kv_cache_type_k: "f16".to_string(),
                kv_cache_type_v: "f16".to_string(),
                flash_attn: true,
                vram_budget_bytes: Some(15 * 1024 * 1024 * 1024),
                vram_total_bytes: Some(16 * 1024 * 1024 * 1024),
                estimated_vram_bytes: Some(13 * 1024 * 1024 * 1024),
                ctx_downgraded: false,
                kv_cache_downgraded: false,
                vram_skipped: false,
                preflight_rejected_steps: vec![],
                attempts: vec![],
                error: None,
            },
            runtime: Some(RuntimeTelemetryReport {
                llama_server_version: Some("build 12359".to_string()),
                effective_sampling: EffectiveSamplingParams::default(),
                thinking_enabled: true,
                reasoning: ReasoningConfigResolution::default(),
                tool_calling: ToolCallingSupport {
                    mode: ToolCallingMode::Native,
                    probe_succeeded: true,
                    probe_detail: "ok".to_string(),
                    template_mentions_tools: true,
                },
                memory: MemoryTelemetry {
                    pre_load: MemorySnapshot::default(),
                    idle_loaded: MemorySnapshot {
                        vram_used_bytes: Some(12 * 1024 * 1024 * 1024),
                        vram_total_bytes: Some(16 * 1024 * 1024 * 1024),
                        system_ram_used_bytes: Some(2 * 1024 * 1024 * 1024),
                        system_ram_total_bytes: Some(32 * 1024 * 1024 * 1024),
                        server_rss_bytes: Some(1024 * 1024 * 1024),
                    },
                    peak: MemorySnapshot {
                        vram_used_bytes: Some(13 * 1024 * 1024 * 1024),
                        vram_total_bytes: Some(16 * 1024 * 1024 * 1024),
                        system_ram_used_bytes: Some(10 * 1024 * 1024 * 1024),
                        system_ram_total_bytes: Some(32 * 1024 * 1024 * 1024),
                        server_rss_bytes: Some(9 * 1024 * 1024 * 1024),
                    },
                    samples_collected: 10,
                },
                task_execution: None,
            }),
            micro_benchmark: Some(MicroBenchmarkReport {
                warmup_runs: 1,
                measured_runs: 3,
                decode_tokens: 256,
                entries: vec![
                    MicroBenchEntry {
                        prompt_tokens_target: 512,
                        decode_tokens_target: 256,
                        skipped_reason: None,
                        prefill_tok_per_sec_mean: Some(1350.0),
                        decode_tok_per_sec_mean: Some(105.0),
                        ttft_ms_mean: Some(375.0),
                        runs: vec![],
                    },
                    MicroBenchEntry {
                        prompt_tokens_target: 4096,
                        decode_tokens_target: 256,
                        skipped_reason: None,
                        prefill_tok_per_sec_mean: Some(1370.0),
                        decode_tok_per_sec_mean: Some(100.5),
                        ttft_ms_mean: Some(2980.0),
                        runs: vec![],
                    },
                ],
            }),
            speculative_benchmark: None,
            context_probes: vec![],
            context_recall_summary: recall_map,
            tasks: suite
                .tasks
                .iter()
                .map(|t| TaskRunResult {
                    task_id: t.id.clone(),
                    category_id: t.category_id.clone(),
                    interaction_mode: t.interaction_mode,
                    status: TaskRunStatus::Completed,
                    error_detail: None,
                    first_turn_ttft_ms: Some(100.0),
                    total_duration_ms: 500.0,
                    total_prompt_tokens: 100,
                    total_completion_tokens: 50,
                    turn_count: 1,
                    malformed_tool_calls: 0,
                    turns: vec![],
                    tool_calls: vec![],
                    final_response: "ok".to_string(),
                    pre_checks: vec![],
                    pre_checks_passed: t.pre_checks.len(),
                    pre_checks_total: t.pre_checks.len(),
                })
                .collect(),
            stability: StabilitySummary {
                tasks_attempted: suite.tasks.len(),
                tasks_completed: suite.tasks.len(),
                ..StabilitySummary::default()
            },
        };
        fs::write(
            runs_dir.join(&report_file),
            ason::ser_to_string(&report).expect("ser report"),
        )
        .expect("write report");

        let manifest = crate::runner::RunManifest {
            schema_version: 1,
            updated_at_unix_secs: 200,
            suite_id: suite.suite_id.clone(),
            models: vec![crate::runner::RunManifestEntry {
                model_id: model_id.to_string(),
                report_file,
                completed: true,
                load_succeeded: true,
                tasks_completed: suite.tasks.len(),
                tasks_attempted: suite.tasks.len(),
            }],
        };
        fs::write(
            runs_dir.join(crate::runner::RUN_MANIFEST_FILENAME),
            ason::ser_to_string(&manifest).expect("ser manifest"),
        )
        .expect("write manifest");

        let table = init_score_table(
            &cfg,
            &suite,
            &runs_dir,
            None,
            &InitScoresOptions {
                seed_from_prechecks: true,
                overwrite_baseline: false,
            },
        )
        .expect("init table");

        let export = build_leaderboard_export(&cfg, &suite, &table, &runs_dir).expect("export");
        assert_eq!(export.benchmark_name, "Anna Small Model Benckmark");
        assert_eq!(export.categories.len(), 18);
        assert_eq!(export.models.len(), 1);
        let m = &export.models[0];
        assert_eq!(m.rank, 1);
        assert_eq!(m.display_name, "demo-moe-26B-A4B-it");
        assert!(m.is_moe);
        assert!(m.capabilities.has_vision);
        assert_eq!(m.group_scores.len(), 3);
        assert_eq!(m.vram_peak_gib, Some(13.0));
        assert_eq!(
            m.speed_512.as_ref().and_then(|s| s.decode_tok_per_sec),
            Some(105.0)
        );
        assert_eq!(m.context_recall.recall_8k, Some(1.0));

        let out_json = base.join("leaderboard.json");
        write_leaderboard_json(&export, &out_json).expect("write json");
        let parsed: LeaderboardExport =
            serde_json::from_str(&fs::read_to_string(&out_json).expect("read json"))
                .expect("parse json");
        assert_eq!(parsed.models[0].model_id, model_id);

        let _ = fs::remove_dir_all(&base);
    }
}
