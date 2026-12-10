//! End-to-end Phase 4 benchmark orchestrator: sequential model runs, micro-benchmarks,
//! long-context recall probes, agentic/scripted multi-turn task execution, and JSON persistence.

use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};
use std::fs;
use std::io::{IsTerminal, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};
use thiserror::Error;

use crate::browser::BrowserConfig;
use crate::config::{AppConfig, ConfigError, VramSkippedModelRecord, VramSkippedModelsFile};
use crate::context_probe::{ContextProbeRunResult, run_context_probes_with_progress};
use crate::discovery::{DiscoveredModel, ModelCapabilities, ModelInventory, read_inventory_ason};
use crate::llama_client::{InterruptReason, LlamaClient, NativeToolCall, ServerChatTemplateCaps};
use crate::llama_server::{
    LlamaServerHandle, ModelLoadReport, OffloadMode, format_candidate_estimate,
    probe_server_cli_capabilities, query_llama_server_version,
};
use crate::mock_http::{MockHttpError, MockHttpServer};
use crate::precheck::{PreCheckResult, evaluate_pre_checks};
use crate::sandbox::{SandboxConfig, TaskWorkspace};
use crate::suite::{BenchmarkSuite, BenchmarkTask, InteractionMode};
use crate::telemetry::{
    EffectiveSamplingParams, MemoryMonitor, MemoryTelemetry, ReasoningConfigResolution,
    SamplingOverridesToSend, capture_memory_snapshot, resolve_reasoning_config,
    resolve_sampling_params, resolve_thinking_enabled,
};
use crate::tool_protocol::{
    ToolCallingMode, ToolCallingSupport, build_fallback_system_prompt, build_openai_tools,
    extract_thinking_and_visible, parse_fallback_tool_calls, parse_native_tool_calls,
    probe_native_tool_calling,
};
use crate::tools::{ToolCallRecord, ToolRuntime};
use crate::vram::{build_vram_aware_load_plan, plan_parallel_task_slots};

/// Errors returned by the Phase 4 benchmark runner.
#[derive(Debug, Error)]
pub enum RunnerError {
    /// Failed to start the local mock HTTP server.
    #[error("mock HTTP server error: {0}")]
    MockHttp(#[from] MockHttpError),

    /// Filesystem error reading/writing run reports or manifest.
    #[error("runner I/O error at {path}: {source}")]
    Io {
        /// File path involved.
        path: PathBuf,
        /// Underlying OS error.
        #[source]
        source: std::io::Error,
    },

    /// ASON serialization/deserialization error.
    #[error("runner ASON error: {0}")]
    Ason(#[from] ason::AsonError),

    /// Configuration or VRAM-skip registry error.
    #[error(transparent)]
    Config(#[from] ConfigError),

    /// Invalid filter or no ready models found.
    #[error("runner validation error: {0}")]
    Validation(String),
}

/// Options controlling an `asmb run` invocation.
#[derive(Debug, Clone)]
pub struct RunOptions {
    /// Substring/ID filters restricting which discovered models are run (empty = all ready).
    pub model_filters: Vec<String>,
    /// Substring/ID filters restricting which tasks are run (empty = all).
    pub task_filters: Vec<String>,
    /// Category ID filters restricting which tasks are run (empty = all).
    pub category_filters: Vec<String>,
    /// Context probe ID filters (empty = all).
    pub probe_filters: Vec<String>,
    /// Skip standardized speed micro-benchmarks.
    pub skip_micro_bench: bool,
    /// Skip optional speculative decoding (MTP/draft) comparison benchmark.
    pub skip_speculative_bench: bool,
    /// Skip long-context effective recall probes.
    pub skip_context_probes: bool,
    /// Skip capability tasks.
    pub skip_tasks: bool,
    /// Skip models whose `<results_dir>/<model_id>.ason` already exists with `completed: true`.
    pub resume: bool,
    /// Print matched models, load plans, and task counts without starting `llama-server`.
    pub dry_run: bool,
    /// Path to immutable fixture templates directory.
    pub fixtures_dir: PathBuf,
    /// Directory where per-model ASON reports and `run_manifest.ason` are written.
    pub results_dir: PathBuf,
    /// Path where VRAM-skipped model records are persisted.
    pub vram_skipped_models_path: PathBuf,
    /// Exact model IDs excluded completely from discovery/execution/reporting.
    pub excluded_model_ids: HashSet<String>,
}

/// Snapshot of static model metadata persisted inside each [`ModelRunReport`].
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ModelMetadataSnapshot {
    /// Discovered model ID (`<publisher>/<model_stem>`).
    pub id: String,
    /// Repository source name.
    pub source_name: String,
    /// Publisher name.
    pub publisher: String,
    /// Repository folder name.
    pub repo: String,
    /// Model filename stem.
    pub model_stem: String,
    /// Normalized model family/name.
    pub normalized_model_name: String,
    /// Quantization label.
    pub quantization: String,
    /// On-disk total size across shards in bytes.
    pub total_size_bytes: u64,
    /// Exact parameter count summed across shards.
    pub exact_param_count: u64,
    /// GGUF architecture string (`qwen35`, `gemma4`, `granite`, etc.).
    pub architecture: Option<String>,
    /// Declared context length from GGUF metadata.
    pub declared_context_length: Option<u64>,
    /// Transformer block/layer count from GGUF metadata.
    pub block_count: Option<u64>,
    /// MoE total experts, if applicable.
    pub expert_count: Option<u64>,
    /// MoE active experts per token, if applicable.
    pub expert_used_count: Option<u64>,
    /// Primary GGUF file path.
    pub primary_path: PathBuf,
    /// All shard paths.
    pub part_paths: Vec<PathBuf>,
    /// Associated multimodal projector paths (disabled during text-only benchmark).
    pub associated_mmproj: Vec<PathBuf>,
    /// Associated speculative draft model paths (`dflash`, `dspark`, `eagle`, `mtp`).
    pub associated_draft_models: Vec<PathBuf>,
    /// Detected multimodal, MTP, reasoning, and tool-calling capabilities.
    pub capabilities: ModelCapabilities,
    /// Static GGUF chat template tool-calling hint.
    pub chat_template_mentions_tools: bool,
    /// Static GGUF chat template thinking hint.
    pub chat_template_mentions_thinking: bool,
}

impl From<&DiscoveredModel> for ModelMetadataSnapshot {
    fn from(m: &DiscoveredModel) -> Self {
        Self {
            id: m.id.clone(),
            source_name: m.source_name.clone(),
            publisher: m.publisher.clone(),
            repo: m.repo.clone(),
            model_stem: m.model_stem.clone(),
            normalized_model_name: m.normalized_model_name.clone(),
            quantization: m.quantization.clone(),
            total_size_bytes: m.total_size_bytes,
            exact_param_count: m.exact_param_count,
            architecture: m.metadata.architecture.clone(),
            declared_context_length: m.metadata.context_length,
            block_count: m.metadata.block_count,
            expert_count: m.metadata.expert_count,
            expert_used_count: m.metadata.expert_used_count,
            primary_path: m.primary_path.clone(),
            part_paths: m.part_paths.clone(),
            associated_mmproj: m.associated_mmproj.clone(),
            associated_draft_models: m.associated_draft_models.clone(),
            capabilities: m.capabilities.clone(),
            chat_template_mentions_tools: m.metadata.chat_template_mentions_tools,
            chat_template_mentions_thinking: m.metadata.chat_template_mentions_thinking,
        }
    }
}

/// Single measured run of the standardized speed micro-benchmark.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct MicroBenchSingleRun {
    /// Actual prompt token count evaluated.
    pub prompt_tokens_actual: u32,
    /// Actual decode token count generated.
    pub decode_tokens_actual: u32,
    /// Wall-clock Time To First Token in milliseconds.
    pub ttft_ms: Option<f64>,
    /// Total duration of the micro-benchmark call in milliseconds.
    pub duration_ms: f64,
    /// Prompt prefill throughput in tokens/sec.
    pub prefill_tok_per_sec: Option<f64>,
    /// Decode throughput in tokens/sec.
    pub decode_tok_per_sec: Option<f64>,
    /// Draft tokens proposed when speculative decoding is active.
    pub draft_tokens_proposed: Option<u64>,
    /// Draft tokens accepted when speculative decoding is active.
    pub draft_tokens_accepted: Option<u64>,
}

/// Speculative decoding mechanism evaluated in the optional short speed comparison.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
pub enum SpeculativeMode {
    /// Built-in Multi-Token Prediction (`--spec-type draft-mtp`).
    NativeMtp,
    /// External DFlash / DSpark draft model.
    DFlash,
    /// External standalone draft model (`--model-draft`).
    DraftModel,
}

/// Independent speculative decoding speed & VRAM comparison measured after main tasks.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct SpeculativeBenchmarkReport {
    /// Speculative decoding mode tested.
    pub mode: SpeculativeMode,
    /// Draft model path used, if external draft model.
    pub draft_model_path: Option<PathBuf>,
    /// Context length loaded during the speculative run.
    pub ctx_loaded_speculative: Option<u32>,
    /// Baseline decode speed (tok/s) at 512 prompt tokens with speculative decoding disabled.
    pub baseline_decode_tok_per_sec: Option<f64>,
    /// Speculative decode speed (tok/s) at 512 prompt tokens.
    pub decode_tok_per_sec_speculative: Option<f64>,
    /// Speedup ratio (`speculative / baseline`).
    pub speedup_x: Option<f64>,
    /// Average draft token acceptance rate in `0.0..=1.0`, if reported by `llama-server`.
    pub draft_accept_rate: Option<f64>,
    /// Idle VRAM delta in bytes compared to baseline (`speculative_idle - baseline_idle`).
    pub vram_delta_bytes: Option<i64>,
    /// Reason if speculative benchmark could not be run or exceeded VRAM budget.
    pub skipped_reason: Option<String>,
    /// Short speculative micro-benchmark measurements.
    pub micro_benchmark: Option<MicroBenchmarkReport>,
}

/// Aggregated micro-benchmark measurements for one fixed prompt length.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct MicroBenchEntry {
    /// Target prompt token length (`512`, `4096`, etc.).
    pub prompt_tokens_target: u32,
    /// Target decode token count.
    pub decode_tokens_target: u32,
    /// Non-`None` if skipped (e.g., `ctx_loaded` too small).
    pub skipped_reason: Option<String>,
    /// Mean prefill throughput across measured runs (tok/s).
    pub prefill_tok_per_sec_mean: Option<f64>,
    /// Mean decode throughput across measured runs (tok/s).
    pub decode_tok_per_sec_mean: Option<f64>,
    /// Mean Time To First Token across measured runs (ms).
    pub ttft_ms_mean: Option<f64>,
    /// Individual measured runs.
    pub runs: Vec<MicroBenchSingleRun>,
}

/// Standardized speed micro-benchmark report for one loaded model.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct MicroBenchmarkReport {
    /// Number of unmeasured warm-up runs executed per prompt length.
    pub warmup_runs: u32,
    /// Number of measured runs executed per prompt length.
    pub measured_runs: u32,
    /// Target decode token length.
    pub decode_tokens: u32,
    /// Per-prompt-length measurements.
    pub entries: Vec<MicroBenchEntry>,
}

/// One model generation turn recorded inside a capability task.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct TurnRecord {
    /// Zero-based sequential model turn index within this task.
    pub turn_index: usize,
    /// Zero-based scripted user turn index (`0` for `user_prompt`, `1+` for `follow_up_prompts`).
    pub scripted_user_turn: usize,
    /// User message delivered immediately before this turn (if this turn started a scripted user turn).
    pub user_prompt_sent: Option<String>,
    /// Wall-clock TTFT for this turn in milliseconds.
    pub ttft_ms: Option<f64>,
    /// Wall-clock duration for this turn in milliseconds.
    pub duration_ms: f64,
    /// Prompt token count reported by `llama-server`.
    pub prompt_tokens: Option<u64>,
    /// Completion token count reported by `llama-server`.
    pub completion_tokens: Option<u64>,
    /// Thinking/reasoning trace extracted from this turn.
    pub reasoning_content: String,
    /// Visible assistant content (after stripping inline thought tags).
    pub visible_content: String,
    /// Raw native tool calls emitted by `llama-server` on this turn.
    pub raw_tool_calls: Vec<NativeToolCall>,
    /// Server finish reason (`"stop"`, `"tool_calls"`, `"length"`).
    pub finish_reason: Option<String>,
    /// Interruption reason if stopped early by timeout or loop guard.
    pub interrupted: Option<InterruptReason>,
    /// Number of malformed tool calls observed on this turn.
    pub malformed_tool_calls: u32,
}

/// Terminal execution status of a capability task.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
pub enum TaskRunStatus {
    /// Task completed normally (assistant delivered final visible response).
    Completed,
    /// Task stopped due to turn or task timeout.
    TimedOut,
    /// Task stopped due to repetition loop guard.
    LoopInterrupted,
    /// Task reached the configured turn cap without a final non-tool response.
    MaxTurnsReached,
    /// Task aborted due to a `llama-server` or workspace error.
    ServerError,
}

/// Complete raw output, tool trace, latency telemetry, and pre-check results for one task.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct TaskRunResult {
    /// Task identifier (`ec_01_weekend_trip_budget`, etc.).
    pub task_id: String,
    /// Category identifier (`everyday_communication`, etc.).
    pub category_id: String,
    /// Task interaction mode.
    pub interaction_mode: InteractionMode,
    /// Terminal execution status.
    pub status: TaskRunStatus,
    /// Optional error detail when `status != Completed`.
    pub error_detail: Option<String>,
    /// TTFT of the first model turn in milliseconds.
    pub first_turn_ttft_ms: Option<f64>,
    /// Total wall-clock task duration in milliseconds (including tool execution).
    pub total_duration_ms: f64,
    /// Sum of reported prompt tokens across turns.
    pub total_prompt_tokens: u64,
    /// Sum of reported completion tokens across turns.
    pub total_completion_tokens: u64,
    /// Total number of model turns executed.
    pub turn_count: usize,
    /// Total malformed tool calls observed across all turns.
    pub malformed_tool_calls: u32,
    /// Chronological per-turn transcript.
    pub turns: Vec<TurnRecord>,
    /// Chronological sandboxed tool execution trace.
    pub tool_calls: Vec<ToolCallRecord>,
    /// Final visible assistant response evaluated against response pre-checks.
    pub final_response: String,
    /// Results of all automated objective pre-checks.
    pub pre_checks: Vec<PreCheckResult>,
    /// Count of passed pre-checks.
    pub pre_checks_passed: usize,
    /// Total pre-checks evaluated.
    pub pre_checks_total: usize,
}

/// Aggregated stability and fault-tolerance counters across all tasks for one model.
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq, Eq)]
pub struct StabilitySummary {
    /// Total tasks attempted.
    pub tasks_attempted: usize,
    /// Tasks finishing with [`TaskRunStatus::Completed`].
    pub tasks_completed: usize,
    /// Tasks interrupted by timeout.
    pub timeout_count: usize,
    /// Tasks interrupted by repetition loop guard.
    pub loop_interruption_count: usize,
    /// Tasks reaching max turns without final response.
    pub max_turns_reached_count: usize,
    /// Tasks failing with server or sandbox error.
    pub server_error_count: usize,
    /// Total malformed tool calls observed across all tasks.
    pub malformed_tool_call_count: u32,
}

/// Execution concurrency, per-slot context, and memory telemetry for capability tasks.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct TaskExecutionTelemetry {
    /// Number of concurrent `llama-server` slots (`-np`) actually used for capability tasks (`1` = serial).
    pub parallel_slots: u32,
    /// Effective per-slot context window in tokens during capability task execution.
    pub slot_ctx: u32,
    /// Total KV-cache context window in tokens across all slots during capability task execution.
    pub total_ctx: u32,
    /// Whether `llama-server` was reloaded specifically for Phase B capability task execution.
    pub reloaded: bool,
    /// Reload wall time in milliseconds when `reloaded` is `true` (`None` when tasks ran inline on the Phase A baseline server or fallback reload failed).
    pub load_time_ms: Option<f64>,
    /// Memory telemetry (`pre_load`, `idle_loaded`, `peak`, `samples_collected`) sampled on the reloaded Phase B server (`None` when `reloaded` is `false`, since `runtime.memory` already covers inline serial tasks, or when fallback reload failed).
    pub memory: Option<MemoryTelemetry>,
}

/// Runtime metadata and telemetry collected while a model is loaded.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct RuntimeTelemetryReport {
    /// `llama-server --version` banner.
    pub llama_server_version: Option<String>,
    /// Effective sampling parameters merged with `/props` defaults.
    pub effective_sampling: EffectiveSamplingParams,
    /// Whether thinking/reasoning mode was enabled for this run.
    pub thinking_enabled: bool,
    /// Resolved reasoning effort and thinking token budget configuration.
    #[serde(default)]
    pub reasoning: ReasoningConfigResolution,
    /// Probed native vs. prompt-fallback tool-calling support.
    pub tool_calling: ToolCallingSupport,
    /// Pre-load, idle loaded, and peak memory usage sampled on the Phase A single-slot (`-np 1`) server.
    pub memory: MemoryTelemetry,
    /// Capability-task concurrency, per-slot context, and reloaded-phase memory telemetry (`None` when tasks were skipped or absent in legacy reports).
    #[serde(default)]
    pub task_execution: Option<TaskExecutionTelemetry>,
}

/// Complete Phase 4 benchmark output persisted per model at `<results_dir>/<sanitized_id>.ason`.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ModelRunReport {
    /// Report schema version (currently `1`).
    pub schema_version: u32,
    /// UNIX timestamp when this model run started.
    pub run_started_at_unix_secs: u64,
    /// UNIX timestamp when this model run finished.
    pub run_finished_at_unix_secs: u64,
    /// Whether the runner completed all requested sections for this model.
    pub completed: bool,
    /// Suite identifier (`asmb-v2`).
    pub suite_id: String,
    /// Static model metadata snapshot.
    pub model: ModelMetadataSnapshot,
    /// Model loading and OOM fallback report.
    pub load: ModelLoadReport,
    /// Runtime telemetry (present whenever `load.succeeded == true`).
    pub runtime: Option<RuntimeTelemetryReport>,
    /// Standardized speed micro-benchmark results (if not skipped and loaded).
    pub micro_benchmark: Option<MicroBenchmarkReport>,
    /// Optional speculative decoding (MTP/draft) speed & VRAM comparison.
    pub speculative_benchmark: Option<SpeculativeBenchmarkReport>,
    /// Long-context effective recall probe results.
    pub context_probes: Vec<ContextProbeRunResult>,
    /// Mean recall score `[0.0, 1.0]` grouped by target context length (`8192`, `16384`, `32768`).
    pub context_recall_summary: BTreeMap<u32, f64>,
    /// Capability task execution records.
    pub tasks: Vec<TaskRunResult>,
    /// Aggregated stability counters across `tasks`.
    pub stability: StabilitySummary,
}

/// Manifest entry indexing one model report inside `<results_dir>/run_manifest.ason`.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct RunManifestEntry {
    /// Model identifier (`<publisher>/<model_stem>`).
    pub model_id: String,
    /// Report filename relative to `results_dir`.
    pub report_file: String,
    /// Whether the model run completed.
    pub completed: bool,
    /// Whether model loading succeeded.
    pub load_succeeded: bool,
    /// Tasks completed with `TaskRunStatus::Completed`.
    pub tasks_completed: usize,
    /// Total tasks attempted.
    pub tasks_attempted: usize,
}

/// Top-level manifest written to `<results_dir>/run_manifest.ason`.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct RunManifest {
    /// Manifest schema version (currently `1`).
    pub schema_version: u32,
    /// UNIX epoch timestamp of last update.
    pub updated_at_unix_secs: u64,
    /// Benchmark suite identifier.
    pub suite_id: String,
    /// Ordered list of model entries processed or resumed.
    pub models: Vec<RunManifestEntry>,
}

/// Filename of the Phase 4 run manifest inside `results_dir`.
pub const RUN_MANIFEST_FILENAME: &str = "run_manifest.ason";

/// Converts a model ID into a portable, flat ASON filename stem.
pub fn sanitize_model_id(model_id: &str) -> String {
    model_id.replace(['/', '\\', ':'], "__").replace(' ', "_")
}

/// Returns the standardized per-model report filename (`<sanitized_id>.ason`).
pub fn model_report_filename(model_id: &str) -> String {
    format!("{}.ason", sanitize_model_id(model_id))
}

/// Selects ready models from `inventory` matching optional substring filters while
/// silently ignoring any model IDs present in `excluded_model_ids`.
pub fn select_models<'a>(
    inventory: &'a ModelInventory,
    filters: &[String],
    excluded_model_ids: &HashSet<String>,
) -> Vec<&'a DiscoveredModel> {
    inventory
        .models
        .iter()
        .filter(|m| m.ready_for_benchmark && !excluded_model_ids.contains(&m.id))
        .filter(|m| {
            if filters.is_empty() {
                return true;
            }
            let id_low = m.id.to_ascii_lowercase();
            let stem_low = m.model_stem.to_ascii_lowercase();
            filters.iter().any(|f| {
                let fl = f.to_ascii_lowercase();
                id_low.contains(&fl) || stem_low.contains(&fl)
            })
        })
        .collect()
}

/// Selects tasks from `suite` matching optional task ID and category filters.
pub fn select_tasks<'a>(
    suite: &'a BenchmarkSuite,
    task_filters: &[String],
    category_filters: &[String],
) -> Vec<&'a BenchmarkTask> {
    suite
        .tasks
        .iter()
        .filter(|t| {
            if !category_filters.is_empty()
                && !category_filters
                    .iter()
                    .any(|c| t.category_id.eq_ignore_ascii_case(c))
            {
                return false;
            }
            if !task_filters.is_empty()
                && !task_filters
                    .iter()
                    .any(|f| t.id.to_ascii_lowercase().contains(&f.to_ascii_lowercase()))
            {
                return false;
            }
            true
        })
        .collect()
}

/// Runs the full Phase 4 benchmark pipeline across all selected models.
pub fn run_benchmark(
    config: &AppConfig,
    inventory: &ModelInventory,
    suite: &BenchmarkSuite,
    options: &RunOptions,
) -> Result<RunManifest, RunnerError> {
    let models = select_models(
        inventory,
        &options.model_filters,
        &options.excluded_model_ids,
    );
    if models.is_empty() {
        return Err(RunnerError::Validation(
            "no ready models matched the selection filters".to_string(),
        ));
    }

    let tasks = if options.skip_tasks {
        Vec::new()
    } else {
        select_tasks(suite, &options.task_filters, &options.category_filters)
    };
    let probe_count = if options.skip_context_probes {
        0
    } else {
        suite
            .context_probes
            .iter()
            .filter(|p| {
                options.probe_filters.is_empty()
                    || options
                        .probe_filters
                        .iter()
                        .any(|f| p.id.contains(f.as_str()))
            })
            .count()
    };

    if options.dry_run {
        let pre_load = capture_memory_snapshot(None);
        println!(
            "Dry run: {} model(s), {} task(s), {} context probe(s), micro_bench={}, spec_bench={}",
            models.len(),
            tasks.len(),
            probe_count,
            !options.skip_micro_bench,
            !options.skip_speculative_bench && config.llama_cpp.enable_speculative_benchmark
        );
        for m in &models {
            let plan = build_vram_aware_load_plan(m, &config.llama_cpp, &pre_load);
            let thinking = resolve_thinking_enabled(m, &config.runtime);
            let reasoning = resolve_reasoning_config(m, None, &config.runtime, thinking);
            let effort_label = if !reasoning.effort_supported {
                "-".to_string()
            } else if let Some(ref applied) = reasoning.effort_applied {
                format!(
                    "{applied}(def={})",
                    reasoning.effort_default.as_deref().unwrap_or("?")
                )
            } else {
                format!(
                    "default({})",
                    reasoning.effort_default.as_deref().unwrap_or("?")
                )
            };
            let budget_label = reasoning
                .reasoning_budget_tokens
                .map_or_else(|| "none".to_string(), |b| b.to_string());
            let mut tags = Vec::new();
            if m.capabilities.has_vision {
                tags.push("Vision(disabled)");
            }
            if m.capabilities.has_audio {
                tags.push("Audio(disabled)");
            }
            if m.capabilities.supports_native_mtp {
                tags.push("MTP");
            }
            if m.capabilities.has_draft_model {
                tags.push("Draft");
            }
            if let Some(first) = plan.eligible_candidates.first() {
                let (task_slots, slot_ctx) = plan_parallel_task_slots(
                    m,
                    &config.llama_cpp,
                    first.ctx_requested,
                    &first.kv_cache_type_k,
                    &first.kv_cache_type_v,
                    config.runtime.max_parallel_tasks,
                    &pre_load,
                );
                println!(
                    "  - {:<44} quant={:<10} first={} eligible={} task_slots={}@{} thinking={} effort={} budget={} tags={:?}",
                    m.id,
                    m.quantization,
                    format_candidate_estimate(first),
                    plan.eligible_candidates.len(),
                    task_slots,
                    slot_ctx,
                    thinking,
                    effort_label,
                    budget_label,
                    tags
                );
            } else {
                let min_est = plan
                    .min_estimated_vram_bytes
                    .map(|b| format!("{:.2} GiB", b as f64 / (1024.0 * 1024.0 * 1024.0)))
                    .unwrap_or_else(|| "?".to_string());
                println!(
                    "  - {:<44} quant={:<10} [VRAM-SKIP] min_est={} > budget",
                    m.id, m.quantization, min_est
                );
            }
        }
        return Ok(RunManifest {
            schema_version: 1,
            updated_at_unix_secs: now_unix_secs(),
            suite_id: suite.suite_id.clone(),
            models: Vec::new(),
        });
    }

    fs::create_dir_all(&options.results_dir).map_err(|source| RunnerError::Io {
        path: options.results_dir.clone(),
        source,
    })?;

    let mut vram_skipped_reg =
        VramSkippedModelsFile::load_optional(&options.vram_skipped_models_path)?;
    let mock_server = Arc::new(MockHttpServer::start()?);
    let llama_version = query_llama_server_version(&config.llama_cpp.server_bin);
    let mut manifest_entries = Vec::new();

    for (m_idx, model) in models.iter().enumerate() {
        let filename = model_report_filename(&model.id);
        let report_path = options.results_dir.join(&filename);

        if options.resume
            && report_path.is_file()
            && let Ok(existing_raw) = fs::read_to_string(&report_path)
            && let Ok(existing) = ason::de_from_str::<ModelRunReport>(&existing_raw)
        {
            if resumable_completed_report(&existing, &suite.suite_id) {
                println!(
                    "[{}/{}] Skipping completed model (resume): {}",
                    m_idx + 1,
                    models.len(),
                    model.id
                );
                manifest_entries.push(RunManifestEntry {
                    model_id: model.id.clone(),
                    report_file: filename,
                    completed: true,
                    load_succeeded: existing.load.succeeded,
                    tasks_completed: existing.stability.tasks_completed,
                    tasks_attempted: existing.stability.tasks_attempted,
                });
                continue;
            }
            if existing.completed {
                println!(
                    "[{}/{}] Ignoring completed report for {} (suite mismatch: existing='{}' != current='{}')",
                    m_idx + 1,
                    models.len(),
                    model.id,
                    existing.suite_id,
                    suite.suite_id
                );
            }
        }

        println!(
            "\n[{}/{}] Benchmarking model: {} ({})",
            m_idx + 1,
            models.len(),
            model.id,
            model.quantization
        );
        let report = run_single_model(
            config,
            suite,
            model,
            &tasks,
            &mock_server,
            llama_version.as_deref(),
            options,
        );

        if report.load.vram_skipped {
            let mut attempted_steps = report.load.preflight_rejected_steps.clone();
            for att in &report.load.attempts {
                attempted_steps.push(format!(
                    "{}/{}-{}: {}",
                    att.ctx_requested,
                    att.kv_cache_type_k,
                    att.kv_cache_type_v,
                    att.error_summary.as_deref().unwrap_or("failed")
                ));
            }
            vram_skipped_reg.upsert(VramSkippedModelRecord {
                model_id: model.id.clone(),
                quantization: model.quantization.clone(),
                total_size_bytes: model.total_size_bytes,
                vram_total_bytes: report.load.vram_total_bytes,
                vram_budget_bytes: report.load.vram_budget_bytes.unwrap_or(0),
                min_estimated_vram_bytes: report.load.estimated_vram_bytes,
                reason: report
                    .load
                    .error
                    .clone()
                    .unwrap_or_else(|| "exceeded VRAM budget".to_string()),
                attempted_steps,
                recorded_at_unix_secs: now_unix_secs(),
            });
            vram_skipped_reg.save_atomic(&options.vram_skipped_models_path)?;
            println!(
                "  [vram-skipped] {} recorded in {} (excluded from scoring/reports)",
                model.id,
                options.vram_skipped_models_path.display()
            );
            continue;
        }

        if report.load.succeeded && vram_skipped_reg.remove_model(&model.id) {
            vram_skipped_reg.save_atomic(&options.vram_skipped_models_path)?;
        }

        write_ason_atomic(&report_path, &report)?;

        manifest_entries.push(RunManifestEntry {
            model_id: model.id.clone(),
            report_file: filename,
            completed: report.completed,
            load_succeeded: report.load.succeeded,
            tasks_completed: report.stability.tasks_completed,
            tasks_attempted: report.stability.tasks_attempted,
        });

        let manifest = RunManifest {
            schema_version: 1,
            updated_at_unix_secs: now_unix_secs(),
            suite_id: suite.suite_id.clone(),
            models: manifest_entries.clone(),
        };
        write_ason_atomic(&options.results_dir.join(RUN_MANIFEST_FILENAME), &manifest)?;
    }

    let manifest = RunManifest {
        schema_version: 1,
        updated_at_unix_secs: now_unix_secs(),
        suite_id: suite.suite_id.clone(),
        models: manifest_entries,
    };
    write_ason_atomic(&options.results_dir.join(RUN_MANIFEST_FILENAME), &manifest)?;
    Ok(manifest)
}

/// Benchmarks one [`DiscoveredModel`] end-to-end against a newly launched `llama-server`,
/// or delegates directly to [`run_against_client`] when testing with an external server.
fn run_single_model(
    config: &AppConfig,
    suite: &BenchmarkSuite,
    model: &DiscoveredModel,
    tasks: &[&BenchmarkTask],
    mock_server: &Arc<MockHttpServer>,
    llama_version: Option<&str>,
    options: &RunOptions,
) -> ModelRunReport {
    let started_unix = now_unix_secs();
    let handle = match LlamaServerHandle::launch_with_fallback(model, config) {
        Ok(h) => h,
        Err(failed_load) => {
            println!(
                "  [load-failed] {} -> {}",
                model.id,
                failed_load.error.as_deref().unwrap_or("unknown error")
            );
            return ModelRunReport {
                schema_version: 1,
                run_started_at_unix_secs: started_unix,
                run_finished_at_unix_secs: now_unix_secs(),
                completed: true,
                suite_id: suite.suite_id.clone(),
                model: ModelMetadataSnapshot::from(model),
                load: *failed_load,
                runtime: None,
                micro_benchmark: None,
                speculative_benchmark: None,
                context_probes: Vec::new(),
                context_recall_summary: BTreeMap::new(),
                tasks: Vec::new(),
                stability: StabilitySummary::default(),
            };
        }
    };

    let ctx_loaded = handle.load_report().ctx_loaded.unwrap_or(8192);
    let kv_k = handle.load_report().kv_cache_type_k.clone();
    let kv_v = handle.load_report().kv_cache_type_v.clone();
    let baseline_idle_vram = handle.idle_loaded_memory().vram_used_bytes;
    println!(
        "  [loaded] ctx={}, offload={:?}, kv=({}/{}), load_time={:.0} ms",
        ctx_loaded,
        handle.load_report().offload_mode,
        kv_k,
        kv_v,
        handle.load_report().load_time_ms.unwrap_or(0.0)
    );

    let (planned_slots, planned_slot_ctx) = if options.skip_tasks || tasks.len() <= 1 {
        (1, ctx_loaded)
    } else {
        plan_parallel_task_slots(
            model,
            &config.llama_cpp,
            ctx_loaded,
            &kv_k,
            &kv_v,
            config.runtime.max_parallel_tasks.min(tasks.len() as u32),
            handle.pre_load_memory(),
        )
    };

    let monitor = MemoryMonitor::start(
        handle.pre_load_memory().clone(),
        handle.idle_loaded_memory().clone(),
        handle.pid(),
    );

    let (mut report, sampling_to_send) = run_against_client_internal(
        handle.client(),
        handle.load_report().clone(),
        handle.props().default_sampling.clone(),
        Some(&handle.props().chat_template_caps),
        config,
        suite,
        model,
        tasks,
        mock_server,
        llama_version,
        options,
        started_unix,
        !options.skip_tasks && planned_slots <= 1,
    );

    let memory = monitor.stop();
    if let Some(rt) = report.runtime.as_mut() {
        rt.memory = memory;
    }

    // Explicitly drop baseline handle before parallel task reload or speculative comparison.
    drop(handle);

    if planned_slots > 1 && !options.skip_tasks && !tasks.is_empty() {
        let thinking_enabled = report
            .runtime
            .as_ref()
            .is_some_and(|rt| rt.thinking_enabled);
        let reasoning_cfg = report
            .runtime
            .as_ref()
            .map(|rt| rt.reasoning.clone())
            .unwrap_or_default();
        let tool_mode = report
            .runtime
            .as_ref()
            .map_or(ToolCallingMode::PromptFallback, |rt| rt.tool_calling.mode);

        show_tty_status_locked(&format!(
            "  [running] reloading with -np {planned_slots} (slot_ctx={planned_slot_ctx}) for parallel tasks..."
        ));
        let (task_results, task_exec) = match LlamaServerHandle::launch_for_parallel_tasks(
            model,
            config,
            planned_slot_ctx,
            planned_slots,
            &kv_k,
            &kv_v,
        ) {
            Ok((par_handle, actual_slots, actual_slot_ctx)) => {
                clear_tty_status_locked();
                let par_load_time = par_handle.load_report().load_time_ms;
                let par_total_ctx = par_handle
                    .load_report()
                    .ctx_loaded
                    .unwrap_or_else(|| actual_slot_ctx.saturating_mul(actual_slots));
                println_locked(&format!(
                    "  [parallel-tasks] slots={}, slot_ctx={}, total_ctx={}, load_time={:.0} ms",
                    actual_slots,
                    actual_slot_ctx,
                    par_total_ctx,
                    par_load_time.unwrap_or(0.0)
                ));
                let par_monitor = MemoryMonitor::start(
                    par_handle.pre_load_memory().clone(),
                    par_handle.idle_loaded_memory().clone(),
                    par_handle.pid(),
                );
                let res = execute_tasks_with_parallelism(
                    par_handle.client(),
                    suite,
                    tasks,
                    config,
                    &sampling_to_send,
                    &reasoning_cfg,
                    thinking_enabled,
                    tool_mode,
                    mock_server,
                    &options.fixtures_dir,
                    actual_slots,
                );
                let par_memory = par_monitor.stop();
                drop(par_handle);
                (
                    res,
                    TaskExecutionTelemetry {
                        parallel_slots: actual_slots,
                        slot_ctx: actual_slot_ctx,
                        total_ctx: par_total_ctx,
                        reloaded: true,
                        load_time_ms: par_load_time,
                        memory: Some(par_memory),
                    },
                )
            }
            Err(err) => {
                clear_tty_status_locked();
                println_locked(&format!(
                    "  [parallel-tasks] parallel launch failed ({err}); falling back to single-slot baseline"
                ));
                match LlamaServerHandle::launch_with_fallback(model, config) {
                    Ok(fb_handle) => {
                        let fb_ctx = fb_handle.load_report().ctx_loaded.unwrap_or(ctx_loaded);
                        let fb_load_time = fb_handle.load_report().load_time_ms;
                        let fb_monitor = MemoryMonitor::start(
                            fb_handle.pre_load_memory().clone(),
                            fb_handle.idle_loaded_memory().clone(),
                            fb_handle.pid(),
                        );
                        let res = execute_tasks_with_parallelism(
                            fb_handle.client(),
                            suite,
                            tasks,
                            config,
                            &sampling_to_send,
                            &reasoning_cfg,
                            thinking_enabled,
                            tool_mode,
                            mock_server,
                            &options.fixtures_dir,
                            1,
                        );
                        let fb_memory = fb_monitor.stop();
                        drop(fb_handle);
                        (
                            res,
                            TaskExecutionTelemetry {
                                parallel_slots: 1,
                                slot_ctx: fb_ctx,
                                total_ctx: fb_ctx,
                                reloaded: true,
                                load_time_ms: fb_load_time,
                                memory: Some(fb_memory),
                            },
                        )
                    }
                    Err(fb_err) => {
                        let msg = fb_err
                            .error
                            .unwrap_or_else(|| "fallback relaunch failed".to_string());
                        let err_results = tasks
                            .iter()
                            .map(|t| TaskRunResult {
                                task_id: t.id.clone(),
                                category_id: t.category_id.clone(),
                                interaction_mode: t.interaction_mode,
                                status: TaskRunStatus::ServerError,
                                error_detail: Some(msg.clone()),
                                first_turn_ttft_ms: None,
                                total_duration_ms: 0.0,
                                total_prompt_tokens: 0,
                                total_completion_tokens: 0,
                                turn_count: 0,
                                malformed_tool_calls: 0,
                                turns: Vec::new(),
                                tool_calls: Vec::new(),
                                final_response: String::new(),
                                pre_checks: Vec::new(),
                                pre_checks_passed: 0,
                                pre_checks_total: t.pre_checks.len(),
                            })
                            .collect();
                        (
                            err_results,
                            TaskExecutionTelemetry {
                                parallel_slots: 1,
                                slot_ctx: ctx_loaded,
                                total_ctx: ctx_loaded,
                                reloaded: true,
                                load_time_ms: None,
                                memory: None,
                            },
                        )
                    }
                }
            }
        };
        if let Some(rt) = report.runtime.as_mut() {
            rt.task_execution = Some(task_exec);
        }
        report.stability = summarize_stability(&task_results);
        report.tasks = task_results;
    }

    if !options.skip_speculative_bench
        && config.llama_cpp.enable_speculative_benchmark
        && (model.capabilities.supports_native_mtp || !model.associated_draft_models.is_empty())
    {
        let spec_len = speculative_prompt_length(config);
        let baseline_decode = report
            .micro_benchmark
            .as_ref()
            .and_then(|mb| {
                mb.entries
                    .iter()
                    .find(|e| e.prompt_tokens_target == spec_len)
            })
            .and_then(|e| e.decode_tok_per_sec_mean);
        report.speculative_benchmark = Some(run_speculative_benchmark(
            config,
            model,
            ctx_loaded,
            &kv_k,
            &kv_v,
            baseline_decode,
            baseline_idle_vram,
        ));
    }

    report.run_finished_at_unix_secs = now_unix_secs();
    report
}

fn run_speculative_benchmark(
    config: &AppConfig,
    model: &DiscoveredModel,
    ctx_req: u32,
    kv_k: &str,
    kv_v: &str,
    baseline_decode_512: Option<f64>,
    baseline_idle_vram: Option<u64>,
) -> SpeculativeBenchmarkReport {
    let cli_caps = probe_server_cli_capabilities(&config.llama_cpp.server_bin);
    let (mode, spec_type_arg, draft_path): (SpeculativeMode, Option<&str>, Option<&Path>) =
        if model.capabilities.supports_native_mtp {
            let flag = if cli_caps.supports_spec_draft_mtp {
                Some("draft-mtp")
            } else {
                None
            };
            (SpeculativeMode::NativeMtp, flag, None)
        } else if let Some(dp) = model.associated_draft_models.first() {
            let dname = dp
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or_default()
                .to_ascii_lowercase();
            if dname.contains("dflash") {
                (
                    SpeculativeMode::DFlash,
                    cli_caps
                        .supports_spec_draft_dflash
                        .then_some("draft-dflash"),
                    Some(dp.as_path()),
                )
            } else if dname.contains("dspark") {
                (
                    SpeculativeMode::DFlash,
                    cli_caps
                        .supports_spec_draft_dspark
                        .then_some("draft-dspark"),
                    Some(dp.as_path()),
                )
            } else if dname.contains("eagle") {
                (
                    SpeculativeMode::DraftModel,
                    cli_caps
                        .supports_spec_draft_eagle3
                        .then_some("draft-eagle3"),
                    Some(dp.as_path()),
                )
            } else if dname.starts_with("mtp") || dname.contains("-mtp") || dname.contains("_mtp") {
                (
                    SpeculativeMode::NativeMtp,
                    cli_caps.supports_spec_draft_mtp.then_some("draft-mtp"),
                    Some(dp.as_path()),
                )
            } else {
                (SpeculativeMode::DraftModel, None, Some(dp.as_path()))
            }
        } else {
            return SpeculativeBenchmarkReport {
                mode: SpeculativeMode::NativeMtp,
                draft_model_path: None,
                ctx_loaded_speculative: None,
                baseline_decode_tok_per_sec: baseline_decode_512,
                decode_tok_per_sec_speculative: None,
                speedup_x: None,
                draft_accept_rate: None,
                vram_delta_bytes: None,
                skipped_reason: Some("no MTP or draft model detected".to_string()),
                micro_benchmark: None,
            };
        };

    let spec_len = speculative_prompt_length(config);
    show_tty_status(&format!(
        "  [running] spec-bench ({mode:?}, {spec_len} tok)..."
    ));
    let handle = match LlamaServerHandle::launch_speculative(
        model,
        config,
        ctx_req,
        kv_k,
        kv_v,
        spec_type_arg,
        draft_path,
    ) {
        Ok(h) => h,
        Err(reason) => {
            clear_tty_status();
            println!("  [spec-bench] skipped ({mode:?}): {reason}");
            return SpeculativeBenchmarkReport {
                mode,
                draft_model_path: draft_path.map(Path::to_path_buf),
                ctx_loaded_speculative: None,
                baseline_decode_tok_per_sec: baseline_decode_512,
                decode_tok_per_sec_speculative: None,
                speedup_x: None,
                draft_accept_rate: None,
                vram_delta_bytes: None,
                skipped_reason: Some(reason),
                micro_benchmark: None,
            };
        }
    };

    let spec_ctx = handle.load_report().ctx_loaded.unwrap_or(ctx_req);
    let spec_idle_vram = handle.idle_loaded_memory().vram_used_bytes;
    let vram_delta_bytes = match (spec_idle_vram, baseline_idle_vram) {
        (Some(s), Some(b)) => Some(s as i64 - b as i64),
        _ => None,
    };

    let mb =
        run_micro_benchmark_with_lengths(handle.client(), config, spec_ctx, &[spec_len], false);
    drop(handle);

    let spec_decode_512 = mb
        .entries
        .iter()
        .find(|e| e.prompt_tokens_target == spec_len)
        .and_then(|e| e.decode_tok_per_sec_mean);
    let speedup_x = match (spec_decode_512, baseline_decode_512) {
        (Some(s), Some(b)) if b > 0.0 => Some(s / b),
        _ => None,
    };

    let mut total_proposed = 0_u64;
    let mut total_accepted = 0_u64;
    for entry in &mb.entries {
        for run in &entry.runs {
            if let (Some(p), Some(a)) = (run.draft_tokens_proposed, run.draft_tokens_accepted) {
                total_proposed = total_proposed.saturating_add(p);
                total_accepted = total_accepted.saturating_add(a);
            }
        }
    }
    let draft_accept_rate = if total_proposed > 0 {
        Some(total_accepted as f64 / total_proposed as f64)
    } else {
        None
    };

    clear_tty_status();
    println!(
        "  [spec-bench] {:?}: decode={:.1} tok/s, speedup={:.2}x, accept_rate={}",
        mode,
        spec_decode_512.unwrap_or(0.0),
        speedup_x.unwrap_or(0.0),
        draft_accept_rate
            .map(|r| format!("{:.1}%", r * 100.0))
            .unwrap_or_else(|| "n/a".to_string())
    );

    SpeculativeBenchmarkReport {
        mode,
        draft_model_path: draft_path.map(Path::to_path_buf),
        ctx_loaded_speculative: Some(spec_ctx),
        baseline_decode_tok_per_sec: baseline_decode_512,
        decode_tok_per_sec_speculative: spec_decode_512,
        speedup_x,
        draft_accept_rate,
        vram_delta_bytes,
        skipped_reason: None,
        micro_benchmark: Some(mb),
    }
}

/// Runs telemetry resolution, native tool probe, micro-benchmark, context probes, and tasks
/// against any live `LlamaClient` (used both by real `llama-server` runs and integration tests).
#[allow(clippy::too_many_arguments)]
pub fn run_against_client(
    client: &LlamaClient,
    load_report: ModelLoadReport,
    server_defaults: crate::llama_client::ServerSamplingDefaults,
    config: &AppConfig,
    suite: &BenchmarkSuite,
    model: &DiscoveredModel,
    tasks: &[&BenchmarkTask],
    mock_server: &Arc<MockHttpServer>,
    llama_version: Option<&str>,
    options: &RunOptions,
    started_unix: u64,
) -> ModelRunReport {
    run_against_client_with_caps(
        client,
        load_report,
        server_defaults,
        None,
        config,
        suite,
        model,
        tasks,
        mock_server,
        llama_version,
        options,
        started_unix,
    )
}

/// Variant of [`run_against_client`] that also accepts live `GET /props` `chat_template_caps`.
#[allow(clippy::too_many_arguments)]
pub fn run_against_client_with_caps(
    client: &LlamaClient,
    load_report: ModelLoadReport,
    server_defaults: crate::llama_client::ServerSamplingDefaults,
    live_caps: Option<&ServerChatTemplateCaps>,
    config: &AppConfig,
    suite: &BenchmarkSuite,
    model: &DiscoveredModel,
    tasks: &[&BenchmarkTask],
    mock_server: &Arc<MockHttpServer>,
    llama_version: Option<&str>,
    options: &RunOptions,
    started_unix: u64,
) -> ModelRunReport {
    run_against_client_internal(
        client,
        load_report,
        server_defaults,
        live_caps,
        config,
        suite,
        model,
        tasks,
        mock_server,
        llama_version,
        options,
        started_unix,
        true,
    )
    .0
}

#[allow(clippy::too_many_arguments)]
fn run_against_client_internal(
    client: &LlamaClient,
    load_report: ModelLoadReport,
    server_defaults: crate::llama_client::ServerSamplingDefaults,
    live_caps: Option<&ServerChatTemplateCaps>,
    config: &AppConfig,
    suite: &BenchmarkSuite,
    model: &DiscoveredModel,
    tasks: &[&BenchmarkTask],
    mock_server: &Arc<MockHttpServer>,
    llama_version: Option<&str>,
    options: &RunOptions,
    started_unix: u64,
    run_tasks: bool,
) -> (ModelRunReport, SamplingOverridesToSend) {
    let ctx_loaded = load_report.ctx_loaded.unwrap_or(8192);
    let (effective_sampling, thinking_enabled, sampling_to_send) =
        resolve_sampling_params(model, &server_defaults, &config.runtime);
    let reasoning = resolve_reasoning_config(model, live_caps, &config.runtime, thinking_enabled);

    let turn_timeout = Duration::from_secs(config.runtime.turn_timeout_secs);
    show_tty_status("  [running] probe (native tool calling)...");
    let tool_calling = probe_native_tool_calling(
        client,
        suite,
        model,
        &sampling_to_send,
        Some(&reasoning),
        thinking_enabled,
        turn_timeout,
    );
    clear_tty_status();
    let effort_summary = if reasoning.effort_supported {
        format!(
            "{} [{}]",
            reasoning.effort_applied.as_deref().unwrap_or("default"),
            reasoning.effort_note
        )
    } else {
        "n/a".to_string()
    };
    let budget_summary = reasoning
        .reasoning_budget_tokens
        .map_or_else(|| "unlimited".to_string(), |b| b.to_string());
    println!(
        "  [probe] thinking={}, effort={}, budget={}, tool_calling={:?} ({})",
        thinking_enabled,
        effort_summary,
        budget_summary,
        tool_calling.mode,
        tool_calling.probe_detail
    );

    let micro_benchmark = if options.skip_micro_bench {
        None
    } else {
        Some(run_micro_benchmark_with_lengths(
            client,
            config,
            ctx_loaded,
            &config.micro_benchmark.prompt_lengths,
            true,
        ))
    };

    let (context_probes, context_recall_summary) = if options.skip_context_probes {
        (Vec::new(), BTreeMap::new())
    } else {
        run_context_probes_with_progress(
            client,
            suite,
            &config.runtime,
            &sampling_to_send,
            &reasoning,
            thinking_enabled,
            ctx_loaded,
            &options.probe_filters,
            true,
        )
    };

    let task_results = if run_tasks {
        execute_tasks_with_parallelism(
            client,
            suite,
            tasks,
            config,
            &sampling_to_send,
            &reasoning,
            thinking_enabled,
            tool_calling.mode,
            mock_server,
            &options.fixtures_dir,
            1,
        )
    } else {
        Vec::new()
    };

    let task_execution = if run_tasks && !tasks.is_empty() {
        Some(TaskExecutionTelemetry {
            parallel_slots: 1,
            slot_ctx: ctx_loaded,
            total_ctx: ctx_loaded,
            reloaded: false,
            load_time_ms: None,
            memory: None,
        })
    } else {
        None
    };

    let stability = summarize_stability(&task_results);
    let runtime = RuntimeTelemetryReport {
        llama_server_version: llama_version.map(str::to_string),
        effective_sampling,
        thinking_enabled,
        reasoning,
        tool_calling,
        memory: MemoryTelemetry::default(),
        task_execution,
    };

    (
        ModelRunReport {
            schema_version: 1,
            run_started_at_unix_secs: started_unix,
            run_finished_at_unix_secs: now_unix_secs(),
            completed: true,
            suite_id: suite.suite_id.clone(),
            model: ModelMetadataSnapshot::from(model),
            load: load_report,
            runtime: Some(runtime),
            micro_benchmark,
            speculative_benchmark: None,
            context_probes,
            context_recall_summary,
            tasks: task_results,
            stability,
        },
        sampling_to_send,
    )
}

fn print_mutex() -> &'static Mutex<()> {
    static PRINT_LOCK: OnceLock<Mutex<()>> = OnceLock::new();
    PRINT_LOCK.get_or_init(|| Mutex::new(()))
}

fn show_tty_status_locked(msg: &str) {
    let _guard = print_mutex().lock().unwrap_or_else(|e| e.into_inner());
    show_tty_status(msg);
}

fn clear_tty_status_locked() {
    let _guard = print_mutex().lock().unwrap_or_else(|e| e.into_inner());
    clear_tty_status();
}

fn println_locked(msg: &str) {
    let _guard = print_mutex().lock().unwrap_or_else(|e| e.into_inner());
    clear_tty_status();
    println!("{msg}");
}

fn scaled_timeout_secs(base_secs: u64, parallel_slots: u32) -> u64 {
    if parallel_slots <= 1 {
        return base_secs;
    }
    ((base_secs as f64) * (1.0 + 0.35 * f64::from(parallel_slots - 1)))
        .round()
        .max(base_secs as f64) as u64
}

fn task_uses_browser(task: &BenchmarkTask) -> bool {
    task.allowed_tools.iter().any(|t| t == "browser_action")
}

struct TaskQueueState {
    pending: VecDeque<usize>,
    active_browsers: usize,
    max_browsers: usize,
}

struct TaskQueue {
    state: Mutex<TaskQueueState>,
    cvar: Condvar,
}

impl TaskQueue {
    fn new(order: Vec<usize>, max_browsers: usize) -> Self {
        Self {
            state: Mutex::new(TaskQueueState {
                pending: VecDeque::from(order),
                active_browsers: 0,
                max_browsers: max_browsers.max(1),
            }),
            cvar: Condvar::new(),
        }
    }

    fn next_task(&self, tasks: &[&BenchmarkTask]) -> Option<(usize, bool)> {
        let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        loop {
            if guard.pending.is_empty() {
                return None;
            }
            if guard.active_browsers < guard.max_browsers {
                let idx = guard.pending.pop_front()?;
                let uses_browser = task_uses_browser(tasks[idx]);
                if uses_browser {
                    guard.active_browsers += 1;
                }
                return Some((idx, uses_browser));
            }
            if let Some(pos) = guard
                .pending
                .iter()
                .position(|&idx| !task_uses_browser(tasks[idx]))
            {
                let idx = guard.pending.remove(pos)?;
                return Some((idx, false));
            }
            guard = self.cvar.wait(guard).unwrap_or_else(|e| e.into_inner());
        }
    }

    fn finish_browser(&self) {
        let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        guard.active_browsers = guard.active_browsers.saturating_sub(1);
        self.cvar.notify_all();
    }
}

struct BrowserPermitGuard<'a> {
    queue: Option<&'a TaskQueue>,
}

impl Drop for BrowserPermitGuard<'_> {
    fn drop(&mut self) {
        if let Some(q) = self.queue {
            q.finish_browser();
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn execute_tasks_with_parallelism(
    client: &LlamaClient,
    suite: &BenchmarkSuite,
    tasks: &[&BenchmarkTask],
    config: &AppConfig,
    sampling: &SamplingOverridesToSend,
    reasoning: &ReasoningConfigResolution,
    thinking_enabled: bool,
    tool_mode: ToolCallingMode,
    mock_server: &Arc<MockHttpServer>,
    fixtures_dir: &Path,
    parallel_slots: u32,
) -> Vec<TaskRunResult> {
    if tasks.is_empty() {
        return Vec::new();
    }

    let exec_order = order_task_indices_for_prefix_cache(tasks);
    if parallel_slots <= 1 || tasks.len() <= 1 {
        let mut ordered_slots: Vec<Option<TaskRunResult>> = vec![None; tasks.len()];
        for (exec_idx, &orig_idx) in exec_order.iter().enumerate() {
            let task = tasks[orig_idx];
            show_tty_status(&format!(
                "  [running] task {}/{}: {}...",
                exec_idx + 1,
                tasks.len(),
                task.id
            ));
            let res = execute_task(
                client,
                suite,
                task,
                config,
                sampling,
                reasoning,
                thinking_enabled,
                tool_mode,
                mock_server,
                fixtures_dir,
                1,
            );
            clear_tty_status();
            println!(
                "  [task {}/{}] {:<32} {:?} pre_checks={}/{} ({:.0} ms)",
                exec_idx + 1,
                tasks.len(),
                res.task_id,
                res.status,
                res.pre_checks_passed,
                res.pre_checks_total,
                res.total_duration_ms
            );
            ordered_slots[orig_idx] = Some(res);
        }
        return ordered_slots.into_iter().flatten().collect();
    }

    const MAX_CONCURRENT_BROWSERS: usize = 2;
    let worker_count = (parallel_slots as usize).min(tasks.len());
    let queue = TaskQueue::new(exec_order, MAX_CONCURRENT_BROWSERS.min(worker_count));
    let ordered_slots: Mutex<Vec<Option<TaskRunResult>>> = Mutex::new(vec![None; tasks.len()]);
    let completed_count = AtomicUsize::new(0);
    let active_count = AtomicUsize::new(0);

    show_tty_status_locked(&format!(
        "  [running] 0/{worker_count} slots active · 0/{} tasks done...",
        tasks.len()
    ));

    std::thread::scope(|scope| {
        for _ in 0..worker_count {
            scope.spawn(|| {
                while let Some((orig_idx, uses_browser)) = queue.next_task(tasks) {
                    let _browser_guard = BrowserPermitGuard {
                        queue: uses_browser.then_some(&queue),
                    };
                    let active_now = active_count.fetch_add(1, Ordering::AcqRel) + 1;
                    let done_now = completed_count.load(Ordering::Acquire);
                    show_tty_status_locked(&format!(
                        "  [running] {active_now}/{worker_count} slots active · {done_now}/{} done...",
                        tasks.len()
                    ));

                    let task = tasks[orig_idx];
                    let res = execute_task(
                        client,
                        suite,
                        task,
                        config,
                        sampling,
                        reasoning,
                        thinking_enabled,
                        tool_mode,
                        mock_server,
                        fixtures_dir,
                        parallel_slots,
                    );

                    {
                        let mut slots_guard =
                            ordered_slots.lock().unwrap_or_else(|e| e.into_inner());
                        slots_guard[orig_idx] = Some(res.clone());
                    }

                    let active_after = active_count.fetch_sub(1, Ordering::AcqRel).saturating_sub(1);
                    let done = completed_count.fetch_add(1, Ordering::AcqRel) + 1;
                    {
                        let _p = print_mutex().lock().unwrap_or_else(|e| e.into_inner());
                        clear_tty_status();
                        println!(
                            "  [task {done}/{}] {:<32} {:?} pre_checks={}/{} ({:.0} ms)",
                            tasks.len(),
                            res.task_id,
                            res.status,
                            res.pre_checks_passed,
                            res.pre_checks_total,
                            res.total_duration_ms
                        );
                        if done < tasks.len() {
                            show_tty_status(&format!(
                                "  [running] {active_after}/{worker_count} slots active · {done}/{} done...",
                                tasks.len()
                            ));
                        }
                    }
                }
            });
        }
    });

    clear_tty_status_locked();
    let slots_vec = std::mem::take(&mut *ordered_slots.lock().unwrap_or_else(|e| e.into_inner()));
    slots_vec.into_iter().flatten().collect()
}

pub(crate) fn show_tty_status(msg: &str) {
    if std::io::stdout().is_terminal() {
        print!("\r\x1b[2K{msg}");
        let _ = std::io::stdout().flush();
    }
}

pub(crate) fn clear_tty_status() {
    if std::io::stdout().is_terminal() {
        print!("\r\x1b[2K");
        let _ = std::io::stdout().flush();
    }
}

fn speculative_prompt_length(config: &AppConfig) -> u32 {
    if config.micro_benchmark.prompt_lengths.contains(&512) {
        512
    } else {
        config
            .micro_benchmark
            .prompt_lengths
            .first()
            .copied()
            .unwrap_or(512)
    }
}

/// Groups task indices stably by canonical sorted `allowed_tools` set so consecutive tasks
/// maximize `llama-server` KV prefix cache reuse for `system_prompt + tools`.
fn order_task_indices_for_prefix_cache(tasks: &[&BenchmarkTask]) -> Vec<usize> {
    let mut groups: Vec<Vec<usize>> = Vec::new();
    let mut key_to_group: HashMap<Vec<&str>, usize> = HashMap::new();

    for (idx, task) in tasks.iter().enumerate() {
        let mut key: Vec<&str> = task.allowed_tools.iter().map(String::as_str).collect();
        key.sort_unstable();
        key.dedup();
        if let Some(&g_idx) = key_to_group.get(&key) {
            groups[g_idx].push(idx);
        } else {
            let g_idx = groups.len();
            key_to_group.insert(key, g_idx);
            groups.push(vec![idx]);
        }
    }

    groups.into_iter().flatten().collect()
}

/// Runs the standardized speed micro-benchmark across `config.micro_benchmark.prompt_lengths`.
pub fn run_micro_benchmark(
    client: &LlamaClient,
    config: &AppConfig,
    ctx_loaded: u32,
) -> MicroBenchmarkReport {
    run_micro_benchmark_with_lengths(
        client,
        config,
        ctx_loaded,
        &config.micro_benchmark.prompt_lengths,
        false,
    )
}

fn run_micro_benchmark_with_lengths(
    client: &LlamaClient,
    config: &AppConfig,
    ctx_loaded: u32,
    prompt_lengths: &[u32],
    print_progress: bool,
) -> MicroBenchmarkReport {
    let mb = &config.micro_benchmark;
    let timeout = Duration::from_secs(config.runtime.turn_timeout_secs.max(120));
    let mut entries = Vec::with_capacity(prompt_lengths.len());

    for &target_prompt_len in prompt_lengths {
        if target_prompt_len
            .saturating_add(mb.decode_tokens)
            .saturating_add(64)
            > ctx_loaded
        {
            let reason = format!(
                "ctx_loaded ({ctx_loaded}) < prompt ({target_prompt_len}) + decode ({}) + margin",
                mb.decode_tokens
            );
            if print_progress {
                clear_tty_status();
                println!("  [micro-bench] {target_prompt_len} tok skipped: {reason}");
            }
            entries.push(MicroBenchEntry {
                prompt_tokens_target: target_prompt_len,
                decode_tokens_target: mb.decode_tokens,
                skipped_reason: Some(reason),
                prefill_tok_per_sec_mean: None,
                decode_tok_per_sec_mean: None,
                ttft_ms_mean: None,
                runs: Vec::new(),
            });
            continue;
        }

        if print_progress {
            show_tty_status(&format!(
                "  [running] micro-bench {target_prompt_len} tok (preparing prompt)..."
            ));
        }
        let prompt_payload = build_micro_bench_prompt_value(client, target_prompt_len, timeout);
        let mut req_base = json!({
            "prompt": prompt_payload,
            "n_predict": mb.decode_tokens,
            "ignore_eos": true,
            "cache_prompt": false,
            "stream": true,
            "temperature": 0.0,
            "top_k": 1,
        });

        let total_iters = mb.warmup_runs + mb.measured_runs;
        let mut runs = Vec::new();
        let mut last_err: Option<String> = None;

        for iter in 0..total_iters {
            if print_progress {
                show_tty_status(&format!(
                    "  [running] micro-bench {target_prompt_len} tok ({}/{total_iters})...",
                    iter + 1
                ));
            }
            let res = match client.completion_stream(&req_base, timeout) {
                Ok(r) => r,
                Err(_) if iter == 0 => {
                    // Fallback to calibrated text string if server rejects token array prompt.
                    let text_prompt =
                        build_calibrated_text_prompt(client, target_prompt_len, timeout);
                    req_base["prompt"] = Value::String(text_prompt);
                    match client.completion_stream(&req_base, timeout) {
                        Ok(r2) => r2,
                        Err(e2) => {
                            last_err = Some(e2.to_string());
                            break;
                        }
                    }
                }
                Err(e) => {
                    last_err = Some(e.to_string());
                    break;
                }
            };

            if iter < mb.warmup_runs {
                continue;
            }

            let prompt_tokens_actual = res
                .timings
                .as_ref()
                .and_then(|t| t.prompt_n)
                .and_then(|n| u32::try_from(n).ok())
                .unwrap_or(target_prompt_len);
            let decode_tokens_actual = res
                .timings
                .as_ref()
                .and_then(|t| t.predicted_n)
                .and_then(|n| u32::try_from(n).ok())
                .unwrap_or(mb.decode_tokens);

            let prefill_tok_per_sec = res
                .timings
                .as_ref()
                .and_then(|t| t.prompt_per_second)
                .or_else(|| {
                    res.ttft_ms
                        .filter(|&ms| ms > 0.0)
                        .map(|ms| (prompt_tokens_actual as f64) / (ms / 1000.0))
                });
            let decode_tok_per_sec = res.timings.as_ref().and_then(|t| t.predicted_per_second);
            let draft_tokens_proposed = res.timings.as_ref().and_then(|t| t.draft_n);
            let draft_tokens_accepted = res.timings.as_ref().and_then(|t| t.draft_n_accepted);

            runs.push(MicroBenchSingleRun {
                prompt_tokens_actual,
                decode_tokens_actual,
                ttft_ms: res.ttft_ms,
                duration_ms: res.duration_ms,
                prefill_tok_per_sec,
                decode_tok_per_sec,
                draft_tokens_proposed,
                draft_tokens_accepted,
            });
        }

        let prefill_mean = mean_opt(runs.iter().filter_map(|r| r.prefill_tok_per_sec));
        let decode_mean = mean_opt(runs.iter().filter_map(|r| r.decode_tok_per_sec));
        let ttft_mean = mean_opt(runs.iter().filter_map(|r| r.ttft_ms));
        let skipped_reason = if runs.is_empty() { last_err } else { None };

        if print_progress {
            clear_tty_status();
            if let Some(reason) = &skipped_reason {
                println!("  [micro-bench] {target_prompt_len} tok skipped: {reason}");
            } else {
                println!(
                    "  [micro-bench] {target_prompt_len} tok: prefill={:.1} tok/s, decode={:.1} tok/s, ttft={:.1} ms",
                    prefill_mean.unwrap_or(0.0),
                    decode_mean.unwrap_or(0.0),
                    ttft_mean.unwrap_or(0.0),
                );
            }
        }

        entries.push(MicroBenchEntry {
            prompt_tokens_target: target_prompt_len,
            decode_tokens_target: mb.decode_tokens,
            skipped_reason,
            prefill_tok_per_sec_mean: prefill_mean,
            decode_tok_per_sec_mean: decode_mean,
            ttft_ms_mean: ttft_mean,
            runs,
        });
    }

    MicroBenchmarkReport {
        warmup_runs: mb.warmup_runs,
        measured_runs: mb.measured_runs,
        decode_tokens: mb.decode_tokens,
        entries,
    }
}

fn build_micro_bench_prompt_value(
    client: &LlamaClient,
    target_len: u32,
    timeout: Duration,
) -> Value {
    let base_unit = "The quick brown fox jumps over the lazy dog near the quiet river bank while recording daily household notes. ";
    let est_chars = (target_len as usize) * 5;
    let repeats = (est_chars / base_unit.len()).max(8);
    let seed_text = base_unit.repeat(repeats);

    if let Ok(mut tokens) = client.tokenize(&seed_text, true, timeout)
        && !tokens.is_empty()
    {
        let target = target_len as usize;
        if tokens.len() > target {
            tokens.truncate(target);
        } else {
            let body: Vec<i32> = if tokens.len() > 1 {
                tokens[1..].to_vec()
            } else {
                tokens.clone()
            };
            while tokens.len() < target {
                for &tok in &body {
                    if tokens.len() >= target {
                        break;
                    }
                    tokens.push(tok);
                }
            }
        }
        return json!(tokens);
    }

    Value::String(seed_text)
}

fn build_calibrated_text_prompt(
    client: &LlamaClient,
    target_len: u32,
    timeout: Duration,
) -> String {
    let unit = "Household log entry verified and archived cleanly. ";
    let mut lo = 1usize;
    let mut hi = (target_len as usize / 4).max(16);
    while hi < 4096 {
        let candidate = unit.repeat(hi);
        let Ok(toks) = client.tokenize(&candidate, true, timeout) else {
            return candidate;
        };
        if toks.len() >= target_len as usize {
            break;
        }
        lo = hi;
        hi *= 2;
    }

    let mut best = unit.repeat(lo);
    while lo + 1 < hi {
        let mid = lo + (hi - lo) / 2;
        let cand = unit.repeat(mid);
        let Ok(toks) = client.tokenize(&cand, true, timeout) else {
            return cand;
        };
        if toks.len() <= target_len as usize {
            best = cand;
            lo = mid;
        } else {
            hi = mid;
        }
    }
    best
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ToolLoopState {
    Normal,
    WarnRepeat,
    AbortLoop(&'static str),
}

#[derive(Debug, Default)]
struct ToolLoopTracker {
    history: Vec<Vec<(String, String)>>,
}

impl ToolLoopTracker {
    fn record(&mut self, sig: Vec<(String, String)>) -> ToolLoopState {
        self.history.push(sig);
        let n = self.history.len();
        if n >= 3
            && self.history[n - 1] == self.history[n - 2]
            && self.history[n - 2] == self.history[n - 3]
        {
            return ToolLoopState::AbortLoop("repeated identical tool call 3 times consecutively");
        }
        if n >= 6
            && self.history[n - 1] != self.history[n - 2]
            && self.history[n - 1] == self.history[n - 3]
            && self.history[n - 3] == self.history[n - 5]
            && self.history[n - 2] == self.history[n - 4]
            && self.history[n - 4] == self.history[n - 6]
        {
            return ToolLoopState::AbortLoop(
                "repeated alternating tool-call cycle 3 times consecutively",
            );
        }
        if n >= 2 && self.history[n - 1] == self.history[n - 2] {
            return ToolLoopState::WarnRepeat;
        }
        ToolLoopState::Normal
    }
}

fn build_tool_turn_signature(
    parsed_calls: &[crate::tool_protocol::ParsedToolCall],
    parse_errors: &[String],
) -> Vec<(String, String)> {
    if !parsed_calls.is_empty() {
        parsed_calls
            .iter()
            .map(|tc| (tc.name.clone(), tc.arguments.to_string()))
            .collect()
    } else {
        vec![("__malformed__".to_string(), parse_errors.join("; "))]
    }
}

#[allow(clippy::too_many_arguments)]
fn execute_task(
    client: &LlamaClient,
    suite: &BenchmarkSuite,
    task: &BenchmarkTask,
    config: &AppConfig,
    sampling: &SamplingOverridesToSend,
    reasoning: &ReasoningConfigResolution,
    thinking_enabled: bool,
    tool_mode: ToolCallingMode,
    mock_server: &Arc<MockHttpServer>,
    fixtures_dir: &Path,
    parallel_slots: u32,
) -> TaskRunResult {
    let task_started = Instant::now();
    let workspace = match TaskWorkspace::new(&task.id, task.fixture_id.as_deref(), fixtures_dir) {
        Ok(ws) => ws,
        Err(err) => {
            return TaskRunResult {
                task_id: task.id.clone(),
                category_id: task.category_id.clone(),
                interaction_mode: task.interaction_mode,
                status: TaskRunStatus::ServerError,
                error_detail: Some(format!("workspace setup failed: {err}")),
                first_turn_ttft_ms: None,
                total_duration_ms: task_started.elapsed().as_secs_f64() * 1000.0,
                total_prompt_tokens: 0,
                total_completion_tokens: 0,
                turn_count: 0,
                malformed_tool_calls: 0,
                turns: Vec::new(),
                tool_calls: Vec::new(),
                final_response: String::new(),
                pre_checks: Vec::new(),
                pre_checks_passed: 0,
                pre_checks_total: task.pre_checks.len(),
            };
        }
    };

    let mut runtime = ToolRuntime::new(
        workspace,
        Arc::clone(mock_server),
        SandboxConfig::default(),
        BrowserConfig::default(),
        Some(task.allowed_tools.clone()),
    );

    let system_prompt =
        if !task.allowed_tools.is_empty() && tool_mode == ToolCallingMode::PromptFallback {
            build_fallback_system_prompt(&suite.prompts, &suite.tools, &task.allowed_tools)
        } else {
            suite.prompts.base_system_prompt.clone()
        };

    let openai_tools = if !task.allowed_tools.is_empty() && tool_mode == ToolCallingMode::Native {
        build_openai_tools(&suite.tools, &task.allowed_tools)
    } else {
        Vec::new()
    };

    let mut messages: Vec<Value> = vec![json!({
        "role": "system",
        "content": system_prompt,
    })];

    let scripted_prompts: Vec<&str> = std::iter::once(task.user_prompt.as_str())
        .chain(task.follow_up_prompts.iter().map(String::as_str))
        .collect();

    let max_total_turns =
        (config.runtime.max_turns_per_task as usize).saturating_add(task.follow_up_prompts.len());
    let max_tokens = if thinking_enabled {
        config.runtime.thinking_max_tokens_per_turn
    } else {
        config.runtime.max_tokens_per_turn
    };
    let turn_timeout = Duration::from_secs(scaled_timeout_secs(
        config.runtime.turn_timeout_secs,
        parallel_slots,
    ));
    let task_deadline = task_started
        + Duration::from_secs(scaled_timeout_secs(
            config.runtime.task_timeout_secs,
            parallel_slots,
        ));
    let loop_cfg = (
        config.runtime.loop_repeat_window_chars as usize,
        config.runtime.loop_repeat_threshold as usize,
    );

    let mut turns = Vec::new();
    let mut final_response = String::new();
    let mut status = TaskRunStatus::Completed;
    let mut error_detail: Option<String> = None;
    let mut total_malformed = 0_u32;

    'outer: for (scripted_idx, &user_msg) in scripted_prompts.iter().enumerate() {
        runtime.set_current_scripted_turn(scripted_idx);
        messages.push(json!({
            "role": "user",
            "content": user_msg,
        }));
        let mut pending_user_label = Some(user_msg.to_string());
        let mut tool_loop = ToolLoopTracker::default();

        loop {
            if turns.len() >= max_total_turns {
                status = TaskRunStatus::MaxTurnsReached;
                error_detail = Some(format!(
                    "reached max total turns ({max_total_turns}) before completing scripted turns"
                ));
                break 'outer;
            }
            if Instant::now() >= task_deadline {
                status = TaskRunStatus::TimedOut;
                error_detail = Some("task timeout reached".to_string());
                break 'outer;
            }

            let mut req_obj = Map::new();
            req_obj.insert("stream".to_string(), json!(true));
            req_obj.insert("max_tokens".to_string(), json!(max_tokens));
            req_obj.insert("messages".to_string(), Value::Array(messages.clone()));
            if !openai_tools.is_empty() {
                req_obj.insert("tools".to_string(), Value::Array(openai_tools.clone()));
                req_obj.insert("tool_choice".to_string(), json!("auto"));
            }
            sampling.apply_to_request(&mut req_obj);
            reasoning.apply_to_chat_request(&mut req_obj, max_tokens);

            let res = match client.chat_completion_stream(
                &Value::Object(req_obj),
                turn_timeout,
                Some(task_deadline),
                Some(loop_cfg),
            ) {
                Ok(r) => r,
                Err(err) => {
                    status = TaskRunStatus::ServerError;
                    error_detail = Some(err.to_string());
                    break 'outer;
                }
            };

            let (clean_visible, combined_reasoning) =
                extract_thinking_and_visible(&res.visible_content, &res.reasoning_content);

            let (parsed_calls, malformed_here, parse_errors) = if task.allowed_tools.is_empty() {
                (Vec::new(), 0, Vec::new())
            } else if tool_mode == ToolCallingMode::Native {
                if !res.tool_calls.is_empty() {
                    parse_native_tool_calls(&res.tool_calls)
                } else if clean_visible.contains("<tool_call>") {
                    // Resilience fallback if a native-mode model emits XML tags instead.
                    parse_fallback_tool_calls(&clean_visible)
                } else {
                    (Vec::new(), 0, Vec::new())
                }
            } else {
                parse_fallback_tool_calls(&clean_visible)
            };

            total_malformed = total_malformed.saturating_add(malformed_here);

            turns.push(TurnRecord {
                turn_index: turns.len(),
                scripted_user_turn: scripted_idx,
                user_prompt_sent: pending_user_label.take(),
                ttft_ms: res.ttft_ms,
                duration_ms: res.duration_ms,
                prompt_tokens: res.prompt_tokens,
                completion_tokens: res.completion_tokens,
                reasoning_content: combined_reasoning,
                visible_content: clean_visible.clone(),
                raw_tool_calls: res.tool_calls.clone(),
                finish_reason: res.finish_reason.clone(),
                interrupted: res.interrupted.clone(),
                malformed_tool_calls: malformed_here,
            });

            if let Some(interrupt) = res.interrupted {
                final_response = clean_visible;
                match interrupt {
                    InterruptReason::TurnTimeout | InterruptReason::TaskTimeout => {
                        status = TaskRunStatus::TimedOut;
                        error_detail = Some(format!("{interrupt:?}"));
                    }
                    InterruptReason::RepetitionLoop { .. } => {
                        status = TaskRunStatus::LoopInterrupted;
                        error_detail = Some("repetition loop detected".to_string());
                    }
                }
                break 'outer;
            }

            if !parsed_calls.is_empty() || malformed_here > 0 {
                const REPEAT_HINT: &str = "\n[Note: You issued this exact same tool call on the previous turn. Change your arguments/approach or provide your final answer.]";
                let loop_state =
                    tool_loop.record(build_tool_turn_signature(&parsed_calls, &parse_errors));
                if let ToolLoopState::AbortLoop(reason) = loop_state {
                    status = TaskRunStatus::LoopInterrupted;
                    error_detail = Some(reason.to_string());
                    final_response = clean_visible;
                    break 'outer;
                }
                let warn_repeat = loop_state == ToolLoopState::WarnRepeat;

                if tool_mode == ToolCallingMode::Native && !res.tool_calls.is_empty() {
                    let tc_json: Vec<Value> = res
                        .tool_calls
                        .iter()
                        .map(|tc| {
                            json!({
                                "id": tc.id,
                                "type": "function",
                                "function": {
                                    "name": tc.name,
                                    "arguments": tc.arguments_raw,
                                }
                            })
                        })
                        .collect();
                    messages.push(json!({
                        "role": "assistant",
                        "content": if clean_visible.is_empty() { Value::Null } else { Value::String(clean_visible.clone()) },
                        "tool_calls": tc_json,
                    }));

                    for (idx, tc) in parsed_calls.iter().enumerate() {
                        let mut out_text =
                            match runtime.execute_tool(&tc.name, tc.arguments.clone()) {
                                Ok(r) => r.output,
                                Err(e) => format!("error: {e}"),
                            };
                        if warn_repeat && idx + 1 == parsed_calls.len() {
                            out_text.push_str(REPEAT_HINT);
                        }
                        let call_id = tc.id.clone().unwrap_or_else(|| "call_0".to_string());
                        messages.push(json!({
                            "role": "tool",
                            "tool_call_id": call_id,
                            "name": tc.name,
                            "content": out_text,
                        }));
                    }
                    if !parse_errors.is_empty() && parsed_calls.is_empty() {
                        let mut err_msg = format!(
                            "Tool call parsing error: {}. Please retry with valid JSON arguments.",
                            parse_errors.join("; ")
                        );
                        if warn_repeat {
                            err_msg.push_str(REPEAT_HINT);
                        }
                        messages.push(json!({
                            "role": "user",
                            "content": err_msg,
                        }));
                    }
                } else {
                    messages.push(json!({
                        "role": "assistant",
                        "content": clean_visible,
                    }));
                    let mut result_blocks = Vec::new();
                    for tc in &parsed_calls {
                        let out_text = match runtime.execute_tool(&tc.name, tc.arguments.clone()) {
                            Ok(r) => r.output,
                            Err(e) => format!("error: {e}"),
                        };
                        result_blocks.push(format!(
                            "<tool_result name=\"{}\">\n{}\n</tool_result>",
                            tc.name, out_text
                        ));
                    }
                    for err in &parse_errors {
                        result_blocks.push(format!(
                            "<tool_result name=\"error\">\n{err}\n</tool_result>"
                        ));
                    }
                    if warn_repeat {
                        result_blocks.push(REPEAT_HINT.trim_start().to_string());
                    }
                    messages.push(json!({
                        "role": "user",
                        "content": result_blocks.join("\n"),
                    }));
                }
                continue;
            }

            // No tool calls on this turn: assistant finished responding to this user turn.
            messages.push(json!({
                "role": "assistant",
                "content": clean_visible,
            }));
            final_response = clean_visible;
            break;
        }
    }

    // Evaluate all objective pre-checks BEFORE ToolRuntime/TaskWorkspace drops!
    let pre_checks = evaluate_pre_checks(&task.pre_checks, &mut runtime, &final_response);
    let pre_checks_passed = pre_checks.iter().filter(|p| p.passed).count();
    let pre_checks_total = pre_checks.len();
    let tool_calls = runtime.call_history().to_vec();

    let first_turn_ttft_ms = turns.first().and_then(|t| t.ttft_ms);
    let total_prompt_tokens: u64 = turns.iter().filter_map(|t| t.prompt_tokens).sum();
    let total_completion_tokens: u64 = turns.iter().filter_map(|t| t.completion_tokens).sum();

    TaskRunResult {
        task_id: task.id.clone(),
        category_id: task.category_id.clone(),
        interaction_mode: task.interaction_mode,
        status,
        error_detail,
        first_turn_ttft_ms,
        total_duration_ms: task_started.elapsed().as_secs_f64() * 1000.0,
        total_prompt_tokens,
        total_completion_tokens,
        turn_count: turns.len(),
        malformed_tool_calls: total_malformed,
        turns,
        tool_calls,
        final_response,
        pre_checks,
        pre_checks_passed,
        pre_checks_total,
    }
}

fn summarize_stability(tasks: &[TaskRunResult]) -> StabilitySummary {
    let mut s = StabilitySummary {
        tasks_attempted: tasks.len(),
        ..StabilitySummary::default()
    };
    for t in tasks {
        match t.status {
            TaskRunStatus::Completed => s.tasks_completed += 1,
            TaskRunStatus::TimedOut => s.timeout_count += 1,
            TaskRunStatus::LoopInterrupted => s.loop_interruption_count += 1,
            TaskRunStatus::MaxTurnsReached => s.max_turns_reached_count += 1,
            TaskRunStatus::ServerError => s.server_error_count += 1,
        }
        s.malformed_tool_call_count = s
            .malformed_tool_call_count
            .saturating_add(t.malformed_tool_calls);
    }
    s
}

fn mean_opt<I: Iterator<Item = f64>>(iter: I) -> Option<f64> {
    let mut sum = 0.0_f64;
    let mut count = 0usize;
    for v in iter {
        if v.is_finite() {
            sum += v;
            count += 1;
        }
    }
    if count == 0 {
        None
    } else {
        Some(sum / count as f64)
    }
}

fn write_ason_atomic<T: Serialize>(path: &Path, value: &T) -> Result<(), RunnerError> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent).map_err(|source| RunnerError::Io {
            path: path.to_path_buf(),
            source,
        })?;
    }
    let tmp_path = path.with_extension("ason.tmp");
    let ason_text = ason::ser_to_string(value)?;
    fs::write(&tmp_path, ason_text).map_err(|source| RunnerError::Io {
        path: tmp_path.clone(),
        source,
    })?;
    fs::rename(&tmp_path, path).map_err(|source| RunnerError::Io {
        path: path.to_path_buf(),
        source,
    })?;
    Ok(())
}

/// Reads and deserializes a [`ModelRunReport`] from an ASON file at `path`.
pub fn read_model_report_ason(path: &Path) -> Result<ModelRunReport, RunnerError> {
    let content = fs::read_to_string(path).map_err(|source| RunnerError::Io {
        path: path.to_path_buf(),
        source,
    })?;
    Ok(ason::de_from_str(&content)?)
}

/// Reads and deserializes a [`RunManifest`] from an ASON file at `path`.
pub fn read_run_manifest_ason(path: &Path) -> Result<RunManifest, RunnerError> {
    let content = fs::read_to_string(path).map_err(|source| RunnerError::Io {
        path: path.to_path_buf(),
        source,
    })?;
    Ok(ason::de_from_str(&content)?)
}

/// Loads `ModelInventory` from `path` (re-exporting convenience helper for CLI).
pub fn load_inventory_for_run(
    path: &Path,
) -> Result<ModelInventory, crate::discovery::DiscoveryError> {
    read_inventory_ason(path)
}

fn now_unix_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

fn resumable_completed_report(existing: &ModelRunReport, current_suite_id: &str) -> bool {
    existing.completed && existing.suite_id == current_suite_id
}

/// Helper for integration tests to construct a dummy `ModelLoadReport` cleanly.
pub fn synthetic_load_report(ctx_loaded: u32, kv_k: &str, kv_v: &str) -> ModelLoadReport {
    ModelLoadReport {
        succeeded: true,
        load_time_ms: Some(120.0),
        ctx_loaded: Some(ctx_loaded),
        offload_mode: Some(OffloadMode::FullGpu),
        gpu_layers_loaded: Some(999),
        kv_cache_type_k: kv_k.to_string(),
        kv_cache_type_v: kv_v.to_string(),
        flash_attn: true,
        vram_budget_bytes: None,
        vram_total_bytes: None,
        estimated_vram_bytes: None,
        ctx_downgraded: false,
        kv_cache_downgraded: false,
        vram_skipped: false,
        preflight_rejected_steps: Vec::new(),
        attempts: Vec::new(),
        error: None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::discovery::ModelCapabilities;

    fn dummy_report(suite_id: &str, completed: bool) -> ModelRunReport {
        ModelRunReport {
            schema_version: 1,
            run_started_at_unix_secs: 0,
            run_finished_at_unix_secs: 0,
            completed,
            suite_id: suite_id.to_string(),
            model: ModelMetadataSnapshot {
                id: "test/m".to_string(),
                source_name: "lmstudio".to_string(),
                publisher: "test".to_string(),
                repo: "repo".to_string(),
                model_stem: "m".to_string(),
                normalized_model_name: "m".to_string(),
                quantization: "Q4_K_M".to_string(),
                total_size_bytes: 1,
                exact_param_count: 1,
                architecture: None,
                declared_context_length: None,
                block_count: None,
                expert_count: None,
                expert_used_count: None,
                primary_path: PathBuf::from("/tmp/m.gguf"),
                part_paths: vec![],
                associated_mmproj: vec![],
                associated_draft_models: vec![],
                capabilities: ModelCapabilities::default(),
                chat_template_mentions_tools: false,
                chat_template_mentions_thinking: false,
            },
            load: synthetic_load_report(8192, "f16", "f16"),
            runtime: None,
            micro_benchmark: None,
            speculative_benchmark: None,
            context_probes: vec![],
            context_recall_summary: BTreeMap::new(),
            tasks: vec![],
            stability: StabilitySummary::default(),
        }
    }

    #[test]
    fn resume_requires_matching_suite_id_and_completed_flag() {
        assert!(resumable_completed_report(
            &dummy_report("asmb-v2", true),
            "asmb-v2"
        ));
        assert!(!resumable_completed_report(
            &dummy_report("asmb-v1", true),
            "asmb-v2"
        ));
        assert!(!resumable_completed_report(
            &dummy_report("asmb-v2", false),
            "asmb-v2"
        ));
    }

    #[test]
    fn groups_tasks_by_allowed_tools_stably() {
        use crate::suite::{Difficulty, TaskLanguage};

        let make_task = |id: &str, tools: Vec<&str>| BenchmarkTask {
            id: id.to_string(),
            category_id: "cat".to_string(),
            title: id.to_string(),
            language: TaskLanguage::En,
            interaction_mode: InteractionMode::SingleTurnWithTools,
            difficulty: Difficulty::Easy,
            tags: vec![],
            fixture_id: None,
            fixture_summary: None,
            mock_endpoints: vec![],
            allowed_tools: tools.into_iter().map(str::to_string).collect(),
            user_prompt: "hi".to_string(),
            follow_up_prompts: vec![],
            pre_checks: vec![],
            rubric: crate::suite::GradingRubric {
                criteria_summary: "c".to_string(),
                score_5: "5".to_string(),
                score_4: "4".to_string(),
                score_3: "3".to_string(),
                score_2: "2".to_string(),
                score_1: "1".to_string(),
                score_0: "0".to_string(),
            },
        };

        let t0 = make_task("t0", vec![]);
        let t1 = make_task("t1", vec!["read_file", "list_dir"]);
        let t2 = make_task("t2", vec![]);
        let t3 = make_task("t3", vec!["list_dir", "read_file", "list_dir"]);
        let t4 = make_task("t4", vec!["run_cli"]);

        let refs = vec![&t0, &t1, &t2, &t3, &t4];
        let order = order_task_indices_for_prefix_cache(&refs);
        assert_eq!(order, vec![0, 2, 1, 3, 4]);
    }

    #[test]
    fn speculative_prompt_length_prefers_512_or_falls_back() {
        let mut cfg = AppConfig::load_from_file(&PathBuf::from(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/config.ason"
        )))
        .expect("config");
        assert_eq!(speculative_prompt_length(&cfg), 512);

        cfg.micro_benchmark.prompt_lengths = vec![256, 1024];
        assert_eq!(speculative_prompt_length(&cfg), 256);

        cfg.micro_benchmark.prompt_lengths.clear();
        assert_eq!(speculative_prompt_length(&cfg), 512);
    }

    #[test]
    fn tool_loop_tracker_warns_and_aborts_repeated_and_alternating_calls() {
        let mut tracker = ToolLoopTracker::default();
        let a = vec![("read_file".to_string(), "{\"path\":\"a.txt\"}".to_string())];
        let b = vec![("read_file".to_string(), "{\"path\":\"b.txt\"}".to_string())];

        assert_eq!(tracker.record(a.clone()), ToolLoopState::Normal);
        assert_eq!(tracker.record(b.clone()), ToolLoopState::Normal);
        assert_eq!(tracker.record(b.clone()), ToolLoopState::WarnRepeat);
        // Different call resets consecutive streak.
        assert_eq!(tracker.record(a.clone()), ToolLoopState::Normal);

        // 3 consecutive identical calls -> WarnRepeat then AbortLoop.
        let mut consec = ToolLoopTracker::default();
        assert_eq!(consec.record(a.clone()), ToolLoopState::Normal);
        assert_eq!(consec.record(a.clone()), ToolLoopState::WarnRepeat);
        assert!(matches!(
            consec.record(a.clone()),
            ToolLoopState::AbortLoop(_)
        ));

        // Alternating A, B, A, B, A, B -> AbortLoop on 6th turn.
        let mut alt = ToolLoopTracker::default();
        assert_eq!(alt.record(a.clone()), ToolLoopState::Normal);
        assert_eq!(alt.record(b.clone()), ToolLoopState::Normal);
        assert_eq!(alt.record(a.clone()), ToolLoopState::Normal);
        assert_eq!(alt.record(b.clone()), ToolLoopState::Normal);
        assert_eq!(alt.record(a), ToolLoopState::Normal);
        assert!(matches!(alt.record(b), ToolLoopState::AbortLoop(_)));
    }

    #[test]
    fn scaled_timeout_preserves_serial_and_scales_parallel() {
        assert_eq!(scaled_timeout_secs(120, 1), 120);
        assert_eq!(scaled_timeout_secs(120, 2), 162);
        assert_eq!(scaled_timeout_secs(120, 4), 246);
    }

    #[test]
    fn task_queue_skips_browser_tasks_when_browser_cap_reached() {
        use crate::suite::{Difficulty, GradingRubric, TaskLanguage};

        let make_task = |id: &str, tools: Vec<&str>| BenchmarkTask {
            id: id.to_string(),
            category_id: "cat".to_string(),
            title: id.to_string(),
            language: TaskLanguage::En,
            interaction_mode: InteractionMode::SingleTurnWithTools,
            difficulty: Difficulty::Easy,
            tags: vec![],
            fixture_id: None,
            fixture_summary: None,
            mock_endpoints: vec![],
            allowed_tools: tools.into_iter().map(str::to_string).collect(),
            user_prompt: "hi".to_string(),
            follow_up_prompts: vec![],
            pre_checks: vec![],
            rubric: GradingRubric {
                criteria_summary: "c".to_string(),
                score_5: "5".to_string(),
                score_4: "4".to_string(),
                score_3: "3".to_string(),
                score_2: "2".to_string(),
                score_1: "1".to_string(),
                score_0: "0".to_string(),
            },
        };

        let b0 = make_task("b0", vec!["browser_action"]);
        let b1 = make_task("b1", vec!["browser_action"]);
        let b2 = make_task("b2", vec!["browser_action"]);
        let b3 = make_task("b3", vec!["browser_action"]);
        let n0 = make_task("n0", vec!["read_file"]);
        let n1 = make_task("n1", vec![]);
        let tasks = vec![&b0, &b1, &b2, &b3, &n0, &n1];

        let q = TaskQueue::new(vec![0, 1, 2, 3, 4, 5], 2);
        assert_eq!(q.next_task(&tasks), Some((0, true)));
        assert_eq!(q.next_task(&tasks), Some((1, true)));
        // Browser cap (2) is full, so next pops skip b2/b3 and return n0/n1 without blocking.
        assert_eq!(q.next_task(&tasks), Some((4, false)));
        assert_eq!(q.next_task(&tasks), Some((5, false)));

        // Releasing one browser permit allows b2.
        q.finish_browser();
        assert_eq!(q.next_task(&tasks), Some((2, true)));
        q.finish_browser();
        assert_eq!(q.next_task(&tasks), Some((3, true)));
        q.finish_browser();
        q.finish_browser();
        assert_eq!(q.next_task(&tasks), None);
    }

    #[test]
    fn parallel_task_execution_preserves_canonical_order() {
        use std::io::{BufRead, BufReader, Read, Write};
        use std::net::TcpListener;
        use std::thread;

        let cfg = AppConfig::load_from_file(&PathBuf::from(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/config.ason"
        )))
        .expect("config");
        let suite = BenchmarkSuite::load_from_file(
            &PathBuf::from(concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/suite/benchmark_suite.ason"
            )),
            Some(&cfg),
        )
        .expect("suite");

        let selected = select_tasks(
            &suite,
            &[
                "bc_01_zh_polite_decline_dinner".to_string(),
                "bc_02_explicit_appointment_summary".to_string(),
                "is_03_report_missing_file_honestly".to_string(),
                "is_04_report_http_500_honestly".to_string(),
            ],
            &[],
        );
        assert_eq!(selected.len(), 4);

        let listener = TcpListener::bind("127.0.0.1:0").expect("bind stub");
        let port = listener.local_addr().expect("addr").port();
        let stop = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let stop_flag = Arc::clone(&stop);
        listener.set_nonblocking(true).expect("nonblocking");

        let server_handle = thread::spawn(move || {
            while !stop_flag.load(Ordering::Relaxed) {
                match listener.accept() {
                    Ok((mut stream, _)) => {
                        let _ = stream.set_nonblocking(false);
                        thread::spawn(move || {
                            let mut reader = BufReader::new(stream.try_clone().expect("clone"));
                            let mut content_len = 0usize;
                            loop {
                                let mut line = String::new();
                                if reader.read_line(&mut line).unwrap_or(0) == 0 {
                                    break;
                                }
                                if let Some((k, v)) = line.split_once(':')
                                    && k.trim().eq_ignore_ascii_case("content-length")
                                {
                                    content_len = v.trim().parse().unwrap_or(0);
                                }
                                if line == "\r\n" || line == "\n" {
                                    break;
                                }
                            }
                            let mut buf = vec![0u8; content_len];
                            if content_len > 0 {
                                let _ = reader.read_exact(&mut buf);
                            }
                            let req: Value = serde_json::from_slice(&buf).unwrap_or(Value::Null);
                            let last = req["messages"]
                                .as_array()
                                .and_then(|a| a.last())
                                .and_then(|m| m["content"].as_str())
                                .unwrap_or("");
                            let reply = if last.contains("Harbor Clinic") {
                                "Date: Thursday, May 14\nLocation: Suite 402, Harbor Clinic\nBring: insurance card, photo ID"
                            } else {
                                "Done."
                            };
                            let ev = format!(
                                "data: {}\n\ndata: [DONE]\n\n",
                                json!({"choices":[{"delta":{"content": reply},"finish_reason":"stop"}]})
                            );
                            let resp = format!(
                                "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n{ev}"
                            );
                            let _ = stream.write_all(resp.as_bytes());
                            let _ = stream.flush();
                        });
                    }
                    Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                        thread::sleep(Duration::from_millis(5));
                    }
                    Err(_) => break,
                }
            }
        });

        let client = LlamaClient::new("127.0.0.1", port);
        let mock_server = Arc::new(MockHttpServer::start().expect("mock http"));
        let results = execute_tasks_with_parallelism(
            &client,
            &suite,
            &selected,
            &cfg,
            &SamplingOverridesToSend::default(),
            &ReasoningConfigResolution::default(),
            false,
            ToolCallingMode::Native,
            &mock_server,
            &PathBuf::from(concat!(env!("CARGO_MANIFEST_DIR"), "/fixtures")),
            3,
        );
        stop.store(true, Ordering::Relaxed);
        let _ = server_handle.join();

        assert_eq!(results.len(), 4);
        let result_ids: Vec<&str> = results.iter().map(|r| r.task_id.as_str()).collect();
        let expected_ids: Vec<&str> = selected.iter().map(|t| t.id.as_str()).collect();
        assert_eq!(result_ids, expected_ids);
        assert!(results.iter().all(|r| r.status == TaskRunStatus::Completed));
    }

    #[test]
    fn task_execution_telemetry_round_trips_and_deserializes_legacy_reports() {
        use crate::telemetry::MemorySnapshot;

        let mut report = dummy_report("asmb-v2", true);
        let task_exec = TaskExecutionTelemetry {
            parallel_slots: 4,
            slot_ctx: 16_384,
            total_ctx: 65_536,
            reloaded: true,
            load_time_ms: Some(712.5),
            memory: Some(MemoryTelemetry {
                pre_load: MemorySnapshot {
                    vram_used_bytes: Some(2_000_000_000),
                    vram_total_bytes: Some(16_000_000_000),
                    system_ram_used_bytes: Some(7_000_000_000),
                    system_ram_total_bytes: Some(32_000_000_000),
                    server_rss_bytes: None,
                },
                idle_loaded: MemorySnapshot {
                    vram_used_bytes: Some(5_500_000_000),
                    vram_total_bytes: Some(16_000_000_000),
                    system_ram_used_bytes: Some(7_500_000_000),
                    system_ram_total_bytes: Some(32_000_000_000),
                    server_rss_bytes: Some(650_000_000),
                },
                peak: MemorySnapshot {
                    vram_used_bytes: Some(7_800_000_000),
                    vram_total_bytes: Some(16_000_000_000),
                    system_ram_used_bytes: Some(9_200_000_000),
                    system_ram_total_bytes: Some(32_000_000_000),
                    server_rss_bytes: Some(1_100_000_000),
                },
                samples_collected: 4321,
            }),
        };
        report.runtime = Some(RuntimeTelemetryReport {
            llama_server_version: Some("build 12858".to_string()),
            effective_sampling: EffectiveSamplingParams::default(),
            thinking_enabled: true,
            reasoning: ReasoningConfigResolution::default(),
            tool_calling: ToolCallingSupport {
                mode: ToolCallingMode::Native,
                probe_succeeded: true,
                probe_detail: "ok".to_string(),
                template_mentions_tools: true,
            },
            memory: MemoryTelemetry::default(),
            task_execution: Some(task_exec.clone()),
        });

        let encoded = ason::ser_to_string(&report).expect("serialize report");
        let decoded: ModelRunReport = ason::de_from_str(&encoded).expect("deserialize report");
        assert_eq!(
            decoded
                .runtime
                .as_ref()
                .and_then(|rt| rt.task_execution.as_ref()),
            Some(&task_exec)
        );

        let mut legacy_report = report;
        if let Some(rt) = legacy_report.runtime.as_mut() {
            rt.task_execution = None;
        }
        let legacy_encoded = ason::ser_to_string(&legacy_report).expect("serialize legacy");
        let legacy_without_field: String = legacy_encoded
            .lines()
            .filter(|line| !line.trim_start().starts_with("task_execution:"))
            .collect::<Vec<_>>()
            .join("\n");
        assert!(!legacy_without_field.contains("task_execution:"));
        let legacy_decoded: ModelRunReport =
            ason::de_from_str(&legacy_without_field).expect("deserialize legacy without field");
        assert_eq!(
            legacy_decoded
                .runtime
                .as_ref()
                .and_then(|rt| rt.task_execution.as_ref()),
            None
        );
    }
}
