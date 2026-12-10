//! Configuration schema, ASON loading, and validation.

use std::collections::HashSet;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Errors returned when loading or validating `config.ason`.
#[derive(Debug, Error)]
pub enum ConfigError {
    /// Failed to read the configuration file from disk.
    #[error("failed to read config file {path}: {source}")]
    Io {
        /// Path that failed to be read.
        path: PathBuf,
        /// Underlying I/O error.
        #[source]
        source: std::io::Error,
    },

    /// Failed to parse ASON text into `AppConfig`.
    #[error("failed to parse ASON configuration: {0}")]
    Parse(#[from] ason::AsonError),

    /// Configuration values failed semantic validation.
    #[error("invalid configuration: {0}")]
    Validation(String),
}

/// Top-level benchmark configuration loaded from `config.ason`.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct AppConfig {
    /// Local directories to scan for GGUF models.
    pub model_sources: Vec<ModelSourceConfig>,
    /// Configuration for `llama.cpp` binaries and loading policy.
    pub llama_cpp: LlamaCppConfig,
    /// Agent execution timeouts, loop guards, and sampling defaults.
    pub runtime: RuntimeConfig,
    /// Standardized speed micro-benchmark settings.
    pub micro_benchmark: MicroBenchmarkConfig,
    /// Long-context effective recall probe lengths.
    pub context_probes: ContextProbeConfig,
    /// File paths for inputs and generated artifacts.
    pub paths: OutputPathsConfig,
    /// Grading scale and per-category scoring weights.
    pub scoring: ScoringConfig,
}

/// A local repository directory containing GGUF models.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ModelSourceConfig {
    /// Human-readable identifier for this source (e.g., `"lmstudio"`).
    pub name: String,
    /// Filesystem path to the root directory (supports leading `~/`).
    pub path: String,
    /// Directory layout expected inside `path`.
    pub layout: RepoLayout,
}

/// Directory layout of a local model repository.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
pub enum RepoLayout {
    /// Two-level directory structure: `<root>/<publisher>/<repo>/*.gguf`.
    TwoLevel,
    /// Hugging Face Hub cache structure: `<root>/models--<publisher>--<repo>/snapshots/<rev>/*.gguf`.
    HuggingFaceHub,
}

/// Settings for `llama.cpp` execution and unified model loading policy.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct LlamaCppConfig {
    /// Path to the `llama-server` executable.
    pub server_bin: String,
    /// Path to the `llama-cli` executable.
    pub cli_bin: String,
    /// Path to the `llama-bench` executable.
    pub bench_bin: String,
    /// Bind host for `llama-server`.
    pub host: String,
    /// Bind port for `llama-server`.
    pub port: u16,
    /// Target number of layers offloaded to GPU (`999` for full offload).
    pub gpu_layers: i32,
    /// Primary KV-cache quantization type for keys (e.g., `"f16"`).
    pub kv_cache_type_k: String,
    /// Primary KV-cache quantization type for values (e.g., `"f16"`).
    pub kv_cache_type_v: String,
    /// Fallback KV-cache quantization type for keys when lowest context at primary KV exceeds VRAM (e.g., `"q8_0"`).
    pub kv_cache_fallback_type_k: String,
    /// Fallback KV-cache quantization type for values when lowest context at primary KV exceeds VRAM (e.g., `"q8_0"`).
    pub kv_cache_fallback_type_v: String,
    /// Maximum context window cap applied to all models (e.g., `32768` for 32K).
    pub max_context_cap: u32,
    /// Descending context sizes tried if loading at the initial context fails or exceeds VRAM.
    pub context_fallback_steps: Vec<u32>,
    /// Whether to retry with partial GPU offload if full GPU offload fails.
    pub allow_partial_offload_fallback: bool,
    /// VRAM headroom (in bytes) reserved free on the GPU (default `1 GiB`).
    pub vram_reserve_bytes: u64,
    /// Optional explicit VRAM budget cap (in bytes) overriding `vram_total - vram_reserve_bytes`.
    pub vram_budget_override_bytes: Option<u64>,
    /// Whether to explicitly disable multimodal projectors (`--no-mmproj`) during text-only evaluation.
    pub disable_multimodal: bool,
    /// Whether to run optional speculative decoding speed comparison for MTP/draft-capable models.
    pub enable_speculative_benchmark: bool,
    /// Whether to enable Flash Attention when supported.
    pub flash_attn: bool,
    /// Extra CLI flags appended verbatim when launching `llama-server`.
    pub extra_args: Vec<String>,
    /// Extra environment variables passed to `llama.cpp` child processes.
    pub extra_env: Vec<EnvVar>,
}

/// A single environment variable entry.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct EnvVar {
    /// Variable name.
    pub key: String,
    /// Variable value.
    pub value: String,
}

/// Runtime limits, loop detection, thinking defaults, and sampling overrides.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct RuntimeConfig {
    /// Maximum wall-clock seconds allowed per benchmark task.
    pub task_timeout_secs: u64,
    /// Maximum wall-clock seconds allowed per individual model turn.
    pub turn_timeout_secs: u64,
    /// Maximum wall-clock seconds allowed for `llama-server` model loading.
    pub load_timeout_secs: u64,
    /// Maximum agentic turns permitted per task.
    pub max_turns_per_task: u32,
    /// Default token generation cap per turn for non-thinking models.
    pub max_tokens_per_turn: u32,
    /// Token generation cap per turn when thinking/reasoning mode is active.
    pub thinking_max_tokens_per_turn: u32,
    /// Maximum parallel `llama-server` slots (`-np`) allowed for independent capability tasks (`1` = serial).
    #[serde(default = "default_max_parallel_tasks")]
    pub max_parallel_tasks: u32,
    /// Trailing character window size checked for infinite repetition loops.
    pub loop_repeat_window_chars: u32,
    /// Consecutive repeated windows required to trigger loop interruption.
    pub loop_repeat_threshold: u32,
    /// Whether thinking/reasoning mode is enabled by default when supported.
    pub enable_thinking_by_default: bool,
    /// Target `reasoning_effort` level applied to models that support it when thinking is enabled (e.g., `Some("medium")`).
    #[serde(default)]
    pub default_reasoning_effort: Option<String>,
    /// Optional maximum thinking token budget passed to `llama-server` (`--reasoning-budget`) and clamped per request.
    #[serde(default)]
    pub reasoning_budget_tokens: Option<u32>,
    /// Optional short message passed via `--reasoning-budget-message` and injected when the thinking budget is exhausted.
    #[serde(default)]
    pub reasoning_budget_message: Option<String>,
    /// Optional per-model sampling overrides when defaults need customization.
    pub sampling_overrides: Vec<SamplingOverride>,
}

fn default_max_parallel_tasks() -> u32 {
    4
}

/// Sampling parameter override matched against a model ID or filename pattern.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct SamplingOverride {
    /// Case-insensitive substring or glob-like prefix/suffix pattern matched against model ID.
    pub model_pattern: String,
    /// Optional sampling temperature override.
    pub temperature: Option<f64>,
    /// Optional nucleus sampling `top_p` override.
    pub top_p: Option<f64>,
    /// Optional `top_k` override.
    pub top_k: Option<i32>,
    /// Optional `min_p` override.
    pub min_p: Option<f64>,
    /// Optional repetition penalty override.
    pub repeat_penalty: Option<f64>,
    /// Optional override for whether thinking mode is enabled.
    pub enable_thinking: Option<bool>,
    /// Optional override for `reasoning_effort` when supported (`"low"`, `"medium"`, `"high"`, `"default"`, etc.).
    #[serde(default)]
    pub reasoning_effort: Option<String>,
    /// Optional override for thinking token budget (`--reasoning-budget`).
    #[serde(default)]
    pub reasoning_budget_tokens: Option<u32>,
}

/// Standardized speed micro-benchmark settings.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct MicroBenchmarkConfig {
    /// Fixed prompt token lengths tested (e.g., `[512, 4096]`).
    pub prompt_lengths: Vec<u32>,
    /// Fixed number of tokens generated per measurement.
    pub decode_tokens: u32,
    /// Number of unmeasured warm-up runs prior to recording.
    pub warmup_runs: u32,
    /// Number of measured runs averaged/recorded per prompt length.
    pub measured_runs: u32,
}

/// Long-context effective recall probe configuration.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ContextProbeConfig {
    /// Context lengths (in tokens) probed for effective recall (e.g., `[8192, 16384, 32768]`).
    pub lengths: Vec<u32>,
}

/// Input and output paths used across benchmark phases.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct OutputPathsConfig {
    /// Path to the Phase 1 discovered model inventory ASON file.
    pub inventory_file: String,
    /// Path to the ASON file listing excluded model IDs.
    pub excluded_models_file: String,
    /// Path to the ASON file recording models skipped due to VRAM budget constraints.
    pub vram_skipped_models_file: String,
    /// Path to the Phase 2 benchmark suite definition.
    pub suite_file: String,
    /// Directory where Phase 4 raw task outputs and telemetry are saved.
    pub results_dir: String,
    /// Path to the Phase 5 grading score table.
    pub scores_file: String,
    /// Path to the Phase 6 exported leaderboard JSON data file.
    pub leaderboard_data_file: String,
}

/// Optional ASON configuration listing model IDs completely excluded from discovery,
/// benchmark execution, and reports.
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq, Eq)]
pub struct ExcludedModelsConfig {
    /// Exact discovered model IDs (`<publisher>/<model_stem>`) to ignore completely.
    pub excluded_model_ids: Vec<String>,
}

impl ExcludedModelsConfig {
    /// Loads and validates an [`ExcludedModelsConfig`] from an ASON file at `path`.
    pub fn load_from_file(path: &Path) -> Result<Self, ConfigError> {
        let content = fs::read_to_string(path).map_err(|source| ConfigError::Io {
            path: path.to_path_buf(),
            source,
        })?;
        Self::parse_ason(&content)
    }

    /// Loads an [`ExcludedModelsConfig`] if `path` exists; returns empty list if absent.
    pub fn load_optional(path: &Path) -> Result<Self, ConfigError> {
        if !path.exists() {
            return Ok(Self::default());
        }
        Self::load_from_file(path)
    }

    /// Parses and validates an [`ExcludedModelsConfig`] from ASON text.
    pub fn parse_ason(input: &str) -> Result<Self, ConfigError> {
        let cfg: Self = ason::de_from_str(input)?;
        cfg.validate()?;
        Ok(cfg)
    }

    /// Ensures none of the excluded model IDs are blank.
    pub fn validate(&self) -> Result<(), ConfigError> {
        for (idx, id) in self.excluded_model_ids.iter().enumerate() {
            if id.trim().is_empty() {
                return Err(ConfigError::Validation(format!(
                    "excluded_model_ids[{idx}] must not be empty"
                )));
            }
        }
        Ok(())
    }

    /// Returns the trimmed set of excluded model IDs for exact O(1) lookups.
    pub fn id_set(&self) -> HashSet<String> {
        self.excluded_model_ids
            .iter()
            .map(|id| id.trim().to_string())
            .filter(|id| !id.is_empty())
            .collect()
    }
}

/// Record of a single model/quantization variant skipped because it cannot fit in VRAM
/// within the configured reserve even at the lowest context & fallback KV cache settings.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct VramSkippedModelRecord {
    /// Model identifier (`<publisher>/<model_stem>`).
    pub model_id: String,
    /// Quantization label (`Q4_K_M`, `UD-Q2_K_XL`, etc.).
    pub quantization: String,
    /// Total GGUF model weight size in bytes (excluding mmproj).
    pub total_size_bytes: u64,
    /// Total GPU VRAM reported by DRM sysfs in bytes, if available.
    pub vram_total_bytes: Option<u64>,
    /// Maximum allowed total VRAM usage (`vram_total - vram_reserve_bytes`) in bytes.
    pub vram_budget_bytes: u64,
    /// Lowest estimated total VRAM across all allowed fallback combinations, if computed.
    pub min_estimated_vram_bytes: Option<u64>,
    /// Human-readable reason explaining why this candidate was skipped.
    pub reason: String,
    /// Summary of candidate configurations checked before abandoning.
    pub attempted_steps: Vec<String>,
    /// UNIX epoch timestamp when this skip record was written.
    pub recorded_at_unix_secs: u64,
}

/// Persistent ASON registry of models abandoned due to insufficient VRAM budget.
///
/// Models recorded here are excluded from scoring, grading packet export, and final leaderboards.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct VramSkippedModelsFile {
    /// Schema version (currently `1`).
    pub schema_version: u32,
    /// UNIX epoch timestamp of the latest update.
    pub updated_at_unix_secs: u64,
    /// Ordered list of VRAM-skipped models.
    pub skipped_models: Vec<VramSkippedModelRecord>,
}

impl Default for VramSkippedModelsFile {
    fn default() -> Self {
        Self {
            schema_version: 1,
            updated_at_unix_secs: 0,
            skipped_models: Vec::new(),
        }
    }
}

impl VramSkippedModelsFile {
    /// Loads a [`VramSkippedModelsFile`] from `path` if it exists; returns empty registry if absent.
    pub fn load_optional(path: &Path) -> Result<Self, ConfigError> {
        if !path.exists() {
            return Ok(Self::default());
        }
        let content = fs::read_to_string(path).map_err(|source| ConfigError::Io {
            path: path.to_path_buf(),
            source,
        })?;
        let parsed: Self = ason::de_from_str(&content)?;
        Ok(parsed)
    }

    /// Atomically persists this registry as ASON to `path`.
    pub fn save_atomic(&self, path: &Path) -> Result<(), ConfigError> {
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent).map_err(|source| ConfigError::Io {
                path: path.to_path_buf(),
                source,
            })?;
        }
        let tmp_path = path.with_extension("ason.tmp");
        let text = ason::ser_to_string(self)?;
        fs::write(&tmp_path, text).map_err(|source| ConfigError::Io {
            path: tmp_path.clone(),
            source,
        })?;
        fs::rename(&tmp_path, path).map_err(|source| ConfigError::Io {
            path: path.to_path_buf(),
            source,
        })?;
        Ok(())
    }

    /// Inserts or replaces a skip record keyed by `model_id` and updates `updated_at_unix_secs`.
    pub fn upsert(&mut self, record: VramSkippedModelRecord) {
        self.updated_at_unix_secs = now_unix_secs_cfg();
        if let Some(existing) = self
            .skipped_models
            .iter_mut()
            .find(|r| r.model_id == record.model_id)
        {
            *existing = record;
        } else {
            self.skipped_models.push(record);
            self.skipped_models
                .sort_by(|a, b| a.model_id.cmp(&b.model_id));
        }
    }

    /// Removes `model_id` if present, returning `true` if the list changed.
    pub fn remove_model(&mut self, model_id: &str) -> bool {
        let before = self.skipped_models.len();
        self.skipped_models.retain(|r| r.model_id != model_id);
        let changed = self.skipped_models.len() != before;
        if changed {
            self.updated_at_unix_secs = now_unix_secs_cfg();
        }
        changed
    }

    /// Returns the set of all skipped `model_id` values for O(1) exclusion checks.
    pub fn id_set(&self) -> HashSet<String> {
        self.skipped_models
            .iter()
            .map(|r| r.model_id.trim().to_string())
            .filter(|id| !id.is_empty())
            .collect()
    }
}

/// Loads the union of manually excluded model IDs (`excluded_models.ason`) and
/// VRAM-skipped model IDs (`vram_skipped_models.ason`).
pub fn load_all_excluded_model_ids(
    config: &AppConfig,
    excluded_override: Option<&Path>,
    skipped_override: Option<&Path>,
) -> Result<HashSet<String>, ConfigError> {
    let excluded_path =
        excluded_override.unwrap_or_else(|| Path::new(&config.paths.excluded_models_file));
    let skipped_path =
        skipped_override.unwrap_or_else(|| Path::new(&config.paths.vram_skipped_models_file));
    let mut ids = ExcludedModelsConfig::load_optional(excluded_path)?.id_set();
    let skipped_ids = VramSkippedModelsFile::load_optional(skipped_path)?.id_set();
    ids.extend(skipped_ids);
    Ok(ids)
}

fn now_unix_secs_cfg() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

/// Scoring scale and per-category weight configuration.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ScoringConfig {
    /// Maximum possible score per individual benchmark task (default `5.0`).
    pub max_score_per_task: f64,
    /// Per-category scoring weights.
    pub category_weights: Vec<CategoryWeight>,
}

/// Weight definition for a single benchmark category.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct CategoryWeight {
    /// Stable machine identifier matching tasks in the benchmark suite.
    pub id: String,
    /// Human-readable category name shown on reports and leaderboards.
    pub display_name: String,
    /// Relative weight applied when computing the total weighted score.
    pub weight: f64,
}

impl AppConfig {
    /// Loads and validates an `AppConfig` from an ASON file at `path`.
    pub fn load_from_file(path: &Path) -> Result<Self, ConfigError> {
        let content = fs::read_to_string(path).map_err(|source| ConfigError::Io {
            path: path.to_path_buf(),
            source,
        })?;
        Self::parse_ason(&content)
    }

    /// Parses and validates an `AppConfig` from an ASON string.
    pub fn parse_ason(input: &str) -> Result<Self, ConfigError> {
        let config: Self = ason::de_from_str(input)?;
        config.validate()?;
        Ok(config)
    }

    /// Validates semantic invariants across all configuration sections.
    pub fn validate(&self) -> Result<(), ConfigError> {
        if self.model_sources.is_empty() {
            return Err(ConfigError::Validation(
                "model_sources must contain at least one source".to_string(),
            ));
        }

        let mut source_names = HashSet::new();
        for src in &self.model_sources {
            if src.name.trim().is_empty() {
                return Err(ConfigError::Validation(
                    "model source name must not be empty".to_string(),
                ));
            }
            if src.path.trim().is_empty() {
                return Err(ConfigError::Validation(format!(
                    "model source '{}' has an empty path",
                    src.name
                )));
            }
            if !source_names.insert(src.name.as_str()) {
                return Err(ConfigError::Validation(format!(
                    "duplicate model source name '{}'",
                    src.name
                )));
            }
        }

        self.validate_llama_cpp()?;
        self.validate_runtime()?;
        self.validate_benchmarks()?;
        self.validate_paths()?;
        self.validate_scoring()?;
        Ok(())
    }

    fn validate_llama_cpp(&self) -> Result<(), ConfigError> {
        if self.llama_cpp.server_bin.trim().is_empty() {
            return Err(ConfigError::Validation(
                "llama_cpp.server_bin must not be empty".to_string(),
            ));
        }
        if self.llama_cpp.port == 0 {
            return Err(ConfigError::Validation(
                "llama_cpp.port must be greater than 0".to_string(),
            ));
        }
        if self.llama_cpp.kv_cache_type_k.trim().is_empty()
            || self.llama_cpp.kv_cache_type_v.trim().is_empty()
            || self.llama_cpp.kv_cache_fallback_type_k.trim().is_empty()
            || self.llama_cpp.kv_cache_fallback_type_v.trim().is_empty()
        {
            return Err(ConfigError::Validation(
                "llama_cpp KV-cache types must not be empty".to_string(),
            ));
        }
        if let Some(budget) = self.llama_cpp.vram_budget_override_bytes
            && budget == 0
        {
            return Err(ConfigError::Validation(
                "llama_cpp.vram_budget_override_bytes must be greater than 0 when set".to_string(),
            ));
        }
        if self.llama_cpp.max_context_cap == 0 {
            return Err(ConfigError::Validation(
                "llama_cpp.max_context_cap must be greater than 0".to_string(),
            ));
        }
        let mut prev = self.llama_cpp.max_context_cap;
        for &step in &self.llama_cpp.context_fallback_steps {
            if step == 0 {
                return Err(ConfigError::Validation(
                    "llama_cpp.context_fallback_steps must contain positive values".to_string(),
                ));
            }
            if step >= prev {
                return Err(ConfigError::Validation(format!(
                    "llama_cpp.context_fallback_steps must be strictly descending below max_context_cap ({prev}), got {step}"
                )));
            }
            prev = step;
        }
        Ok(())
    }

    fn validate_runtime(&self) -> Result<(), ConfigError> {
        if self.runtime.task_timeout_secs == 0
            || self.runtime.turn_timeout_secs == 0
            || self.runtime.load_timeout_secs == 0
        {
            return Err(ConfigError::Validation(
                "runtime timeouts must all be greater than 0".to_string(),
            ));
        }
        if self.runtime.max_turns_per_task == 0
            || self.runtime.max_tokens_per_turn == 0
            || self.runtime.thinking_max_tokens_per_turn == 0
        {
            return Err(ConfigError::Validation(
                "runtime turn and token limits must be greater than 0".to_string(),
            ));
        }
        if self.runtime.loop_repeat_window_chars == 0 || self.runtime.loop_repeat_threshold < 2 {
            return Err(ConfigError::Validation(
                "loop_repeat_window_chars must be > 0 and loop_repeat_threshold >= 2".to_string(),
            ));
        }
        if self.runtime.max_parallel_tasks == 0 {
            return Err(ConfigError::Validation(
                "runtime.max_parallel_tasks must be >= 1".to_string(),
            ));
        }
        if let Some(ref effort) = self.runtime.default_reasoning_effort
            && effort.trim().is_empty()
        {
            return Err(ConfigError::Validation(
                "runtime.default_reasoning_effort must not be blank when set".to_string(),
            ));
        }
        if let Some(budget) = self.runtime.reasoning_budget_tokens
            && (budget == 0 || budget >= self.runtime.thinking_max_tokens_per_turn)
        {
            return Err(ConfigError::Validation(format!(
                "runtime.reasoning_budget_tokens ({budget}) must be in 1..thinking_max_tokens_per_turn ({})",
                self.runtime.thinking_max_tokens_per_turn
            )));
        }
        for (idx, ov) in self.runtime.sampling_overrides.iter().enumerate() {
            if let Some(ref effort) = ov.reasoning_effort
                && effort.trim().is_empty()
            {
                return Err(ConfigError::Validation(format!(
                    "runtime.sampling_overrides[{idx}].reasoning_effort must not be blank when set"
                )));
            }
            if let Some(budget) = ov.reasoning_budget_tokens
                && (budget == 0 || budget >= self.runtime.thinking_max_tokens_per_turn)
            {
                return Err(ConfigError::Validation(format!(
                    "runtime.sampling_overrides[{idx}].reasoning_budget_tokens ({budget}) must be in 1..thinking_max_tokens_per_turn ({})",
                    self.runtime.thinking_max_tokens_per_turn
                )));
            }
        }
        Ok(())
    }

    fn validate_benchmarks(&self) -> Result<(), ConfigError> {
        if self.micro_benchmark.prompt_lengths.is_empty()
            || self.micro_benchmark.prompt_lengths.contains(&0)
        {
            return Err(ConfigError::Validation(
                "micro_benchmark.prompt_lengths must be non-empty and positive".to_string(),
            ));
        }
        if self.micro_benchmark.decode_tokens == 0 || self.micro_benchmark.measured_runs == 0 {
            return Err(ConfigError::Validation(
                "micro_benchmark.decode_tokens and measured_runs must be > 0".to_string(),
            ));
        }
        if self.context_probes.lengths.is_empty() || self.context_probes.lengths.contains(&0) {
            return Err(ConfigError::Validation(
                "context_probes.lengths must be non-empty and positive".to_string(),
            ));
        }
        Ok(())
    }

    fn validate_paths(&self) -> Result<(), ConfigError> {
        let required = [
            ("inventory_file", &self.paths.inventory_file),
            ("excluded_models_file", &self.paths.excluded_models_file),
            (
                "vram_skipped_models_file",
                &self.paths.vram_skipped_models_file,
            ),
            ("suite_file", &self.paths.suite_file),
            ("results_dir", &self.paths.results_dir),
            ("scores_file", &self.paths.scores_file),
            ("leaderboard_data_file", &self.paths.leaderboard_data_file),
        ];
        for (field, value) in required {
            if value.trim().is_empty() {
                return Err(ConfigError::Validation(format!(
                    "paths.{field} must not be empty"
                )));
            }
        }
        Ok(())
    }

    fn validate_scoring(&self) -> Result<(), ConfigError> {
        if !self.scoring.max_score_per_task.is_finite() || self.scoring.max_score_per_task <= 0.0 {
            return Err(ConfigError::Validation(
                "scoring.max_score_per_task must be a finite positive number".to_string(),
            ));
        }
        if self.scoring.category_weights.is_empty() {
            return Err(ConfigError::Validation(
                "scoring.category_weights must contain at least one category".to_string(),
            ));
        }
        let mut seen_ids = HashSet::new();
        for cat in &self.scoring.category_weights {
            if cat.id.trim().is_empty() {
                return Err(ConfigError::Validation(
                    "category_weights id must not be empty".to_string(),
                ));
            }
            if cat.display_name.trim().is_empty() {
                return Err(ConfigError::Validation(format!(
                    "category '{}' display_name must not be empty",
                    cat.id
                )));
            }
            if !cat.weight.is_finite() || cat.weight <= 0.0 {
                return Err(ConfigError::Validation(format!(
                    "category '{}' weight must be a finite positive number",
                    cat.id
                )));
            }
            if !seen_ids.insert(cat.id.as_str()) {
                return Err(ConfigError::Validation(format!(
                    "duplicate category id '{}'",
                    cat.id
                )));
            }
        }
        Ok(())
    }
}

/// Expands a leading `~/` (or exact `"~"`) against the current user's home directory.
pub fn expand_tilde(raw: &str) -> PathBuf {
    expand_tilde_with_home(raw, dirs::home_dir().as_deref())
}

fn expand_tilde_with_home(raw: &str, home: Option<&Path>) -> PathBuf {
    if raw == "~"
        && let Some(home_dir) = home
    {
        return home_dir.to_path_buf();
    }
    if let Some(rest) = raw.strip_prefix("~/")
        && let Some(home_dir) = home
    {
        return home_dir.join(rest);
    }
    PathBuf::from(raw)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_repository_config_ason() {
        let repo_config_path = Path::new(env!("CARGO_MANIFEST_DIR")).join("config.ason");
        let cfg = AppConfig::load_from_file(&repo_config_path)
            .unwrap_or_else(|e| panic!("failed to load config.ason: {e}"));

        assert_eq!(cfg.model_sources.len(), 2);
        assert_eq!(cfg.model_sources[0].layout, RepoLayout::TwoLevel);
        assert_eq!(cfg.model_sources[1].layout, RepoLayout::HuggingFaceHub);
        assert_eq!(cfg.llama_cpp.max_context_cap, 32_768);
        assert_eq!(cfg.llama_cpp.kv_cache_type_k, "f16");
        assert_eq!(cfg.llama_cpp.kv_cache_fallback_type_k, "q8_0");
        assert!(!cfg.llama_cpp.allow_partial_offload_fallback);
        assert_eq!(cfg.llama_cpp.vram_reserve_bytes, 1_073_741_824);
        assert!(cfg.llama_cpp.disable_multimodal);
        assert!(cfg.llama_cpp.enable_speculative_benchmark);
        assert_eq!(cfg.scoring.category_weights.len(), 18);
        assert_eq!(cfg.context_probes.lengths, vec![8192, 16384, 32768]);
        assert_eq!(
            cfg.runtime.default_reasoning_effort.as_deref(),
            Some("medium")
        );
        assert_eq!(cfg.runtime.reasoning_budget_tokens, Some(6144));
        assert!(
            cfg.runtime
                .reasoning_budget_message
                .as_deref()
                .is_some_and(|m| !m.trim().is_empty())
        );
    }

    #[test]
    fn rejects_invalid_config_cases() {
        let repo_config_path = Path::new(env!("CARGO_MANIFEST_DIR")).join("config.ason");
        let base = AppConfig::load_from_file(&repo_config_path).unwrap();

        let mut empty_sources = base.clone();
        empty_sources.model_sources.clear();
        assert!(matches!(
            empty_sources.validate(),
            Err(ConfigError::Validation(_))
        ));

        let mut bad_weight = base.clone();
        bad_weight.scoring.category_weights[0].weight = 0.0;
        assert!(matches!(
            bad_weight.validate(),
            Err(ConfigError::Validation(_))
        ));

        let mut dup_cat = base.clone();
        let first = dup_cat.scoring.category_weights[0].clone();
        dup_cat.scoring.category_weights.push(first);
        assert!(matches!(
            dup_cat.validate(),
            Err(ConfigError::Validation(_))
        ));

        let mut non_descending_ctx = base.clone();
        non_descending_ctx.llama_cpp.context_fallback_steps = vec![32768, 65536];
        assert!(matches!(
            non_descending_ctx.validate(),
            Err(ConfigError::Validation(_))
        ));

        let mut zero_parallel = base.clone();
        zero_parallel.runtime.max_parallel_tasks = 0;
        assert!(matches!(
            zero_parallel.validate(),
            Err(ConfigError::Validation(_))
        ));

        let mut zero_budget = base.clone();
        zero_budget.runtime.reasoning_budget_tokens = Some(0);
        assert!(matches!(
            zero_budget.validate(),
            Err(ConfigError::Validation(_))
        ));

        let mut max_budget = base.clone();
        max_budget.runtime.reasoning_budget_tokens =
            Some(max_budget.runtime.thinking_max_tokens_per_turn);
        assert!(matches!(
            max_budget.validate(),
            Err(ConfigError::Validation(_))
        ));

        let mut blank_effort = base;
        blank_effort.runtime.default_reasoning_effort = Some("  ".to_string());
        assert!(matches!(
            blank_effort.validate(),
            Err(ConfigError::Validation(_))
        ));
    }

    #[test]
    fn expands_tilde_paths() {
        let fake_home = Path::new("/home/tester");
        assert_eq!(
            expand_tilde_with_home("~/MODELS/lmstudio/models", Some(fake_home)),
            PathBuf::from("/home/tester/MODELS/lmstudio/models")
        );
        assert_eq!(
            expand_tilde_with_home("~", Some(fake_home)),
            PathBuf::from("/home/tester")
        );
        assert_eq!(
            expand_tilde_with_home("/opt/models", Some(fake_home)),
            PathBuf::from("/opt/models")
        );
    }

    #[test]
    fn parses_repository_excluded_models_ason_and_optional_missing() {
        let repo_excluded = Path::new(env!("CARGO_MANIFEST_DIR")).join("excluded_models.ason");
        let cfg = ExcludedModelsConfig::load_from_file(&repo_excluded)
            .unwrap_or_else(|e| panic!("failed to load excluded_models.ason: {e}"));
        let ids = cfg.id_set();
        assert_eq!(ids.len(), 4);
        assert!(ids.contains("prism-ml/Ternary-Bonsai-2-4B-Q2_0"));
        assert!(ids.contains("prism-ml/Ternary-Bonsai-2-9B-Q2_0"));
        assert!(ids.contains("prism-ml/Ternary-Bonsai-27B-Q2_0"));
        assert!(ids.contains("prism-ml/Ternary-Bonsai-2-27B-Q2_0"));

        let missing = ExcludedModelsConfig::load_optional(Path::new("/nonexistent/excluded.ason"))
            .expect("missing optional excluded file returns empty");
        assert!(missing.excluded_model_ids.is_empty());
    }

    #[test]
    fn vram_skipped_models_roundtrip_and_upsert() {
        let dir = std::env::temp_dir().join("asmb_vram_skipped_test");
        let _ = fs::remove_dir_all(&dir);
        let path = dir.join("vram_skipped_models.ason");

        let empty = VramSkippedModelsFile::load_optional(&path).expect("missing returns empty");
        assert!(empty.skipped_models.is_empty());

        let mut reg = empty;
        reg.upsert(VramSkippedModelRecord {
            model_id: "org/BigModel-27B-Q4_K_M".to_string(),
            quantization: "Q4_K_M".to_string(),
            total_size_bytes: 16_000_000_000,
            vram_total_bytes: Some(17_179_869_184),
            vram_budget_bytes: 16_106_127_360,
            min_estimated_vram_bytes: Some(18_500_000_000),
            reason: "exceeds 15 GiB VRAM budget even at 8K q8_0".to_string(),
            attempted_steps: vec!["32768/f16: 20.1 GiB".to_string()],
            recorded_at_unix_secs: 100,
        });
        reg.save_atomic(&path).expect("save atomic");

        let loaded = VramSkippedModelsFile::load_optional(&path).expect("reload");
        assert_eq!(loaded.skipped_models.len(), 1);
        assert!(loaded.id_set().contains("org/BigModel-27B-Q4_K_M"));

        let mut updated = loaded;
        assert!(updated.remove_model("org/BigModel-27B-Q4_K_M"));
        assert!(updated.skipped_models.is_empty());
        let _ = fs::remove_dir_all(&dir);
    }
}
