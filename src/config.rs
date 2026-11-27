//! Configuration schema, ASON loading, and validation.

use std::collections::HashSet;
use std::fs;
use std::path::{Path, PathBuf};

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
    /// KV-cache quantization type for keys (e.g., `"q8_0"`).
    pub kv_cache_type_k: String,
    /// KV-cache quantization type for values (e.g., `"q8_0"`).
    pub kv_cache_type_v: String,
    /// Maximum context window cap applied to all models (e.g., `262144` for 256K).
    pub max_context_cap: u32,
    /// Descending context sizes tried if loading at the initial context fails (OOM).
    pub context_fallback_steps: Vec<u32>,
    /// Whether to retry with partial GPU offload if full GPU offload fails.
    pub allow_partial_offload_fallback: bool,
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
    /// Trailing character window size checked for infinite repetition loops.
    pub loop_repeat_window_chars: u32,
    /// Consecutive repeated windows required to trigger loop interruption.
    pub loop_repeat_threshold: u32,
    /// Whether thinking/reasoning mode is enabled by default when supported.
    pub enable_thinking_by_default: bool,
    /// Optional per-model sampling overrides when defaults need customization.
    pub sampling_overrides: Vec<SamplingOverride>,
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
        assert_eq!(cfg.llama_cpp.max_context_cap, 262_144);
        assert_eq!(cfg.scoring.category_weights.len(), 9);
        assert_eq!(cfg.context_probes.lengths, vec![8192, 16384, 32768]);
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

        let mut non_descending_ctx = base;
        non_descending_ctx.llama_cpp.context_fallback_steps = vec![32768, 65536];
        assert!(matches!(
            non_descending_ctx.validate(),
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
        assert_eq!(ids.len(), 6);
        assert!(ids.contains("unsloth/gpt-oss-20b-Q2_K"));
        assert!(ids.contains("unsloth/Qwen3.6-35B-A3B-UD-IQ2_XXS"));
        assert!(ids.contains("prism-ml/Ternary-Bonsai-2-4B-Q2_0"));
        assert!(ids.contains("prism-ml/Ternary-Bonsai-2-9B-Q2_0"));
        assert!(ids.contains("prism-ml/Ternary-Bonsai-27B-Q2_0"));
        assert!(ids.contains("prism-ml/Ternary-Bonsai-2-27B-Q2_0"));

        let missing = ExcludedModelsConfig::load_optional(Path::new("/nonexistent/excluded.ason"))
            .expect("missing optional excluded file returns empty");
        assert!(missing.excluded_model_ids.is_empty());
    }
}
