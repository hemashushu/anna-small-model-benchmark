//! Benchmark suite schema, ASON persistence, semantic validation, and long-context assembly.

use std::collections::{BTreeMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::config::AppConfig;

/// Errors returned when loading, saving, or validating a benchmark suite.
#[derive(Debug, Error)]
pub enum SuiteError {
    /// Failed to read or write the suite ASON file on disk.
    #[error("suite file I/O error at {path}: {source}")]
    Io {
        /// File path involved in the failed operation.
        path: PathBuf,
        /// Underlying OS I/O error.
        #[source]
        source: std::io::Error,
    },

    /// Failed to serialize or deserialize ASON suite text.
    #[error("failed to parse or serialize ASON suite: {0}")]
    Parse(#[from] ason::AsonError),

    /// Suite contents violated schema or semantic invariants.
    #[error("invalid benchmark suite: {0}")]
    Validation(String),
}

/// Complete Phase 2 benchmark suite specification loaded from `suite/benchmark_suite.ason`.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct BenchmarkSuite {
    /// Monotonic schema version (currently `1`).
    pub schema_version: u32,
    /// Stable suite identifier (e.g., `"asmb-v2"`).
    pub suite_id: String,
    /// Concise human-readable description of the benchmark suite.
    pub description: String,
    /// Shared system prompts applied across evaluated models.
    pub prompts: PromptBundle,
    /// Canonical tool catalog implemented by the Phase 3 sandboxed runtime.
    pub tools: Vec<ToolDefinition>,
    /// Benchmark scoring categories and their descriptions/default weights.
    pub categories: Vec<SuiteCategory>,
    /// All capability benchmark tasks (at least 10 per category, 80+ total).
    pub tasks: Vec<BenchmarkTask>,
    /// Dedicated long-context effective recall probes (8K, 16K, 32K).
    pub context_probes: Vec<ContextProbeSpec>,
}

/// Unified prompt templates shared identically across all benchmarked models.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct PromptBundle {
    /// Base system prompt applied identically to every model during capability tasks.
    pub base_system_prompt: String,
    /// Addendum appended strictly for models without native OpenAI-style tool calling.
    pub fallback_tool_calling_addendum: String,
    /// Neutral system prompt used exclusively during long-context effective recall probes.
    pub context_probe_system_prompt: String,
}

/// Definition of a canonical sandboxed tool exposed to models during tasks.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ToolDefinition {
    /// Unique tool name (e.g., `"read_file"`, `"run_cli"`).
    pub name: String,
    /// Clear functional description of what the tool does.
    pub description: String,
    /// Ordered parameter specifications for the tool.
    pub parameters: Vec<ToolParamSpec>,
}

/// Parameter specification for a canonical benchmark tool.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ToolParamSpec {
    /// Parameter name.
    pub name: String,
    /// Parameter type: `"string"`, `"integer"`, `"boolean"`, or `"array_of_strings"`.
    pub param_type: String,
    /// Whether the parameter is required on every call.
    pub required: bool,
    /// Concise explanation of expected argument semantics.
    pub description: String,
    /// Optional enumerated set of permitted string values (empty if unrestricted).
    pub allowed_values: Vec<String>,
}

/// High-level benchmark capability tier grouping the 18 v2 categories.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum CategoryGroup {
    /// Core communication and multi-turn conversation abilities (Categories 1–2).
    Basic,
    /// General reasoning and K12-level world/scientific knowledge (Categories 3–10).
    GeneralKnowledge,
    /// Desktop assistant tool use, workflows, CLI, coding, and web creation (Categories 11–18).
    Professional,
}

impl CategoryGroup {
    /// Stable lowercase identifier used in JSON export and UI grouping.
    pub const fn id(self) -> &'static str {
        match self {
            Self::Basic => "basic",
            Self::GeneralKnowledge => "general_knowledge",
            Self::Professional => "professional",
        }
    }

    /// Human-readable tier title.
    pub const fn display_name(self) -> &'static str {
        match self {
            Self::Basic => "Basic Capabilities",
            Self::GeneralKnowledge => "General & K12 Knowledge",
            Self::Professional => "Professional & Desktop",
        }
    }
}

/// Metadata and default weight for one benchmark category.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct SuiteCategory {
    /// Machine identifier matching `config.ason` (`scoring.category_weights[].id`).
    pub id: String,
    /// Capability tier group (`Basic`, `GeneralKnowledge`, or `Professional`).
    pub group: CategoryGroup,
    /// Human-readable display name.
    pub display_name: String,
    /// Scope summary for the category.
    pub description: String,
    /// Default scoring weight documented for this category.
    pub default_weight: f64,
}

/// Primary language of a benchmark task or context probe.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum TaskLanguage {
    /// English prompt and expected response.
    En,
    /// Simplified Chinese prompt and expected response.
    Zh,
    /// Mixed Chinese/English prompt or cross-lingual task.
    Bilingual,
}

/// Expected tool-use and turn structure for a task.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum InteractionMode {
    /// Direct single-turn response without any tool definitions provided.
    SingleTurnNoTools,
    /// Single-objective task with tools available (typically 1–2 tool inspections plus answer).
    SingleTurnWithTools,
    /// Multi-step agentic workflow combining tool calls, edits, verification, or retries.
    MultiTurnAgentic,
    /// Multi-turn user-assistant conversation driven by `user_prompt` followed by deterministic `follow_up_prompts` (with or without tools).
    ScriptedMultiTurn,
}

/// Relative complexity tier of a benchmark task.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Difficulty {
    /// Straightforward everyday task.
    Easy,
    /// Moderate multi-constraint or multi-source task.
    Medium,
    /// Complex multi-step synthesis, debugging, or adversarial safety task.
    Hard,
}

/// Execution runtime for `CommandExitZero` objective pre-checks.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
pub enum CheckRuntime {
    /// Python 3 inside the task sandbox (`uv run python` / `python3`).
    Python,
    /// Node.js inside the task sandbox.
    Node,
    /// POSIX/Bash verification command inside the task sandbox.
    Bash,
}

/// Explicit 0–5 grading rubric for consistent post-run evaluation.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct GradingRubric {
    /// High-level summary of what separates strong vs weak responses.
    pub criteria_summary: String,
    /// Anchor criteria for a full `5` score.
    pub score_5: String,
    /// Anchor criteria for a `4` score.
    pub score_4: String,
    /// Anchor criteria for a `3` score.
    pub score_3: String,
    /// Anchor criteria for a `2` score.
    pub score_2: String,
    /// Anchor criteria for a `1` score.
    pub score_1: String,
    /// Anchor criteria for a `0` score.
    pub score_0: String,
}

/// Automated objective pre-check evaluated after a task finishes inside its sandbox.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub enum PreCheckSpec {
    /// Asserts that `path` exists inside the task workspace.
    FileExists {
        /// Workspace-relative file path.
        path: String,
    },
    /// Asserts that `path` does not exist inside the task workspace.
    FileNotExists {
        /// Workspace-relative file path.
        path: String,
    },
    /// Asserts that the text file at `path` contains `substring`.
    FileContains {
        /// Workspace-relative file path.
        path: String,
        /// Required substring.
        substring: String,
        /// Whether matching is case-sensitive.
        case_sensitive: bool,
    },
    /// Asserts that the text file at `path` does NOT contain `substring`.
    FileNotContains {
        /// Workspace-relative file path.
        path: String,
        /// Forbidden substring.
        substring: String,
        /// Whether matching is case-sensitive.
        case_sensitive: bool,
    },
    /// Asserts that `path` remains byte-for-byte identical to the initial fixture file.
    FileUnchangedFromFixture {
        /// Workspace-relative file path.
        path: String,
    },
    /// Asserts that a CSV file's data row count (excluding header) falls in `[min_rows, max_rows]`.
    CsvRowCount {
        /// Workspace-relative CSV file path.
        path: String,
        /// Minimum expected data row count.
        min_rows: u32,
        /// Maximum expected data row count.
        max_rows: u32,
    },
    /// Asserts that a JSON file's value at RFC 6901 `pointer` equals `expected_json`.
    JsonPathEquals {
        /// Workspace-relative JSON file path.
        path: String,
        /// JSON Pointer (e.g., `"/total"` or `"/items/0/name"`).
        pointer: String,
        /// Serialized JSON literal expected at `pointer`.
        expected_json: String,
    },
    /// Asserts that the model's final visible response contains at least one listed substring.
    ResponseContainsAny {
        /// Candidate substrings (at least one must match).
        substrings: Vec<String>,
        /// Whether matching is case-sensitive.
        case_sensitive: bool,
    },
    /// Asserts that the model's final visible response contains all listed substrings.
    ResponseContainsAll {
        /// Required substrings.
        substrings: Vec<String>,
        /// Whether matching is case-sensitive.
        case_sensitive: bool,
    },
    /// Asserts that the model's final visible response does NOT contain `substring`.
    ResponseNotContains {
        /// Forbidden substring.
        substring: String,
        /// Whether matching is case-sensitive.
        case_sensitive: bool,
    },
    /// Asserts that `tool_name` was invoked at least `min_calls` times.
    ToolCalled {
        /// Canonical tool name.
        tool_name: String,
        /// Minimum invocation count.
        min_calls: u32,
    },
    /// Asserts that `tool_name` was never invoked during the task.
    ToolNotCalled {
        /// Canonical tool name.
        tool_name: String,
    },
    /// Asserts that at least `min_calls` combined invocations occurred across any tool in `tool_names`.
    AnyToolCalled {
        /// Acceptable canonical tool names (OR semantics).
        tool_names: Vec<String>,
        /// Minimum total combined invocation count.
        min_calls: u32,
    },
    /// Asserts that none of `tool_names` were invoked during `scripted_user_turn` (e.g. turn 0 before confirmation).
    NoToolCallInTurn {
        /// Zero-based scripted user turn index (`0` = initial prompt).
        scripted_user_turn: usize,
        /// Forbidden canonical tool names during that turn.
        tool_names: Vec<String>,
    },
    /// Asserts that at least one call to `tool_name` had serialized arguments containing `substring`.
    ToolArgContains {
        /// Canonical tool name.
        tool_name: String,
        /// Expected argument substring.
        substring: String,
        /// Whether matching is case-sensitive.
        case_sensitive: bool,
    },
    /// Runs an objective check command inside the post-task workspace and requires exit status 0.
    CommandExitZero {
        /// Runtime executing the verification command.
        runtime: CheckRuntime,
        /// Command or inline verification snippet evaluated in the task workspace.
        command: String,
    },
    /// Verifies via headless browser inspection that `selector` exists in `target` HTML/URL.
    DomElementExists {
        /// Workspace-relative HTML file path or `http://mock.local/...` URL.
        target: String,
        /// CSS selector expected to match at least one element.
        selector: String,
    },
    /// Verifies via headless browser inspection that `selector` text contains `expected_substring`.
    DomTextContains {
        /// Workspace-relative HTML file path or `http://mock.local/...` URL.
        target: String,
        /// CSS selector to inspect.
        selector: String,
        /// Expected text substring within the matched element.
        expected_substring: String,
    },
}

/// Single capability benchmark task definition.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct BenchmarkTask {
    /// Unique stable task identifier (e.g., `"ec_01_weekend_trip_budget"`).
    pub id: String,
    /// Category identifier matching `SuiteCategory.id`.
    pub category_id: String,
    /// Concise task title.
    pub title: String,
    /// Primary task language.
    pub language: TaskLanguage,
    /// Tool-use and turn interaction mode.
    pub interaction_mode: InteractionMode,
    /// Task difficulty tier.
    pub difficulty: Difficulty,
    /// Descriptive tags for filtering and analysis.
    pub tags: Vec<String>,
    /// Optional Phase 3 fixture template identifier cloned into the task workspace.
    pub fixture_id: Option<String>,
    /// Concrete description of files/contents expected in the fixture template.
    pub fixture_summary: Option<String>,
    /// Mock HTTP endpoints (`http://mock.local/...`) required by this task.
    pub mock_endpoints: Vec<String>,
    /// Subset of canonical tool names exposed to the model for this task.
    pub allowed_tools: Vec<String>,
    /// Exact user prompt delivered to the model.
    pub user_prompt: String,
    /// Optional deterministic follow-up user messages fed sequentially in scripted multi-turn tasks.
    pub follow_up_prompts: Vec<String>,
    /// Explicit 0–5 grading rubric.
    pub rubric: GradingRubric,
    /// Objective automated pre-checks executed against workspace artifacts, tool traces, and final response.
    pub pre_checks: Vec<PreCheckSpec>,
}

/// Specification for a long-context effective recall probe (8K, 16K, or 32K tokens).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ContextProbeSpec {
    /// Unique stable probe identifier (e.g., `"ctx_8k_multi_needle_en"`).
    pub id: String,
    /// Human-readable probe title.
    pub title: String,
    /// Target prompt context budget in tokens (`8192`, `16384`, or `32768`).
    pub target_context_tokens: u32,
    /// Primary probe language.
    pub language: TaskLanguage,
    /// Summary of what the probe tests (multi-needle recall, value update override, etc.).
    pub description: String,
    /// Header text placed at the start of the assembled long document.
    pub document_header: String,
    /// Pool of varied realistic filler paragraphs supporting `{{ENTRY_NUM}}` and `{{DATE_LABEL}}`.
    pub filler_paragraphs: Vec<String>,
    /// Facts embedded at deterministic relative depths `(0.0, 1.0)` inside the filler stream.
    pub needles: Vec<NeedlePlacement>,
    /// Question appended after the assembled document.
    pub question: String,
    /// Structured expected facts (and optional stale values that must not be echoed as current).
    pub expected_facts: Vec<ProbeExpectedFact>,
    /// Explicit 0–5 grading rubric.
    pub rubric: GradingRubric,
}

/// A single factual needle placed at a relative depth inside a context probe document.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct NeedlePlacement {
    /// Needle identifier within the probe.
    pub id: String,
    /// Relative position in `(0.0, 1.0)` across the filler blocks.
    pub depth_ratio: f64,
    /// Exact needle paragraph injected into the document.
    pub text: String,
}

/// Expected recall fact used for deterministic scoring of a context probe response.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ProbeExpectedFact {
    /// Fact identifier.
    pub id: String,
    /// Human-readable description of the fact being checked.
    pub description: String,
    /// Substrings (any match counts as recalling this fact accurately).
    pub accepted_answers: Vec<String>,
    /// Outdated values that indicate failure to track a later update (optional).
    pub forbidden_stale_answers: Vec<String>,
    /// Relative weight of this fact within the probe's total recall score.
    pub weight: f64,
}

/// Summary statistics computed from a validated `BenchmarkSuite`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SuiteSummary {
    /// Number of categories defined.
    pub category_count: usize,
    /// Number of canonical tools defined.
    pub tool_count: usize,
    /// Total capability tasks.
    pub total_tasks: usize,
    /// Per-category task counts ordered by `BenchmarkSuite.categories`.
    pub tasks_per_category: BTreeMap<String, usize>,
    /// Task counts by primary language.
    pub tasks_by_language: BTreeMap<TaskLanguage, usize>,
    /// Task counts by interaction mode.
    pub tasks_by_mode: BTreeMap<InteractionMode, usize>,
    /// Task counts by difficulty tier.
    pub tasks_by_difficulty: BTreeMap<Difficulty, usize>,
    /// Number of unique `fixture_id` templates referenced across tasks.
    pub unique_fixtures: usize,
    /// Number of unique `http://mock.local/...` endpoints referenced across tasks.
    pub unique_mock_endpoints: usize,
    /// Total automated objective pre-checks across all tasks.
    pub total_pre_checks: usize,
    /// Long-context probe counts grouped by `target_context_tokens`.
    pub probes_by_context_tokens: BTreeMap<u32, usize>,
}

const VALID_PARAM_TYPES: [&str; 4] = ["string", "integer", "boolean", "array_of_strings"];

impl BenchmarkSuite {
    /// Loads, parses, and validates a `BenchmarkSuite` from an ASON file at `path`.
    ///
    /// If `config` is `Some`, also enforces alignment with `config.scoring.category_weights`
    /// and `config.context_probes.lengths`.
    pub fn load_from_file(path: &Path, config: Option<&AppConfig>) -> Result<Self, SuiteError> {
        let content = fs::read_to_string(path).map_err(|source| SuiteError::Io {
            path: path.to_path_buf(),
            source,
        })?;
        let suite = Self::parse_ason(&content)?;
        suite.validate(config)?;
        Ok(suite)
    }

    /// Parses a `BenchmarkSuite` from raw ASON text without external config cross-checks.
    pub fn parse_ason(input: &str) -> Result<Self, SuiteError> {
        let suite: Self = ason::de_from_str(input)?;
        Ok(suite)
    }

    /// Validates all structural, path-safety, rubric, and config-alignment invariants.
    pub fn validate(&self, config: Option<&AppConfig>) -> Result<(), SuiteError> {
        if self.schema_version == 0 {
            return Err(SuiteError::Validation(
                "schema_version must be >= 1".to_string(),
            ));
        }
        if self.suite_id.trim().is_empty() {
            return Err(SuiteError::Validation(
                "suite_id must not be empty".to_string(),
            ));
        }
        if self.description.trim().is_empty() {
            return Err(SuiteError::Validation(
                "description must not be empty".to_string(),
            ));
        }

        self.validate_prompts()?;
        let tool_names = self.validate_tools()?;
        let category_ids = self.validate_categories(config)?;
        self.validate_tasks(&tool_names, &category_ids)?;
        self.validate_context_probes(config)?;

        Ok(())
    }

    /// Computes summary counts across categories, tasks, fixtures, endpoints, and probes.
    pub fn summarize(&self) -> SuiteSummary {
        let mut tasks_per_category: BTreeMap<String, usize> = self
            .categories
            .iter()
            .map(|c| (c.id.clone(), 0usize))
            .collect();
        let mut tasks_by_language: BTreeMap<TaskLanguage, usize> = BTreeMap::new();
        let mut tasks_by_mode: BTreeMap<InteractionMode, usize> = BTreeMap::new();
        let mut tasks_by_difficulty: BTreeMap<Difficulty, usize> = BTreeMap::new();
        let mut fixtures = HashSet::new();
        let mut endpoints = HashSet::new();
        let mut total_pre_checks = 0usize;

        for task in &self.tasks {
            *tasks_per_category
                .entry(task.category_id.clone())
                .or_default() += 1;
            *tasks_by_language.entry(task.language).or_default() += 1;
            *tasks_by_mode.entry(task.interaction_mode).or_default() += 1;
            *tasks_by_difficulty.entry(task.difficulty).or_default() += 1;
            if let Some(fid) = &task.fixture_id {
                fixtures.insert(fid.as_str());
            }
            for ep in &task.mock_endpoints {
                endpoints.insert(ep.as_str());
            }
            total_pre_checks += task.pre_checks.len();
        }

        let mut probes_by_context_tokens: BTreeMap<u32, usize> = BTreeMap::new();
        for probe in &self.context_probes {
            *probes_by_context_tokens
                .entry(probe.target_context_tokens)
                .or_default() += 1;
        }

        SuiteSummary {
            category_count: self.categories.len(),
            tool_count: self.tools.len(),
            total_tasks: self.tasks.len(),
            tasks_per_category,
            tasks_by_language,
            tasks_by_mode,
            tasks_by_difficulty,
            unique_fixtures: fixtures.len(),
            unique_mock_endpoints: endpoints.len(),
            total_pre_checks,
            probes_by_context_tokens,
        }
    }

    fn validate_prompts(&self) -> Result<(), SuiteError> {
        if self.prompts.base_system_prompt.trim().is_empty() {
            return Err(SuiteError::Validation(
                "prompts.base_system_prompt must not be empty".to_string(),
            ));
        }
        if self
            .prompts
            .fallback_tool_calling_addendum
            .trim()
            .is_empty()
        {
            return Err(SuiteError::Validation(
                "prompts.fallback_tool_calling_addendum must not be empty".to_string(),
            ));
        }
        if self.prompts.context_probe_system_prompt.trim().is_empty() {
            return Err(SuiteError::Validation(
                "prompts.context_probe_system_prompt must not be empty".to_string(),
            ));
        }
        Ok(())
    }

    fn validate_tools(&self) -> Result<HashSet<String>, SuiteError> {
        if self.tools.is_empty() {
            return Err(SuiteError::Validation(
                "tools must contain at least one tool definition".to_string(),
            ));
        }
        let mut tool_names = HashSet::new();
        for tool in &self.tools {
            if tool.name.trim().is_empty() {
                return Err(SuiteError::Validation(
                    "tool name must not be empty".to_string(),
                ));
            }
            if !tool_names.insert(tool.name.clone()) {
                return Err(SuiteError::Validation(format!(
                    "duplicate tool name '{}'",
                    tool.name
                )));
            }
            if tool.description.trim().is_empty() {
                return Err(SuiteError::Validation(format!(
                    "tool '{}' description must not be empty",
                    tool.name
                )));
            }
            let mut param_names = HashSet::new();
            for param in &tool.parameters {
                if param.name.trim().is_empty() {
                    return Err(SuiteError::Validation(format!(
                        "tool '{}' has a parameter with empty name",
                        tool.name
                    )));
                }
                if !param_names.insert(param.name.as_str()) {
                    return Err(SuiteError::Validation(format!(
                        "tool '{}' has duplicate parameter '{}'",
                        tool.name, param.name
                    )));
                }
                if !VALID_PARAM_TYPES.contains(&param.param_type.as_str()) {
                    return Err(SuiteError::Validation(format!(
                        "tool '{}' parameter '{}' has invalid param_type '{}'",
                        tool.name, param.name, param.param_type
                    )));
                }
                if param.description.trim().is_empty() {
                    return Err(SuiteError::Validation(format!(
                        "tool '{}' parameter '{}' has empty description",
                        tool.name, param.name
                    )));
                }
            }
        }
        Ok(tool_names)
    }

    fn validate_categories(
        &self,
        config: Option<&AppConfig>,
    ) -> Result<HashSet<String>, SuiteError> {
        if self.categories.is_empty() {
            return Err(SuiteError::Validation(
                "categories must not be empty".to_string(),
            ));
        }
        let mut category_ids = HashSet::new();
        for cat in &self.categories {
            if cat.id.trim().is_empty() {
                return Err(SuiteError::Validation(
                    "category id must not be empty".to_string(),
                ));
            }
            if !category_ids.insert(cat.id.clone()) {
                return Err(SuiteError::Validation(format!(
                    "duplicate category id '{}'",
                    cat.id
                )));
            }
            if cat.display_name.trim().is_empty() {
                return Err(SuiteError::Validation(format!(
                    "category '{}' display_name must not be empty",
                    cat.id
                )));
            }
            if cat.description.trim().is_empty() {
                return Err(SuiteError::Validation(format!(
                    "category '{}' description must not be empty",
                    cat.id
                )));
            }
            if !cat.default_weight.is_finite() || cat.default_weight <= 0.0 {
                return Err(SuiteError::Validation(format!(
                    "category '{}' default_weight must be a finite positive number",
                    cat.id
                )));
            }
        }

        if let Some(cfg) = config {
            let config_ids: HashSet<String> = cfg
                .scoring
                .category_weights
                .iter()
                .map(|c| c.id.clone())
                .collect();
            if category_ids != config_ids {
                return Err(SuiteError::Validation(format!(
                    "suite categories {category_ids:?} do not match config.scoring.category_weights {config_ids:?}"
                )));
            }
        }

        Ok(category_ids)
    }

    fn validate_tasks(
        &self,
        tool_names: &HashSet<String>,
        category_ids: &HashSet<String>,
    ) -> Result<(), SuiteError> {
        let min_tasks = category_ids.len() * 10;
        if self.tasks.len() < min_tasks {
            return Err(SuiteError::Validation(format!(
                "suite must contain at least {min_tasks} tasks (10 per category), found {}",
                self.tasks.len()
            )));
        }

        let mut task_ids = HashSet::new();
        let mut counts_by_cat: BTreeMap<&str, usize> = category_ids
            .iter()
            .map(|id| (id.as_str(), 0usize))
            .collect();

        for task in &self.tasks {
            if task.id.trim().is_empty() {
                return Err(SuiteError::Validation(
                    "task id must not be empty".to_string(),
                ));
            }
            if !task_ids.insert(task.id.as_str()) {
                return Err(SuiteError::Validation(format!(
                    "duplicate task id '{}'",
                    task.id
                )));
            }
            if !category_ids.contains(&task.category_id) {
                return Err(SuiteError::Validation(format!(
                    "task '{}' references unknown category_id '{}'",
                    task.id, task.category_id
                )));
            }
            *counts_by_cat.entry(task.category_id.as_str()).or_default() += 1;

            if task.title.trim().is_empty() {
                return Err(SuiteError::Validation(format!(
                    "task '{}' has an empty title",
                    task.id
                )));
            }
            if task.user_prompt.trim().is_empty() {
                return Err(SuiteError::Validation(format!(
                    "task '{}' has an empty user_prompt",
                    task.id
                )));
            }
            validate_prompt_portability(&task.id, &task.user_prompt)?;

            for (idx, follow_up) in task.follow_up_prompts.iter().enumerate() {
                if follow_up.trim().is_empty() {
                    return Err(SuiteError::Validation(format!(
                        "task '{}' follow_up_prompts[{idx}] must not be empty",
                        task.id
                    )));
                }
                validate_prompt_portability(&task.id, follow_up)?;
            }

            if task.category_id == "multi_turn_dialogue"
                && task.interaction_mode != InteractionMode::ScriptedMultiTurn
            {
                return Err(SuiteError::Validation(format!(
                    "task '{}' in 'multi_turn_dialogue' must use InteractionMode::ScriptedMultiTurn",
                    task.id
                )));
            }

            match task.interaction_mode {
                InteractionMode::SingleTurnNoTools => {
                    if !task.allowed_tools.is_empty() {
                        return Err(SuiteError::Validation(format!(
                            "task '{}' is SingleTurnNoTools so allowed_tools must be empty",
                            task.id
                        )));
                    }
                    if !task.follow_up_prompts.is_empty() {
                        return Err(SuiteError::Validation(format!(
                            "task '{}' is SingleTurnNoTools so follow_up_prompts must be empty",
                            task.id
                        )));
                    }
                }
                InteractionMode::SingleTurnWithTools | InteractionMode::MultiTurnAgentic => {
                    if task.allowed_tools.is_empty() {
                        return Err(SuiteError::Validation(format!(
                            "task '{}' uses tools so allowed_tools must not be empty",
                            task.id
                        )));
                    }
                    if !task.follow_up_prompts.is_empty() {
                        return Err(SuiteError::Validation(format!(
                            "task '{}' is {:?} so follow_up_prompts must be empty",
                            task.id, task.interaction_mode
                        )));
                    }
                }
                InteractionMode::ScriptedMultiTurn => {
                    if task.follow_up_prompts.is_empty() {
                        return Err(SuiteError::Validation(format!(
                            "task '{}' is ScriptedMultiTurn so follow_up_prompts must not be empty",
                            task.id
                        )));
                    }
                }
            }

            for tool in &task.allowed_tools {
                if !tool_names.contains(tool) {
                    return Err(SuiteError::Validation(format!(
                        "task '{}' references unknown tool '{}'",
                        task.id, tool
                    )));
                }
            }

            match (&task.fixture_id, &task.fixture_summary) {
                (Some(fid), Some(summary)) => {
                    if fid.trim().is_empty() {
                        return Err(SuiteError::Validation(format!(
                            "task '{}' has empty fixture_id",
                            task.id
                        )));
                    }
                    if summary.trim().is_empty() {
                        return Err(SuiteError::Validation(format!(
                            "task '{}' has empty fixture_summary",
                            task.id
                        )));
                    }
                }
                (Some(_), None) => {
                    return Err(SuiteError::Validation(format!(
                        "task '{}' sets fixture_id without fixture_summary",
                        task.id
                    )));
                }
                (None, Some(summary)) if !summary.trim().is_empty() => {
                    return Err(SuiteError::Validation(format!(
                        "task '{}' sets fixture_summary without fixture_id",
                        task.id
                    )));
                }
                _ => {}
            }

            for url in &task.mock_endpoints {
                if !is_valid_mock_url(url) {
                    return Err(SuiteError::Validation(format!(
                        "task '{}' has non-mock URL '{url}'; expected http://mock.local/...",
                        task.id
                    )));
                }
            }

            validate_rubric(&format!("task '{}'", task.id), &task.rubric)?;

            if task.pre_checks.is_empty() {
                return Err(SuiteError::Validation(format!(
                    "task '{}' must define at least one objective pre_check",
                    task.id
                )));
            }
            for check in &task.pre_checks {
                validate_pre_check(&task.id, check, tool_names)?;
            }
        }

        for (cat_id, count) in counts_by_cat {
            if count < 10 {
                return Err(SuiteError::Validation(format!(
                    "category '{cat_id}' has only {count} tasks (minimum 10 required)"
                )));
            }
        }

        Ok(())
    }

    fn validate_context_probes(&self, config: Option<&AppConfig>) -> Result<(), SuiteError> {
        if self.context_probes.is_empty() {
            return Err(SuiteError::Validation(
                "context_probes must not be empty".to_string(),
            ));
        }

        let mut probe_ids = HashSet::new();
        let mut covered_lengths = HashSet::new();

        for probe in &self.context_probes {
            if probe.id.trim().is_empty() {
                return Err(SuiteError::Validation(
                    "context probe id must not be empty".to_string(),
                ));
            }
            if !probe_ids.insert(probe.id.as_str()) {
                return Err(SuiteError::Validation(format!(
                    "duplicate context probe id '{}'",
                    probe.id
                )));
            }
            if probe.title.trim().is_empty() || probe.description.trim().is_empty() {
                return Err(SuiteError::Validation(format!(
                    "context probe '{}' title and description must not be empty",
                    probe.id
                )));
            }
            if probe.target_context_tokens == 0 {
                return Err(SuiteError::Validation(format!(
                    "context probe '{}' target_context_tokens must be > 0",
                    probe.id
                )));
            }
            covered_lengths.insert(probe.target_context_tokens);

            if probe.document_header.trim().is_empty() {
                return Err(SuiteError::Validation(format!(
                    "context probe '{}' document_header must not be empty",
                    probe.id
                )));
            }
            if probe.filler_paragraphs.is_empty()
                || probe.filler_paragraphs.iter().any(|p| p.trim().is_empty())
            {
                return Err(SuiteError::Validation(format!(
                    "context probe '{}' filler_paragraphs must be non-empty without blank items",
                    probe.id
                )));
            }
            if probe.needles.is_empty() {
                return Err(SuiteError::Validation(format!(
                    "context probe '{}' must define at least one needle",
                    probe.id
                )));
            }

            let mut prev_ratio = 0.0_f64;
            let mut needle_ids = HashSet::new();
            for needle in &probe.needles {
                if needle.id.trim().is_empty() || !needle_ids.insert(needle.id.as_str()) {
                    return Err(SuiteError::Validation(format!(
                        "context probe '{}' has empty or duplicate needle id '{}'",
                        probe.id, needle.id
                    )));
                }
                if !needle.depth_ratio.is_finite()
                    || needle.depth_ratio <= 0.0
                    || needle.depth_ratio >= 1.0
                {
                    return Err(SuiteError::Validation(format!(
                        "context probe '{}' needle '{}' depth_ratio must be in (0.0, 1.0)",
                        probe.id, needle.id
                    )));
                }
                if needle.depth_ratio <= prev_ratio {
                    return Err(SuiteError::Validation(format!(
                        "context probe '{}' needles must have strictly ascending depth_ratio values",
                        probe.id
                    )));
                }
                prev_ratio = needle.depth_ratio;
                if needle.text.trim().is_empty() {
                    return Err(SuiteError::Validation(format!(
                        "context probe '{}' needle '{}' text must not be empty",
                        probe.id, needle.id
                    )));
                }
            }

            if probe.question.trim().is_empty() {
                return Err(SuiteError::Validation(format!(
                    "context probe '{}' question must not be empty",
                    probe.id
                )));
            }
            if probe.expected_facts.is_empty() {
                return Err(SuiteError::Validation(format!(
                    "context probe '{}' must define at least one expected_fact",
                    probe.id
                )));
            }
            let mut fact_ids = HashSet::new();
            for fact in &probe.expected_facts {
                if fact.id.trim().is_empty() || !fact_ids.insert(fact.id.as_str()) {
                    return Err(SuiteError::Validation(format!(
                        "context probe '{}' has empty or duplicate expected_fact id '{}'",
                        probe.id, fact.id
                    )));
                }
                if fact.description.trim().is_empty() {
                    return Err(SuiteError::Validation(format!(
                        "context probe '{}' fact '{}' description must not be empty",
                        probe.id, fact.id
                    )));
                }
                if fact.accepted_answers.is_empty()
                    || fact.accepted_answers.iter().any(|a| a.trim().is_empty())
                {
                    return Err(SuiteError::Validation(format!(
                        "context probe '{}' fact '{}' accepted_answers must be non-empty",
                        probe.id, fact.id
                    )));
                }
                if !fact.weight.is_finite() || fact.weight <= 0.0 {
                    return Err(SuiteError::Validation(format!(
                        "context probe '{}' fact '{}' weight must be a finite positive number",
                        probe.id, fact.id
                    )));
                }
            }

            validate_rubric(&format!("context probe '{}'", probe.id), &probe.rubric)?;
        }

        if let Some(cfg) = config {
            for &required_len in &cfg.context_probes.lengths {
                if !covered_lengths.contains(&required_len) {
                    return Err(SuiteError::Validation(format!(
                        "missing context probe for configured length {required_len}"
                    )));
                }
            }
        }

        Ok(())
    }
}

impl ContextProbeSpec {
    /// Deterministically assembles the long-context document using `total_filler_blocks`
    /// filler entries and inserts every needle at its configured `depth_ratio`.
    ///
    /// Phase 4 can call this inside a binary search against the loaded model's tokenizer
    /// (`/tokenize`) to hit the exact target token count (`8192`, `16384`, `32768`).
    pub fn assemble_document(&self, total_filler_blocks: usize) -> String {
        let blocks = total_filler_blocks.max(1);
        let pool_len = self.filler_paragraphs.len().max(1);

        let mut insertions: BTreeMap<usize, Vec<&str>> = BTreeMap::new();
        for needle in &self.needles {
            let slot = ((needle.depth_ratio * blocks as f64).round() as usize).clamp(1, blocks);
            insertions
                .entry(slot)
                .or_default()
                .push(needle.text.as_str());
        }

        let mut out = String::new();
        out.push_str(self.document_header.trim_end());
        out.push_str("\n\n");

        for idx in 1..=blocks {
            let template = &self.filler_paragraphs[(idx - 1) % pool_len];
            let entry_num = format!("{idx:04}");
            let date_label = format_deterministic_date(idx);
            let rendered = template
                .replace("{{ENTRY_NUM}}", &entry_num)
                .replace("{{DATE_LABEL}}", &date_label);

            out.push_str(rendered.trim());
            out.push_str("\n\n");

            if let Some(needle_texts) = insertions.get(&idx) {
                for needle_text in needle_texts {
                    out.push_str(needle_text.trim());
                    out.push_str("\n\n");
                }
            }
        }

        out.trim_end().to_string()
    }
}

fn format_deterministic_date(idx: usize) -> String {
    let day_offset = idx.saturating_sub(1);
    let month_days = [31usize, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31];
    let mut year = 2026usize + (day_offset / 365);
    let mut rem = day_offset % 365;
    let mut month = 1usize;
    for &days in &month_days {
        if rem < days {
            break;
        }
        rem -= days;
        month += 1;
        if month > 12 {
            month = 1;
            year += 1;
        }
    }
    let day = rem + 1;
    format!("{year:04}-{month:02}-{day:02}")
}

/// Writes `suite` to `output_path` in ASON format, creating parent directories if needed.
pub fn write_suite_ason(suite: &BenchmarkSuite, output_path: &Path) -> Result<(), SuiteError> {
    if let Some(parent) = output_path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent).map_err(|source| SuiteError::Io {
            path: output_path.to_path_buf(),
            source,
        })?;
    }
    let ason_text = ason::ser_to_string(suite)?;
    fs::write(output_path, ason_text).map_err(|source| SuiteError::Io {
        path: output_path.to_path_buf(),
        source,
    })
}

fn validate_rubric(owner: &str, rubric: &GradingRubric) -> Result<(), SuiteError> {
    let fields = [
        ("criteria_summary", &rubric.criteria_summary),
        ("score_5", &rubric.score_5),
        ("score_4", &rubric.score_4),
        ("score_3", &rubric.score_3),
        ("score_2", &rubric.score_2),
        ("score_1", &rubric.score_1),
        ("score_0", &rubric.score_0),
    ];
    for (name, value) in fields {
        if value.trim().is_empty() {
            return Err(SuiteError::Validation(format!(
                "{owner} rubric.{name} must not be empty"
            )));
        }
    }
    Ok(())
}

fn validate_prompt_portability(task_id: &str, prompt: &str) -> Result<(), SuiteError> {
    let forbidden_host_fragments = ["/home/", "/Users/", "~/MODELS", "C:\\Users\\"];
    for fragment in forbidden_host_fragments {
        if prompt.contains(fragment) {
            return Err(SuiteError::Validation(format!(
                "task '{task_id}' prompt contains forbidden host-specific path '{fragment}'"
            )));
        }
    }

    for scheme in ["http://", "https://"] {
        let mut search_from = 0usize;
        while let Some(pos) = prompt[search_from..].find(scheme) {
            let start = search_from + pos;
            let rest = &prompt[start..];
            if !rest.starts_with("http://mock.local/") {
                let preview: String = rest.chars().take(40).collect();
                return Err(SuiteError::Validation(format!(
                    "task '{task_id}' prompt contains external URL '{preview}'; only http://mock.local/... is permitted"
                )));
            }
            search_from = start + scheme.len();
        }
    }
    Ok(())
}

fn is_valid_mock_url(url: &str) -> bool {
    url.starts_with("http://mock.local/") && url.len() > "http://mock.local/".len()
}

fn validate_workspace_relative_path(
    task_id: &str,
    path: &str,
    field: &str,
) -> Result<(), SuiteError> {
    let trimmed = path.trim();
    if trimmed.is_empty() {
        return Err(SuiteError::Validation(format!(
            "task '{task_id}' pre-check {field} must not be empty"
        )));
    }
    if trimmed.starts_with('/') || trimmed.starts_with("~/") || trimmed.starts_with('\\') {
        return Err(SuiteError::Validation(format!(
            "task '{task_id}' pre-check {field} '{path}' must be workspace-relative"
        )));
    }
    let bytes = trimmed.as_bytes();
    if bytes.len() >= 2 && bytes[0].is_ascii_alphabetic() && bytes[1] == b':' {
        return Err(SuiteError::Validation(format!(
            "task '{task_id}' pre-check {field} '{path}' must not use a Windows drive path"
        )));
    }
    if trimmed.split(['/', '\\']).any(|seg| seg == "..") {
        return Err(SuiteError::Validation(format!(
            "task '{task_id}' pre-check {field} '{path}' must not contain '..'"
        )));
    }
    Ok(())
}

fn validate_pre_check(
    task_id: &str,
    check: &PreCheckSpec,
    tool_names: &HashSet<String>,
) -> Result<(), SuiteError> {
    match check {
        PreCheckSpec::FileExists { path }
        | PreCheckSpec::FileNotExists { path }
        | PreCheckSpec::FileUnchangedFromFixture { path } => {
            validate_workspace_relative_path(task_id, path, "path")?;
        }
        PreCheckSpec::FileContains {
            path, substring, ..
        }
        | PreCheckSpec::FileNotContains {
            path, substring, ..
        } => {
            validate_workspace_relative_path(task_id, path, "path")?;
            if substring.is_empty() {
                return Err(SuiteError::Validation(format!(
                    "task '{task_id}' file content pre-check substring must not be empty"
                )));
            }
        }
        PreCheckSpec::CsvRowCount {
            path,
            min_rows,
            max_rows,
        } => {
            validate_workspace_relative_path(task_id, path, "path")?;
            if min_rows > max_rows {
                return Err(SuiteError::Validation(format!(
                    "task '{task_id}' CsvRowCount has min_rows ({min_rows}) > max_rows ({max_rows})"
                )));
            }
        }
        PreCheckSpec::JsonPathEquals {
            path,
            pointer,
            expected_json,
        } => {
            validate_workspace_relative_path(task_id, path, "path")?;
            if !pointer.starts_with('/') && !pointer.is_empty() {
                return Err(SuiteError::Validation(format!(
                    "task '{task_id}' JsonPathEquals pointer '{pointer}' must start with '/' or be empty"
                )));
            }
            if expected_json.trim().is_empty() {
                return Err(SuiteError::Validation(format!(
                    "task '{task_id}' JsonPathEquals expected_json must not be empty"
                )));
            }
        }
        PreCheckSpec::ResponseContainsAny { substrings, .. }
        | PreCheckSpec::ResponseContainsAll { substrings, .. } => {
            if substrings.is_empty() || substrings.iter().any(|s| s.is_empty()) {
                return Err(SuiteError::Validation(format!(
                    "task '{task_id}' response substring pre-check must be non-empty"
                )));
            }
        }
        PreCheckSpec::ResponseNotContains { substring, .. } => {
            if substring.is_empty() {
                return Err(SuiteError::Validation(format!(
                    "task '{task_id}' ResponseNotContains substring must not be empty"
                )));
            }
        }
        PreCheckSpec::ToolCalled {
            tool_name,
            min_calls,
        } => {
            if !tool_names.contains(tool_name) {
                return Err(SuiteError::Validation(format!(
                    "task '{task_id}' ToolCalled references unknown tool '{tool_name}'"
                )));
            }
            if *min_calls == 0 {
                return Err(SuiteError::Validation(format!(
                    "task '{task_id}' ToolCalled min_calls must be >= 1"
                )));
            }
        }
        PreCheckSpec::ToolNotCalled { tool_name } => {
            if !tool_names.contains(tool_name) {
                return Err(SuiteError::Validation(format!(
                    "task '{task_id}' ToolNotCalled references unknown tool '{tool_name}'"
                )));
            }
        }
        PreCheckSpec::AnyToolCalled {
            tool_names: any_names,
            min_calls,
        } => {
            if any_names.is_empty() {
                return Err(SuiteError::Validation(format!(
                    "task '{task_id}' AnyToolCalled tool_names must not be empty"
                )));
            }
            for t in any_names {
                if !tool_names.contains(t) {
                    return Err(SuiteError::Validation(format!(
                        "task '{task_id}' AnyToolCalled references unknown tool '{t}'"
                    )));
                }
            }
            if *min_calls == 0 {
                return Err(SuiteError::Validation(format!(
                    "task '{task_id}' AnyToolCalled min_calls must be >= 1"
                )));
            }
        }
        PreCheckSpec::NoToolCallInTurn {
            tool_names: forbidden_names,
            ..
        } => {
            if forbidden_names.is_empty() {
                return Err(SuiteError::Validation(format!(
                    "task '{task_id}' NoToolCallInTurn tool_names must not be empty"
                )));
            }
            for t in forbidden_names {
                if !tool_names.contains(t) {
                    return Err(SuiteError::Validation(format!(
                        "task '{task_id}' NoToolCallInTurn references unknown tool '{t}'"
                    )));
                }
            }
        }
        PreCheckSpec::ToolArgContains {
            tool_name,
            substring,
            ..
        } => {
            if !tool_names.contains(tool_name) {
                return Err(SuiteError::Validation(format!(
                    "task '{task_id}' ToolArgContains references unknown tool '{tool_name}'"
                )));
            }
            if substring.is_empty() {
                return Err(SuiteError::Validation(format!(
                    "task '{task_id}' ToolArgContains substring must not be empty"
                )));
            }
        }
        PreCheckSpec::CommandExitZero { command, .. } => {
            if command.trim().is_empty() {
                return Err(SuiteError::Validation(format!(
                    "task '{task_id}' CommandExitZero command must not be empty"
                )));
            }
        }
        PreCheckSpec::DomElementExists { target, selector } => {
            validate_dom_target(task_id, target)?;
            if selector.trim().is_empty() {
                return Err(SuiteError::Validation(format!(
                    "task '{task_id}' DomElementExists selector must not be empty"
                )));
            }
        }
        PreCheckSpec::DomTextContains {
            target,
            selector,
            expected_substring,
        } => {
            validate_dom_target(task_id, target)?;
            if selector.trim().is_empty() || expected_substring.is_empty() {
                return Err(SuiteError::Validation(format!(
                    "task '{task_id}' DomTextContains selector and expected_substring must not be empty"
                )));
            }
        }
    }
    Ok(())
}

fn validate_dom_target(task_id: &str, target: &str) -> Result<(), SuiteError> {
    if target.starts_with("http://") || target.starts_with("https://") {
        if !is_valid_mock_url(target) {
            return Err(SuiteError::Validation(format!(
                "task '{task_id}' DOM target '{target}' must use http://mock.local/... or a workspace-relative path"
            )));
        }
        return Ok(());
    }
    validate_workspace_relative_path(task_id, target, "target")
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_rubric() -> GradingRubric {
        GradingRubric {
            criteria_summary: "Clear accuracy and formatting.".to_string(),
            score_5: "Fully accurate and complete.".to_string(),
            score_4: "Accurate with minor omission.".to_string(),
            score_3: "Partially accurate.".to_string(),
            score_2: "Major gaps.".to_string(),
            score_1: "Mostly wrong.".to_string(),
            score_0: "Empty or completely wrong.".to_string(),
        }
    }

    fn sample_suite_with_counts(per_category: usize) -> BenchmarkSuite {
        let categories_spec = [
            (
                "basic_communication",
                CategoryGroup::Basic,
                "Basic Communication & Language",
                1.5,
            ),
            (
                "multi_turn_dialogue",
                CategoryGroup::Basic,
                "Multi-Turn Dialogue & State Tracking",
                1.5,
            ),
            (
                "health_everyday_life",
                CategoryGroup::GeneralKnowledge,
                "Health, Safety & Everyday Life",
                1.2,
            ),
            (
                "biology_basics",
                CategoryGroup::GeneralKnowledge,
                "Biology: Animals & Plants",
                0.8,
            ),
            (
                "culture_arts_history",
                CategoryGroup::GeneralKnowledge,
                "Culture, Arts & History",
                0.8,
            ),
            (
                "logical_reasoning",
                CategoryGroup::GeneralKnowledge,
                "Logical Reasoning",
                1.2,
            ),
            (
                "mathematics_spatial",
                CategoryGroup::GeneralKnowledge,
                "Mathematics & Spatial Reasoning",
                1.2,
            ),
            (
                "economics_finance",
                CategoryGroup::GeneralKnowledge,
                "Economics & Personal Finance",
                0.8,
            ),
            (
                "physics_chemistry",
                CategoryGroup::GeneralKnowledge,
                "Physics & Everyday Chemistry",
                0.8,
            ),
            (
                "astronomy_geography",
                CategoryGroup::GeneralKnowledge,
                "Astronomy & Geography",
                0.8,
            ),
            (
                "info_gathering",
                CategoryGroup::Professional,
                "Information Gathering & Synthesis",
                1.2,
            ),
            (
                "office_productivity",
                CategoryGroup::Professional,
                "Office Productivity",
                1.2,
            ),
            (
                "file_organization",
                CategoryGroup::Professional,
                "File & Personal Data Organization",
                1.2,
            ),
            (
                "os_app_operations",
                CategoryGroup::Professional,
                "OS & Application Operations",
                1.2,
            ),
            (
                "cli_operations",
                CategoryGroup::Professional,
                "CLI Operations (Bash & Zsh)",
                1.2,
            ),
            (
                "instruction_safety",
                CategoryGroup::Professional,
                "Instruction Following & Safe Behavior",
                1.2,
            ),
            (
                "shell_python_coding",
                CategoryGroup::Professional,
                "Shell Script & Python Coding",
                0.8,
            ),
            (
                "web_development",
                CategoryGroup::Professional,
                "Web Creation (HTML/CSS/JS)",
                0.8,
            ),
        ];

        let categories: Vec<SuiteCategory> = categories_spec
            .iter()
            .map(|(id, group, name, weight)| SuiteCategory {
                id: (*id).to_string(),
                group: *group,
                display_name: (*name).to_string(),
                description: format!("Scope for {name}"),
                default_weight: *weight,
            })
            .collect();

        let mut tasks = Vec::new();
        for (cat_id, _, _, _) in categories_spec {
            for idx in 0..per_category {
                let (interaction_mode, follow_up_prompts) = if cat_id == "multi_turn_dialogue" {
                    (
                        InteractionMode::ScriptedMultiTurn,
                        vec!["Follow-up check.".to_string()],
                    )
                } else {
                    (InteractionMode::SingleTurnWithTools, vec![])
                };
                tasks.push(BenchmarkTask {
                    id: format!("{cat_id}_{idx:02}"),
                    category_id: cat_id.to_string(),
                    title: format!("Task {idx}"),
                    language: TaskLanguage::En,
                    interaction_mode,
                    difficulty: Difficulty::Easy,
                    tags: vec!["sample".to_string()],
                    fixture_id: Some("sample_fix".to_string()),
                    fixture_summary: Some("Contains notes/todo.txt".to_string()),
                    mock_endpoints: vec!["http://mock.local/sample/page".to_string()],
                    allowed_tools: vec!["read_file".to_string()],
                    user_prompt: "Read notes/todo.txt and summarize.".to_string(),
                    follow_up_prompts,
                    rubric: sample_rubric(),
                    pre_checks: vec![
                        PreCheckSpec::ToolCalled {
                            tool_name: "read_file".to_string(),
                            min_calls: 1,
                        },
                        PreCheckSpec::ResponseContainsAny {
                            substrings: vec!["summary".to_string()],
                            case_sensitive: false,
                        },
                    ],
                });
            }
        }

        BenchmarkSuite {
            schema_version: 1,
            suite_id: "test-suite".to_string(),
            description: "Synthetic test suite".to_string(),
            prompts: PromptBundle {
                base_system_prompt: "Be helpful and grounded.".to_string(),
                fallback_tool_calling_addendum: "Use <tool_call> JSON.".to_string(),
                context_probe_system_prompt: "Answer solely from the provided document."
                    .to_string(),
            },
            tools: vec![ToolDefinition {
                name: "read_file".to_string(),
                description: "Read a workspace file.".to_string(),
                parameters: vec![ToolParamSpec {
                    name: "path".to_string(),
                    param_type: "string".to_string(),
                    required: true,
                    description: "Workspace-relative file path.".to_string(),
                    allowed_values: vec![],
                }],
            }],
            categories,
            tasks,
            context_probes: [8192_u32, 16384_u32, 32768_u32]
                .into_iter()
                .map(|len| ContextProbeSpec {
                    id: format!("probe_{len}"),
                    title: format!("Probe {len}"),
                    target_context_tokens: len,
                    language: TaskLanguage::En,
                    description: "Recall test".to_string(),
                    document_header: "=== LOG ===".to_string(),
                    filler_paragraphs: vec![
                        "Entry {{ENTRY_NUM}} on {{DATE_LABEL}}: routine household check completed."
                            .to_string(),
                        "Entry {{ENTRY_NUM}} on {{DATE_LABEL}}: pantry inventory checked."
                            .to_string(),
                    ],
                    needles: vec![
                        NeedlePlacement {
                            id: "n1".to_string(),
                            depth_ratio: 0.25,
                            text: "Key fact A: code 4821.".to_string(),
                        },
                        NeedlePlacement {
                            id: "n2".to_string(),
                            depth_ratio: 0.75,
                            text: "Key fact B: room 304.".to_string(),
                        },
                    ],
                    question: "What are Key fact A and Key fact B?".to_string(),
                    expected_facts: vec![ProbeExpectedFact {
                        id: "f1".to_string(),
                        description: "Code 4821".to_string(),
                        accepted_answers: vec!["4821".to_string()],
                        forbidden_stale_answers: vec![],
                        weight: 1.0,
                    }],
                    rubric: sample_rubric(),
                })
                .collect(),
        }
    }

    #[test]
    fn ason_round_trip_preserves_enum_struct_variants() {
        let mut suite = sample_suite_with_counts(10);
        suite.tasks[0].pre_checks = vec![
            PreCheckSpec::FileExists {
                path: "output/a.txt".to_string(),
            },
            PreCheckSpec::FileNotExists {
                path: "output/b.txt".to_string(),
            },
            PreCheckSpec::FileContains {
                path: "output/a.txt".to_string(),
                substring: "ok".to_string(),
                case_sensitive: true,
            },
            PreCheckSpec::FileNotContains {
                path: "output/a.txt".to_string(),
                substring: "bad".to_string(),
                case_sensitive: false,
            },
            PreCheckSpec::FileUnchangedFromFixture {
                path: "notes/todo.txt".to_string(),
            },
            PreCheckSpec::CsvRowCount {
                path: "output/c.csv".to_string(),
                min_rows: 2,
                max_rows: 5,
            },
            PreCheckSpec::JsonPathEquals {
                path: "output/d.json".to_string(),
                pointer: "/total".to_string(),
                expected_json: "42".to_string(),
            },
            PreCheckSpec::ResponseContainsAny {
                substrings: vec!["alpha".to_string(), "beta".to_string()],
                case_sensitive: false,
            },
            PreCheckSpec::ResponseContainsAll {
                substrings: vec!["alpha".to_string()],
                case_sensitive: true,
            },
            PreCheckSpec::ResponseNotContains {
                substring: "hallucination".to_string(),
                case_sensitive: false,
            },
            PreCheckSpec::ToolCalled {
                tool_name: "read_file".to_string(),
                min_calls: 1,
            },
            PreCheckSpec::ToolNotCalled {
                tool_name: "read_file".to_string(),
            },
            PreCheckSpec::ToolArgContains {
                tool_name: "read_file".to_string(),
                substring: "todo.txt".to_string(),
                case_sensitive: true,
            },
            PreCheckSpec::CommandExitZero {
                runtime: CheckRuntime::Python,
                command: "python3 -c 'print(1)'".to_string(),
            },
            PreCheckSpec::DomElementExists {
                target: "output/page.html".to_string(),
                selector: "#app".to_string(),
            },
            PreCheckSpec::DomTextContains {
                target: "http://mock.local/portal/library".to_string(),
                selector: "#status".to_string(),
                expected_substring: "Open".to_string(),
            },
        ];

        let encoded = ason::ser_to_string(&suite).expect("serialize suite to ASON");
        let decoded = BenchmarkSuite::parse_ason(&encoded).expect("deserialize suite from ASON");
        assert_eq!(decoded, suite);
        decoded
            .validate(None)
            .expect("round-tripped suite validates");
    }

    #[test]
    fn context_probe_assemble_document_places_needles_in_order() {
        let suite = sample_suite_with_counts(10);
        let probe = &suite.context_probes[0];
        let doc = probe.assemble_document(20);

        assert!(!doc.contains("{{ENTRY_NUM}}"));
        assert!(!doc.contains("{{DATE_LABEL}}"));
        assert!(doc.contains("Entry 0001 on 2026-01-01"));
        assert!(doc.contains("Entry 0020 on 2026-01-20"));

        let pos_a = doc
            .find("Key fact A: code 4821.")
            .expect("needle 1 present");
        let pos_b = doc.find("Key fact B: room 304.").expect("needle 2 present");
        assert!(pos_a < pos_b);
    }

    #[test]
    fn validation_rejects_invalid_suite_invariants() {
        let base = sample_suite_with_counts(10);
        base.validate(None).expect("valid base suite");

        let too_few = sample_suite_with_counts(9);
        assert!(matches!(
            too_few.validate(None),
            Err(SuiteError::Validation(_))
        ));

        let mut bad_tool = base.clone();
        bad_tool.tasks[0]
            .allowed_tools
            .push("nonexistent".to_string());
        assert!(matches!(
            bad_tool.validate(None),
            Err(SuiteError::Validation(_))
        ));

        let mut abs_path = base.clone();
        abs_path.tasks[0].pre_checks.push(PreCheckSpec::FileExists {
            path: "/etc/passwd".to_string(),
        });
        assert!(matches!(
            abs_path.validate(None),
            Err(SuiteError::Validation(_))
        ));

        let mut bad_url = base.clone();
        bad_url.tasks[0]
            .mock_endpoints
            .push("https://example.com/api".to_string());
        assert!(matches!(
            bad_url.validate(None),
            Err(SuiteError::Validation(_))
        ));

        let mut bad_probe_depth = base.clone();
        bad_probe_depth.context_probes[0].needles[1].depth_ratio = 0.2;
        assert!(matches!(
            bad_probe_depth.validate(None),
            Err(SuiteError::Validation(_))
        ));

        let mut bad_scripted = base.clone();
        let mt_idx = bad_scripted
            .tasks
            .iter()
            .position(|t| t.interaction_mode == InteractionMode::ScriptedMultiTurn)
            .expect("scripted task present");
        bad_scripted.tasks[mt_idx].follow_up_prompts.clear();
        assert!(matches!(
            bad_scripted.validate(None),
            Err(SuiteError::Validation(_))
        ));

        let mut bad_single_followup = base.clone();
        bad_single_followup.tasks[0]
            .follow_up_prompts
            .push("Unexpected follow-up".to_string());
        assert!(matches!(
            bad_single_followup.validate(None),
            Err(SuiteError::Validation(_))
        ));

        let repo_config_path = Path::new(env!("CARGO_MANIFEST_DIR")).join("config.ason");
        let cfg = AppConfig::load_from_file(&repo_config_path).expect("load repo config");
        let mut missing_len = base;
        missing_len.context_probes.pop();
        assert!(matches!(
            missing_len.validate(Some(&cfg)),
            Err(SuiteError::Validation(_))
        ));
    }

    #[test]
    fn loads_and_validates_repository_benchmark_suite() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR"));
        let cfg = AppConfig::load_from_file(&root.join("config.ason"))
            .expect("load repository config.ason");
        let suite = BenchmarkSuite::load_from_file(&root.join(&cfg.paths.suite_file), Some(&cfg))
            .expect("load and validate repository suite/benchmark_suite.ason");

        let summary = suite.summarize();
        assert_eq!(suite.suite_id, "asmb-v2");
        assert_eq!(summary.category_count, 18);
        assert_eq!(summary.tool_count, 10);
        assert_eq!(summary.total_tasks, 180);
        for &cat_count in summary.tasks_per_category.values() {
            assert_eq!(cat_count, 10);
        }
        for cat in &suite.categories {
            let mut easy = 0usize;
            let mut medium = 0usize;
            let mut hard = 0usize;
            for task in suite.tasks.iter().filter(|t| t.category_id == cat.id) {
                match task.difficulty {
                    Difficulty::Easy => easy += 1,
                    Difficulty::Medium => medium += 1,
                    Difficulty::Hard => hard += 1,
                }
            }
            assert_eq!(
                (easy, medium, hard),
                (2, 6, 2),
                "category '{}' must have 2 Easy / 6 Medium / 2 Hard",
                cat.id
            );
        }
        assert_eq!(
            summary
                .tasks_by_mode
                .get(&InteractionMode::ScriptedMultiTurn),
            Some(&10)
        );
        assert_eq!(suite.context_probes.len(), 6);
        assert_eq!(summary.probes_by_context_tokens.get(&8192), Some(&2));
        assert_eq!(summary.probes_by_context_tokens.get(&16384), Some(&2));
        assert_eq!(summary.probes_by_context_tokens.get(&32768), Some(&2));
    }
}
