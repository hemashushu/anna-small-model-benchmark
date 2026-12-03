//! Phase 5 BYOA (Bring-Your-Own-Agent) blind rubric grading packet export and batch import.
//!
//! Exports compact per-task ASON grading packets with optional deterministic per-task candidate
//! anonymization (`cand_01..cand_NN`), tracks un-blinding separately in `mapping.ason`, and
//! validates/applies batch ASON grade files back into `data/scores.ason`.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use thiserror::Error;

use crate::config::AppConfig;
use crate::precheck::PreCheckResult;
use crate::runner::{
    ModelRunReport, RUN_MANIFEST_FILENAME, RunnerError, TaskRunResult, TaskRunStatus,
    read_model_report_ason, read_run_manifest_ason,
};
use crate::scoring::{
    GradeSource, ScoreTable, ScoringError, refresh_score_table, resolve_model_index,
};
use crate::suite::{
    BenchmarkSuite, BenchmarkTask, Difficulty, GradingRubric, InteractionMode, TaskLanguage,
};

/// Default directory where per-task grading packets and `index.ason`/`mapping.ason` are written.
pub const DEFAULT_PACKETS_DIR: &str = "data/grading_packets";

/// Index filename listing pending task packets inside the grading packets directory.
pub const GRADING_INDEX_FILENAME: &str = "index.ason";

/// Mapping filename resolving `(task_id, candidate_id)` to real `model_id`.
pub const BLIND_MAPPING_FILENAME: &str = "mapping.ason";

const MAX_TOOL_ARGS_CHARS: usize = 1_200;
const MAX_TOOL_OUTPUT_CHARS: usize = 800;
const MAX_TURN_RESPONSE_CHARS: usize = 6_000;
const MAX_FINAL_RESPONSE_CHARS: usize = 12_000;

/// Errors returned while exporting grading packets or applying batch grade files.
#[derive(Debug, Error)]
pub enum GradingError {
    /// Filesystem I/O failure.
    #[error("grading I/O error at {path}: {source}")]
    Io {
        /// File path involved.
        path: PathBuf,
        /// Underlying OS error.
        #[source]
        source: std::io::Error,
    },

    /// ASON serialization or deserialization error.
    #[error("grading ASON error: {0}")]
    Ason(#[from] ason::AsonError),

    /// Error reading Phase 4 manifest or model run reports.
    #[error(transparent)]
    Runner(#[from] RunnerError),

    /// Error validating or refreshing the Phase 5 score table.
    #[error(transparent)]
    Scoring(#[from] ScoringError),

    /// Batch validation or packet export invariant error.
    #[error("grading validation error: {0}")]
    Validation(String),
}

/// Options controlling [`export_grading_packets`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExportGradingPacketsOptions {
    /// Randomize and anonymize model identities per task (`cand_01..cand_NN`). Enabled by default.
    pub blind: bool,
    /// Include entries already marked `Manual` or `RubricReviewed` in `scores`.
    pub include_reviewed: bool,
    /// Restrict export to exact category IDs (empty = all categories).
    pub category_filters: Vec<String>,
    /// Restrict export to task IDs matching exact ID or substring (empty = all tasks).
    pub task_filters: Vec<String>,
    /// Model IDs (excluded + VRAM-skipped) to exclude completely from grading packets.
    pub excluded_model_ids: HashSet<String>,
    /// Destination directory for `<task_id>.ason`, `index.ason`, and `mapping.ason`.
    pub output_dir: PathBuf,
}

impl Default for ExportGradingPacketsOptions {
    fn default() -> Self {
        Self {
            blind: true,
            include_reviewed: false,
            category_filters: Vec::new(),
            task_filters: Vec::new(),
            excluded_model_ids: HashSet::new(),
            output_dir: PathBuf::from(DEFAULT_PACKETS_DIR),
        }
    }
}

/// Compact tool call trace included in a grading packet.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct GradingToolCall {
    /// Canonical tool name invoked.
    pub tool_name: String,
    /// Tool arguments JSON (truncated if oversized).
    pub arguments_json: String,
    /// Whether tool execution succeeded.
    pub ok: bool,
    /// Truncated tool output or error message.
    pub output_preview: String,
}

/// Visible assistant response captured for one scripted user turn in multi-turn tasks.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ScriptedTurnResponse {
    /// Zero-based scripted user turn index (`0` = initial `user_prompt`, `1+` = follow-ups).
    pub scripted_user_turn: usize,
    /// Concatenated visible assistant output produced during this scripted turn.
    pub visible_response: String,
}

/// One model's execution record for a task inside a [`GradingPacket`].
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct GradingCandidate {
    /// Anonymized label (`cand_01..cand_NN`) in blind mode, or `model_id` in `--no-blind` mode.
    pub candidate_id: String,
    /// Terminal execution status observed in Phase 4.
    pub status: TaskRunStatus,
    /// Optional timeout, loop-guard, or server error detail.
    pub error_detail: Option<String>,
    /// Total model turns executed.
    pub turn_count: usize,
    /// Malformed tool-call count.
    pub malformed_tool_calls: u32,
    /// Compact chronological sandboxed tool calls.
    pub tool_calls: Vec<GradingToolCall>,
    /// Per-turn visible responses for scripted multi-turn tasks (or tasks with multiple user turns).
    pub scripted_turn_responses: Vec<ScriptedTurnResponse>,
    /// Final visible assistant response (truncated if oversized).
    pub final_response: String,
    /// Count of automated objective pre-checks passed.
    pub pre_checks_passed: usize,
    /// Total automated objective pre-checks evaluated.
    pub pre_checks_total: usize,
    /// Detailed automated objective pre-check outcomes.
    pub pre_checks: Vec<PreCheckResult>,
}

/// Per-task packet persisted to `<output_dir>/<task_id>.ason` for rubric grading.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct GradingPacket {
    /// Packet schema version (`1`).
    pub schema_version: u32,
    /// Stable task identifier.
    pub task_id: String,
    /// Benchmark category identifier.
    pub category_id: String,
    /// Task title.
    pub title: String,
    /// Primary task language.
    pub language: TaskLanguage,
    /// Interaction mode (`SingleTurnNoTools`, `MultiTurnAgentic`, `ScriptedMultiTurn`, etc.).
    pub interaction_mode: InteractionMode,
    /// Difficulty tier.
    pub difficulty: Difficulty,
    /// Initial user prompt delivered to every candidate.
    pub user_prompt: String,
    /// Follow-up user prompts in scripted multi-turn dialogues.
    pub follow_up_prompts: Vec<String>,
    /// Explicit 0–5 rubric anchors for this task.
    pub rubric: GradingRubric,
    /// Ordered candidate submissions (`cand_01..` when blind).
    pub candidates: Vec<GradingCandidate>,
}

/// Summary entry for one exported task packet inside [`GradingPacketIndex`].
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct GradingPacketIndexEntry {
    /// Task identifier.
    pub task_id: String,
    /// Category identifier.
    pub category_id: String,
    /// Filename relative to the packets directory (`<task_id>.ason`).
    pub file: String,
    /// Number of pending candidates inside the packet file.
    pub pending_candidates: usize,
    /// Total models evaluated across the manifest for this task.
    pub total_candidates: usize,
}

/// Index file written to `<output_dir>/index.ason` (contains no real model names in blind mode).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct GradingPacketIndex {
    /// Schema version (`1`).
    pub schema_version: u32,
    /// Suite identifier (`lsmb-v1`).
    pub suite_id: String,
    /// Whether packets use anonymized `cand_XX` labels.
    pub blind: bool,
    /// Number of task packet files written with >= 1 pending candidate.
    pub total_tasks_exported: usize,
    /// Total pending `(task, candidate)` evaluations across exported packets.
    pub total_candidates_exported: usize,
    /// Ordered index of exported packet files.
    pub tasks: Vec<GradingPacketIndexEntry>,
}

/// Single un-blinding entry mapping `(task_id, candidate_id)` to the true `model_id`.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct BlindMappingEntry {
    /// Task identifier.
    pub task_id: String,
    /// Candidate label emitted inside `<task_id>.ason`.
    pub candidate_id: String,
    /// True model identifier (`<publisher>/<model_stem>`).
    pub model_id: String,
}

/// Mapping file persisted separately to `<output_dir>/mapping.ason`.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct BlindMappingFile {
    /// Schema version (`1`).
    pub schema_version: u32,
    /// Whether `candidate_id` values were anonymized.
    pub blind: bool,
    /// Complete `(task_id, candidate_id) -> model_id` lookup entries.
    pub entries: Vec<BlindMappingEntry>,
}

/// Return summary produced by [`export_grading_packets`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExportGradingPacketsReport {
    /// Written `index.ason` metadata.
    pub index: GradingPacketIndex,
    /// Total matched tasks considered (including tasks already 100% reviewed).
    pub matched_tasks: usize,
    /// Output directory where packets were written.
    pub output_dir: PathBuf,
    /// Path to `index.ason`.
    pub index_path: PathBuf,
    /// Path to `mapping.ason`.
    pub mapping_path: PathBuf,
}

/// One graded `(task_id, candidate_id)` submission parsed from an agent batch ASON file.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct GradeBatchItem {
    /// Task identifier.
    pub task_id: String,
    /// Anonymized `cand_XX` (from blind packet) or real `model_id` (when `--no-blind`).
    pub candidate_id: String,
    /// Assigned numeric rubric score in `0.0..=max_score_per_task`.
    pub score: f64,
    /// Concise rubric justification note.
    #[serde(default)]
    pub notes: String,
}

/// Top-level batch grade ASON file structure authored by a judge agent.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct GradeBatchFile {
    /// Non-empty list of rubric grade items to apply.
    pub grades: Vec<GradeBatchItem>,
}

/// Options controlling [`apply_grade_items`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ApplyGradesOptions {
    /// Whether existing `GradeSource::Manual` entries may be overwritten.
    pub overwrite_manual: bool,
}

/// Summary returned after validating and applying a batch of grades.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ApplyGradesSummary {
    /// Number of task entries updated to `GradeSource::RubricReviewed`.
    pub applied: usize,
    /// Number of items skipped because the entry was `GradeSource::Manual` and `--overwrite-manual` was false.
    pub skipped_manual: usize,
    /// Post-update grading coverage summary across the whole score table.
    pub status: GradingStatusSummary,
}

/// Per-task review completion counts across all models in `ScoreTable`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TaskPendingStatus {
    /// Task identifier.
    pub task_id: String,
    /// Category identifier.
    pub category_id: String,
    /// Entries with `RubricReviewed` or `Manual`.
    pub reviewed: usize,
    /// Entries still `PreCheckBaseline` or `Ungraded`.
    pub pending: usize,
    /// Total model entries for this task.
    pub total: usize,
}

/// Per-category review completion counts across all models in `ScoreTable`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CategoryGradingStatus {
    /// Category identifier.
    pub category_id: String,
    /// Entries with `RubricReviewed` or `Manual`.
    pub reviewed: usize,
    /// Entries still `PreCheckBaseline` or `Ungraded`.
    pub pending: usize,
    /// Total `(model, task)` entries in this category.
    pub total: usize,
}

/// Overall rubric review progress summary across a [`ScoreTable`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GradingStatusSummary {
    /// Number of models in the score table.
    pub total_models: usize,
    /// Distinct tasks per model (assuming uniform suite tasks; otherwise max tasks across models).
    pub total_tasks: usize,
    /// Total `(model, task)` entries in the score table.
    pub total_entries: usize,
    /// Entries graded via `GradeSource::RubricReviewed`.
    pub rubric_reviewed: usize,
    /// Entries graded via `GradeSource::Manual`.
    pub manual: usize,
    /// Entries still using automated `GradeSource::PreCheckBaseline`.
    pub precheck_baseline: usize,
    /// Entries with `GradeSource::Ungraded`.
    pub ungraded: usize,
    /// Entries requiring review (`precheck_baseline + ungraded`).
    pub pending_entries: usize,
    /// Tasks with `0` pending models.
    pub completed_tasks: usize,
    /// Ordered list of tasks still having `>= 1` pending model.
    pub pending_tasks: Vec<TaskPendingStatus>,
    /// Per-category review breakdown ordered by `ScoreTable.category_weights`.
    pub categories: Vec<CategoryGradingStatus>,
}

/// Truncates `s` to at most `max_chars` Unicode scalar values on a valid UTF-8 boundary.
pub fn truncate_chars(s: &str, max_chars: usize) -> String {
    let total_chars = s.chars().count();
    if total_chars <= max_chars {
        return s.to_string();
    }
    let prefix: String = s.chars().take(max_chars).collect();
    format!("{prefix}\n...[truncated, original {total_chars} chars]")
}

/// Computes a stable deterministic blind ordering key and exports compact per-task grading packets.
pub fn export_grading_packets(
    suite: &BenchmarkSuite,
    results_dir: &Path,
    existing_scores: Option<&ScoreTable>,
    opts: &ExportGradingPacketsOptions,
) -> Result<ExportGradingPacketsReport, GradingError> {
    let manifest_path = results_dir.join(RUN_MANIFEST_FILENAME);
    let manifest = read_run_manifest_ason(&manifest_path)?;
    if manifest.models.is_empty() {
        return Err(GradingError::Validation(format!(
            "manifest {} contains no models",
            manifest_path.display()
        )));
    }

    let active_entries: Vec<_> = manifest
        .models
        .iter()
        .filter(|m| !opts.excluded_model_ids.contains(&m.model_id))
        .collect();
    if active_entries.is_empty() {
        return Err(GradingError::Validation(
            "no active (non-excluded) models remain in manifest".to_string(),
        ));
    }

    let mut reports_by_model: HashMap<String, ModelRunReport> =
        HashMap::with_capacity(active_entries.len());
    for entry in &active_entries {
        let report_path = results_dir.join(&entry.report_file);
        let report = read_model_report_ason(&report_path)?;
        reports_by_model.insert(report.model.id.clone(), report);
    }

    let existing_sources: HashMap<(&str, &str), GradeSource> = existing_scores
        .map(|tbl| {
            let mut map = HashMap::new();
            for m in &tbl.models {
                for t in &m.tasks {
                    map.insert((m.model_id.as_str(), t.task_id.as_str()), t.grade_source);
                }
            }
            map
        })
        .unwrap_or_default();

    let matched_tasks: Vec<&BenchmarkTask> = suite
        .tasks
        .iter()
        .filter(|task| task_matches_filters(task, &opts.category_filters, &opts.task_filters))
        .collect();

    if matched_tasks.is_empty() {
        return Err(GradingError::Validation(
            "no tasks matched the specified category/task filters".to_string(),
        ));
    }

    fs::create_dir_all(&opts.output_dir).map_err(|source| GradingError::Io {
        path: opts.output_dir.clone(),
        source,
    })?;

    let cand_width = active_entries.len().to_string().len().max(2);
    let mut index_entries = Vec::new();
    let mut mapping_entries = Vec::with_capacity(matched_tasks.len() * active_entries.len());
    let mut total_candidates_exported = 0usize;

    for task in &matched_tasks {
        let mut ordered_models: Vec<&str> =
            active_entries.iter().map(|m| m.model_id.as_str()).collect();
        if opts.blind {
            ordered_models.sort_by(|a, b| {
                blind_order_key(&task.id, a)
                    .cmp(&blind_order_key(&task.id, b))
                    .then_with(|| a.cmp(b))
            });
        } else {
            ordered_models.sort_unstable();
        }

        let mut candidates = Vec::new();
        for (idx, model_id) in ordered_models.iter().enumerate() {
            let candidate_id = if opts.blind {
                format!("cand_{:0width$}", idx + 1, width = cand_width)
            } else {
                (*model_id).to_string()
            };

            mapping_entries.push(BlindMappingEntry {
                task_id: task.id.clone(),
                candidate_id: candidate_id.clone(),
                model_id: (*model_id).to_string(),
            });

            if !opts.include_reviewed
                && let Some(src) = existing_sources.get(&(model_id, task.id.as_str()))
                && matches!(src, GradeSource::Manual | GradeSource::RubricReviewed)
            {
                continue;
            }

            let report = reports_by_model.get(*model_id).ok_or_else(|| {
                GradingError::Validation(format!(
                    "report missing in memory for manifest model '{model_id}'"
                ))
            })?;
            candidates.push(build_grading_candidate(&candidate_id, task, report));
        }

        let packet_filename = format!("{}.ason", task.id);
        let packet_path = opts.output_dir.join(&packet_filename);

        if candidates.is_empty() {
            if packet_path.exists() {
                let _ = fs::remove_file(&packet_path);
            }
            continue;
        }

        total_candidates_exported += candidates.len();
        index_entries.push(GradingPacketIndexEntry {
            task_id: task.id.clone(),
            category_id: task.category_id.clone(),
            file: packet_filename,
            pending_candidates: candidates.len(),
            total_candidates: ordered_models.len(),
        });

        let packet = GradingPacket {
            schema_version: 1,
            task_id: task.id.clone(),
            category_id: task.category_id.clone(),
            title: task.title.clone(),
            language: task.language,
            interaction_mode: task.interaction_mode,
            difficulty: task.difficulty,
            user_prompt: task.user_prompt.clone(),
            follow_up_prompts: task.follow_up_prompts.clone(),
            rubric: task.rubric.clone(),
            candidates,
        };
        write_ason_atomic(&packet, &packet_path)?;
    }

    let index = GradingPacketIndex {
        schema_version: 1,
        suite_id: suite.suite_id.clone(),
        blind: opts.blind,
        total_tasks_exported: index_entries.len(),
        total_candidates_exported,
        tasks: index_entries,
    };
    let index_path = opts.output_dir.join(GRADING_INDEX_FILENAME);
    write_ason_atomic(&index, &index_path)?;

    let mapping = BlindMappingFile {
        schema_version: 1,
        blind: opts.blind,
        entries: mapping_entries,
    };
    let mapping_path = opts.output_dir.join(BLIND_MAPPING_FILENAME);
    write_ason_atomic(&mapping, &mapping_path)?;

    Ok(ExportGradingPacketsReport {
        index,
        matched_tasks: matched_tasks.len(),
        output_dir: opts.output_dir.clone(),
        index_path,
        mapping_path,
    })
}

fn task_matches_filters(
    task: &BenchmarkTask,
    category_filters: &[String],
    task_filters: &[String],
) -> bool {
    let cat_ok =
        category_filters.is_empty() || category_filters.iter().any(|c| c == &task.category_id);
    if !cat_ok {
        return false;
    }
    if task_filters.is_empty() {
        return true;
    }
    task_filters.iter().any(|f| {
        let f_trim = f.trim();
        task.id == f_trim
            || task
                .id
                .to_ascii_lowercase()
                .contains(&f_trim.to_ascii_lowercase())
    })
}

fn blind_order_key(task_id: &str, model_id: &str) -> String {
    let mut hasher = Sha256::new();
    hasher.update(b"lsmb-blind-v1:");
    hasher.update(task_id.as_bytes());
    hasher.update(b":");
    hasher.update(model_id.as_bytes());
    hex::encode(hasher.finalize())
}

fn build_grading_candidate(
    candidate_id: &str,
    suite_task: &BenchmarkTask,
    report: &ModelRunReport,
) -> GradingCandidate {
    if let Some(res) = report.tasks.iter().find(|t| t.task_id == suite_task.id) {
        return candidate_from_task_result(candidate_id, suite_task, res);
    }

    let synthetic_checks: Vec<PreCheckResult> = suite_task
        .pre_checks
        .iter()
        .enumerate()
        .map(|(index, _)| PreCheckResult {
            index,
            check_label: format!("Check_{index}"),
            passed: false,
            detail: if report.load.succeeded {
                "task was not executed in report".to_string()
            } else {
                format!(
                    "model failed to load: {}",
                    report.load.error.as_deref().unwrap_or("unknown load error")
                )
            },
        })
        .collect();

    GradingCandidate {
        candidate_id: candidate_id.to_string(),
        status: TaskRunStatus::ServerError,
        error_detail: Some(if report.load.succeeded {
            "task not executed".to_string()
        } else {
            report
                .load
                .error
                .clone()
                .unwrap_or_else(|| "model failed to load".to_string())
        }),
        turn_count: 0,
        malformed_tool_calls: 0,
        tool_calls: Vec::new(),
        scripted_turn_responses: Vec::new(),
        final_response: String::new(),
        pre_checks_passed: 0,
        pre_checks_total: synthetic_checks.len(),
        pre_checks: synthetic_checks,
    }
}

fn candidate_from_task_result(
    candidate_id: &str,
    suite_task: &BenchmarkTask,
    res: &TaskRunResult,
) -> GradingCandidate {
    let tool_calls = res
        .tool_calls
        .iter()
        .map(|tc| GradingToolCall {
            tool_name: tc.tool_name.clone(),
            arguments_json: truncate_chars(&tc.arguments_json, MAX_TOOL_ARGS_CHARS),
            ok: tc.ok,
            output_preview: truncate_chars(&tc.output, MAX_TOOL_OUTPUT_CHARS),
        })
        .collect();

    let mut by_scripted_turn: BTreeMap<usize, Vec<&str>> = BTreeMap::new();
    for turn in &res.turns {
        let trimmed = turn.visible_content.trim();
        if !trimmed.is_empty() {
            by_scripted_turn
                .entry(turn.scripted_user_turn)
                .or_default()
                .push(trimmed);
        }
    }

    let include_scripted = suite_task.interaction_mode == InteractionMode::ScriptedMultiTurn
        || !suite_task.follow_up_prompts.is_empty()
        || by_scripted_turn.len() > 1;
    let scripted_turn_responses = if include_scripted {
        by_scripted_turn
            .into_iter()
            .map(|(scripted_user_turn, parts)| ScriptedTurnResponse {
                scripted_user_turn,
                visible_response: truncate_chars(&parts.join("\n\n"), MAX_TURN_RESPONSE_CHARS),
            })
            .collect()
    } else {
        Vec::new()
    };

    GradingCandidate {
        candidate_id: candidate_id.to_string(),
        status: res.status,
        error_detail: res.error_detail.clone(),
        turn_count: res.turn_count,
        malformed_tool_calls: res.malformed_tool_calls,
        tool_calls,
        scripted_turn_responses,
        final_response: truncate_chars(&res.final_response, MAX_FINAL_RESPONSE_CHARS),
        pre_checks_passed: res.pre_checks_passed,
        pre_checks_total: res.pre_checks_total,
        pre_checks: res.pre_checks.clone(),
    }
}

/// Reads and concatenates all [`GradeBatchItem`] entries from file or directory paths.
pub fn read_grade_batch_files(inputs: &[PathBuf]) -> Result<Vec<GradeBatchItem>, GradingError> {
    if inputs.is_empty() {
        return Err(GradingError::Validation(
            "at least one --input file or directory is required".to_string(),
        ));
    }

    let mut resolved_files = Vec::new();
    for path in inputs {
        if path.is_file() {
            resolved_files.push(path.clone());
        } else if path.is_dir() {
            let mut dir_files: Vec<PathBuf> = fs::read_dir(path)
                .map_err(|source| GradingError::Io {
                    path: path.clone(),
                    source,
                })?
                .filter_map(|entry| entry.ok().map(|e| e.path()))
                .filter(|p| {
                    p.is_file()
                        && p.extension()
                            .and_then(|ext| ext.to_str())
                            .is_some_and(|ext| ext.eq_ignore_ascii_case("ason"))
                })
                .collect();
            dir_files.sort();
            resolved_files.extend(dir_files);
        } else {
            return Err(GradingError::Validation(format!(
                "input path does not exist or is neither file nor directory: {}",
                path.display()
            )));
        }
    }

    if resolved_files.is_empty() {
        return Err(GradingError::Validation(
            "no .ason grade batch files found under the provided --input path(s)".to_string(),
        ));
    }

    let mut items = Vec::new();
    for file_path in &resolved_files {
        let text = fs::read_to_string(file_path).map_err(|source| GradingError::Io {
            path: file_path.clone(),
            source,
        })?;
        let batch = parse_grade_batch_ason(&text).map_err(|err| {
            GradingError::Validation(format!(
                "failed to parse grade batch ASON at {}: {err}",
                file_path.display()
            ))
        })?;
        if batch.grades.is_empty() {
            return Err(GradingError::Validation(format!(
                "grade batch file {} contains an empty `grades` list",
                file_path.display()
            )));
        }
        items.extend(batch.grades);
    }

    Ok(items)
}

/// Parses a [`GradeBatchFile`] from ASON text, accepting both integer (e.g. `5`) and decimal
/// (e.g. `4.5`, `5.0`) `score` literals as well as optional `notes`.
pub fn parse_grade_batch_ason(input: &str) -> Result<GradeBatchFile, GradingError> {
    let root = ason::de_value_from_str(input)?;
    let root_fields = match root {
        ason::Value::Object(fields) => fields,
        other => {
            return Err(GradingError::Validation(format!(
                "expected top-level ASON object with `grades`, got {other:?}"
            )));
        }
    };

    let mut raw_grades: Option<Vec<ason::Value>> = None;
    for (key, value) in root_fields {
        match key.as_str() {
            "grades" => match value {
                ason::Value::List(items) => raw_grades = Some(items),
                other => {
                    return Err(GradingError::Validation(format!(
                        "`grades` must be an ASON list, got {other:?}"
                    )));
                }
            },
            unknown => {
                return Err(GradingError::Validation(format!(
                    "unexpected top-level field '{unknown}' in grade batch file (expected only `grades`)"
                )));
            }
        }
    }

    let raw_items = raw_grades.ok_or_else(|| {
        GradingError::Validation("missing required `grades` list in grade batch file".to_string())
    })?;

    let mut grades = Vec::with_capacity(raw_items.len());
    for (idx, item) in raw_items.into_iter().enumerate() {
        let obj_fields = match item {
            ason::Value::Object(fields) => fields,
            other => {
                return Err(GradingError::Validation(format!(
                    "grades[{idx}] must be an ASON object, got {other:?}"
                )));
            }
        };

        let mut task_id: Option<String> = None;
        let mut candidate_id: Option<String> = None;
        let mut score: Option<f64> = None;
        let mut notes: Option<String> = None;

        for (key, value) in obj_fields {
            match key.as_str() {
                "task_id" => {
                    task_id = Some(extract_string_value(value, idx, "task_id")?);
                }
                "candidate_id" => {
                    candidate_id = Some(extract_string_value(value, idx, "candidate_id")?);
                }
                "score" => {
                    score = Some(extract_numeric_score(value, idx)?);
                }
                "notes" => {
                    notes = Some(extract_string_value(value, idx, "notes")?);
                }
                unknown => {
                    return Err(GradingError::Validation(format!(
                        "grades[{idx}] contains unknown field '{unknown}'"
                    )));
                }
            }
        }

        let task_id = task_id.ok_or_else(|| {
            GradingError::Validation(format!("grades[{idx}] is missing required `task_id`"))
        })?;
        let candidate_id = candidate_id.ok_or_else(|| {
            GradingError::Validation(format!("grades[{idx}] is missing required `candidate_id`"))
        })?;
        let score = score.ok_or_else(|| {
            GradingError::Validation(format!("grades[{idx}] is missing required `score`"))
        })?;

        grades.push(GradeBatchItem {
            task_id,
            candidate_id,
            score,
            notes: notes.unwrap_or_default(),
        });
    }

    Ok(GradeBatchFile { grades })
}

fn extract_string_value(
    value: ason::Value,
    idx: usize,
    field: &str,
) -> Result<String, GradingError> {
    match value {
        ason::Value::String(s) => Ok(s),
        other => Err(GradingError::Validation(format!(
            "grades[{idx}].{field} must be a String, got {other:?}"
        ))),
    }
}

fn extract_numeric_score(value: ason::Value, idx: usize) -> Result<f64, GradingError> {
    match value {
        ason::Value::F64(v) => Ok(v),
        ason::Value::F32(v) => Ok(f64::from(v)),
        ason::Value::I64(v) => Ok(v as f64),
        ason::Value::I32(v) => Ok(f64::from(v)),
        ason::Value::I16(v) => Ok(f64::from(v)),
        ason::Value::I8(v) => Ok(f64::from(v)),
        ason::Value::U64(v) => Ok(v as f64),
        ason::Value::U32(v) => Ok(f64::from(v)),
        ason::Value::U16(v) => Ok(f64::from(v)),
        ason::Value::U8(v) => Ok(f64::from(v)),
        other => Err(GradingError::Validation(format!(
            "grades[{idx}].score must be numeric (e.g., 4.5 or 5), got {other:?}"
        ))),
    }
}

/// Validates every [`GradeBatchItem`], un-blinds via `mapping` if provided, updates `table`,
/// refreshes weighted totals, and returns post-apply coverage statistics.
pub fn apply_grade_items(
    table: &mut ScoreTable,
    items: &[GradeBatchItem],
    mapping: Option<&BlindMappingFile>,
    config: &AppConfig,
    suite: Option<&BenchmarkSuite>,
    opts: &ApplyGradesOptions,
) -> Result<ApplyGradesSummary, GradingError> {
    if items.is_empty() {
        return Err(GradingError::Validation(
            "cannot apply an empty list of grade items".to_string(),
        ));
    }

    let max_score = config.scoring.max_score_per_task;
    let mapping_lookup: HashMap<(&str, &str), &str> = mapping
        .map(|m| {
            m.entries
                .iter()
                .map(|e| {
                    (
                        (e.task_id.as_str(), e.candidate_id.as_str()),
                        e.model_id.as_str(),
                    )
                })
                .collect()
        })
        .unwrap_or_default();

    let mut seen_pairs: HashSet<(&str, &str)> = HashSet::with_capacity(items.len());
    let mut resolved_updates: Vec<(usize, usize, f64, &str)> = Vec::with_capacity(items.len());

    // Validate all items completely before mutating `table` so rejected batches stay atomic.
    for (idx, item) in items.iter().enumerate() {
        let task_id = item.task_id.trim();
        let candidate_id = item.candidate_id.trim();
        if task_id.is_empty() {
            return Err(GradingError::Validation(format!(
                "grade item #{idx} has empty task_id"
            )));
        }
        if candidate_id.is_empty() {
            return Err(GradingError::Validation(format!(
                "grade item #{idx} (task '{task_id}') has empty candidate_id"
            )));
        }
        if !item.score.is_finite() || item.score < 0.0 || item.score > max_score {
            return Err(GradingError::Validation(format!(
                "grade item #{idx} ({task_id} / {candidate_id}) score {} is outside 0.0..={max_score}",
                item.score
            )));
        }
        if !seen_pairs.insert((task_id, candidate_id)) {
            return Err(GradingError::Validation(format!(
                "duplicate grade entry in batch for ({task_id}, {candidate_id})"
            )));
        }

        let resolved_model_id = if let Some(&mapped_id) =
            mapping_lookup.get(&(task_id, candidate_id))
        {
            mapped_id
        } else {
            let allow_direct_model_id = mapping.is_none_or(|m| !m.blind);
            if allow_direct_model_id
                && let Ok(model_idx) = resolve_model_index(&table.models, candidate_id)
            {
                table.models[model_idx].model_id.as_str()
            } else {
                let hint = if mapping.is_some_and(|m| m.blind) {
                    " (not found in blind mapping.ason for this task_id)"
                } else {
                    " (provide --mapping data/grading_packets/mapping.ason when applying cand_XX IDs)"
                };
                return Err(GradingError::Validation(format!(
                    "unable to resolve candidate '{candidate_id}' for task '{task_id}'{hint}"
                )));
            }
        };

        let model_idx = table
            .models
            .iter()
            .position(|m| m.model_id == resolved_model_id)
            .ok_or_else(|| {
                GradingError::Validation(format!(
                    "resolved model_id '{resolved_model_id}' for ({task_id}, {candidate_id}) does not exist in score table"
                ))
            })?;

        let task_idx = table.models[model_idx]
            .tasks
            .iter()
            .position(|t| t.task_id == task_id)
            .ok_or_else(|| {
                GradingError::Validation(format!(
                    "task '{task_id}' does not exist under model '{resolved_model_id}'"
                ))
            })?;

        resolved_updates.push((model_idx, task_idx, item.score, item.notes.as_str()));
    }

    let mut applied = 0usize;
    let mut skipped_manual = 0usize;
    for (model_idx, task_idx, score, notes) in resolved_updates {
        let entry = &mut table.models[model_idx].tasks[task_idx];
        if entry.grade_source == GradeSource::Manual && !opts.overwrite_manual {
            skipped_manual += 1;
            continue;
        }
        entry.score = Some(score);
        entry.grade_source = GradeSource::RubricReviewed;
        entry.notes = notes.to_string();
        applied += 1;
    }

    refresh_score_table(table, config, suite)?;
    let status = compute_grading_status(table);

    Ok(ApplyGradesSummary {
        applied,
        skipped_manual,
        status,
    })
}

/// Computes rubric review coverage across all models, categories, and tasks in `table`.
pub fn compute_grading_status(table: &ScoreTable) -> GradingStatusSummary {
    let mut rubric_reviewed = 0usize;
    let mut manual = 0usize;
    let mut precheck_baseline = 0usize;
    let mut ungraded = 0usize;
    let mut total_entries = 0usize;

    let mut task_order: Vec<(String, String)> = Vec::new();
    let mut task_counts: HashMap<String, (usize, usize, usize)> = HashMap::new();
    let mut cat_counts: HashMap<String, (usize, usize, usize)> = HashMap::new();

    for model in &table.models {
        for task in &model.tasks {
            total_entries += 1;
            let is_reviewed = match task.grade_source {
                GradeSource::RubricReviewed => {
                    rubric_reviewed += 1;
                    true
                }
                GradeSource::Manual => {
                    manual += 1;
                    true
                }
                GradeSource::PreCheckBaseline => {
                    precheck_baseline += 1;
                    false
                }
                GradeSource::Ungraded => {
                    ungraded += 1;
                    false
                }
            };

            if !task_counts.contains_key(&task.task_id) {
                task_order.push((task.task_id.clone(), task.category_id.clone()));
            }
            let tc = task_counts.entry(task.task_id.clone()).or_insert((0, 0, 0));
            tc.2 += 1;
            if is_reviewed {
                tc.0 += 1;
            } else {
                tc.1 += 1;
            }

            let cc = cat_counts
                .entry(task.category_id.clone())
                .or_insert((0, 0, 0));
            cc.2 += 1;
            if is_reviewed {
                cc.0 += 1;
            } else {
                cc.1 += 1;
            }
        }
    }

    let mut pending_tasks = Vec::new();
    let mut completed_tasks = 0usize;
    for (task_id, category_id) in &task_order {
        let (reviewed, pending, total) = task_counts.get(task_id).copied().unwrap_or((0, 0, 0));
        if pending == 0 {
            completed_tasks += 1;
        } else {
            pending_tasks.push(TaskPendingStatus {
                task_id: task_id.clone(),
                category_id: category_id.clone(),
                reviewed,
                pending,
                total,
            });
        }
    }

    let mut categories = Vec::with_capacity(table.category_weights.len());
    let mut seen_cats = HashSet::new();
    for cw in &table.category_weights {
        let (reviewed, pending, total) = cat_counts.get(&cw.id).copied().unwrap_or((0, 0, 0));
        categories.push(CategoryGradingStatus {
            category_id: cw.id.clone(),
            reviewed,
            pending,
            total,
        });
        seen_cats.insert(cw.id.clone());
    }
    for (cat_id, (reviewed, pending, total)) in cat_counts {
        if !seen_cats.contains(&cat_id) {
            categories.push(CategoryGradingStatus {
                category_id: cat_id,
                reviewed,
                pending,
                total,
            });
        }
    }

    let total_tasks = task_order.len();
    let pending_entries = precheck_baseline + ungraded;

    GradingStatusSummary {
        total_models: table.models.len(),
        total_tasks,
        total_entries,
        rubric_reviewed,
        manual,
        precheck_baseline,
        ungraded,
        pending_entries,
        completed_tasks,
        pending_tasks,
        categories,
    }
}

/// Reads and deserializes a [`BlindMappingFile`] from an ASON file at `path`.
pub fn read_blind_mapping_ason(path: &Path) -> Result<BlindMappingFile, GradingError> {
    let text = fs::read_to_string(path).map_err(|source| GradingError::Io {
        path: path.to_path_buf(),
        source,
    })?;
    Ok(ason::de_from_str(&text)?)
}

/// Reads and deserializes a [`GradingPacket`] from an ASON file at `path`.
pub fn read_grading_packet_ason(path: &Path) -> Result<GradingPacket, GradingError> {
    let text = fs::read_to_string(path).map_err(|source| GradingError::Io {
        path: path.to_path_buf(),
        source,
    })?;
    Ok(ason::de_from_str(&text)?)
}

/// Reads and deserializes a [`GradingPacketIndex`] from an ASON file at `path`.
pub fn read_grading_index_ason(path: &Path) -> Result<GradingPacketIndex, GradingError> {
    let text = fs::read_to_string(path).map_err(|source| GradingError::Io {
        path: path.to_path_buf(),
        source,
    })?;
    Ok(ason::de_from_str(&text)?)
}

fn write_ason_atomic<T: Serialize>(value: &T, path: &Path) -> Result<(), GradingError> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent).map_err(|source| GradingError::Io {
            path: path.to_path_buf(),
            source,
        })?;
    }
    let tmp_path = path.with_extension("ason.tmp");
    let ason_text = ason::ser_to_string(value)?;
    fs::write(&tmp_path, ason_text).map_err(|source| GradingError::Io {
        path: tmp_path.clone(),
        source,
    })?;
    fs::rename(&tmp_path, path).map_err(|source| GradingError::Io {
        path: path.to_path_buf(),
        source,
    })?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::CategoryWeight;
    use crate::scoring::{CategoryScoreSummary, ModelScoreRecord, TaskScoreEntry};

    fn minimal_test_config() -> AppConfig {
        let mut cfg =
            AppConfig::load_from_file(&Path::new(env!("CARGO_MANIFEST_DIR")).join("config.ason"))
                .expect("load config.ason");
        cfg.scoring.category_weights = vec![CategoryWeight {
            id: "everyday_communication".to_string(),
            display_name: "Everyday".to_string(),
            weight: 1.0,
        }];
        cfg
    }

    fn minimal_score_table(cfg: &AppConfig) -> ScoreTable {
        let mut tbl = ScoreTable {
            schema_version: 1,
            generated_at_unix_secs: 1,
            updated_at_unix_secs: 1,
            suite_id: "lsmb-v1".to_string(),
            max_score_per_task: 5.0,
            category_weights: cfg.scoring.category_weights.clone(),
            models: vec![
                ModelScoreRecord {
                    model_id: "org/alpha-4b".to_string(),
                    report_file: "org__alpha-4b.ason".to_string(),
                    load_succeeded: true,
                    graded_tasks: 1,
                    total_tasks: 1,
                    weighted_total_score: 2.0,
                    max_weighted_score: 5.0,
                    weighted_average_score: 2.0,
                    weighted_pct: 40.0,
                    category_scores: vec![CategoryScoreSummary {
                        category_id: "everyday_communication".to_string(),
                        display_name: "Everyday".to_string(),
                        weight: 1.0,
                        graded_tasks: 1,
                        total_tasks: 1,
                        mean_score: 2.0,
                        normalized_pct: 40.0,
                        weighted_contribution: 2.0,
                        pre_checks_passed: 1,
                        pre_checks_total: 2,
                    }],
                    tasks: vec![TaskScoreEntry {
                        task_id: "ec_01_test".to_string(),
                        category_id: "everyday_communication".to_string(),
                        status: TaskRunStatus::Completed,
                        pre_checks_passed: 1,
                        pre_checks_total: 2,
                        pre_check_summary: "1/2 passed".to_string(),
                        suggested_score: 2.5,
                        score: Some(2.0),
                        grade_source: GradeSource::Manual,
                        notes: "hand graded".to_string(),
                    }],
                },
                ModelScoreRecord {
                    model_id: "org/beta-4b".to_string(),
                    report_file: "org__beta-4b.ason".to_string(),
                    load_succeeded: true,
                    graded_tasks: 1,
                    total_tasks: 1,
                    weighted_total_score: 3.0,
                    max_weighted_score: 5.0,
                    weighted_average_score: 3.0,
                    weighted_pct: 60.0,
                    category_scores: vec![],
                    tasks: vec![TaskScoreEntry {
                        task_id: "ec_01_test".to_string(),
                        category_id: "everyday_communication".to_string(),
                        status: TaskRunStatus::Completed,
                        pre_checks_passed: 2,
                        pre_checks_total: 2,
                        pre_check_summary: "2/2 passed".to_string(),
                        suggested_score: 5.0,
                        score: Some(3.0),
                        grade_source: GradeSource::PreCheckBaseline,
                        notes: String::new(),
                    }],
                },
            ],
        };
        refresh_score_table(&mut tbl, cfg, None).expect("refresh");
        tbl
    }

    #[test]
    fn truncate_chars_preserves_multibyte_utf8_boundaries() {
        let zh = "一二三四五六七八九十";
        let unchanged = truncate_chars(zh, 10);
        assert_eq!(unchanged, zh);

        let cut = truncate_chars(zh, 4);
        assert!(cut.starts_with("一二三四"));
        assert!(cut.contains("[truncated, original 10 chars]"));
    }

    #[test]
    fn grade_batch_ason_accepts_integers_floats_and_optional_notes() {
        let raw = r#"{
            grades: [
                {
                    task_id: "ec_01_weekend_trip_budget"
                    candidate_id: "cand_01"
                    score: 5
                    notes: "Exact arithmetic and clear plan"
                }
                {
                    task_id: "ec_01_weekend_trip_budget"
                    candidate_id: "cand_02"
                    score: 3.5
                }
            ]
        }"#;
        let parsed = parse_grade_batch_ason(raw).expect("parse batch ASON");
        assert_eq!(parsed.grades.len(), 2);
        assert_eq!(parsed.grades[0].score, 5.0);
        assert_eq!(parsed.grades[0].notes, "Exact arithmetic and clear plan");
        assert_eq!(parsed.grades[1].score, 3.5);
        assert_eq!(parsed.grades[1].notes, "");
    }

    #[test]
    fn blind_order_key_differs_across_tasks_and_is_deterministic() {
        let k1a = blind_order_key("ec_01", "org/model-a");
        let k1b = blind_order_key("ec_01", "org/model-a");
        let k2a = blind_order_key("ec_02", "org/model-a");
        assert_eq!(k1a, k1b);
        assert_ne!(k1a, k2a);
    }

    #[test]
    fn apply_grade_items_validates_atomically_and_protects_manual_grades() {
        let cfg = minimal_test_config();
        let mut table = minimal_score_table(&cfg);
        let original = table.clone();
        let mapping = BlindMappingFile {
            schema_version: 1,
            blind: true,
            entries: vec![
                BlindMappingEntry {
                    task_id: "ec_01_test".to_string(),
                    candidate_id: "cand_01".to_string(),
                    model_id: "org/alpha-4b".to_string(),
                },
                BlindMappingEntry {
                    task_id: "ec_01_test".to_string(),
                    candidate_id: "cand_02".to_string(),
                    model_id: "org/beta-4b".to_string(),
                },
            ],
        };

        // 1. Out-of-range score rejects without mutating table
        let bad_range = vec![
            GradeBatchItem {
                task_id: "ec_01_test".to_string(),
                candidate_id: "cand_02".to_string(),
                score: 4.5,
                notes: "good".to_string(),
            },
            GradeBatchItem {
                task_id: "ec_01_test".to_string(),
                candidate_id: "cand_01".to_string(),
                score: 5.5,
                notes: "bad".to_string(),
            },
        ];
        assert!(
            apply_grade_items(
                &mut table,
                &bad_range,
                Some(&mapping),
                &cfg,
                None,
                &ApplyGradesOptions::default()
            )
            .is_err()
        );
        assert_eq!(table, original);

        // 2. Non-finite score rejects
        let bad_nan = vec![GradeBatchItem {
            task_id: "ec_01_test".to_string(),
            candidate_id: "cand_02".to_string(),
            score: f64::NAN,
            notes: String::new(),
        }];
        assert!(
            apply_grade_items(
                &mut table,
                &bad_nan,
                Some(&mapping),
                &cfg,
                None,
                &ApplyGradesOptions::default()
            )
            .is_err()
        );
        assert_eq!(table, original);

        // 3. Duplicate (task_id, candidate_id) rejects
        let dup = vec![
            GradeBatchItem {
                task_id: "ec_01_test".to_string(),
                candidate_id: "cand_02".to_string(),
                score: 4.0,
                notes: "a".to_string(),
            },
            GradeBatchItem {
                task_id: "ec_01_test".to_string(),
                candidate_id: "cand_02".to_string(),
                score: 4.5,
                notes: "b".to_string(),
            },
        ];
        assert!(
            apply_grade_items(
                &mut table,
                &dup,
                Some(&mapping),
                &cfg,
                None,
                &ApplyGradesOptions::default()
            )
            .is_err()
        );
        assert_eq!(table, original);

        // 4. Unknown candidate rejects (cannot use real model_id in blind mode!)
        let real_id_in_blind = vec![GradeBatchItem {
            task_id: "ec_01_test".to_string(),
            candidate_id: "org/beta-4b".to_string(),
            score: 4.0,
            notes: String::new(),
        }];
        assert!(
            apply_grade_items(
                &mut table,
                &real_id_in_blind,
                Some(&mapping),
                &cfg,
                None,
                &ApplyGradesOptions::default()
            )
            .is_err()
        );

        // 5. Valid batch preserves Manual by default, updates PreCheckBaseline -> RubricReviewed
        let valid = vec![
            GradeBatchItem {
                task_id: "ec_01_test".to_string(),
                candidate_id: "cand_01".to_string(),
                score: 4.5,
                notes: "would overwrite manual".to_string(),
            },
            GradeBatchItem {
                task_id: "ec_01_test".to_string(),
                candidate_id: "cand_02".to_string(),
                score: 4.5,
                notes: "clean completion".to_string(),
            },
        ];
        let summary = apply_grade_items(
            &mut table,
            &valid,
            Some(&mapping),
            &cfg,
            None,
            &ApplyGradesOptions::default(),
        )
        .expect("apply valid");
        assert_eq!(summary.applied, 1);
        assert_eq!(summary.skipped_manual, 1);
        assert_eq!(summary.status.manual, 1);
        assert_eq!(summary.status.rubric_reviewed, 1);
        assert_eq!(summary.status.pending_entries, 0);

        let alpha = table
            .models
            .iter()
            .find(|m| m.model_id == "org/alpha-4b")
            .expect("alpha");
        assert_eq!(alpha.tasks[0].score, Some(2.0));
        assert_eq!(alpha.tasks[0].grade_source, GradeSource::Manual);

        let beta = table
            .models
            .iter()
            .find(|m| m.model_id == "org/beta-4b")
            .expect("beta");
        assert_eq!(beta.tasks[0].score, Some(4.5));
        assert_eq!(beta.tasks[0].grade_source, GradeSource::RubricReviewed);

        // 6. overwrite_manual: true overrides Manual entry
        let summary2 = apply_grade_items(
            &mut table,
            &valid[..1],
            Some(&mapping),
            &cfg,
            None,
            &ApplyGradesOptions {
                overwrite_manual: true,
            },
        )
        .expect("overwrite manual");
        assert_eq!(summary2.applied, 1);
        assert_eq!(summary2.skipped_manual, 0);
        assert_eq!(summary2.status.rubric_reviewed, 2);
    }
}
