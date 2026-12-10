//! Phase 5 grading table management and configurable weighted score aggregation.

use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::config::{AppConfig, CategoryWeight, ConfigError, load_all_excluded_model_ids};
use crate::runner::{
    RUN_MANIFEST_FILENAME, RunnerError, TaskRunResult, TaskRunStatus, read_model_report_ason,
    read_run_manifest_ason,
};
use crate::suite::BenchmarkSuite;

/// Errors returned while initializing, validating, updating, or persisting score tables.
#[derive(Debug, Error)]
pub enum ScoringError {
    /// Filesystem I/O failure reading or writing the score table.
    #[error("scoring I/O error at {path}: {source}")]
    Io {
        /// File path involved.
        path: PathBuf,
        /// Underlying OS error.
        #[source]
        source: std::io::Error,
    },

    /// ASON serialization or deserialization error.
    #[error("scoring ASON error: {0}")]
    Ason(#[from] ason::AsonError),

    /// Error reading Phase 4 manifest or model run reports.
    #[error(transparent)]
    Runner(#[from] RunnerError),

    /// Error reading excluded or VRAM-skipped model lists.
    #[error(transparent)]
    Config(#[from] ConfigError),

    /// Score table contents or inputs violated semantic invariants.
    #[error("invalid score table: {0}")]
    Validation(String),
}

/// Origin/review status of a task's assigned `0..=5` score.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
pub enum GradeSource {
    /// No score has been assigned yet (`score == None`).
    Ungraded,
    /// Score was seeded automatically from objective Phase 3/4 pre-check outcomes.
    PreCheckBaseline,
    /// Score was explicitly assigned via `asmb set-score` or manual edit.
    Manual,
    /// Score was reviewed against the task's `GradingRubric`.
    RubricReviewed,
}

/// Per-task grading row combining automated pre-check summary and `0..=5` score.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct TaskScoreEntry {
    /// Stable task identifier (`ec_01_weekend_trip_budget`, etc.).
    pub task_id: String,
    /// Category identifier matching `config.scoring.category_weights[].id`.
    pub category_id: String,
    /// Terminal execution status observed in Phase 4.
    pub status: TaskRunStatus,
    /// Count of passed automated objective pre-checks.
    pub pre_checks_passed: usize,
    /// Total automated objective pre-checks evaluated for this task.
    pub pre_checks_total: usize,
    /// Human-readable summary of passed/failed pre-checks.
    pub pre_check_summary: String,
    /// Deterministic `0.0..=max_score` baseline suggestion derived from pre-checks & status.
    pub suggested_score: f64,
    /// Authoritative `0.0..=max_score` score used in weighted aggregation (`None` if ungraded).
    pub score: Option<f64>,
    /// Source of `score`.
    pub grade_source: GradeSource,
    /// Optional reviewer notes or justification.
    pub notes: String,
}

/// Aggregated score breakdown for one benchmark category on one model.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct CategoryScoreSummary {
    /// Category identifier.
    pub category_id: String,
    /// Human-readable category display name from config.
    pub display_name: String,
    /// Configured scoring weight applied to this category.
    pub weight: f64,
    /// Number of tasks in this category with `score.is_some()`.
    pub graded_tasks: usize,
    /// Total tasks in this category for this model.
    pub total_tasks: usize,
    /// Mean task score (`0.0..=max_score`) across graded tasks in this category.
    pub mean_score: f64,
    /// Normalized percentage (`0.0..=100.0`) relative to `max_score_per_task`.
    pub normalized_pct: f64,
    /// Weighted contribution (`mean_score * weight`) added to `weighted_total_score`.
    pub weighted_contribution: f64,
    /// Total automated pre-checks passed across tasks in this category.
    pub pre_checks_passed: usize,
    /// Total automated pre-checks across tasks in this category.
    pub pre_checks_total: usize,
}

/// Complete grading record and weighted totals for one evaluated model.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ModelScoreRecord {
    /// Model identifier (`<publisher>/<model_stem>`).
    pub model_id: String,
    /// Relative filename of the Phase 4 `.ason` report inside `results_dir`.
    pub report_file: String,
    /// Whether `llama-server` loaded the model cleanly.
    pub load_succeeded: bool,
    /// Number of tasks with an assigned `score`.
    pub graded_tasks: usize,
    /// Total tasks listed for this model.
    pub total_tasks: usize,
    /// Weighted sum across all categories: `sum(mean_score_c * weight_c)`.
    pub weighted_total_score: f64,
    /// Theoretical maximum weighted score: `sum(max_score_per_task * weight_c)`.
    pub max_weighted_score: f64,
    /// Weighted average on the `0.0..=max_score_per_task` scale (`weighted_total_score / sum(weights)`).
    pub weighted_average_score: f64,
    /// Normalized total percentage (`0.0..=100.0`): `weighted_total_score / max_weighted_score * 100`.
    pub weighted_pct: f64,
    /// Per-category breakdowns ordered by `config.scoring.category_weights`.
    pub category_scores: Vec<CategoryScoreSummary>,
    /// Per-task score entries ordered by `suite.tasks`.
    pub tasks: Vec<TaskScoreEntry>,
}

/// Top-level Phase 5 score table persisted to `config.paths.scores_file` (`data/scores.ason`).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ScoreTable {
    /// Schema version (currently `1`).
    pub schema_version: u32,
    /// UNIX epoch timestamp when this score table was first created.
    pub generated_at_unix_secs: u64,
    /// UNIX epoch timestamp of the latest refresh or grade update.
    pub updated_at_unix_secs: u64,
    /// Benchmark suite identifier (`asmb-v2`).
    pub suite_id: String,
    /// Maximum score per task (`5.0`).
    pub max_score_per_task: f64,
    /// Snapshot of category weights used to compute `models[].weighted_total_score`.
    pub category_weights: Vec<CategoryWeight>,
    /// Ranked model score records (sorted descending by `weighted_total_score`).
    pub models: Vec<ModelScoreRecord>,
}

/// Options controlling [`init_score_table`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct InitScoresOptions {
    /// Seed `Ungraded` tasks with `suggested_score` (`PreCheckBaseline`).
    pub seed_from_prechecks: bool,
    /// Re-seed existing `PreCheckBaseline` entries too (never overwrites `Manual`/`RubricReviewed`).
    pub overwrite_baseline: bool,
}

/// Computes a deterministic `0.0..=max_score` baseline score (rounded to `0.5`) from
/// objective pre-checks and task execution status.
pub fn compute_suggested_score(task: &TaskRunResult, max_score: f64) -> f64 {
    if task.pre_checks_total == 0 || !max_score.is_finite() || max_score <= 0.0 {
        return 0.0;
    }
    if task.status != TaskRunStatus::Completed
        && task.final_response.trim().is_empty()
        && task.tool_calls.is_empty()
    {
        return 0.0;
    }

    let ratio = (task.pre_checks_passed as f64 / task.pre_checks_total as f64).clamp(0.0, 1.0);
    let raw = ratio * max_score;
    let capped = if task.status == TaskRunStatus::Completed {
        raw
    } else {
        // Interrupted/timed-out runs may pass passive checks (e.g., FileUnchangedFromFixture);
        // cap baseline credit at 2.0 pending human rubric inspection.
        raw.min(2.0_f64.min(max_score))
    };

    ((capped * 2.0).round() / 2.0).clamp(0.0, max_score)
}

/// Formats a concise human-readable summary of passed and failed pre-checks for one task.
pub fn format_pre_check_summary(task: &TaskRunResult) -> String {
    if task.pre_checks_total == 0 {
        return "0/0 checks".to_string();
    }
    let failed: Vec<&str> = task
        .pre_checks
        .iter()
        .filter(|c| !c.passed)
        .map(|c| c.check_label.as_str())
        .collect();
    if failed.is_empty() {
        return format!(
            "{}/{} passed",
            task.pre_checks_passed, task.pre_checks_total
        );
    }

    let preview: Vec<&str> = failed.iter().copied().take(4).collect();
    let suffix = if failed.len() > 4 {
        format!(" (+{} more)", failed.len() - 4)
    } else {
        String::new()
    };
    format!(
        "{}/{} passed; failed: {}{}",
        task.pre_checks_passed,
        task.pre_checks_total,
        preview.join(", "),
        suffix
    )
}

/// Initializes or merges a [`ScoreTable`] from Phase 4 reports in `results_dir`.
///
/// Preserves existing `Manual` and `RubricReviewed` scores and notes when `existing` is provided.
pub fn init_score_table(
    config: &AppConfig,
    suite: &BenchmarkSuite,
    results_dir: &Path,
    existing: Option<&ScoreTable>,
    opts: &InitScoresOptions,
) -> Result<ScoreTable, ScoringError> {
    let manifest_path = results_dir.join(RUN_MANIFEST_FILENAME);
    let manifest = read_run_manifest_ason(&manifest_path)?;
    if manifest.models.is_empty() {
        return Err(ScoringError::Validation(format!(
            "manifest {} contains no models",
            manifest_path.display()
        )));
    }

    let existing_by_model: HashMap<&str, &ModelScoreRecord> = existing
        .map(|tbl| {
            tbl.models
                .iter()
                .map(|m| (m.model_id.as_str(), m))
                .collect()
        })
        .unwrap_or_default();

    let excluded_ids = load_all_excluded_model_ids(config, None, None)?;
    let max_score = config.scoring.max_score_per_task;
    let mut model_records = Vec::with_capacity(manifest.models.len());

    for entry in &manifest.models {
        if excluded_ids.contains(&entry.model_id) {
            continue;
        }
        let report_path = results_dir.join(&entry.report_file);
        let report = read_model_report_ason(&report_path)?;

        let existing_tasks: HashMap<&str, &TaskScoreEntry> = existing_by_model
            .get(report.model.id.as_str())
            .map(|m| m.tasks.iter().map(|t| (t.task_id.as_str(), t)).collect())
            .unwrap_or_default();

        let report_tasks: HashMap<&str, &TaskRunResult> = report
            .tasks
            .iter()
            .map(|t| (t.task_id.as_str(), t))
            .collect();

        let mut task_entries = Vec::with_capacity(suite.tasks.len());
        for suite_task in &suite.tasks {
            let (status, passed, total, summary, suggested) =
                if let Some(res) = report_tasks.get(suite_task.id.as_str()) {
                    (
                        res.status,
                        res.pre_checks_passed,
                        res.pre_checks_total,
                        format_pre_check_summary(res),
                        compute_suggested_score(res, max_score),
                    )
                } else if !report.load.succeeded {
                    (
                        TaskRunStatus::ServerError,
                        0,
                        suite_task.pre_checks.len(),
                        format!("model failed to load (0/{})", suite_task.pre_checks.len()),
                        0.0,
                    )
                } else {
                    (
                        TaskRunStatus::ServerError,
                        0,
                        suite_task.pre_checks.len(),
                        format!("task not executed (0/{})", suite_task.pre_checks.len()),
                        0.0,
                    )
                };

            let prev = existing_tasks.get(suite_task.id.as_str()).copied();
            let (score, grade_source, notes) = resolve_task_grade(
                prev,
                suggested,
                report.load.succeeded || report_tasks.contains_key(suite_task.id.as_str()),
                opts,
            );

            task_entries.push(TaskScoreEntry {
                task_id: suite_task.id.clone(),
                category_id: suite_task.category_id.clone(),
                status,
                pre_checks_passed: passed,
                pre_checks_total: total,
                pre_check_summary: summary,
                suggested_score: suggested,
                score,
                grade_source,
                notes,
            });
        }

        model_records.push(ModelScoreRecord {
            model_id: report.model.id.clone(),
            report_file: entry.report_file.clone(),
            load_succeeded: report.load.succeeded,
            graded_tasks: 0,
            total_tasks: task_entries.len(),
            weighted_total_score: 0.0,
            max_weighted_score: 0.0,
            weighted_average_score: 0.0,
            weighted_pct: 0.0,
            category_scores: Vec::new(),
            tasks: task_entries,
        });
    }

    let now = now_unix_secs();
    let generated_at = existing.map_or(now, |t| t.generated_at_unix_secs);
    let mut table = ScoreTable {
        schema_version: 1,
        generated_at_unix_secs: generated_at,
        updated_at_unix_secs: now,
        suite_id: suite.suite_id.clone(),
        max_score_per_task: max_score,
        category_weights: config.scoring.category_weights.clone(),
        models: model_records,
    };

    refresh_score_table(&mut table, config, Some(suite))?;
    Ok(table)
}

fn resolve_task_grade(
    prev: Option<&TaskScoreEntry>,
    suggested: f64,
    task_present_or_failed_load: bool,
    opts: &InitScoresOptions,
) -> (Option<f64>, GradeSource, String) {
    if let Some(old) = prev {
        match old.grade_source {
            GradeSource::Manual | GradeSource::RubricReviewed => {
                return (old.score, old.grade_source, old.notes.clone());
            }
            GradeSource::PreCheckBaseline if !opts.overwrite_baseline => {
                return (old.score, old.grade_source, old.notes.clone());
            }
            GradeSource::Ungraded | GradeSource::PreCheckBaseline => {
                let notes = old.notes.clone();
                if opts.seed_from_prechecks && task_present_or_failed_load {
                    return (Some(suggested), GradeSource::PreCheckBaseline, notes);
                }
                return (None, GradeSource::Ungraded, notes);
            }
        }
    }

    if opts.seed_from_prechecks && task_present_or_failed_load {
        (
            Some(suggested),
            GradeSource::PreCheckBaseline,
            String::new(),
        )
    } else {
        (None, GradeSource::Ungraded, String::new())
    }
}

/// Validates and recalculates all category breakdowns, weighted totals, and rankings on `table`
/// using `config.scoring`.
pub fn refresh_score_table(
    table: &mut ScoreTable,
    config: &AppConfig,
    suite: Option<&BenchmarkSuite>,
) -> Result<(), ScoringError> {
    if table.schema_version == 0 {
        return Err(ScoringError::Validation(
            "score table schema_version must be >= 1".to_string(),
        ));
    }

    let max_score = config.scoring.max_score_per_task;
    let configured_cats: HashMap<&str, &CategoryWeight> = config
        .scoring
        .category_weights
        .iter()
        .map(|c| (c.id.as_str(), c))
        .collect();
    let suite_tasks: Option<HashMap<&str, &str>> = suite.map(|s| {
        s.tasks
            .iter()
            .map(|t| (t.id.as_str(), t.category_id.as_str()))
            .collect()
    });

    let total_weight: f64 = config
        .scoring
        .category_weights
        .iter()
        .map(|c| c.weight)
        .sum();
    let max_weighted_score = max_score * total_weight;

    let excluded_ids = load_all_excluded_model_ids(config, None, None)?;
    if !excluded_ids.is_empty() {
        table.models.retain(|m| !excluded_ids.contains(&m.model_id));
    }

    let mut seen_models = HashSet::new();
    for model in &mut table.models {
        if model.model_id.trim().is_empty() {
            return Err(ScoringError::Validation(
                "model_id in score table must not be empty".to_string(),
            ));
        }
        if !seen_models.insert(model.model_id.clone()) {
            return Err(ScoringError::Validation(format!(
                "duplicate model_id '{}' in score table",
                model.model_id
            )));
        }

        let mut seen_tasks = HashSet::new();
        for task in &model.tasks {
            if !seen_tasks.insert(task.task_id.as_str()) {
                return Err(ScoringError::Validation(format!(
                    "model '{}' has duplicate task_id '{}'",
                    model.model_id, task.task_id
                )));
            }
            if !configured_cats.contains_key(task.category_id.as_str()) {
                return Err(ScoringError::Validation(format!(
                    "model '{}' task '{}' references unknown category '{}'",
                    model.model_id, task.task_id, task.category_id
                )));
            }
            if let Some(st_map) = &suite_tasks {
                match st_map.get(task.task_id.as_str()) {
                    Some(&expected_cat) if expected_cat != task.category_id => {
                        return Err(ScoringError::Validation(format!(
                            "model '{}' task '{}' category '{}' does not match suite category '{}'",
                            model.model_id, task.task_id, task.category_id, expected_cat
                        )));
                    }
                    None => {
                        return Err(ScoringError::Validation(format!(
                            "model '{}' task '{}' does not exist in benchmark suite",
                            model.model_id, task.task_id
                        )));
                    }
                    _ => {}
                }
            }
            if let Some(sc) = task.score
                && (!sc.is_finite() || sc < 0.0 || sc > max_score)
            {
                return Err(ScoringError::Validation(format!(
                    "model '{}' task '{}' score {sc} must be within 0.0..={max_score}",
                    model.model_id, task.task_id
                )));
            }
        }

        let mut cat_summaries = Vec::with_capacity(config.scoring.category_weights.len());
        let mut weighted_total = 0.0_f64;
        let mut total_graded = 0usize;

        for cat in &config.scoring.category_weights {
            let mut cat_total_tasks = 0usize;
            let mut cat_graded_tasks = 0usize;
            let mut cat_score_sum = 0.0_f64;
            let mut cat_pre_passed = 0usize;
            let mut cat_pre_total = 0usize;

            for task in &model.tasks {
                if task.category_id != cat.id {
                    continue;
                }
                cat_total_tasks += 1;
                cat_pre_passed += task.pre_checks_passed;
                cat_pre_total += task.pre_checks_total;
                if let Some(sc) = task.score {
                    cat_graded_tasks += 1;
                    cat_score_sum += sc;
                }
            }

            let mean_score = if cat_graded_tasks > 0 {
                cat_score_sum / cat_graded_tasks as f64
            } else {
                0.0
            };
            let normalized_pct = if max_score > 0.0 {
                (mean_score / max_score) * 100.0
            } else {
                0.0
            };
            let weighted_contribution = mean_score * cat.weight;
            weighted_total += weighted_contribution;
            total_graded += cat_graded_tasks;

            cat_summaries.push(CategoryScoreSummary {
                category_id: cat.id.clone(),
                display_name: cat.display_name.clone(),
                weight: cat.weight,
                graded_tasks: cat_graded_tasks,
                total_tasks: cat_total_tasks,
                mean_score,
                normalized_pct,
                weighted_contribution,
                pre_checks_passed: cat_pre_passed,
                pre_checks_total: cat_pre_total,
            });
        }

        model.graded_tasks = total_graded;
        model.total_tasks = model.tasks.len();
        model.weighted_total_score = weighted_total;
        model.max_weighted_score = max_weighted_score;
        model.weighted_average_score = if total_weight > 0.0 {
            weighted_total / total_weight
        } else {
            0.0
        };
        model.weighted_pct = if max_weighted_score > 0.0 {
            (weighted_total / max_weighted_score) * 100.0
        } else {
            0.0
        };
        model.category_scores = cat_summaries;
    }

    table.max_score_per_task = max_score;
    table.category_weights = config.scoring.category_weights.clone();
    table.updated_at_unix_secs = now_unix_secs();

    table.models.sort_by(|a, b| {
        b.weighted_total_score
            .total_cmp(&a.weighted_total_score)
            .then_with(|| a.model_id.cmp(&b.model_id))
    });

    Ok(())
}

/// Assigns a `0..=max_score` grade for `(model_query, task_id)` and refreshes weighted totals.
///
/// `model_query` matches by exact `model_id` first, or a unique case-insensitive substring match.
pub fn set_task_score(
    table: &mut ScoreTable,
    model_query: &str,
    task_id: &str,
    score: f64,
    grade_source: GradeSource,
    notes: Option<String>,
    config: &AppConfig,
) -> Result<String, ScoringError> {
    let max_score = config.scoring.max_score_per_task;
    if !score.is_finite() || score < 0.0 || score > max_score {
        return Err(ScoringError::Validation(format!(
            "score {score} must be finite and within 0.0..={max_score}"
        )));
    }

    let model_idx = resolve_model_index(&table.models, model_query)?;
    let matched_model_id = table.models[model_idx].model_id.clone();

    let task_entry = table.models[model_idx]
        .tasks
        .iter_mut()
        .find(|t| t.task_id == task_id)
        .ok_or_else(|| {
            ScoringError::Validation(format!(
                "task '{task_id}' not found under model '{matched_model_id}'"
            ))
        })?;

    task_entry.score = Some(score);
    task_entry.grade_source = grade_source;
    if let Some(n) = notes {
        task_entry.notes = n;
    }

    refresh_score_table(table, config, None)?;
    Ok(matched_model_id)
}

/// Resolves a model record index by exact ID or unique case-insensitive substring match.
pub fn resolve_model_index(
    models: &[ModelScoreRecord],
    query: &str,
) -> Result<usize, ScoringError> {
    let trimmed = query.trim();
    if let Some(pos) = models.iter().position(|m| m.model_id == trimmed) {
        return Ok(pos);
    }

    let q_low = trimmed.to_ascii_lowercase();
    let matches: Vec<usize> = models
        .iter()
        .enumerate()
        .filter(|(_, m)| m.model_id.to_ascii_lowercase().contains(&q_low))
        .map(|(idx, _)| idx)
        .collect();

    match matches.len() {
        1 => Ok(matches[0]),
        0 => Err(ScoringError::Validation(format!(
            "no model matched '{query}'"
        ))),
        _ => {
            let ids: Vec<&str> = matches
                .iter()
                .map(|&i| models[i].model_id.as_str())
                .collect();
            Err(ScoringError::Validation(format!(
                "ambiguous model query '{query}' matched {}: {}",
                ids.len(),
                ids.join(", ")
            )))
        }
    }
}

/// Reads and deserializes a [`ScoreTable`] from an ASON file at `path`.
pub fn read_score_table_ason(path: &Path) -> Result<ScoreTable, ScoringError> {
    let content = fs::read_to_string(path).map_err(|source| ScoringError::Io {
        path: path.to_path_buf(),
        source,
    })?;
    Ok(ason::de_from_str(&content)?)
}

/// Atomically serializes and writes `table` as ASON to `path`.
pub fn write_score_table_ason(table: &ScoreTable, path: &Path) -> Result<(), ScoringError> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent).map_err(|source| ScoringError::Io {
            path: path.to_path_buf(),
            source,
        })?;
    }
    let tmp_path = path.with_extension("ason.tmp");
    let ason_text = ason::ser_to_string(table)?;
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

fn now_unix_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::precheck::PreCheckResult;
    use crate::suite::InteractionMode;

    fn repo_config() -> AppConfig {
        AppConfig::load_from_file(&Path::new(env!("CARGO_MANIFEST_DIR")).join("config.ason"))
            .expect("load config.ason")
    }

    fn make_task_result(
        id: &str,
        cat: &str,
        status: TaskRunStatus,
        passed: usize,
        total: usize,
        has_output: bool,
    ) -> TaskRunResult {
        let mut pre_checks = Vec::new();
        for idx in 0..total {
            pre_checks.push(PreCheckResult {
                index: idx,
                check_label: format!("Check_{idx}"),
                passed: idx < passed,
                detail: if idx < passed {
                    "ok".to_string()
                } else {
                    "failed".to_string()
                },
            });
        }
        TaskRunResult {
            task_id: id.to_string(),
            category_id: cat.to_string(),
            interaction_mode: InteractionMode::SingleTurnNoTools,
            status,
            error_detail: None,
            first_turn_ttft_ms: Some(100.0),
            total_duration_ms: 500.0,
            total_prompt_tokens: 100,
            total_completion_tokens: 50,
            turn_count: 1,
            malformed_tool_calls: 0,
            turns: vec![],
            tool_calls: vec![],
            final_response: if has_output {
                "response".to_string()
            } else {
                String::new()
            },
            pre_checks,
            pre_checks_passed: passed,
            pre_checks_total: total,
        }
    }

    #[test]
    fn suggested_score_handles_completed_interrupted_and_empty_runs() {
        let all_pass = make_task_result(
            "t1",
            "everyday_communication",
            TaskRunStatus::Completed,
            3,
            3,
            true,
        );
        assert_eq!(compute_suggested_score(&all_pass, 5.0), 5.0);

        let partial = make_task_result(
            "t2",
            "everyday_communication",
            TaskRunStatus::Completed,
            4,
            7,
            true,
        );
        // 4/7 * 5 = 2.857 -> nearest 0.5 is 3.0
        assert_eq!(compute_suggested_score(&partial, 5.0), 3.0);

        let timed_out_with_passive_checks = make_task_result(
            "t3",
            "instruction_safety",
            TaskRunStatus::TimedOut,
            3,
            3,
            true,
        );
        // Capped at 2.0 because status != Completed
        assert_eq!(
            compute_suggested_score(&timed_out_with_passive_checks, 5.0),
            2.0
        );

        let empty_fail = make_task_result(
            "t4",
            "instruction_safety",
            TaskRunStatus::ServerError,
            2,
            2,
            false,
        );
        assert_eq!(compute_suggested_score(&empty_fail, 5.0), 0.0);
    }

    #[test]
    fn weighted_aggregation_recalculates_and_reranks_on_weight_change() {
        let mut cfg = repo_config();
        // Simplify to 2 categories for clear hand-checkable math.
        cfg.scoring.category_weights = vec![
            CategoryWeight {
                id: "everyday_communication".to_string(),
                display_name: "Everyday".to_string(),
                weight: 2.0,
            },
            CategoryWeight {
                id: "basic_coding_web".to_string(),
                display_name: "Coding".to_string(),
                weight: 1.0,
            },
        ];

        let entry = |id: &str, cat: &str, sc: Option<f64>| TaskScoreEntry {
            task_id: id.to_string(),
            category_id: cat.to_string(),
            status: TaskRunStatus::Completed,
            pre_checks_passed: 1,
            pre_checks_total: 1,
            pre_check_summary: "1/1 passed".to_string(),
            suggested_score: sc.unwrap_or(0.0),
            score: sc,
            grade_source: if sc.is_some() {
                GradeSource::Manual
            } else {
                GradeSource::Ungraded
            },
            notes: String::new(),
        };

        let mut table = ScoreTable {
            schema_version: 1,
            generated_at_unix_secs: 100,
            updated_at_unix_secs: 100,
            suite_id: "asmb-v2".to_string(),
            max_score_per_task: 5.0,
            category_weights: cfg.scoring.category_weights.clone(),
            models: vec![
                ModelScoreRecord {
                    model_id: "model/coder".to_string(),
                    report_file: "model__coder.ason".to_string(),
                    load_succeeded: true,
                    graded_tasks: 0,
                    total_tasks: 2,
                    weighted_total_score: 0.0,
                    max_weighted_score: 0.0,
                    weighted_average_score: 0.0,
                    weighted_pct: 0.0,
                    category_scores: vec![],
                    tasks: vec![
                        entry("ec_1", "everyday_communication", Some(2.0)),
                        entry("cw_1", "basic_coding_web", Some(5.0)),
                    ],
                },
                ModelScoreRecord {
                    model_id: "model/chat".to_string(),
                    report_file: "model__chat.ason".to_string(),
                    load_succeeded: true,
                    graded_tasks: 0,
                    total_tasks: 2,
                    weighted_total_score: 0.0,
                    max_weighted_score: 0.0,
                    weighted_average_score: 0.0,
                    weighted_pct: 0.0,
                    category_scores: vec![],
                    tasks: vec![
                        entry("ec_1", "everyday_communication", Some(4.0)),
                        entry("cw_1", "basic_coding_web", Some(2.0)),
                    ],
                },
            ],
        };

        refresh_score_table(&mut table, &cfg, None).expect("refresh");
        // chat: 4*2 + 2*1 = 10.0; coder: 2*2 + 5*1 = 9.0
        assert_eq!(table.models[0].model_id, "model/chat");
        assert!((table.models[0].weighted_total_score - 10.0).abs() < 1e-9);
        assert!((table.models[0].max_weighted_score - 15.0).abs() < 1e-9);
        assert!((table.models[1].weighted_total_score - 9.0).abs() < 1e-9);

        // Flip weights so coding dominates -> coder should move to #1 without touching task scores.
        cfg.scoring.category_weights[0].weight = 0.5;
        cfg.scoring.category_weights[1].weight = 3.0;
        refresh_score_table(&mut table, &cfg, None).expect("re-refresh");
        assert_eq!(table.models[0].model_id, "model/coder");
        assert!((table.models[0].weighted_total_score - 16.0).abs() < 1e-9);
        assert!((table.models[1].weighted_total_score - 8.0).abs() < 1e-9);

        // ASON round-trip check
        let encoded = ason::ser_to_string(&table).expect("serialize ScoreTable");
        let decoded: ScoreTable = ason::de_from_str(&encoded).expect("deserialize ScoreTable");
        assert_eq!(decoded, table);
    }

    #[test]
    fn set_task_score_rejects_out_of_range_and_resolves_unique_substring() {
        let mut cfg = repo_config();
        cfg.scoring.category_weights = vec![CategoryWeight {
            id: "everyday_communication".to_string(),
            display_name: "Everyday".to_string(),
            weight: 1.5,
        }];
        let mut table = ScoreTable {
            schema_version: 1,
            generated_at_unix_secs: 1,
            updated_at_unix_secs: 1,
            suite_id: "asmb-v2".to_string(),
            max_score_per_task: 5.0,
            category_weights: cfg.scoring.category_weights.clone(),
            models: vec![ModelScoreRecord {
                model_id: "empero-ai/Qwen3.8-4B-Q4_K_M".to_string(),
                report_file: "empero-ai__Qwen3.8-4B-Q4_K_M.ason".to_string(),
                load_succeeded: true,
                graded_tasks: 0,
                total_tasks: 1,
                weighted_total_score: 0.0,
                max_weighted_score: 0.0,
                weighted_average_score: 0.0,
                weighted_pct: 0.0,
                category_scores: vec![],
                tasks: vec![TaskScoreEntry {
                    task_id: "ec_01".to_string(),
                    category_id: "everyday_communication".to_string(),
                    status: TaskRunStatus::Completed,
                    pre_checks_passed: 2,
                    pre_checks_total: 3,
                    pre_check_summary: "2/3 passed".to_string(),
                    suggested_score: 3.5,
                    score: None,
                    grade_source: GradeSource::Ungraded,
                    notes: String::new(),
                }],
            }],
        };

        assert!(matches!(
            set_task_score(
                &mut table,
                "Qwen3.8-4B",
                "ec_01",
                5.5,
                GradeSource::Manual,
                None,
                &cfg
            ),
            Err(ScoringError::Validation(_))
        ));

        let matched = set_task_score(
            &mut table,
            "Qwen3.8-4B",
            "ec_01",
            4.5,
            GradeSource::Manual,
            Some("Good itemized breakdown".to_string()),
            &cfg,
        )
        .expect("set valid score");
        assert_eq!(matched, "empero-ai/Qwen3.8-4B-Q4_K_M");
        assert_eq!(table.models[0].tasks[0].score, Some(4.5));
        assert_eq!(table.models[0].tasks[0].grade_source, GradeSource::Manual);
        assert!((table.models[0].weighted_average_score - 4.5).abs() < 1e-9);
    }
}
