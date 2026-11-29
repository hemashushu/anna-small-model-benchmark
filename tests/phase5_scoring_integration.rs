use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use local_small_model_benchmark::config::{AppConfig, RepoLayout};
use local_small_model_benchmark::llama_server::ModelLoadReport;
use local_small_model_benchmark::precheck::PreCheckResult;
use local_small_model_benchmark::runner::{
    ModelMetadataSnapshot, ModelRunReport, RUN_MANIFEST_FILENAME, RunManifest, RunManifestEntry,
    StabilitySummary, TaskRunResult, TaskRunStatus, model_report_filename,
};
use local_small_model_benchmark::scoring::{
    GradeSource, InitScoresOptions, init_score_table, read_score_table_ason, refresh_score_table,
    set_task_score, write_score_table_ason,
};
use local_small_model_benchmark::suite::BenchmarkSuite;

fn repo_path(rel: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join(rel)
}

fn synthetic_report_for_suite(
    model_id: &str,
    suite: &BenchmarkSuite,
    load_succeeded: bool,
    pass_all: bool,
) -> ModelRunReport {
    let tasks = if load_succeeded {
        suite
            .tasks
            .iter()
            .map(|t| {
                let total = t.pre_checks.len();
                let passed = if pass_all || t.category_id == "basic_coding_web" {
                    total
                } else {
                    0
                };
                let pre_checks = t
                    .pre_checks
                    .iter()
                    .enumerate()
                    .map(|(i, _)| PreCheckResult {
                        index: i,
                        check_label: format!("Check_{i}"),
                        passed: i < passed,
                        detail: "synthetic".to_string(),
                    })
                    .collect();
                TaskRunResult {
                    task_id: t.id.clone(),
                    category_id: t.category_id.clone(),
                    interaction_mode: t.interaction_mode,
                    status: TaskRunStatus::Completed,
                    error_detail: None,
                    first_turn_ttft_ms: Some(120.0),
                    total_duration_ms: 400.0,
                    total_prompt_tokens: 100,
                    total_completion_tokens: 50,
                    turn_count: 1,
                    malformed_tool_calls: 0,
                    turns: vec![],
                    tool_calls: vec![],
                    final_response: "ok".to_string(),
                    pre_checks,
                    pre_checks_passed: passed,
                    pre_checks_total: total,
                }
            })
            .collect()
    } else {
        vec![]
    };

    ModelRunReport {
        schema_version: 1,
        run_started_at_unix_secs: 1000,
        run_finished_at_unix_secs: 1010,
        completed: true,
        suite_id: suite.suite_id.clone(),
        model: ModelMetadataSnapshot {
            id: model_id.to_string(),
            source_name: RepoLayout::TwoLevel.as_label(),
            publisher: "test".to_string(),
            repo: "repo".to_string(),
            model_stem: model_id.to_string(),
            normalized_model_name: model_id.to_string(),
            quantization: "Q4_K_M".to_string(),
            total_size_bytes: 1_000_000,
            exact_param_count: 4_000_000_000,
            architecture: Some("qwen35".to_string()),
            declared_context_length: Some(131_072),
            block_count: Some(32),
            expert_count: None,
            expert_used_count: None,
            primary_path: PathBuf::from("/tmp/m.gguf"),
            part_paths: vec![PathBuf::from("/tmp/m.gguf")],
            associated_mmproj: vec![],
            chat_template_mentions_tools: true,
            chat_template_mentions_thinking: true,
        },
        load: ModelLoadReport {
            succeeded: load_succeeded,
            load_time_ms: load_succeeded.then_some(500.0),
            ctx_loaded: load_succeeded.then_some(131_072),
            offload_mode: None,
            gpu_layers_loaded: load_succeeded.then_some(999),
            kv_cache_type_k: "q8_0".to_string(),
            kv_cache_type_v: "q8_0".to_string(),
            flash_attn: true,
            attempts: vec![],
            error: (!load_succeeded).then_some("OOM".to_string()),
        },
        runtime: None,
        micro_benchmark: None,
        context_probes: vec![],
        context_recall_summary: BTreeMap::new(),
        tasks,
        stability: StabilitySummary {
            tasks_attempted: if load_succeeded { suite.tasks.len() } else { 0 },
            tasks_completed: if load_succeeded { suite.tasks.len() } else { 0 },
            ..StabilitySummary::default()
        },
    }
}

trait LayoutLabel {
    fn as_label(&self) -> String;
}
impl LayoutLabel for RepoLayout {
    fn as_label(&self) -> String {
        "lmstudio".to_string()
    }
}

#[test]
fn init_manual_override_merge_and_weight_refresh_work_end_to_end() {
    let mut cfg = AppConfig::load_from_file(&repo_path("config.ason")).expect("load config");
    let suite =
        BenchmarkSuite::load_from_file(&repo_path("suite/benchmark_suite.ason"), Some(&cfg))
            .expect("load suite");

    let base = std::env::temp_dir().join("lsmb_phase5_integration");
    let _ = fs::remove_dir_all(&base);
    let results_dir = base.join("runs");
    fs::create_dir_all(&results_dir).expect("mkdir runs");

    let reports = [
        synthetic_report_for_suite("test/strong-4b", &suite, true, true),
        synthetic_report_for_suite("test/coder-4b", &suite, true, false),
        synthetic_report_for_suite("test/failed-load", &suite, false, false),
    ];

    let mut manifest_entries = Vec::new();
    for r in &reports {
        let fname = model_report_filename(&r.model.id);
        let text = ason::ser_to_string(r).expect("ser report");
        fs::write(results_dir.join(&fname), text).expect("write report");
        manifest_entries.push(RunManifestEntry {
            model_id: r.model.id.clone(),
            report_file: fname,
            completed: true,
            load_succeeded: r.load.succeeded,
            tasks_completed: r.stability.tasks_completed,
            tasks_attempted: r.stability.tasks_attempted,
        });
    }
    let manifest = RunManifest {
        schema_version: 1,
        updated_at_unix_secs: 1010,
        suite_id: suite.suite_id.clone(),
        models: manifest_entries,
    };
    fs::write(
        results_dir.join(RUN_MANIFEST_FILENAME),
        ason::ser_to_string(&manifest).expect("ser manifest"),
    )
    .expect("write manifest");

    // 1. Unseeded init leaves scores None (Ungraded)
    let unseeded = init_score_table(
        &cfg,
        &suite,
        &results_dir,
        None,
        &InitScoresOptions {
            seed_from_prechecks: false,
            overwrite_baseline: false,
        },
    )
    .expect("unseeded init");
    assert_eq!(unseeded.models.len(), 3);
    assert_eq!(unseeded.models[0].graded_tasks, 0);
    assert_eq!(unseeded.models[0].total_tasks, 90);

    // 2. Seeded init computes weighted scores across all 9 categories
    let mut seeded = init_score_table(
        &cfg,
        &suite,
        &results_dir,
        None,
        &InitScoresOptions {
            seed_from_prechecks: true,
            overwrite_baseline: false,
        },
    )
    .expect("seeded init");
    assert_eq!(seeded.models[0].model_id, "test/strong-4b");
    assert_eq!(seeded.models[0].graded_tasks, 90);
    assert!((seeded.models[0].weighted_pct - 100.0).abs() < 1e-9);
    assert_eq!(seeded.models[2].model_id, "test/failed-load");
    assert!((seeded.models[2].weighted_total_score - 0.0).abs() < 1e-9);

    // 3. Assign manual grade on coder-4b and confirm re-running init_score_table preserves it
    let first_ec_task = suite.tasks[0].id.clone();
    set_task_score(
        &mut seeded,
        "coder-4b",
        &first_ec_task,
        4.0,
        GradeSource::Manual,
        Some("Verified manually".to_string()),
        &cfg,
    )
    .expect("set manual score");

    let scores_path = base.join("scores.ason");
    write_score_table_ason(&seeded, &scores_path).expect("write scores.ason");
    let reloaded = read_score_table_ason(&scores_path).expect("read scores.ason");

    let merged = init_score_table(
        &cfg,
        &suite,
        &results_dir,
        Some(&reloaded),
        &InitScoresOptions {
            seed_from_prechecks: true,
            overwrite_baseline: true,
        },
    )
    .expect("merge init");
    let coder = merged
        .models
        .iter()
        .find(|m| m.model_id == "test/coder-4b")
        .expect("coder present");
    let manual_entry = coder
        .tasks
        .iter()
        .find(|t| t.task_id == first_ec_task)
        .expect("task present");
    assert_eq!(manual_entry.score, Some(4.0));
    assert_eq!(manual_entry.grade_source, GradeSource::Manual);
    assert_eq!(manual_entry.notes, "Verified manually");
    let prev_total = coder.weighted_total_score;

    // 4. Refresh with modified weights updates weighted totals cleanly
    let mut refreshed = merged;
    cfg.scoring
        .category_weights
        .iter_mut()
        .find(|c| c.id == "basic_coding_web")
        .expect("coding weight")
        .weight = 10.0;
    refresh_score_table(&mut refreshed, &cfg, Some(&suite)).expect("refresh");
    let coder_after = refreshed
        .models
        .iter()
        .find(|m| m.model_id == "test/coder-4b")
        .expect("coder after");
    assert!(coder_after.weighted_total_score > prev_total);

    let _ = fs::remove_dir_all(&base);
}
