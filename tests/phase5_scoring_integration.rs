use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use local_desk_bench::config::{AppConfig, RepoLayout};
use local_desk_bench::discovery::ModelCapabilities;
use local_desk_bench::grading::{
    ApplyGradesOptions, ExportGradingPacketsOptions, apply_grade_items, compute_grading_status,
    export_grading_packets, read_blind_mapping_ason, read_grade_batch_files,
    read_grading_index_ason, read_grading_packet_ason,
};
use local_desk_bench::llama_server::ModelLoadReport;
use local_desk_bench::precheck::PreCheckResult;
use local_desk_bench::runner::{
    ModelMetadataSnapshot, ModelRunReport, RUN_MANIFEST_FILENAME, RunManifest, RunManifestEntry,
    StabilitySummary, TaskRunResult, TaskRunStatus, TurnRecord, model_report_filename,
};
use local_desk_bench::scoring::{
    GradeSource, InitScoresOptions, init_score_table, read_score_table_ason, refresh_score_table,
    set_task_score, write_score_table_ason,
};
use local_desk_bench::suite::{BenchmarkSuite, InteractionMode};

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
                let passed = if pass_all || t.category_id == "shell_python_coding" {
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
                let turns = if t.interaction_mode == InteractionMode::ScriptedMultiTurn {
                    vec![
                        TurnRecord {
                            turn_index: 0,
                            scripted_user_turn: 0,
                            user_prompt_sent: Some(t.user_prompt.clone()),
                            ttft_ms: Some(80.0),
                            duration_ms: 150.0,
                            prompt_tokens: Some(40),
                            completion_tokens: Some(20),
                            reasoning_content: String::new(),
                            visible_content: format!("Turn 0 confirmation request for {}", t.id),
                            raw_tool_calls: vec![],
                            finish_reason: Some("stop".to_string()),
                            interrupted: None,
                            malformed_tool_calls: 0,
                        },
                        TurnRecord {
                            turn_index: 1,
                            scripted_user_turn: 1,
                            user_prompt_sent: t.follow_up_prompts.first().cloned(),
                            ttft_ms: Some(90.0),
                            duration_ms: 250.0,
                            prompt_tokens: Some(60),
                            completion_tokens: Some(30),
                            reasoning_content: String::new(),
                            visible_content: format!("Turn 1 final execution for {}", t.id),
                            raw_tool_calls: vec![],
                            finish_reason: Some("stop".to_string()),
                            interrupted: None,
                            malformed_tool_calls: 0,
                        },
                    ]
                } else {
                    vec![]
                };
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
                    turn_count: turns.len().max(1),
                    malformed_tool_calls: 0,
                    turns,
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
            associated_draft_models: vec![],
            capabilities: ModelCapabilities::default(),
            chat_template_mentions_tools: true,
            chat_template_mentions_thinking: true,
        },
        load: ModelLoadReport {
            succeeded: load_succeeded,
            load_time_ms: load_succeeded.then_some(500.0),
            ctx_loaded: load_succeeded.then_some(32_768),
            offload_mode: None,
            gpu_layers_loaded: load_succeeded.then_some(999),
            kv_cache_type_k: "f16".to_string(),
            kv_cache_type_v: "f16".to_string(),
            flash_attn: true,
            vram_budget_bytes: None,
            vram_total_bytes: None,
            estimated_vram_bytes: None,
            ctx_downgraded: false,
            kv_cache_downgraded: false,
            vram_skipped: false,
            preflight_rejected_steps: vec![],
            attempts: vec![],
            error: (!load_succeeded).then_some("OOM".to_string()),
        },
        runtime: None,
        micro_benchmark: None,
        speculative_benchmark: None,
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

    let base = std::env::temp_dir().join("ldb_phase5_integration");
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
    assert_eq!(unseeded.models[0].total_tasks, 180);

    // 2. Seeded init computes weighted scores across all 18 categories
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
    assert_eq!(seeded.models[0].graded_tasks, 180);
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
        .find(|c| c.id == "shell_python_coding")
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

#[test]
fn blind_grading_packet_export_unblinding_and_resume_work_end_to_end() {
    let cfg = AppConfig::load_from_file(&repo_path("config.ason")).expect("load config");
    let suite =
        BenchmarkSuite::load_from_file(&repo_path("suite/benchmark_suite.ason"), Some(&cfg))
            .expect("load suite");

    let base = std::env::temp_dir().join("ldb_phase5_blind_grading_integration");
    let _ = fs::remove_dir_all(&base);
    let results_dir = base.join("runs");
    let packets_dir = base.join("grading_packets");
    let batches_dir = base.join("grading_batches");
    fs::create_dir_all(&results_dir).expect("mkdir runs");
    fs::create_dir_all(&batches_dir).expect("mkdir batches");

    let reports = [
        synthetic_report_for_suite("test/strong-4b", &suite, true, true),
        synthetic_report_for_suite("test/coder-4b", &suite, true, false),
        synthetic_report_for_suite("test/failed-load", &suite, false, false),
    ];

    let mut manifest_entries = Vec::new();
    for r in &reports {
        let fname = model_report_filename(&r.model.id);
        fs::write(
            results_dir.join(&fname),
            ason::ser_to_string(r).expect("ser report"),
        )
        .expect("write report");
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

    let mut table = init_score_table(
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

    // Pick 1 single-turn task and 1 ScriptedMultiTurn task for focused verification.
    let text_task_id = "bc_02_explicit_appointment_summary";
    let mt_task = suite
        .tasks
        .iter()
        .find(|t| t.interaction_mode == InteractionMode::ScriptedMultiTurn)
        .expect("scripted multi-turn task in suite");

    let export_opts = ExportGradingPacketsOptions {
        blind: true,
        include_reviewed: false,
        category_filters: Vec::new(),
        task_filters: vec![text_task_id.to_string(), mt_task.id.clone()],
        excluded_model_ids: std::collections::HashSet::new(),
        output_dir: packets_dir.clone(),
    };
    let report = export_grading_packets(&suite, &results_dir, Some(&table), &export_opts)
        .expect("export packets");
    assert_eq!(report.index.total_tasks_exported, 2);
    assert_eq!(report.index.total_candidates_exported, 6);
    assert!(report.index.blind);

    let index_text = fs::read_to_string(&report.index_path).expect("read index text");
    for leaked in ["strong-4b", "coder-4b", "failed-load"] {
        assert!(
            !index_text.contains(leaked),
            "index.ason leaked model '{leaked}'"
        );
    }
    let _parsed_index = read_grading_index_ason(&report.index_path).expect("parse index");

    let text_packet_path = packets_dir.join(format!("{text_task_id}.ason"));
    let text_packet_raw = fs::read_to_string(&text_packet_path).expect("read packet text");
    for leaked in ["strong-4b", "coder-4b", "failed-load"] {
        assert!(
            !text_packet_raw.contains(leaked),
            "packet leaked model '{leaked}'"
        );
    }

    let mt_packet =
        read_grading_packet_ason(&packets_dir.join(format!("{}.ason", mt_task.id))).expect("mt");
    assert_eq!(mt_packet.candidates.len(), 3);
    let active_cand = mt_packet
        .candidates
        .iter()
        .find(|c| c.status == TaskRunStatus::Completed)
        .expect("completed candidate");
    assert_eq!(active_cand.scripted_turn_responses.len(), 2);
    assert!(
        active_cand.scripted_turn_responses[0]
            .visible_response
            .contains("Turn 0 confirmation")
    );
    assert!(
        active_cand.scripted_turn_responses[1]
            .visible_response
            .contains("Turn 1 final execution")
    );

    // Grade all 3 candidates for `text_task_id` cleanly using ASON integer + decimal scores.
    let mapping = read_blind_mapping_ason(&report.mapping_path).expect("read mapping");
    let text_packet = read_grading_packet_ason(&text_packet_path).expect("read text packet");
    assert_eq!(text_packet.candidates.len(), 3);

    // Assign distinct scores by real identity via mapping lookup to verify exact un-blinding.
    let mut grade_rows = String::new();
    for cand in &text_packet.candidates {
        let real_model = mapping
            .entries
            .iter()
            .find(|e| e.task_id == text_task_id && e.candidate_id == cand.candidate_id)
            .expect("mapping entry")
            .model_id
            .as_str();
        let (sc_lit, note) = match real_model {
            "test/strong-4b" => ("5", "Flawless plan"),
            "test/coder-4b" => ("3.5", "Minor omission"),
            "test/failed-load" => ("0", "Failed to load"),
            other => panic!("unexpected model {other}"),
        };
        grade_rows.push_str(&format!(
            "        {{ task_id: \"{text_task_id}\" candidate_id: \"{}\" score: {sc_lit} notes: \"{note}\" }}\n",
            cand.candidate_id
        ));
    }
    let batch_path = batches_dir.join("batch_01.ason");
    fs::write(
        &batch_path,
        format!("{{\n    grades: [\n{grade_rows}    ]\n}}"),
    )
    .expect("write batch");

    let items = read_grade_batch_files(std::slice::from_ref(&batches_dir)).expect("read batch dir");
    let summary = apply_grade_items(
        &mut table,
        &items,
        Some(&mapping),
        &cfg,
        Some(&suite),
        &ApplyGradesOptions::default(),
    )
    .expect("apply grades");
    assert_eq!(summary.applied, 3);
    assert_eq!(summary.skipped_manual, 0);
    assert_eq!(summary.status.rubric_reviewed, 3);
    assert_eq!(summary.status.completed_tasks, 1);

    let coder_row = table
        .models
        .iter()
        .find(|m| m.model_id == "test/coder-4b")
        .expect("coder")
        .tasks
        .iter()
        .find(|t| t.task_id == text_task_id)
        .expect("task");
    assert_eq!(coder_row.score, Some(3.5));
    assert_eq!(coder_row.grade_source, GradeSource::RubricReviewed);
    assert_eq!(coder_row.notes, "Minor omission");

    // Re-exporting skips the now-completed `text_task_id`, deletes its packet, and preserves mt_task cand IDs.
    let reexport = export_grading_packets(&suite, &results_dir, Some(&table), &export_opts)
        .expect("re-export");
    assert_eq!(reexport.index.total_tasks_exported, 1);
    assert_eq!(reexport.index.tasks[0].task_id, mt_task.id);
    assert!(!text_packet_path.exists());

    let mt_mapping_before: Vec<(&str, &str)> = mapping
        .entries
        .iter()
        .filter(|e| e.task_id == mt_task.id)
        .map(|e| (e.candidate_id.as_str(), e.model_id.as_str()))
        .collect();
    let remapping = read_blind_mapping_ason(&reexport.mapping_path).expect("read remapping");
    let mt_mapping_after: Vec<(&str, &str)> = remapping
        .entries
        .iter()
        .filter(|e| e.task_id == mt_task.id)
        .map(|e| (e.candidate_id.as_str(), e.model_id.as_str()))
        .collect();
    assert_eq!(mt_mapping_before, mt_mapping_after);

    let status_check = compute_grading_status(&table);
    assert_eq!(status_check.rubric_reviewed, 3);
    assert_eq!(status_check.pending_tasks.len(), 179);

    let _ = fs::remove_dir_all(&base);
}

#[test]
fn vram_skipped_models_are_excluded_from_scores_and_packets() {
    use local_desk_bench::config::{
        ExcludedModelsConfig, VramSkippedModelRecord, VramSkippedModelsFile,
        load_all_excluded_model_ids,
    };

    let mut cfg = AppConfig::load_from_file(&repo_path("config.ason")).expect("load config");
    let suite =
        BenchmarkSuite::load_from_file(&repo_path("suite/benchmark_suite.ason"), Some(&cfg))
            .expect("load suite");

    let base = std::env::temp_dir().join("ldb_phase5_vram_skip_exclusion");
    let _ = fs::remove_dir_all(&base);
    let results_dir = base.join("runs");
    let packets_dir = base.join("packets");
    fs::create_dir_all(&results_dir).expect("mkdir runs");

    let kept = synthetic_report_for_suite("test/kept-8b", &suite, true, true);
    let skipped = synthetic_report_for_suite("test/too-big-27b", &suite, true, false);
    let mut entries = Vec::new();
    for r in [&kept, &skipped] {
        let fname = model_report_filename(&r.model.id);
        fs::write(
            results_dir.join(&fname),
            ason::ser_to_string(r).expect("ser"),
        )
        .expect("write report");
        entries.push(RunManifestEntry {
            model_id: r.model.id.clone(),
            report_file: fname,
            completed: true,
            load_succeeded: true,
            tasks_completed: r.stability.tasks_completed,
            tasks_attempted: r.stability.tasks_attempted,
        });
    }
    let manifest = RunManifest {
        schema_version: 1,
        updated_at_unix_secs: 1020,
        suite_id: suite.suite_id.clone(),
        models: entries,
    };
    fs::write(
        results_dir.join(RUN_MANIFEST_FILENAME),
        ason::ser_to_string(&manifest).expect("ser manifest"),
    )
    .expect("write manifest");

    let excluded_file = base.join("excluded.ason");
    let vram_skipped_file = base.join("vram_skipped_models.ason");
    fs::write(
        &excluded_file,
        ason::ser_to_string(&ExcludedModelsConfig {
            excluded_model_ids: Vec::new(),
        })
        .expect("ser excluded"),
    )
    .expect("write empty excluded");
    let vram_reg = VramSkippedModelsFile {
        schema_version: 1,
        updated_at_unix_secs: 1020,
        skipped_models: vec![VramSkippedModelRecord {
            model_id: "test/too-big-27b".to_string(),
            quantization: "Q4_K_M".to_string(),
            total_size_bytes: 17_000_000_000,
            vram_total_bytes: Some(16_000_000_000),
            vram_budget_bytes: 15_000_000_000,
            min_estimated_vram_bytes: Some(18_500_000_000),
            reason: "Exceeds 15 GiB pure-GPU budget even at 8K/q8_0".to_string(),
            attempted_steps: vec!["8K/q8_0: 17.2 GiB > 15.0 GiB".to_string()],
            recorded_at_unix_secs: 1020,
        }],
    };
    vram_reg
        .save_atomic(&vram_skipped_file)
        .expect("write vram_skipped_models.ason");

    cfg.paths.excluded_models_file = excluded_file.to_string_lossy().into_owned();
    cfg.paths.vram_skipped_models_file = vram_skipped_file.to_string_lossy().into_owned();

    let all_excluded = load_all_excluded_model_ids(&cfg, None, None).expect("load excluded ids");
    assert!(all_excluded.contains("test/too-big-27b"));

    let table = init_score_table(
        &cfg,
        &suite,
        &results_dir,
        None,
        &InitScoresOptions {
            seed_from_prechecks: true,
            overwrite_baseline: false,
        },
    )
    .expect("init table");
    assert_eq!(table.models.len(), 1);
    assert_eq!(table.models[0].model_id, "test/kept-8b");

    let export = export_grading_packets(
        &suite,
        &results_dir,
        Some(&table),
        &ExportGradingPacketsOptions {
            blind: true,
            include_reviewed: false,
            category_filters: Vec::new(),
            task_filters: vec!["bc_02_explicit_appointment_summary".to_string()],
            excluded_model_ids: all_excluded,
            output_dir: packets_dir,
        },
    )
    .expect("export packets excluding vram-skipped");
    assert_eq!(export.index.total_candidates_exported, 1);

    let _ = fs::remove_dir_all(&base);
}
