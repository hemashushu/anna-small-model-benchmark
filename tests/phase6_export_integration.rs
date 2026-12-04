use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use local_desk_bench::config::{
    AppConfig, ExcludedModelsConfig, VramSkippedModelRecord, VramSkippedModelsFile,
};
use local_desk_bench::discovery::ModelCapabilities;
use local_desk_bench::export::{
    LeaderboardExport, build_leaderboard_export, write_leaderboard_json,
};
use local_desk_bench::llama_server::{ModelLoadReport, OffloadMode};
use local_desk_bench::precheck::PreCheckResult;
use local_desk_bench::runner::{
    MicroBenchEntry, MicroBenchmarkReport, ModelMetadataSnapshot, ModelRunReport,
    RUN_MANIFEST_FILENAME, RunManifest, RunManifestEntry, RuntimeTelemetryReport,
    SpeculativeBenchmarkReport, SpeculativeMode, StabilitySummary, TaskRunResult, TaskRunStatus,
    model_report_filename,
};
use local_desk_bench::scoring::{InitScoresOptions, init_score_table};
use local_desk_bench::suite::BenchmarkSuite;
use local_desk_bench::telemetry::{
    EffectiveSamplingParams, MemorySnapshot, MemoryTelemetry, ReasoningConfigResolution,
};
use local_desk_bench::tool_protocol::{ToolCallingMode, ToolCallingSupport};

fn repo_path(rel: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join(rel)
}

fn synthetic_v2_report(
    model_id: &str,
    suite: &BenchmarkSuite,
    pass_all: bool,
    with_v2_features: bool,
) -> ModelRunReport {
    let tasks = suite
        .tasks
        .iter()
        .map(|t| {
            let total = t.pre_checks.len();
            let passed = if pass_all || t.category_id == "basic_communication" {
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
                total_duration_ms: 900.0,
                total_prompt_tokens: 150,
                total_completion_tokens: 60,
                turn_count: 1,
                malformed_tool_calls: 0,
                turns: Vec::new(),
                tool_calls: Vec::new(),
                final_response: format!("Synthetic output for {}", t.id),
                pre_checks,
                pre_checks_passed: passed,
                pre_checks_total: total,
            }
        })
        .collect();

    let gib = 1024 * 1024 * 1024;
    let stem = model_id
        .split('/')
        .next_back()
        .unwrap_or(model_id)
        .to_string();
    ModelRunReport {
        schema_version: 1,
        run_started_at_unix_secs: 1_764_800_000,
        run_finished_at_unix_secs: 1_764_800_000,
        completed: true,
        suite_id: suite.suite_id.clone(),
        model: ModelMetadataSnapshot {
            id: model_id.to_string(),
            source_name: "lmstudio".to_string(),
            publisher: "test".to_string(),
            repo: format!("{stem}-GGUF"),
            model_stem: stem.clone(),
            normalized_model_name: stem.to_lowercase(),
            quantization: "Q4_K_M".to_string(),
            total_size_bytes: 5 * gib,
            exact_param_count: 9_000_000_000,
            architecture: Some("qwen35".to_string()),
            declared_context_length: Some(131_072),
            block_count: Some(32),
            expert_count: None,
            expert_used_count: None,
            primary_path: PathBuf::from(format!("/tmp/{stem}.gguf")),
            part_paths: vec![PathBuf::from(format!("/tmp/{stem}.gguf"))],
            associated_mmproj: if with_v2_features {
                vec![PathBuf::from(format!("/tmp/mmproj-{stem}.gguf"))]
            } else {
                Vec::new()
            },
            associated_draft_models: Vec::new(),
            capabilities: ModelCapabilities {
                has_vision: with_v2_features,
                has_audio: false,
                other_modalities: Vec::new(),
                has_mmproj_files: with_v2_features,
                supports_native_mtp: with_v2_features,
                has_draft_model: false,
                supports_reasoning: with_v2_features,
                supports_reasoning_effort: with_v2_features,
                default_reasoning_effort: with_v2_features.then(|| "high".to_string()),
                reasoning_effort_levels: if with_v2_features {
                    vec!["low".into(), "medium".into(), "high".into()]
                } else {
                    Vec::new()
                },
                supports_tool_calling: true,
            },
            chat_template_mentions_tools: true,
            chat_template_mentions_thinking: with_v2_features,
        },
        load: ModelLoadReport {
            succeeded: true,
            load_time_ms: Some(4200.0),
            ctx_loaded: Some(if with_v2_features { 16384 } else { 32768 }),
            offload_mode: Some(OffloadMode::FullGpu),
            gpu_layers_loaded: Some(999),
            kv_cache_type_k: "f16".to_string(),
            kv_cache_type_v: "f16".to_string(),
            flash_attn: true,
            vram_budget_bytes: Some(15 * gib),
            vram_total_bytes: Some(16 * gib),
            estimated_vram_bytes: Some(10 * gib),
            ctx_downgraded: with_v2_features,
            kv_cache_downgraded: false,
            vram_skipped: false,
            preflight_rejected_steps: Vec::new(),
            attempts: Vec::new(),
            error: None,
        },
        runtime: Some(RuntimeTelemetryReport {
            llama_server_version: Some("version: 9001 (v2test)".to_string()),
            effective_sampling: EffectiveSamplingParams::default(),
            thinking_enabled: with_v2_features,
            reasoning: if with_v2_features {
                ReasoningConfigResolution {
                    effort_supported: true,
                    effort_default: Some("high".to_string()),
                    effort_levels: vec!["low".into(), "medium".into(), "high".into()],
                    effort_rejected: Vec::new(),
                    effort_requested: Some("medium".to_string()),
                    effort_applied: Some("medium".to_string()),
                    effort_note: "applied 'medium'".to_string(),
                    reasoning_budget_tokens: Some(6144),
                    reasoning_budget_message: Some("Budget reached.".to_string()),
                }
            } else {
                ReasoningConfigResolution::default()
            },
            tool_calling: ToolCallingSupport {
                mode: ToolCallingMode::Native,
                probe_succeeded: true,
                probe_detail: "ok".to_string(),
                template_mentions_tools: true,
            },
            memory: MemoryTelemetry {
                pre_load: MemorySnapshot::default(),
                idle_loaded: MemorySnapshot {
                    vram_used_bytes: Some(8 * gib),
                    vram_total_bytes: Some(16 * gib),
                    system_ram_used_bytes: Some(10 * gib),
                    system_ram_total_bytes: Some(32 * gib),
                    server_rss_bytes: Some(gib),
                },
                peak: MemorySnapshot {
                    vram_used_bytes: Some(10 * gib),
                    vram_total_bytes: Some(16 * gib),
                    system_ram_used_bytes: Some(11 * gib),
                    system_ram_total_bytes: Some(32 * gib),
                    server_rss_bytes: Some(gib),
                },
                samples_collected: 5,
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
                    prefill_tok_per_sec_mean: Some(950.0),
                    decode_tok_per_sec_mean: Some(58.4),
                    ttft_ms_mean: Some(520.0),
                    runs: Vec::new(),
                },
                MicroBenchEntry {
                    prompt_tokens_target: 4096,
                    decode_tokens_target: 256,
                    skipped_reason: None,
                    prefill_tok_per_sec_mean: Some(880.0),
                    decode_tok_per_sec_mean: Some(47.2),
                    ttft_ms_mean: Some(4650.0),
                    runs: Vec::new(),
                },
            ],
        }),
        speculative_benchmark: if with_v2_features {
            Some(SpeculativeBenchmarkReport {
                mode: SpeculativeMode::NativeMtp,
                draft_model_path: None,
                ctx_loaded_speculative: Some(16384),
                baseline_decode_tok_per_sec: Some(58.4),
                decode_tok_per_sec_speculative: Some(91.5),
                speedup_x: Some(1.566),
                draft_accept_rate: Some(0.74),
                vram_delta_bytes: Some(150 * 1024 * 1024),
                skipped_reason: None,
                micro_benchmark: None,
            })
        } else {
            None
        },
        context_probes: Vec::new(),
        context_recall_summary: BTreeMap::from([(8192, 1.0), (16384, 0.95)]),
        tasks,
        stability: StabilitySummary {
            tasks_attempted: suite.tasks.len(),
            tasks_completed: suite.tasks.len(),
            ..StabilitySummary::default()
        },
    }
}

#[test]
fn synthetic_v2_leaderboard_export_preserves_18_categories_3_tiers_capabilities_and_exclusions() {
    let mut cfg = AppConfig::load_from_file(&repo_path("config.ason")).expect("load config.ason");
    let suite =
        BenchmarkSuite::load_from_file(&repo_path("suite/benchmark_suite.ason"), Some(&cfg))
            .expect("load ldb-v2 suite");

    let base = std::env::temp_dir().join("ldb_phase6_v2_export_test");
    let _ = fs::remove_dir_all(&base);
    let results_dir = base.join("runs");
    fs::create_dir_all(&results_dir).expect("mkdir runs");

    let reports = [
        synthetic_v2_report("test/vision-mtp-9b", &suite, true, true),
        synthetic_v2_report("test/text-9b", &suite, false, false),
        synthetic_v2_report("test/vram-skipped-32b", &suite, false, false),
    ];

    let mut manifest_entries = Vec::new();
    for r in &reports {
        let fname = model_report_filename(&r.model.id);
        fs::write(
            results_dir.join(&fname),
            ason::ser_to_string(r).expect("serialize report"),
        )
        .expect("write report");
        manifest_entries.push(RunManifestEntry {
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
        updated_at_unix_secs: 1_764_800_000,
        suite_id: suite.suite_id.clone(),
        models: manifest_entries,
    };
    fs::write(
        results_dir.join(RUN_MANIFEST_FILENAME),
        ason::ser_to_string(&manifest).expect("serialize manifest"),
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
    .expect("write excluded.ason");
    VramSkippedModelsFile {
        schema_version: 1,
        updated_at_unix_secs: 1_764_800_000,
        skipped_models: vec![VramSkippedModelRecord {
            model_id: "test/vram-skipped-32b".to_string(),
            quantization: "Q4_K_M".to_string(),
            total_size_bytes: 20 * 1024 * 1024 * 1024,
            vram_total_bytes: Some(16 * 1024 * 1024 * 1024),
            vram_budget_bytes: 15 * 1024 * 1024 * 1024,
            min_estimated_vram_bytes: Some(21 * 1024 * 1024 * 1024),
            reason: "Exceeds 15 GiB VRAM cap".to_string(),
            attempted_steps: vec!["8K/q8_0: 21.0 GiB > 15.0 GiB".to_string()],
            recorded_at_unix_secs: 1_764_800_000,
        }],
    }
    .save_atomic(&vram_skipped_file)
    .expect("save vram_skipped_models.ason");

    cfg.paths.excluded_models_file = excluded_file.to_string_lossy().into_owned();
    cfg.paths.vram_skipped_models_file = vram_skipped_file.to_string_lossy().into_owned();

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
    .expect("init score table");

    let export = build_leaderboard_export(&cfg, &suite, &table, &results_dir)
        .expect("build v2 leaderboard export");

    assert_eq!(export.schema_version, 2);
    assert_eq!(export.suite_id, "ldb-v2");
    assert_eq!(export.total_tasks, 180);
    assert_eq!(export.categories.len(), 18);
    assert_eq!(
        export.models.len(),
        2,
        "VRAM-skipped model must be excluded"
    );
    assert_eq!(export.host_profile.vram_skipped_count, 1);
    assert!(export.host_profile.text_only_evaluation);
    assert_eq!(export.host_profile.max_context_cap, 32_768);
    assert_eq!(export.host_profile.kv_cache_fallback_type_k, "q8_0");

    let top = &export.models[0];
    assert_eq!(top.rank, 1);
    assert_eq!(top.model_id, "test/vision-mtp-9b");
    assert!(top.capabilities.has_vision);
    assert!(top.capabilities.supports_native_mtp);
    assert!(top.ctx_downgraded);
    assert_eq!(top.group_scores.len(), 3);
    assert!(top.group_scores.contains_key("basic"));
    assert!(top.group_scores.contains_key("general_knowledge"));
    assert!(top.group_scores.contains_key("professional"));
    assert!(top.speculative_benchmark.is_some());
    assert_eq!(top.reasoning_effort_supported, Some(true));
    assert_eq!(top.reasoning_effort_default.as_deref(), Some("high"));
    assert_eq!(top.reasoning_effort_applied.as_deref(), Some("medium"));
    assert_eq!(top.reasoning_effort_levels, vec!["low", "medium", "high"]);
    assert_eq!(top.reasoning_budget_tokens, Some(6144));

    let out_json = base.join("leaderboard.json");
    write_leaderboard_json(&export, &out_json).expect("write leaderboard.json");
    let parsed: LeaderboardExport =
        serde_json::from_str(&fs::read_to_string(&out_json).expect("read json"))
            .expect("round-trip JSON");
    assert_eq!(parsed.models.len(), 2);
    assert_eq!(parsed.categories.len(), 18);

    let _ = fs::remove_dir_all(&base);
}
