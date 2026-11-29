use std::fs;
use std::path::{Path, PathBuf};

use local_small_model_benchmark::config::AppConfig;
use local_small_model_benchmark::export::{
    LeaderboardExport, build_leaderboard_export, write_leaderboard_json,
};
use local_small_model_benchmark::scoring::read_score_table_ason;
use local_small_model_benchmark::suite::BenchmarkSuite;

fn repo_path(rel: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join(rel)
}

#[test]
fn real_dataset_leaderboard_export_preserves_all_27_models_and_telemetry() {
    let cfg = AppConfig::load_from_file(&repo_path("config.ason")).expect("load config.ason");
    let suite =
        BenchmarkSuite::load_from_file(&repo_path("suite/benchmark_suite.ason"), Some(&cfg))
            .expect("load suite");
    let table =
        read_score_table_ason(&repo_path(&cfg.paths.scores_file)).expect("load scores.ason");
    let export = build_leaderboard_export(&cfg, &suite, &table, &repo_path(&cfg.paths.results_dir))
        .expect("build leaderboard export");

    assert_eq!(export.benchmark_name, "LocalDesk Bench");
    assert_eq!(export.total_tasks, 90);
    assert_eq!(export.categories.len(), 9);
    assert_eq!(export.models.len(), 27);
    assert_eq!(export.grading_summary.total_entries, 2430);
    assert_eq!(export.grading_summary.rubric_reviewed, 2430);

    assert_eq!(export.models[0].rank, 1);
    assert_eq!(
        export.models[0].model_id,
        "unsloth/gemma-4-26B-A4B-it-UD-Q2_K_XL"
    );
    assert!(export.models[0].speed_512.is_some());
    assert!(export.models[0].vram_peak_gib.is_some());
    assert!(export.models[0].context_recall.recall_8k.is_some());

    assert!(
        export
            .special_notes
            .iter()
            .any(|n| n.id == "vram_spillover_27b"),
        "expected 27B VRAM spillover note"
    );
    assert!(
        export
            .special_notes
            .iter()
            .any(|n| n.id == "newer_llama_cpp_engine"),
        "expected newer llama.cpp engine note for Inkling-2-Mini"
    );

    let tmp_json = std::env::temp_dir().join("lsmb_phase6_real_export_test.json");
    write_leaderboard_json(&export, &tmp_json).expect("write temp leaderboard.json");
    let parsed: LeaderboardExport =
        serde_json::from_str(&fs::read_to_string(&tmp_json).expect("read temp json"))
            .expect("round-trip JSON");
    assert_eq!(parsed.models.len(), 27);
    let _ = fs::remove_file(&tmp_json);
}
