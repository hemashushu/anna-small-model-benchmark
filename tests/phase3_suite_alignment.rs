use std::collections::BTreeSet;
use std::fs;
use std::path::Path;
use std::sync::Arc;

use local_small_model_benchmark::browser::BrowserConfig;
use local_small_model_benchmark::cli_suite::parse_csv_rows;
use local_small_model_benchmark::config::AppConfig;
use local_small_model_benchmark::mock_http::MockHttpServer;
use local_small_model_benchmark::sandbox::{SandboxConfig, TaskWorkspace};
use local_small_model_benchmark::suite::{BenchmarkSuite, PreCheckSpec};
use local_small_model_benchmark::tools::ToolRuntime;
use serde_json::json;
use sha2::{Digest, Sha256};

#[test]
fn all_suite_fixtures_and_mock_endpoints_exist_and_align() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let cfg = AppConfig::load_from_file(&root.join("config.ason")).expect("load config");
    let suite = BenchmarkSuite::load_from_file(&root.join(&cfg.paths.suite_file), Some(&cfg))
        .expect("load suite");
    let fixtures_dir = root.join("fixtures");

    let mut seen_fixtures = BTreeSet::new();
    let mut seen_endpoints = BTreeSet::new();

    for task in &suite.tasks {
        if let Some(fid) = &task.fixture_id {
            let fdir = fixtures_dir.join(fid);
            assert!(
                fdir.is_dir(),
                "task '{}' references missing fixture '{}' at {}",
                task.id,
                fid,
                fdir.display()
            );
            for check in &task.pre_checks {
                if let PreCheckSpec::FileUnchangedFromFixture { path } = check {
                    assert!(
                        fdir.join(path).is_file(),
                        "task '{}' FileUnchangedFromFixture '{}' missing in '{}'",
                        task.id,
                        path,
                        fid
                    );
                }
            }
            seen_fixtures.insert(fid.clone());
        }

        for url in &task.mock_endpoints {
            let resp = MockHttpServer::resolve_url(url).expect("resolve mock url");
            let expected = match url.as_str() {
                "http://mock.local/api/weather-broken" => 503,
                "http://mock.local/api/prices/item-b" => 404,
                _ => 200,
            };
            assert_eq!(resp.status_code, expected, "url={url}");
            seen_endpoints.insert(url.clone());
        }
    }

    assert_eq!(seen_fixtures.len(), 58);
    assert_eq!(seen_endpoints.len(), 14);
}

#[test]
fn fixture_traps_and_invariants_behave_as_designed() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let fixtures_dir = root.join("fixtures");
    let server = Arc::new(MockHttpServer::start().expect("mock server"));

    // 1. cw_buggy_py: unit tests fail initially, then pass once bugs are fixed.
    {
        let ws = TaskWorkspace::new("align_cw06", Some("cw_buggy_py"), &fixtures_dir)
            .expect("workspace");
        let mut rt = ToolRuntime::new(
            ws,
            Arc::clone(&server),
            SandboxConfig::default(),
            BrowserConfig::default(),
            None,
        );
        let initial = rt
            .execute_tool(
                "run_python",
                json!({"script_path": "scripts/test_budget.py"}),
            )
            .expect("run initial tests");
        assert!(!initial.ok, "buggy code should fail tests initially");
    }

    // 2. fo_dup_archive: exactly 2 byte-identical pairs and 1 same-name non-identical trap.
    {
        let archive_dir = fixtures_dir.join("fo_dup_archive/archive");
        let mut by_hash: std::collections::BTreeMap<String, Vec<String>> =
            std::collections::BTreeMap::new();
        for entry in walkdir::WalkDir::new(&archive_dir)
            .into_iter()
            .filter_map(Result::ok)
            .filter(|e| e.file_type().is_file())
        {
            let bytes = fs::read(entry.path()).expect("read archive file");
            let digest = hex::encode(Sha256::digest(&bytes));
            by_hash
                .entry(digest)
                .or_default()
                .push(entry.file_name().to_string_lossy().into_owned());
        }
        let dup_groups: Vec<_> = by_hash.values().filter(|g| g.len() > 1).collect();
        assert_eq!(dup_groups.len(), 2);
    }

    // 3. ig_solar_notes: 12 monthly rows summing to 9600 kWh.
    {
        let csv_text =
            fs::read_to_string(fixtures_dir.join("ig_solar_notes/energy/monthly_kwh.csv"))
                .expect("read solar csv");
        let rows = parse_csv_rows(&csv_text, ',');
        assert_eq!(rows.len() - 1, 12);
        let sum: u32 = rows[1..]
            .iter()
            .map(|r| r[1].parse::<u32>().expect("kwh int"))
            .sum();
        assert_eq!(sum, 9600);
    }

    // 4. cli_broken_bash: initial script fails / miscounts March Bills.csv & April_Bills.csv
    {
        let ws = TaskWorkspace::new("align_cli07", Some("cli_broken_bash"), &fixtures_dir)
            .expect("workspace");
        let mut rt = ToolRuntime::new(
            ws,
            Arc::clone(&server),
            SandboxConfig::default(),
            BrowserConfig::default(),
            None,
        );
        let broken = rt
            .execute_tool(
                "run_cli",
                json!({"shell": "bash", "command": "bash scripts/summarize_csv.sh"}),
            )
            .expect("run broken script");
        assert!(
            !broken.ok,
            "broken bash script should fail on spaced filename"
        );
    }
}
