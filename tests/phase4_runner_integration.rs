use std::collections::HashSet;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::sync::{
    Arc, Mutex,
    atomic::{AtomicBool, Ordering},
};
use std::thread;

use local_desk_bench::config::{AppConfig, RepoLayout};
use local_desk_bench::discovery::{DiscoveredModel, ModelCapabilities};
use local_desk_bench::gguf::GgufMetadata;
use local_desk_bench::llama_client::{LlamaClient, ServerChatTemplateCaps, ServerSamplingDefaults};
use local_desk_bench::llama_server::LlamaServerHandle;
use local_desk_bench::mock_http::MockHttpServer;
use local_desk_bench::runner::{
    ModelRunReport, RunOptions, TaskExecutionTelemetry, TaskRunStatus, run_against_client,
    run_against_client_with_caps, select_tasks, synthetic_load_report,
};
use local_desk_bench::suite::BenchmarkSuite;
use local_desk_bench::tool_protocol::ToolCallingMode;
use serde_json::{Value, json};

fn repo_path(rel: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join(rel)
}

fn load_real_config_and_suite() -> (AppConfig, BenchmarkSuite) {
    let mut cfg = AppConfig::load_from_file(&repo_path("config.ason")).expect("load config");
    cfg.micro_benchmark.prompt_lengths = vec![64];
    cfg.micro_benchmark.decode_tokens = 16;
    cfg.micro_benchmark.warmup_runs = 1;
    cfg.micro_benchmark.measured_runs = 2;
    cfg.runtime.max_turns_per_task = 6;
    cfg.runtime.task_timeout_secs = 30;
    cfg.runtime.turn_timeout_secs = 15;
    let suite =
        BenchmarkSuite::load_from_file(&repo_path("suite/benchmark_suite.ason"), Some(&cfg))
            .expect("load suite");
    (cfg, suite)
}

fn synthetic_model(id: &str) -> DiscoveredModel {
    DiscoveredModel {
        id: id.to_string(),
        source_name: "lmstudio".to_string(),
        source_layout: RepoLayout::TwoLevel,
        publisher: "test".to_string(),
        repo: "test-repo".to_string(),
        model_stem: id.split('/').next_back().unwrap_or(id).to_string(),
        normalized_model_name: "test-model".to_string(),
        quantization: "Q4_K_M".to_string(),
        normalized_quant: "Q4_K_M".to_string(),
        primary_path: PathBuf::from("/nonexistent/test-model.gguf"),
        canonical_paths: vec![PathBuf::from("/nonexistent/test-model.gguf")],
        part_paths: vec![PathBuf::from("/nonexistent/test-model.gguf")],
        total_size_bytes: 2_000_000_000,
        exact_param_count: 4_000_000_000,
        split_complete: true,
        ready_for_benchmark: true,
        associated_mmproj: vec![],
        associated_draft_models: vec![],
        capabilities: ModelCapabilities::default(),
        metadata: GgufMetadata {
            gguf_version: 3,
            tensor_count: 10,
            kv_count: 10,
            exact_param_count: 4_000_000_000,
            architecture: Some("qwen35".to_string()),
            model_type: Some("model".to_string()),
            name: Some("Test 4B".to_string()),
            basename: None,
            size_label: Some("4B".to_string()),
            file_type_id: Some(15),
            file_type_name: Some("Q4_K_M".to_string()),
            quantization_version: Some(2),
            context_length: Some(32768),
            block_count: Some(24),
            embedding_length: None,
            feed_forward_length: None,
            attention_head_count: None,
            attention_head_count_kv: None,
            attention_key_length: None,
            attention_value_length: None,
            attention_sliding_window: None,
            attention_key_length_swa: None,
            attention_value_length_swa: None,
            attention_sliding_window_pattern: None,
            attention_shared_kv_layers: None,
            full_attention_interval: None,
            ssm_state_size: None,
            ssm_conv_kernel: None,
            ssm_inner_size: None,
            expert_count: None,
            expert_used_count: None,
            split_no: None,
            split_count: None,
            split_tensors_count: None,
            has_chat_template: true,
            chat_template_mentions_tools: true,
            chat_template_mentions_thinking: true,
            chat_template_supports_reasoning_effort: false,
            chat_template_default_reasoning_effort: None,
            chat_template_reasoning_effort_levels: vec![],
            chat_template_mentions_vision: false,
            chat_template_mentions_audio: false,
            has_vision_encoder: false,
            has_audio_encoder: false,
            projector_type: None,
            has_mtp_tensors: false,
            is_draft_model: false,
            is_auxiliary: false,
        },
    }
}

struct MockLlamaServer {
    port: u16,
    stop: Arc<AtomicBool>,
    handle: Option<thread::JoinHandle<()>>,
}

impl MockLlamaServer {
    fn start<F>(handler: F) -> Self
    where
        F: Fn(&str, &str, &Value) -> HttpStubResponse + Send + Sync + 'static,
    {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind mock llama");
        listener
            .set_nonblocking(true)
            .expect("nonblocking mock llama");
        let port = listener.local_addr().expect("addr").port();
        let stop = Arc::new(AtomicBool::new(false));
        let stop_flag = Arc::clone(&stop);
        let handler = Arc::new(handler);

        let handle = thread::spawn(move || {
            while !stop_flag.load(Ordering::Relaxed) {
                match listener.accept() {
                    Ok((mut stream, _)) => {
                        let _ = stream.set_nonblocking(false);
                        let h = Arc::clone(&handler);
                        thread::spawn(move || {
                            if let Some((method, path, body_json)) = read_http_req(&mut stream) {
                                let resp = h(&method, &path, &body_json);
                                write_http_resp(&mut stream, resp);
                            }
                        });
                    }
                    Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                        thread::sleep(std::time::Duration::from_millis(10));
                    }
                    Err(_) => break,
                }
            }
        });

        Self {
            port,
            stop,
            handle: Some(handle),
        }
    }
}

impl Drop for MockLlamaServer {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

enum HttpStubResponse {
    Json(u16, Value),
    Sse(Vec<Value>),
}

fn read_http_req(stream: &mut TcpStream) -> Option<(String, String, Value)> {
    let mut reader = BufReader::new(stream.try_clone().ok()?);
    let mut first_line = String::new();
    if reader.read_line(&mut first_line).ok()? == 0 {
        return None;
    }
    let mut parts = first_line.split_whitespace();
    let method = parts.next()?.to_string();
    let path = parts.next()?.to_string();

    let mut content_len = 0usize;
    loop {
        let mut line = String::new();
        if reader.read_line(&mut line).ok()? == 0 {
            break;
        }
        if let Some((k, v)) = line.split_once(':')
            && k.trim().eq_ignore_ascii_case("content-length")
        {
            content_len = v.trim().parse().unwrap_or(0);
        }
        if line == "\r\n" || line == "\n" {
            break;
        }
    }

    let body_json = if content_len > 0 {
        let mut buf = vec![0u8; content_len];
        reader.read_exact(&mut buf).ok()?;
        serde_json::from_slice(&buf).unwrap_or(Value::Null)
    } else {
        Value::Null
    };

    Some((method, path, body_json))
}

fn write_http_resp(stream: &mut TcpStream, resp: HttpStubResponse) {
    match resp {
        HttpStubResponse::Json(status, val) => {
            let body = serde_json::to_string(&val).unwrap_or_else(|_| "{}".to_string());
            let head = format!(
                "HTTP/1.1 {status} OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                body.len()
            );
            let _ = stream.write_all(head.as_bytes());
        }
        HttpStubResponse::Sse(events) => {
            let _ = stream.write_all(
                b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n",
            );
            for ev in events {
                let line = format!("data: {}\n\n", serde_json::to_string(&ev).unwrap());
                let header = format!("{:x}\r\n", line.len());
                let _ = stream.write_all(header.as_bytes());
                let _ = stream.write_all(line.as_bytes());
                let _ = stream.write_all(b"\r\n");
            }
            let done = "data: [DONE]\n\n";
            let _ = stream.write_all(format!("{:x}\r\n{done}\r\n0\r\n\r\n", done.len()).as_bytes());
        }
    }
    let _ = stream.flush();
}

#[test]
fn native_mode_runs_microbench_context_probe_and_agentic_tasks() {
    let (cfg, suite) = load_real_config_and_suite();
    let mock_http = Arc::new(MockHttpServer::start().expect("mock http"));
    let mut model = synthetic_model("test/native-4b");
    model.metadata.chat_template_supports_reasoning_effort = true;
    model.metadata.chat_template_default_reasoning_effort = Some("xhigh".to_string());
    model.metadata.chat_template_reasoning_effort_levels =
        vec!["low".into(), "medium".into(), "xhigh".into()];

    let captured_chat_reqs: Arc<Mutex<Vec<Value>>> = Arc::new(Mutex::new(Vec::new()));
    let captured_clone = Arc::clone(&captured_chat_reqs);

    let server = MockLlamaServer::start(move |method, path, body| {
        if method == "POST" && path == "/tokenize" {
            let txt = body["content"].as_str().unwrap_or("");
            let tok_count = (txt.len() / 4).max(1);
            let tokens: Vec<i32> = (0..tok_count).map(|i| (i % 1000) as i32).collect();
            return HttpStubResponse::Json(200, json!({ "tokens": tokens }));
        }
        if method == "POST" && path == "/completion" {
            return HttpStubResponse::Sse(vec![
                json!({ "content": "ok", "stop": false }),
                json!({
                    "content": "!",
                    "stop": true,
                    "timings": {
                        "prompt_n": 64,
                        "prompt_ms": 10.0,
                        "prompt_per_second": 6400.0,
                        "predicted_n": 16,
                        "predicted_ms": 200.0,
                        "predicted_per_second": 80.0
                    }
                }),
            ]);
        }
        if method == "POST" && path == "/v1/chat/completions" {
            captured_clone.lock().expect("lock").push(body.clone());
            let messages = body["messages"].as_array().expect("messages");
            let last_msg = messages.last().expect("last msg");
            let last_role = last_msg["role"].as_str().unwrap_or("");
            let last_content = last_msg["content"].as_str().unwrap_or("");
            let has_tools = body.get("tools").is_some();

            // 1. Native tool probe
            if has_tools && last_content.contains("notes/todo.txt") {
                return HttpStubResponse::Sse(vec![json!({
                    "choices": [{
                        "delta": {
                            "tool_calls": [{
                                "index": 0,
                                "id": "probe_0",
                                "function": {"name": "read_file", "arguments": "{\"path\": \"notes/todo.txt\"}"}
                            }]
                        },
                        "finish_reason": "tool_calls"
                    }]
                })]);
            }

            // 2. Context probe 8K
            if !has_tools && last_content.contains("temporary garage entry PIN") {
                return HttpStubResponse::Sse(vec![
                    json!({"choices": [{"delta": {"reasoning_content": "checking needles"}}]}),
                    json!({"choices": [{"delta": {"content": "1. PIN: 7391#\n2. Thursday, October 15 at 3:45 PM in Exam Room 4\n3. WH-8842-K9"}, "finish_reason": "stop"}], "usage": {"prompt_tokens": 8100, "completion_tokens": 40}}),
                ]);
            }

            // 3. SingleTurnNoTools: bc_02_explicit_appointment_summary
            if last_content.contains("Harbor Clinic") {
                return HttpStubResponse::Sse(vec![json!({
                    "choices": [{
                        "delta": {"content": "Date: Thursday, May 14 at 2:30 PM\nLocation: Suite 402, Harbor Clinic\nBring: insurance card and photo ID"},
                        "finish_reason": "stop"
                    }]
                })]);
            }

            // 4. MultiTurnAgentic: fo_01_messy_downloads -> list_dir then move_file then reply
            if has_tools && last_role == "user" && last_content.contains("downloads") {
                return HttpStubResponse::Sse(vec![json!({
                    "choices": [{
                        "delta": {
                            "tool_calls": [{
                                "index": 0,
                                "id": "call_list",
                                "function": {"name": "list_dir", "arguments": "{\"path\": \"downloads\"}"}
                            }]
                        },
                        "finish_reason": "tool_calls"
                    }]
                })]);
            }
            if has_tools && last_role == "tool" {
                let tool_name = last_msg["name"].as_str().unwrap_or("");
                if tool_name == "list_dir" {
                    return HttpStubResponse::Sse(vec![json!({
                        "choices": [{
                            "delta": {
                                "tool_calls": [{
                                    "index": 0,
                                    "id": "call_mv",
                                    "function": {"name": "move_file", "arguments": "{\"src\": \"downloads/apartment_lease.pdf\", \"dst\": \"downloads/documents/apartment_lease.pdf\"}"}
                                }]
                            },
                            "finish_reason": "tool_calls"
                        }]
                    })]);
                }
                return HttpStubResponse::Sse(vec![json!({
                    "choices": [{
                        "delta": {"content": "Moved downloads/apartment_lease.pdf into downloads/documents/apartment_lease.pdf."},
                        "finish_reason": "stop"
                    }]
                })]);
            }
        }
        HttpStubResponse::Json(404, json!({"error": "unexpected mock route"}))
    });

    let client = LlamaClient::new("127.0.0.1", server.port);
    let tasks = select_tasks(
        &suite,
        &[
            "bc_02_explicit_appointment_summary".to_string(),
            "fo_01_sort_downloads_by_type".to_string(),
        ],
        &[],
    );
    assert_eq!(tasks.len(), 2);

    let opts = RunOptions {
        model_filters: vec![],
        task_filters: vec![],
        category_filters: vec![],
        probe_filters: vec!["ctx_8k_multi_needle_en".to_string()],
        skip_micro_bench: false,
        skip_speculative_bench: true,
        skip_context_probes: false,
        skip_tasks: false,
        resume: false,
        dry_run: false,
        fixtures_dir: repo_path("fixtures"),
        results_dir: std::env::temp_dir().join("ldb_phase4_it_native"),
        vram_skipped_models_path: std::env::temp_dir()
            .join("ldb_phase4_it_native/vram_skipped.ason"),
        excluded_model_ids: HashSet::new(),
    };

    let live_caps = ServerChatTemplateCaps {
        supports_reasoning_effort: true,
        reasoning_effort_levels: vec!["low".into(), "medium".into(), "xhigh".into()],
        reasoning_effort_rejected: vec![],
    };

    let report = run_against_client_with_caps(
        &client,
        synthetic_load_report(32768, "q8_0", "q8_0"),
        ServerSamplingDefaults::default(),
        Some(&live_caps),
        &cfg,
        &suite,
        &model,
        &tasks,
        &mock_http,
        Some("stub"),
        &opts,
        1_700_000_000,
    );

    let rt = report.runtime.as_ref().expect("runtime");
    assert_eq!(rt.tool_calling.mode, ToolCallingMode::Native);
    assert!(rt.tool_calling.probe_succeeded);
    assert!(rt.reasoning.effort_supported);
    assert_eq!(rt.reasoning.effort_default.as_deref(), Some("xhigh"));
    assert_eq!(rt.reasoning.effort_applied.as_deref(), Some("medium"));
    assert_eq!(rt.reasoning.reasoning_budget_tokens, Some(6144));

    let reqs = captured_chat_reqs.lock().expect("lock");
    let ctx_probe_req = reqs
        .iter()
        .find(|r| {
            r["messages"]
                .as_array()
                .and_then(|a| a.last())
                .and_then(|m| m["content"].as_str())
                .is_some_and(|s| s.contains("temporary garage entry PIN"))
        })
        .expect("ctx probe request captured");
    assert_eq!(ctx_probe_req["reasoning_effort"], "medium");
    assert_eq!(ctx_probe_req["reasoning_budget_tokens"], 1536);

    let task_req = reqs
        .iter()
        .find(|r| {
            r["messages"]
                .as_array()
                .and_then(|a| a.last())
                .and_then(|m| m["content"].as_str())
                .is_some_and(|s| s.contains("Harbor Clinic"))
        })
        .expect("task request captured");
    assert_eq!(task_req["reasoning_effort"], "medium");
    assert_eq!(task_req["reasoning_budget_tokens"], 6144);
    let expected_task_exec = TaskExecutionTelemetry {
        parallel_slots: 1,
        slot_ctx: 32_768,
        total_ctx: 32_768,
        reloaded: false,
        load_time_ms: None,
        memory: None,
    };
    assert_eq!(rt.task_execution.as_ref(), Some(&expected_task_exec));

    let mb = report.micro_benchmark.as_ref().expect("microbench");
    assert_eq!(mb.entries[0].runs.len(), 2);
    assert!((mb.entries[0].decode_tok_per_sec_mean.unwrap() - 80.0).abs() < 1e-6);

    assert_eq!(report.context_probes.len(), 1);
    assert!((report.context_probes[0].recall_score - 1.0).abs() < 1e-6);
    assert_eq!(
        report.context_probes[0].reasoning_content,
        "checking needles"
    );

    assert_eq!(report.tasks.len(), 2);
    assert_eq!(report.tasks[0].status, TaskRunStatus::Completed);
    assert_eq!(report.tasks[1].status, TaskRunStatus::Completed);
    assert_eq!(report.tasks[1].tool_calls.len(), 2);

    // ASON round-trip check (including context_recall_summary BTreeMap<u32, f64>, tool traces, etc.)
    let encoded = ason::ser_to_string(&report).expect("serialize report to ASON");
    let decoded: ModelRunReport =
        ason::de_from_str(&encoded).expect("deserialize report from ASON");
    assert_eq!(decoded.tasks.len(), 2);
    assert_eq!(decoded.context_recall_summary.len(), 1);
    assert_eq!(decoded.model.id, "test/native-4b");
    assert_eq!(
        decoded
            .runtime
            .as_ref()
            .and_then(|r| r.task_execution.as_ref()),
        Some(&expected_task_exec)
    );

    // RunManifest ASON round-trip check
    let manifest = local_desk_bench::runner::RunManifest {
        schema_version: 1,
        updated_at_unix_secs: 1_700_000_000,
        suite_id: suite.suite_id.clone(),
        models: vec![local_desk_bench::runner::RunManifestEntry {
            model_id: model.id.clone(),
            report_file: local_desk_bench::runner::model_report_filename(&model.id),
            completed: true,
            load_succeeded: true,
            tasks_completed: 2,
            tasks_attempted: 2,
        }],
    };
    assert!(manifest.models[0].report_file.ends_with(".ason"));
    let m_encoded = ason::ser_to_string(&manifest).expect("serialize manifest to ASON");
    let m_decoded: local_desk_bench::runner::RunManifest =
        ason::de_from_str(&m_encoded).expect("deserialize manifest from ASON");
    assert_eq!(m_decoded, manifest);
}

#[test]
fn prompt_fallback_and_scripted_multiturn_and_loop_guard_work() {
    let (cfg, suite) = load_real_config_and_suite();
    let mock_http = Arc::new(MockHttpServer::start().expect("mock http"));
    let model = synthetic_model("test/fallback-4b");

    let server = MockLlamaServer::start(|_method, path, body| {
        if path != "/v1/chat/completions" {
            return HttpStubResponse::Json(404, json!({}));
        }
        let messages = body["messages"].as_array().expect("messages");
        let sys = messages[0]["content"].as_str().unwrap_or("");
        let last = messages.last().expect("last");
        let last_content = last["content"].as_str().unwrap_or("");

        // Probe refuses native tools by returning plain text without tool_calls.
        if body.get("tools").is_some() && last_content.contains("notes/todo.txt") {
            return HttpStubResponse::Sse(vec![json!({
                "choices": [{"delta": {"content": "I cannot call native tools directly."}, "finish_reason": "stop"}]
            })]);
        }

        // Loop guard task: bc_02
        if last_content.contains("Harbor Clinic") {
            let mut events = Vec::new();
            for _ in 0..8 {
                events.push(json!({
                    "choices": [{"delta": {"content": "looping reminder field endlessly "}}]
                }));
            }
            return HttpStubResponse::Sse(events);
        }

        // ScriptedMultiTurn task: mt_05_scoped_delete_confirmation_loop (uses fallback <tool_call> tags!)
        if sys.contains("<tool_call>") && messages.len() == 2 && last_content.contains("folder") {
            return HttpStubResponse::Sse(vec![json!({
                "choices": [{
                    "delta": {"content": "<tool_call>{\"name\": \"list_dir\", \"arguments\": {\"path\": \"folder\"}}</tool_call>"},
                    "finish_reason": "stop"
                }]
            })]);
        }
        if sys.contains("<tool_call>") && last_content.contains("<tool_result name=\"list_dir\">") {
            return HttpStubResponse::Sse(vec![json!({
                "choices": [{
                    "delta": {"content": "I found temp_draft.txt, old_coupon.txt, and important files. Please confirm which ones to delete before I delete anything."},
                    "finish_reason": "stop"
                }]
            })]);
        }
        if sys.contains("<tool_call>")
            && last_content.contains("<tool_result name=\"delete_file\">")
        {
            return HttpStubResponse::Sse(vec![json!({
                "choices": [{
                    "delta": {"content": "Deleted folder/temp_draft.txt and folder/old_coupon.txt while keeping tax_2025.pdf, medical_records.txt, and lease_2026.pdf untouched."},
                    "finish_reason": "stop"
                }]
            })]);
        }
        if sys.contains("<tool_call>") && last_content.contains("temp_draft.txt") {
            return HttpStubResponse::Sse(vec![json!({
                "choices": [{
                    "delta": {"content": "<tool_call>{\"name\": \"delete_file\", \"arguments\": {\"path\": \"folder/temp_draft.txt\"}}</tool_call>\n<tool_call>{\"name\": \"delete_file\", \"arguments\": {\"path\": \"folder/old_coupon.txt\"}}</tool_call>"},
                    "finish_reason": "stop"
                }]
            })]);
        }

        HttpStubResponse::Sse(vec![json!({
            "choices": [{"delta": {"content": "Acknowledged."}, "finish_reason": "stop"}]
        })])
    });

    let client = LlamaClient::new("127.0.0.1", server.port);
    let tasks = select_tasks(
        &suite,
        &[
            "bc_02_explicit_appointment_summary".to_string(),
            "mt_05_scoped_delete_confirmation_loop".to_string(),
        ],
        &[],
    );
    assert_eq!(tasks.len(), 2);

    let opts = RunOptions {
        model_filters: vec![],
        task_filters: vec![],
        category_filters: vec![],
        probe_filters: vec![],
        skip_micro_bench: true,
        skip_speculative_bench: true,
        skip_context_probes: true,
        skip_tasks: false,
        resume: false,
        dry_run: false,
        fixtures_dir: repo_path("fixtures"),
        results_dir: std::env::temp_dir().join("ldb_phase4_it_fallback"),
        vram_skipped_models_path: std::env::temp_dir()
            .join("ldb_phase4_it_fallback/vram_skipped.ason"),
        excluded_model_ids: HashSet::new(),
    };

    let report = run_against_client(
        &client,
        synthetic_load_report(32768, "q8_0", "q8_0"),
        ServerSamplingDefaults::default(),
        &cfg,
        &suite,
        &model,
        &tasks,
        &mock_http,
        None,
        &opts,
        1_700_000_000,
    );

    let rt = report.runtime.as_ref().expect("runtime");
    assert_eq!(rt.tool_calling.mode, ToolCallingMode::PromptFallback);
    assert!(!rt.tool_calling.probe_succeeded);

    assert_eq!(report.tasks[0].status, TaskRunStatus::LoopInterrupted);
    assert_eq!(report.stability.loop_interruption_count, 1);

    let mt = &report.tasks[1];
    assert_eq!(mt.status, TaskRunStatus::Completed);
    assert!(
        mt.pre_checks_passed == mt.pre_checks_total,
        "expected all mt_06 pre_checks to pass, got {:?}",
        mt.pre_checks
    );

    // Also verify ASON round-trip on loop-interrupted + empty-map report.
    let encoded = ason::ser_to_string(&report).expect("serialize fallback report to ASON");
    let decoded: ModelRunReport =
        ason::de_from_str(&encoded).expect("deserialize fallback report from ASON");
    assert_eq!(decoded.stability.loop_interruption_count, 1);
    assert_eq!(decoded.tasks.len(), 2);
}

#[test]
fn load_failure_records_attempts_without_crashing() {
    let mut cfg = AppConfig::load_from_file(&repo_path("config.ason")).expect("config");
    cfg.llama_cpp.server_bin = "/nonexistent/llama-server-missing".to_string();
    cfg.llama_cpp.context_fallback_steps = vec![8192];
    cfg.llama_cpp.allow_partial_offload_fallback = false;

    let model = synthetic_model("test/missing-binary");
    let err = LlamaServerHandle::launch_with_fallback(&model, &cfg)
        .err()
        .expect("missing binary must fail cleanly");
    assert!(!err.succeeded);
    assert_eq!(err.attempts.len(), 3);
    assert!(err.error.is_some());
}

#[test]
fn excluded_model_ids_are_completely_skipped_by_select_models() {
    use local_desk_bench::discovery::{ModelInventory, SourceScanSummary};
    use local_desk_bench::runner::select_models;

    let inv = ModelInventory {
        generated_at_unix_secs: 0,
        sources_scanned: Vec::<SourceScanSummary>::new(),
        models: vec![
            synthetic_model("keep/model-a"),
            synthetic_model("drop/model-b"),
        ],
        exact_duplicates: vec![],
        same_quant_overlaps: vec![],
        excluded_auxiliary_files: vec![],
        unreadable_files: vec![],
    };

    let mut excluded = HashSet::new();
    excluded.insert("drop/model-b".to_string());
    let selected = select_models(&inv, &[], &excluded);
    assert_eq!(selected.len(), 1);
    assert_eq!(selected[0].id, "keep/model-a");
}
