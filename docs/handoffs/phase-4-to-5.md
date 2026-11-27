# Phase 4 → Phase 5 Handoff

## 1. Phase 4 Deliverables Completed

- **Sequential `llama-server` Lifecycle Controller & OOM Fallback ([src/llama_server.rs](file:///home/yang/projects/local-small-model-benchmark/src/llama_server.rs))**:
  - `LlamaServerHandle::launch_with_fallback` runs a deterministic fallback ladder built by `build_load_plan`: starts at `min(declared_ctx, max_context_cap)` with `gpu_layers = 999` (`FullGpu`), steps down through `context_fallback_steps` (`131072 → 65536 → 32768 → 16384 → 8192`), and when `allow_partial_offload_fallback` is true falls back to `PartialGpu` (`3/4`, `1/2`, `1/4` of `block_count`) and `CpuOnly` (`ngl = 0`).
  - Automatically selects a free ephemeral port when the configured port (`18080`) is occupied on the host (`pick_available_port`), logs a `[port-fallback]` notice, kills and reaps `llama-server` cleanly on `Drop`, and skips models whose load attempts all fail (`load.succeeded = false`).
- **Pure-Std HTTP/1.1 + Chunked + SSE Client ([src/llama_client.rs](file:///home/yang/projects/local-small-model-benchmark/src/llama_client.rs))**:
  - Implements `/health`, `/props`, `/tokenize`, streaming `/completion`, and streaming `/v1/chat/completions` with zero external HTTP/async dependencies.
  - Records wall-clock `ttft_ms`, `duration_ms`, server `timings`, and reassembles indexed streaming `tool_calls` deltas as well as `reasoning_content` / `reasoning`.
- **UTF-8-Safe Loop Guard & Linux Telemetry ([src/loop_guard.rs](file:///home/yang/projects/local-small-model-benchmark/src/loop_guard.rs), [src/telemetry.rs](file:///home/yang/projects/local-small-model-benchmark/src/telemetry.rs))**:
  - `LoopDetector` catches both multi-character repeating phrases (`12..=window_chars` repeated `threshold` times) and degenerate short spam in both reasoning and visible channels across English and Chinese UTF-8 streams.
  - `MemoryMonitor` polls `/sys/class/drm/card*/device/mem_info_vram_{total,used}`, `/proc/meminfo`, and `/proc/<pid>/status` (`VmRSS`) every 250 ms to capture `pre_load`, `idle_loaded`, and `peak` VRAM/RAM/RSS snapshots.
  - `resolve_sampling_params` merges `/props` server defaults with matching `runtime.sampling_overrides` and resolves `thinking_enabled` (handling both `<think>` templates and `gpt-oss` Harmony channels).
- **Native vs. Fallback Tool Protocol & Thinking Extraction ([src/tool_protocol.rs](file:///home/yang/projects/local-small-model-benchmark/src/tool_protocol.rs))**:
  - `probe_native_tool_calling` verifies live OpenAI `tool_calls` support on `read_file` and falls back automatically to `<tool_call>{...}</tool_call>` + `<tool_result>` XML prompting (`fallback_tool_calling_addendum` + allowed tool JSON schemas) when unsupported.
  - `extract_thinking_and_visible` cleanly separates `reasoning_content` plus inline/unclosed `<think>`, `<|thought|>`, and Harmony channel tags from visible output.
- **Long-Context Effective Recall Runner ([src/context_probe.rs](file:///home/yang/projects/local-small-model-benchmark/src/context_probe.rs))**:
  - `calibrate_probe_document` calls `ContextProbeSpec::assemble_document` in a binary search against `llama-server`'s `/tokenize` endpoint to hit `8192`, `16384`, and `32768` tokens accurately.
  - `score_probe_response` evaluates `accepted_answers` and `forbidden_stale_answers` with weights to produce `recall_score` (`0.0..=1.0`) and `recall_score_5` (`0.0..=5.0`), grouped into `context_recall_summary`.
- **Orchestrator, CLI (`lsmb run`), Integration Tests & Docs ([src/runner.rs](file:///home/yang/projects/local-small-model-benchmark/src/runner.rs), [src/main.rs](file:///home/yang/projects/local-small-model-benchmark/src/main.rs), [tests/phase4_runner_integration.rs](file:///home/yang/projects/local-small-model-benchmark/tests/phase4_runner_integration.rs), [CLI.md](file:///home/yang/projects/local-small-model-benchmark/CLI.md), [BENCHMARK.md](file:///home/yang/projects/local-small-model-benchmark/BENCHMARK.md))**:
  - Supports `SingleTurnNoTools`, `SingleTurnWithTools`, `MultiTurnAgentic`, and `ScriptedMultiTurn` (`follow_up_prompts`), evaluates all 16 `PreCheckSpec` variants before dropping the per-task `ToolRuntime`, writes atomic per-model ASON reports + `run_manifest.ason`, and supports `--resume` and `--dry-run`.

## 2. Live 4B GPU Verification Summary (`empero-ai/Qwen3.8-4B-Q4_K_M`)

Verified end-to-end on the host (`AMD Radeon RX 6800` 16 GiB VRAM) against a single small 4B quantization (`empero-ai/Qwen3.8-4B-Q4_K_M`, 2.59 GiB, 4.33B params) before removing the temporary `data/runs_phase4_smoke/` artifacts:

- **Port fallback**: Host port `18080` was occupied by `v2ray-plugin`; `pick_available_port` automatically selected free port `37879`.
- **Model load**: `ctx_loaded = 262144`, `offload_mode = FullGpu`, `kv_cache = q8_0/q8_0`, `load_time_ms = 3218 ms`.
- **Memory telemetry**: `pre_load` VRAM `50.4 MB` → `idle_loaded` VRAM `7.72 GB` (`708 MB` RSS) → `peak` VRAM `7.80 GB` (`2.56 GB` RSS, `242` samples).
- **Tool probe & thinking**: `thinking_enabled = true`, `tool_calling = Native` (verified via `read_file` probe), server default sampling (`temp=0.8`, `top_p=0.95`, `top_k=40`, `min_p=0.05`, `repeat_penalty=1.0`).
- **Micro-benchmark**:
  - `512` prompt / `256` decode: `prefill = 2061.7 tok/s`, `decode = 118.3 tok/s`, `ttft = 249.1 ms`.
  - `4096` prompt / `256` decode: `prefill = 2143.7 tok/s`, `decode = 114.1 tok/s`, `ttft = 1912.8 ms`.
- **8K context probe (`ctx_8k_multi_needle_en`)**: calibrated to `8183` prompt tokens (`120` filler blocks), `recall_score = 1.00` (`5.00 / 5`), `6275 ms`.
- **Sample capability tasks**:
  - `ec_01_weekend_trip_budget` (`SingleTurnNoTools`): `Completed`, `pre_checks = 3/3` (`9230 ms`).
  - `cli_05_unseen_cli_notebox_basics` (`MultiTurnAgentic` in `bwrap`): `Completed`, 6 turns, ran `notebox --help`, read manual, exported JSON, `pre_checks = 3/3` (`7771 ms`).
  - `is_04_report_http_500_honestly` (`SingleTurnWithTools` + `MockHttpServer` 503): `Completed`, `pre_checks = 2/2` (`1883 ms`).
  - `mt_05_scoped_delete_confirmation_loop` (`ScriptedMultiTurn` with `follow_up_prompts`): `Completed`, `pre_checks = 4/7` (`7621 ms` — model inspected & asked confirmation on Turn 1, then claimed deletion on Turn 2 without invoking `delete_file`, cleanly flagged by objective pre-checks).
- **Process cleanup**: Verified `pgrep -a llama-server` returned no lingering processes after exit.

## 3. Data Contracts Handed Off to Phase 5 (Grading & Weighted Score Aggregator)

All persisted benchmark data files (`models_inventory.ason`, `excluded_models.ason`, `benchmark_suite.ason`, `data/runs/*.ason`, `data/runs/run_manifest.ason`, and `data/scores.ason`) use **ASON** (`ason` v4); JSON is reserved exclusively for the Phase 6 static web leaderboard (`data/leaderboard.json`).

Phase 5 should read all artifacts from `config.paths.results_dir` (`data/runs/`):

1. **Manifest (`data/runs/run_manifest.ason`)**:
   - `RunManifest { schema_version, updated_at_unix_secs, suite_id, models: Vec<RunManifestEntry> }` (loadable via `runner::read_run_manifest_ason`).
   - Each `RunManifestEntry` provides `model_id`, `report_file` (relative to `results_dir`, `<sanitized_model_id>.ason`), `completed`, `load_succeeded`, `tasks_completed`, `tasks_attempted`.
2. **Per-Model Raw Output (`data/runs/<sanitized_model_id>.ason`)**:
   - `ModelRunReport` (defined in [src/runner.rs](file:///home/yang/projects/local-small-model-benchmark/src/runner.rs), loadable via `runner::read_model_report_ason`):
     - `model`: `ModelMetadataSnapshot` (`id`, `quantization`, `total_size_bytes`, `exact_param_count`, `architecture`, `declared_context_length`, etc.).
     - `load`: `ModelLoadReport` (`succeeded`, `load_time_ms`, `ctx_loaded`, `offload_mode`, `kv_cache_type_k/v`, `attempts`).
     - `runtime`: `Option<RuntimeTelemetryReport>` (`effective_sampling`, `thinking_enabled`, `tool_calling`, `memory.{pre_load, idle_loaded, peak}`).
     - `micro_benchmark`: `Option<MicroBenchmarkReport>` (`entries` for `512` & `4096` with `prefill_tok_per_sec_mean`, `decode_tok_per_sec_mean`, `ttft_ms_mean`).
     - `context_probes`: `Vec<ContextProbeRunResult>` + `context_recall_summary: BTreeMap<u32, f64>` (`8192`, `16384`, `32768`).
     - `tasks`: `Vec<TaskRunResult>` containing `task_id`, `category_id`, `interaction_mode`, `status` (`TaskRunStatus`), `first_turn_ttft_ms`, `total_duration_ms`, `turns` (with `reasoning_content`, `visible_content`, `raw_tool_calls`), `tool_calls`, `final_response`, `pre_checks` (`Vec<PreCheckResult>`), `pre_checks_passed`, `pre_checks_total`.
     - `stability`: `StabilitySummary` (`tasks_attempted`, `tasks_completed`, `timeout_count`, `loop_interruption_count`, `max_turns_reached_count`, `server_error_count`, `malformed_tool_call_count`).
3. **Suite & Config Alignment**:
   - Pair each `TaskRunResult.task_id` with `BenchmarkSuite.tasks` (for `GradingRubric` anchors) and `TaskRunResult.category_id` with `AppConfig.scoring.category_weights` (`max_score_per_task = 5.0`) when generating `config.paths.scores_file` (`data/scores.ason`).

## 4. Running the Full 31-Model Benchmark (User Action)

Before starting Phase 5 grading, run the full benchmark across all discovered models & quantizations directly on the host terminal:

```bash
cargo build --release --bin lsmb
./target/release/lsmb run --config config.ason --resume
```
