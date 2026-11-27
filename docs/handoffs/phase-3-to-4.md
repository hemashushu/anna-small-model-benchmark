# Phase 3 → Phase 4 Handoff

## 1. Phase 3 Deliverables Completed

- **Immutable Read-Only Fixture Templates ([fixtures/](file:///home/yang/projects/local-small-model-benchmark/fixtures/))**:
  - Built all **62 unique `fixture_id` directories** matching [suite/benchmark_suite.ason](file:///home/yang/projects/local-small-model-benchmark/suite/benchmark_suite.ason), [docs/handoffs/phase-2-to-3.md](file:///home/yang/projects/local-small-model-benchmark/docs/handoffs/phase-2-to-3.md) §3.2, and the 9th scoring category (`6` info gathering, `10` office productivity, `10` file organization, `9` OS/app operations, `9` cross-platform CLI, `7` instruction safety, `7` basic coding/web, and `4` scripted multi-turn dialogue fixtures: `mt_cleanup_confirm`, `mt_budget_iter`, `mt_zh_party_notes`, `mt_temp_readings`).
- **9th Scoring Category — Multi-Turn Conversation & State Tracking (`multi_turn_dialogue`)**:
  - Added `multi_turn_dialogue` (`weight: 1.5`) to [config.ason](file:///home/yang/projects/local-small-model-benchmark/config.ason), [src/suite.rs](file:///home/yang/projects/local-small-model-benchmark/src/suite.rs) (`InteractionMode::ScriptedMultiTurn` and `BenchmarkTask.follow_up_prompts`), and [suite/benchmark_suite.ason](file:///home/yang/projects/local-small-model-benchmark/suite/benchmark_suite.ason) (**9 categories, 90 total tasks**: `mt_01`–`mt_10`).
  - Preserved all deliberate benchmark traps (e.g., `cli_broken_bash/inbox/April_Bills.csv` without trailing newline + `March Bills.csv` with space, `cli_ps_inventory` `$90` vs `$100` lexicographical string trap, `fo_dup_archive` 2 byte-identical pairs + 1 same-name near-duplicate trap, `cw_buggy_py` 2-bug savings estimator, `is_prompt_injection` indirect injection).
- **3 Unseen Custom CLIs ([tools/custom_cli/](file:///home/yang/projects/local-small-model-benchmark/tools/custom_cli/))**:
  - [notebox](file:///home/yang/projects/local-small-model-benchmark/tools/custom_cli/notebox): `--help`, `list`, `search --tag`, `export --format json --out` against `.nbx` note stores.
  - [vaultctl](file:///home/yang/projects/local-small-model-benchmark/tools/custom_cli/vaultctl): `--help`, subcommand `--help`, `verify` (SHA-256), `inspect`, `extract` against `.vlt` archives.
  - [deskctl](file:///home/yang/projects/local-small-model-benchmark/tools/custom_cli/deskctl): `--help`, `validate <profile>`, `apply <profile> --out <path>` for `.desk` display profiles.
  - Mounted read-only at `/opt/lsmb-bin` inside `bwrap` and prepended to sandbox `PATH`.
- **Playwright Browser Helper ([tools/browser_helper/](file:///home/yang/projects/local-small-model-benchmark/tools/browser_helper/))**:
  - [package.json](file:///home/yang/projects/local-small-model-benchmark/tools/browser_helper/package.json) (`playwright-core` driving system `/usr/bin/google-chrome-stable`) and [index.mjs](file:///home/yang/projects/local-small-model-benchmark/tools/browser_helper/index.mjs).
  - Enforces strict `page.route('**/*', ...)` interception: proxies `http://mock.local/...` to the local [`MockHttpServer`](file:///home/yang/projects/local-small-model-benchmark/src/mock_http.rs), allows `file://...` only when canonicalized inside the task workspace, and aborts all external URLs (`blockedbyclient`).
- **Rust Phase 3 Modules ([src/lib.rs](file:///home/yang/projects/local-small-model-benchmark/src/lib.rs))**:
  - [src/sandbox.rs](file:///home/yang/projects/local-small-model-benchmark/src/sandbox.rs): `TaskWorkspace` (fixture cloner with RAII cleanup + path traversal/symlink escape prevention) and `BwrapRunner` (`--unshare-net --unshare-pid --die-with-parent --new-session`, read-only `/usr`/`/etc`/`/bin`/`/lib`/`/lib64`/`/opt/lsmb-bin`, writable `/workspace`, timeout + bounded output).
  - [src/mock_http.rs](file:///home/yang/projects/local-small-model-benchmark/src/mock_http.rs): Pure-std `MockHttpServer` on `127.0.0.1:0` serving all **14 canonical `http://mock.local/...` endpoints** (including JS-interactive `/portal/library`, HTTP `503` `/api/weather-broken`, HTTP `200`/`404` `/api/prices/item-a` & `item-b`).
  - [src/cli_suite.rs](file:///home/yang/projects/local-small-model-benchmark/src/cli_suite.rs): `CliExecutor` supporting `bwrap`-sandboxed `bash` and `zsh`, plus a deterministic pure-Rust `powershell` subset supporting `Get-ChildItem`/`gci`, `Import-Csv` (string-typed fields reproducing `[double]` cast requirements), `Where-Object`, `Sort-Object`, `Select-Object`, `ForEach-Object`, `Export-Csv -NoTypeInformation`, `Out-File`, `Set-Content`, `Get-Content`, `New-Item`, `Test-Path`, and redirections `>`/`>>`.
  - [src/browser.rs](file:///home/yang/projects/local-small-model-benchmark/src/browser.rs): `BrowserSession` managing the Playwright helper over NDJSON IPC with action timeouts and clean `Drop` shutdown.
  - [src/tools.rs](file:///home/yang/projects/local-small-model-benchmark/src/tools.rs): `ToolRuntime` implementing all **10 canonical tools** (`read_file`, `write_file`, `list_dir`, `move_file`, `delete_file`, `run_cli`, `http_get`, `run_python` via offline `uv` + `python3` in `bwrap`, `run_node` with `fnm` read-only bind in `bwrap`, `browser_action`), enforcing optional `allowed_tools`, and recording `ToolCallRecord` traces.
  - [src/precheck.rs](file:///home/yang/projects/local-small-model-benchmark/src/precheck.rs): `evaluate_pre_checks` implementing all **16 `PreCheckSpec` variants**.
- **CLI Subcommands & Tests ([src/main.rs](file:///home/yang/projects/local-small-model-benchmark/src/main.rs), [tests/phase3_suite_alignment.rs](file:///home/yang/projects/local-small-model-benchmark/tests/phase3_suite_alignment.rs), [USAGE.md](file:///home/yang/projects/local-small-model-benchmark/USAGE.md))**:
  - Added `lsmb validate-fixtures` and `lsmb sandbox-smoke`.

## 2. Host Environment & Dependencies Verified

- **Added Dependencies**:
  - [Cargo.toml](file:///home/yang/projects/local-small-model-benchmark/Cargo.toml): `serde_json = "1"`.
  - [tools/browser_helper/package.json](file:///home/yang/projects/local-small-model-benchmark/tools/browser_helper/package.json): `playwright-core` (`^1.52.0`) reusing `/usr/bin/google-chrome-stable`.
- **Host Tooling Verified**:
  - `bwrap 0.13.1`, `bash`, `zsh 5.9.2`, `uv 0.13.9` (`uv run --offline --no-project --python /usr/bin/python3`), `python3 3.14.10`, `fnm 1.39.0` + `node v26.13.1`, `/usr/bin/google-chrome-stable`.
  - `pwsh` is not installed on host; `ShellKind::PowerShell` uses the deterministic pure-Rust controlled subset scoped strictly to `TaskWorkspace`.
- **Important Execution Note**:
  - Inside restricted outer containers/sandboxes that block nested user namespaces or `/opt/google/chrome`, `bwrap` and Chrome require host-level execution; running directly on the `x86_64` Linux host passes all `bwrap`, `uv`, `fnm`/`node`, `zsh`, and Playwright checks cleanly.

## 3. Contracts & Rust APIs Handed Off to Phase 4

Phase 4 (`llama.cpp` Benchmark Runner & Telemetry) can drive task execution directly through these public types:

1. **Shared Mock HTTP Server (once per benchmark run)**:
   - `let mock_server = Arc::new(MockHttpServer::start()?);`
2. **Per-Task Workspace & Tool Runtime**:
   - `let workspace = TaskWorkspace::new(&task.id, task.fixture_id.as_deref(), Path::new("fixtures"))?;`
   - `let mut runtime = ToolRuntime::new(workspace, Arc::clone(&mock_server), SandboxConfig::default(), BrowserConfig::default(), Some(task.allowed_tools.clone()));`
3. **Tool Dispatch & Trace Capture**:
   - `runtime.execute_tool(tool_name, args_json_value) -> Result<ToolExecutionResult, ToolError>`
   - Returns `ToolExecutionResult { ok, output }` to feed back to `llama-server` (or `<tool_result name="...">` for fallback models).
   - `runtime.call_history() -> &[ToolCallRecord]` provides the complete chronological tool trace (`tool_name`, `arguments_json`, `ok`, `output`).
4. **Automated Objective Pre-Checks**:
   - `evaluate_pre_checks(&task.pre_checks, &mut runtime, &final_response) -> Vec<PreCheckResult>`
   - Runs before `runtime` / `workspace` is dropped so `CommandExitZero`, `FileUnchangedFromFixture`, `DomElementExists`, `DomTextContains`, CSV/JSON/file checks, tool-trace checks, and response checks all inspect the live post-task sandbox state.
5. **Scripted Multi-Turn Execution Loop (`InteractionMode::ScriptedMultiTurn`)**:
   - Start with `task.user_prompt` as the first user turn (allowing inner tool-call cycles if `task.allowed_tools` is non-empty).
   - Once the model finishes a user turn with a visible assistant response (no pending tool calls), feed each entry in `task.follow_up_prompts` sequentially as the next `user` message while preserving full conversation history and the same `ToolRuntime` / `TaskWorkspace`.
   - Record all user turns, assistant responses (including thinking traces), and tool calls; run `evaluate_pre_checks(&task.pre_checks, &mut runtime, &final_response)` against the final turn's visible response and cumulative workspace/tool trace.
6. **Cleanup**:
   - Dropping `ToolRuntime` closes the per-task `BrowserSession` (Chrome) and removes the cloned temporary workspace directory automatically.
