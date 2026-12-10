# Reproducing the Benchmark (`BENCHMARK.md`)

End-to-end guide to preparing the host environment, compiling `asmb`, verifying the sandboxed toolchain, running single-model smoke checks and the full multi-model benchmark, and resolving common issues.

> For a complete list of `asmb` subcommands, flags, and `config.ason` fields, see [CLI.md](CLI.md).

---

## 1. Hardware Profile & Prerequisites

### Reference Host Profile
- **OS**: `x86_64` Linux (tested on Arch Linux)
- **GPU**: Consumer GPU with 8–16 GB VRAM (calibrated for **AMD Radeon RX 6800, 16 GB VRAM** via Vulkan/RADV)
- **System RAM**: 16 GB – 32 GB (tested host: 32 GB RAM)

### Required Host Software
1. **Rust toolchain**: `rustc` and `cargo` (Edition 2024; verified with `rustc 1.100.0`).
2. **`llama.cpp` binaries**: `/usr/bin/llama-server`, `/usr/bin/llama-cli`, `/usr/bin/llama-bench` (verified with `llama.cpp` build `12359`).
3. **Sandboxed tool runtimes** (must run on the `x86_64` Linux host with unprivileged user namespaces enabled):
   - `bubblewrap` (`bwrap`)
   - `bash` and `zsh`
   - `uv` and `/usr/bin/python3`
   - `node` (e.g., managed via `fnm` or `/usr/bin/node`)
   - `/usr/bin/google-chrome-stable` and Node/npm for the Playwright helper (`tools/browser_helper`)
4. **Local GGUF model repositories**:
   - LM Studio `TwoLevel` directory (default `~/MODELS/lmstudio/models`) and/or
   - Hugging Face Hub cache `HuggingFaceHub` directory (default `~/MODELS/huggingface/hub`).

---

## 2. Step-by-Step Setup & Reproduction

### Step 1: Verify Host Runtimes & GPU Detection

Check that `llama-server` sees your GPU, and verify the sandbox binaries exist:

```bash
/usr/bin/llama-server --version
/usr/bin/llama-server --list-devices
which bwrap bash zsh uv python3 node google-chrome-stable
```

Install the Playwright helper dependency once (requires network access for `npm install` on first setup):

```bash
npm install --prefix tools/browser_helper
```

### Step 2: Build the Release Binary

Compile the optimized release binary (`target/release/asmb`):

```bash
cargo build --release --bin asmb
```

### Step 3: Validate Config, Discover Models, Suite, Fixtures, and Sandbox

Run the pre-flight validation commands in order before starting any GPU benchmark run:

```bash
# 1. Validate config.ason syntax and invariants
./target/release/asmb validate-config --config config.ason

# 2. Scan ~/MODELS, detect capabilities (Vision/Audio/MTP/Thinking/Tools), pair mmproj/draft files,
#    and generate data/models_inventory.ason (automatically omitting IDs in excluded_models.ason)
./target/release/asmb discover --config config.ason

# 3. Validate the 180-task (18 categories across 3 tiers), 6-probe asmb-v2 benchmark suite against config.ason
./target/release/asmb validate-suite --config config.ason

# 4. Verify all 66 fixture templates and 14 mock HTTP endpoints
./target/release/asmb validate-fixtures --config config.ason

# 5. Run the end-to-end sandbox smoke test (bwrap + 10 tools + custom CLI + Playwright)
./target/release/asmb sandbox-smoke
```

Expected: all five commands exit with status `0` and `sandbox-smoke` prints `Sandbox smoke passed: all 10 tools ... verified.`

### Step 4: Dry-Run & Single Model Smoke Check

Before launching a multi-hour run across all models and quantizations, verify the model list, pre-flight VRAM estimates (`32K/f16 → 16K/f16 → 8K/f16 → 8K/q8_0 → VRAM-skip`), detected capability tags, and live `llama-server` execution on **one compact model**:

```bash
# Inspect all ready models, capability tags, thinking settings, VRAM-aware load plans, and planned task slots (`task_slots=<N>@<slot_ctx>`) without loading models
./target/release/asmb run --config config.ason --dry-run

# Run a fast live smoke test on a single model into a temporary directory
# (Tip: add --skip-micro-bench --skip-speculative-bench or --max-parallel-tasks 1 when iterating on tasks)
./target/release/asmb run \
  --config config.ason \
  --model unsloth/gemma-4-E4B-it-UD-Q4_K_XL \
  --results-dir data/runs_smoke \
  --probe ctx_8k_multi_needle_en \
  --task bc_02_explicit_appointment_summary \
  --task is_04_report_http_500_honestly \
  --task cli_05_unseen_cli_notebox_basics \
  --task mt_05_scoped_delete_confirmation_loop
```

Verify that `data/runs_smoke/unsloth__gemma-4-E4B-it-UD-Q4_K_XL.ason` records:
- `model.capabilities` (for example `has_vision: true` if an `mmproj` or vision encoder is present) while multimodal projectors remain unloaded (`--no-mmproj`, strict text-only evaluation)
- `load.succeeded: true` and populated `ctx_loaded`, `ctx_downgraded`, `kv_cache_downgraded`, `load_time_ms`, and `offload_mode` (`FullGpu`)
- `runtime.memory` with non-null `vram_used_bytes`, `system_ram_used_bytes`, and `server_rss_bytes`, plus `runtime.task_execution` (`parallel_slots`, `slot_ctx`, `total_ctx`, and reloaded Phase B `memory` telemetry when tasks run)
- `micro_benchmark.entries` with `prefill_tok_per_sec_mean`, `decode_tok_per_sec_mean`, `ttft_ms_mean`
- `speculative_benchmark` populated when an MTP or paired draft companion is detected (for example `gemma-4-E4B-it` with `mtp-gemma-4-E4B-it.gguf`)
- `context_probes` and `tasks` with `pre_checks` results

Then clean up the temporary smoke directory so `data/` stays clean:

```bash
rm -rf data/runs_smoke
```

### Step 5: Run the Full Benchmark (All Models & Quantizations)

Run the complete benchmark sequentially across all ready models in `data/models_inventory.ason`. Each model writes atomically to `data/runs/<sanitized_model_id>.ason` and updates `data/runs/run_manifest.ason` immediately upon completion:

```bash
# Foreground run
./target/release/asmb run --config config.ason --resume 2>&1 | tee data/full_run.log
```

When launching over SSH on a remote benchmark host so execution continues uninterrupted if your SSH connection drops or your local machine disconnects:

```bash
mkdir -p data
nohup ./target/release/asmb run --config config.ason --resume > data/full_run.log 2>&1 < /dev/null &
disown

# Monitor live progress safely (Ctrl+C only exits tail, leaving asmb running)
tail -f data/full_run.log
```

*(Alternatively, run inside `tmux` / `screen` so you can detach and reattach directly.)*

**Important operational notes**:
- **Pure-GPU VRAM guard & `vram_skipped_models.ason`**: Before loading, `asmb` estimates `pre_load + weights + KV + compute + overhead` and keeps `1 GiB` free VRAM (`15 GiB` cap on a `16 GiB` GPU). Models are tested along `32K/f16 → 16K/f16 → 8K/f16 → 8K/q8_0`. Any candidate that still exceeds the VRAM budget (or spills onto CPU/GTT after load) is recorded in `data/vram_skipped_models.ason` and skipped instead of running slowly via partial CPU offload.
- **Two-phase VRAM-aware parallel capability tasks (`runtime.max_parallel_tasks`)**: Phase A always loads `llama-server` at `-np 1` so `load_time`, `vram_idle`/`vram_peak`, `[probe]`, `[micro-bench]`, and `[ctx-probe]` measure pure single-user performance without concurrency distortion. When `max_parallel_tasks > 1` (default `4`) and `1 GiB` VRAM headroom permits extra KV/state slots at `slot_ctx = min(ctx_loaded, 16384)`, Phase B automatically reloads with `-np N` (`N <= max_parallel_tasks`, stepping down `N → … → 1` automatically if a post-load VRAM guard or silent offload triggers), caps concurrent Playwright `browser_action` tasks at `2`, applies moderate per-slot timeout scaling (`1 + 0.35*(N-1)`), groups tasks by `allowed_tools` for KV prefix-cache reuse, and restores exact suite order in `report.tasks`. Pass `--max-parallel-tasks 1` (or set `max_parallel_tasks: 1_u32` in `config.ason`) to force strict serial execution.
- **Resuming after interruption (`Ctrl+C`, reboot, or crash)**: Re-run the exact same `--resume` command. Any model whose ASON report already has `completed: true` **and** a matching `suite_id` (e.g., `asmb-v2`) is skipped automatically.
- **Re-running specific models**: Pass `--model <substr>` without `--resume` (or delete the specific `data/runs/<sanitized_model_id>.ason` file before re-running with `--resume`).
- **Running subsets**: You can combine `--model`, `--category`, `--task`, `--probe`, `--skip-micro-bench`, `--skip-speculative-bench`, `--skip-context-probes`, `--skip-tasks`, and `--max-parallel-tasks` (see [CLI.md](CLI.md)).

### Step 6: Grade & Aggregate Weighted Scores (`data/scores.ason`)

After all models finish running under `data/runs/`, initialize the structured score table (`data/scores.ason`), optionally review individual responses against the 0–5 rubrics, and refresh weighted totals:

```bash
# 1. Initialize data/scores.ason seeded with objective pre-check baseline scores
#    (automatically excludes models in excluded_models.ason and data/vram_skipped_models.ason)
./target/release/asmb init-scores --config config.ason --seed-from-prechecks

# 2. Inspect any task response, tool trace, pre-checks, and 0-5 rubric in detail
./target/release/asmb inspect-task --model unsloth/gemma-4-E4B-it-UD-Q4_K_XL --task mt_05_scoped_delete_confirmation_loop

# 3. (Optional) Override an individual task grade manually (preserved across future init-scores merges)
./target/release/asmb set-score --model unsloth/gemma-4-E4B-it-UD-Q4_K_XL --task bc_02_explicit_appointment_summary --score 4.5 --notes "Minor formatting detail"

# 4. Recalculate weighted totals & per-category averages anytime config.ason weights change
./target/release/asmb refresh-scores --config config.ason --print-categories
```

### Step 7: Blind LLM-as-a-Judge Rubric Grading (Optional, Recommended)

Automated `PreCheckBaseline` scores only verify objective workspace/tool assertions; free-form prose, reasoning accuracy, multi-turn tone, and subtle constraint adherence require rubric review. Because `asmb` does not embed external commercial LLM API clients, you can run **Bring-Your-Own-Agent (BYOA) blind rubric grading** using any strong coding agent (Google Antigravity, Claude Code, Codex, Cursor, etc.):

1. Open a fresh agent session in this repository (so its context is clean and unpolluted by run logs).
2. Instruct the agent to read and execute [GRADING.md](GRADING.md) end-to-end.
3. Under the hood, the agent exports anonymized per-task packets via `asmb export-grading-packets`, evaluates every candidate side-by-side without seeing model names (`mapping.ason` stays unread), checkpoints each batch atomically via `asmb apply-grades`, and verifies `100%` completion via `asmb grading-status` before refreshing `data/scores.ason`.

### Step 8: Export & Preview the Static Web Leaderboard

Merge the finalized `data/scores.ason` with Phase 4 speed, speculative MTP/draft speedup, VRAM/RAM, context-recall, capability tags, and stability telemetry (while excluding `excluded_models.ason` and `data/vram_skipped_models.ason`) into `docs/data/leaderboard.json`, then preview or deploy via GitHub Pages (`main` branch `/docs`, where the leaderboard table directly surfaces the **Task Failures** column group — `Timeout`, `Loop`, `MaxTurns` — alongside scores, speeds, and VRAM):

```bash
./target/release/asmb export-leaderboard --config config.ason
python3 -m http.server 8765 -d docs
```

### Step 9: Developer Validation Suite (Optional)

If you modify Rust code or fixtures, run the full repository validation suite on the host:

```bash
cargo fmt --all -- --check
cargo check --workspace --all-targets
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
```

---

## 3. Troubleshooting & Common Issues

### 1. Configured port (`18080`) already in use on host
- **Symptom**: `[port-fallback] configured port 18080 is in use; using free port ...` or (in older configs) `couldn't bind HTTP server socket`.
- **Cause**: Another local service (for example, proxy software or a leftover daemon) is already listening on `127.0.0.1:18080`.
- **Resolution**: `asmb run` automatically detects an occupied port via `pick_available_port` and switches to a free ephemeral port for that launch. If you prefer a fixed dedicated port, update `llama_cpp.port` in `config.ason` (remember the `_u16` suffix, e.g., `18081_u16`).

### 2. Models step down context, switch KV cache to `q8_0`, or are skipped due to VRAM limits
- **Symptom**: Logs show pre-flight rejections for `32768/f16` (or `16384/f16`) before loading cleanly at `16384/f16`, `8192/f16`, or `8192/q8_0`, **or** the model is abandoned and added to `data/vram_skipped_models.ason`.
- **Cause**: In `asmb-v2`, `config.ason` targets pure-GPU execution with `1 GiB` VRAM headroom (`15 GiB` cap on a `16 GiB` GPU) and sets `allow_partial_offload_fallback: false` and `disable_multimodal: true` (`--no-mmproj`) so oversized models never drag down benchmark runtime by spilling weights onto CPU RAM / GTT.
- **Resolution**: This is expected VRAM-guard behavior. Check `load.preflight_rejected_steps`, `load.attempts`, and `data/vram_skipped_models.ason` for exact per-step VRAM estimates. You can tune `llama_cpp.max_context_cap`, `context_fallback_steps`, `kv_cache_type_k`/`v`, `kv_cache_fallback_type_k`/`v`, or `vram_reserve_bytes` in `config.ason` if testing on larger-VRAM GPUs.

### 3. `bwrap: Creating new namespace failed: Function not implemented` (or Chrome crash)
- **Symptom**: `sandbox-smoke`, `cargo test`, or tool-using tasks fail with `bwrap: Creating new namespace failed` or `/opt/google/chrome/google-chrome: No such file or directory`.
- **Cause**: Running inside an outer restricted container/sandbox that disables Linux user namespaces or blocks `/opt/google/chrome`.
- **Resolution**: Run `asmb` directly on the `x86_64` Linux host rather than inside a restricted container. Verify unprivileged user namespaces are allowed on the host (`sysctl kernel.unprivileged_userns_clone`, if present on your distro).

### 4. Playwright / `browser_action` fails with missing module or browser binary
- **Symptom**: `browser_action` or `sandbox-smoke` fails immediately when spawning `tools/browser_helper/index.mjs`.
- **Resolution**:
  1. Ensure `playwright-core` is installed:
     ```bash
     npm install --prefix tools/browser_helper
     ```
  2. Ensure Google Chrome is available at `/usr/bin/google-chrome-stable` (`google-chrome-stable --version`).

### 5. `run_node` (`fnm`) or `run_python` (`uv`) fails inside `bwrap`
- **Symptom**: `MissingRuntime` error or non-zero exit when executing `run_node` / `run_python`.
- **Resolution**:
  - Verify `node` is active in your shell `PATH` (`which node` — if using `fnm`, run `eval "$(fnm env)"` in your shell before running `asmb`). `ToolRuntime` automatically bind-mounts non-`/usr` `node` directories read-only into `bwrap`.
  - Verify `/usr/bin/uv` and `/usr/bin/python3` exist and are executable.

### 6. Model does not support native OpenAI `tool_calls`
- **Symptom**: `[probe] thinking=..., tool_calling=PromptFallback (...)`.
- **Cause**: Either the model's chat template in `llama-server` failed the live `read_file` tool-calling probe, returned plain text instead of `tool_calls`, or produced malformed JSON arguments.
- **Resolution**: No manual intervention required. `asmb` automatically switches that model to the structured `<tool_call>` / `<tool_result>` prompt protocol for all tool-enabled tasks and records `PromptFallback` in `runtime.tool_calling`.

### 7. Excessive thinking time, timeouts, or repetition loops
- **Symptom**: Tasks end with `TimedOut`, `LoopInterrupted`, or `MaxTurnsReached`, or `context_probes` hit `max_tokens` inside `<think>`.
- **Resolution**:
  - Check `turns[].reasoning_content` and `turns[].interrupted` in the model's ASON report to see whether the model hit the turn budget (`max_turns_per_task`), ran out of per-turn thinking tokens, or looped.
  - Note that `LoopDetector` exempts benign Markdown/table formatting separator runs (up to `256` chars) from false repetition triggers, while a per-turn tool-call loop guard aborts consecutive identical (`3×`) or alternating (`A/B × 3`) repeated tool-call cycles with `LoopInterrupted`.
  - Adjust `runtime.turn_timeout_secs`, `runtime.task_timeout_secs`, `runtime.max_turns_per_task` (default `16`), `runtime.thinking_max_tokens_per_turn` (default `8192`), `loop_repeat_window_chars`, or `loop_repeat_threshold` in `config.ason`.
  - For models with unstable default sampling (e.g., greedy loops at default temperature), add a targeted `SamplingOverride` entry in `config.ason` under `runtime.sampling_overrides`.

### 8. ASON parse errors after editing `config.ason`
- **Symptom**: `failed to parse ASON configuration`.
- **Cause**: Missing unsigned integer type suffix or syntax mismatch in ASON v4.
- **Resolution**: Ensure `u16`, `u32`, and `u64` fields retain their suffixes (e.g., `18080_u16`, `32768_u32`, `1073741824_u64`), then verify immediately with `asmb validate-config`.

### 9. Lingering `llama-server` process or stale VRAM usage after `SIGKILL`
- **Symptom**: Normal exit (`Ctrl+C` / completion) terminates `llama-server` automatically via `Drop`, but hard-killing `asmb` (`kill -9`) can leave a child `llama-server` holding GPU VRAM.
- **Resolution**: Check and terminate any stray process before restarting:
  ```bash
  pgrep -a llama-server
  pkill -f llama-server
  ```

### 10. Model fails to load with `unknown model architecture` (outdated `llama.cpp`)
- **Symptom**: `load.succeeded: false` with `tasks_attempted: 0`, and `load.attempts[].error_summary` in `data/runs/<sanitized_model_id>.ason` reports `error loading model: unknown model architecture: '<arch>'` (for example, `inkling2_loop` failing on `llama-server` build `12359` while loading cleanly on newer builds such as `b12776+`).
- **Cause**: Newly released model architectures require a newer `llama.cpp` build than the system `/usr/bin/llama-server`. Because the failure happens immediately while parsing model architecture metadata, every step on the OOM fallback ladder fails identically and the runner marks the report `completed: true` with `load_succeeded: false`.
- **Resolution**:
  1. Upgrade your system `llama.cpp`, **or** temporarily point `llama_cpp.server_bin` in `config.ason` to a newer `llama-server` binary (such as a local build or one bundled with Unsloth Studio / LM Studio).
  2. Re-run **only** the affected model(s) without `--resume` so the failed `.ason` report is overwritten:
     ```bash
     ./target/release/asmb run --config config.ason --model <model_substring>
     ```
  3. Restore `llama_cpp.server_bin` in `config.ason` (if changed temporarily) and run `--resume` once across the full inventory to refresh `data/runs/run_manifest.ason` with all models in ~1 second:
     ```bash
     ./target/release/asmb run --config config.ason --resume
     ```
  (`--resume` automatically skips every model whose `.ason` report already has `completed: true` with a matching `suite_id` and rebuilds `run_manifest.ason` containing the complete model list.)
