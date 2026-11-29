# Implementation Plan

This document tracks the concrete tasks derived from [README.md](README.md). Tasks are organized by phase and remain pending until final confirmation.

## Phase 1: Configuration & GGUF Model Discovery (Rust)

- [x] Design and create an [ASON](https://github.com/hemashushu/ason/blob/main/README.md#5-quick-reference) configuration file specifying:
  - Local GGUF search roots (`~/MODELS/lmstudio/models` two-level layout; `~/MODELS/huggingface/hub` flat layout)
  - `llama.cpp` binary paths, GPU/KV-cache/context loading policy (default full GPU offload, KV-cache quantization, 256K max context cap, OOM fallback strategy)
  - Per-task timeouts, loop-detection thresholds, and per-model recommended sampling overrides (if missing from GGUF metadata)
  - Configurable per-category scoring weights (defaulting to the 9-category weights in `README.md`)
- [x] Implement GGUF model discovery across both directory layouts, handling both single-file and multi-part split GGUF models, and extracting GGUF metadata (parameter count, quantization type, declared context length, file size).
- [x] Implement pre-benchmark deduplication to detect and deduplicate identical models or quantization variants across directories before testing.

> Handoff record: [docs/handoffs/phase-1-to-2.md](docs/handoffs/phase-1-to-2.md) | Docs: [CLI.md](CLI.md) | [BENCHMARK.md](BENCHMARK.md)

## Phase 2: Benchmark Suite, Rubrics & Long-Context Probes

- [x] Finalize the 9 benchmark categories and author the complete question bank in a separate dedicated file with **at least 10 tasks per category** (90+ tasks total), covering knowledge, comprehension/ambiguous intent (including Chinese), multi-turn conversation & state tracking (`ScriptedMultiTurn`), reasoning, cross-platform CLI (emulated PowerShell/Zsh/Bash + unseen CLIs), office/file tasks, safety/instruction following, and basic coding/web creation.
- [x] Define the unified base system prompt applied consistently to all models (plus the structured prompt-based tool-calling addendum used strictly for fallback models without native tool calling).
- [x] Author explicit 0–5 grading rubrics for every task and define automated objective pre-checks (expected file artifacts, command outputs, script results, DOM states) wherever applicable.
- [x] Author the dedicated long-context effective recall probes at **8K**, **16K**, and **32K** tokens.

> Handoff record: [docs/handoffs/phase-2-to-3.md](docs/handoffs/phase-2-to-3.md) | Suite file: [suite/benchmark_suite.ason](suite/benchmark_suite.ason)

## Phase 3: Unified Sandboxed Tool Environment (`x86_64` Linux)

- [x] Build the read-only fixture templates and per-task workspace cloner with `bubblewrap` (`bwrap`) isolation so file tools, controlled CLIs, Python, Node.js, and Playwright share one isolated per-task directory without touching the host filesystem.
- [x] Implement virtual-workspace file read/write tools scoped strictly to the cloned task directory.
- [x] Implement deterministic local mock HTTP web services (in Rust) providing reproducible pages and APIs instead of live internet access.
- [x] Implement the controlled CLI suite covering common commands (`ls`, `find`, `mkdir`, etc.), previously unseen custom CLIs with usage documentation, and simulated cross-platform CLI behavior (Windows PowerShell, macOS Zsh, Linux Bash) without exposing the real host shell.
- [x] Configure `bwrap`-sandboxed Python (`uv`) and Node.js (`fnm`) execution tools operating inside the shared task workspace.
- [x] Integrate [Playwright](https://playwright.dev/) browser automation (via lightweight Node.js/Python helper) targeting only the local mock web services and workspace.

> Handoff record: [docs/handoffs/phase-3-to-4.md](docs/handoffs/phase-3-to-4.md) | Fixtures: [fixtures/](fixtures/)

## Phase 4: `llama.cpp` Benchmark Runner & Telemetry (Rust)

- [x] Implement the sequential `llama.cpp` (`llama-server`) lifecycle controller for `x86_64` Linux (calibrated for AMD RX 6800 16 GB VRAM + 16 GB RAM):
  - Apply consistent loading defaults (full GPU offload, KV-cache quantization, up to 256K context cap) with documented OOM fallback and exact logging of effective load settings (`ctx_loaded`, `offload_mode`, `kv_cache_type`, `load_time_ms`).
  - Log and skip models that fail to load.
- [x] Record model runtime telemetry: on-disk size, load time, idle & peak VRAM/RAM usage, declared context length, effective sampling parameters, thinking-mode status, and native vs. fallback tool-calling support.
- [x] Implement the standardized speed micro-benchmark (warm-up + fixed prompt lengths such as 512 and 4K tokens + fixed decode length) measuring prefill tok/s, TTFT, and decode tok/s.
- [x] Implement the long-context effective recall runner for **8K**, **16K**, and **32K** context lengths.
- [x] Implement the multi-turn agentic & scripted-conversation task runner supporting native OpenAI-compatible tool calling with automatic fallback to prompt-based tool calling, sequential `follow_up_prompts` turns for `ScriptedMultiTurn` tasks, per-task timeouts, and infinite-loop/repetition guards.
- [x] Persist raw model responses, thinking traces, tool calls, per-task TTFT, inference duration, interruption flags, and automated objective pre-check results to structured output files.

> Handoff record: [docs/handoffs/phase-4-to-5.md](docs/handoffs/phase-4-to-5.md)

## Phase 5: Grading & Weighted Score Aggregator (Rust)

- [x] Define the structured score table format combining automated pre-check summaries with post-run 0–5 scores (5 = correct, 0 = incorrect, partial credit in between).
- [x] Implement the score aggregation utility to refresh and compute final weighted total scores and per-category averages from the score table using configurable weights from the ASON config.

> Handoff record: [docs/handoffs/phase-5-to-6.md](docs/handoffs/phase-5-to-6.md) | Score table: [data/scores.ason](data/scores.ason)

## Phase 6: Data Export & Interactive Leaderboard Frontend

- [x] Export a clean, self-contained leaderboard data file (JSON) merging weighted capability scores, category breakdowns, 8K/16K/32K context recall, micro-benchmark speeds, memory/load metrics, and runtime metadata for every model and quantization variant (`docs/data/leaderboard.json` via `lsmb export-leaderboard`).
- [x] Build a static HTML/CSS/JS leaderboard web page (`docs/`) consuming the exported data file:
  - Default ranking by total weighted capability score across all models and quantization variants.
  - Independent, clickable column sorting for all metrics (with active column highlighting), fixed-size square heatmap tiles for categories, and collapsible per-row VRAM/RAM/recall/stability details.
  - Optional filtering (`≤ 8 GB VRAM`, `≤ 12 GB VRAM`, `MoE`, `Dense`), speed toggle (`512p`/`4Kp`), and live category-weight preview without mutating saved data.
