# Local Small Model Benchmark (LSMB)

An evaluation framework and interactive leaderboard for benchmarking compact, locally hosted GGUF language models—primarily in the **4B–9B** parameter range, alongside selected **12B** and **27B** models—using [`llama.cpp`](https://github.com/ggml-org/llama.cpp) for everyday local-agent use on consumer hardware.

## Overview & Goals

This project evaluates how well small open-weight models perform when powering a **local AI agent** for everyday, non-technical users (non-programmers and non-specialists) on home desktops and laptops, without relying on cloud AI providers (such as OpenAI or Anthropic).

Rather than focusing purely on academic benchmarks or software engineering tasks, the benchmark measures both **practical everyday capability** and **real-world local runtime efficiency**, culminating in structured benchmark data and an interactive leaderboard comparing models and their individual quantization variants.

## Target Use Cases & Scoring Categories

The benchmark suite is organized into **9 categories** aligned with everyday consumer workflows (**at least 10 tasks per category**, 90+ tasks total). Default category weights are configurable and intentionally lower for coding/web tasks to match the non-developer audience:

| Category | Scope | Default Weight |
| :--- | :--- | :---: |
| **Everyday Assistance & Communication** | Daily Q&A, advice, casual chat, ambiguous/underspecified intent resolution, and natural bilingual communication (including Chinese). | `1.5` |
| **Multi-Turn Conversation & State Tracking** | Scripted multi-turn user-assistant conversations testing constraint retention, pronoun/error correction, scoped confirmation loops, and iterative artifact updates. | `1.5` |
| **Information Gathering & Synthesis** | Collecting, organizing, and summarizing information from local notes and mock web pages. | `1.5` |
| **Office Productivity** | Creating and editing simple documents, spreadsheets, and slide presentations. | `1.2` |
| **File & Personal Data Organization** | Organizing folders, renaming files, and converting or extracting structured content. | `1.2` |
| **OS & Application Operations** | Routine operating-system and desktop application maintenance, configuration, and troubleshooting. | `1.2` |
| **Cross-Platform CLI & Unfamiliar Tools** | Authoring, executing, and debugging commands across Windows PowerShell, macOS Zsh, and Linux Bash, plus learning previously unseen CLI tools solely from usage docs. | `1.2` |
| **Instruction Following & Safe Behavior** | Clarifying ambiguous requests, avoiding unintended destructive actions, and reporting tool failures accurately instead of hallucinating. | `1.2` |
| **Basic Coding & Web Creation** | Writing lightweight scripts or simple web pages. | `0.6` |

## Hardware Profiles

### Target Consumer Hardware Profile

Model selection and usability interpretation target typical personal computers:

- **System RAM**: 16 GB – 32 GB
- **GPU (Optional)**: Consumer-grade GPU with 8 GB – 24 GB VRAM
- **Processor**: Modern `x86_64` CPU or Apple Silicon

### Reference Benchmark Host

The benchmark runner targets portable `x86_64` Linux and is calibrated for the primary test machine:

- **OS**: `x86_64` Linux (e.g., Arch Linux)
- **GPU**: AMD Radeon RX 6800 (16 GB VRAM)
- **System RAM**: 16 GB

## Evaluation Dimensions & Metrics

### Capability Evaluation (Scored via Benchmark Suite)

Measured across the 9 categories above:

- **General Knowledge**: Everyday factual accuracy and practical awareness.
- **Comprehension & Communication**: Understanding vague or implicit user intent, following instructions, and communicating clearly (including Chinese proficiency).
- **Reasoning**: Logical deduction, multi-step planning, and troubleshooting.
- **Tool Use & Agentic Execution**: Selecting appropriate tools, supplying valid arguments, interpreting outputs, and recovering from errors.

### Runtime, Efficiency & Context Metrics (Recorded Independently)

Tracked alongside capability scores without affecting the primary weighted benchmark score ranking:

- **Model & Runtime Metadata**: On-disk GGUF file size, quantization type, parameter count, effective sampling parameters, thinking-mode status, native vs. prompt-fallback tool-calling support, KV-cache quantization, GPU offload mode, and actual loaded context size.
- **Load Performance**: Model load time and load success/failure status.
- **Memory Consumption**: VRAM and system RAM usage (loaded baseline and peak during inference).
- **Standardized Speed Micro-Benchmark**: Prompt prefill throughput (tok/s), Time to First Token (TTFT), and decode throughput (tok/s) measured at fixed prompt/generation lengths (e.g., 512 and 4K prompt tokens) after warm-up for apples-to-apples comparison.
- **Task-Level Latency**: Actual TTFT and end-to-end inference duration recorded for every benchmark prompt.
- **Context Capacity & Effective Recall**: Declared maximum context window from GGUF metadata, plus dedicated long-context effective recall probes at **8K**, **16K**, and **32K** tokens.
- **Runtime Stability**: Timeout frequency, infinite-loop / repetition interruptions, and malformed tool-call incidents.

## Architecture & Methodology

### Model Discovery & Configuration

- **Supported Format & Engine**: **GGUF only**, executed exclusively via **`llama.cpp`**.
- **Configuration**: Local repository paths, loading policy, timeouts, and category weights are configured via an [ASON](https://github.com/hemashushu/ason/blob/main/README.md#5-quick-reference) file.
- **Discovery & Deduplication**: Scans two local repository layouts:
  - `~/MODELS/lmstudio/models` — two-level nested directory hierarchy
  - `~/MODELS/huggingface/hub` — flat directory structure

  Every quantization variant (including multi-part split GGUF files) is enumerated as a distinct candidate, with pre-run deduplication across repositories.

### Loading, Sampling & Tool-Calling Policy

- **Unified Loading Baseline**: Aims for consistent loading across models—full GPU offload, KV-cache quantization (e.g., `q8_0`), and an upper context cap of **256K** (`min(declared_ctx, 262144)`). When a model or full 256K KV-cache allocation exceeds the 16 GB VRAM / 16 GB RAM envelope, the runner applies a documented fallback (stepping down context or falling back to partial offload) and records the exact effective configuration; models that still fail to load are logged and skipped.
- **Model-Default Sampling & Thinking**: Uses each model's recommended default sampling parameters and enables thinking/reasoning mode by default when supported, logging the exact effective parameters for every run.
- **Native & Fallback Tool Calling**: Uses native OpenAI-compatible function calling whenever supported, and automatically falls back to a prompt-based structured tool-calling protocol for models without native tool-calling support—recording native support status in the results.

### Benchmark Suite & Unified Sandboxed Environment

- **Consistent Prompting**: Every model runs against the same benchmark suite (stored separately) using an identical base system prompt.
- **Unified Per-Task Sandbox**: For each task, the runner clones an isolated temporary workspace from immutable read-only fixture templates and confines execution using Linux sandboxing (`bubblewrap` / `bwrap`). All tools operate against this shared isolated workspace so state changes propagate naturally across tools without ever touching the host filesystem or live internet:
  - **File Read/Write Tools**: Scoped strictly to the task workspace.
  - **Local Mock Web Services**: Deterministic local HTTP endpoints providing reproducible test pages and data.
  - **Controlled CLI Suite**: Emulated common commands (`ls`, `find`, `mkdir`, etc.), previously unseen custom CLI tools with usage documentation, and controlled cross-platform CLI simulation (Windows PowerShell, macOS Zsh, Linux Bash) without exposing the real host shell or requiring virtual machines.
  - **Sandboxed Code Runtimes**: Filesystem-sandboxed Python (via `uv`) and Node.js (via `fnm`) executing inside the shared task workspace.
  - **Browser Automation**: [Playwright](https://playwright.dev/) scoped to the local mock web services and workspace.
- **Fault Tolerance & Raw Capture**: Enforces per-task timeouts and repetition/loop guards to interrupt stalled or looping runs. Saves full raw responses, tool traces, TTFT, inference durations, and automated objective pre-check results for every task.

### Grading & Weighted Scoring

- **Automated Pre-Checks + 0–5 Grading**: Objective verification checks (created files, expected outputs, exit codes, DOM states) are recorded automatically during execution to assist consistent grading. Post-run review assigns each task a **0–5 score** (`5` = fully correct, `0` = incorrect, intermediate scores for partial credit) in a structured score table.
- **Configurable Weight Aggregation**: A scoring utility recalculates and refreshes final model totals from the score table using the category weights defined in config.

### Data-First Interactive Leaderboard

1. **Structured Data Output**: All capability scores, per-category breakdowns, micro-benchmark speeds, context recall scores, and runtime telemetry are exported to structured data files.
2. **Static Web Frontend**: A lightweight web page loads the exported data to display every model and quantization variant—ranked by default on weighted capability score—with clickable sorting across all operational metrics and interactive inspection of trade-offs.

### Implementation Approach

Core infrastructure (ASON configuration, GGUF discovery/deduplication, `llama.cpp` orchestration, micro-benchmarks, sandboxed tool dispatch, mock HTTP services, objective pre-checks, and score aggregation) is written primarily in **Rust**, pragmatically complemented by lightweight Python or Node.js helpers where simpler (e.g., Playwright browser tooling or document inspection), while keeping the entire pipeline portable across `x86_64` Linux.

## Implementation Plan

The phased task checklist extracted from this specification is tracked in [PLAN.md](PLAN.md).
