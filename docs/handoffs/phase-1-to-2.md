# Phase 1 → Phase 2 Handoff

## 1. Phase 1 Deliverables Completed

- **Configuration ([config.ason](file:///home/yang/projects/local-small-model-benchmark/config.ason))**:
  - Uses ASON v4 format parsed via `ason = "4"` (`4.1.1`) and validated in `src/config.rs`.
  - Configured model sources: `lmstudio` (`~/MODELS/lmstudio/models`, `RepoLayout::TwoLevel`) and `huggingface` (`~/MODELS/huggingface/hub`, `RepoLayout::HuggingFaceHub`).
  - Configured `llama.cpp` loading baseline for the RX 6800 (16 GB VRAM) + 16 GB RAM host: `gpu_layers: 999`, `kv_cache_type_k/v: "q8_0"`, `max_context_cap: 262144_u32`, `context_fallback_steps: [131072, 65536, 32768, 16384, 8192]`, `allow_partial_offload_fallback: true`.
  - Configured 8 benchmark category IDs and weights under `scoring.category_weights`.
- **Rust Crate, CLI (`lsmb`) & Usage Documentation**:
  - [Cargo.toml](file:///home/yang/projects/local-small-model-benchmark/Cargo.toml) (`ason = "4"`, `dirs = "7"`), [src/lib.rs](file:///home/yang/projects/local-small-model-benchmark/src/lib.rs), [src/config.rs](file:///home/yang/projects/local-small-model-benchmark/src/config.rs), [src/gguf.rs](file:///home/yang/projects/local-small-model-benchmark/src/gguf.rs), [src/discovery.rs](file:///home/yang/projects/local-small-model-benchmark/src/discovery.rs), [src/main.rs](file:///home/yang/projects/local-small-model-benchmark/src/main.rs).
  - Usage guide: [USAGE.md](file:///home/yang/projects/local-small-model-benchmark/USAGE.md).
  - CLI commands: `lsmb validate-config` and `lsmb discover`.
- **Generated Model Inventory ([data/models_inventory.ason](file:///home/yang/projects/local-small-model-benchmark/data/models_inventory.ason))**:
  - Produced in ASON format by running `lsmb discover --config config.ason` against the real `~/MODELS` directories (readable via `discovery::read_inventory_ason`).

## 2. Host Environment Verified

- **Rust Toolchain**: `rustc 1.100.0`, `cargo 1.100.0`.
- **`llama.cpp`**: `/usr/bin/llama-server` (`1.0.0-dev` build `12359`, commit `b1b770d90d`), `/usr/bin/llama-cli`, `/usr/bin/llama-bench`.
- **GPU Device Detected by `llama-server --list-devices`**: `Vulkan0: AMD Radeon RX 6800 (RADV NAVI21) (16368 MiB, 16319 MiB free)`.
- **Sandbox & Runtime Tools Present**: `/usr/bin/bwrap`, `/usr/bin/uv`, `/usr/bin/fnm`, `/usr/bin/node`, `/usr/bin/python3`.

## 3. Real Inventory Summary (`data/models_inventory.ason`)

- **31 unique model candidates** ready for benchmarking (`0` unreadable files).
- **1 exact duplicate collapsed**: `huggingface` `Qwen3.8-27B-UD-IQ2_S.gguf` matched `lmstudio` `unsloth/Qwen3.8-27B-UD-IQ2_S` by SHA-256 (`identical_sha256`).
- **1 cross-publisher same-quant overlap flagged (both kept)**: `qwen3.5-9b` (`Q4_K_M`) — `lmstudio-community/Qwen3.5-9B-Q4_K_M` (5.24 GiB) vs. `unsloth/Qwen3.5-9B-Q4_K_M` (5.29 GiB).
- **25 auxiliary files excluded**: `mmproj-*` multimodal projectors and `mtp-gemma-4-E4B-it.gguf` (note: `prism-ml/Ternary-Bonsai-2.5-27B-Q2_0-mtp` was verified via GGUF metadata as a full 27.32B `qwen35` model and kept).
- **Architecture & Context Distribution**:
  - Families present: `qwen35`, `qwen35moe`, `gemma4`, `granite`, `lfm2moe`, `gpt-oss`.
  - Parameter range: `3.66B` (`granite-4.2-3b`) up to `34.66B` MoE (`Qwen3.5/3.6-35B-A3B`), with core dense models in 4B–9B, 12B, and 27B.
  - Declared GGUF context windows: `128000` (`lfm2moe`), `131072` (`granite`, `gemma-4-E2B/E4B`, `gpt-oss-20b`), and `262144` (`qwen35`, `qwen35moe`, `gemma-4-12B/26B-A4B`).
  - **Note for Phase 2 & Phase 4**:
    - Every discovered model has `chat_template_mentions_tools = true` in GGUF metadata, though actual native OpenAI-compatible function-calling reliability in `llama-server` still needs runtime probing + fallback support (Phase 4).
    - `gpt-oss-20b` shows `chat_template_mentions_thinking = false` under `<think>`/`enable_thinking` heuristics (it uses OpenAI Harmony reasoning channels), so Phase 2 prompt design and Phase 4 parser/telemetry should handle both `<think>`-style and Harmony/channel-style reasoning outputs cleanly.
    - Notice `10+ GiB` quantizations (`Qwen3.5/3.6-35B-A3B`, `Qwen3.6-27B-UD-IQ2_M`, `LFM2.5-24B-A2B-UD-Q3_K_XL`, `gpt-oss-20b`) plus KV-cache and associated `mmproj` files can approach or exceed 16 GiB VRAM if large contexts are requested; Phase 4's OOM fallback ladder will be essential.

## 4. Contracts Handed Off to Phase 2

1. **Suite Path**: Phase 2 must write the benchmark suite to `suite/benchmark_suite.ason` (matching `paths.suite_file` in `config.ason`).
2. **Exact Category IDs & Weights** (from `config.ason`):
   - `everyday_communication` (`1.5`)
   - `info_gathering` (`1.5`)
   - `office_productivity` (`1.2`)
   - `file_organization` (`1.2`)
   - `os_app_operations` (`1.2`)
   - `cross_platform_cli` (`1.2`)
   - `instruction_safety` (`1.2`)
   - `basic_coding_web` (`0.6`)
   Each category requires **at least 10 tasks** (`80+` tasks total), with `0–5` grading rubrics and automated objective pre-check specs where applicable.
3. **Long-Context Recall Probe Lengths**: `8192`, `16384`, and `32768` tokens (matching `context_probes.lengths` in `config.ason`).
4. **Prompting & Tooling Alignment**: Phase 2 task definitions should avoid hardcoding host paths (use relative sandbox workspace paths and local mock HTTP endpoints) so Phase 3 can implement the exact fixture files and mock services required by the tasks.
