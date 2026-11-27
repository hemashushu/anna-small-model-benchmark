# Usage Guide (`lsmb`)

This guide covers how to build, configure, and run the **`lsmb`** (`local-small-model-benchmark`) CLI tool.

> **Current Implementation Scope**: Phases 1, 2, and 3 are implemented (`validate-config`, `discover`, `validate-suite`, `validate-fixtures`, and `sandbox-smoke`). Later phases will add the `llama.cpp` benchmark runner, grading/scoring aggregation, and leaderboard generation commands.

## Prerequisites

- **Rust toolchain**: `rustc` and `cargo` (edition 2024).
- **Local GGUF models**: Stored in either an LM Studio directory (`TwoLevel` layout) and/or a Hugging Face Hub cache (`HuggingFaceHub` layout).
- **Sandboxed Tool Environment (`x86_64` Linux)**:
  - `bubblewrap` (`bwrap`), `bash`, `zsh`, `uv`, `python3`, `fnm`/`node`, and `/usr/bin/google-chrome-stable`.
  - Install the Playwright helper dependency once before running browser tasks or `sandbox-smoke`:
    ```bash
    npm install --prefix tools/browser_helper
    ```
- **`llama.cpp` runtime** (for upcoming Phase 4 execution): `llama-server`, `llama-cli`, `llama-bench`.

## Building

Build the debug or release binary with Cargo:

```bash
# Debug build
cargo build --bin lsmb

# Release build (recommended for general use)
cargo build --release --bin lsmb
```

Compiled binaries are located at `target/debug/lsmb` or `target/release/lsmb`. You can also invoke commands directly via `cargo run -- <subcommand>`.

## Configuration (`config.ason`)

All repository paths, `llama.cpp` loading policy, runtime limits, and category scoring weights live in [config.ason](config.ason) using the [ASON](https://github.com/hemashushu/ason/blob/main/README.md#5-quick-reference) format.

Key sections in `config.ason`:

- `model_sources`: List of local repositories to scan (`name`, `path` supporting `~/`, and `layout`: `RepoLayout::TwoLevel` or `RepoLayout::HuggingFaceHub`).
- `llama_cpp`: Binary paths (`server_bin`, `cli_bin`, `bench_bin`), bind host/port, GPU offload (`gpu_layers: 999`), KV-cache quantization (`q8_0`), `max_context_cap` (`262144_u32`), `context_fallback_steps`, and `allow_partial_offload_fallback`.
- `runtime`: Task/turn/load timeouts, turn & token limits, repetition loop guards, thinking defaults, and optional per-model sampling overrides.
- `micro_benchmark` & `context_probes`: Standardized speed test lengths (`512`, `4096`) and long-context recall probe lengths (`8192`, `16384`, `32768`).
- `paths`: Locations for generated artifacts (`inventory_file`, `suite_file`, `results_dir`, `scores_file`, `leaderboard_data_file`).
- `scoring`: Task score ceiling (`5.0`) and the 9 configurable category weights.

> **Note on ASON numeric types**: ASON is strongly typed—unsigned integers (`u16`, `u32`, `u64`) require explicit type suffixes such as `18080_u16`, `262144_u32`, and `300_u64`. Plain integers default to `i32` and plain decimals default to `f64`.

## Commands

### 1. Validate Configuration

Validates ASON syntax and semantic invariants (non-empty sources, unique category IDs, positive weights, strictly descending context fallback steps, positive timeouts) and prints a summary:

```bash
lsmb validate-config --config config.ason
```

Options:
- `--config <PATH>`: Path to the ASON configuration file (defaults to `config.ason`).

### 2. Discover & Deduplicate Local GGUF Models

Scans all configured model repositories, parses GGUF v2/v3 headers and tensor tables, filters auxiliary files (`mmproj-*`, `mtp-*`), groups multi-part split GGUF shards, collapses exact duplicates (identical canonical symlink targets or identical SHA-256 checksums on same-size files), flags cross-publisher same-quant overlaps, prints a summary table, and writes the inventory in ASON format:

```bash
lsmb discover --config config.ason
```

Options:
- `--config <PATH>`: Path to the ASON configuration file (defaults to `config.ason`).
- `--output <PATH>`: Override the output path (defaults to `paths.inventory_file`, i.e., `data/models_inventory.ason`).

### 3. Validate Benchmark Suite

Validates the ASON benchmark suite (`suite/benchmark_suite.ason`) against structural, path-safety, rubric, and configuration alignment invariants (9 categories, >=10 tasks per category, canonical tool catalog, mock-only URLs, and 8K/16K/32K long-context probes) and prints a coverage summary:

```bash
lsmb validate-suite --config config.ason
```

Options:
- `--config <PATH>`: Path to the ASON configuration file (defaults to `config.ason`).
- `--suite <PATH>`: Override the suite path (defaults to `paths.suite_file`, i.e., `suite/benchmark_suite.ason`).

### 4. Validate Fixtures & Mock HTTP Endpoints

Verifies that every `fixture_id` (62 total) and `mock_endpoints` URL (14 total) referenced in `suite/benchmark_suite.ason` exists under `fixtures/` and responds with the expected HTTP status in `MockHttpServer`:

```bash
lsmb validate-fixtures --config config.ason
```

Options:
- `--config <PATH>`: Path to the ASON configuration file (defaults to `config.ason`).
- `--suite <PATH>`: Override the suite path (defaults to `paths.suite_file`).
- `--fixtures-dir <PATH>`: Override the fixture templates directory (defaults to `fixtures`).

### 5. Run Sandboxed Environment Smoke Check

Exercises `TaskWorkspace` cloning, `bwrap` isolation, all 10 canonical tools (`read_file`, `write_file`, `list_dir`, `move_file`, `delete_file`, `run_cli` across `bash`/`zsh`/`powershell`, `http_get`, `run_python`, `run_node`, `browser_action`), unseen custom CLIs (`notebox`), `MockHttpServer`, Playwright + Chrome, and `evaluate_pre_checks`:

```bash
lsmb sandbox-smoke
```

## Output Files

- **`data/models_inventory.ason`**: Generated by `lsmb discover`. Contains:
  - `generated_at_unix_secs`: Generation timestamp.
  - `sources_scanned`: Scan counts per configured source.
  - `models`: Deduplicated GGUF candidates with extracted quantization, file size, exact parameter count, architecture, declared `context_length`, split shard status, associated `mmproj` paths, and chat-template tool/thinking hints.
  - `exact_duplicates`: Collapsed symlink-identical or SHA-256-identical duplicates.
  - `same_quant_overlaps`: Distinct publisher builds sharing the same normalized model name and quantization (both kept for comparison).
  - `excluded_auxiliary_files`: Filtered non-LLM GGUFs (e.g., multimodal projectors).
  - `unreadable_files`: Any corrupt or unreadable `.gguf` files encountered.

## Development & Validation

Run the full Rust quality and test suite:

```bash
cargo fmt --all -- --check
cargo check --workspace --all-targets
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
```
