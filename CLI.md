# `asmb` CLI Reference

Reference documentation for the **`asmb`** command-line interface, configuration schema, and generated output files.

> For step-by-step environment setup, reproducible benchmark execution, and troubleshooting, see [BENCHMARK.md](BENCHMARK.md).

## Current Implementation Scope

- **Implemented Subcommands (14 total)**: `validate-config`, `discover`, `validate-suite`, `validate-fixtures`, `sandbox-smoke`, `run`, `init-scores`, `refresh-scores`, `set-score`, `inspect-task`, `export-grading-packets`, `apply-grades`, `grading-status`, and `export-leaderboard`.

## Invocation & Global Options

Run `asmb` either via Cargo or directly from the compiled binary (`target/debug/asmb` or `target/release/asmb`):

```bash
asmb [GLOBAL_OPTIONS] <COMMAND> [COMMAND_OPTIONS]
cargo run --release --bin asmb -- <COMMAND> [COMMAND_OPTIONS]
```

Global options:
- `-h`, `--help`: Print help information (works globally and on every subcommand).
- `-V`, `--version`: Print the `asmb` binary version.

## Subcommands

### 1. `validate-config`

Loads and validates the ASON configuration file syntax and semantic invariants (non-empty `model_sources`, unique source names and category IDs, positive weights, strictly descending `context_fallback_steps`, positive timeouts/limits), then prints a summary.

```bash
asmb validate-config [--config <PATH>]
```

| Option | Default | Description |
| :--- | :--- | :--- |
| `--config <PATH>` | `config.ason` | Path to the ASON configuration file. |

---

### 2. `discover`

Scans all configured local GGUF repositories (`TwoLevel` and `HuggingFaceHub` layouts), parses GGUF v2/v3 headers and tensor tables, excludes auxiliary files (`mmproj-*`, `mtp-*`, metadata-marked projectors) and any model IDs listed in `excluded_models.ason` (silently, before deduplication/overlap reporting), pairs `mmproj` and associated draft/MTP companion files, detects model capabilities (`has_vision`, `has_audio`, `supports_native_mtp`, `has_draft_model`, `supports_reasoning`, `supports_tool_calling`), groups multi-part split shards, deduplicates identical symlink targets and SHA-256-identical files, flags cross-publisher same-quant overlaps, prints a summary table, and writes the inventory ASON file.

```bash
asmb discover [--config <PATH>] [--output <PATH>] [--excluded-models <PATH>]
```

| Option | Default | Description |
| :--- | :--- | :--- |
| `--config <PATH>` | `config.ason` | Path to the ASON configuration file. |
| `--output <PATH>` | `paths.inventory_file` (`data/models_inventory.ason`) | Override output path for the generated inventory ASON. |
| `--excluded-models <PATH>` | `paths.excluded_models_file` (`excluded_models.ason`) | Override path to the excluded model IDs ASON file. |

---

### 3. `validate-suite`

Loads and validates the benchmark suite ASON against configuration invariants (18 categories across 3 tiers totaling 180 tasks matching `scoring.category_weights`, at least 10 tasks per category, canonical 10-tool catalog, workspace-relative paths, `http://mock.local/...`-only URLs, complete 0–5 rubrics, and `8192`/`16384`/`32768` context probes) and prints coverage statistics.

```bash
asmb validate-suite [--config <PATH>] [--suite <PATH>]
```

| Option | Default | Description |
| :--- | :--- | :--- |
| `--config <PATH>` | `config.ason` | Path to the ASON configuration file. |
| `--suite <PATH>` | `paths.suite_file` (`suite/benchmark_suite.ason`) | Override path to the benchmark suite ASON file. |

---

### 4. `validate-fixtures`

Verifies that every `fixture_id` (66 templates) and `mock_endpoints` URL (14 endpoints) referenced in the benchmark suite exists under `fixtures/` and returns the expected HTTP status in `MockHttpServer` (including `503` for `/api/weather-broken` and `404` for `/api/prices/item-b`).

```bash
asmb validate-fixtures [--config <PATH>] [--suite <PATH>] [--fixtures-dir <PATH>]
```

| Option | Default | Description |
| :--- | :--- | :--- |
| `--config <PATH>` | `config.ason` | Path to the ASON configuration file. |
| `--suite <PATH>` | `paths.suite_file` (`suite/benchmark_suite.ason`) | Override path to the benchmark suite ASON file. |
| `--fixtures-dir <PATH>` | `fixtures` | Root directory containing read-only fixture templates. |

---

### 5. `sandbox-smoke`

Runs an end-to-end verification across `TaskWorkspace` cloning, `bubblewrap` (`bwrap`) isolation, all 10 canonical tools (`read_file`, `write_file`, `list_dir`, `move_file`, `delete_file`, `run_cli` across `bash`/`zsh`/`powershell`, `http_get`, `run_python`, `run_node`, `browser_action`), unseen custom CLIs (`notebox`), `MockHttpServer`, Playwright + Google Chrome, and `evaluate_pre_checks`.

```bash
asmb sandbox-smoke [--fixtures-dir <PATH>]
```

| Option | Default | Description |
| :--- | :--- | :--- |
| `--fixtures-dir <PATH>` | `fixtures` | Root directory containing read-only fixture templates. |

---

### 6. `run`

Sequentially benchmarks ready models from the discovered inventory via `llama-server`:
1. Evaluates pre-flight VRAM headroom (`vram_reserve_bytes`, default `1 GiB`) and launches Phase A (`-np 1`) along the pure-GPU fallback ladder (`32K/f16 → 16K/f16 → 8K/f16 → 8K/q8_0`, or optional `PartialGpu`/`CpuOnly` if enabled; otherwise logs oversized models to `data/vram_skipped_models.ason` and skips), adding `--no-mmproj` when `disable_multimodal: true` and falling back automatically to a free ephemeral port if the configured port is busy.
2. Samples Linux VRAM, system RAM, and `llama-server` RSS (`pre_load`, `idle_loaded`, `peak`) during the clean `-np 1` baseline phase.
3. Probes native OpenAI `tool_calls` support (attempting a fast non-thinking probe first when thinking is enabled, with automatic standard fallback) and switches automatically to the prompt-based `<tool_call>` protocol when unsupported.
4. Executes the standardized single-slot speed micro-benchmark (`512` and `4096` prompt tokens).
5. Calibrates (via linear-jump `/tokenize`) and evaluates the 8K / 16K / 32K long-context effective recall probes.
6. Runs capability tasks (including `ScriptedMultiTurn` follow-ups) inside isolated per-task sandboxes — automatically reloading in Phase B with `-np N` (`N <= runtime.max_parallel_tasks`, `slot_ctx = min(ctx_loaded, 16384)`, preserving `1 GiB` VRAM headroom and stepping down automatically on post-load VRAM guard/offload) when VRAM permits, capping concurrent Playwright `browser_action` tasks at `2`, applying moderate per-slot timeout scaling, grouping tasks by `allowed_tools` for KV prefix-cache reuse, restoring exact suite order in reports, and enforcing turn timeouts, text-repetition loop guards (exempting benign Markdown/table formatting up to 256 chars), and repeated tool-call loop guards.
7. Optionally executes the post-task speculative decoding benchmark (`[spec-bench]` at `512` prompt tokens for native MTP or paired draft models), evaluates objective pre-checks, and persists per-model ASON reports (`*.ason`) and `run_manifest.ason` atomically.

```bash
asmb run [OPTIONS]
```

| Option | Default | Description |
| :--- | :--- | :--- |
| `--config <PATH>` | `config.ason` | Path to the ASON configuration file. |
| `--inventory <PATH>` | `paths.inventory_file` | Override discovered model inventory ASON path. |
| `--excluded-models <PATH>` | `paths.excluded_models_file` (`excluded_models.ason`) | Override path to the excluded model IDs ASON file (silently omitted from runs and reports). |
| `--suite <PATH>` | `paths.suite_file` | Override benchmark suite ASON path. |
| `--fixtures-dir <PATH>` | `fixtures` | Root directory containing read-only fixture templates. |
| `--results-dir <PATH>` | `paths.results_dir` (`data/runs`) | Directory where per-model ASON reports and `run_manifest.ason` are written. |
| `--model <SUBSTR>` | *(all ready)* | Filter models by case-insensitive substring against `id` or `model_stem`. Repeatable. |
| `--task <SUBSTR>` | *(all tasks)* | Filter tasks by case-insensitive substring against `task.id`. Repeatable. |
| `--category <CAT_ID>` | *(all categories)* | Filter tasks by exact `category_id` (case-insensitive). Repeatable. |
| `--probe <SUBSTR>` | *(all probes)* | Filter long-context probes by substring against `probe.id`. Repeatable. |
| `--skip-micro-bench` | `false` | Skip the standardized speed micro-benchmark. |
| `--skip-speculative-bench` | `false` | Skip the optional speculative decoding (MTP/draft) speed comparison. |
| `--skip-context-probes` | `false` | Skip the 8K / 16K / 32K long-context recall probes. |
| `--skip-tasks` | `false` | Skip capability benchmark tasks. |
| `--resume` | `false` | Skip models whose `<results_dir>/<sanitized_model_id>.ason` already exists with `completed: true` and a matching `suite_id`. |
| `--dry-run` | `false` | Print matched models, capability tags, thinking defaults, VRAM-aware OOM fallback plans, and planned parallel task slots (`task_slots=<N>@<slot_ctx>`) without launching `llama-server`. |
| `--max-parallel-tasks <N>` | `runtime.max_parallel_tasks` (`4`) | Override `runtime.max_parallel_tasks` (`1` = strict serial execution). |

#### Quick Examples

```bash
# Dry-run across all discovered models
asmb run --dry-run

# Debug one 4B model on one probe and two tasks (strictly serial)
asmb run \
  --model unsloth/gemma-4-E4B-it-UD-Q4_K_XL \
  --probe ctx_8k_multi_needle_en \
  --task bc_02_explicit_appointment_summary \
  --task cli_05_unseen_cli_notebox_basics \
  --max-parallel-tasks 1

# Run all models and resume past any completed reports
asmb run --config config.ason --resume
```

---

### 7. `init-scores`

Builds or merges the Phase 5 grading score table (`data/scores.ason`) from `data/runs/run_manifest.ason` and per-model `.ason` reports, combining automated objective pre-check summaries with `0..=5` grading slots. Preserves existing `Manual` and `RubricReviewed` scores and notes on merge.

```bash
asmb init-scores [OPTIONS]
```

| Option | Default | Description |
| :--- | :--- | :--- |
| `--config <PATH>` | `config.ason` | Path to the ASON configuration file. |
| `--suite <PATH>` | `paths.suite_file` | Override benchmark suite ASON path. |
| `--results-dir <PATH>` | `paths.results_dir` (`data/runs`) | Directory containing Phase 4 `.ason` reports and `run_manifest.ason`. |
| `--output <PATH>` | `paths.scores_file` (`data/scores.ason`) | Output score table path. |
| `--seed-from-prechecks` | `false` | Seed `Ungraded` tasks with deterministic `0.5`-rounded baseline scores from objective pre-checks. |
| `--overwrite-baseline` | `false` | Re-seed existing `PreCheckBaseline` entries as well (never overwrites `Manual` or `RubricReviewed`). |

---

### 8. `refresh-scores`

Reloads `data/scores.ason`, validates all score invariants, recalculates per-category averages, weighted total scores, and model rankings using the current `scoring.category_weights` in `config.ason`, saves atomically, and prints the ranked summary table.

```bash
asmb refresh-scores [--config <PATH>] [--scores <PATH>] [--suite <PATH>] [--print-categories]
```

| Option | Default | Description |
| :--- | :--- | :--- |
| `--config <PATH>` | `config.ason` | Path to the ASON configuration file. |
| `--scores <PATH>` | `paths.scores_file` (`data/scores.ason`) | Override score table path. |
| `--suite <PATH>` | `paths.suite_file` | Override suite path for task/category cross-validation. |
| `--print-categories` | `false` | Print per-category mean score breakdowns under every model. |

---

### 9. `set-score`

Assigns or updates a `0.0..=max_score_per_task` grade (`GradeSource::Manual`) for a single `(model, task)` pair in `data/scores.ason` and immediately refreshes weighted totals.

```bash
asmb set-score --model <QUERY> --task <TASK_ID> --score <0..5> [--notes <TEXT>]
```

| Option | Default | Description |
| :--- | :--- | :--- |
| `--config <PATH>` | `config.ason` | Path to the ASON configuration file. |
| `--scores <PATH>` | `paths.scores_file` (`data/scores.ason`) | Override score table path. |
| `--model <QUERY>` | *(required)* | Exact `model_id` or unique case-insensitive substring. |
| `--task <TASK_ID>` | *(required)* | Exact task ID (e.g., `mt_05_scoped_delete_confirmation_loop`). |
| `--score <FLOAT>` | *(required)* | Assigned score in `0.0..=5.0`. |
| `--notes <TEXT>` | *(preserve existing)* | Optional reviewer notes recorded on the task entry. |

---

### 10. `inspect-task`

Displays a task's user/follow-up prompts, explicit `0–5` grading rubric anchors, the model's `final_response`, tool execution trace, automated pre-check pass/fail details, and current `data/scores.ason` entry for fast post-run review.

```bash
asmb inspect-task --model <QUERY> --task <TASK_ID>
```

| Option | Default | Description |
| :--- | :--- | :--- |
| `--config <PATH>` | `config.ason` | Path to the ASON configuration file. |
| `--suite <PATH>` | `paths.suite_file` | Override benchmark suite ASON path. |
| `--results-dir <PATH>` | `paths.results_dir` (`data/runs`) | Override Phase 4 reports directory. |
| `--scores <PATH>` | `paths.scores_file` (`data/scores.ason`) | Override score table path. |
| `--model <QUERY>` | *(required)* | Exact `model_id` or unique case-insensitive substring. |
| `--task <TASK_ID>` | *(required)* | Exact task ID to inspect. |

---

### 11. `export-grading-packets`

Exports compact per-task ASON grading packets (`data/grading_packets/<task_id>.ason`), a safe progress index (`index.ason`), and a separate un-blinding map (`mapping.ason`) for BYOA LLM-as-a-Judge grading (see [GRADING.md](GRADING.md)). By default, candidate identities (`cand_01..cand_NN`) are anonymized and independently shuffled per task, and tasks already marked `Manual` or `RubricReviewed` in `data/scores.ason` are skipped.

```bash
asmb export-grading-packets [--output-dir <DIR>] [--category <CAT>] [--task <TASK_SUBSTR>] [--no-blind] [--include-reviewed]
```

| Option | Default | Description |
| :--- | :--- | :--- |
| `--config <PATH>` | `config.ason` | Path to the ASON configuration file. |
| `--suite <PATH>` | `paths.suite_file` | Override benchmark suite ASON path. |
| `--results-dir <PATH>` | `paths.results_dir` (`data/runs`) | Override Phase 4 reports directory. |
| `--scores <PATH>` | `paths.scores_file` (`data/scores.ason`) | Override score table path used to skip reviewed entries. |
| `--output-dir <PATH>` | `data/grading_packets` | Directory for `<task_id>.ason`, `index.ason`, and `mapping.ason`. |
| `--category <CAT>` | *(all categories)* | Restrict export to exact category IDs (repeatable). |
| `--task <SUBSTR>` | *(all tasks)* | Restrict export to matching task IDs (repeatable). |
| `--no-blind` | `false` | Disable per-task anonymization/shuffling and use real `model_id` labels. |
| `--include-reviewed` | `false` | Include entries already graded as `Manual` or `RubricReviewed`. |

---

### 12. `apply-grades`

Validates and batch-applies ASON rubric grade files (`{ grades: [ { task_id, candidate_id, score, notes } ] }`) back into `data/scores.ason`, resolving anonymized `cand_XX` IDs via `mapping.ason`, setting `GradeSource::RubricReviewed`, preserving `GradeSource::Manual` entries unless `--overwrite-manual` is passed, and refreshing weighted rankings atomically.

```bash
asmb apply-grades --input <PATH_OR_DIR> [--input ...] [--mapping <PATH>] [--overwrite-manual]
```

| Option | Default | Description |
| :--- | :--- | :--- |
| `--config <PATH>` | `config.ason` | Path to the ASON configuration file. |
| `--scores <PATH>` | `paths.scores_file` (`data/scores.ason`) | Override score table path. |
| `--suite <PATH>` | `paths.suite_file` | Override suite path for validation. |
| `--mapping <PATH>` | `data/grading_packets/mapping.ason` (if present) | Un-blinding map resolving `cand_XX` to `model_id`. |
| `--input <PATH>` | *(required, repeatable)* | Batch `.ason` file or directory of `.ason` batch files. |
| `--overwrite-manual` | `false` | Allow overwriting entries previously marked `GradeSource::Manual`. |

---

### 13. `grading-status`

Reports rubric review coverage across `data/scores.ason` (`RubricReviewed`, `Manual`, `PreCheckBaseline`, `Ungraded`), per-category review percentages, and any remaining pending tasks.

```bash
asmb grading-status [--config <PATH>] [--scores <PATH>] [--verbose]
```

| Option | Default | Description |
| :--- | :--- | :--- |
| `--config <PATH>` | `config.ason` | Path to the ASON configuration file. |
| `--scores <PATH>` | `paths.scores_file` (`data/scores.ason`) | Override score table path. |
| `--verbose` | `false` | Print every remaining pending task ID regardless of count. |

---

### 14. `export-leaderboard`

Merges `data/scores.ason`, `suite/benchmark_suite.ason`, `config.ason`, and Phase 4 telemetry from `data/runs/*.ason` (micro-benchmarks, VRAM/RAM peaks, 8K/16K/32K effective recall, and stability counters) into `docs/data/leaderboard.json` for the static web leaderboard.

```bash
asmb export-leaderboard [--config <PATH>] [--suite <PATH>] [--results-dir <PATH>] [--scores <PATH>] [--output <PATH>]
```

| Option | Default | Description |
| :--- | :--- | :--- |
| `--config <PATH>` | `config.ason` | Path to the ASON configuration file. |
| `--suite <PATH>` | `paths.suite_file` | Override benchmark suite ASON path. |
| `--results-dir <PATH>` | `paths.results_dir` (`data/runs`) | Override Phase 4 reports directory. |
| `--scores <PATH>` | `paths.scores_file` (`data/scores.ason`) | Override score table path. |
| `--output <PATH>` | `paths.leaderboard_data_file` (`docs/data/leaderboard.json`) | Override JSON output path. |

---

## Configuration (`config.ason`)

All repository roots, `llama.cpp` loading policies, runtime guardrails, and scoring weights live in [config.ason](config.ason) using [ASON](https://github.com/hemashushu/ason/blob/main/README.md#5-quick-reference).

- `model_sources`: Repository list (`name`, `path` supporting `~/`, `layout`: `RepoLayout::TwoLevel` or `RepoLayout::HuggingFaceHub`).
- `llama_cpp`: `server_bin`, `cli_bin`, `bench_bin`, `host`, `port`, `gpu_layers`, `kv_cache_type_k`, `kv_cache_type_v`, `kv_cache_fallback_type_k`, `kv_cache_fallback_type_v`, `max_context_cap`, `context_fallback_steps`, `allow_partial_offload_fallback`, `vram_reserve_bytes`, `vram_budget_override_bytes`, `disable_multimodal`, `enable_speculative_benchmark`, `flash_attn`, `extra_args`, `extra_env`.
- `runtime`: `task_timeout_secs`, `turn_timeout_secs`, `load_timeout_secs`, `max_turns_per_task` (`16_u32`), `max_tokens_per_turn` (`4096_u32`), `thinking_max_tokens_per_turn` (`8192_u32`), `max_parallel_tasks` (`4_u32`, `1` = strict serial), `loop_repeat_window_chars`, `loop_repeat_threshold`, `enable_thinking_by_default`, `sampling_overrides` (each entry matches `model_pattern` via wildcard `*` or substring and can override `temperature`, `top_p`, `top_k`, `min_p`, `repeat_penalty`, and `enable_thinking`).
- `micro_benchmark`: `prompt_lengths` (`512_u32`, `4096_u32`), `decode_tokens` (`256_u32`), `warmup_runs`, `measured_runs`.
- `context_probes`: `lengths` (`8192_u32`, `16384_u32`, `32768_u32`).
- `paths`: `inventory_file`, `excluded_models_file`, `vram_skipped_models_file`, `suite_file`, `results_dir`, `scores_file`, `leaderboard_data_file`.
- `scoring`: `max_score_per_task` (`5.0`) and 18 `category_weights` across 3 tiers.

### Model Exclusion List (`excluded_models.ason`)

To silently exclude specific model IDs (`<publisher>/<model_stem>`) from discovery, benchmark runs, manifests, and reports (as if they did not exist), list them in [excluded_models.ason](excluded_models.ason):

```ason
{
    excluded_model_ids: [
        "unsloth/gpt-oss-20b-Q2_K"
        "unsloth/Qwen3.6-35B-A3B-UD-IQ2_XXS"
    ]
}
```

> **ASON numeric type suffixes**: Unsigned integers require explicit suffixes (`18080_u16`, `262144_u32`, `300_u64`). Plain integers deserialize as `i32` and decimals as `f64`.

## Output Files

> All persisted benchmark records (`data/models_inventory.ason`, `data/runs/*.ason`, `data/runs/run_manifest.ason`, and Phase 5 `data/scores.ason`) use the ASON format. JSON is used exclusively when exporting the Phase 6 static web leaderboard (`docs/data/leaderboard.json`).

- **`data/models_inventory.ason`** (from `discover`): `generated_at_unix_secs`, `sources_scanned`, deduplicated `models` (quantization, size, exact parameter count, architecture, declared `context_length`, split shard completeness, associated `mmproj` and `associated_draft_models` files, template tool/thinking hints, and detected `capabilities`), `exact_duplicates`, `same_quant_overlaps`, `excluded_auxiliary_files`, and `unreadable_files`.
- **`data/vram_skipped_models.ason`** (from `run`): Records models skipped by the pre-flight or post-load VRAM guard (`model_id`, `reason`, estimated bytes, and per-step breakdowns); automatically excluded from `init-scores` and `export-leaderboard`.
- **`data/runs/<sanitized_model_id>.ason`** (from `run`, where `/`, `\`, `:` become `__` and spaces become `_`): Full per-model `ModelRunReport` containing static model metadata, `load` attempt history, `runtime` telemetry (effective sampling, thinking state, native vs. fallback tool calling, single-slot `pre_load`/`idle_loaded`/`peak` VRAM & RAM in `runtime.memory`, and Phase B `runtime.task_execution` with `parallel_slots`, `slot_ctx`, `total_ctx`, and reloaded-phase `memory`), `micro_benchmark` speeds, optional `speculative_benchmark` speeds, `context_probes` + `context_recall_summary`, all `tasks` (turn-by-turn transcripts, thinking traces, tool traces, latency, automated `pre_checks`), and `stability` counters.
- **`data/runs/run_manifest.ason`** (from `run`): Index of all processed or resumed model reports (`model_id`, `report_file`, `completed`, `load_succeeded`, `tasks_completed`, `tasks_attempted`).
- **`data/scores.ason`** (from `init-scores` / `refresh-scores` / `set-score` / `apply-grades`): Structured `ScoreTable` containing `category_weights` snapshot, ranked `models` (`weighted_total_score`, `max_weighted_score`, `weighted_average_score`, `weighted_pct`, `category_scores`), and per-task rows (`pre_check_summary`, `suggested_score`, `score`, `grade_source`, `notes`).
- **`docs/data/leaderboard.json`** (from `export-leaderboard`): Self-contained JSON export consumed by the GitHub Pages frontend (`docs/index.html`, where the leaderboard table surfaces scores, tiers/categories, speeds/`speculative_benchmark`, VRAM/RAM, 8K/16K/32K recall, and the **Task Failures** column group for `Timeout`, `Loop`, and `MaxTurns`).
