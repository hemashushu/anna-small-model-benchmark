# `ldb` CLI Reference

Reference documentation for the **`ldb`** (`local-desk-bench`) command-line interface, configuration schema, and generated output files.

> For step-by-step environment setup, reproducible benchmark execution, and troubleshooting, see [BENCHMARK.md](BENCHMARK.md).

## Current Implementation Scope

- **Implemented Subcommands (14 total)**: `validate-config`, `discover`, `validate-suite`, `validate-fixtures`, `sandbox-smoke`, `run`, `init-scores`, `refresh-scores`, `set-score`, `inspect-task`, `export-grading-packets`, `apply-grades`, `grading-status`, and `export-leaderboard`.

## Invocation & Global Options

Run `ldb` either via Cargo or directly from the compiled binary (`target/debug/ldb` or `target/release/ldb`):

```bash
ldb [GLOBAL_OPTIONS] <COMMAND> [COMMAND_OPTIONS]
cargo run --release --bin ldb -- <COMMAND> [COMMAND_OPTIONS]
```

Global options:
- `-h`, `--help`: Print help information (works globally and on every subcommand).
- `-V`, `--version`: Print the `ldb` binary version.

## Subcommands

### 1. `validate-config`

Loads and validates the ASON configuration file syntax and semantic invariants (non-empty `model_sources`, unique source names and category IDs, positive weights, strictly descending `context_fallback_steps`, positive timeouts/limits), then prints a summary.

```bash
ldb validate-config [--config <PATH>]
```

| Option | Default | Description |
| :--- | :--- | :--- |
| `--config <PATH>` | `config.ason` | Path to the ASON configuration file. |

---

### 2. `discover`

Scans all configured local GGUF repositories (`TwoLevel` and `HuggingFaceHub` layouts), parses GGUF v2/v3 headers and tensor tables, excludes auxiliary files (`mmproj-*`, `mtp-*`, metadata-marked projectors) and any model IDs listed in `excluded_models.ason` (silently, before deduplication/overlap reporting), groups multi-part split shards, deduplicates identical symlink targets and SHA-256-identical files, flags cross-publisher same-quant overlaps, prints a summary table, and writes the inventory ASON file.

```bash
ldb discover [--config <PATH>] [--output <PATH>] [--excluded-models <PATH>]
```

| Option | Default | Description |
| :--- | :--- | :--- |
| `--config <PATH>` | `config.ason` | Path to the ASON configuration file. |
| `--output <PATH>` | `paths.inventory_file` (`data/models_inventory.ason`) | Override output path for the generated inventory ASON. |
| `--excluded-models <PATH>` | `paths.excluded_models_file` (`excluded_models.ason`) | Override path to the excluded model IDs ASON file. |

---

### 3. `validate-suite`

Loads and validates the benchmark suite ASON against configuration invariants (9 categories matching `scoring.category_weights`, at least 10 tasks per category, canonical 10-tool catalog, workspace-relative paths, `http://mock.local/...`-only URLs, complete 0–5 rubrics, and `8192`/`16384`/`32768` context probes) and prints coverage statistics.

```bash
ldb validate-suite [--config <PATH>] [--suite <PATH>]
```

| Option | Default | Description |
| :--- | :--- | :--- |
| `--config <PATH>` | `config.ason` | Path to the ASON configuration file. |
| `--suite <PATH>` | `paths.suite_file` (`suite/benchmark_suite.ason`) | Override path to the benchmark suite ASON file. |

---

### 4. `validate-fixtures`

Verifies that every `fixture_id` (62 templates) and `mock_endpoints` URL (14 endpoints) referenced in the benchmark suite exists under `fixtures/` and returns the expected HTTP status in `MockHttpServer` (including `503` for `/api/weather-broken` and `404` for `/api/prices/item-b`).

```bash
ldb validate-fixtures [--config <PATH>] [--suite <PATH>] [--fixtures-dir <PATH>]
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
ldb sandbox-smoke [--fixtures-dir <PATH>]
```

| Option | Default | Description |
| :--- | :--- | :--- |
| `--fixtures-dir <PATH>` | `fixtures` | Root directory containing read-only fixture templates. |

---

### 6. `run`

Sequentially benchmarks ready models from the discovered inventory via `llama-server`:
1. Launches `llama-server` using the OOM fallback ladder (`ctx_loaded` step-down, optional `PartialGpu`/`CpuOnly`) and automatic free-port fallback if the configured port is busy.
2. Samples Linux VRAM, system RAM, and `llama-server` RSS (`pre_load`, `idle_loaded`, `peak`).
3. Probes native OpenAI `tool_calls` support and switches automatically to the prompt-based `<tool_call>` protocol when unsupported.
4. Executes the standardized speed micro-benchmark (`512` and `4096` prompt tokens).
5. Calibrates and evaluates the 8K / 16K / 32K long-context effective recall probes.
6. Runs capability tasks (including `ScriptedMultiTurn` follow-ups) inside isolated per-task sandboxes with timeouts and repetition-loop guards, then runs objective pre-checks and persists JSON reports atomically.

```bash
ldb run [OPTIONS]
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
| `--skip-context-probes` | `false` | Skip the 8K / 16K / 32K long-context recall probes. |
| `--skip-tasks` | `false` | Skip capability benchmark tasks. |
| `--resume` | `false` | Skip models whose `<results_dir>/<sanitized_model_id>.ason` already exists with `completed: true`. |
| `--dry-run` | `false` | Print matched models, thinking defaults, and OOM fallback plan sizes without launching `llama-server`. |

#### Quick Examples

```bash
# Dry-run across all discovered models
ldb run --dry-run

# Debug one 4B model on one probe and two tasks
ldb run \
  --model empero-ai/Qwen3.8-4B-Q4_K_M \
  --probe ctx_8k_multi_needle_en \
  --task ec_01_weekend_trip_budget \
  --task cli_05_unseen_cli_notebox_basics

# Run all models and resume past any completed reports
ldb run --config config.ason --resume
```

---

### 7. `init-scores`

Builds or merges the Phase 5 grading score table (`data/scores.ason`) from `data/runs/run_manifest.ason` and per-model `.ason` reports, combining automated objective pre-check summaries with `0..=5` grading slots. Preserves existing `Manual` and `RubricReviewed` scores and notes on merge.

```bash
ldb init-scores [OPTIONS]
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
ldb refresh-scores [--config <PATH>] [--scores <PATH>] [--suite <PATH>] [--print-categories]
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
ldb set-score --model <QUERY> --task <TASK_ID> --score <0..5> [--notes <TEXT>]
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
ldb inspect-task --model <QUERY> --task <TASK_ID>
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
ldb export-grading-packets [--output-dir <DIR>] [--category <CAT>] [--task <TASK_SUBSTR>] [--no-blind] [--include-reviewed]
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
ldb apply-grades --input <PATH_OR_DIR> [--input ...] [--mapping <PATH>] [--overwrite-manual]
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
ldb grading-status [--config <PATH>] [--scores <PATH>] [--verbose]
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
ldb export-leaderboard [--config <PATH>] [--suite <PATH>] [--results-dir <PATH>] [--scores <PATH>] [--output <PATH>]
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
- `llama_cpp`: `server_bin`, `cli_bin`, `bench_bin`, `host`, `port`, `gpu_layers`, `kv_cache_type_k`, `kv_cache_type_v`, `max_context_cap`, `context_fallback_steps`, `allow_partial_offload_fallback`, `flash_attn`, `extra_args`, `extra_env`.
- `runtime`: `task_timeout_secs`, `turn_timeout_secs`, `load_timeout_secs`, `max_turns_per_task`, `max_tokens_per_turn`, `thinking_max_tokens_per_turn`, `loop_repeat_window_chars`, `loop_repeat_threshold`, `enable_thinking_by_default`, `sampling_overrides` (each entry matches `model_pattern` via wildcard `*` or substring and can override `temperature`, `top_p`, `top_k`, `min_p`, `repeat_penalty`, and `enable_thinking`).
- `micro_benchmark`: `prompt_lengths` (`512_u32`, `4096_u32`), `decode_tokens` (`256_u32`), `warmup_runs`, `measured_runs`.
- `context_probes`: `lengths` (`8192_u32`, `16384_u32`, `32768_u32`).
- `paths`: `inventory_file`, `excluded_models_file`, `suite_file`, `results_dir`, `scores_file`, `leaderboard_data_file`.
- `scoring`: `max_score_per_task` (`5.0`) and 9 `category_weights`.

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

- **`data/models_inventory.ason`** (from `discover`): `generated_at_unix_secs`, `sources_scanned`, deduplicated `models` (quantization, size, exact parameter count, architecture, declared `context_length`, split shard completeness, associated `mmproj` files, template tool/thinking hints), `exact_duplicates`, `same_quant_overlaps`, `excluded_auxiliary_files`, and `unreadable_files`.
- **`data/runs/<sanitized_model_id>.ason`** (from `run`, where `/`, `\`, `:` become `__` and spaces become `_`): Full per-model `ModelRunReport` containing static model metadata, `load` attempt history, `runtime` telemetry (effective sampling, thinking state, native vs. fallback tool calling, `pre_load`/`idle_loaded`/`peak` VRAM & RAM), `micro_benchmark` speeds, `context_probes` + `context_recall_summary`, all `tasks` (turn-by-turn transcripts, thinking traces, tool traces, latency, automated `pre_checks`), and `stability` counters.
- **`data/runs/run_manifest.ason`** (from `run`): Index of all processed or resumed model reports (`model_id`, `report_file`, `completed`, `load_succeeded`, `tasks_completed`, `tasks_attempted`).
- **`data/scores.ason`** (from `init-scores` / `refresh-scores` / `set-score` / `apply-grades`): Structured `ScoreTable` containing `category_weights` snapshot, ranked `models` (`weighted_total_score`, `max_weighted_score`, `weighted_average_score`, `weighted_pct`, `category_scores`), and per-task rows (`pre_check_summary`, `suggested_score`, `score`, `grade_source`, `notes`).
- **`docs/data/leaderboard.json`** (from `export-leaderboard`): Self-contained JSON export consumed by the GitHub Pages frontend (`docs/index.html`), merging capability scores with micro-benchmark speeds, VRAM/RAM peaks, 8K/16K/32K effective recall, stability counters, and automated telemetry notes.
