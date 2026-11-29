# Phase 5 → Phase 6 Handoff

## 1. Phase 5 Deliverables Completed

- **Score Table Schema & Weighted Aggregator ([src/scoring.rs](file:///home/yang/projects/local-small-model-benchmark/src/scoring.rs), [src/lib.rs](file:///home/yang/projects/local-small-model-benchmark/src/lib.rs))**:
  - Implemented `ScoreTable`, `ModelScoreRecord`, `CategoryScoreSummary`, `TaskScoreEntry`, `GradeSource` (`Ungraded`, `PreCheckBaseline`, `Manual`, `RubricReviewed`), and `InitScoresOptions` persisted in ASON format (`data/scores.ason`).
  - `compute_suggested_score` derives a `0.5`-rounded `0.0..=5.0` baseline from automated objective pre-checks (capping interrupted/timed-out tasks at `2.0` and empty failures at `0.0`).
  - `init_score_table` reads `data/runs/run_manifest.ason` and all per-model `.ason` reports, builds `pre_check_summary` strings, preserves `Manual` / `RubricReviewed` scores and notes on re-runs, and delegates aggregation to `refresh_score_table`.
  - `refresh_score_table` validates score bounds/categories/suite alignment, computes per-category averages (`mean_score`, `normalized_pct`, `weighted_contribution`), `weighted_total_score`, `max_weighted_score`, `weighted_average_score`, and `weighted_pct` from `config.scoring.category_weights`, and sorts models descending by `weighted_total_score`.
  - `set_task_score` updates a single `(model, task)` grade (`GradeSource::Manual`) and refreshes totals atomically.
- **CLI Subcommands ([src/main.rs](file:///home/yang/projects/local-small-model-benchmark/src/main.rs))**:
  - `lsmb init-scores` (`--seed-from-prechecks`, `--overwrite-baseline`)
  - `lsmb refresh-scores` (`--print-categories`)
  - `lsmb set-score` (`--model`, `--task`, `--score`, `--notes`)
  - `lsmb inspect-task` (prints prompt, follow-up prompts, 0–5 rubric anchors, tool trace, `final_response`, pre-checks, and current score entry)
  - `lsmb export-grading-packets` (`--no-blind`, `--include-reviewed`, `--category`, `--task`, `--output-dir`) — exports compact per-task ASON packets + separate `mapping.ason` (blind anonymized `cand_01..cand_NN` by default)
  - `lsmb apply-grades` (`--input`, `--mapping`, `--overwrite-manual`) — validates & un-blinds agent batch ASON files, sets `GradeSource::RubricReviewed`, protects `Manual` grades by default, and refreshes `data/scores.ason`
  - `lsmb grading-status` (`--verbose`) — reports review completion across `RubricReviewed`, `Manual`, `PreCheckBaseline`, and `Ungraded`
- **BYOA Blind LLM-as-a-Judge Infrastructure ([src/grading.rs](file:///home/yang/projects/local-small-model-benchmark/src/grading.rs), [GRADING.md](file:///home/yang/projects/local-small-model-benchmark/GRADING.md))**:
  - Added standalone agent SOP (`GRADING.md`) enabling any strong external coding agent to grade all 27 models × 90 tasks side-by-side against the 0–5 rubrics with zero external API dependencies, resumable batch checkpointing, and deterministic SHA-256 per-task anonymization.
- **Integration Tests & Documentation ([tests/phase5_scoring_integration.rs](file:///home/yang/projects/local-small-model-benchmark/tests/phase5_scoring_integration.rs), [CLI.md](file:///home/yang/projects/local-small-model-benchmark/CLI.md), [BENCHMARK.md](file:///home/yang/projects/local-small-model-benchmark/BENCHMARK.md), [PLAN.md](file:///home/yang/projects/local-small-model-benchmark/PLAN.md))**:
  - Verified unseeded init, pre-check seeding, `set-score` persistence across `init-scores` merges, dynamic weight recalculation, ASON round-tripping, blind packet export/zero-leakage, `ScriptedMultiTurn` response capture, and batch un-blinding/resume.

## 2. Generated Baseline Score Table (`data/scores.ason`)

Generated across all **27 models** (90 tasks each, 9 categories, `max_weighted_score = 55.50`) using `lsmb init-scores --config config.ason --seed-from-prechecks` (`GradeSource::PreCheckBaseline`; individual tasks can be reviewed/adjusted anytime with `inspect-task` and `set-score`):

- **Top 5 (`PreCheckBaseline`)**:
  1. `unsloth/gemma-4-26B-A4B-it-UD-Q2_K_XL` — `53.49 / 55.50` (`96.4%`, avg `4.82/5`)
  2. `unsloth/Qwen3.5-35B-A3B-UD-IQ2_M` — `53.22 / 55.50` (`95.9%`, avg `4.79/5`)
  3. `unsloth/Qwen3.6-35B-A3B-UD-IQ2_M` — `52.20 / 55.50` (`94.1%`, avg `4.70/5`)
  4. `unsloth/Qwen3.5-4B-Q4_K_S` — `51.49 / 55.50` (`92.8%`, avg `4.64/5`)
  5. `unsloth/Inkling-2-Mini-UD-IQ3_XXS` — `51.31 / 55.50` (`92.5%`, avg `4.62/5`)
- **Bottom 4 (`PreCheckBaseline`)**:
  - `unsloth/Qwen3.8-27B-UD-IQ2_S` (`38.70`, `69.7%`), `unsloth/Qwen3.8-27B-UD-Q2_K_XL` (`37.66`, `67.9%`), `LiquidAI/LFM2.5-8B-A1B-Q4_K_M` (`37.21`, `67.1%`), `unsloth/Qwen3.6-27B-UD-IQ2_M` (`36.86`, `66.4%`) — the three 27B dense models suffered Vulkan GTT spillover (~12 tok/s) and 31–33 task timeouts.

## 3. Data & Rust Contracts Handed Off to Phase 6 (Data Export & Interactive Leaderboard Frontend)

Phase 6 should merge capability scores with runtime/efficiency/context telemetry and export `config.paths.leaderboard_data_file` (`data/leaderboard.json`, the sole JSON artifact consumed by the static web page):

1. **Score Table Input (`data/scores.ason`)**:
   - Load via `scoring::read_score_table_ason(Path::new(&cfg.paths.scores_file))`.
   - Provides ranked `ScoreTable.models` with `weighted_total_score`, `max_weighted_score`, `weighted_average_score`, `weighted_pct`, `graded_tasks`, `total_tasks`, and `category_scores` (`category_id`, `display_name`, `weight`, `mean_score`, `normalized_pct`, `weighted_contribution`, `pre_checks_passed`, `pre_checks_total`).
2. **Runtime, Efficiency & Context Inputs (`data/runs/*.ason`)**:
   - Load each model's `ModelRunReport` via `runner::read_model_report_ason(&results_dir.join(&model.report_file))`:
     - **Model metadata**: `total_size_bytes`, `exact_param_count`, `quantization`, `architecture`, `declared_context_length`, `expert_count`, `expert_used_count`.
     - **Load & runtime**: `load.succeeded`, `load.load_time_ms`, `load.ctx_loaded`, `load.offload_mode`, `load.kv_cache_type_k/v`, `runtime.thinking_enabled`, `runtime.tool_calling.mode` (`Native` vs. `PromptFallback`), `runtime.effective_sampling`, `runtime.memory.{idle_loaded, peak}` (VRAM & system RAM & server RSS).
     - **Speed micro-benchmark**: `micro_benchmark.entries` (`512` & `4096` prompt tokens: `prefill_tok_per_sec_mean`, `decode_tok_per_sec_mean`, `ttft_ms_mean`).
     - **Long-context effective recall**: `context_recall_summary` (`8192`, `16384`, `32768`) + per-probe `context_probes`.
     - **Stability**: `stability` (`tasks_completed`, `tasks_attempted`, `timeout_count`, `loop_interruption_count`, `max_turns_reached_count`, `server_error_count`, `malformed_tool_call_count`).
3. **Config Weights (`config.ason`)**:
   - Export `scoring.category_weights` and `scoring.max_score_per_task` into `data/leaderboard.json` so the static frontend can support **live category-weight preview** and client-side re-ranking from `category_scores[].mean_score` without mutating saved data.
