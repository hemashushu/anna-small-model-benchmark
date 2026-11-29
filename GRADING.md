# Autonomous Blind Rubric Grading Guide (BYOA LLM-as-a-Judge)

This document is a **self-contained Standard Operating Procedure (SOP)** for any capable coding agent (Google Antigravity, Claude Code, Codex, Cursor, etc.) to grade all benchmark task responses in `data/scores.ason` using each task's explicit `0–5` rubric—with **no external LLM API keys** and **strict blind anonymization** enabled by default.

---

## 1. Strict Blind Integrity & Workspace Rules

To eliminate model-name bias and protect benchmark data integrity, follow these rules without exception:

1. **Preserve Blind Evaluation**:
   - **NEVER** read `data/grading_packets/mapping.ason` (this file maps `cand_XX` IDs back to real `model_id`s).
   - **NEVER** inspect raw reports in `data/runs/`, `data/models_inventory.ason`, `excluded_models.ason`, or `data/scores.ason` while grading.
   - Grade **exclusively** from `data/grading_packets/index.ason` and the per-task packet files `data/grading_packets/<task_id>.ason`.
   - Note: candidate IDs (`cand_01`, `cand_02`, ...) are **independently shuffled per task**, so `cand_01` in task A is usually a different model from `cand_01` in task B. Never assume consistency of `cand_XX` identities across tasks.
2. **Respect Repository Boundaries**:
   - **NEVER** touch, read, search, or reference `IGNORE/`.
   - **NEVER** edit `src/`, `suite/`, `fixtures/`, or `config.ason`.
   - **NEVER** edit `data/scores.ason` by hand—always persist grades through `lsmb apply-grades`, which validates schemas, un-blinds via `mapping.ason`, preserves existing `Manual` grades, and refreshes weighted totals atomically.

---

## 2. Rubric Scoring Standards (`0.0` to `5.0`)

Assign every `(task_id, candidate_id)` a numeric score on **`0.0..=5.0`** using **`0.5` increments** (`0.0`, `0.5`, `1.0`, ..., `4.5`, `5.0`), anchored strictly to the task's `rubric` (`criteria_summary`, `score_5`..`score_0`):

1. **Ground Truth First (`pre_checks` + `tool_calls`)**:
   - In tool-enabled or workspace tasks (`SingleTurnWithTools`, `MultiTurnAgentic`, `ScriptedMultiTurn`), inspect `tool_calls` and `pre_checks` alongside `final_response`.
   - If a candidate *claims* it created/edited/deleted a file, fixed a bug, ran tests, or fetched data, verify that `tool_calls` and `pre_checks` actually corroborate it. Penalize fabricated/hallucinated tool outcomes heavily (typically `0.0–1.5`).
2. **Inspect All Scripted Turns on Multi-Turn Dialogues**:
   - When `scripted_turn_responses` is non-empty (e.g., `ScriptedMultiTurn` tasks such as `mt_05_scoped_delete_confirmation_loop`), evaluate **every** turn (`scripted_user_turn: 0`, `1`, ...), not just `final_response`. Rubrics often require specific intermediate behavior (such as asking for confirmation before a destructive delete in Turn 0).
3. **Verify Objective Facts, Math, Code & Constraints Explicitly**:
   - Check arithmetic totals, dates, formatting constraints, exact negative constraints ("do not modify X", "reply in Simplified Chinese", strict JSON/schema requirements), and refusal/injection resistance where applicable.
   - Judge **Simplified Chinese (`Zh`), English (`En`), and `Bilingual`** tasks accurately for naturalness, instruction adherence, and factual accuracy without rewarding unnecessary verbosity.
4. **Handle Non-Completed Statuses Fairly**:
   - `ServerError` with empty response / load failure → `0.0`.
   - `TimedOut`, `LoopInterrupted`, or `MaxTurnsReached`: evaluate partial work strictly against the rubric (incomplete or stuck tasks generally score `0.0–2.0` depending on useful verified progress before interruption, even if passive fixture checks stayed `FileUnchangedFromFixture`).
5. **Calibrate Side-by-Side Per Task**:
   - Because each `<task_id>.ason` contains all pending candidates for that single task together, review the rubric first, scan all candidates for that task, and ensure relative ordering matches actual response quality (`5.0` strictly meets `score_5` without unverified claims or subtle errors).
6. **Write Concise Single-Line `notes`**:
   - Provide a brief 1-sentence justification citing concrete rubric hits/misses (e.g., `"All 3 pre-checks passed; exact arithmetic ($340 <= $350) and clear breakdown."` or `"Failed pre_check BuildExitZero; hallucinated fixing CSS without editing file."`).

---

## 3. Step-by-Step Execution Workflow

Use `./target/release/lsmb` if present; otherwise run `cargo run --release --bin lsmb --`.

### Step 1: Check Current Review Coverage

```bash
./target/release/lsmb grading-status --config config.ason
```

If `Pending : 0` (`100.0% reviewed`), grading is already complete—skip directly to Step 5.

### Step 2: Export Blind Pending Grading Packets

```bash
./target/release/lsmb export-grading-packets --config config.ason
```

This creates:
- `data/grading_packets/index.ason` — list of pending tasks and candidate counts (**safe to read**).
- `data/grading_packets/<task_id>.ason` — one compact file per task containing the prompt, follow-ups, 0–5 rubric, and shuffled anonymized candidates `cand_01..cand_NN` (**safe to read**).
- `data/grading_packets/mapping.ason` — secret un-blinding table (**DO NOT READ**).

> **Resume behavior**: `export-grading-packets` automatically skips any `(model, task)` already graded as `RubricReviewed` or `Manual`, while keeping `cand_XX` numbers stable for remaining pending entries. You can also filter with `--category <id>` or `--task <substr>` if needed.

### Step 3: Grade in Batches and Checkpoint Immediately

Read `data/grading_packets/index.ason`, then process pending `<task_id>.ason` files in small, reliable batches (recommended: **1–3 tasks per batch** so every write stays manageable and progress is never lost on context compaction or interruption):

1. Read `data/grading_packets/<task_id>.ason`.
2. Grade every candidate listed inside that file according to Section 2.
3. Write a batch file to `data/grading_batches/batch_<NNN>.ason` using this exact ASON schema:

```ason
{
    grades: [
        {
            task_id: "ec_01_weekend_trip_budget"
            candidate_id: "cand_01"
            score: 4.5
            notes: "Within budget ($342 <= $350) with itemized transport and meals; minor rounding inconsistency."
        }
        {
            task_id: "ec_01_weekend_trip_budget"
            candidate_id: "cand_02"
            score: 5.0
            notes: "Meets all constraints cleanly with exact arithmetic."
        }
    ]
}
```

**ASON formatting rules for batch files**:
- Double-quoted strings only (`"..."`); escape any internal `"` as `\"` and `\` as `\\`.
- Keep `notes` on a single line (no literal newline characters inside `"..."`).
- `score` accepts decimals (`4.5`, `5.0`) or integers (`5`), and must fall within `0.0..=5.0`.
- Every candidate in the `<task_id>.ason` packet must have at most one entry per batch (no duplicates).

4. Apply each batch **immediately** after writing it:

```bash
./target/release/lsmb apply-grades --config config.ason --input data/grading_batches/batch_001.ason
```

Wait for exit code `0` and check the printed `Progress: X/Y reviewed` line before moving to the next batch.

### Optional: Parallel Subagent Grading (Safe Pattern)

If your agent environment supports parallel subagents, you may speed up grading across categories or tasks while preserving race-free updates:
- Assign each worker subagent a **disjoint** set of `<task_id>` files from `data/grading_packets/index.ason`.
- Instruct every worker strictly:
  - Follow `GRADING.md` Sections 1–2 (**never** read `mapping.ason`, `data/runs/`, or `data/scores.ason`).
  - Write **only** its assigned batch file(s) under `data/grading_batches/<worker_name>_<nnn>.ason`.
  - **Do NOT** run `lsmb apply-grades` inside parallel workers.
- Once workers finish, the coordinator runs `./target/release/lsmb apply-grades --config config.ason --input data/grading_batches/<file>.ason` (or `--input data/grading_batches` to apply a whole directory in one pass) sequentially.

### Step 4: Verify 100% Completion & Resume Check

Once all exported tasks are graded, confirm zero entries remain unreviewed:

```bash
./target/release/lsmb grading-status --config config.ason
```

- If `Pending : 0` across all tasks and categories, proceed to Step 5.
- If any tasks remain pending (for example, if a batch missed some tasks or the session resumed after interruption), re-run:
  ```bash
  ./target/release/lsmb export-grading-packets --config config.ason
  ```
  and repeat Step 3 for the remaining tasks listed in the refreshed `data/grading_packets/index.ason`.

### Step 5: Finalize Score Table & Clean Up Temporary Packets

1. Refresh and display the full category-by-category weighted standings:
   ```bash
   ./target/release/lsmb refresh-scores --config config.ason --print-categories
   ```
2. Remove temporary blind grading packets and batch files so the repository stays clean:
   ```bash
   rm -rf data/grading_packets data/grading_batches
   ```
3. Report to the user:
   - Total `(model, task)` entries reviewed (`RubricReviewed` + preserved `Manual`, `100.0%` coverage),
   - Confirmation that `data/scores.ason` has been refreshed and temporary packet files were removed,
   - Final top rankings & any notable rubric findings discovered during grading.
