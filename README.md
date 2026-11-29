# LocalDesk Bench (`lsmb`)

> **Everyday Local AI Benchmark for Consumer Desktops & Laptops**

A reproducible Rust benchmark runner and interactive static leaderboard ([docs/](docs/)) evaluating compact open-weight **GGUF** models via [`llama.cpp`](https://github.com/ggml-org/llama.cpp) on **consumer desktops and laptops (8–24 GB VRAM, 16–32 GB RAM)** across **90 sandboxed everyday assistant tasks**. Datacenter GPUs and medium-to-large server models (70B+) are intentionally excluded.

## Interactive Leaderboard (GitHub Pages)

The static leaderboard site lives in [`docs/`](docs/) (`docs/index.html` + `docs/data/leaderboard.json`) and is ready to publish directly via **GitHub Settings → Pages → Deploy from `main` / `/docs`**.

To preview locally:

```bash
./target/release/lsmb export-leaderboard --config config.ason
python3 -m http.server 8765 -d docs
```

### Current Standings Top 5 (Blind Rubric-Reviewed, 27 Models × 90 Tasks)

| Rank | Model & Quantization | Score | Pct | Avg |
| ---: | :--- | ---: | ---: | ---: |
| 1 | `unsloth/gemma-4-26B-A4B-it-UD-Q2_K_XL` | `48.96 / 55.50` | `88.2%` | `4.41/5` |
| 2 | `unsloth/Inkling-2-Mini-UD-Q2_K_XL` | `48.72 / 55.50` | `87.8%` | `4.39/5` |
| 3 | `unsloth/Inkling-2-Mini-UD-IQ3_XXS` | `48.48 / 55.50` | `87.4%` | `4.37/5` |
| 4 | `unsloth/Qwen3.5-35B-A3B-UD-IQ2_M` | `48.27 / 55.50` | `87.0%` | `4.35/5` |
| 5 | `unsloth/Qwen3.6-35B-A3B-UD-IQ2_M` | `47.37 / 55.50` | `85.4%` | `4.27/5` |

## Quick Start

```bash
# 1. Build the release binary
cargo build --release --bin lsmb

# 2. Discover local GGUF models & execute the sandboxed suite
./target/release/lsmb discover --config config.ason
./target/release/lsmb run --config config.ason --resume

# 3. Initialize scores, run blind LLM-as-a-Judge grading (see GRADING.md), & export site JSON
./target/release/lsmb init-scores --config config.ason --seed-from-prechecks
./target/release/lsmb export-leaderboard --config config.ason
```

## Documentation

- [BENCHMARK.md](BENCHMARK.md) — Environment prerequisites, end-to-end reproduction steps, and troubleshooting
- [CLI.md](CLI.md) — Complete `lsmb` CLI command reference, ASON configuration schema, and output files
- [GRADING.md](GRADING.md) — Autonomous blind LLM-as-a-Judge rubric grading guide (`export-grading-packets` / `apply-grades`)
- [PLAN.md](PLAN.md) — Implementation checklist across Phases 1–6
