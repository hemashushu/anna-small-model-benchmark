<div align="center">
  <img src="docs/assets/logo-128.png" width="84" height="84" alt="LocalDesk Bench logo" />
  <h1>LocalDesk Bench (<code>ldb</code>)</h1>
  <p><strong>Everyday Local AI Benchmark for Consumer Desktops &amp; Laptops</strong></p>

  <p>
    <a href="https://hemashushu.github.io/local-desk-bench">
      <img src="https://img.shields.io/badge/Leaderboard-Live%20Site-2563eb?style=flat-square" alt="Live Leaderboard" />
    </a>
    <a href="https://github.com/ggml-org/llama.cpp">
      <img src="https://img.shields.io/badge/Engine-llama.cpp%20(GGUF)-059669?style=flat-square" alt="Engine: llama.cpp" />
    </a>
    <a href="LICENSE">
      <img src="https://img.shields.io/badge/License-MPL--2.0-orange?style=flat-square" alt="License: MPL-2.0" />
    </a>
    <a href="https://x.com/hemashushu">
      <img src="https://img.shields.io/badge/X-@hemashushu-18181b?style=flat-square&logo=x&logoColor=white" alt="X @hemashushu" />
    </a>
  </p>

  <p>
    <strong><a href="https://hemashushu.github.io/local-desk-bench">View Interactive Leaderboard →</a></strong>
    &nbsp;·&nbsp;
    <a href="BENCHMARK.md">Reproduce Benchmark</a>
    &nbsp;·&nbsp;
    <a href="CLI.md">CLI Reference</a>
    &nbsp;·&nbsp;
    <a href="GRADING.md">Rubric Grading</a>
  </p>
</div>

---

A reproducible Rust benchmark runner and interactive leaderboard evaluating compact open-weight **GGUF** models via [`llama.cpp`](https://github.com/ggml-org/llama.cpp) on **consumer desktops and laptops (8–16 GB VRAM, 16–32 GB RAM)** across **90 sandboxed everyday assistant tasks** in **9 weighted categories**. Datacenter GPUs and medium-to-large server models (70B+) are intentionally excluded.

## Interactive Leaderboard

Explore full category scores, clickable multi-column sorting, expandable VRAM / CPU RAM / 8K–32K effective recall details, `512p` / `4Kp` speed comparisons, and live weight sliders on the static leaderboard site:

- **GitHub Pages**: **https://hemashushu.github.io/local-desk-bench** *(static assets served from [`docs/`](docs/))*
- **Local Preview**:
  ```bash
  python3 -m http.server 8765 -d docs
  ```

### Top 5 Standings *(Blind Rubric-Reviewed · 27 Models × 90 Tasks)*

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
cargo build --release --bin ldb

# 2. Discover local GGUF models & run the sandboxed suite
./target/release/ldb discover --config config.ason
./target/release/ldb run --config config.ason --resume

# 3. Initialize scores, run blind LLM-as-a-Judge grading (GRADING.md), & export site JSON
./target/release/ldb init-scores --config config.ason --seed-from-prechecks
./target/release/ldb export-leaderboard --config config.ason
```

## Documentation

| Document | Purpose |
| :--- | :--- |
| [BENCHMARK.md](BENCHMARK.md) | Environment setup, step-by-step reproduction guide, and troubleshooting |
| [CLI.md](CLI.md) | Complete `ldb` subcommands, ASON configuration schema, and output files |
| [GRADING.md](GRADING.md) | Autonomous blind LLM-as-a-Judge rubric grading SOP (`export-grading-packets` / `apply-grades`) |

## License

Licensed under the **Mozilla Public License 2.0 (`MPL-2.0`)** together with the additional terms in [`LICENSE.additional`](LICENSE.additional). See [`LICENSE`](LICENSE) and [`LICENSE.additional`](LICENSE.additional) for full terms.
