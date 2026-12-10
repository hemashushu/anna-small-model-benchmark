<div align="center">
  <img src="docs/assets/logo-128.png" width="84" height="84" alt="Anna Small Model Benckmark logo" />
  <h1>Anna Small Model Benckmark (<code>asmb</code>)</h1>
  <p><strong>Local Small Model Benchmark for Consumer Desktops &amp; Laptops (v2)</strong></p>

  <p>
    <a href="https://hemashushu.github.io/anna-small-model-benchmark">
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
    <strong><a href="https://hemashushu.github.io/anna-small-model-benchmark">View Interactive Leaderboard →</a></strong>
    &nbsp;·&nbsp;
    <a href="BENCHMARK.md">Reproduce Benchmark</a>
    &nbsp;·&nbsp;
    <a href="CLI.md">CLI Reference</a>
    &nbsp;·&nbsp;
    <a href="GRADING.md">Rubric Grading</a>
  </p>
</div>

---

A reproducible Rust benchmark runner and interactive leaderboard evaluating compact open-weight **GGUF** models via [`llama.cpp`](https://github.com/ggml-org/llama.cpp) on **consumer desktops and laptops (8–16 GB VRAM, 16–32 GB RAM)** across **180 sandboxed everyday assistant & K12 knowledge tasks** in **18 weighted categories across 3 capability tiers**. Datacenter GPUs and medium-to-large server models (70B+) are intentionally excluded.

## Interactive Leaderboard

Explore 3-tier and 18-category score matrices, capability filter chips (`Vision`, `MTP`, `Thinking`, `Tools`), expandable VRAM / CPU RAM / 8K–32K effective recall & speculative telemetry, `512p` / `4Kp` speed comparisons, and grouped live weight sliders on the static leaderboard site:

- **GitHub Pages**: **https://hemashushu.github.io/anna-small-model-benchmark** *(static assets served from [`docs/`](docs/))*
- **Local Preview**:
  ```bash
  python3 -m http.server 8765 -d docs
  ```

## Quick Start

```bash
# 1. Build the release binary
cargo build --release --bin asmb

# 2. Discover local GGUF models & validate config/suite/fixtures
./target/release/asmb discover --config config.ason
./target/release/asmb validate-config --config config.ason
./target/release/asmb validate-suite
./target/release/asmb validate-fixtures

# 3. Run the sandboxed v2 suite (pure-GPU VRAM guard active)
./target/release/asmb run --config config.ason --resume

# 4. Initialize scores, run blind LLM-as-a-Judge grading (GRADING.md), & export site JSON
./target/release/asmb init-scores --config config.ason --seed-from-prechecks
./target/release/asmb export-leaderboard --config config.ason
```

## Documentation

| Document | Purpose |
| :--- | :--- |
| [BENCHMARK.md](BENCHMARK.md) | Environment setup, step-by-step reproduction guide, and troubleshooting |
| [CLI.md](CLI.md) | Complete `asmb` subcommands, ASON configuration schema, and output files |
| [GRADING.md](GRADING.md) | Autonomous blind LLM-as-a-Judge rubric grading SOP (`export-grading-packets` / `apply-grades`) |

## License

Licensed under the **Mozilla Public License 2.0 (`MPL-2.0`)** together with the additional terms in [`LICENSE.additional`](LICENSE.additional). See [`LICENSE`](LICENSE) and [`LICENSE.additional`](LICENSE.additional) for full terms.
