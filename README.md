<div align="center">
  <img src="docs/assets/logo-128.png" width="84" height="84" alt="LocalDesk Bench logo" />
  <h1>LocalDesk Bench (<code>ldb</code>)</h1>
  <p><strong>Everyday Local AI Benchmark for Consumer Desktops &amp; Laptops (v2)</strong></p>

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
    &nbsp;·&nbsp;
    <a href="V2_IMPROVEMENTS.md">v2 Changelog</a>
  </p>
</div>

---

A reproducible Rust benchmark runner and interactive leaderboard evaluating compact open-weight **GGUF** models via [`llama.cpp`](https://github.com/ggml-org/llama.cpp) on **consumer desktops and laptops (8–16 GB VRAM, 16–32 GB RAM)** across **180 sandboxed everyday assistant & K12 knowledge tasks** in **18 weighted categories across 3 capability tiers**. Datacenter GPUs and medium-to-large server models (70B+) are intentionally excluded.

### Key Highlights in v2 (`lsmb-v2`)

- **Strict Pure-GPU VRAM Guard (`1 GiB` headroom)**: Pre-flight Unsloth-style VRAM estimator + post-load guard enforces pure-GPU execution inside `VRAM_total - 1 GiB` (15 GiB on 16 GiB GPUs). Candidates step automatically through `32K/f16 → 16K/f16 → 8K/f16 → 8K/q8_0`, and oversized quants are logged to `data/vram_skipped_models.ason` and excluded instead of crawling via silent CPU/GTT spillover.
- **Text-Only Multimodal Policy (`--no-mmproj`)**: GGUF headers and `mmproj` sidecars are inspected to label `Vision`, `Audio`, `MTP`, `Thinking`, and `Tools` capabilities, while vision/audio projectors are never loaded during inference so the entire VRAM budget serves text generation and agentic context.
- **18 Categories · 3 Capability Tiers · 180 Tasks**:
  - **Basic Capabilities (`Basic`)**: Basic Communication (`BC`), Multi-Turn Dialogue (`MT`).
  - **General & K12 Knowledge (`GeneralKnowledge`)**: Health & Everyday Life (`HL`), Biology Basics (`BI`), Culture, Arts & History (`CA`), Logical Reasoning (`LR`), Math & Spatial Thinking (`MS`), Economics & Finance (`EF`), Physics & Everyday Chemistry (`PC`), Astronomy & Geography (`AG`).
  - **Professional & Desktop (`Professional`)**: Information Gathering (`IG`), Office & Productivity (`OP`), File Organization (`FO`), OS & Apps (`OS`), Command Line (`CL`, Linux/macOS Bash/Zsh without PowerShell), Instruction & Safety (`IS`), Shell & Python Coding (`SP`), Web Development (`WD`).
  - Every category contains 10 carefully calibrated tasks (`2 Easy / 6 Medium / 2 Hard`) with narrow, verifiable answers.
- **MTP / Speculative Decoding Dimension**: Automatically associates paired draft/DFlash models during discovery and benchmarks native MTP / draft speedup separately alongside baseline `512p` / `4Kp` throughput.

## Interactive Leaderboard

Explore 3-tier and 18-category score matrices, capability filter chips (`Vision`, `MTP`, `Thinking`, `Tools`), expandable VRAM / CPU RAM / 8K–32K effective recall & speculative telemetry, `512p` / `4Kp` speed comparisons, and grouped live weight sliders on the static leaderboard site:

- **GitHub Pages**: **https://hemashushu.github.io/local-desk-bench** *(static assets served from [`docs/`](docs/))*
- **Local Preview**:
  ```bash
  python3 -m http.server 8765 -d docs
  ```

## Quick Start

```bash
# 1. Build the release binary
cargo build --release --bin ldb

# 2. Discover local GGUF models & validate config/suite/fixtures
./target/release/ldb discover --config config.ason
./target/release/ldb validate-config --config config.ason
./target/release/ldb validate-suite
./target/release/ldb validate-fixtures

# 3. Run the sandboxed v2 suite (pure-GPU VRAM guard active)
./target/release/ldb run --config config.ason --resume

# 4. Initialize scores, run blind LLM-as-a-Judge grading (GRADING.md), & export site JSON
./target/release/ldb init-scores --config config.ason --seed-from-prechecks
./target/release/ldb export-leaderboard --config config.ason
```

## Documentation

| Document | Purpose |
| :--- | :--- |
| [BENCHMARK.md](BENCHMARK.md) | Environment setup, step-by-step reproduction guide, and troubleshooting |
| [CLI.md](CLI.md) | Complete `ldb` subcommands, ASON configuration schema, and output files |
| [GRADING.md](GRADING.md) | Autonomous blind LLM-as-a-Judge rubric grading SOP (`export-grading-packets` / `apply-grades`) |
| [V2_IMPROVEMENTS.md](V2_IMPROVEMENTS.md) | Full v2 upgrade changelog (VRAM guard, `--no-mmproj`, MTP, 180-task suite) |

## License

Licensed under the **Mozilla Public License 2.0 (`MPL-2.0`)** together with the additional terms in [`LICENSE.additional`](LICENSE.additional). See [`LICENSE`](LICENSE) and [`LICENSE.additional`](LICENSE.additional) for full terms.
