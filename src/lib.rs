//! Core library for Anna Small Model Benckmark (`asmb`).
//!
//! Phase 1 implements ASON configuration loading/validation, pure-Rust GGUF
//! header inspection, and multi-repository model discovery with deduplication.
//! Phase 2 defines and validates the benchmark suite, grading rubrics,
//! objective pre-check specs, and long-context effective recall probes.
//! Phase 3 implements the unified `bwrap`-sandboxed workspace, 10-tool runtime,
//! deterministic local mock HTTP server, controlled cross-platform CLI suite,
//! Playwright browser automation, and automated 16-variant objective pre-checks.
//! Phase 4 implements the sequential `llama.cpp` (`llama-server`) runner,
//! OOM fallback ladder, VRAM/RAM telemetry, standardized micro-benchmarks,
//! long-context recall probe runner, native/fallback tool calling, loop guards,
//! and structured raw output persistence.
//! Phase 5 implements the grading score table (`data/scores.ason`),
//! configurable weighted score aggregator, and blind BYOA grading packet
//! export / batch grade import.
//! Phase 6 merges scores with runtime/speed/memory/context telemetry into
//! `docs/data/leaderboard.json` for the static GitHub Pages leaderboard.

pub mod browser;
pub mod cli_suite;
pub mod config;
pub mod context_probe;
pub mod discovery;
pub mod export;
pub mod gguf;
pub mod grading;
pub mod llama_client;
pub mod llama_server;
pub mod loop_guard;
pub mod mock_http;
pub mod precheck;
pub mod runner;
pub mod sandbox;
pub mod scoring;
pub mod suite;
pub mod telemetry;
pub mod tool_protocol;
pub mod tools;
pub mod vram;
