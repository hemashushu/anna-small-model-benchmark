//! Core library for the Local Small Model Benchmark (`lsmb`).
//!
//! Phase 1 implements ASON configuration loading/validation, pure-Rust GGUF
//! header inspection, and multi-repository model discovery with deduplication.
//! Phase 2 defines and validates the benchmark suite, grading rubrics,
//! objective pre-check specs, and long-context effective recall probes.
//! Phase 3 implements the unified `bwrap`-sandboxed workspace, 10-tool runtime,
//! deterministic local mock HTTP server, controlled cross-platform CLI suite,
//! Playwright browser automation, and automated 16-variant objective pre-checks.

pub mod browser;
pub mod cli_suite;
pub mod config;
pub mod discovery;
pub mod gguf;
pub mod mock_http;
pub mod precheck;
pub mod sandbox;
pub mod suite;
pub mod tools;
