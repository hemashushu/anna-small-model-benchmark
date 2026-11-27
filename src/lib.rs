//! Core library for the Local Small Model Benchmark (`lsmb`).
//!
//! Phase 1 implements ASON configuration loading/validation, pure-Rust GGUF
//! header inspection, and multi-repository model discovery with deduplication.
//! Phase 2 defines and validates the benchmark suite, grading rubrics,
//! objective pre-check specs, and long-context effective recall probes.

pub mod config;
pub mod discovery;
pub mod gguf;
pub mod suite;
