//! Core library for the Local Small Model Benchmark (`lsmb`).
//!
//! Phase 1 implements ASON configuration loading/validation, pure-Rust GGUF
//! header inspection, and multi-repository model discovery with deduplication.

pub mod config;
pub mod discovery;
pub mod gguf;
