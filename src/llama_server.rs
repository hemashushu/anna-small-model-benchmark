//! Sequential `llama-server` lifecycle controller with OOM fallback ladder.

use std::collections::{HashMap, VecDeque};
use std::io::{BufRead, BufReader};
use std::path::Path;
use std::process::{Child, Command, Stdio};
use std::sync::{Arc, Mutex, OnceLock};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};

use crate::config::{AppConfig, LlamaCppConfig};
use crate::discovery::DiscoveredModel;
use crate::llama_client::{LlamaClient, ServerProps};
use crate::telemetry::{
    MemorySnapshot, capture_memory_snapshot, resolve_reasoning_budget, resolve_thinking_enabled,
};
use crate::vram::{LoadPlanCandidate, build_vram_aware_load_plan};

/// GPU/CPU layer offload mode achieved when loading a model.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub enum OffloadMode {
    /// All layers offloaded to GPU (`gpu_layers = 999` or configured full value).
    FullGpu,
    /// Partial GPU layer offload after full GPU OOM fallback.
    PartialGpu {
        /// Number of layers offloaded to GPU.
        gpu_layers: i32,
        /// Total transformer block count from GGUF metadata, if known.
        total_layers: Option<u64>,
    },
    /// CPU-only fallback (`gpu_layers = 0`).
    CpuOnly,
}

/// Outcome of a single attempt on the VRAM-aware OOM fallback ladder.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct LoadAttemptRecord {
    /// Context size requested for this attempt.
    pub ctx_requested: u32,
    /// KV-cache key type requested for this attempt.
    pub kv_cache_type_k: String,
    /// KV-cache value type requested for this attempt.
    pub kv_cache_type_v: String,
    /// `--n-gpu-layers` argument passed for this attempt.
    pub gpu_layers: i32,
    /// Intended offload mode for this attempt.
    pub offload_mode: OffloadMode,
    /// Pre-flight estimated total VRAM in bytes.
    pub estimated_vram_bytes: Option<u64>,
    /// Measured idle GPU VRAM usage in bytes after server startup, if reached.
    pub actual_idle_vram_bytes: Option<u64>,
    /// Whether `llama-server` reached `/health` `"ok"` and passed VRAM/offload guards.
    pub succeeded: bool,
    /// Duration of this load attempt in milliseconds.
    pub elapsed_ms: f64,
    /// Truncated failure summary if this attempt failed.
    pub error_summary: Option<String>,
}

/// Complete loading report for one model candidate.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ModelLoadReport {
    /// Whether any attempt on the fallback ladder succeeded.
    pub succeeded: bool,
    /// Successful attempt's load duration in milliseconds.
    pub load_time_ms: Option<f64>,
    /// Actual context size loaded by `llama-server` (`GET /props` `n_ctx`).
    pub ctx_loaded: Option<u32>,
    /// Effective GPU/CPU offload mode of the loaded server.
    pub offload_mode: Option<OffloadMode>,
    /// `--n-gpu-layers` value used by the successful load.
    pub gpu_layers_loaded: Option<i32>,
    /// Effective KV-cache type for K.
    pub kv_cache_type_k: String,
    /// Effective KV-cache type for V.
    pub kv_cache_type_v: String,
    /// Whether Flash Attention was enabled.
    pub flash_attn: bool,
    /// Configured GPU VRAM budget in bytes (`total - reserve`), if known.
    pub vram_budget_bytes: Option<u64>,
    /// Total GPU VRAM in bytes, if detected.
    pub vram_total_bytes: Option<u64>,
    /// Pre-flight estimated VRAM for the loaded configuration (or minimum across rejected steps).
    pub estimated_vram_bytes: Option<u64>,
    /// Whether context length was stepped down below the primary target (e.g., 32K -> 16K/8K).
    pub ctx_downgraded: bool,
    /// Whether KV-cache quantization was downgraded (e.g., `f16` -> `q8_0`).
    pub kv_cache_downgraded: bool,
    /// Whether this model was abandoned because no configuration fits inside the VRAM budget.
    pub vram_skipped: bool,
    /// Diagnostic summaries of candidates rejected pre-flight for exceeding VRAM budget.
    pub preflight_rejected_steps: Vec<String>,
    /// Chronological list of all load attempts executed.
    pub attempts: Vec<LoadAttemptRecord>,
    /// Terminal error summary when `succeeded == false`.
    pub error: Option<String>,
}

/// CLI flag capabilities probed from `<server_bin> --help`.
#[derive(Debug, Clone, Default)]
pub struct ServerCliCapabilities {
    /// Supports `--no-mmproj` to disable automatic multimodal projector loading.
    pub supports_no_mmproj: bool,
    /// Supports `--no-mmproj-auto`.
    pub supports_no_mmproj_auto: bool,
    /// Supports `--model-draft` / `--spec-draft-model`.
    pub supports_model_draft: bool,
    /// Supports `--spec-type`.
    pub supports_spec_type: bool,
    /// Supports `--spec-type none`.
    pub supports_spec_type_none: bool,
    /// Supports `--spec-type draft-mtp`.
    pub supports_spec_draft_mtp: bool,
    /// Supports `--spec-type draft-dflash`.
    pub supports_spec_draft_dflash: bool,
    /// Supports `--spec-type draft-dspark`.
    pub supports_spec_draft_dspark: bool,
    /// Supports `--spec-type draft-eagle3`.
    pub supports_spec_draft_eagle3: bool,
    /// Supports `--reasoning-budget`.
    pub supports_reasoning_budget: bool,
    /// Supports `--reasoning-budget-message`.
    pub supports_reasoning_budget_message: bool,
}

/// Probes `<server_bin> --help` once and caches the supported optional CLI flags.
pub fn probe_server_cli_capabilities(server_bin: &str) -> ServerCliCapabilities {
    static CACHE: OnceLock<Mutex<HashMap<String, ServerCliCapabilities>>> = OnceLock::new();
    let cache = CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    if let Ok(guard) = cache.lock()
        && let Some(caps) = guard.get(server_bin)
    {
        return caps.clone();
    }

    let caps = match Command::new(server_bin).arg("--help").output() {
        Ok(out) => {
            let text = format!(
                "{}\n{}",
                String::from_utf8_lossy(&out.stdout),
                String::from_utf8_lossy(&out.stderr)
            );
            parse_server_help_capabilities(&text)
        }
        Err(_) => ServerCliCapabilities::default(),
    };

    if let Ok(mut guard) = cache.lock() {
        guard.insert(server_bin.to_string(), caps.clone());
    }
    caps
}

fn parse_server_help_capabilities(help_text: &str) -> ServerCliCapabilities {
    ServerCliCapabilities {
        supports_no_mmproj: help_text.contains("--no-mmproj"),
        supports_no_mmproj_auto: help_text.contains("--no-mmproj-auto"),
        supports_model_draft: help_text.contains("--model-draft")
            || help_text.contains("--spec-draft-model"),
        supports_spec_type: help_text.contains("--spec-type"),
        supports_spec_type_none: help_text.contains("--spec-type") && help_text.contains("none"),
        supports_spec_draft_mtp: help_text.contains("draft-mtp"),
        supports_spec_draft_dflash: help_text.contains("draft-dflash"),
        supports_spec_draft_dspark: help_text.contains("draft-dspark"),
        supports_spec_draft_eagle3: help_text.contains("draft-eagle3"),
        supports_reasoning_budget: help_text.contains("--reasoning-budget"),
        supports_reasoning_budget_message: help_text.contains("--reasoning-budget-message"),
    }
}

/// Active running `llama-server` instance owned by the benchmark runner.
pub struct LlamaServerHandle {
    child: Child,
    client: LlamaClient,
    load_report: ModelLoadReport,
    props: ServerProps,
    pre_load_memory: MemorySnapshot,
    idle_loaded_memory: MemorySnapshot,
    _log_threads: Vec<JoinHandle<()>>,
}

impl LlamaServerHandle {
    /// Launches `llama-server` sequentially across the VRAM-aware fallback ladder.
    ///
    /// Returns `Ok(handle)` on the first configuration that fits within the GPU VRAM budget
    /// without silent CPU layer spill, or `Err(load_report)` (with `vram_skipped = true`
    /// when VRAM constraints prevented loading).
    pub fn launch_with_fallback(
        model: &DiscoveredModel,
        config: &AppConfig,
    ) -> Result<Self, Box<ModelLoadReport>> {
        let cfg = &config.llama_cpp;
        let thinking_enabled = resolve_thinking_enabled(model, &config.runtime);
        let (reasoning_budget, reasoning_budget_msg) =
            resolve_reasoning_budget(model, &config.runtime, thinking_enabled);
        let cli_caps = probe_server_cli_capabilities(&cfg.server_bin);
        let load_timeout = Duration::from_secs(config.runtime.load_timeout_secs);

        let pre_load_memory = capture_memory_snapshot(None);
        let vram_plan = build_vram_aware_load_plan(model, cfg, &pre_load_memory);

        let preflight_rejected_steps: Vec<String> = vram_plan
            .rejected_candidates
            .iter()
            .map(format_candidate_estimate)
            .collect();

        if vram_plan.eligible_candidates.is_empty() {
            let reason = format!(
                "pre-flight VRAM estimate exceeds budget ({}) even at lowest context/KV step",
                vram_plan
                    .vram_budget_bytes
                    .map_or_else(|| "unknown".to_string(), format_gib)
            );
            return Err(Box::new(ModelLoadReport {
                succeeded: false,
                load_time_ms: None,
                ctx_loaded: None,
                offload_mode: None,
                gpu_layers_loaded: None,
                kv_cache_type_k: cfg.kv_cache_type_k.clone(),
                kv_cache_type_v: cfg.kv_cache_type_v.clone(),
                flash_attn: cfg.flash_attn,
                vram_budget_bytes: vram_plan.vram_budget_bytes,
                vram_total_bytes: vram_plan.vram_total_bytes,
                estimated_vram_bytes: vram_plan.min_estimated_vram_bytes,
                ctx_downgraded: false,
                kv_cache_downgraded: false,
                vram_skipped: true,
                preflight_rejected_steps,
                attempts: Vec::new(),
                error: Some(reason),
            }));
        }

        let mut baseline_extra = Vec::new();
        if cli_caps.supports_spec_type_none {
            baseline_extra.push("--spec-type".to_string());
            baseline_extra.push("none".to_string());
        }

        let mut attempts = Vec::new();

        for cand in vram_plan.eligible_candidates {
            let effective_port = pick_available_port(&cfg.host, cfg.port);
            if effective_port != cfg.port && attempts.is_empty() {
                eprintln!(
                    "  [port-fallback] configured port {} is in use; using free port {}",
                    cfg.port, effective_port
                );
            }
            let client = LlamaClient::new(cfg.host.clone(), effective_port);
            let attempt_start = Instant::now();
            match try_single_launch(
                model,
                cfg,
                &cli_caps,
                effective_port,
                &client,
                cand.ctx_requested,
                &cand.kv_cache_type_k,
                &cand.kv_cache_type_v,
                cand.gpu_layers,
                1,
                thinking_enabled,
                reasoning_budget,
                reasoning_budget_msg.as_deref(),
                &baseline_extra,
                load_timeout,
            ) {
                Ok((mut child, props, log_threads, ring)) => {
                    let elapsed_ms = attempt_start.elapsed().as_secs_f64() * 1000.0;
                    let idle_loaded_memory = capture_memory_snapshot(Some(child.id()));
                    let actual_vram = idle_loaded_memory.vram_used_bytes;

                    // Verify process is still alive.
                    if let Ok(Some(status)) = child.try_wait() {
                        attempts.push(LoadAttemptRecord {
                            ctx_requested: cand.ctx_requested,
                            kv_cache_type_k: cand.kv_cache_type_k,
                            kv_cache_type_v: cand.kv_cache_type_v,
                            gpu_layers: cand.gpu_layers,
                            offload_mode: cand.offload_mode,
                            estimated_vram_bytes: Some(cand.vram_estimate.total_estimated_bytes),
                            actual_idle_vram_bytes: actual_vram,
                            succeeded: false,
                            elapsed_ms,
                            error_summary: Some(format!(
                                "llama-server exited ({status}) immediately after health ok"
                            )),
                        });
                        continue;
                    }

                    // Post-load VRAM budget guard.
                    if let (Some(budget), Some(used)) = (vram_plan.vram_budget_bytes, actual_vram)
                        && used > budget
                    {
                        let msg = format!(
                            "post-load VRAM {} exceeds budget {}",
                            format_gib(used),
                            format_gib(budget)
                        );
                        eprintln!("  [vram-guard] {} -> retrying lower tier", msg);
                        let _ = child.kill();
                        let _ = child.wait();
                        thread::sleep(Duration::from_millis(250));
                        attempts.push(LoadAttemptRecord {
                            ctx_requested: cand.ctx_requested,
                            kv_cache_type_k: cand.kv_cache_type_k,
                            kv_cache_type_v: cand.kv_cache_type_v,
                            gpu_layers: cand.gpu_layers,
                            offload_mode: cand.offload_mode,
                            estimated_vram_bytes: Some(cand.vram_estimate.total_estimated_bytes),
                            actual_idle_vram_bytes: actual_vram,
                            succeeded: false,
                            elapsed_ms,
                            error_summary: Some(msg),
                        });
                        continue;
                    }

                    // Silent partial CPU offload guard when FullGpu was required.
                    if cand.offload_mode == OffloadMode::FullGpu
                        && let Some((offloaded, total)) = detect_partial_offload_from_logs(&ring)
                    {
                        let msg = format!(
                            "detected silent partial CPU offload ({offloaded}/{total} layers on GPU)"
                        );
                        eprintln!("  [vram-guard] {} -> retrying lower tier", msg);
                        let _ = child.kill();
                        let _ = child.wait();
                        thread::sleep(Duration::from_millis(250));
                        attempts.push(LoadAttemptRecord {
                            ctx_requested: cand.ctx_requested,
                            kv_cache_type_k: cand.kv_cache_type_k,
                            kv_cache_type_v: cand.kv_cache_type_v,
                            gpu_layers: cand.gpu_layers,
                            offload_mode: cand.offload_mode,
                            estimated_vram_bytes: Some(cand.vram_estimate.total_estimated_bytes),
                            actual_idle_vram_bytes: actual_vram,
                            succeeded: false,
                            elapsed_ms,
                            error_summary: Some(msg),
                        });
                        continue;
                    }

                    let ctx_loaded = props.n_ctx.unwrap_or(cand.ctx_requested);
                    attempts.push(LoadAttemptRecord {
                        ctx_requested: cand.ctx_requested,
                        kv_cache_type_k: cand.kv_cache_type_k.clone(),
                        kv_cache_type_v: cand.kv_cache_type_v.clone(),
                        gpu_layers: cand.gpu_layers,
                        offload_mode: cand.offload_mode.clone(),
                        estimated_vram_bytes: Some(cand.vram_estimate.total_estimated_bytes),
                        actual_idle_vram_bytes: actual_vram,
                        succeeded: true,
                        elapsed_ms,
                        error_summary: None,
                    });

                    let load_report = ModelLoadReport {
                        succeeded: true,
                        load_time_ms: Some(elapsed_ms),
                        ctx_loaded: Some(ctx_loaded),
                        offload_mode: Some(cand.offload_mode),
                        gpu_layers_loaded: Some(cand.gpu_layers),
                        kv_cache_type_k: cand.kv_cache_type_k,
                        kv_cache_type_v: cand.kv_cache_type_v,
                        flash_attn: cfg.flash_attn,
                        vram_budget_bytes: vram_plan.vram_budget_bytes,
                        vram_total_bytes: vram_plan.vram_total_bytes,
                        estimated_vram_bytes: Some(cand.vram_estimate.total_estimated_bytes),
                        ctx_downgraded: cand.ctx_downgraded,
                        kv_cache_downgraded: cand.kv_cache_downgraded,
                        vram_skipped: false,
                        preflight_rejected_steps,
                        attempts,
                        error: None,
                    };

                    return Ok(Self {
                        child,
                        client,
                        load_report,
                        props,
                        pre_load_memory,
                        idle_loaded_memory,
                        _log_threads: log_threads,
                    });
                }
                Err(err_msg) => {
                    let elapsed_ms = attempt_start.elapsed().as_secs_f64() * 1000.0;
                    attempts.push(LoadAttemptRecord {
                        ctx_requested: cand.ctx_requested,
                        kv_cache_type_k: cand.kv_cache_type_k,
                        kv_cache_type_v: cand.kv_cache_type_v,
                        gpu_layers: cand.gpu_layers,
                        offload_mode: cand.offload_mode,
                        estimated_vram_bytes: Some(cand.vram_estimate.total_estimated_bytes),
                        actual_idle_vram_bytes: None,
                        succeeded: false,
                        elapsed_ms,
                        error_summary: Some(err_msg),
                    });
                }
            }
        }

        let last_err = attempts
            .last()
            .and_then(|a| a.error_summary.clone())
            .unwrap_or_else(|| "all load attempts failed".to_string());
        let vram_skipped = !cfg.allow_partial_offload_fallback;

        Err(Box::new(ModelLoadReport {
            succeeded: false,
            load_time_ms: None,
            ctx_loaded: None,
            offload_mode: None,
            gpu_layers_loaded: None,
            kv_cache_type_k: cfg.kv_cache_type_k.clone(),
            kv_cache_type_v: cfg.kv_cache_type_v.clone(),
            flash_attn: cfg.flash_attn,
            vram_budget_bytes: vram_plan.vram_budget_bytes,
            vram_total_bytes: vram_plan.vram_total_bytes,
            estimated_vram_bytes: vram_plan.min_estimated_vram_bytes,
            ctx_downgraded: false,
            kv_cache_downgraded: false,
            vram_skipped,
            preflight_rejected_steps,
            attempts,
            error: Some(last_err),
        }))
    }

    /// Launches a short-lived `llama-server` instance with speculative decoding enabled
    /// (native MTP or external draft model) for speed & VRAM delta measurement.
    pub fn launch_speculative(
        model: &DiscoveredModel,
        config: &AppConfig,
        ctx_req: u32,
        kv_k: &str,
        kv_v: &str,
        spec_type_arg: Option<&str>,
        draft_model_path: Option<&Path>,
    ) -> Result<Self, String> {
        let cfg = &config.llama_cpp;
        let cli_caps = probe_server_cli_capabilities(&cfg.server_bin);
        let thinking_enabled = resolve_thinking_enabled(model, &config.runtime);
        let (reasoning_budget, reasoning_budget_msg) =
            resolve_reasoning_budget(model, &config.runtime, thinking_enabled);
        let load_timeout = Duration::from_secs(config.runtime.load_timeout_secs);

        let mut extra_flags = Vec::new();
        if let Some(st) = spec_type_arg
            && cli_caps.supports_spec_type
        {
            extra_flags.push("--spec-type".to_string());
            extra_flags.push(st.to_string());
        }
        if let Some(dp) = draft_model_path {
            if !cli_caps.supports_model_draft {
                return Err("llama-server does not support --model-draft".to_string());
            }
            extra_flags.push("--model-draft".to_string());
            extra_flags.push(dp.to_string_lossy().into_owned());
        }
        if extra_flags.is_empty() {
            return Err("llama-server lacks speculative decoding CLI flags".to_string());
        }

        let pre_load_memory = capture_memory_snapshot(None);
        let (_, budget) = crate::vram::resolve_vram_budget(cfg, &pre_load_memory);
        let effective_port = pick_available_port(&cfg.host, cfg.port);
        let client = LlamaClient::new(cfg.host.clone(), effective_port);
        let attempt_start = Instant::now();

        let (mut child, props, log_threads, ring) = try_single_launch(
            model,
            cfg,
            &cli_caps,
            effective_port,
            &client,
            ctx_req,
            kv_k,
            kv_v,
            cfg.gpu_layers,
            1,
            thinking_enabled,
            reasoning_budget,
            reasoning_budget_msg.as_deref(),
            &extra_flags,
            load_timeout,
        )?;
        let elapsed_ms = attempt_start.elapsed().as_secs_f64() * 1000.0;
        let idle_loaded_memory = capture_memory_snapshot(Some(child.id()));

        if let Ok(Some(status)) = child.try_wait() {
            return Err(format!(
                "speculative llama-server exited immediately ({status})"
            ));
        }
        if let (Some(b), Some(used)) = (budget, idle_loaded_memory.vram_used_bytes)
            && used > b
        {
            let _ = child.kill();
            let _ = child.wait();
            return Err(format!(
                "speculative load exceeded VRAM budget ({} > {})",
                format_gib(used),
                format_gib(b)
            ));
        }
        if cfg.gpu_layers > 0
            && let Some((offloaded, total)) = detect_partial_offload_from_logs(&ring)
        {
            let _ = child.kill();
            let _ = child.wait();
            return Err(format!(
                "speculative load triggered CPU offload ({offloaded}/{total} layers)"
            ));
        }

        let ctx_loaded = props.n_ctx.unwrap_or(ctx_req);
        let load_report = ModelLoadReport {
            succeeded: true,
            load_time_ms: Some(elapsed_ms),
            ctx_loaded: Some(ctx_loaded),
            offload_mode: Some(OffloadMode::FullGpu),
            gpu_layers_loaded: Some(cfg.gpu_layers),
            kv_cache_type_k: kv_k.to_string(),
            kv_cache_type_v: kv_v.to_string(),
            flash_attn: cfg.flash_attn,
            vram_budget_bytes: budget,
            vram_total_bytes: pre_load_memory.vram_total_bytes,
            estimated_vram_bytes: None,
            ctx_downgraded: false,
            kv_cache_downgraded: false,
            vram_skipped: false,
            preflight_rejected_steps: Vec::new(),
            attempts: Vec::new(),
            error: None,
        };

        Ok(Self {
            child,
            client,
            load_report,
            props,
            pre_load_memory,
            idle_loaded_memory,
            _log_threads: log_threads,
        })
    }

    /// Launches a multi-slot (`-np N`) `llama-server` for parallel capability task execution,
    /// stepping down from `desired_slots` to `1` if actual VRAM exceeds budget or triggers CPU offload.
    ///
    /// Returns `(handle, actual_slots, slot_ctx)`.
    pub fn launch_for_parallel_tasks(
        model: &DiscoveredModel,
        config: &AppConfig,
        slot_ctx: u32,
        desired_slots: u32,
        kv_k: &str,
        kv_v: &str,
    ) -> Result<(Self, u32, u32), String> {
        let cfg = &config.llama_cpp;
        let cli_caps = probe_server_cli_capabilities(&cfg.server_bin);
        let thinking_enabled = resolve_thinking_enabled(model, &config.runtime);
        let (reasoning_budget, reasoning_budget_msg) =
            resolve_reasoning_budget(model, &config.runtime, thinking_enabled);
        let load_timeout = Duration::from_secs(config.runtime.load_timeout_secs);

        let mut baseline_extra = Vec::new();
        if cli_caps.supports_spec_type_none {
            baseline_extra.push("--spec-type".to_string());
            baseline_extra.push("none".to_string());
        }

        let pre_load_memory = capture_memory_snapshot(None);
        let (_, budget) = crate::vram::resolve_vram_budget(cfg, &pre_load_memory);
        let mut last_err = String::from("no parallel slots attempted");

        for slots in (1..=desired_slots.max(1)).rev() {
            let total_ctx = slot_ctx.saturating_mul(slots);
            let effective_port = pick_available_port(&cfg.host, cfg.port);
            let client = LlamaClient::new(cfg.host.clone(), effective_port);
            let attempt_start = Instant::now();

            match try_single_launch(
                model,
                cfg,
                &cli_caps,
                effective_port,
                &client,
                total_ctx,
                kv_k,
                kv_v,
                cfg.gpu_layers,
                slots,
                thinking_enabled,
                reasoning_budget,
                reasoning_budget_msg.as_deref(),
                &baseline_extra,
                load_timeout,
            ) {
                Ok((mut child, props, log_threads, ring)) => {
                    let elapsed_ms = attempt_start.elapsed().as_secs_f64() * 1000.0;
                    let idle_loaded_memory = capture_memory_snapshot(Some(child.id()));
                    let actual_vram = idle_loaded_memory.vram_used_bytes;

                    if let Ok(Some(status)) = child.try_wait() {
                        last_err = format!("parallel llama-server (-np {slots}) exited ({status})");
                        if slots > 1 {
                            eprintln!(
                                "  [parallel-vram-guard] {} -> retrying -np {}",
                                last_err,
                                slots - 1
                            );
                        }
                        continue;
                    }

                    if let (Some(b), Some(used)) = (budget, actual_vram)
                        && used > b
                    {
                        last_err = format!(
                            "post-load VRAM {} exceeds budget {} at -np {slots}",
                            format_gib(used),
                            format_gib(b)
                        );
                        let _ = child.kill();
                        let _ = child.wait();
                        thread::sleep(Duration::from_millis(250));
                        if slots > 1 {
                            eprintln!(
                                "  [parallel-vram-guard] {} -> retrying -np {}",
                                last_err,
                                slots - 1
                            );
                            continue;
                        }
                        return Err(last_err);
                    }

                    if cfg.gpu_layers > 0
                        && let Some((offloaded, total)) = detect_partial_offload_from_logs(&ring)
                    {
                        last_err = format!(
                            "detected CPU offload ({offloaded}/{total} layers) at -np {slots}"
                        );
                        let _ = child.kill();
                        let _ = child.wait();
                        thread::sleep(Duration::from_millis(250));
                        if slots > 1 {
                            eprintln!(
                                "  [parallel-vram-guard] {} -> retrying -np {}",
                                last_err,
                                slots - 1
                            );
                            continue;
                        }
                        return Err(last_err);
                    }

                    let actual_total_ctx = props.n_ctx.unwrap_or(total_ctx);
                    let actual_slot_ctx = (actual_total_ctx / slots).max(1);
                    let load_report = ModelLoadReport {
                        succeeded: true,
                        load_time_ms: Some(elapsed_ms),
                        ctx_loaded: Some(actual_total_ctx),
                        offload_mode: Some(if cfg.gpu_layers == 0 {
                            OffloadMode::CpuOnly
                        } else {
                            OffloadMode::FullGpu
                        }),
                        gpu_layers_loaded: Some(cfg.gpu_layers),
                        kv_cache_type_k: kv_k.to_string(),
                        kv_cache_type_v: kv_v.to_string(),
                        flash_attn: cfg.flash_attn,
                        vram_budget_bytes: budget,
                        vram_total_bytes: pre_load_memory.vram_total_bytes,
                        estimated_vram_bytes: None,
                        ctx_downgraded: false,
                        kv_cache_downgraded: false,
                        vram_skipped: false,
                        preflight_rejected_steps: Vec::new(),
                        attempts: Vec::new(),
                        error: None,
                    };

                    return Ok((
                        Self {
                            child,
                            client,
                            load_report,
                            props,
                            pre_load_memory,
                            idle_loaded_memory,
                            _log_threads: log_threads,
                        },
                        slots,
                        actual_slot_ctx,
                    ));
                }
                Err(err_msg) => {
                    last_err = err_msg;
                    if slots > 1 {
                        eprintln!(
                            "  [parallel-vram-guard] -np {slots} failed ({last_err}) -> retrying -np {}",
                            slots - 1
                        );
                    }
                }
            }
        }

        Err(last_err)
    }

    /// Returns the OS PID of the running `llama-server` child process.
    pub fn pid(&self) -> u32 {
        self.child.id()
    }

    /// Returns the HTTP client bound to this running `llama-server`.
    pub fn client(&self) -> &LlamaClient {
        &self.client
    }

    /// Returns the load report including fallback attempt history.
    pub fn load_report(&self) -> &ModelLoadReport {
        &self.load_report
    }

    /// Returns server `/props` fetched after model load.
    pub fn props(&self) -> &ServerProps {
        &self.props
    }

    /// Returns the pre-load memory snapshot.
    pub fn pre_load_memory(&self) -> &MemorySnapshot {
        &self.pre_load_memory
    }

    /// Returns the idle loaded memory snapshot.
    pub fn idle_loaded_memory(&self) -> &MemorySnapshot {
        &self.idle_loaded_memory
    }
}

impl Drop for LlamaServerHandle {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
        // Give Vulkan/DRM driver a brief moment to reclaim VRAM before the next model loads.
        thread::sleep(Duration::from_millis(250));
    }
}

/// Formats a candidate step summary (`"<ctx>/<kv>: est X.XX GiB"`).
pub fn format_candidate_estimate(cand: &LoadPlanCandidate) -> String {
    format!(
        "{}/{}-{}: est {}",
        cand.ctx_requested,
        cand.kv_cache_type_k,
        cand.kv_cache_type_v,
        format_gib(cand.vram_estimate.total_estimated_bytes)
    )
}

fn format_gib(bytes: u64) -> String {
    format!("{:.2} GiB", bytes as f64 / (1024.0 * 1024.0 * 1024.0))
}

fn detect_partial_offload_from_logs(ring: &Arc<Mutex<VecDeque<String>>>) -> Option<(u64, u64)> {
    let guard = ring.lock().ok()?;
    for line in guard.iter() {
        let lower = line.to_ascii_lowercase();
        if let Some(pos) = lower.find("offloaded ")
            && let Some(after) = lower[pos + "offloaded ".len()..].split_whitespace().next()
            && let Some((a_str, b_str)) = after.split_once('/')
            && let (Ok(offloaded), Ok(total)) = (a_str.parse::<u64>(), b_str.parse::<u64>())
            && total > 0
            && offloaded < total
        {
            return Some((offloaded, total));
        }
    }
    None
}

/// Computes the deterministic `(ctx_requested, gpu_layers, OffloadMode)` fallback ladder.
pub fn build_load_plan(
    model: &DiscoveredModel,
    cfg: &LlamaCppConfig,
) -> Vec<(u32, i32, OffloadMode)> {
    let plan = build_vram_aware_load_plan(model, cfg, &MemorySnapshot::default());
    plan.eligible_candidates
        .into_iter()
        .map(|c| (c.ctx_requested, c.gpu_layers, c.offload_mode))
        .collect()
}

/// Queries `<server_bin> --version` once for runtime metadata logging.
pub fn query_llama_server_version(server_bin: &str) -> Option<String> {
    let out = Command::new(server_bin).arg("--version").output().ok()?;
    let combined = format!(
        "{}\n{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    combined
        .lines()
        .map(str::trim)
        .find(|l| l.contains("version:") || l.contains("build"))
        .or_else(|| combined.lines().map(str::trim).find(|l| !l.is_empty()))
        .map(str::to_string)
}

fn pick_available_port(host: &str, preferred_port: u16) -> u16 {
    if let Ok(listener) = std::net::TcpListener::bind((host, preferred_port)) {
        drop(listener);
        return preferred_port;
    }
    if let Ok(listener) = std::net::TcpListener::bind((host, 0))
        && let Ok(addr) = listener.local_addr()
    {
        return addr.port();
    }
    preferred_port
}

type LaunchSuccess = (
    Child,
    ServerProps,
    Vec<JoinHandle<()>>,
    Arc<Mutex<VecDeque<String>>>,
);

#[allow(clippy::too_many_arguments)]
fn try_single_launch(
    model: &DiscoveredModel,
    cfg: &LlamaCppConfig,
    cli_caps: &ServerCliCapabilities,
    port: u16,
    client: &LlamaClient,
    ctx_req: u32,
    kv_cache_type_k: &str,
    kv_cache_type_v: &str,
    gpu_layers: i32,
    parallel_slots: u32,
    thinking_enabled: bool,
    reasoning_budget_tokens: Option<u32>,
    reasoning_budget_message: Option<&str>,
    extra_launch_args: &[String],
    load_timeout: Duration,
) -> Result<LaunchSuccess, String> {
    let model_path = model.canonical_paths.first().unwrap_or(&model.primary_path);

    let mut cmd = Command::new(&cfg.server_bin);
    cmd.arg("-m")
        .arg(model_path)
        .arg("--host")
        .arg(&cfg.host)
        .arg("--port")
        .arg(port.to_string())
        .arg("-np")
        .arg(parallel_slots.max(1).to_string())
        .arg("--fit")
        .arg("off")
        .arg("--jinja")
        .arg("-ngl")
        .arg(gpu_layers.to_string())
        .arg("-c")
        .arg(ctx_req.to_string())
        .arg("-ctk")
        .arg(kv_cache_type_k)
        .arg("-ctv")
        .arg(kv_cache_type_v)
        .arg("--flash-attn")
        .arg(if cfg.flash_attn { "on" } else { "off" })
        .arg("--reasoning")
        .arg(if thinking_enabled { "on" } else { "off" })
        .arg("--no-warmup");

    if thinking_enabled
        && let Some(budget) = reasoning_budget_tokens
        && cli_caps.supports_reasoning_budget
    {
        cmd.arg("--reasoning-budget").arg(budget.to_string());
        if let Some(msg) = reasoning_budget_message
            && !msg.is_empty()
            && cli_caps.supports_reasoning_budget_message
        {
            cmd.arg("--reasoning-budget-message").arg(msg);
        }
    }

    if cfg.disable_multimodal {
        if cli_caps.supports_no_mmproj {
            cmd.arg("--no-mmproj");
        } else if cli_caps.supports_no_mmproj_auto {
            cmd.arg("--no-mmproj-auto");
        }
    }

    cmd.args(extra_launch_args)
        .args(&cfg.extra_args)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());

    for env in &cfg.extra_env {
        cmd.env(&env.key, &env.value);
    }

    let mut child = cmd
        .spawn()
        .map_err(|e| format!("failed to spawn {}: {e}", cfg.server_bin))?;

    let ring = Arc::new(Mutex::new(VecDeque::<String>::with_capacity(128)));
    let mut log_threads = Vec::new();
    if let Some(stdout) = child.stdout.take() {
        log_threads.push(spawn_log_drainer(stdout, Arc::clone(&ring)));
    }
    if let Some(stderr) = child.stderr.take() {
        log_threads.push(spawn_log_drainer(stderr, Arc::clone(&ring)));
    }

    let started = Instant::now();
    loop {
        if let Ok(Some(status)) = child.try_wait() {
            thread::sleep(Duration::from_millis(50));
            let tail = format_ring_tail(&ring);
            return Err(format!("llama-server exited ({status}): {tail}"));
        }

        if started.elapsed() >= load_timeout {
            let _ = child.kill();
            let _ = child.wait();
            let tail = format_ring_tail(&ring);
            return Err(format!(
                "load timed out after {}s: {tail}",
                load_timeout.as_secs()
            ));
        }

        match client.health(Duration::from_millis(1000)) {
            Ok(true) => break,
            Ok(false) | Err(_) => {
                thread::sleep(Duration::from_millis(40));
            }
        }
    }

    let props = match client.props(Duration::from_secs(5)) {
        Ok(p) => p,
        Err(e) => {
            let _ = child.kill();
            let _ = child.wait();
            return Err(format!("GET /props failed after health ok: {e}"));
        }
    };

    Ok((child, props, log_threads, ring))
}

fn spawn_log_drainer<R: std::io::Read + Send + 'static>(
    stream: R,
    ring: Arc<Mutex<VecDeque<String>>>,
) -> JoinHandle<()> {
    thread::spawn(move || {
        let reader = BufReader::new(stream);
        for line in reader.lines().map_while(Result::ok) {
            if let Ok(mut guard) = ring.lock() {
                if guard.len() >= 120 {
                    guard.pop_front();
                }
                guard.push_back(line);
            }
        }
    })
}

fn format_ring_tail(ring: &Arc<Mutex<VecDeque<String>>>) -> String {
    let Ok(guard) = ring.lock() else {
        return String::new();
    };
    let tail: Vec<&str> = guard
        .iter()
        .rev()
        .take(10)
        .map(String::as_str)
        .collect::<Vec<_>>()
        .into_iter()
        .rev()
        .collect();
    tail.join(" | ")
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use super::*;
    use crate::config::RepoLayout;
    use crate::discovery::ModelCapabilities;
    use crate::gguf::GgufMetadata;

    fn sample_cfg(allow_partial: bool) -> LlamaCppConfig {
        LlamaCppConfig {
            server_bin: "/usr/bin/llama-server".to_string(),
            cli_bin: "/usr/bin/llama-cli".to_string(),
            bench_bin: "/usr/bin/llama-bench".to_string(),
            host: "127.0.0.1".to_string(),
            port: 18080,
            gpu_layers: 999,
            kv_cache_type_k: "f16".to_string(),
            kv_cache_type_v: "f16".to_string(),
            kv_cache_fallback_type_k: "q8_0".to_string(),
            kv_cache_fallback_type_v: "q8_0".to_string(),
            max_context_cap: 32_768,
            context_fallback_steps: vec![16_384, 8192],
            allow_partial_offload_fallback: allow_partial,
            vram_reserve_bytes: 1_073_741_824,
            vram_budget_override_bytes: None,
            disable_multimodal: true,
            enable_speculative_benchmark: true,
            flash_attn: true,
            extra_args: vec![],
            extra_env: vec![],
        }
    }

    fn sample_model(ctx: Option<u64>, blocks: Option<u64>) -> DiscoveredModel {
        DiscoveredModel {
            id: "test/model-q4".to_string(),
            source_name: "lmstudio".to_string(),
            source_layout: RepoLayout::TwoLevel,
            publisher: "test".to_string(),
            repo: "repo".to_string(),
            model_stem: "model-q4".to_string(),
            normalized_model_name: "model".to_string(),
            quantization: "Q4_K_M".to_string(),
            normalized_quant: "Q4_K_M".to_string(),
            primary_path: PathBuf::from("/tmp/m.gguf"),
            canonical_paths: vec![PathBuf::from("/tmp/m.gguf")],
            part_paths: vec![PathBuf::from("/tmp/m.gguf")],
            total_size_bytes: 1000,
            exact_param_count: 4_000_000_000,
            split_complete: true,
            ready_for_benchmark: true,
            associated_mmproj: vec![],
            associated_draft_models: vec![],
            capabilities: ModelCapabilities::default(),
            metadata: GgufMetadata {
                gguf_version: 3,
                tensor_count: 1,
                kv_count: 1,
                exact_param_count: 4_000_000_000,
                architecture: Some("qwen35".to_string()),
                model_type: Some("model".to_string()),
                name: None,
                basename: None,
                size_label: None,
                file_type_id: None,
                file_type_name: None,
                quantization_version: None,
                context_length: ctx,
                block_count: blocks,
                embedding_length: None,
                feed_forward_length: None,
                attention_head_count: None,
                attention_head_count_kv: None,
                attention_key_length: None,
                attention_value_length: None,
                attention_sliding_window: None,
                attention_key_length_swa: None,
                attention_value_length_swa: None,
                attention_sliding_window_pattern: None,
                attention_shared_kv_layers: None,
                full_attention_interval: None,
                ssm_state_size: None,
                ssm_conv_kernel: None,
                ssm_inner_size: None,
                expert_count: None,
                expert_used_count: None,
                split_no: None,
                split_count: None,
                split_tensors_count: None,
                has_chat_template: true,
                chat_template_mentions_tools: true,
                chat_template_mentions_thinking: true,
                chat_template_supports_reasoning_effort: false,
                chat_template_default_reasoning_effort: None,
                chat_template_reasoning_effort_levels: vec![],
                chat_template_mentions_vision: false,
                chat_template_mentions_audio: false,
                has_vision_encoder: false,
                has_audio_encoder: false,
                projector_type: None,
                has_mtp_tensors: false,
                is_draft_model: false,
                is_auxiliary: false,
            },
        }
    }

    #[test]
    fn builds_load_plan_for_v2_32k_and_partial_flag() {
        let cfg = sample_cfg(false);
        let m128 = sample_model(Some(131_072), Some(32));
        let plan128 = build_load_plan(&m128, &cfg);
        assert_eq!(plan128.len(), 4);
        assert_eq!(
            plan128.iter().map(|(c, _, _)| *c).collect::<Vec<_>>(),
            vec![32_768, 16_384, 8192, 8192]
        );
        assert!(
            plan128
                .iter()
                .all(|(_, _, mode)| *mode == OffloadMode::FullGpu)
        );

        let cfg_partial = sample_cfg(true);
        let plan_partial = build_load_plan(&m128, &cfg_partial);
        assert!(plan_partial.iter().any(|(_, ngl, _)| *ngl == 24));
        assert!(
            plan_partial
                .iter()
                .any(|(c, ngl, m)| *c == 8192 && *ngl == 0 && *m == OffloadMode::CpuOnly)
        );
    }

    #[test]
    fn detects_partial_offload_and_help_flags() {
        let ring = Arc::new(Mutex::new(VecDeque::from([
            "llm_load_tensors: offloaded 20/32 layers to GPU".to_string(),
        ])));
        assert_eq!(detect_partial_offload_from_logs(&ring), Some((20, 32)));

        let ring_full = Arc::new(Mutex::new(VecDeque::from([
            "llm_load_tensors: offloaded 32/32 layers to GPU".to_string(),
        ])));
        assert_eq!(detect_partial_offload_from_logs(&ring_full), None);

        let caps = parse_server_help_capabilities(
            "--no-mmproj --model-draft FNAME --spec-type none,draft-mtp,draft-dflash --reasoning-budget N --reasoning-budget-message MESSAGE",
        );
        assert!(caps.supports_no_mmproj);
        assert!(caps.supports_model_draft);
        assert!(caps.supports_spec_type_none);
        assert!(caps.supports_spec_draft_mtp);
        assert!(caps.supports_spec_draft_dflash);
        assert!(caps.supports_reasoning_budget);
        assert!(caps.supports_reasoning_budget_message);
    }
}
