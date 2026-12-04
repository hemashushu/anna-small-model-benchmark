//! Pre-flight Unsloth-style GPU VRAM estimation and VRAM-aware load ladder planning.
//!
//! Estimates `pre_load_vram + weights + kv_cache(ctx, dtype) + compute_buffer + runtime_overhead`
//! before launching `llama-server`, ensuring a configurable VRAM reserve (default 1 GiB) remains
//! free so models do not silently spill over PCIe into system RAM / GTT.

use crate::config::LlamaCppConfig;
use crate::discovery::DiscoveredModel;
use crate::llama_server::OffloadMode;
use crate::telemetry::MemorySnapshot;

const MIB: u64 = 1024 * 1024;

/// Breakdown of estimated GPU VRAM consumption (in bytes) for a candidate load configuration.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VramEstimate {
    /// Existing VRAM already occupied on the GPU before launching `llama-server`.
    pub pre_load_vram_bytes: u64,
    /// Model weight footprint in bytes (`total_size_bytes`, excluding disabled `mmproj`).
    pub weights_bytes: u64,
    /// Estimated KV-cache (and recurrent SSM state, if hybrid) footprint in bytes.
    pub kv_cache_bytes: u64,
    /// Estimated `llama.cpp` compute scratchpad / graph buffer footprint in bytes.
    pub compute_buffer_bytes: u64,
    /// Fixed driver/CUDA/Vulkan runtime & logits buffer overhead in bytes.
    pub runtime_overhead_bytes: u64,
    /// Sum of all components above.
    pub total_estimated_bytes: u64,
}

/// One candidate step on the VRAM-aware load plan.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LoadPlanCandidate {
    /// Context length (`-c`) requested for this candidate.
    pub ctx_requested: u32,
    /// KV-cache key quantization type (`-ctk`).
    pub kv_cache_type_k: String,
    /// KV-cache value quantization type (`-ctv`).
    pub kv_cache_type_v: String,
    /// `--n-gpu-layers` value.
    pub gpu_layers: i32,
    /// Intended GPU offload mode.
    pub offload_mode: OffloadMode,
    /// Whether `ctx_requested` was stepped down below the initial target context.
    pub ctx_downgraded: bool,
    /// Whether KV-cache dtype was downgraded below primary (`f16` -> `q8_0`).
    pub kv_cache_downgraded: bool,
    /// Pre-flight VRAM estimate for this configuration.
    pub vram_estimate: VramEstimate,
}

/// Complete VRAM-aware load plan partitioning candidates into eligible vs pre-flight rejected.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VramLoadPlan {
    /// Total GPU VRAM reported by DRM sysfs, if available.
    pub vram_total_bytes: Option<u64>,
    /// Maximum allowed total VRAM usage (`total - reserve` or explicit override), if known.
    pub vram_budget_bytes: Option<u64>,
    /// Candidates whose estimated VRAM fits within `vram_budget_bytes` (ordered highest quality first).
    pub eligible_candidates: Vec<LoadPlanCandidate>,
    /// Candidates rejected pre-flight for exceeding `vram_budget_bytes`.
    pub rejected_candidates: Vec<LoadPlanCandidate>,
    /// Lowest total estimated VRAM across all generated candidates, if any.
    pub min_estimated_vram_bytes: Option<u64>,
}

/// Returns approximate bytes per element for a `llama.cpp` KV-cache quantization type.
pub fn kv_dtype_bytes_per_elem(dtype: &str) -> f64 {
    match dtype.trim().to_ascii_lowercase().as_str() {
        "f32" => 4.0,
        "f16" | "bf16" => 2.0,
        "q8_0" => 34.0 / 32.0,
        "q5_0" => 22.0 / 32.0,
        "q5_1" => 24.0 / 32.0,
        "q4_0" => 18.0 / 32.0,
        "q4_1" => 20.0 / 32.0,
        "iq4_nl" => 18.0 / 32.0,
        _ => 2.0,
    }
}

/// Resolves `(vram_total_bytes, vram_budget_bytes)` from config and pre-load memory snapshot.
pub fn resolve_vram_budget(
    cfg: &LlamaCppConfig,
    pre_load: &MemorySnapshot,
) -> (Option<u64>, Option<u64>) {
    let total = pre_load.vram_total_bytes;
    let budget = if let Some(override_bytes) = cfg.vram_budget_override_bytes {
        Some(override_bytes)
    } else {
        total.map(|t| t.saturating_sub(cfg.vram_reserve_bytes))
    };
    (total, budget)
}

/// Estimates total GPU VRAM usage in bytes for a single-slot (`-np 1`) server
/// (pre-load baseline + weights + KV cache + compute + overhead).
pub fn estimate_model_vram(
    model: &DiscoveredModel,
    ctx: u32,
    kv_k: &str,
    kv_v: &str,
    flash_attn: bool,
    pre_load_vram_bytes: u64,
) -> VramEstimate {
    estimate_parallel_model_vram(model, ctx, 1, kv_k, kv_v, flash_attn, pre_load_vram_bytes)
}

/// Estimates total GPU VRAM usage in bytes for a multi-slot (`-np parallel_slots`) `llama-server`
/// where each slot receives `slot_ctx` tokens (`-c slot_ctx * parallel_slots`).
pub fn estimate_parallel_model_vram(
    model: &DiscoveredModel,
    slot_ctx: u32,
    parallel_slots: u32,
    kv_k: &str,
    kv_v: &str,
    flash_attn: bool,
    pre_load_vram_bytes: u64,
) -> VramEstimate {
    let slots = parallel_slots.max(1);
    // Weights only (associated_mmproj is intentionally excluded when disable_multimodal = true).
    let weights_bytes = model.total_size_bytes;
    let kv_cache_bytes =
        estimate_kv_cache_bytes(model, slot_ctx, kv_k, kv_v).saturating_mul(u64::from(slots));
    let compute_buffer_bytes = estimate_compute_buffer_bytes(model, slot_ctx, flash_attn)
        .saturating_add(u64::from(slots.saturating_sub(1)).saturating_mul(128 * MIB));
    let runtime_overhead_bytes = 384 * MIB;

    let total_estimated_bytes = pre_load_vram_bytes
        .saturating_add(weights_bytes)
        .saturating_add(kv_cache_bytes)
        .saturating_add(compute_buffer_bytes)
        .saturating_add(runtime_overhead_bytes);

    VramEstimate {
        pre_load_vram_bytes,
        weights_bytes,
        kv_cache_bytes,
        compute_buffer_bytes,
        runtime_overhead_bytes,
        total_estimated_bytes,
    }
}

/// Plans `(parallel_slots, slot_ctx)` for concurrent capability task execution within the VRAM budget
/// (preserving `cfg.vram_reserve_bytes`, e.g., 1 GiB free headroom).
pub fn plan_parallel_task_slots(
    model: &DiscoveredModel,
    cfg: &LlamaCppConfig,
    ctx_loaded: u32,
    kv_k: &str,
    kv_v: &str,
    max_parallel_tasks: u32,
    pre_load: &MemorySnapshot,
) -> (u32, u32) {
    if max_parallel_tasks <= 1 || cfg.gpu_layers == 0 {
        return (1, ctx_loaded);
    }
    let (_, Some(budget)) = resolve_vram_budget(cfg, pre_load) else {
        return (1, ctx_loaded);
    };

    let slot_ctx = ctx_loaded.min(16_384);
    let pre_load_vram = pre_load.vram_used_bytes.unwrap_or(0);
    for slots in (2..=max_parallel_tasks).rev() {
        let est = estimate_parallel_model_vram(
            model,
            slot_ctx,
            slots,
            kv_k,
            kv_v,
            cfg.flash_attn,
            pre_load_vram,
        );
        if est.total_estimated_bytes <= budget {
            return (slots, slot_ctx);
        }
    }

    (1, ctx_loaded)
}

fn estimate_kv_cache_bytes(model: &DiscoveredModel, ctx: u32, kv_k: &str, kv_v: &str) -> u64 {
    let meta = &model.metadata;
    let bytes_k = kv_dtype_bytes_per_elem(kv_k);
    let bytes_v = kv_dtype_bytes_per_elem(kv_v);

    let blocks = meta.block_count.unwrap_or(32).max(1);
    let hidden = meta.embedding_length;
    let head_count = meta.attention_head_count;

    // Infer key/value head dimensions when explicit key_length/value_length are absent.
    let inferred_head_dim = match (hidden, head_count) {
        (Some(h), Some(hc)) if hc > 0 => Some((h / hc).max(64)),
        _ => None,
    };
    let k_dim = meta
        .attention_key_length
        .or(inferred_head_dim)
        .unwrap_or(128);
    let v_dim = meta
        .attention_value_length
        .or(inferred_head_dim)
        .unwrap_or(128);

    // Compute per-layer KV bytes, accounting for shared-KV layers, SWA windows, and SSM/hybrid layers.
    let active_kv_layers = blocks.saturating_sub(meta.attention_shared_kv_layers.unwrap_or(0));
    let sw_opt = meta.attention_sliding_window.filter(|&w| w > 0);

    let mut attention_kv_bytes: f64 = 0.0;
    let mut ssm_layers: u64 = 0;

    for layer_idx in 0..blocks {
        let hkv = match &meta.attention_head_count_kv {
            Some(list) if list.len() > 1 => list.get(layer_idx as usize).copied().unwrap_or(0),
            Some(list) if !list.is_empty() => {
                let base_hkv = list[0];
                if sw_opt.is_none()
                    && let Some(interval) = meta.full_attention_interval
                    && interval > 1
                {
                    if !(layer_idx + 1).is_multiple_of(interval) {
                        0
                    } else {
                        base_hkv
                    }
                } else {
                    base_hkv
                }
            }
            _ => head_count.map(|h| (h / 4).max(2)).unwrap_or(8),
        };

        if hkv == 0 {
            ssm_layers = ssm_layers.saturating_add(1);
            continue;
        }
        if layer_idx >= active_kv_layers {
            continue;
        }

        let is_swa = sw_opt.is_some()
            && match &meta.attention_sliding_window_pattern {
                Some(pat) => pat.get(layer_idx as usize).copied().unwrap_or(false),
                None => meta
                    .full_attention_interval
                    .is_some_and(|iv| iv > 1 && !(layer_idx + 1).is_multiple_of(iv)),
            };

        let (eff_ctx, lk, lv) = if is_swa {
            let sw = sw_opt.unwrap_or(0);
            (
                sw.saturating_add(512).min(u64::from(ctx)),
                meta.attention_key_length_swa.unwrap_or(k_dim),
                meta.attention_value_length_swa.unwrap_or(v_dim),
            )
        } else {
            (u64::from(ctx), k_dim, v_dim)
        };

        attention_kv_bytes +=
            (hkv as f64) * (lk as f64 * bytes_k + lv as f64 * bytes_v) * (eff_ctx as f64);
    }

    let attention_kv_bytes = attention_kv_bytes.ceil() as u64;

    // Recurrent SSM state (fixed across ctx, e.g. Mamba/GatedDeltaNet layers).
    let ssm_bytes = if ssm_layers > 0 {
        let state_sz = meta.ssm_state_size.unwrap_or(16);
        let conv_k = meta.ssm_conv_kernel.unwrap_or(4);
        let inner = meta
            .ssm_inner_size
            .or(hidden.map(|h| h * 2))
            .unwrap_or(4096);
        // f32 recurrent state + conv buffer per recurrent layer.
        ssm_layers
            .saturating_mul(inner)
            .saturating_mul(state_sz.saturating_add(conv_k))
            .saturating_mul(4)
    } else {
        0
    };

    attention_kv_bytes.saturating_add(ssm_bytes)
}

fn estimate_compute_buffer_bytes(model: &DiscoveredModel, ctx: u32, flash_attn: bool) -> u64 {
    let meta = &model.metadata;
    let hidden = meta.embedding_length.unwrap_or(4096);
    let ffn = meta.feed_forward_length.unwrap_or(hidden.saturating_mul(3));
    let n_heads = meta.attention_head_count.unwrap_or(32);

    // Base scratchpad scales with hidden/ffn activation buffers for ubatch=512 / batch=2048.
    let activation_bytes = hidden
        .saturating_add(ffn)
        .saturating_mul(512)
        .saturating_mul(4);

    // Attention score matrix overhead: tiny with Flash Attention, quadratic with context without FA.
    let attn_scratch = if flash_attn {
        96 * MIB
    } else {
        let ctx_u64 = u64::from(ctx.min(32768));
        n_heads
            .saturating_mul(ctx_u64)
            .saturating_mul(512)
            .saturating_mul(4)
    };

    let raw = (192 * MIB)
        .saturating_add(activation_bytes)
        .saturating_add(attn_scratch);

    // Clamp to a realistic consumer range [256 MiB, 1.5 GiB] when FA is enabled.
    if flash_attn {
        raw.clamp(256 * MIB, 1536 * MIB)
    } else {
        raw.max(256 * MIB)
    }
}

/// Builds a VRAM-aware load ladder ordered from highest quality (`32K / f16`) down to
/// lowest allowed GPU configuration (`8K / q8_0`), filtering out configurations whose
/// estimated VRAM exceeds `vram_budget_bytes`.
pub fn build_vram_aware_load_plan(
    model: &DiscoveredModel,
    cfg: &LlamaCppConfig,
    pre_load: &MemorySnapshot,
) -> VramLoadPlan {
    let (vram_total_bytes, vram_budget_bytes) = resolve_vram_budget(cfg, pre_load);
    let pre_load_vram_bytes = pre_load.vram_used_bytes.unwrap_or(0);

    let initial_ctx = model
        .metadata
        .context_length
        .map(|c| c.min(u64::from(cfg.max_context_cap)) as u32)
        .filter(|&c| c > 0)
        .unwrap_or(cfg.max_context_cap);

    let mut ctx_ladder = vec![initial_ctx];
    for &step in &cfg.context_fallback_steps {
        if step < initial_ctx && !ctx_ladder.contains(&step) {
            ctx_ladder.push(step);
        }
    }

    let primary_mode = if cfg.gpu_layers == 0 {
        OffloadMode::CpuOnly
    } else {
        OffloadMode::FullGpu
    };

    let mut all_candidates = Vec::new();
    for (idx, &ctx) in ctx_ladder.iter().enumerate() {
        let est = estimate_model_vram(
            model,
            ctx,
            &cfg.kv_cache_type_k,
            &cfg.kv_cache_type_v,
            cfg.flash_attn,
            pre_load_vram_bytes,
        );
        all_candidates.push(LoadPlanCandidate {
            ctx_requested: ctx,
            kv_cache_type_k: cfg.kv_cache_type_k.clone(),
            kv_cache_type_v: cfg.kv_cache_type_v.clone(),
            gpu_layers: cfg.gpu_layers,
            offload_mode: primary_mode.clone(),
            ctx_downgraded: idx > 0
                || ctx
                    < cfg.max_context_cap.min(
                        model
                            .metadata
                            .context_length
                            .unwrap_or(u64::from(cfg.max_context_cap))
                            as u32,
                    ),
            kv_cache_downgraded: false,
            vram_estimate: est,
        });
    }

    // Fallback KV-cache quantization step at the lowest context size (e.g., 8192 / q8_0).
    let lowest_ctx = *ctx_ladder.last().unwrap_or(&initial_ctx);
    let kv_differs = !cfg
        .kv_cache_fallback_type_k
        .eq_ignore_ascii_case(&cfg.kv_cache_type_k)
        || !cfg
            .kv_cache_fallback_type_v
            .eq_ignore_ascii_case(&cfg.kv_cache_type_v);
    if kv_differs {
        let est = estimate_model_vram(
            model,
            lowest_ctx,
            &cfg.kv_cache_fallback_type_k,
            &cfg.kv_cache_fallback_type_v,
            cfg.flash_attn,
            pre_load_vram_bytes,
        );
        all_candidates.push(LoadPlanCandidate {
            ctx_requested: lowest_ctx,
            kv_cache_type_k: cfg.kv_cache_fallback_type_k.clone(),
            kv_cache_type_v: cfg.kv_cache_fallback_type_v.clone(),
            gpu_layers: cfg.gpu_layers,
            offload_mode: primary_mode,
            ctx_downgraded: ctx_ladder.len() > 1,
            kv_cache_downgraded: true,
            vram_estimate: est,
        });
    }

    // Optional partial offload fallback only when explicitly enabled in config.
    if cfg.allow_partial_offload_fallback && cfg.gpu_layers > 0 {
        let total_layers = model.metadata.block_count;
        let mut partial_layers: Vec<i32> = match total_layers {
            Some(total) if total > 4 => {
                let t = i32::try_from(total).unwrap_or(32);
                vec![(t * 3) / 4, t / 2, t / 4, 0]
            }
            _ => vec![24, 16, 8, 0],
        };
        partial_layers.retain(|&n| n >= 0 && n < cfg.gpu_layers);
        partial_layers.dedup();

        for ngl in partial_layers {
            let mode = if ngl == 0 {
                OffloadMode::CpuOnly
            } else {
                OffloadMode::PartialGpu {
                    gpu_layers: ngl,
                    total_layers,
                }
            };
            let est = estimate_model_vram(
                model,
                lowest_ctx,
                &cfg.kv_cache_fallback_type_k,
                &cfg.kv_cache_fallback_type_v,
                cfg.flash_attn,
                pre_load_vram_bytes,
            );
            all_candidates.push(LoadPlanCandidate {
                ctx_requested: lowest_ctx,
                kv_cache_type_k: cfg.kv_cache_fallback_type_k.clone(),
                kv_cache_type_v: cfg.kv_cache_fallback_type_v.clone(),
                gpu_layers: ngl,
                offload_mode: mode,
                ctx_downgraded: ctx_ladder.len() > 1,
                kv_cache_downgraded: kv_differs,
                vram_estimate: est,
            });
        }
    }

    let min_estimated_vram_bytes = all_candidates
        .iter()
        .map(|c| c.vram_estimate.total_estimated_bytes)
        .min();

    let mut eligible_candidates = Vec::new();
    let mut rejected_candidates = Vec::new();
    for cand in all_candidates {
        let fits = match vram_budget_bytes {
            Some(budget) => cand.vram_estimate.total_estimated_bytes <= budget,
            None => true,
        };
        if fits || cfg.allow_partial_offload_fallback {
            eligible_candidates.push(cand);
        } else {
            rejected_candidates.push(cand);
        }
    }

    VramLoadPlan {
        vram_total_bytes,
        vram_budget_bytes,
        eligible_candidates,
        rejected_candidates,
        min_estimated_vram_bytes,
    }
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use super::*;
    use crate::config::RepoLayout;
    use crate::discovery::ModelCapabilities;
    use crate::gguf::GgufMetadata;

    const GIB: u64 = 1024 * 1024 * 1024;

    fn sample_cfg() -> LlamaCppConfig {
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
            allow_partial_offload_fallback: false,
            vram_reserve_bytes: GIB,
            vram_budget_override_bytes: None,
            disable_multimodal: true,
            enable_speculative_benchmark: true,
            flash_attn: true,
            extra_args: vec![],
            extra_env: vec![],
        }
    }

    fn sample_model(
        size_bytes: u64,
        blocks: u64,
        hkv: Vec<u64>,
        key_len: u64,
        interval: Option<u64>,
    ) -> DiscoveredModel {
        DiscoveredModel {
            id: "test/model".to_string(),
            source_name: "lmstudio".to_string(),
            source_layout: RepoLayout::TwoLevel,
            publisher: "test".to_string(),
            repo: "repo".to_string(),
            model_stem: "model".to_string(),
            normalized_model_name: "model".to_string(),
            quantization: "Q4_K_M".to_string(),
            normalized_quant: "Q4_K_M".to_string(),
            primary_path: PathBuf::from("/tmp/m.gguf"),
            canonical_paths: vec![PathBuf::from("/tmp/m.gguf")],
            part_paths: vec![PathBuf::from("/tmp/m.gguf")],
            total_size_bytes: size_bytes,
            exact_param_count: 9_000_000_000,
            split_complete: true,
            ready_for_benchmark: true,
            associated_mmproj: vec![],
            associated_draft_models: vec![],
            capabilities: ModelCapabilities::default(),
            metadata: GgufMetadata {
                gguf_version: 3,
                tensor_count: 1,
                kv_count: 1,
                exact_param_count: 9_000_000_000,
                architecture: Some("llama".to_string()),
                model_type: Some("model".to_string()),
                name: None,
                basename: None,
                size_label: None,
                file_type_id: None,
                file_type_name: None,
                quantization_version: None,
                context_length: Some(131_072),
                block_count: Some(blocks),
                embedding_length: Some(4096),
                feed_forward_length: Some(14336),
                attention_head_count: Some(32),
                attention_head_count_kv: Some(hkv),
                attention_key_length: Some(key_len),
                attention_value_length: Some(key_len),
                attention_sliding_window: None,
                attention_key_length_swa: None,
                attention_value_length_swa: None,
                attention_sliding_window_pattern: None,
                attention_shared_kv_layers: None,
                full_attention_interval: interval,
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
                chat_template_mentions_thinking: false,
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

    fn snap_16g() -> MemorySnapshot {
        MemorySnapshot {
            vram_used_bytes: Some(500 * MIB),
            vram_total_bytes: Some(16 * GIB),
            system_ram_used_bytes: None,
            system_ram_total_bytes: None,
            server_rss_bytes: None,
        }
    }

    #[test]
    fn small_model_fits_at_32k_f16() {
        let cfg = sample_cfg();
        let m = sample_model(3 * GIB, 32, vec![8], 128, None);
        let plan = build_vram_aware_load_plan(&m, &cfg, &snap_16g());
        assert_eq!(plan.vram_budget_bytes, Some(15 * GIB));
        assert_eq!(plan.eligible_candidates.len(), 4);
        assert_eq!(plan.eligible_candidates[0].ctx_requested, 32_768);
        assert_eq!(plan.eligible_candidates[0].kv_cache_type_k, "f16");
        assert!(!plan.eligible_candidates[0].ctx_downgraded);
        assert!(!plan.eligible_candidates[0].kv_cache_downgraded);
    }

    #[test]
    fn heavy_kv_model_steps_down_ctx_and_falls_back_to_q8_kv() {
        let cfg = sample_cfg();
        // 11.2 GiB weights, 40 layers, 8 kv heads, head_dim 128 =>
        // At 32K f16: KV ~ 5.0 GiB -> total ~ 17.3 GiB (> 15 GiB, rejected)
        // At 16K f16: KV ~ 2.5 GiB -> total ~ 14.8 GiB (<= 15 GiB, eligible!)
        let m = sample_model(11_200 * MIB, 40, vec![8], 128, None);
        let plan = build_vram_aware_load_plan(&m, &cfg, &snap_16g());
        assert!(!plan.rejected_candidates.is_empty());
        assert_eq!(plan.rejected_candidates[0].ctx_requested, 32_768);
        assert_eq!(plan.eligible_candidates[0].ctx_requested, 16_384);
        assert_eq!(plan.eligible_candidates[0].kv_cache_type_k, "f16");
        assert!(plan.eligible_candidates[0].ctx_downgraded);

        // Now push weights to 13.2 GiB so even 8K f16 (>15 GiB) fails, but 8K q8_0 fits!
        let m_tight = sample_model(13_200 * MIB, 40, vec![8], 128, None);
        let plan_tight = build_vram_aware_load_plan(&m_tight, &cfg, &snap_16g());
        assert_eq!(plan_tight.eligible_candidates.len(), 1);
        assert_eq!(plan_tight.eligible_candidates[0].ctx_requested, 8192);
        assert_eq!(plan_tight.eligible_candidates[0].kv_cache_type_k, "q8_0");
        assert!(plan_tight.eligible_candidates[0].kv_cache_downgraded);
    }

    #[test]
    fn oversized_model_has_no_eligible_candidates() {
        let cfg = sample_cfg();
        let m_huge = sample_model(15 * GIB, 48, vec![8], 128, None);
        let plan = build_vram_aware_load_plan(&m_huge, &cfg, &snap_16g());
        assert!(plan.eligible_candidates.is_empty());
        assert_eq!(plan.rejected_candidates.len(), 4);
        assert!(plan.min_estimated_vram_bytes.unwrap_or(0) > 15 * GIB);
    }

    #[test]
    fn hybrid_interval_and_per_layer_kv_reduce_estimate() {
        let dense = sample_model(5 * GIB, 32, vec![8], 128, None);
        let hybrid_interval = sample_model(5 * GIB, 32, vec![8], 128, Some(4));
        let hybrid_per_layer = sample_model(5 * GIB, 4, vec![0, 0, 0, 8], 128, None);

        let est_dense = estimate_model_vram(&dense, 32_768, "f16", "f16", true, 0);
        let est_int = estimate_model_vram(&hybrid_interval, 32_768, "f16", "f16", true, 0);
        let est_pl = estimate_model_vram(&hybrid_per_layer, 32_768, "f16", "f16", true, 0);

        assert!(est_int.kv_cache_bytes < est_dense.kv_cache_bytes / 2);
        assert!(est_pl.kv_cache_bytes < est_dense.kv_cache_bytes / 4);
    }

    #[test]
    fn swa_and_shared_kv_layers_accurately_reduce_gemma4_vram_estimate() {
        let cfg = sample_cfg();

        // Gemma-4-26B-A4B UD-Q2_K_XL profile: ~9.82 GiB weights, 30 blocks,
        // 5 SWA layers (hkv=8, dim=256, window=1024) per 1 global layer (hkv=2, dim=512).
        let mut gemma26b = sample_model(
            10_546_934_240,
            30,
            vec![
                8, 8, 8, 8, 8, 2, 8, 8, 8, 8, 8, 2, 8, 8, 8, 8, 8, 2, 8, 8, 8, 8, 8, 2, 8, 8, 8, 8,
                8, 2,
            ],
            512,
            None,
        );
        gemma26b.metadata.embedding_length = Some(2816);
        gemma26b.metadata.feed_forward_length = Some(2112);
        gemma26b.metadata.attention_head_count = Some(16);
        gemma26b.metadata.attention_sliding_window = Some(1024);
        gemma26b.metadata.attention_key_length_swa = Some(256);
        gemma26b.metadata.attention_value_length_swa = Some(256);
        gemma26b.metadata.attention_sliding_window_pattern =
            Some((0..30).map(|i| (i + 1) % 6 != 0).collect());
        gemma26b.metadata.attention_shared_kv_layers = Some(0);

        let plan26b = build_vram_aware_load_plan(&gemma26b, &cfg, &snap_16g());
        assert_eq!(plan26b.eligible_candidates[0].ctx_requested, 32_768);
        assert_eq!(plan26b.eligible_candidates[0].kv_cache_type_k, "f16");
        assert!(plan26b.eligible_candidates[0].vram_estimate.kv_cache_bytes < 1100 * MIB);

        // Gemma-4-E4B UD-Q4_K_XL profile: 42 blocks, 18 shared KV layers, hkv=2, sw=512.
        let mut gemma_e4b = sample_model(5_126_306_944, 42, vec![2], 512, None);
        gemma_e4b.metadata.embedding_length = Some(2560);
        gemma_e4b.metadata.feed_forward_length = Some(10240);
        gemma_e4b.metadata.attention_head_count = Some(8);
        gemma_e4b.metadata.attention_sliding_window = Some(512);
        gemma_e4b.metadata.attention_key_length_swa = Some(256);
        gemma_e4b.metadata.attention_value_length_swa = Some(256);
        gemma_e4b.metadata.attention_sliding_window_pattern =
            Some((0..42).map(|i| (i + 1) % 6 != 0).collect());
        gemma_e4b.metadata.attention_shared_kv_layers = Some(18);

        let est_e4b = estimate_model_vram(&gemma_e4b, 32_768, "f16", "f16", true, 500 * MIB);
        assert!(est_e4b.kv_cache_bytes < 700 * MIB);
        assert!(est_e4b.total_estimated_bytes < 7 * GIB);
    }

    #[test]
    fn parallel_slot_planner_scales_within_budget_and_steps_down() {
        let cfg = sample_cfg();
        let snap = snap_16g();

        // Small 2 GiB model easily fits 4 parallel slots at 16K per slot inside 15 GiB budget.
        let small = sample_model(2 * GIB, 28, vec![8], 128, Some(4));
        let est1 = estimate_parallel_model_vram(&small, 16_384, 1, "f16", "f16", true, 500 * MIB);
        let est4 = estimate_parallel_model_vram(&small, 16_384, 4, "f16", "f16", true, 500 * MIB);
        assert_eq!(est4.kv_cache_bytes, est1.kv_cache_bytes * 4);
        assert_eq!(
            plan_parallel_task_slots(&small, &cfg, 32_768, "f16", "f16", 4, &snap),
            (4, 16_384)
        );

        // Tight 10.5 GiB model with 40 layers fits 1 slot at 16K, cannot fit 2+ at 16K f16.
        let tight = sample_model(10_500 * MIB, 40, vec![8], 128, None);
        let (slots_tight, ctx_tight) =
            plan_parallel_task_slots(&tight, &cfg, 32_768, "f16", "f16", 4, &snap);
        assert_eq!(slots_tight, 1);
        assert_eq!(ctx_tight, 32_768);

        // Explicitly disabling parallelism or unknown VRAM falls back to 1 slot.
        assert_eq!(
            plan_parallel_task_slots(&small, &cfg, 32_768, "f16", "f16", 1, &snap),
            (1, 32_768)
        );
        assert_eq!(
            plan_parallel_task_slots(
                &small,
                &cfg,
                32_768,
                "f16",
                "f16",
                4,
                &MemorySnapshot::default()
            ),
            (1, 32_768)
        );
    }
}
