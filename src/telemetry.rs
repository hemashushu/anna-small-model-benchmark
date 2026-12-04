//! Linux VRAM/RAM telemetry sampling and model sampling/thinking parameter resolution.

use std::fs;
use std::path::Path;
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};
use std::time::Duration;

use serde::{Deserialize, Serialize};

use crate::config::{RuntimeConfig, SamplingOverride};
use crate::discovery::DiscoveredModel;
use crate::llama_client::ServerSamplingDefaults;

/// Point-in-time host and process memory snapshot in bytes.
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq, Eq)]
pub struct MemorySnapshot {
    /// Used GPU VRAM bytes read from DRM sysfs (largest VRAM card).
    pub vram_used_bytes: Option<u64>,
    /// Total GPU VRAM bytes read from DRM sysfs.
    pub vram_total_bytes: Option<u64>,
    /// Used host system RAM bytes (`MemTotal - MemAvailable`).
    pub system_ram_used_bytes: Option<u64>,
    /// Total host system RAM bytes (`MemTotal`).
    pub system_ram_total_bytes: Option<u64>,
    /// Resident set size of the active `llama-server` process in bytes.
    pub server_rss_bytes: Option<u64>,
}

/// Aggregated memory usage across pre-load, idle loaded, and peak inference phases.
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq, Eq)]
pub struct MemoryTelemetry {
    /// Snapshot captured immediately before launching `llama-server`.
    pub pre_load: MemorySnapshot,
    /// Snapshot captured immediately after `llama-server` finishes loading.
    pub idle_loaded: MemorySnapshot,
    /// Element-wise maximum memory observed across all background samples.
    pub peak: MemorySnapshot,
    /// Total number of background samples collected during model execution.
    pub samples_collected: u64,
}

/// Effective sampling parameters recorded for a model run.
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
pub struct EffectiveSamplingParams {
    /// Effective sampling temperature.
    pub temperature: Option<f64>,
    /// Effective nucleus sampling `top_p`.
    pub top_p: Option<f64>,
    /// Effective `top_k`.
    pub top_k: Option<i32>,
    /// Effective `min_p`.
    pub min_p: Option<f64>,
    /// Effective `repeat_penalty`.
    pub repeat_penalty: Option<f64>,
    /// Patterns from `runtime.sampling_overrides` that matched this model.
    pub matched_override_patterns: Vec<String>,
}

/// Explicit sampling fields to attach to inference requests when overridden in config.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct SamplingOverridesToSend {
    /// Optional temperature override.
    pub temperature: Option<f64>,
    /// Optional `top_p` override.
    pub top_p: Option<f64>,
    /// Optional `top_k` override.
    pub top_k: Option<i32>,
    /// Optional `min_p` override.
    pub min_p: Option<f64>,
    /// Optional `repeat_penalty` override.
    pub repeat_penalty: Option<f64>,
}

impl SamplingOverridesToSend {
    /// Inserts only explicitly overridden sampling parameters into a JSON request object.
    pub fn apply_to_request(&self, obj: &mut serde_json::Map<String, serde_json::Value>) {
        if let Some(t) = self.temperature {
            obj.insert("temperature".to_string(), serde_json::json!(t));
        }
        if let Some(p) = self.top_p {
            obj.insert("top_p".to_string(), serde_json::json!(p));
        }
        if let Some(k) = self.top_k {
            obj.insert("top_k".to_string(), serde_json::json!(k));
        }
        if let Some(mp) = self.min_p {
            obj.insert("min_p".to_string(), serde_json::json!(mp));
        }
        if let Some(rp) = self.repeat_penalty {
            obj.insert("repeat_penalty".to_string(), serde_json::json!(rp));
        }
    }
}

/// Captures a single memory snapshot from Linux sysfs/procfs (gracefully returning `None` on miss).
pub fn capture_memory_snapshot(server_pid: Option<u32>) -> MemorySnapshot {
    let (vram_used_bytes, vram_total_bytes) = read_primary_drm_vram();
    let (system_ram_used_bytes, system_ram_total_bytes) = fs::read_to_string("/proc/meminfo")
        .ok()
        .and_then(|txt| parse_proc_meminfo(&txt))
        .map_or((None, None), |(used, total)| (Some(used), Some(total)));
    let server_rss_bytes = server_pid.and_then(|pid| {
        fs::read_to_string(format!("/proc/{pid}/status"))
            .ok()
            .and_then(|txt| parse_proc_status_rss(&txt))
    });

    MemorySnapshot {
        vram_used_bytes,
        vram_total_bytes,
        system_ram_used_bytes,
        system_ram_total_bytes,
        server_rss_bytes,
    }
}

/// Background poller tracking peak VRAM, system RAM, and `llama-server` RSS during a run.
pub struct MemoryMonitor {
    pre_load: MemorySnapshot,
    idle_loaded: MemorySnapshot,
    stop_signal: Arc<(Mutex<bool>, Condvar)>,
    handle: Option<JoinHandle<(MemorySnapshot, u64)>>,
}

impl MemoryMonitor {
    /// Starts polling every 250ms, initialized with `pre_load` and `idle_loaded` baselines.
    pub fn start(pre_load: MemorySnapshot, idle_loaded: MemorySnapshot, server_pid: u32) -> Self {
        let mut initial_peak = idle_loaded.clone();
        merge_peak(&mut initial_peak, &pre_load);

        let stop_signal = Arc::new((Mutex::new(true), Condvar::new()));
        let signal_clone = Arc::clone(&stop_signal);

        let handle = thread::spawn(move || {
            let mut peak = initial_peak;
            let mut samples = 1_u64;
            let (lock, cvar) = &*signal_clone;
            let mut guard = lock.lock().unwrap_or_else(|e| e.into_inner());
            while *guard {
                drop(guard);
                let snap = capture_memory_snapshot(Some(server_pid));
                merge_peak(&mut peak, &snap);
                samples = samples.saturating_add(1);

                guard = lock.lock().unwrap_or_else(|e| e.into_inner());
                if !*guard {
                    break;
                }
                let (next_guard, _) = cvar
                    .wait_timeout(guard, Duration::from_millis(250))
                    .unwrap_or_else(|e| e.into_inner());
                guard = next_guard;
            }
            (peak, samples)
        });

        Self {
            pre_load,
            idle_loaded,
            stop_signal,
            handle: Some(handle),
        }
    }

    fn signal_stop(&self) {
        let (lock, cvar) = &*self.stop_signal;
        let mut running = lock.lock().unwrap_or_else(|e| e.into_inner());
        *running = false;
        cvar.notify_all();
    }

    /// Stops background polling and returns the aggregated [`MemoryTelemetry`].
    pub fn stop(mut self) -> MemoryTelemetry {
        self.signal_stop();
        let (peak, samples_collected) = self
            .handle
            .take()
            .and_then(|h| h.join().ok())
            .unwrap_or_else(|| (self.idle_loaded.clone(), 1));
        MemoryTelemetry {
            pre_load: self.pre_load.clone(),
            idle_loaded: self.idle_loaded.clone(),
            peak,
            samples_collected,
        }
    }
}

impl Drop for MemoryMonitor {
    fn drop(&mut self) {
        self.signal_stop();
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }
}

fn merge_peak(peak: &mut MemorySnapshot, sample: &MemorySnapshot) {
    peak.vram_used_bytes = max_opt(peak.vram_used_bytes, sample.vram_used_bytes);
    peak.vram_total_bytes = max_opt(peak.vram_total_bytes, sample.vram_total_bytes);
    peak.system_ram_used_bytes = max_opt(peak.system_ram_used_bytes, sample.system_ram_used_bytes);
    peak.system_ram_total_bytes =
        max_opt(peak.system_ram_total_bytes, sample.system_ram_total_bytes);
    peak.server_rss_bytes = max_opt(peak.server_rss_bytes, sample.server_rss_bytes);
}

fn max_opt(a: Option<u64>, b: Option<u64>) -> Option<u64> {
    match (a, b) {
        (Some(x), Some(y)) => Some(x.max(y)),
        (Some(x), None) | (None, Some(x)) => Some(x),
        (None, None) => None,
    }
}

fn read_primary_drm_vram() -> (Option<u64>, Option<u64>) {
    let Ok(entries) = fs::read_dir("/sys/class/drm") else {
        return (None, None);
    };
    let mut best: Option<(u64, Option<u64>)> = None;
    for entry in entries.filter_map(Result::ok) {
        let name = entry.file_name();
        let name_str = name.to_string_lossy();
        if !name_str.starts_with("card") || name_str.contains('-') {
            continue;
        }
        let dev_dir = entry.path().join("device");
        let Some(total) = read_sysfs_u64(&dev_dir.join("mem_info_vram_total")) else {
            continue;
        };
        let used = read_sysfs_u64(&dev_dir.join("mem_info_vram_used"));
        if best.is_none_or(|(best_total, _)| total > best_total) {
            best = Some((total, used));
        }
    }
    match best {
        Some((total, used)) => (used, Some(total)),
        None => (None, None),
    }
}

fn read_sysfs_u64(path: &Path) -> Option<u64> {
    fs::read_to_string(path).ok()?.trim().parse::<u64>().ok()
}

/// Parses `/proc/meminfo` text returning `(used_bytes, total_bytes)`.
pub fn parse_proc_meminfo(text: &str) -> Option<(u64, u64)> {
    let mut total_kb: Option<u64> = None;
    let mut avail_kb: Option<u64> = None;

    for line in text.lines() {
        if let Some(rest) = line.strip_prefix("MemTotal:") {
            total_kb = parse_kb_field(rest);
        } else if let Some(rest) = line.strip_prefix("MemAvailable:") {
            avail_kb = parse_kb_field(rest);
        }
    }

    let total = total_kb?.saturating_mul(1024);
    let avail = avail_kb?.saturating_mul(1024);
    Some((total.saturating_sub(avail), total))
}

/// Parses `/proc/<pid>/status` text returning `VmRSS` in bytes.
pub fn parse_proc_status_rss(text: &str) -> Option<u64> {
    for line in text.lines() {
        if let Some(rest) = line.strip_prefix("VmRSS:") {
            return parse_kb_field(rest).map(|kb| kb.saturating_mul(1024));
        }
    }
    None
}

fn parse_kb_field(raw: &str) -> Option<u64> {
    raw.split_whitespace().next()?.parse::<u64>().ok()
}

/// Resolves whether thinking mode should be enabled for `model` before `llama-server` starts.
pub fn resolve_thinking_enabled(model: &DiscoveredModel, runtime: &RuntimeConfig) -> bool {
    let matched = matching_overrides(model, &runtime.sampling_overrides);
    let override_thinking = matched.iter().rev().find_map(|o| o.enable_thinking);
    let supports_thinking = model.metadata.chat_template_mentions_thinking
        || model.metadata.architecture.as_deref() == Some("gpt-oss");
    override_thinking.unwrap_or(runtime.enable_thinking_by_default && supports_thinking)
}

/// Resolves effective sampling parameters and thinking state after querying server `/props`.
pub fn resolve_sampling_params(
    model: &DiscoveredModel,
    server_defaults: &ServerSamplingDefaults,
    runtime: &RuntimeConfig,
) -> (EffectiveSamplingParams, bool, SamplingOverridesToSend) {
    let matched = matching_overrides(model, &runtime.sampling_overrides);
    let thinking_enabled = resolve_thinking_enabled(model, runtime);

    let mut to_send = SamplingOverridesToSend::default();
    let mut matched_patterns = Vec::new();
    for ov in &matched {
        matched_patterns.push(ov.model_pattern.clone());
        if let Some(v) = ov.temperature {
            to_send.temperature = Some(v);
        }
        if let Some(v) = ov.top_p {
            to_send.top_p = Some(v);
        }
        if let Some(v) = ov.top_k {
            to_send.top_k = Some(v);
        }
        if let Some(v) = ov.min_p {
            to_send.min_p = Some(v);
        }
        if let Some(v) = ov.repeat_penalty {
            to_send.repeat_penalty = Some(v);
        }
    }

    let effective = EffectiveSamplingParams {
        temperature: to_send.temperature.or(server_defaults.temperature),
        top_p: to_send.top_p.or(server_defaults.top_p),
        top_k: to_send.top_k.or(server_defaults.top_k),
        min_p: to_send.min_p.or(server_defaults.min_p),
        repeat_penalty: to_send.repeat_penalty.or(server_defaults.repeat_penalty),
        matched_override_patterns: matched_patterns,
    };

    (effective, thinking_enabled, to_send)
}

fn matching_overrides<'a>(
    model: &DiscoveredModel,
    overrides: &'a [SamplingOverride],
) -> Vec<&'a SamplingOverride> {
    overrides
        .iter()
        .filter(|ov| {
            pattern_matches(&ov.model_pattern, &model.id)
                || pattern_matches(&ov.model_pattern, &model.model_stem)
        })
        .collect()
}

/// Case-insensitive wildcard (`*`) or substring match against `target`.
pub fn pattern_matches(pattern: &str, target: &str) -> bool {
    let pat = pattern.trim().to_ascii_lowercase();
    let tgt = target.to_ascii_lowercase();
    if pat.is_empty() {
        return false;
    }
    if !pat.contains('*') {
        return tgt.contains(&pat);
    }

    let parts: Vec<&str> = pat.split('*').collect();
    let anchored_start = !pat.starts_with('*');
    let anchored_end = !pat.ends_with('*');

    let mut pos = 0usize;
    for (idx, part) in parts.iter().enumerate() {
        if part.is_empty() {
            continue;
        }
        if idx == 0 && anchored_start {
            if !tgt.starts_with(part) {
                return false;
            }
            pos = part.len();
        } else if let Some(found) = tgt[pos..].find(part) {
            pos += found + part.len();
        } else {
            return false;
        }
    }

    if anchored_end
        && let Some(last) = parts.last()
        && !last.is_empty()
    {
        return tgt.ends_with(last);
    }
    true
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use super::*;
    use crate::config::RepoLayout;
    use crate::discovery::{DiscoveredModel, ModelCapabilities};
    use crate::gguf::GgufMetadata;

    fn sample_model(id: &str, arch: &str, mentions_thinking: bool) -> DiscoveredModel {
        DiscoveredModel {
            id: id.to_string(),
            source_name: "lmstudio".to_string(),
            source_layout: RepoLayout::TwoLevel,
            publisher: "unsloth".to_string(),
            repo: "repo".to_string(),
            model_stem: id.split('/').next_back().unwrap_or(id).to_string(),
            normalized_model_name: "model".to_string(),
            quantization: "Q4_K_M".to_string(),
            normalized_quant: "Q4_K_M".to_string(),
            primary_path: PathBuf::from("/tmp/model.gguf"),
            canonical_paths: vec![PathBuf::from("/tmp/model.gguf")],
            part_paths: vec![PathBuf::from("/tmp/model.gguf")],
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
                architecture: Some(arch.to_string()),
                model_type: Some("model".to_string()),
                name: None,
                basename: None,
                size_label: None,
                file_type_id: None,
                file_type_name: None,
                quantization_version: None,
                context_length: Some(131_072),
                block_count: Some(32),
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
                chat_template_mentions_thinking: mentions_thinking,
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
    fn parses_proc_meminfo_and_status() {
        let meminfo = "MemTotal:       16384000 kB\nMemFree:         2000000 kB\nMemAvailable:   10000000 kB\n";
        let (used, total) = parse_proc_meminfo(meminfo).expect("meminfo parsed");
        assert_eq!(total, 16_384_000 * 1024);
        assert_eq!(used, 6_384_000 * 1024);

        let status = "Name:\tllama-server\nVmPeak:\t  500000 kB\nVmRSS:\t  412000 kB\n";
        assert_eq!(parse_proc_status_rss(status), Some(412_000 * 1024));
    }

    #[test]
    fn matches_patterns_and_resolves_sampling_and_thinking() {
        assert!(pattern_matches("*qwen3.8*", "empero-ai/Qwen3.8-4B-Q4_K_M"));
        assert!(pattern_matches("gpt-oss", "unsloth/gpt-oss-20b-Q4_K_M"));
        assert!(!pattern_matches("gemma-*", "empero-ai/Qwen3.8-4B-Q4_K_M"));

        let runtime = RuntimeConfig {
            task_timeout_secs: 300,
            turn_timeout_secs: 120,
            load_timeout_secs: 180,
            max_turns_per_task: 12,
            max_tokens_per_turn: 4096,
            thinking_max_tokens_per_turn: 12288,
            max_parallel_tasks: 4,
            loop_repeat_window_chars: 256,
            loop_repeat_threshold: 4,
            enable_thinking_by_default: true,
            sampling_overrides: vec![SamplingOverride {
                model_pattern: "*Qwen3.8*".to_string(),
                temperature: Some(0.6),
                top_p: Some(0.95),
                top_k: None,
                min_p: None,
                repeat_penalty: None,
                enable_thinking: Some(false),
            }],
        };

        let server_defaults = ServerSamplingDefaults {
            temperature: Some(0.8),
            top_p: Some(0.9),
            top_k: Some(40),
            min_p: Some(0.05),
            repeat_penalty: Some(1.1),
        };

        let qwen = sample_model("empero-ai/Qwen3.8-4B-Q4_K_M", "qwen35", true);
        let (eff, think, send) = resolve_sampling_params(&qwen, &server_defaults, &runtime);
        assert_eq!(eff.temperature, Some(0.6));
        assert_eq!(eff.top_k, Some(40));
        assert!(!think);
        assert_eq!(send.temperature, Some(0.6));
        assert_eq!(send.top_k, None);

        let gpt_oss = sample_model("unsloth/gpt-oss-20b-Q4_K_M", "gpt-oss", false);
        let (_, gpt_think, _) = resolve_sampling_params(&gpt_oss, &server_defaults, &runtime);
        assert!(gpt_think);
    }

    #[test]
    fn memory_monitor_stop_wakes_immediately() {
        let pre = MemorySnapshot::default();
        let idle = MemorySnapshot::default();
        let monitor = MemoryMonitor::start(pre, idle, std::process::id());
        thread::sleep(Duration::from_millis(20));
        let start = std::time::Instant::now();
        let telemetry = monitor.stop();
        assert!(
            start.elapsed() < Duration::from_millis(100),
            "MemoryMonitor::stop took {:?}",
            start.elapsed()
        );
        assert!(telemetry.samples_collected >= 2);
    }
}
