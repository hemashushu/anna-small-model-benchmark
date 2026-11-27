//! Sequential `llama-server` lifecycle controller with OOM fallback ladder.

use std::collections::VecDeque;
use std::io::{BufRead, BufReader};
use std::process::{Child, Command, Stdio};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};

use crate::config::{AppConfig, LlamaCppConfig};
use crate::discovery::DiscoveredModel;
use crate::llama_client::{LlamaClient, ServerProps};
use crate::telemetry::{MemorySnapshot, capture_memory_snapshot, resolve_thinking_enabled};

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

/// Outcome of a single attempt on the OOM fallback ladder.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct LoadAttemptRecord {
    /// Context size requested for this attempt.
    pub ctx_requested: u32,
    /// `--n-gpu-layers` argument passed for this attempt.
    pub gpu_layers: i32,
    /// Intended offload mode for this attempt.
    pub offload_mode: OffloadMode,
    /// Whether `llama-server` reached `/health` `"ok"`.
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
    /// Configured KV-cache type for K.
    pub kv_cache_type_k: String,
    /// Configured KV-cache type for V.
    pub kv_cache_type_v: String,
    /// Whether Flash Attention was enabled.
    pub flash_attn: bool,
    /// Chronological list of all load attempts executed.
    pub attempts: Vec<LoadAttemptRecord>,
    /// Terminal error summary when `succeeded == false`.
    pub error: Option<String>,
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
    /// Launches `llama-server` sequentially across the configured OOM fallback ladder.
    ///
    /// Returns `(Ok(handle))` on the first successful configuration or `(Err(load_report))`
    /// after all fallback steps fail.
    pub fn launch_with_fallback(
        model: &DiscoveredModel,
        config: &AppConfig,
    ) -> Result<Self, Box<ModelLoadReport>> {
        let cfg = &config.llama_cpp;
        let thinking_enabled = resolve_thinking_enabled(model, &config.runtime);
        let plan = build_load_plan(model, cfg);
        let load_timeout = Duration::from_secs(config.runtime.load_timeout_secs);

        let pre_load_memory = capture_memory_snapshot(None);
        let mut attempts = Vec::new();

        for (ctx_req, ngl, offload_mode) in plan {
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
                effective_port,
                &client,
                ctx_req,
                ngl,
                thinking_enabled,
                load_timeout,
            ) {
                Ok((mut child, props, log_threads)) => {
                    let elapsed_ms = attempt_start.elapsed().as_secs_f64() * 1000.0;
                    let idle_loaded_memory = capture_memory_snapshot(Some(child.id()));
                    let ctx_loaded = props.n_ctx.unwrap_or(ctx_req);

                    attempts.push(LoadAttemptRecord {
                        ctx_requested: ctx_req,
                        gpu_layers: ngl,
                        offload_mode: offload_mode.clone(),
                        succeeded: true,
                        elapsed_ms,
                        error_summary: None,
                    });

                    // Verify process is still alive before returning handle.
                    if let Ok(Some(status)) = child.try_wait() {
                        attempts.last_mut().expect_none_cleanup_note();
                        let _ = status;
                        continue;
                    }

                    let load_report = ModelLoadReport {
                        succeeded: true,
                        load_time_ms: Some(elapsed_ms),
                        ctx_loaded: Some(ctx_loaded),
                        offload_mode: Some(offload_mode),
                        gpu_layers_loaded: Some(ngl),
                        kv_cache_type_k: cfg.kv_cache_type_k.clone(),
                        kv_cache_type_v: cfg.kv_cache_type_v.clone(),
                        flash_attn: cfg.flash_attn,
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
                        ctx_requested: ctx_req,
                        gpu_layers: ngl,
                        offload_mode,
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

        Err(Box::new(ModelLoadReport {
            succeeded: false,
            load_time_ms: None,
            ctx_loaded: None,
            offload_mode: None,
            gpu_layers_loaded: None,
            kv_cache_type_k: cfg.kv_cache_type_k.clone(),
            kv_cache_type_v: cfg.kv_cache_type_v.clone(),
            flash_attn: cfg.flash_attn,
            attempts,
            error: Some(last_err),
        }))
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

trait AttemptNoteHelper {
    fn expect_none_cleanup_note(&mut self);
}

impl AttemptNoteHelper for Option<&mut LoadAttemptRecord> {
    fn expect_none_cleanup_note(&mut self) {
        if let Some(rec) = self {
            rec.succeeded = false;
            rec.error_summary = Some("llama-server exited immediately after health ok".to_string());
        }
    }
}

/// Computes the deterministic `(ctx_requested, gpu_layers, OffloadMode)` fallback ladder.
pub fn build_load_plan(
    model: &DiscoveredModel,
    cfg: &LlamaCppConfig,
) -> Vec<(u32, i32, OffloadMode)> {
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

    let mut plan = Vec::new();
    for &ctx in &ctx_ladder {
        plan.push((ctx, cfg.gpu_layers, primary_mode.clone()));
    }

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

        let mut partial_ctxs: Vec<u32> =
            ctx_ladder.iter().copied().filter(|&c| c <= 32768).collect();
        if partial_ctxs.is_empty() {
            partial_ctxs.push(initial_ctx);
        }

        for ngl in partial_layers {
            let mode = if ngl == 0 {
                OffloadMode::CpuOnly
            } else {
                OffloadMode::PartialGpu {
                    gpu_layers: ngl,
                    total_layers,
                }
            };
            for &ctx in &partial_ctxs {
                plan.push((ctx, ngl, mode.clone()));
            }
        }
    }

    plan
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

#[allow(clippy::too_many_arguments)]
fn try_single_launch(
    model: &DiscoveredModel,
    cfg: &LlamaCppConfig,
    port: u16,
    client: &LlamaClient,
    ctx_req: u32,
    gpu_layers: i32,
    thinking_enabled: bool,
    load_timeout: Duration,
) -> Result<(Child, ServerProps, Vec<JoinHandle<()>>), String> {
    let model_path = model.canonical_paths.first().unwrap_or(&model.primary_path);

    let mut cmd = Command::new(&cfg.server_bin);
    cmd.arg("-m")
        .arg(model_path)
        .arg("--host")
        .arg(&cfg.host)
        .arg("--port")
        .arg(port.to_string())
        .arg("-np")
        .arg("1")
        .arg("--fit")
        .arg("off")
        .arg("--jinja")
        .arg("-ngl")
        .arg(gpu_layers.to_string())
        .arg("-c")
        .arg(ctx_req.to_string())
        .arg("-ctk")
        .arg(&cfg.kv_cache_type_k)
        .arg("-ctv")
        .arg(&cfg.kv_cache_type_v)
        .arg("--flash-attn")
        .arg(if cfg.flash_attn { "on" } else { "off" })
        .arg("--reasoning")
        .arg(if thinking_enabled { "on" } else { "off" })
        .arg("--no-warmup")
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
                thread::sleep(Duration::from_millis(200));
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

    Ok((child, props, log_threads))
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
    use crate::gguf::GgufMetadata;

    fn sample_cfg(allow_partial: bool) -> LlamaCppConfig {
        LlamaCppConfig {
            server_bin: "/usr/bin/llama-server".to_string(),
            cli_bin: "/usr/bin/llama-cli".to_string(),
            bench_bin: "/usr/bin/llama-bench".to_string(),
            host: "127.0.0.1".to_string(),
            port: 18080,
            gpu_layers: 999,
            kv_cache_type_k: "q8_0".to_string(),
            kv_cache_type_v: "q8_0".to_string(),
            max_context_cap: 262_144,
            context_fallback_steps: vec![131_072, 65_536, 32_768, 16_384, 8192],
            allow_partial_offload_fallback: allow_partial,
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
                expert_count: None,
                expert_used_count: None,
                split_no: None,
                split_count: None,
                split_tensors_count: None,
                has_chat_template: true,
                chat_template_mentions_tools: true,
                chat_template_mentions_thinking: true,
                is_auxiliary: false,
            },
        }
    }

    #[test]
    fn builds_load_plan_for_262k_and_128k_models() {
        let cfg = sample_cfg(true);
        let m262 = sample_model(Some(262_144), Some(32));
        let plan262 = build_load_plan(&m262, &cfg);

        // First 6 entries should be FullGpu descending from 262144 to 8192.
        let full_ctxs: Vec<u32> = plan262
            .iter()
            .filter(|(_, _, mode)| *mode == OffloadMode::FullGpu)
            .map(|(ctx, _, _)| *ctx)
            .collect();
        assert_eq!(
            full_ctxs,
            vec![262_144, 131_072, 65_536, 32_768, 16_384, 8192]
        );

        // Partial GPU entries should use 24, 16, 8, 0 across <= 32768 contexts.
        assert!(plan262.iter().any(|(c, ngl, _)| *c == 32_768 && *ngl == 24));
        assert!(
            plan262
                .iter()
                .any(|(c, ngl, m)| *c == 8192 && *ngl == 0 && *m == OffloadMode::CpuOnly)
        );

        let m128 = sample_model(Some(131_072), None);
        let cfg_no_partial = sample_cfg(false);
        let plan128 = build_load_plan(&m128, &cfg_no_partial);
        assert_eq!(plan128.len(), 5);
        assert_eq!(plan128[0].0, 131_072);
    }
}
