//! Pure-std HTTP/1.1 + chunked + SSE client for `llama-server`.

use std::collections::BTreeMap;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{SocketAddr, TcpStream};
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};
use serde_json::Value;
use thiserror::Error;

use crate::loop_guard::LoopDetector;

/// Errors returned when communicating with `llama-server`.
#[derive(Debug, Error)]
pub enum LlamaClientError {
    /// Failed to establish TCP connection to `llama-server`.
    #[error("failed to connect to llama-server at {addr}: {source}")]
    Connect {
        /// Target address.
        addr: String,
        /// Underlying I/O error.
        #[source]
        source: std::io::Error,
    },

    /// Socket read or write error.
    #[error("llama-server I/O error: {0}")]
    Io(#[from] std::io::Error),

    /// Non-2xx HTTP status returned by `llama-server`.
    #[error("llama-server HTTP {status}: {body}")]
    HttpStatus {
        /// HTTP status code.
        status: u16,
        /// Response body preview.
        body: String,
    },

    /// Malformed HTTP response headers or framing.
    #[error("invalid HTTP response from llama-server: {0}")]
    InvalidResponse(String),

    /// JSON deserialization failure.
    #[error("failed to parse llama-server JSON: {0}")]
    Json(#[from] serde_json::Error),

    /// Request exceeded its configured deadline.
    #[error("llama-server request timed out")]
    TimedOut,
}

/// Default sampling parameters reported by `GET /props`.
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
pub struct ServerSamplingDefaults {
    /// Default temperature.
    pub temperature: Option<f64>,
    /// Default `top_p`.
    pub top_p: Option<f64>,
    /// Default `top_k`.
    pub top_k: Option<i32>,
    /// Default `min_p`.
    pub min_p: Option<f64>,
    /// Default `repeat_penalty`.
    pub repeat_penalty: Option<f64>,
}

/// Chat-template capabilities reported by `GET /props` (`chat_template_caps`).
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq, Eq)]
pub struct ServerChatTemplateCaps {
    /// Whether the loaded chat template inspects `reasoning_effort`.
    #[serde(default)]
    pub supports_reasoning_effort: bool,
    /// Distinct `reasoning_effort` levels accepted by the template, ordered lowest to highest.
    #[serde(default)]
    pub reasoning_effort_levels: Vec<String>,
    /// Candidate `reasoning_effort` levels explicitly rejected by the template (HTTP 400).
    #[serde(default)]
    pub reasoning_effort_rejected: Vec<String>,
}

/// Subset of `GET /props` metadata inspected after loading a model.
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
pub struct ServerProps {
    /// Effective loaded context window size (`default_generation_settings.n_ctx`).
    pub n_ctx: Option<u32>,
    /// Model alias reported by the server.
    pub model_alias: Option<String>,
    /// Default sampling configuration reported by the server.
    pub default_sampling: ServerSamplingDefaults,
    /// Live chat-template capabilities reported by `llama-server`.
    #[serde(default)]
    pub chat_template_caps: ServerChatTemplateCaps,
}

/// Token timing telemetry reported by `llama-server` in `timings`.
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
pub struct LlamaTimings {
    /// Prompt tokens evaluated.
    pub prompt_n: Option<u64>,
    /// Prompt evaluation milliseconds.
    pub prompt_ms: Option<f64>,
    /// Prompt prefill throughput in tokens/sec.
    pub prompt_per_second: Option<f64>,
    /// Generated tokens predicted.
    pub predicted_n: Option<u64>,
    /// Generation duration milliseconds.
    pub predicted_ms: Option<f64>,
    /// Decode throughput in tokens/sec.
    pub predicted_per_second: Option<f64>,
    /// Number of draft tokens proposed during speculative decoding, if active.
    pub draft_n: Option<u64>,
    /// Number of draft tokens accepted during speculative decoding, if active.
    pub draft_n_accepted: Option<u64>,
}

/// Reason a streaming generation turn was interrupted early.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub enum InterruptReason {
    /// Single turn exceeded `runtime.turn_timeout_secs`.
    TurnTimeout,
    /// Overall task exceeded `runtime.task_timeout_secs`.
    TaskTimeout,
    /// Output triggered trailing repetition loop guard.
    RepetitionLoop {
        /// Repeating period in characters.
        period_chars: usize,
        /// Consecutive identical repeats observed.
        repeat_count: usize,
        /// Sample snippet of the repeating text.
        sample: String,
    },
}

/// Native OpenAI-style tool call assembled from streaming deltas.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct NativeToolCall {
    /// Tool call ID (`call_...`).
    pub id: String,
    /// Invoked function/tool name.
    pub name: String,
    /// Raw JSON argument string emitted by the model.
    pub arguments_raw: String,
}

/// Result of a streaming `POST /v1/chat/completions` request.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ChatCompletionResult {
    /// Visible assistant message content accumulated across chunks.
    pub visible_content: String,
    /// Reasoning/thinking content reported by `llama-server` (`reasoning_content`/`reasoning`).
    pub reasoning_content: String,
    /// Native tool calls reassembled from deltas.
    pub tool_calls: Vec<NativeToolCall>,
    /// Finish reason reported in the final choice (`"stop"`, `"tool_calls"`, `"length"`, etc.).
    pub finish_reason: Option<String>,
    /// Wall-clock Time To First Token in milliseconds.
    pub ttft_ms: Option<f64>,
    /// Total wall-clock turn duration in milliseconds.
    pub duration_ms: f64,
    /// Prompt token count reported in usage/timings.
    pub prompt_tokens: Option<u64>,
    /// Completion token count reported in usage/timings.
    pub completion_tokens: Option<u64>,
    /// Server-side timing breakdown when provided.
    pub timings: Option<LlamaTimings>,
    /// Non-`None` if the stream was aborted early by timeout or loop guard.
    pub interrupted: Option<InterruptReason>,
}

/// Result of a streaming `POST /completion` micro-benchmark request.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct RawCompletionResult {
    /// Accumulated generated text.
    pub content: String,
    /// Wall-clock Time To First Token in milliseconds.
    pub ttft_ms: Option<f64>,
    /// Total request duration in milliseconds.
    pub duration_ms: f64,
    /// Server-side `timings` object.
    pub timings: Option<LlamaTimings>,
    /// Non-`None` if interrupted by timeout.
    pub interrupted: Option<InterruptReason>,
}

/// Synchronous HTTP client communicating with a local `llama-server` instance.
#[derive(Debug, Clone)]
pub struct LlamaClient {
    host: String,
    port: u16,
}

impl LlamaClient {
    /// Creates a client pointing at `http://<host>:<port>`.
    pub fn new(host: impl Into<String>, port: u16) -> Self {
        Self {
            host: host.into(),
            port,
        }
    }

    /// Returns the base `host:port` authority string.
    pub fn authority(&self) -> String {
        format!("{}:{}", self.host, self.port)
    }

    /// Probes `GET /health` and returns `Ok(true)` only when status is 200 and `"ok"`.
    pub fn health(&self, timeout: Duration) -> Result<bool, LlamaClientError> {
        let resp = match self.send_simple("GET", "/health", None, timeout) {
            Ok(r) => r,
            Err(LlamaClientError::Connect { .. }) => return Ok(false),
            Err(e) => return Err(e),
        };
        if resp.status != 200 {
            return Ok(false);
        }
        let trimmed = resp.body.trim();
        if trimmed.is_empty() {
            return Ok(true);
        }
        if let Ok(val) = serde_json::from_str::<Value>(trimmed)
            && let Some(status) = val.get("status").and_then(Value::as_str)
        {
            return Ok(status.eq_ignore_ascii_case("ok"));
        }
        Ok(true)
    }

    /// Queries `GET /props` to obtain loaded context size and server default sampling parameters.
    pub fn props(&self, timeout: Duration) -> Result<ServerProps, LlamaClientError> {
        let resp = self.send_simple("GET", "/props", None, timeout)?;
        if resp.status >= 300 {
            return Err(LlamaClientError::HttpStatus {
                status: resp.status,
                body: truncate_body(&resp.body),
            });
        }
        let val: Value = serde_json::from_str(&resp.body)?;
        let dgs = val.get("default_generation_settings");
        let n_ctx = dgs
            .and_then(|v| v.get("n_ctx"))
            .and_then(Value::as_u64)
            .and_then(|n| u32::try_from(n).ok());
        let model_alias = val
            .get("model_alias")
            .and_then(Value::as_str)
            .map(str::to_string);
        let params = dgs.and_then(|v| v.get("params"));

        let default_sampling = ServerSamplingDefaults {
            temperature: params
                .and_then(|p| p.get("temperature"))
                .and_then(Value::as_f64),
            top_p: params.and_then(|p| p.get("top_p")).and_then(Value::as_f64),
            top_k: params
                .and_then(|p| p.get("top_k"))
                .and_then(Value::as_i64)
                .and_then(|n| i32::try_from(n).ok()),
            min_p: params.and_then(|p| p.get("min_p")).and_then(Value::as_f64),
            repeat_penalty: params
                .and_then(|p| p.get("repeat_penalty"))
                .and_then(Value::as_f64),
        };

        let caps_val = val.get("chat_template_caps");
        let parse_str_array = |key: &str| -> Vec<String> {
            caps_val
                .and_then(|c| c.get(key))
                .and_then(Value::as_array)
                .map(|arr| {
                    arr.iter()
                        .filter_map(Value::as_str)
                        .map(str::to_string)
                        .collect()
                })
                .unwrap_or_default()
        };
        let chat_template_caps = ServerChatTemplateCaps {
            supports_reasoning_effort: caps_val
                .and_then(|c| c.get("supports_reasoning_effort"))
                .and_then(Value::as_bool)
                .unwrap_or(false),
            reasoning_effort_levels: parse_str_array("reasoning_effort_levels"),
            reasoning_effort_rejected: parse_str_array("reasoning_effort_rejected"),
        };

        Ok(ServerProps {
            n_ctx,
            model_alias,
            default_sampling,
            chat_template_caps,
        })
    }

    /// Calls `POST /tokenize` to tokenize `content` with the loaded model's exact tokenizer.
    pub fn tokenize(
        &self,
        content: &str,
        add_special: bool,
        timeout: Duration,
    ) -> Result<Vec<i32>, LlamaClientError> {
        let payload = serde_json::json!({
            "content": content,
            "add_special": add_special,
        });
        let body = serde_json::to_string(&payload)?;
        let resp = self.send_simple("POST", "/tokenize", Some(&body), timeout)?;
        if resp.status >= 300 {
            return Err(LlamaClientError::HttpStatus {
                status: resp.status,
                body: truncate_body(&resp.body),
            });
        }
        let val: Value = serde_json::from_str(&resp.body)?;
        let arr = val.get("tokens").and_then(Value::as_array).ok_or_else(|| {
            LlamaClientError::InvalidResponse("missing 'tokens' array in /tokenize".to_string())
        })?;
        let mut tokens = Vec::with_capacity(arr.len());
        for item in arr {
            let tok = item
                .as_i64()
                .and_then(|n| i32::try_from(n).ok())
                .ok_or_else(|| {
                    LlamaClientError::InvalidResponse("non-integer token ID".to_string())
                })?;
            tokens.push(tok);
        }
        Ok(tokens)
    }

    /// Streams `POST /v1/chat/completions`, enforcing turn/task deadlines and loop detection.
    pub fn chat_completion_stream(
        &self,
        payload: &Value,
        turn_timeout: Duration,
        task_deadline: Option<Instant>,
        loop_params: Option<(usize, usize)>,
    ) -> Result<ChatCompletionResult, LlamaClientError> {
        let started = Instant::now();
        let turn_deadline = started + turn_timeout;
        let (effective_deadline, deadline_kind) = match task_deadline {
            Some(td) if td < turn_deadline => (td, InterruptReason::TaskTimeout),
            _ => (turn_deadline, InterruptReason::TurnTimeout),
        };

        let remaining = effective_deadline.saturating_duration_since(Instant::now());
        if remaining.is_zero() {
            return Ok(ChatCompletionResult {
                visible_content: String::new(),
                reasoning_content: String::new(),
                tool_calls: Vec::new(),
                finish_reason: None,
                ttft_ms: None,
                duration_ms: 0.0,
                prompt_tokens: None,
                completion_tokens: None,
                timings: None,
                interrupted: Some(deadline_kind),
            });
        }

        let body_str = serde_json::to_string(payload)?;
        let mut stream = self.connect_with_timeout(remaining)?;
        self.write_http_request(&mut stream, "POST", "/v1/chat/completions", Some(&body_str))?;

        let mut reader = BufReader::new(stream);
        let head = read_http_head(&mut reader, effective_deadline)?;
        let mut body_reader = HttpBodyReader::new(reader, head.chunked, head.content_length);

        if head.status >= 300 {
            let mut err_buf = Vec::new();
            let _ = body_reader.read_to_end(&mut err_buf);
            let err_text = String::from_utf8_lossy(&err_buf).into_owned();
            return Err(LlamaClientError::HttpStatus {
                status: head.status,
                body: truncate_body(&err_text),
            });
        }

        let mut visible_content = String::new();
        let mut reasoning_content = String::new();
        let mut tool_calls_map: BTreeMap<usize, NativeToolCall> = BTreeMap::new();
        let mut finish_reason: Option<String> = None;
        let mut ttft_ms: Option<f64> = None;
        let mut prompt_tokens: Option<u64> = None;
        let mut completion_tokens: Option<u64> = None;
        let mut timings: Option<LlamaTimings> = None;
        let mut interrupted: Option<InterruptReason> = None;

        let mut visible_loop = loop_params.map(|(w, t)| LoopDetector::new(w, t));
        let mut reasoning_loop = loop_params.map(|(w, t)| LoopDetector::new(w, t));

        let mut line = String::new();
        loop {
            let rem = effective_deadline.saturating_duration_since(Instant::now());
            if rem.is_zero() {
                interrupted = Some(deadline_kind);
                break;
            }
            let _ = body_reader.set_read_timeout(Some(rem));

            line.clear();
            match read_line_lossy(&mut body_reader, &mut line) {
                Ok(0) => break,
                Ok(_) => {}
                Err(err) if is_timeout_error(&err) => {
                    interrupted = Some(deadline_kind);
                    break;
                }
                Err(err) => return Err(LlamaClientError::Io(err)),
            }

            let trimmed = line.trim_end_matches(['\r', '\n']);
            if trimmed.is_empty() || trimmed.starts_with(':') {
                continue;
            }
            let Some(data) = trimmed.strip_prefix("data:").map(str::trim_start) else {
                continue;
            };

            if data == "[DONE]" {
                break;
            }

            let Ok(chunk) = serde_json::from_str::<Value>(data) else {
                continue;
            };

            if let Some(usage) = chunk.get("usage") {
                if let Some(p) = usage.get("prompt_tokens").and_then(Value::as_u64) {
                    prompt_tokens = Some(p);
                }
                if let Some(c) = usage.get("completion_tokens").and_then(Value::as_u64) {
                    completion_tokens = Some(c);
                }
            }

            if let Some(t_val) = chunk.get("timings")
                && let Some(parsed) = parse_timings(t_val)
            {
                if prompt_tokens.is_none() {
                    prompt_tokens = parsed.prompt_n;
                }
                if completion_tokens.is_none() {
                    completion_tokens = parsed.predicted_n;
                }
                timings = Some(parsed);
            }

            if let Some(choice) = chunk
                .get("choices")
                .and_then(Value::as_array)
                .and_then(|arr| arr.first())
            {
                if let Some(fr) = choice.get("finish_reason").and_then(Value::as_str) {
                    finish_reason = Some(fr.to_string());
                }

                if let Some(delta) = choice.get("delta") {
                    let reasoning_delta = delta
                        .get("reasoning_content")
                        .and_then(Value::as_str)
                        .or_else(|| delta.get("reasoning").and_then(Value::as_str));
                    if let Some(r) = reasoning_delta
                        && !r.is_empty()
                    {
                        if ttft_ms.is_none() {
                            ttft_ms = Some(started.elapsed().as_secs_f64() * 1000.0);
                        }
                        reasoning_content.push_str(r);
                        if let Some(det) = reasoning_loop.as_mut()
                            && let Some(hit) = det.push(r)
                        {
                            interrupted = Some(InterruptReason::RepetitionLoop {
                                period_chars: hit.period_chars,
                                repeat_count: hit.repeat_count,
                                sample: hit.sample_snippet,
                            });
                            break;
                        }
                    }

                    if let Some(c) = delta.get("content").and_then(Value::as_str)
                        && !c.is_empty()
                    {
                        if ttft_ms.is_none() {
                            ttft_ms = Some(started.elapsed().as_secs_f64() * 1000.0);
                        }
                        visible_content.push_str(c);
                        if let Some(det) = visible_loop.as_mut()
                            && let Some(hit) = det.push(c)
                        {
                            interrupted = Some(InterruptReason::RepetitionLoop {
                                period_chars: hit.period_chars,
                                repeat_count: hit.repeat_count,
                                sample: hit.sample_snippet,
                            });
                            break;
                        }
                    }

                    if let Some(tcs) = delta.get("tool_calls").and_then(Value::as_array) {
                        for tc in tcs {
                            let idx = tc.get("index").and_then(Value::as_u64).unwrap_or(0) as usize;
                            let entry =
                                tool_calls_map.entry(idx).or_insert_with(|| NativeToolCall {
                                    id: format!("call_{idx}"),
                                    name: String::new(),
                                    arguments_raw: String::new(),
                                });
                            if let Some(id) = tc.get("id").and_then(Value::as_str)
                                && !id.is_empty()
                            {
                                entry.id = id.to_string();
                            }
                            if let Some(func) = tc.get("function") {
                                if let Some(name) = func.get("name").and_then(Value::as_str)
                                    && !name.is_empty()
                                {
                                    if ttft_ms.is_none() {
                                        ttft_ms = Some(started.elapsed().as_secs_f64() * 1000.0);
                                    }
                                    entry.name.push_str(name);
                                }
                                if let Some(args) = func.get("arguments").and_then(Value::as_str)
                                    && !args.is_empty()
                                {
                                    if ttft_ms.is_none() {
                                        ttft_ms = Some(started.elapsed().as_secs_f64() * 1000.0);
                                    }
                                    entry.arguments_raw.push_str(args);
                                }
                            }
                        }
                    }
                }
            }
        }

        Ok(ChatCompletionResult {
            visible_content,
            reasoning_content,
            tool_calls: tool_calls_map.into_values().collect(),
            finish_reason,
            ttft_ms,
            duration_ms: started.elapsed().as_secs_f64() * 1000.0,
            prompt_tokens,
            completion_tokens,
            timings,
            interrupted,
        })
    }

    /// Streams `POST /completion` for standardized prefill/TTFT/decode micro-benchmarking.
    pub fn completion_stream(
        &self,
        payload: &Value,
        timeout: Duration,
    ) -> Result<RawCompletionResult, LlamaClientError> {
        let started = Instant::now();
        let deadline = started + timeout;
        let body_str = serde_json::to_string(payload)?;
        let mut stream = self.connect_with_timeout(timeout)?;
        self.write_http_request(&mut stream, "POST", "/completion", Some(&body_str))?;

        let mut reader = BufReader::new(stream);
        let head = read_http_head(&mut reader, deadline)?;
        let mut body_reader = HttpBodyReader::new(reader, head.chunked, head.content_length);

        if head.status >= 300 {
            let mut err_buf = Vec::new();
            let _ = body_reader.read_to_end(&mut err_buf);
            let err_text = String::from_utf8_lossy(&err_buf).into_owned();
            return Err(LlamaClientError::HttpStatus {
                status: head.status,
                body: truncate_body(&err_text),
            });
        }

        let mut content = String::new();
        let mut ttft_ms: Option<f64> = None;
        let mut timings: Option<LlamaTimings> = None;
        let mut interrupted: Option<InterruptReason> = None;

        let mut line = String::new();
        loop {
            let rem = deadline.saturating_duration_since(Instant::now());
            if rem.is_zero() {
                interrupted = Some(InterruptReason::TurnTimeout);
                break;
            }
            let _ = body_reader.set_read_timeout(Some(rem));

            line.clear();
            match read_line_lossy(&mut body_reader, &mut line) {
                Ok(0) => break,
                Ok(_) => {}
                Err(err) if is_timeout_error(&err) => {
                    interrupted = Some(InterruptReason::TurnTimeout);
                    break;
                }
                Err(err) => return Err(LlamaClientError::Io(err)),
            }

            let trimmed = line.trim_end_matches(['\r', '\n']);
            if trimmed.is_empty() || trimmed.starts_with(':') {
                continue;
            }
            let Some(data) = trimmed.strip_prefix("data:").map(str::trim_start) else {
                continue;
            };
            if data == "[DONE]" {
                break;
            }
            let Ok(chunk) = serde_json::from_str::<Value>(data) else {
                continue;
            };

            if let Some(c) = chunk.get("content").and_then(Value::as_str)
                && !c.is_empty()
            {
                if ttft_ms.is_none() {
                    ttft_ms = Some(started.elapsed().as_secs_f64() * 1000.0);
                }
                content.push_str(c);
            }
            if let Some(t_val) = chunk.get("timings")
                && let Some(parsed) = parse_timings(t_val)
            {
                timings = Some(parsed);
            }
            if chunk.get("stop").and_then(Value::as_bool) == Some(true) && timings.is_some() {
                break;
            }
        }

        Ok(RawCompletionResult {
            content,
            ttft_ms,
            duration_ms: started.elapsed().as_secs_f64() * 1000.0,
            timings,
            interrupted,
        })
    }

    fn connect_with_timeout(&self, timeout: Duration) -> Result<TcpStream, LlamaClientError> {
        let authority = self.authority();
        let addr: SocketAddr = authority
            .parse()
            .or_else(|_| {
                use std::net::ToSocketAddrs;
                authority
                    .to_socket_addrs()?
                    .next()
                    .ok_or_else(|| std::io::Error::other("no resolved socket address"))
            })
            .map_err(|source| LlamaClientError::Connect {
                addr: authority.clone(),
                source,
            })?;

        let stream = TcpStream::connect_timeout(&addr, timeout).map_err(|source| {
            LlamaClientError::Connect {
                addr: authority,
                source,
            }
        })?;
        let _ = stream.set_nodelay(true);
        let _ = stream.set_read_timeout(Some(timeout));
        let _ = stream.set_write_timeout(Some(timeout));
        Ok(stream)
    }

    fn write_http_request(
        &self,
        stream: &mut TcpStream,
        method: &str,
        path: &str,
        body: Option<&str>,
    ) -> Result<(), LlamaClientError> {
        let mut req = format!(
            "{method} {path} HTTP/1.1\r\nHost: {}:{}\r\nConnection: close\r\nAccept: application/json, text/event-stream\r\n",
            self.host, self.port
        );
        if let Some(b) = body {
            req.push_str(&format!(
                "Content-Type: application/json\r\nContent-Length: {}\r\n\r\n{b}",
                b.len()
            ));
        } else {
            req.push_str("\r\n");
        }
        stream.write_all(req.as_bytes())?;
        stream.flush()?;
        Ok(())
    }

    fn send_simple(
        &self,
        method: &str,
        path: &str,
        body: Option<&str>,
        timeout: Duration,
    ) -> Result<SimpleHttpResponse, LlamaClientError> {
        let deadline = Instant::now() + timeout;
        let mut stream = self.connect_with_timeout(timeout)?;
        self.write_http_request(&mut stream, method, path, body)?;

        let mut reader = BufReader::new(stream);
        let head = read_http_head(&mut reader, deadline)?;
        let mut body_reader = HttpBodyReader::new(reader, head.chunked, head.content_length);

        let mut bytes = Vec::new();
        let rem = deadline.saturating_duration_since(Instant::now());
        if rem.is_zero() {
            return Err(LlamaClientError::TimedOut);
        }
        let _ = body_reader.set_read_timeout(Some(rem));
        body_reader.read_to_end(&mut bytes).map_err(|err| {
            if is_timeout_error(&err) {
                LlamaClientError::TimedOut
            } else {
                LlamaClientError::Io(err)
            }
        })?;

        Ok(SimpleHttpResponse {
            status: head.status,
            body: String::from_utf8_lossy(&bytes).into_owned(),
        })
    }
}

struct SimpleHttpResponse {
    status: u16,
    body: String,
}

struct HttpHead {
    status: u16,
    chunked: bool,
    content_length: Option<usize>,
}

fn read_http_head(
    reader: &mut BufReader<TcpStream>,
    deadline: Instant,
) -> Result<HttpHead, LlamaClientError> {
    let rem = deadline.saturating_duration_since(Instant::now());
    if rem.is_zero() {
        return Err(LlamaClientError::TimedOut);
    }
    let _ = reader.get_ref().set_read_timeout(Some(rem));

    let mut status_line = String::new();
    let n = reader.read_line(&mut status_line).map_err(|err| {
        if is_timeout_error(&err) {
            LlamaClientError::TimedOut
        } else {
            LlamaClientError::Io(err)
        }
    })?;
    if n == 0 {
        return Err(LlamaClientError::InvalidResponse(
            "empty HTTP response".to_string(),
        ));
    }

    let status = status_line
        .split_whitespace()
        .nth(1)
        .and_then(|s| s.parse::<u16>().ok())
        .ok_or_else(|| {
            LlamaClientError::InvalidResponse(format!(
                "malformed status line: {}",
                status_line.trim()
            ))
        })?;

    let mut chunked = false;
    let mut content_length: Option<usize> = None;

    loop {
        let rem = deadline.saturating_duration_since(Instant::now());
        if rem.is_zero() {
            return Err(LlamaClientError::TimedOut);
        }
        let _ = reader.get_ref().set_read_timeout(Some(rem));

        let mut header_line = String::new();
        let read = reader.read_line(&mut header_line).map_err(|err| {
            if is_timeout_error(&err) {
                LlamaClientError::TimedOut
            } else {
                LlamaClientError::Io(err)
            }
        })?;
        if read == 0 {
            break;
        }
        let trimmed = header_line.trim_end_matches(['\r', '\n']);
        if trimmed.is_empty() {
            break;
        }
        if let Some((name, val)) = trimmed.split_once(':') {
            let lname = name.trim().to_ascii_lowercase();
            let lval = val.trim().to_ascii_lowercase();
            if lname == "transfer-encoding" && lval.contains("chunked") {
                chunked = true;
            } else if lname == "content-length" {
                content_length = lval.parse::<usize>().ok();
            }
        }
    }

    Ok(HttpHead {
        status,
        chunked,
        content_length,
    })
}

/// Abstracts plain, Content-Length-bounded, and chunked HTTP/1.1 response bodies.
struct HttpBodyReader {
    inner: BufReader<TcpStream>,
    mode: BodyMode,
}

enum BodyMode {
    Eof,
    Fixed(usize),
    Chunked {
        remaining_in_chunk: usize,
        done: bool,
    },
}

impl HttpBodyReader {
    fn new(inner: BufReader<TcpStream>, chunked: bool, content_length: Option<usize>) -> Self {
        let mode = if chunked {
            BodyMode::Chunked {
                remaining_in_chunk: 0,
                done: false,
            }
        } else if let Some(len) = content_length {
            BodyMode::Fixed(len)
        } else {
            BodyMode::Eof
        };
        Self { inner, mode }
    }

    fn set_read_timeout(&self, timeout: Option<Duration>) -> std::io::Result<()> {
        self.inner.get_ref().set_read_timeout(timeout)
    }
}

impl BufRead for HttpBodyReader {
    fn fill_buf(&mut self) -> std::io::Result<&[u8]> {
        let limit = match &mut self.mode {
            BodyMode::Eof => return self.inner.fill_buf(),
            BodyMode::Fixed(remaining) => {
                if *remaining == 0 {
                    return Ok(&[]);
                }
                *remaining
            }
            BodyMode::Chunked {
                remaining_in_chunk,
                done,
            } => {
                if *done {
                    return Ok(&[]);
                }
                while *remaining_in_chunk == 0 {
                    let mut size_line = String::new();
                    let n = self.inner.read_line(&mut size_line)?;
                    if n == 0 {
                        *done = true;
                        return Ok(&[]);
                    }
                    let trimmed = size_line.trim_end_matches(['\r', '\n']);
                    if trimmed.is_empty() {
                        continue;
                    }
                    let hex_part = trimmed.split(';').next().unwrap_or("").trim();
                    let chunk_len = usize::from_str_radix(hex_part, 16).map_err(|_| {
                        std::io::Error::new(
                            std::io::ErrorKind::InvalidData,
                            format!("invalid chunk size '{hex_part}'"),
                        )
                    })?;
                    if chunk_len == 0 {
                        // Drain optional trailer lines up to blank line.
                        let mut trailer = String::new();
                        while self.inner.read_line(&mut trailer)? > 0 {
                            if trailer == "\r\n" || trailer == "\n" {
                                break;
                            }
                            trailer.clear();
                        }
                        *done = true;
                        return Ok(&[]);
                    }
                    *remaining_in_chunk = chunk_len;
                }
                *remaining_in_chunk
            }
        };

        let buf = self.inner.fill_buf()?;
        let take = buf.len().min(limit);
        Ok(&buf[..take])
    }

    fn consume(&mut self, amt: usize) {
        let take = match &mut self.mode {
            BodyMode::Eof => amt,
            BodyMode::Fixed(remaining) => {
                let take = amt.min(*remaining);
                *remaining -= take;
                take
            }
            BodyMode::Chunked {
                remaining_in_chunk, ..
            } => {
                let take = amt.min(*remaining_in_chunk);
                *remaining_in_chunk -= take;
                take
            }
        };
        self.inner.consume(take);
    }
}

impl Read for HttpBodyReader {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        if buf.is_empty() {
            return Ok(0);
        }
        let available = self.fill_buf()?;
        if available.is_empty() {
            return Ok(0);
        }
        let n = buf.len().min(available.len());
        buf[..n].copy_from_slice(&available[..n]);
        self.consume(n);
        Ok(n)
    }
}

fn read_line_lossy<R: BufRead>(reader: &mut R, out: &mut String) -> std::io::Result<usize> {
    let mut bytes = Vec::with_capacity(256);
    match reader.read_until(b'\n', &mut bytes) {
        Ok(n) => {
            if n > 0 {
                out.push_str(&String::from_utf8_lossy(&bytes));
            }
            Ok(n)
        }
        Err(err) => {
            if !bytes.is_empty() {
                out.push_str(&String::from_utf8_lossy(&bytes));
            }
            Err(err)
        }
    }
}

fn parse_timings(val: &Value) -> Option<LlamaTimings> {
    if !val.is_object() {
        return None;
    }
    Some(LlamaTimings {
        prompt_n: val.get("prompt_n").and_then(Value::as_u64),
        prompt_ms: val.get("prompt_ms").and_then(Value::as_f64),
        prompt_per_second: val.get("prompt_per_second").and_then(Value::as_f64),
        predicted_n: val.get("predicted_n").and_then(Value::as_u64),
        predicted_ms: val.get("predicted_ms").and_then(Value::as_f64),
        predicted_per_second: val.get("predicted_per_second").and_then(Value::as_f64),
        draft_n: val.get("draft_n").and_then(Value::as_u64),
        draft_n_accepted: val.get("draft_n_accepted").and_then(Value::as_u64),
    })
}

fn is_timeout_error(err: &std::io::Error) -> bool {
    matches!(
        err.kind(),
        std::io::ErrorKind::TimedOut | std::io::ErrorKind::WouldBlock
    )
}

fn truncate_body(body: &str) -> String {
    const LIMIT: usize = 512;
    if body.chars().count() <= LIMIT {
        body.to_string()
    } else {
        let prefix: String = body.chars().take(LIMIT).collect();
        format!("{prefix}...")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::net::TcpListener;
    use std::thread;

    fn spawn_stub_server<F>(handler: F) -> (u16, thread::JoinHandle<()>)
    where
        F: FnOnce(TcpStream) + Send + 'static,
    {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind stub");
        let port = listener.local_addr().expect("local addr").port();
        let handle = thread::spawn(move || {
            if let Ok((stream, _)) = listener.accept() {
                handler(stream);
            }
        });
        (port, handle)
    }

    fn drain_request(stream: &mut TcpStream) {
        let mut reader = BufReader::new(stream.try_clone().expect("clone"));
        let mut content_len = 0usize;
        loop {
            let mut line = String::new();
            if reader.read_line(&mut line).unwrap_or(0) == 0 {
                break;
            }
            if let Some((k, v)) = line.split_once(':')
                && k.trim().eq_ignore_ascii_case("content-length")
            {
                content_len = v.trim().parse().unwrap_or(0);
            }
            if line == "\r\n" || line == "\n" {
                break;
            }
        }
        if content_len > 0 {
            let mut body = vec![0u8; content_len];
            let _ = reader.read_exact(&mut body);
        }
    }

    #[test]
    fn decodes_chunked_sse_tool_calls_and_timings() {
        let sse1 = "data: {\"choices\":[{\"delta\":{\"reasoning_content\":\"think\"}}]}\n\n";
        let sse2 = "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"c1\",\"function\":{\"name\":\"read_file\",\"arguments\":\"{\\\"path\\\": \"}}]}}]}\n\n";
        let sse3 = "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"function\":{\"arguments\":\"\\\"a.txt\\\"}\"}}]},\"finish_reason\":\"tool_calls\"}],\"timings\":{\"prompt_n\":12,\"predicted_n\":8,\"predicted_per_second\":40.0}}\n\ndata: [DONE]\n\n";

        let (port, handle) = spawn_stub_server(move |mut stream| {
            drain_request(&mut stream);
            let _ = stream.write_all(
                b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nTransfer-Encoding: chunked\r\n\r\n",
            );
            for chunk in [sse1, sse2, sse3] {
                let header = format!("{:x}\r\n", chunk.len());
                let _ = stream.write_all(header.as_bytes());
                let _ = stream.write_all(chunk.as_bytes());
                let _ = stream.write_all(b"\r\n");
            }
            let _ = stream.write_all(b"0\r\n\r\n");
            let _ = stream.flush();
        });

        let client = LlamaClient::new("127.0.0.1", port);
        let res = client
            .chat_completion_stream(
                &serde_json::json!({"stream": true}),
                Duration::from_secs(5),
                None,
                Some((256, 4)),
            )
            .expect("chat stream");
        handle.join().expect("join stub");

        assert!(res.interrupted.is_none());
        assert_eq!(res.reasoning_content, "think");
        assert_eq!(res.tool_calls.len(), 1);
        assert_eq!(res.tool_calls[0].id, "c1");
        assert_eq!(res.tool_calls[0].name, "read_file");
        assert_eq!(res.tool_calls[0].arguments_raw, "{\"path\": \"a.txt\"}");
        assert_eq!(res.finish_reason.as_deref(), Some("tool_calls"));
        assert_eq!(res.prompt_tokens, Some(12));
        assert_eq!(res.completion_tokens, Some(8));
        assert!(res.ttft_ms.is_some());
    }

    #[test]
    fn interrupts_sse_stream_on_repetition_loop() {
        let (port, handle) = spawn_stub_server(move |mut stream| {
            drain_request(&mut stream);
            let _ = stream.write_all(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n\r\n");
            for _ in 0..10 {
                let event = "data: {\"choices\":[{\"delta\":{\"content\":\"repeat this phrase endlessly \"}}]}\n\n";
                if stream.write_all(event.as_bytes()).is_err() {
                    break;
                }
                let _ = stream.flush();
                thread::sleep(Duration::from_millis(10));
            }
        });

        let client = LlamaClient::new("127.0.0.1", port);
        let res = client
            .chat_completion_stream(
                &serde_json::json!({"stream": true}),
                Duration::from_secs(5),
                None,
                Some((256, 4)),
            )
            .expect("loop interruption returns Ok with interrupted field");
        handle.join().expect("join stub");

        assert!(matches!(
            res.interrupted,
            Some(InterruptReason::RepetitionLoop {
                repeat_count: 4,
                ..
            })
        ));
    }

    #[test]
    fn parses_props_and_tokenize() {
        let (port, handle) = spawn_stub_server(move |mut stream| {
            drain_request(&mut stream);
            let body = r#"{"default_generation_settings":{"n_ctx":65536,"params":{"temperature":0.7,"top_p":0.95,"top_k":20}},"model_alias":"test"}"#;
            let resp = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",
                body.len()
            );
            let _ = stream.write_all(resp.as_bytes());
        });

        let client = LlamaClient::new("127.0.0.1", port);
        let props = client.props(Duration::from_secs(2)).expect("props");
        handle.join().expect("join");
        assert_eq!(props.n_ctx, Some(65536));
        assert_eq!(props.default_sampling.temperature, Some(0.7));
        assert_eq!(props.default_sampling.top_k, Some(20));
        assert!(!props.chat_template_caps.supports_reasoning_effort);
        assert!(props.chat_template_caps.reasoning_effort_levels.is_empty());
        assert!(
            props
                .chat_template_caps
                .reasoning_effort_rejected
                .is_empty()
        );
    }

    #[test]
    fn parses_chat_template_caps_reasoning_effort_from_props() {
        let (port, handle) = spawn_stub_server(move |mut stream| {
            drain_request(&mut stream);
            let body = r#"{
                "default_generation_settings":{"n_ctx":32768,"params":{}},
                "chat_template_caps":{
                    "supports_reasoning_effort":true,
                    "reasoning_effort_levels":["low","high"],
                    "reasoning_effort_rejected":["none","minimal","medium","xhigh","max"]
                }
            }"#;
            let resp = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",
                body.len()
            );
            let _ = stream.write_all(resp.as_bytes());
        });

        let client = LlamaClient::new("127.0.0.1", port);
        let props = client.props(Duration::from_secs(2)).expect("props");
        handle.join().expect("join");
        assert!(props.chat_template_caps.supports_reasoning_effort);
        assert_eq!(
            props.chat_template_caps.reasoning_effort_levels,
            vec!["low", "high"]
        );
        assert_eq!(
            props.chat_template_caps.reasoning_effort_rejected,
            vec!["none", "minimal", "medium", "xhigh", "max"]
        );
    }

    #[test]
    fn decodes_sse_line_split_across_multiple_http_chunks() {
        let full_sse = "data: {\"choices\":[{\"delta\":{\"content\":\"hello world\"},\"finish_reason\":\"stop\"}]}\n\ndata: [DONE]\n\n";
        let mid = full_sse.len() / 3;
        let part1 = &full_sse[..mid];
        let part2 = &full_sse[mid..mid * 2];
        let part3 = &full_sse[mid * 2..];

        let (port, handle) = spawn_stub_server(move |mut stream| {
            drain_request(&mut stream);
            let _ = stream.write_all(
                b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nTransfer-Encoding: chunked\r\n\r\n",
            );
            for part in [part1, part2, part3] {
                let header = format!("{:x}\r\n", part.len());
                let _ = stream.write_all(header.as_bytes());
                let _ = stream.write_all(part.as_bytes());
                let _ = stream.write_all(b"\r\n");
                let _ = stream.flush();
            }
            let _ = stream.write_all(b"0\r\n\r\n");
            let _ = stream.flush();
        });

        let client = LlamaClient::new("127.0.0.1", port);
        let res = client
            .chat_completion_stream(
                &serde_json::json!({"stream": true}),
                Duration::from_secs(5),
                None,
                None,
            )
            .expect("split chunk sse");
        handle.join().expect("join");
        assert_eq!(res.visible_content, "hello world");
        assert_eq!(res.finish_reason.as_deref(), Some("stop"));
    }
}
