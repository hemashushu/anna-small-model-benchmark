//! Native OpenAI tool calling, `<tool_call>` fallback protocol, and thinking-trace extraction.

use std::collections::HashSet;
use std::time::Duration;

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};

use crate::discovery::DiscoveredModel;
use crate::llama_client::{ChatCompletionResult, LlamaClient, LlamaClientError, NativeToolCall};
use crate::suite::{BenchmarkSuite, PromptBundle, ToolDefinition};
use crate::telemetry::{ReasoningConfigResolution, SamplingOverridesToSend};

/// Tool-calling mechanism used for a model during capability tasks.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
pub enum ToolCallingMode {
    /// Model natively supports OpenAI-compatible `tools` / `tool_calls` via `llama-server`.
    Native,
    /// Model uses prompt-based `<tool_call>{...}</tool_call>` and `<tool_result>` tags.
    PromptFallback,
}

/// Result of probing whether a loaded model reliably supports native tool calling.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ToolCallingSupport {
    /// Selected tool-calling mode for this model.
    pub mode: ToolCallingMode,
    /// Whether the live native tool-calling probe succeeded.
    pub probe_succeeded: bool,
    /// Concise diagnostic note explaining the probe outcome.
    pub probe_detail: String,
    /// Static GGUF chat-template heuristic from Phase 1 discovery.
    pub template_mentions_tools: bool,
}

/// Parsed, validated tool invocation extracted from either native or fallback output.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ParsedToolCall {
    /// Optional OpenAI `tool_call_id` (present for native calls).
    pub id: Option<String>,
    /// Canonical tool name.
    pub name: String,
    /// Parsed JSON object arguments.
    pub arguments: Value,
    /// Original raw argument string before parsing.
    pub raw_arguments: String,
}

/// Converts allowed [`ToolDefinition`] items into OpenAI `tools` JSON schemas.
pub fn build_openai_tools(suite_tools: &[ToolDefinition], allowed_tools: &[String]) -> Vec<Value> {
    let allow_set: HashSet<&str> = allowed_tools.iter().map(String::as_str).collect();
    suite_tools
        .iter()
        .filter(|tool| allow_set.contains(tool.name.as_str()))
        .map(|tool| {
            let mut props = Map::new();
            let mut required = Vec::new();
            for param in &tool.parameters {
                let mut schema = Map::new();
                if param.param_type == "array_of_strings" {
                    schema.insert("type".to_string(), json!("array"));
                    schema.insert("items".to_string(), json!({"type": "string"}));
                } else {
                    schema.insert("type".to_string(), json!(param.param_type));
                }
                schema.insert("description".to_string(), json!(param.description));
                if !param.allowed_values.is_empty() {
                    schema.insert("enum".to_string(), json!(param.allowed_values));
                }
                props.insert(param.name.clone(), Value::Object(schema));
                if param.required {
                    required.push(Value::String(param.name.clone()));
                }
            }

            json!({
                "type": "function",
                "function": {
                    "name": tool.name,
                    "description": tool.description,
                    "parameters": {
                        "type": "object",
                        "properties": props,
                        "required": required,
                    }
                }
            })
        })
        .collect()
}

/// Builds the system prompt for fallback models without native tool calling.
pub fn build_fallback_system_prompt(
    prompts: &PromptBundle,
    suite_tools: &[ToolDefinition],
    allowed_tools: &[String],
) -> String {
    let schemas = build_openai_tools(suite_tools, allowed_tools);
    let schema_json = serde_json::to_string_pretty(&schemas).unwrap_or_else(|_| "[]".to_string());
    format!(
        "{}{}\n{}",
        prompts.base_system_prompt, prompts.fallback_tool_calling_addendum, schema_json
    )
}

/// Separates reasoning/thinking traces from visible assistant text across both
/// server-extracted `reasoning_content` and inline `<think>` / `<|thought|>` / Harmony tags.
pub fn extract_thinking_and_visible(visible_raw: &str, reasoning_raw: &str) -> (String, String) {
    let mut reasoning_parts = Vec::new();
    if !reasoning_raw.trim().is_empty() {
        reasoning_parts.push(reasoning_raw.trim().to_string());
    }

    let mut remaining = visible_raw.to_string();
    let tag_pairs = [
        ("<think>", "</think>"),
        ("<|thought|>", "</|thought|>"),
        ("<|channel>thought", "<channel|>"),
        ("<|channel|>analysis<|message|>", "<|end|>"),
    ];

    for (open_tag, close_tag) in tag_pairs {
        while let Some(start) = remaining.find(open_tag) {
            let after_open = start + open_tag.len();
            if let Some(rel_end) = remaining[after_open..].find(close_tag) {
                let end = after_open + rel_end;
                let thought = remaining[after_open..end].trim();
                if !thought.is_empty() {
                    reasoning_parts.push(thought.to_string());
                }
                let mut next = String::with_capacity(remaining.len());
                next.push_str(&remaining[..start]);
                next.push_str(&remaining[end + close_tag.len()..]);
                remaining = next;
            } else {
                // Unclosed thinking block (e.g., cut off by max_tokens or loop guard).
                let thought = remaining[after_open..].trim();
                if !thought.is_empty() {
                    reasoning_parts.push(thought.to_string());
                }
                remaining.truncate(start);
                break;
            }
        }
    }

    (remaining.trim().to_string(), reasoning_parts.join("\n\n"))
}

/// Parses native OpenAI `tool_calls` emitted by `llama-server`.
pub fn parse_native_tool_calls(
    raw_calls: &[NativeToolCall],
) -> (Vec<ParsedToolCall>, u32, Vec<String>) {
    let mut parsed = Vec::new();
    let mut malformed = 0_u32;
    let mut errors = Vec::new();

    for call in raw_calls {
        if call.name.trim().is_empty() {
            malformed += 1;
            errors.push("native tool call missing function name".to_string());
            continue;
        }
        let raw_trimmed = call.arguments_raw.trim();
        let args_val = if raw_trimmed.is_empty() {
            Value::Object(Map::new())
        } else {
            match serde_json::from_str::<Value>(raw_trimmed) {
                Ok(v) if v.is_object() => v,
                Ok(other) => {
                    malformed += 1;
                    errors.push(format!(
                        "native tool '{}' arguments must be JSON object, got {other}",
                        call.name
                    ));
                    continue;
                }
                Err(e) => {
                    malformed += 1;
                    errors.push(format!(
                        "native tool '{}' invalid JSON arguments: {e}",
                        call.name
                    ));
                    continue;
                }
            }
        };

        parsed.push(ParsedToolCall {
            id: Some(call.id.clone()),
            name: call.name.clone(),
            arguments: args_val,
            raw_arguments: call.arguments_raw.clone(),
        });
    }

    (parsed, malformed, errors)
}

/// Parses prompt-fallback `<tool_call>...</tool_call>` blocks from assistant text.
pub fn parse_fallback_tool_calls(visible: &str) -> (Vec<ParsedToolCall>, u32, Vec<String>) {
    let mut parsed = Vec::new();
    let mut malformed = 0_u32;
    let mut errors = Vec::new();

    let mut search_from = 0usize;
    while let Some(rel_start) = visible[search_from..].find("<tool_call>") {
        let start = search_from + rel_start + "<tool_call>".len();
        let Some(rel_end) = visible[start..].find("</tool_call>") else {
            malformed += 1;
            errors.push("unclosed <tool_call> tag".to_string());
            break;
        };
        let end = start + rel_end;
        let inner = strip_markdown_json_fence(visible[start..end].trim());
        search_from = end + "</tool_call>".len();

        match serde_json::from_str::<Value>(inner) {
            Ok(val) => {
                let Some(name) = val.get("name").and_then(Value::as_str) else {
                    malformed += 1;
                    errors.push("<tool_call> JSON missing string 'name'".to_string());
                    continue;
                };
                let args = match val.get("arguments") {
                    Some(a) if a.is_object() => a.clone(),
                    Some(other) => {
                        malformed += 1;
                        errors.push(format!(
                            "<tool_call> '{name}' 'arguments' must be object, got {other}"
                        ));
                        continue;
                    }
                    None => Value::Object(Map::new()),
                };
                let raw_arguments =
                    serde_json::to_string(&args).unwrap_or_else(|_| "{}".to_string());
                parsed.push(ParsedToolCall {
                    id: None,
                    name: name.to_string(),
                    arguments: args,
                    raw_arguments,
                });
            }
            Err(e) => {
                malformed += 1;
                errors.push(format!("invalid JSON inside <tool_call>: {e}"));
            }
        }
    }

    (parsed, malformed, errors)
}

fn strip_markdown_json_fence(raw: &str) -> &str {
    let trimmed = raw.trim();
    if let Some(rest) = trimmed.strip_prefix("```json")
        && let Some(inner) = rest.strip_suffix("```")
    {
        return inner.trim();
    }
    if let Some(rest) = trimmed.strip_prefix("```")
        && let Some(inner) = rest.strip_suffix("```")
    {
        return inner.trim();
    }
    trimmed
}

fn send_native_tool_probe(
    client: &LlamaClient,
    tools: &[Value],
    sampling: &SamplingOverridesToSend,
    reasoning: Option<&ReasoningConfigResolution>,
    max_tokens: u32,
    disable_thinking: bool,
    turn_timeout: Duration,
) -> Result<ChatCompletionResult, LlamaClientError> {
    let mut req_obj = Map::new();
    req_obj.insert("stream".to_string(), json!(true));
    req_obj.insert("max_tokens".to_string(), json!(max_tokens));
    req_obj.insert(
        "messages".to_string(),
        json!([
            {
                "role": "system",
                "content": "Call the read_file tool to inspect the requested file."
            },
            {
                "role": "user",
                "content": "Read the file 'notes/todo.txt' using the read_file tool."
            }
        ]),
    );
    req_obj.insert("tools".to_string(), Value::Array(tools.to_vec()));
    req_obj.insert("tool_choice".to_string(), json!("auto"));
    if disable_thinking {
        req_obj.insert(
            "chat_template_kwargs".to_string(),
            json!({"enable_thinking": false}),
        );
    } else if let Some(r) = reasoning {
        r.apply_to_chat_request(&mut req_obj, max_tokens);
    }
    sampling.apply_to_request(&mut req_obj);

    let payload = Value::Object(req_obj);
    client.chat_completion_stream(&payload, turn_timeout, None, Some((128, 4)))
}

fn evaluate_probe_result(
    res: ChatCompletionResult,
    template_mentions_tools: bool,
) -> ToolCallingSupport {
    if let Some(interrupt) = res.interrupted {
        return ToolCallingSupport {
            mode: ToolCallingMode::PromptFallback,
            probe_succeeded: false,
            probe_detail: format!("probe interrupted ({interrupt:?}); using fallback"),
            template_mentions_tools,
        };
    }
    let (parsed, malformed, errs) = parse_native_tool_calls(&res.tool_calls);
    if parsed.iter().any(|tc| tc.name == "read_file") && malformed == 0 {
        ToolCallingSupport {
            mode: ToolCallingMode::Native,
            probe_succeeded: true,
            probe_detail: "native OpenAI tool_calls verified via read_file probe".to_string(),
            template_mentions_tools,
        }
    } else {
        let detail = if !errs.is_empty() {
            format!(
                "malformed native tool call ({}); using fallback",
                errs.join("; ")
            )
        } else {
            "model returned text without native tool_calls; using fallback".to_string()
        };
        ToolCallingSupport {
            mode: ToolCallingMode::PromptFallback,
            probe_succeeded: false,
            probe_detail: detail,
            template_mentions_tools,
        }
    }
}

/// Probes `llama-server` with a minimal single-tool request to verify native tool calling works.
pub fn probe_native_tool_calling(
    client: &LlamaClient,
    suite: &BenchmarkSuite,
    model: &DiscoveredModel,
    sampling: &SamplingOverridesToSend,
    reasoning: Option<&ReasoningConfigResolution>,
    thinking_enabled: bool,
    turn_timeout: Duration,
) -> ToolCallingSupport {
    let template_mentions_tools = model.metadata.chat_template_mentions_tools;
    let tools = build_openai_tools(&suite.tools, &["read_file".to_string()]);
    if tools.is_empty() {
        return ToolCallingSupport {
            mode: ToolCallingMode::PromptFallback,
            probe_succeeded: false,
            probe_detail: "read_file definition missing from suite".to_string(),
            template_mentions_tools,
        };
    }

    if thinking_enabled {
        if let Ok(res) =
            send_native_tool_probe(client, &tools, sampling, reasoning, 512, true, turn_timeout)
        {
            let support = evaluate_probe_result(res, template_mentions_tools);
            if support.probe_succeeded {
                return support;
            }
        }
        return match send_native_tool_probe(
            client,
            &tools,
            sampling,
            reasoning,
            2048,
            false,
            turn_timeout,
        ) {
            Ok(res) => evaluate_probe_result(res, template_mentions_tools),
            Err(err) => ToolCallingSupport {
                mode: ToolCallingMode::PromptFallback,
                probe_succeeded: false,
                probe_detail: format!("native tool probe error ({err}); using fallback"),
                template_mentions_tools,
            },
        };
    }

    match send_native_tool_probe(
        client,
        &tools,
        sampling,
        reasoning,
        256,
        false,
        turn_timeout,
    ) {
        Ok(res) => evaluate_probe_result(res, template_mentions_tools),
        Err(err) => ToolCallingSupport {
            mode: ToolCallingMode::PromptFallback,
            probe_succeeded: false,
            probe_detail: format!("native tool probe error ({err}); using fallback"),
            template_mentions_tools,
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::suite::ToolParamSpec;

    #[test]
    fn maps_suite_tools_to_openai_schema() {
        let defs = vec![
            ToolDefinition {
                name: "run_cli".to_string(),
                description: "Run shell command".to_string(),
                parameters: vec![
                    ToolParamSpec {
                        name: "shell".to_string(),
                        param_type: "string".to_string(),
                        required: true,
                        description: "Shell kind".to_string(),
                        allowed_values: vec!["bash".to_string(), "zsh".to_string()],
                    },
                    ToolParamSpec {
                        name: "args".to_string(),
                        param_type: "array_of_strings".to_string(),
                        required: false,
                        description: "Extra args".to_string(),
                        allowed_values: vec![],
                    },
                ],
            },
            ToolDefinition {
                name: "read_file".to_string(),
                description: "Read file".to_string(),
                parameters: vec![],
            },
        ];

        let mapped = build_openai_tools(&defs, &["run_cli".to_string()]);
        assert_eq!(mapped.len(), 1);
        assert_eq!(mapped[0]["function"]["name"], "run_cli");
        assert_eq!(
            mapped[0]["function"]["parameters"]["properties"]["args"]["type"],
            "array"
        );
        assert_eq!(
            mapped[0]["function"]["parameters"]["properties"]["shell"]["enum"][1],
            "zsh"
        );
        assert_eq!(
            mapped[0]["function"]["parameters"]["required"],
            json!(["shell"])
        );
    }

    #[test]
    fn extracts_inline_and_unclosed_thinking_tags() {
        let (vis, reason) = extract_thinking_and_visible(
            "<think>step 1\nstep 2</think>\nFinal answer: 42.",
            "server trace",
        );
        assert_eq!(vis, "Final answer: 42.");
        assert!(reason.contains("server trace"));
        assert!(reason.contains("step 1"));

        let (vis2, reason2) =
            extract_thinking_and_visible("Prefix\n<think>cut off mid-thought", "");
        assert_eq!(vis2, "Prefix");
        assert_eq!(reason2, "cut off mid-thought");
    }

    #[test]
    fn parses_valid_and_malformed_fallback_tool_calls() {
        let text = concat!(
            "Let me check.\n",
            "<tool_call>```json\n{\"name\": \"read_file\", \"arguments\": {\"path\": \"a.txt\"}}\n```</tool_call>\n",
            "<tool_call>{broken json}</tool_call>"
        );
        let (calls, malformed, errs) = parse_fallback_tool_calls(text);
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "read_file");
        assert_eq!(calls[0].arguments["path"], "a.txt");
        assert_eq!(malformed, 1);
        assert_eq!(errs.len(), 1);
    }

    #[test]
    fn parses_native_tool_calls_strictly() {
        let raw = vec![
            NativeToolCall {
                id: "call_0".to_string(),
                name: "list_dir".to_string(),
                arguments_raw: "".to_string(),
            },
            NativeToolCall {
                id: "call_1".to_string(),
                name: "read_file".to_string(),
                arguments_raw: "{bad".to_string(),
            },
        ];
        let (calls, malformed, _) = parse_native_tool_calls(&raw);
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].arguments, json!({}));
        assert_eq!(malformed, 1);
    }

    fn spawn_probe_stub(
        responses: Vec<(u16, String)>,
    ) -> (
        u16,
        std::sync::Arc<std::sync::Mutex<Vec<Value>>>,
        std::thread::JoinHandle<()>,
    ) {
        use std::io::{BufRead, BufReader, Read, Write};
        use std::net::TcpListener;
        use std::sync::{Arc, Mutex};

        let listener = TcpListener::bind("127.0.0.1:0").expect("bind stub");
        let port = listener.local_addr().expect("addr").port();
        let captured = Arc::new(Mutex::new(Vec::new()));
        let cap_clone = Arc::clone(&captured);

        let handle = std::thread::spawn(move || {
            for (status, body_text) in responses {
                let Ok((mut stream, _)) = listener.accept() else {
                    break;
                };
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
                let mut req_buf = vec![0u8; content_len];
                if content_len > 0 {
                    let _ = reader.read_exact(&mut req_buf);
                }
                let parsed: Value = serde_json::from_slice(&req_buf).unwrap_or(Value::Null);
                cap_clone.lock().expect("lock").push(parsed);

                if status >= 300 {
                    let resp = format!(
                        "HTTP/1.1 {status} Bad Request\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body_text}",
                        body_text.len()
                    );
                    let _ = stream.write_all(resp.as_bytes());
                } else {
                    let resp = format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n{body_text}"
                    );
                    let _ = stream.write_all(resp.as_bytes());
                }
                let _ = stream.flush();
            }
        });

        (port, captured, handle)
    }

    fn probe_test_suite_and_model() -> (BenchmarkSuite, DiscoveredModel) {
        use crate::config::RepoLayout;
        use crate::discovery::ModelCapabilities;
        use crate::gguf::GgufMetadata;
        use crate::suite::PromptBundle;

        let suite = BenchmarkSuite {
            suite_id: "test".to_string(),
            schema_version: 1,
            description: "test".to_string(),
            prompts: PromptBundle {
                base_system_prompt: "sys".to_string(),
                fallback_tool_calling_addendum: "fb".to_string(),
                context_probe_system_prompt: "ctx".to_string(),
            },
            tools: vec![ToolDefinition {
                name: "read_file".to_string(),
                description: "Read file".to_string(),
                parameters: vec![ToolParamSpec {
                    name: "path".to_string(),
                    param_type: "string".to_string(),
                    required: true,
                    description: "Path".to_string(),
                    allowed_values: vec![],
                }],
            }],
            categories: vec![],
            context_probes: vec![],
            tasks: vec![],
        };
        let model = DiscoveredModel {
            id: "test/m".to_string(),
            source_name: "s".to_string(),
            source_layout: RepoLayout::TwoLevel,
            publisher: "test".to_string(),
            repo: "r".to_string(),
            model_stem: "m".to_string(),
            normalized_model_name: "m".to_string(),
            quantization: "Q4_K_M".to_string(),
            normalized_quant: "Q4_K_M".to_string(),
            primary_path: std::path::PathBuf::from("/tmp/m.gguf"),
            canonical_paths: vec![],
            part_paths: vec![],
            total_size_bytes: 1,
            exact_param_count: 1,
            split_complete: true,
            ready_for_benchmark: true,
            associated_mmproj: vec![],
            associated_draft_models: vec![],
            capabilities: ModelCapabilities::default(),
            metadata: GgufMetadata {
                gguf_version: 3,
                tensor_count: 1,
                kv_count: 1,
                exact_param_count: 1,
                architecture: None,
                model_type: None,
                name: None,
                basename: None,
                size_label: None,
                file_type_id: None,
                file_type_name: None,
                quantization_version: None,
                context_length: None,
                block_count: None,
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
        };
        (suite, model)
    }

    #[test]
    fn fast_non_thinking_probe_uses_single_request_when_supported() {
        let sse_ok = "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"c1\",\"function\":{\"name\":\"read_file\",\"arguments\":\"{\\\"path\\\":\\\"notes/todo.txt\\\"}\"}}]},\"finish_reason\":\"tool_calls\"}]}\n\ndata: [DONE]\n\n".to_string();
        let (port, captured, handle) = spawn_probe_stub(vec![(200, sse_ok)]);
        let (suite, model) = probe_test_suite_and_model();
        let client = LlamaClient::new("127.0.0.1", port);

        let sup = probe_native_tool_calling(
            &client,
            &suite,
            &model,
            &SamplingOverridesToSend::default(),
            None,
            true,
            Duration::from_secs(5),
        );
        handle.join().expect("join");

        assert_eq!(sup.mode, ToolCallingMode::Native);
        assert!(sup.probe_succeeded);
        let reqs = captured.lock().expect("lock");
        assert_eq!(reqs.len(), 1);
        assert_eq!(reqs[0]["max_tokens"], 512);
        assert_eq!(reqs[0]["chat_template_kwargs"]["enable_thinking"], false);
    }

    #[test]
    fn fast_non_thinking_probe_falls_back_to_thinking_probe_on_failure() {
        let sse_ok = "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"c1\",\"function\":{\"name\":\"read_file\",\"arguments\":\"{\\\"path\\\":\\\"notes/todo.txt\\\"}\"}}]},\"finish_reason\":\"tool_calls\"}]}\n\ndata: [DONE]\n\n".to_string();
        let (port, captured, handle) = spawn_probe_stub(vec![
            (400, "{\"error\":\"unsupported\"}".to_string()),
            (200, sse_ok),
        ]);
        let (suite, model) = probe_test_suite_and_model();
        let client = LlamaClient::new("127.0.0.1", port);

        let sup = probe_native_tool_calling(
            &client,
            &suite,
            &model,
            &SamplingOverridesToSend::default(),
            Some(&ReasoningConfigResolution {
                effort_supported: true,
                effort_applied: Some("medium".to_string()),
                reasoning_budget_tokens: Some(6144),
                ..ReasoningConfigResolution::default()
            }),
            true,
            Duration::from_secs(5),
        );
        handle.join().expect("join");

        assert_eq!(sup.mode, ToolCallingMode::Native);
        assert!(sup.probe_succeeded);
        let reqs = captured.lock().expect("lock");
        assert_eq!(reqs.len(), 2);
        assert_eq!(reqs[0]["chat_template_kwargs"]["enable_thinking"], false);
        assert!(reqs[0].get("reasoning_effort").is_none());
        assert!(reqs[1].get("chat_template_kwargs").is_none());
        assert_eq!(reqs[1]["max_tokens"], 2048);
        assert_eq!(reqs[1]["reasoning_effort"], "medium");
        assert_eq!(reqs[1]["reasoning_budget_tokens"], 1536);
    }
}
