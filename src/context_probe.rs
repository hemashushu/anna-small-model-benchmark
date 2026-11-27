//! Long-context effective recall probe calibration, execution, and deterministic scoring.

use std::collections::BTreeMap;
use std::time::Duration;

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};

use crate::config::RuntimeConfig;
use crate::llama_client::{InterruptReason, LlamaClient, LlamaClientError};
use crate::suite::{BenchmarkSuite, ContextProbeSpec, TaskLanguage};
use crate::telemetry::SamplingOverridesToSend;
use crate::tool_protocol::extract_thinking_and_visible;

/// Per-fact recall outcome for one [`ContextProbeSpec`].
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ProbeFactResult {
    /// Fact identifier from `ContextProbeSpec.expected_facts`.
    pub fact_id: String,
    /// Human-readable fact description.
    pub description: String,
    /// Weight of this fact within the probe.
    pub weight: f64,
    /// Accepted answer substrings matched in the model response.
    pub matched_accepted: Vec<String>,
    /// Stale/superseded substrings erroneously echoed in the response.
    pub matched_stale: Vec<String>,
    /// Normalized fact score in `[0.0, 1.0]`.
    pub score_ratio: f64,
}

/// Result of running a single long-context effective recall probe.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ContextProbeRunResult {
    /// Probe identifier (`ctx_8k_multi_needle_en`, etc.).
    pub probe_id: String,
    /// Probe title.
    pub title: String,
    /// Configured target context tokens (`8192`, `16384`, `32768`).
    pub target_context_tokens: u32,
    /// Exact tokenized prompt token count achieved after calibration.
    pub actual_prompt_tokens: Option<u32>,
    /// Number of filler blocks used to construct the document.
    pub filler_blocks_used: Option<usize>,
    /// Probe language.
    pub language: TaskLanguage,
    /// Non-`None` if the model's loaded context window could not fit this probe.
    pub skipped_reason: Option<String>,
    /// Time To First Token in milliseconds.
    pub ttft_ms: Option<f64>,
    /// Total probe execution duration in milliseconds.
    pub duration_ms: f64,
    /// Prompt tokens reported by `llama-server`.
    pub prompt_tokens_reported: Option<u64>,
    /// Completion tokens reported by `llama-server`.
    pub completion_tokens_reported: Option<u64>,
    /// Extracted thinking/reasoning trace.
    pub reasoning_content: String,
    /// Clean visible assistant response.
    pub visible_response: String,
    /// Interruption reason if timed out or loop-guarded.
    pub interrupted: Option<InterruptReason>,
    /// Per-fact breakdown.
    pub fact_results: Vec<ProbeFactResult>,
    /// Weighted recall score in `[0.0, 1.0]`.
    pub recall_score: f64,
    /// Scaled recall score in `[0.0, 5.0]`.
    pub recall_score_5: f64,
}

/// Calibrates `total_filler_blocks` via exponential bracket + binary search against
/// `llama-server`'s `/tokenize` endpoint so total prompt tokens stay `<= target_prompt_tokens`
/// (with ~64 tokens of chat-template framing margin).
pub fn calibrate_probe_document(
    client: &LlamaClient,
    system_prompt: &str,
    probe: &ContextProbeSpec,
    target_prompt_tokens: u32,
    timeout: Duration,
) -> Result<(String, usize, u32), LlamaClientError> {
    calibrate_with_tokenizer(system_prompt, probe, target_prompt_tokens, |text| {
        client.tokenize(text, true, timeout).map(|t| t.len() as u32)
    })
}

pub(crate) fn calibrate_with_tokenizer<F>(
    system_prompt: &str,
    probe: &ContextProbeSpec,
    target_prompt_tokens: u32,
    mut count_tokens: F,
) -> Result<(String, usize, u32), LlamaClientError>
where
    F: FnMut(&str) -> Result<u32, LlamaClientError>,
{
    const TEMPLATE_MARGIN: u32 = 64;
    let budget = target_prompt_tokens
        .saturating_sub(TEMPLATE_MARGIN)
        .max(256);

    let mut measure = |blocks: usize| -> Result<(String, u32), LlamaClientError> {
        let doc = probe.assemble_document(blocks);
        let full = format!("{system_prompt}\n\n{doc}\n\n{}", probe.question);
        let tok_count = count_tokens(&full)?;
        Ok((doc, tok_count + TEMPLATE_MARGIN))
    };

    let (doc1, tok1) = measure(1)?;
    if tok1 >= target_prompt_tokens {
        return Ok((doc1, 1, tok1));
    }

    let mut low_blocks = 1usize;
    let mut low_doc = doc1;
    let mut low_toks = tok1;

    let mut high_blocks = 2usize;
    let mut high_doc;
    let mut high_toks;

    loop {
        let (d, t) = measure(high_blocks)?;
        high_doc = d;
        high_toks = t;
        if t >= target_prompt_tokens || high_blocks >= 4096 {
            break;
        }
        low_blocks = high_blocks;
        low_doc = high_doc;
        low_toks = high_toks;
        high_blocks *= 2;
    }

    if high_toks <= target_prompt_tokens {
        return Ok((high_doc, high_blocks, high_toks));
    }

    // Binary search in (low_blocks, high_blocks) aiming for [budget - 96, target_prompt_tokens].
    let mut lo = low_blocks;
    let mut hi = high_blocks;
    let mut best_blocks = low_blocks;
    let mut best_doc = low_doc;
    let mut best_toks = low_toks;

    while lo + 1 < hi {
        let mid = lo + (hi - lo) / 2;
        let (doc_mid, tok_mid) = measure(mid)?;
        if tok_mid <= target_prompt_tokens {
            best_blocks = mid;
            best_doc = doc_mid;
            best_toks = tok_mid;
            lo = mid;
            if tok_mid >= budget.saturating_sub(64) {
                break;
            }
        } else {
            hi = mid;
        }
    }

    Ok((best_doc, best_blocks, best_toks))
}

/// Scores a context probe response deterministically against `probe.expected_facts`.
pub fn score_probe_response(
    probe: &ContextProbeSpec,
    response: &str,
) -> (Vec<ProbeFactResult>, f64, f64) {
    let resp_lower = response.to_lowercase();
    let mut results = Vec::with_capacity(probe.expected_facts.len());
    let mut weighted_sum = 0.0_f64;
    let mut total_weight = 0.0_f64;

    for fact in &probe.expected_facts {
        let matched_accepted: Vec<String> = fact
            .accepted_answers
            .iter()
            .filter(|ans| resp_lower.contains(&ans.to_lowercase()))
            .cloned()
            .collect();
        let matched_stale: Vec<String> = fact
            .forbidden_stale_answers
            .iter()
            .filter(|stale| resp_lower.contains(&stale.to_lowercase()))
            .cloned()
            .collect();

        let all_accepted = !fact.accepted_answers.is_empty()
            && matched_accepted.len() == fact.accepted_answers.len();
        let any_accepted = !matched_accepted.is_empty();

        let score_ratio = if all_accepted {
            if matched_stale.is_empty() { 1.0 } else { 0.5 }
        } else if any_accepted {
            let frac = matched_accepted.len() as f64 / fact.accepted_answers.len() as f64;
            if matched_stale.is_empty() {
                frac * 0.8
            } else {
                frac * 0.4
            }
        } else {
            0.0
        };

        weighted_sum += score_ratio * fact.weight;
        total_weight += fact.weight;

        results.push(ProbeFactResult {
            fact_id: fact.id.clone(),
            description: fact.description.clone(),
            weight: fact.weight,
            matched_accepted,
            matched_stale,
            score_ratio,
        });
    }

    let recall_score = if total_weight > 0.0 {
        (weighted_sum / total_weight).clamp(0.0, 1.0)
    } else {
        0.0
    };
    (results, recall_score, recall_score * 5.0)
}

/// Executes all matching long-context effective recall probes against a loaded `llama-server`.
pub fn run_context_probes(
    client: &LlamaClient,
    suite: &BenchmarkSuite,
    runtime: &RuntimeConfig,
    sampling: &SamplingOverridesToSend,
    thinking_enabled: bool,
    ctx_loaded: u32,
    probe_filters: &[String],
) -> (Vec<ContextProbeRunResult>, BTreeMap<u32, f64>) {
    let mut results = Vec::new();
    let mut per_length: BTreeMap<u32, Vec<f64>> = BTreeMap::new();

    for probe in &suite.context_probes {
        if !probe_filters.is_empty() && !probe_filters.iter().any(|f| probe.id.contains(f.as_str()))
        {
            continue;
        }

        if ctx_loaded < probe.target_context_tokens {
            results.push(ContextProbeRunResult {
                probe_id: probe.id.clone(),
                title: probe.title.clone(),
                target_context_tokens: probe.target_context_tokens,
                actual_prompt_tokens: None,
                filler_blocks_used: None,
                language: probe.language,
                skipped_reason: Some(format!(
                    "ctx_loaded ({ctx_loaded}) < target_context_tokens ({})",
                    probe.target_context_tokens
                )),
                ttft_ms: None,
                duration_ms: 0.0,
                prompt_tokens_reported: None,
                completion_tokens_reported: None,
                reasoning_content: String::new(),
                visible_response: String::new(),
                interrupted: None,
                fact_results: Vec::new(),
                recall_score: 0.0,
                recall_score_5: 0.0,
            });
            continue;
        }

        let headroom: u32 = if thinking_enabled { 2048 } else { 512 };
        let prompt_target = if ctx_loaded >= probe.target_context_tokens.saturating_add(headroom) {
            probe.target_context_tokens
        } else {
            ctx_loaded
                .saturating_sub(headroom)
                .max(probe.target_context_tokens / 2)
        };

        let tokenize_timeout = Duration::from_secs(30);
        let (doc, blocks_used, actual_prompt_tokens) = match calibrate_probe_document(
            client,
            &suite.prompts.context_probe_system_prompt,
            probe,
            prompt_target,
            tokenize_timeout,
        ) {
            Ok(cal) => cal,
            Err(err) => {
                results.push(ContextProbeRunResult {
                    probe_id: probe.id.clone(),
                    title: probe.title.clone(),
                    target_context_tokens: probe.target_context_tokens,
                    actual_prompt_tokens: None,
                    filler_blocks_used: None,
                    language: probe.language,
                    skipped_reason: Some(format!("tokenization failed: {err}")),
                    ttft_ms: None,
                    duration_ms: 0.0,
                    prompt_tokens_reported: None,
                    completion_tokens_reported: None,
                    reasoning_content: String::new(),
                    visible_response: String::new(),
                    interrupted: None,
                    fact_results: Vec::new(),
                    recall_score: 0.0,
                    recall_score_5: 0.0,
                });
                continue;
            }
        };

        let user_msg = format!("{doc}\n\n{}", probe.question);
        let mut req_obj = Map::new();
        req_obj.insert("stream".to_string(), json!(true));
        req_obj.insert("max_tokens".to_string(), json!(headroom));
        req_obj.insert(
            "messages".to_string(),
            json!([
                {"role": "system", "content": suite.prompts.context_probe_system_prompt},
                {"role": "user", "content": user_msg},
            ]),
        );
        sampling.apply_to_request(&mut req_obj);

        let timeout = Duration::from_secs(runtime.task_timeout_secs);
        let loop_cfg = (
            runtime.loop_repeat_window_chars as usize,
            runtime.loop_repeat_threshold as usize,
        );

        match client.chat_completion_stream(&Value::Object(req_obj), timeout, None, Some(loop_cfg))
        {
            Ok(res) => {
                let (visible_response, reasoning_content) =
                    extract_thinking_and_visible(&res.visible_content, &res.reasoning_content);
                let (fact_results, recall_score, recall_score_5) =
                    score_probe_response(probe, &visible_response);

                per_length
                    .entry(probe.target_context_tokens)
                    .or_default()
                    .push(recall_score);

                results.push(ContextProbeRunResult {
                    probe_id: probe.id.clone(),
                    title: probe.title.clone(),
                    target_context_tokens: probe.target_context_tokens,
                    actual_prompt_tokens: Some(actual_prompt_tokens),
                    filler_blocks_used: Some(blocks_used),
                    language: probe.language,
                    skipped_reason: None,
                    ttft_ms: res.ttft_ms,
                    duration_ms: res.duration_ms,
                    prompt_tokens_reported: res.prompt_tokens,
                    completion_tokens_reported: res.completion_tokens,
                    reasoning_content,
                    visible_response,
                    interrupted: res.interrupted,
                    fact_results,
                    recall_score,
                    recall_score_5,
                });
            }
            Err(err) => {
                results.push(ContextProbeRunResult {
                    probe_id: probe.id.clone(),
                    title: probe.title.clone(),
                    target_context_tokens: probe.target_context_tokens,
                    actual_prompt_tokens: Some(actual_prompt_tokens),
                    filler_blocks_used: Some(blocks_used),
                    language: probe.language,
                    skipped_reason: Some(format!("inference failed: {err}")),
                    ttft_ms: None,
                    duration_ms: 0.0,
                    prompt_tokens_reported: None,
                    completion_tokens_reported: None,
                    reasoning_content: String::new(),
                    visible_response: String::new(),
                    interrupted: None,
                    fact_results: Vec::new(),
                    recall_score: 0.0,
                    recall_score_5: 0.0,
                });
            }
        }
    }

    let summary = per_length
        .into_iter()
        .map(|(len, scores)| {
            let avg = scores.iter().sum::<f64>() / scores.len() as f64;
            (len, avg)
        })
        .collect();

    (results, summary)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::suite::{GradingRubric, NeedlePlacement, ProbeExpectedFact};

    fn sample_probe() -> ContextProbeSpec {
        ContextProbeSpec {
            id: "ctx_test".to_string(),
            title: "Test probe".to_string(),
            target_context_tokens: 1024,
            language: TaskLanguage::Zh,
            description: "Test".to_string(),
            document_header: "=== HEADER ===".to_string(),
            filler_paragraphs: vec![
                "Entry {{ENTRY_NUM}} on {{DATE_LABEL}}: routine check completed.".to_string(),
            ],
            needles: vec![NeedlePlacement {
                id: "n1".to_string(),
                depth_ratio: 0.5,
                text: "Updated venue: 西区凉亭广场 at 14:30.".to_string(),
            }],
            question: "What is the venue and time?".to_string(),
            expected_facts: vec![
                ProbeExpectedFact {
                    id: "f1".to_string(),
                    description: "Venue and time".to_string(),
                    accepted_answers: vec!["西区凉亭广场".to_string(), "14:30".to_string()],
                    forbidden_stale_answers: vec!["东门草坪".to_string()],
                    weight: 2.0,
                },
                ProbeExpectedFact {
                    id: "f2".to_string(),
                    description: "Voucher".to_string(),
                    accepted_answers: vec!["YC-2026-07".to_string()],
                    forbidden_stale_answers: vec![],
                    weight: 1.0,
                },
            ],
            rubric: GradingRubric {
                criteria_summary: "c".to_string(),
                score_5: "5".to_string(),
                score_4: "4".to_string(),
                score_3: "3".to_string(),
                score_2: "2".to_string(),
                score_1: "1".to_string(),
                score_0: "0".to_string(),
            },
        }
    }

    #[test]
    fn calibrates_document_within_token_budget() {
        let probe = sample_probe();
        let (_doc, blocks, toks) =
            calibrate_with_tokenizer("System prompt", &probe, 1024, |text| {
                // Approximate 1 token per 4 bytes.
                Ok((text.len() as u32) / 4)
            })
            .expect("calibrate");

        assert!(blocks > 10);
        assert!(toks <= 1024);
        assert!(
            toks >= 850,
            "expected calibrated tokens near 1024, got {toks}"
        );
    }

    #[test]
    fn scores_accepted_and_stale_facts() {
        let probe = sample_probe();
        let (facts_perfect, score_perfect, score5) = score_probe_response(
            &probe,
            "最终地点为西区凉亭广场，时间 14:30，凭证号 YC-2026-07。",
        );
        assert_eq!(facts_perfect.len(), 2);
        assert!((score_perfect - 1.0).abs() < 1e-9);
        assert!((score5 - 5.0).abs() < 1e-9);

        let (_facts_stale, score_stale, _) =
            score_probe_response(&probe, "原定东门草坪，现改至西区凉亭广场 14:30，YC-2026-07");
        // f1 penalized to 0.5 (weight 2.0), f2 = 1.0 (weight 1.0) => (1.0 + 1.0) / 3.0
        assert!((score_stale - (2.0 / 3.0)).abs() < 1e-9);
    }
}
