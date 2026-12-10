//! Pure-Rust GGUF v2/v3 header and tensor metadata parser.

use std::collections::HashMap;
use std::fs::File;
use std::io::{BufReader, Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use thiserror::Error;

const GGUF_MAGIC: [u8; 4] = *b"GGUF";
const MAX_ARRAY_DEPTH: usize = 8;
const MAX_CAPTURED_STRING_LEN: u64 = 8 * 1024 * 1024;
const MAX_SKIPPABLE_STRING_LEN: u64 = 256 * 1024 * 1024;
const MAX_TENSOR_DIMS: u32 = 16;

/// Errors encountered while reading or parsing a GGUF file header.
#[derive(Debug, Error)]
pub enum GgufError {
    /// Underlying filesystem I/O failure.
    #[error("I/O error reading GGUF {path}: {source}")]
    Io {
        /// File path being parsed.
        path: PathBuf,
        /// Underlying I/O error.
        #[source]
        source: std::io::Error,
    },

    /// File does not begin with the `GGUF` magic header.
    #[error("invalid GGUF magic header in {0}")]
    InvalidMagic(PathBuf),

    /// GGUF format version is unsupported (only v2 and v3 are supported).
    #[error("unsupported GGUF version {version} in {path}")]
    UnsupportedVersion {
        /// File path being parsed.
        path: PathBuf,
        /// Version integer found in header.
        version: u32,
    },

    /// Unknown or malformed GGUF metadata value type ID.
    #[error("unknown GGUF value type {value_type} in {path}")]
    InvalidValueType {
        /// File path being parsed.
        path: PathBuf,
        /// Numeric type ID encountered.
        value_type: u32,
    },

    /// Corrupt, truncated, or unexpectedly large GGUF metadata/tensor entry.
    #[error("corrupt GGUF structure in {path}: {reason}")]
    Corrupt {
        /// File path being parsed.
        path: PathBuf,
        /// Human-readable cause.
        reason: String,
    },
}

/// Extracted metadata from a GGUF v2/v3 file header and tensor info table.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct GgufMetadata {
    /// GGUF format version (2 or 3).
    pub gguf_version: u32,
    /// Number of tensors stored in this GGUF file.
    pub tensor_count: u64,
    /// Number of metadata key-value pairs in the header.
    pub kv_count: u64,
    /// Total parameter elements summed over all tensors in this file.
    pub exact_param_count: u64,
    /// `general.architecture` value (e.g., `"llama"`, `"qwen35"`, `"gemma4"`).
    pub architecture: Option<String>,
    /// `general.type` value (e.g., `"model"`, `"mmproj"`, `"adapter"`).
    pub model_type: Option<String>,
    /// `general.name` value.
    pub name: Option<String>,
    /// `general.basename` value.
    pub basename: Option<String>,
    /// `general.size_label` value (e.g., `"8.9B"`).
    pub size_label: Option<String>,
    /// `general.file_type` numeric ID.
    pub file_type_id: Option<u32>,
    /// Human-readable `LLAMA_FTYPE_*` name mapped from `file_type_id`.
    pub file_type_name: Option<String>,
    /// `general.quantization_version` value.
    pub quantization_version: Option<u32>,
    /// Declared context window length (`<arch>.context_length`).
    pub context_length: Option<u64>,
    /// Transformer block/layer count (`<arch>.block_count`).
    pub block_count: Option<u64>,
    /// Model embedding dimension (`<arch>.embedding_length`).
    pub embedding_length: Option<u64>,
    /// Feed-forward intermediate dimension (`<arch>.feed_forward_length`).
    pub feed_forward_length: Option<u64>,
    /// Query attention head count (`<arch>.attention.head_count`).
    pub attention_head_count: Option<u64>,
    /// Key/value attention head counts (`<arch>.attention.head_count_kv`, scalar or per-layer).
    pub attention_head_count_kv: Option<Vec<u64>>,
    /// Per-head key dimension (`<arch>.attention.key_length`).
    pub attention_key_length: Option<u64>,
    /// Per-head value dimension (`<arch>.attention.value_length`).
    pub attention_value_length: Option<u64>,
    /// Sliding window attention length (`<arch>.attention.sliding_window`).
    pub attention_sliding_window: Option<u64>,
    /// Per-head key dimension used by SWA layers (`<arch>.attention.key_length_swa`).
    #[serde(default)]
    pub attention_key_length_swa: Option<u64>,
    /// Per-head value dimension used by SWA layers (`<arch>.attention.value_length_swa`).
    #[serde(default)]
    pub attention_value_length_swa: Option<u64>,
    /// Per-layer boolean pattern where `true` marks sliding-window layers (`<arch>.attention.sliding_window_pattern`).
    #[serde(default)]
    pub attention_sliding_window_pattern: Option<Vec<bool>>,
    /// Number of top layers reusing earlier KV caches without allocating new KV buffers (`<arch>.attention.shared_kv_layers`).
    #[serde(default)]
    pub attention_shared_kv_layers: Option<u64>,
    /// Full-attention layer interval for hybrid recurrent models (`<arch>.full_attention_interval`).
    pub full_attention_interval: Option<u64>,
    /// State-space model recurrent state size (`<arch>.ssm.state_size`).
    pub ssm_state_size: Option<u64>,
    /// State-space model conv kernel size (`<arch>.ssm.conv_kernel`).
    pub ssm_conv_kernel: Option<u64>,
    /// State-space model inner dimension (`<arch>.ssm.inner_size`).
    pub ssm_inner_size: Option<u64>,
    /// Mixture-of-Experts total expert count (`<arch>.expert_count`).
    pub expert_count: Option<u64>,
    /// Mixture-of-Experts active experts per token (`<arch>.expert_used_count`).
    pub expert_used_count: Option<u64>,
    /// Zero-based split shard index (`split.no`), if this file is a split part.
    pub split_no: Option<u32>,
    /// Total number of split shards (`split.count`), if split.
    pub split_count: Option<u32>,
    /// Total tensor count across all split shards (`split.tensors.count`).
    pub split_tensors_count: Option<u64>,
    /// Whether `tokenizer.chat_template` is present.
    pub has_chat_template: bool,
    /// Heuristic: whether the chat template appears to handle tools/functions.
    pub chat_template_mentions_tools: bool,
    /// Heuristic: whether the chat template appears to handle thinking/reasoning tags.
    pub chat_template_mentions_thinking: bool,
    /// Heuristic: whether the chat template inspects a `reasoning_effort` variable.
    #[serde(default)]
    pub chat_template_supports_reasoning_effort: bool,
    /// Heuristic: default `reasoning_effort` level used by the chat template when unspecified.
    #[serde(default)]
    pub chat_template_default_reasoning_effort: Option<String>,
    /// Heuristic: canonical `reasoning_effort` levels handled by the chat template.
    #[serde(default)]
    pub chat_template_reasoning_effort_levels: Vec<String>,
    /// Heuristic: whether the chat template references vision/image inputs.
    pub chat_template_mentions_vision: bool,
    /// Heuristic: whether the chat template references audio inputs.
    pub chat_template_mentions_audio: bool,
    /// True if GGUF metadata declares a vision encoder (`clip.has_vision_encoder` or `<arch>.vision.*`).
    pub has_vision_encoder: bool,
    /// True if GGUF metadata declares an audio encoder (`clip.has_audio_encoder` or `<arch>.audio.*`).
    pub has_audio_encoder: bool,
    /// Multimodal projector type (`clip.projector_type`), if present.
    pub projector_type: Option<String>,
    /// True if GGUF metadata or tensor names indicate built-in Multi-Token Prediction (MTP) heads.
    pub has_mtp_tensors: bool,
    /// True if metadata identifies this file as a standalone speculative draft model (`dflash`, `dspark`, `eagle`, `mtp`).
    pub is_draft_model: bool,
    /// True if metadata identifies this file as an auxiliary non-LLM artifact (e.g., `mmproj` or draft model).
    pub is_auxiliary: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum GgufValueType {
    Uint8 = 0,
    Int8 = 1,
    Uint16 = 2,
    Int16 = 3,
    Uint32 = 4,
    Int32 = 5,
    Float32 = 6,
    Bool = 7,
    String = 8,
    Array = 9,
    Uint64 = 10,
    Int64 = 11,
    Float64 = 12,
}

impl GgufValueType {
    fn from_u32(raw: u32, path: &Path) -> Result<Self, GgufError> {
        match raw {
            0 => Ok(Self::Uint8),
            1 => Ok(Self::Int8),
            2 => Ok(Self::Uint16),
            3 => Ok(Self::Int16),
            4 => Ok(Self::Uint32),
            5 => Ok(Self::Int32),
            6 => Ok(Self::Float32),
            7 => Ok(Self::Bool),
            8 => Ok(Self::String),
            9 => Ok(Self::Array),
            10 => Ok(Self::Uint64),
            11 => Ok(Self::Int64),
            12 => Ok(Self::Float64),
            _ => Err(GgufError::InvalidValueType {
                path: path.to_path_buf(),
                value_type: raw,
            }),
        }
    }

    const fn fixed_byte_size(self) -> Option<u64> {
        match self {
            Self::Uint8 | Self::Int8 | Self::Bool => Some(1),
            Self::Uint16 | Self::Int16 => Some(2),
            Self::Uint32 | Self::Int32 | Self::Float32 => Some(4),
            Self::Uint64 | Self::Int64 | Self::Float64 => Some(8),
            Self::String | Self::Array => None,
        }
    }
}

const MAX_CAPTURED_ARRAY_LEN: u64 = 2048;

#[derive(Debug, Clone)]
enum ParsedScalar {
    String(String),
    U64(u64),
    Bool(bool),
    U64Array(Vec<u64>),
    BoolArray(Vec<bool>),
}

/// Parses GGUF header metadata and tensor dimensions from `path`.
pub fn parse_gguf_metadata(path: &Path) -> Result<GgufMetadata, GgufError> {
    let file = File::open(path).map_err(|source| GgufError::Io {
        path: path.to_path_buf(),
        source,
    })?;
    let mut reader = BufReader::new(file);

    let mut magic = [0u8; 4];
    read_exact(&mut reader, &mut magic, path)?;
    if magic != GGUF_MAGIC {
        return Err(GgufError::InvalidMagic(path.to_path_buf()));
    }

    let gguf_version = read_u32(&mut reader, path)?;
    if gguf_version != 2 && gguf_version != 3 {
        return Err(GgufError::UnsupportedVersion {
            path: path.to_path_buf(),
            version: gguf_version,
        });
    }

    let tensor_count = read_u64(&mut reader, path)?;
    let kv_count = read_u64(&mut reader, path)?;

    let mut kv_scalars: HashMap<String, ParsedScalar> = HashMap::new();
    let mut saw_vision_key = false;
    let mut saw_audio_key = false;
    let mut saw_mtp_key = false;

    for _ in 0..kv_count {
        let key = read_gguf_string_checked(&mut reader, path, MAX_CAPTURED_STRING_LEN)?;
        let raw_type = read_u32(&mut reader, path)?;
        let vtype = GgufValueType::from_u32(raw_type, path)?;

        if key.contains(".vision.") || key.starts_with("vision.") {
            saw_vision_key = true;
        }
        if key.contains(".audio.") || key.starts_with("audio.") {
            saw_audio_key = true;
        }
        if key.contains(".mtp.") || key.ends_with(".nextn_predict_layers") {
            saw_mtp_key = true;
        }

        if should_capture_key(&key) {
            if let Some(val) = read_scalar_for_capture(&mut reader, vtype, path)? {
                kv_scalars.insert(key, val);
            }
        } else {
            skip_value(&mut reader, vtype, path, 0)?;
        }
    }

    let mut exact_param_count: u64 = 0;
    let mut has_mtp_tensors = saw_mtp_key;
    for _ in 0..tensor_count {
        // Tensor name (inspect for MTP/NextN tensors)
        let tname = read_gguf_string_checked(&mut reader, path, MAX_CAPTURED_STRING_LEN)?;
        let tname_low = tname.to_ascii_lowercase();
        if tname_low.contains("mtp") || tname_low.contains("nextn") {
            has_mtp_tensors = true;
        }
        let n_dims = read_u32(&mut reader, path)?;
        if n_dims > MAX_TENSOR_DIMS {
            return Err(GgufError::Corrupt {
                path: path.to_path_buf(),
                reason: format!("tensor n_dims ({n_dims}) exceeds safety cap ({MAX_TENSOR_DIMS})"),
            });
        }
        let mut elements: u64 = 1;
        for _ in 0..n_dims {
            let dim = read_u64(&mut reader, path)?;
            elements = elements.saturating_mul(dim);
        }
        if n_dims > 0 {
            exact_param_count = exact_param_count.saturating_add(elements);
        }
        // Skip ggml_type (u32) + offset (u64) = 12 bytes
        skip_bytes(&mut reader, 12, path)?;
    }

    Ok(build_metadata(
        gguf_version,
        tensor_count,
        kv_count,
        exact_param_count,
        &kv_scalars,
        saw_vision_key,
        saw_audio_key,
        has_mtp_tensors,
    ))
}

fn should_capture_key(key: &str) -> bool {
    matches!(
        key,
        "general.architecture"
            | "general.type"
            | "general.name"
            | "general.basename"
            | "general.size_label"
            | "general.file_type"
            | "general.quantization_version"
            | "split.no"
            | "split.count"
            | "split.tensors.count"
            | "tokenizer.chat_template"
            | "clip.has_vision_encoder"
            | "clip.has_audio_encoder"
            | "clip.projector_type"
    ) || key.ends_with(".context_length")
        || key.ends_with(".block_count")
        || key.ends_with(".embedding_length")
        || key.ends_with(".feed_forward_length")
        || key.ends_with(".attention.head_count")
        || key.ends_with(".attention.head_count_kv")
        || key.ends_with(".attention.key_length")
        || key.ends_with(".attention.value_length")
        || key.ends_with(".attention.sliding_window")
        || key.ends_with(".attention.key_length_swa")
        || key.ends_with(".attention.value_length_swa")
        || key.ends_with(".attention.sliding_window_pattern")
        || key.ends_with(".attention.shared_kv_layers")
        || key.ends_with(".full_attention_interval")
        || key.ends_with(".ssm.state_size")
        || key.ends_with(".ssm.conv_kernel")
        || key.ends_with(".ssm.inner_size")
        || key.ends_with(".expert_count")
        || key.ends_with(".expert_used_count")
}

#[allow(clippy::too_many_arguments)]
fn build_metadata(
    gguf_version: u32,
    tensor_count: u64,
    kv_count: u64,
    exact_param_count: u64,
    kv: &HashMap<String, ParsedScalar>,
    saw_vision_key: bool,
    saw_audio_key: bool,
    has_mtp_tensors: bool,
) -> GgufMetadata {
    let architecture = get_string(kv, "general.architecture");
    let model_type = get_string(kv, "general.type");
    let name = get_string(kv, "general.name");
    let basename = get_string(kv, "general.basename");
    let size_label = get_string(kv, "general.size_label");
    let file_type_id = get_u64(kv, "general.file_type").and_then(|v| u32::try_from(v).ok());
    let file_type_name = file_type_id.and_then(map_llama_file_type);
    let quantization_version =
        get_u64(kv, "general.quantization_version").and_then(|v| u32::try_from(v).ok());

    let context_length = resolve_arch_u64(kv, architecture.as_deref(), "context_length");
    let block_count = resolve_arch_u64(kv, architecture.as_deref(), "block_count");
    let embedding_length = resolve_arch_u64(kv, architecture.as_deref(), "embedding_length");
    let feed_forward_length = resolve_arch_u64(kv, architecture.as_deref(), "feed_forward_length");
    let attention_head_count =
        resolve_arch_u64(kv, architecture.as_deref(), "attention.head_count");
    let attention_head_count_kv =
        resolve_arch_u64_list(kv, architecture.as_deref(), "attention.head_count_kv");
    let attention_key_length =
        resolve_arch_u64(kv, architecture.as_deref(), "attention.key_length");
    let attention_value_length =
        resolve_arch_u64(kv, architecture.as_deref(), "attention.value_length");
    let attention_sliding_window =
        resolve_arch_u64(kv, architecture.as_deref(), "attention.sliding_window");
    let attention_key_length_swa =
        resolve_arch_u64(kv, architecture.as_deref(), "attention.key_length_swa");
    let attention_value_length_swa =
        resolve_arch_u64(kv, architecture.as_deref(), "attention.value_length_swa");
    let attention_sliding_window_pattern = resolve_arch_bool_list(
        kv,
        architecture.as_deref(),
        "attention.sliding_window_pattern",
    );
    let attention_shared_kv_layers =
        resolve_arch_u64(kv, architecture.as_deref(), "attention.shared_kv_layers");
    let full_attention_interval =
        resolve_arch_u64(kv, architecture.as_deref(), "full_attention_interval");
    let ssm_state_size = resolve_arch_u64(kv, architecture.as_deref(), "ssm.state_size");
    let ssm_conv_kernel = resolve_arch_u64(kv, architecture.as_deref(), "ssm.conv_kernel");
    let ssm_inner_size = resolve_arch_u64(kv, architecture.as_deref(), "ssm.inner_size");
    let expert_count = resolve_arch_u64(kv, architecture.as_deref(), "expert_count");
    let expert_used_count = resolve_arch_u64(kv, architecture.as_deref(), "expert_used_count");

    let split_no = get_u64(kv, "split.no").and_then(|v| u32::try_from(v).ok());
    let split_count = get_u64(kv, "split.count").and_then(|v| u32::try_from(v).ok());
    let split_tensors_count = get_u64(kv, "split.tensors.count");

    let chat_template = get_string(kv, "tokenizer.chat_template");
    let has_chat_template = chat_template.is_some();
    let (
        chat_template_mentions_tools,
        chat_template_mentions_thinking,
        chat_template_mentions_vision,
        chat_template_mentions_audio,
    ) = inspect_chat_template(chat_template.as_deref());
    let (
        chat_template_supports_reasoning_effort,
        chat_template_default_reasoning_effort,
        chat_template_reasoning_effort_levels,
    ) = inspect_reasoning_effort_template(chat_template.as_deref());

    let has_vision_encoder =
        get_bool(kv, "clip.has_vision_encoder").unwrap_or(false) || saw_vision_key;
    let has_audio_encoder =
        get_bool(kv, "clip.has_audio_encoder").unwrap_or(false) || saw_audio_key;
    let projector_type = get_string(kv, "clip.projector_type");
    let is_draft_model = is_draft_metadata(model_type.as_deref(), architecture.as_deref());
    let is_auxiliary =
        is_auxiliary_metadata(model_type.as_deref(), architecture.as_deref()) || is_draft_model;

    GgufMetadata {
        gguf_version,
        tensor_count,
        kv_count,
        exact_param_count,
        architecture,
        model_type,
        name,
        basename,
        size_label,
        file_type_id,
        file_type_name,
        quantization_version,
        context_length,
        block_count,
        embedding_length,
        feed_forward_length,
        attention_head_count,
        attention_head_count_kv,
        attention_key_length,
        attention_value_length,
        attention_sliding_window,
        attention_key_length_swa,
        attention_value_length_swa,
        attention_sliding_window_pattern,
        attention_shared_kv_layers,
        full_attention_interval,
        ssm_state_size,
        ssm_conv_kernel,
        ssm_inner_size,
        expert_count,
        expert_used_count,
        split_no,
        split_count,
        split_tensors_count,
        has_chat_template,
        chat_template_mentions_tools,
        chat_template_mentions_thinking,
        chat_template_supports_reasoning_effort,
        chat_template_default_reasoning_effort,
        chat_template_reasoning_effort_levels,
        chat_template_mentions_vision,
        chat_template_mentions_audio,
        has_vision_encoder,
        has_audio_encoder,
        projector_type,
        has_mtp_tensors,
        is_draft_model,
        is_auxiliary,
    }
}

fn get_string(kv: &HashMap<String, ParsedScalar>, key: &str) -> Option<String> {
    match kv.get(key) {
        Some(ParsedScalar::String(s)) => Some(s.clone()),
        _ => None,
    }
}

fn get_u64(kv: &HashMap<String, ParsedScalar>, key: &str) -> Option<u64> {
    match kv.get(key) {
        Some(ParsedScalar::U64(n)) => Some(*n),
        _ => None,
    }
}

fn get_bool(kv: &HashMap<String, ParsedScalar>, key: &str) -> Option<bool> {
    match kv.get(key) {
        Some(ParsedScalar::Bool(b)) => Some(*b),
        _ => None,
    }
}

fn resolve_arch_u64(
    kv: &HashMap<String, ParsedScalar>,
    architecture: Option<&str>,
    suffix: &str,
) -> Option<u64> {
    if let Some(arch) = architecture {
        let exact_key = format!("{arch}.{suffix}");
        if let Some(v) = get_u64(kv, &exact_key) {
            return Some(v);
        }
    }
    let dotted_suffix = format!(".{suffix}");
    let mut fallback: Option<u64> = None;
    for (k, v) in kv {
        if k.ends_with(&dotted_suffix)
            && let ParsedScalar::U64(n) = v
        {
            fallback = Some(*n);
            break;
        }
    }
    fallback
}

fn resolve_arch_u64_list(
    kv: &HashMap<String, ParsedScalar>,
    architecture: Option<&str>,
    suffix: &str,
) -> Option<Vec<u64>> {
    let extract = |val: &ParsedScalar| -> Option<Vec<u64>> {
        match val {
            ParsedScalar::U64(n) => Some(vec![*n]),
            ParsedScalar::U64Array(arr) if !arr.is_empty() => Some(arr.clone()),
            _ => None,
        }
    };
    if let Some(arch) = architecture {
        let exact_key = format!("{arch}.{suffix}");
        if let Some(val) = kv.get(&exact_key).and_then(extract) {
            return Some(val);
        }
    }
    let dotted_suffix = format!(".{suffix}");
    for (k, v) in kv {
        if k.ends_with(&dotted_suffix)
            && let Some(val) = extract(v)
        {
            return Some(val);
        }
    }
    None
}

fn resolve_arch_bool_list(
    kv: &HashMap<String, ParsedScalar>,
    architecture: Option<&str>,
    suffix: &str,
) -> Option<Vec<bool>> {
    let extract = |val: &ParsedScalar| -> Option<Vec<bool>> {
        match val {
            ParsedScalar::BoolArray(arr) if !arr.is_empty() => Some(arr.clone()),
            _ => None,
        }
    };
    if let Some(arch) = architecture {
        let exact_key = format!("{arch}.{suffix}");
        if let Some(val) = kv.get(&exact_key).and_then(extract) {
            return Some(val);
        }
    }
    let dotted_suffix = format!(".{suffix}");
    for (k, v) in kv {
        if k.ends_with(&dotted_suffix)
            && let Some(val) = extract(v)
        {
            return Some(val);
        }
    }
    None
}

fn inspect_chat_template(template: Option<&str>) -> (bool, bool, bool, bool) {
    let Some(tpl) = template else {
        return (false, false, false, false);
    };
    let lower = tpl.to_ascii_lowercase();
    let mentions_tools = lower.contains("tools")
        || lower.contains("tool_call")
        || lower.contains("function_call")
        || lower.contains("<|tool");
    let mentions_thinking = lower.contains("enable_thinking")
        || lower.contains("<think>")
        || lower.contains("<|thought|>")
        || lower.contains("reasoning_content")
        || lower.contains("<|channel>thought");
    let mentions_vision = lower.contains("<|image")
        || lower.contains("<start_of_image>")
        || lower.contains("<|vision_start|>")
        || lower.contains("image_url")
        || lower.contains("<image>");
    let mentions_audio = lower.contains("<|audio")
        || lower.contains("<start_of_audio>")
        || lower.contains("audio_url")
        || lower.contains("<audio>");
    (
        mentions_tools,
        mentions_thinking,
        mentions_vision,
        mentions_audio,
    )
}

const CANONICAL_REASONING_EFFORT_LEVELS: &[&str] =
    &["none", "minimal", "low", "medium", "high", "xhigh", "max"];

/// Inspects a Jinja `tokenizer.chat_template` string for `reasoning_effort` support,
/// its built-in default level, and the canonical effort levels it handles.
pub fn inspect_reasoning_effort_template(
    template: Option<&str>,
) -> (bool, Option<String>, Vec<String>) {
    let Some(tpl) = template else {
        return (false, None, Vec::new());
    };
    if !contains_identifier(tpl, "reasoning_effort") {
        return (false, None, Vec::new());
    }

    let effort_map = parse_effort_map(tpl);
    let default_effort = extract_default_reasoning_effort(tpl, &effort_map);
    let levels = extract_reasoning_effort_levels(tpl, &effort_map);
    (true, default_effort, levels)
}

fn contains_identifier(haystack: &str, ident: &str) -> bool {
    let bytes = haystack.as_bytes();
    let mut search_from = 0usize;
    while let Some(rel) = haystack[search_from..].find(ident) {
        let start = search_from + rel;
        let end = start + ident.len();
        let left_ok = start == 0 || !is_ident_char(bytes[start - 1]);
        let right_ok = end == bytes.len() || !is_ident_char(bytes[end]);
        if left_ok && right_ok {
            return true;
        }
        search_from = end;
    }
    false
}

fn is_ident_char(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

fn skip_ws(bytes: &[u8], mut idx: usize) -> usize {
    while idx < bytes.len() && bytes[idx].is_ascii_whitespace() {
        idx += 1;
    }
    idx
}

fn parse_quoted_literal(s: &str) -> Option<(String, usize)> {
    let bytes = s.as_bytes();
    let quote = *bytes.first()?;
    if quote != b'\'' && quote != b'"' {
        return None;
    }
    let rest = &s[1..];
    let end = rest.find(quote as char)?;
    Some((rest[..end].to_string(), end + 2))
}

fn parse_effort_map(tpl: &str) -> Vec<(String, String)> {
    let mut pairs = Vec::new();
    let mut search_from = 0usize;
    while let Some(rel) = tpl[search_from..].find("effort_map") {
        let pos = search_from + rel + "effort_map".len();
        let after_ws = skip_ws(tpl.as_bytes(), pos);
        if !tpl[after_ws..].starts_with('=') {
            search_from = pos;
            continue;
        }
        let after_eq = skip_ws(tpl.as_bytes(), after_ws + 1);
        if !tpl[after_eq..].starts_with('{') {
            search_from = pos;
            continue;
        }
        let Some(close_rel) = tpl[after_eq..].find('}') else {
            break;
        };
        let body = &tpl[after_eq + 1..after_eq + close_rel];
        for entry in body.split(',') {
            let trimmed = entry.trim();
            let Some((key, key_len)) = parse_quoted_literal(trimmed) else {
                continue;
            };
            let rest = trimmed[key_len..].trim_start();
            let Some(val_part) = rest.strip_prefix(':') else {
                continue;
            };
            let val_trimmed = val_part.trim();
            if !val_trimmed.is_empty() {
                pairs.push((key.to_ascii_lowercase(), val_trimmed.to_string()));
            }
        }
        if !pairs.is_empty() {
            return pairs;
        }
        search_from = after_eq + close_rel + 1;
    }
    pairs
}

fn extract_default_reasoning_effort(tpl: &str, effort_map: &[(String, String)]) -> Option<String> {
    // 1. Jinja `default(...)` filter: `reasoning_effort | default('high')`
    let mut search_from = 0usize;
    while let Some(rel) = tpl[search_from..].find("reasoning_effort") {
        let start = search_from + rel;
        let end = start + "reasoning_effort".len();
        let bytes = tpl.as_bytes();
        let left_ok = start == 0 || !is_ident_char(bytes[start - 1]);
        let right_ok = end == bytes.len() || !is_ident_char(bytes[end]);
        search_from = end;
        if !left_ok || !right_ok {
            continue;
        }

        let mut i = skip_ws(bytes, end);
        if !tpl[i..].starts_with('|') {
            continue;
        }
        i = skip_ws(bytes, i + 1);
        if !tpl[i..].starts_with("default") {
            continue;
        }
        i = skip_ws(bytes, i + "default".len());
        if !tpl[i..].starts_with('(') {
            continue;
        }
        i = skip_ws(bytes, i + 1);
        if let Some((lit, _)) = parse_quoted_literal(&tpl[i..]) {
            return Some(lit.to_ascii_lowercase());
        }
    }

    // 2. `is not defined` / `is undefined` block setting `reasoning_effort = "..."`
    for marker in [
        "reasoning_effort is not defined",
        "reasoning_effort is undefined",
    ] {
        if let Some(pos) = tpl.find(marker) {
            let window_end = tpl.ceil_char_boundary((pos + 220).min(tpl.len()));
            let window = &tpl[pos..window_end];
            if let Some(set_pos) = window.find("reasoning_effort") {
                let mut sub = &window[set_pos + "reasoning_effort".len()..];
                if let Some(next_pos) = sub.find("reasoning_effort") {
                    sub = &sub[next_pos + "reasoning_effort".len()..];
                }
                let idx = skip_ws(sub.as_bytes(), 0);
                if sub[idx..].starts_with('=') {
                    let val_idx = skip_ws(sub.as_bytes(), idx + 1);
                    if let Some((lit, _)) = parse_quoted_literal(&sub[val_idx..]) {
                        return Some(lit.to_ascii_lowercase());
                    }
                }
            }
        }
    }

    // 3. Ternary default with optional numeric `effort_map` lookup (e.g., Inkling-2-Mini)
    if let Some(pos) = tpl.find("reasoning_effort if reasoning_effort is defined") {
        let tag_end = tpl[pos..]
            .find("%}")
            .map_or((pos + 160).min(tpl.len()), |e| pos + e);
        let snippet = &tpl[pos..tag_end];
        if let Some(else_pos) = snippet.find(" else ") {
            let rhs = snippet[else_pos + " else ".len()..]
                .trim_start()
                .trim_end_matches(['-', '%', '}'])
                .trim();
            if let Some((lit, _)) = parse_quoted_literal(rhs) {
                return Some(lit.to_ascii_lowercase());
            }
            let num_token = rhs
                .split(|c: char| !c.is_ascii_digit() && c != '.')
                .next()
                .unwrap_or("");
            if !num_token.is_empty()
                && let Ok(target_val) = num_token.parse::<f64>()
            {
                for (level, mapped) in effort_map {
                    if let Ok(mv) = mapped.parse::<f64>()
                        && (mv - target_val).abs() < 1e-6
                    {
                        return Some(level.clone());
                    }
                }
            }
        }
    }

    // 4. Binary `low_effort` toggle (e.g., granite-4.2)
    if tpl.contains("low_effort")
        && (tpl.contains("reasoning_effort == \"low\"")
            || tpl.contains("reasoning_effort == 'low'"))
    {
        return Some("normal".to_string());
    }

    None
}

fn extract_reasoning_effort_levels(tpl: &str, effort_map: &[(String, String)]) -> Vec<String> {
    if !effort_map.is_empty() {
        let map_keys: Vec<String> = effort_map.iter().map(|(k, _)| k.clone()).collect();
        let levels: Vec<String> = CANONICAL_REASONING_EFFORT_LEVELS
            .iter()
            .filter(|lvl| map_keys.iter().any(|k| k == *lvl))
            .map(|lvl| (*lvl).to_string())
            .collect();
        if !levels.is_empty() {
            return levels;
        }
    }

    let mut found_set: Vec<String> = Vec::new();
    let mut search_from = 0usize;
    while let Some(rel_start) = tpl[search_from..].find("{%") {
        let tag_start = search_from + rel_start + 2;
        let Some(rel_end) = tpl[tag_start..].find("%}") else {
            break;
        };
        let tag_body = &tpl[tag_start..tag_start + rel_end];
        search_from = tag_start + rel_end + 2;

        if !tag_body.to_ascii_lowercase().contains("effort") {
            continue;
        }
        for &lvl in CANONICAL_REASONING_EFFORT_LEVELS {
            let single = format!("'{lvl}'");
            let double = format!("\"{lvl}\"");
            if (tag_body.contains(&single) || tag_body.contains(&double))
                && !found_set.iter().any(|existing| existing == lvl)
            {
                found_set.push(lvl.to_string());
            }
        }
    }

    // Special case for OpenAI Harmony (`gpt-oss`): template defaults to `"medium"` and accepts
    // `"low"`, `"medium"`, `"high"` via `"Reasoning: " + reasoning_effort`.
    if (tpl.contains("\"Reasoning: \" + reasoning_effort")
        || tpl.contains("'Reasoning: ' + reasoning_effort"))
        && found_set.len() == 1
        && found_set[0] == "medium"
    {
        return vec!["low".to_string(), "medium".to_string(), "high".to_string()];
    }

    CANONICAL_REASONING_EFFORT_LEVELS
        .iter()
        .filter(|lvl| found_set.iter().any(|f| f == *lvl))
        .map(|lvl| (*lvl).to_string())
        .collect()
}

fn is_draft_metadata(model_type: Option<&str>, architecture: Option<&str>) -> bool {
    if let Some(mt) = model_type {
        let lower = mt.to_ascii_lowercase();
        if lower == "draft" {
            return true;
        }
    }
    if let Some(arch) = architecture {
        let lower = arch.to_ascii_lowercase();
        if matches!(
            lower.as_str(),
            "dflash" | "dspark" | "eagle" | "eagle3" | "mtp"
        ) || lower.ends_with("-assistant")
        {
            return true;
        }
    }
    false
}

fn is_auxiliary_metadata(model_type: Option<&str>, architecture: Option<&str>) -> bool {
    if let Some(mt) = model_type {
        let lower = mt.to_ascii_lowercase();
        if lower == "mmproj" || lower == "adapter" || lower == "projector" {
            return true;
        }
    }
    if let Some(arch) = architecture {
        let lower = arch.to_ascii_lowercase();
        if lower == "clip" || lower == "mmproj" || lower == "projector" {
            return true;
        }
    }
    false
}

/// Maps `llama.cpp` `general.file_type` IDs (`LLAMA_FTYPE_*`) to readable names.
pub fn map_llama_file_type(id: u32) -> Option<String> {
    let name = match id {
        0 => "F32",
        1 => "F16",
        2 => "Q4_0",
        3 => "Q4_1",
        7 => "Q8_0",
        8 => "Q5_0",
        9 => "Q5_1",
        10 => "Q2_K",
        11 => "Q3_K_S",
        12 => "Q3_K_M",
        13 => "Q3_K_L",
        14 => "Q4_K_S",
        15 => "Q4_K_M",
        16 => "Q5_K_S",
        17 => "Q5_K_M",
        18 => "Q6_K",
        19 => "IQ2_XXS",
        20 => "IQ2_XS",
        21 => "Q2_K_S",
        22 => "IQ3_XS",
        23 => "IQ3_XXS",
        24 => "IQ1_S",
        25 => "IQ4_NL",
        26 => "IQ3_S",
        27 => "IQ3_M",
        28 => "IQ2_S",
        29 => "IQ2_M",
        30 => "IQ4_XS",
        31 => "IQ1_M",
        32 => "BF16",
        36 => "TQ1_0",
        37 => "TQ2_0",
        38 => "MXFP4_MOE",
        39 => "NVFP4",
        40 => "Q1_0",
        41 => "Q2_0",
        42 => "F8_E4M3",
        1024 => "GUESSED",
        other => return Some(format!("FTYPE_{other}")),
    };
    Some(name.to_string())
}

fn read_scalar_for_capture<R: Read + Seek>(
    reader: &mut R,
    vtype: GgufValueType,
    path: &Path,
) -> Result<Option<ParsedScalar>, GgufError> {
    match vtype {
        GgufValueType::Uint8 => {
            let mut b = [0u8; 1];
            read_exact(reader, &mut b, path)?;
            Ok(Some(ParsedScalar::U64(u64::from(b[0]))))
        }
        GgufValueType::Int8 => {
            let mut b = [0u8; 1];
            read_exact(reader, &mut b, path)?;
            let v = i8::from_le_bytes(b);
            Ok(u64::try_from(v).ok().map(ParsedScalar::U64))
        }
        GgufValueType::Uint16 => {
            let mut b = [0u8; 2];
            read_exact(reader, &mut b, path)?;
            Ok(Some(ParsedScalar::U64(u64::from(u16::from_le_bytes(b)))))
        }
        GgufValueType::Int16 => {
            let mut b = [0u8; 2];
            read_exact(reader, &mut b, path)?;
            let v = i16::from_le_bytes(b);
            Ok(u64::try_from(v).ok().map(ParsedScalar::U64))
        }
        GgufValueType::Uint32 => Ok(Some(ParsedScalar::U64(u64::from(read_u32(reader, path)?)))),
        GgufValueType::Int32 => {
            let mut b = [0u8; 4];
            read_exact(reader, &mut b, path)?;
            let v = i32::from_le_bytes(b);
            Ok(u64::try_from(v).ok().map(ParsedScalar::U64))
        }
        GgufValueType::Uint64 => Ok(Some(ParsedScalar::U64(read_u64(reader, path)?))),
        GgufValueType::Int64 => {
            let mut b = [0u8; 8];
            read_exact(reader, &mut b, path)?;
            let v = i64::from_le_bytes(b);
            Ok(u64::try_from(v).ok().map(ParsedScalar::U64))
        }
        GgufValueType::String => {
            let len = read_u64(reader, path)?;
            if len > MAX_CAPTURED_STRING_LEN {
                skip_bytes(reader, len, path)?;
                Ok(None)
            } else {
                let s = read_string_bytes(reader, len as usize, path)?;
                Ok(Some(ParsedScalar::String(s)))
            }
        }
        GgufValueType::Bool => {
            let mut b = [0u8; 1];
            read_exact(reader, &mut b, path)?;
            Ok(Some(ParsedScalar::Bool(b[0] != 0)))
        }
        GgufValueType::Float32 | GgufValueType::Float64 => {
            if let Some(size) = vtype.fixed_byte_size() {
                skip_bytes(reader, size, path)?;
            }
            Ok(None)
        }
        GgufValueType::Array => {
            let raw_elem = read_u32(reader, path)?;
            let elem_type = GgufValueType::from_u32(raw_elem, path)?;
            let count = read_u64(reader, path)?;
            if count <= MAX_CAPTURED_ARRAY_LEN && elem_type == GgufValueType::Bool {
                let mut vals = Vec::with_capacity(count as usize);
                for _ in 0..count {
                    match read_scalar_for_capture(reader, elem_type, path)? {
                        Some(ParsedScalar::Bool(b)) => vals.push(b),
                        _ => vals.push(false),
                    }
                }
                return Ok(Some(ParsedScalar::BoolArray(vals)));
            }
            if count <= MAX_CAPTURED_ARRAY_LEN
                && matches!(
                    elem_type,
                    GgufValueType::Uint8
                        | GgufValueType::Uint16
                        | GgufValueType::Uint32
                        | GgufValueType::Uint64
                        | GgufValueType::Int8
                        | GgufValueType::Int16
                        | GgufValueType::Int32
                        | GgufValueType::Int64
                )
            {
                let mut vals = Vec::with_capacity(count as usize);
                for _ in 0..count {
                    match read_scalar_for_capture(reader, elem_type, path)? {
                        Some(ParsedScalar::U64(n)) => vals.push(n),
                        _ => vals.push(0),
                    }
                }
                return Ok(Some(ParsedScalar::U64Array(vals)));
            }
            if let Some(elem_size) = elem_type.fixed_byte_size() {
                let total = count
                    .checked_mul(elem_size)
                    .ok_or_else(|| GgufError::Corrupt {
                        path: path.to_path_buf(),
                        reason: "array byte length overflow".to_string(),
                    })?;
                skip_bytes(reader, total, path)?;
            } else {
                for _ in 0..count {
                    skip_value(reader, elem_type, path, 1)?;
                }
            }
            Ok(None)
        }
    }
}

fn skip_value<R: Read + Seek>(
    reader: &mut R,
    vtype: GgufValueType,
    path: &Path,
    depth: usize,
) -> Result<(), GgufError> {
    if let Some(size) = vtype.fixed_byte_size() {
        return skip_bytes(reader, size, path);
    }

    match vtype {
        GgufValueType::String => skip_gguf_string(reader, path),
        GgufValueType::Array => {
            if depth >= MAX_ARRAY_DEPTH {
                return Err(GgufError::Corrupt {
                    path: path.to_path_buf(),
                    reason: format!("array nesting exceeds max depth {MAX_ARRAY_DEPTH}"),
                });
            }
            let raw_elem = read_u32(reader, path)?;
            let elem_type = GgufValueType::from_u32(raw_elem, path)?;
            let count = read_u64(reader, path)?;
            if let Some(elem_size) = elem_type.fixed_byte_size() {
                let total = count
                    .checked_mul(elem_size)
                    .ok_or_else(|| GgufError::Corrupt {
                        path: path.to_path_buf(),
                        reason: "array byte length overflow".to_string(),
                    })?;
                return skip_bytes(reader, total, path);
            }
            for _ in 0..count {
                skip_value(reader, elem_type, path, depth + 1)?;
            }
            Ok(())
        }
        _ => Ok(()),
    }
}

fn read_exact<R: Read>(reader: &mut R, buf: &mut [u8], path: &Path) -> Result<(), GgufError> {
    reader.read_exact(buf).map_err(|source| GgufError::Io {
        path: path.to_path_buf(),
        source,
    })
}

fn read_u32<R: Read>(reader: &mut R, path: &Path) -> Result<u32, GgufError> {
    let mut buf = [0u8; 4];
    read_exact(reader, &mut buf, path)?;
    Ok(u32::from_le_bytes(buf))
}

fn read_u64<R: Read>(reader: &mut R, path: &Path) -> Result<u64, GgufError> {
    let mut buf = [0u8; 8];
    read_exact(reader, &mut buf, path)?;
    Ok(u64::from_le_bytes(buf))
}

fn read_gguf_string_checked<R: Read>(
    reader: &mut R,
    path: &Path,
    max_len: u64,
) -> Result<String, GgufError> {
    let len = read_u64(reader, path)?;
    if len > max_len {
        return Err(GgufError::Corrupt {
            path: path.to_path_buf(),
            reason: format!("string length {len} exceeds limit {max_len}"),
        });
    }
    read_string_bytes(reader, len as usize, path)
}

fn read_string_bytes<R: Read>(
    reader: &mut R,
    len: usize,
    path: &Path,
) -> Result<String, GgufError> {
    let mut buf = vec![0u8; len];
    read_exact(reader, &mut buf, path)?;
    String::from_utf8(buf).map_err(|e| GgufError::Corrupt {
        path: path.to_path_buf(),
        reason: format!("invalid UTF-8 in GGUF string: {e}"),
    })
}

fn skip_gguf_string<R: Read + Seek>(reader: &mut R, path: &Path) -> Result<(), GgufError> {
    let len = read_u64(reader, path)?;
    if len > MAX_SKIPPABLE_STRING_LEN {
        return Err(GgufError::Corrupt {
            path: path.to_path_buf(),
            reason: format!("string length {len} exceeds skippable limit"),
        });
    }
    skip_bytes(reader, len, path)
}

fn skip_bytes<R: Seek>(reader: &mut R, len: u64, path: &Path) -> Result<(), GgufError> {
    let offset = i64::try_from(len).map_err(|_| GgufError::Corrupt {
        path: path.to_path_buf(),
        reason: format!("seek offset {len} exceeds i64::MAX"),
    })?;
    reader
        .seek(SeekFrom::Current(offset))
        .map_err(|source| GgufError::Io {
            path: path.to_path_buf(),
            source,
        })?;
    Ok(())
}

#[cfg(test)]
pub(crate) mod test_helpers {
    use std::io::Write;
    use std::path::Path;

    pub fn write_synthetic_gguf(path: &Path, kvs: &[(&str, SynthKv)], tensors: &[(&str, &[u64])]) {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent).unwrap();
        }
        let mut out = Vec::new();
        out.extend_from_slice(b"GGUF");
        out.extend_from_slice(&3u32.to_le_bytes());
        out.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
        out.extend_from_slice(&(kvs.len() as u64).to_le_bytes());

        for (key, val) in kvs {
            write_str(&mut out, key);
            match val {
                SynthKv::Str(s) => {
                    out.extend_from_slice(&8u32.to_le_bytes());
                    write_str(&mut out, s);
                }
                SynthKv::U32(n) => {
                    out.extend_from_slice(&4u32.to_le_bytes());
                    out.extend_from_slice(&n.to_le_bytes());
                }
                SynthKv::U64(n) => {
                    out.extend_from_slice(&10u32.to_le_bytes());
                    out.extend_from_slice(&n.to_le_bytes());
                }
                SynthKv::Bool(b) => {
                    out.extend_from_slice(&7u32.to_le_bytes());
                    out.push(u8::from(*b));
                }
                SynthKv::U32Array(items) => {
                    out.extend_from_slice(&9u32.to_le_bytes());
                    out.extend_from_slice(&4u32.to_le_bytes());
                    out.extend_from_slice(&(items.len() as u64).to_le_bytes());
                    for item in *items {
                        out.extend_from_slice(&item.to_le_bytes());
                    }
                }
                SynthKv::StrArray(items) => {
                    out.extend_from_slice(&9u32.to_le_bytes());
                    out.extend_from_slice(&8u32.to_le_bytes());
                    out.extend_from_slice(&(items.len() as u64).to_le_bytes());
                    for item in *items {
                        write_str(&mut out, item);
                    }
                }
                SynthKv::F32Array(items) => {
                    out.extend_from_slice(&9u32.to_le_bytes());
                    out.extend_from_slice(&6u32.to_le_bytes());
                    out.extend_from_slice(&(items.len() as u64).to_le_bytes());
                    for item in *items {
                        out.extend_from_slice(&item.to_le_bytes());
                    }
                }
            }
        }

        for (name, dims) in tensors {
            write_str(&mut out, name);
            out.extend_from_slice(&(dims.len() as u32).to_le_bytes());
            for &d in *dims {
                out.extend_from_slice(&d.to_le_bytes());
            }
            out.extend_from_slice(&0u32.to_le_bytes());
            out.extend_from_slice(&0u64.to_le_bytes());
        }

        let mut file = std::fs::File::create(path).unwrap();
        file.write_all(&out).unwrap();
    }

    pub enum SynthKv<'a> {
        Str(&'a str),
        U32(u32),
        U64(u64),
        Bool(bool),
        U32Array(&'a [u32]),
        StrArray(&'a [&'a str]),
        F32Array(&'a [f32]),
    }

    fn write_str(buf: &mut Vec<u8>, s: &str) {
        buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
        buf.extend_from_slice(s.as_bytes());
    }
}

#[cfg(test)]
mod tests {
    use super::test_helpers::{SynthKv, write_synthetic_gguf};
    use super::*;

    fn temp_gguf_path(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join("asmb_gguf_tests");
        std::fs::create_dir_all(&dir).unwrap();
        dir.join(name)
    }

    #[test]
    fn parses_kv_arrays_and_tensor_params() {
        let path = temp_gguf_path("sample_model.gguf");
        write_synthetic_gguf(
            &path,
            &[
                ("qwen3.context_length", SynthKv::U64(131_072)),
                ("general.architecture", SynthKv::Str("qwen3")),
                ("general.type", SynthKv::Str("model")),
                ("general.name", SynthKv::Str("Qwen3-4B")),
                ("general.file_type", SynthKv::U32(15)),
                (
                    "tokenizer.ggml.tokens",
                    SynthKv::StrArray(&["<a>", "<b>", "<c>"]),
                ),
                ("tokenizer.ggml.scores", SynthKv::F32Array(&[0.1, 0.2, 0.3])),
                (
                    "tokenizer.chat_template",
                    SynthKv::Str(
                        "{% if tools %}<tool_call>{% endif %}{% if enable_thinking %}<think>{% endif %}",
                    ),
                ),
            ],
            &[
                ("tok_embd.weight", &[1000, 2048]),
                ("blk.0.attn_q.weight", &[2048, 2048]),
            ],
        );

        let meta = parse_gguf_metadata(&path).unwrap();
        assert_eq!(meta.gguf_version, 3);
        assert_eq!(meta.architecture.as_deref(), Some("qwen3"));
        assert_eq!(meta.context_length, Some(131_072));
        assert_eq!(meta.file_type_name.as_deref(), Some("Q4_K_M"));
        assert_eq!(meta.exact_param_count, 1000 * 2048 + 2048 * 2048);
        assert!(meta.has_chat_template);
        assert!(meta.chat_template_mentions_tools);
        assert!(meta.chat_template_mentions_thinking);
        assert!(!meta.is_auxiliary);
    }

    #[test]
    fn detects_auxiliary_mmproj_and_invalid_magic() {
        let mmproj = temp_gguf_path("mmproj.gguf");
        write_synthetic_gguf(
            &mmproj,
            &[
                ("general.type", SynthKv::Str("mmproj")),
                ("general.architecture", SynthKv::Str("clip")),
            ],
            &[("v.patch_embd.weight", &[16, 16])],
        );
        let meta = parse_gguf_metadata(&mmproj).unwrap();
        assert!(meta.is_auxiliary);

        let bad = temp_gguf_path("not_gguf.gguf");
        std::fs::write(&bad, b"NOPE12345678").unwrap();
        assert!(matches!(
            parse_gguf_metadata(&bad),
            Err(GgufError::InvalidMagic(_))
        ));
    }

    #[test]
    fn parses_kv_geometry_multimodal_mtp_and_draft_metadata() {
        let hybrid = temp_gguf_path("hybrid_mtp.gguf");
        write_synthetic_gguf(
            &hybrid,
            &[
                ("general.architecture", SynthKv::Str("gemma4")),
                ("gemma4.block_count", SynthKv::U32(4)),
                ("gemma4.embedding_length", SynthKv::U32(2048)),
                ("gemma4.attention.head_count", SynthKv::U32(8)),
                (
                    "gemma4.attention.head_count_kv",
                    SynthKv::U32Array(&[2, 0, 2, 4]),
                ),
                ("gemma4.attention.key_length", SynthKv::U32(256)),
                ("gemma4.attention.value_length", SynthKv::U32(256)),
                ("gemma4.full_attention_interval", SynthKv::U32(4)),
                (
                    "tokenizer.chat_template",
                    SynthKv::Str("<start_of_image><start_of_audio><|thought|>"),
                ),
            ],
            &[
                ("blk.0.attn_q.weight", &[2048, 2048]),
                ("mtp.blk.0.fc.weight", &[2048, 2048]),
            ],
        );
        let meta = parse_gguf_metadata(&hybrid).unwrap();
        assert_eq!(meta.attention_head_count_kv, Some(vec![2, 0, 2, 4]));
        assert_eq!(meta.attention_key_length, Some(256));
        assert_eq!(meta.full_attention_interval, Some(4));
        assert!(meta.chat_template_mentions_vision);
        assert!(meta.chat_template_mentions_audio);
        assert!(meta.has_mtp_tensors);
        assert!(!meta.is_draft_model);

        let mmproj_av = temp_gguf_path("mmproj_av.gguf");
        write_synthetic_gguf(
            &mmproj_av,
            &[
                ("general.type", SynthKv::Str("mmproj")),
                ("general.architecture", SynthKv::Str("clip")),
                ("clip.has_vision_encoder", SynthKv::Bool(true)),
                ("clip.has_audio_encoder", SynthKv::Bool(true)),
                ("clip.projector_type", SynthKv::Str("gemma4")),
            ],
            &[],
        );
        let mm_meta = parse_gguf_metadata(&mmproj_av).unwrap();
        assert!(mm_meta.is_auxiliary);
        assert!(mm_meta.has_vision_encoder);
        assert!(mm_meta.has_audio_encoder);
        assert_eq!(mm_meta.projector_type.as_deref(), Some("gemma4"));

        let dflash = temp_gguf_path("dflash_draft.gguf");
        write_synthetic_gguf(
            &dflash,
            &[("general.architecture", SynthKv::Str("dflash"))],
            &[("blk.0.weight", &[64, 64])],
        );
        let df_meta = parse_gguf_metadata(&dflash).unwrap();
        assert!(df_meta.is_draft_model);
        assert!(df_meta.is_auxiliary);

        let gemma_assist = temp_gguf_path("gemma4_assistant.gguf");
        write_synthetic_gguf(
            &gemma_assist,
            &[("general.architecture", SynthKv::Str("gemma4-assistant"))],
            &[("blk.0.weight", &[64, 64])],
        );
        let ga_meta = parse_gguf_metadata(&gemma_assist).unwrap();
        assert!(ga_meta.is_draft_model);
        assert!(ga_meta.is_auxiliary);
    }

    #[test]
    fn inspects_reasoning_effort_across_all_supported_template_families() {
        // 1. K2-Horizon
        let (sup, def, lvls) = inspect_reasoning_effort_template(Some(
            "{%- set effort = reasoning_effort | default('high') -%}{%- if effort == 'high' -%}a{%- elif effort == 'medium' -%}b{%- elif effort == 'low' -%}c{%- endif -%}",
        ));
        assert!(sup);
        assert_eq!(def.as_deref(), Some("high"));
        assert_eq!(lvls, vec!["low", "medium", "high"]);

        // 2. Qwen3.8
        let (sup, def, lvls) = inspect_reasoning_effort_template(Some(
            "{%- set resolved_reasoning_effort = reasoning_effort|default('xhigh') %}{%- if resolved_reasoning_effort == 'high' %}{%- set resolved_reasoning_effort = 'xhigh' %}{%- endif %}{%- if resolved_reasoning_effort not in ('xhigh', 'medium', 'low') %}{{- raise_exception('bad') }}{%- endif %}",
        ));
        assert!(sup);
        assert_eq!(def.as_deref(), Some("xhigh"));
        assert_eq!(lvls, vec!["low", "medium", "high", "xhigh"]);

        // 3. Ternary-Bonsai-2.5 (rejects high)
        let (sup, def, lvls) = inspect_reasoning_effort_template(Some(
            "{%- set resolved_reasoning_effort = reasoning_effort|default('xhigh') %}{%- if resolved_reasoning_effort not in ('xhigh', 'medium', 'low') %}{{- raise_exception('bad') }}{%- endif %}",
        ));
        assert!(sup);
        assert_eq!(def.as_deref(), Some("xhigh"));
        assert_eq!(lvls, vec!["low", "medium", "xhigh"]);

        // 4. Inkling-2-Mini (numeric effort_map)
        let (sup, def, lvls) = inspect_reasoning_effort_template(Some(
            "{%- set effort_map = {\"none\": 0.0, \"minimal\": 0.1, \"low\": 0.2, \"medium\": 0.7, \"high\": 0.9, \"xhigh\": 0.99, \"max\": 0.99} -%}{%- set eff = reasoning_effort if reasoning_effort is defined and reasoning_effort is not none else 0.9 -%}",
        ));
        assert!(sup);
        assert_eq!(def.as_deref(), Some("high"));
        assert_eq!(
            lvls,
            vec!["none", "minimal", "low", "medium", "high", "xhigh", "max"]
        );

        // 5. gpt-oss (Harmony)
        let (sup, def, lvls) = inspect_reasoning_effort_template(Some(
            "{#- \"reasoning_effort\": defaults to \"medium\". -#}{%- if reasoning_effort is not defined %}{%- set reasoning_effort = \"medium\" %}{%- endif %}{{- \"Reasoning: \" + reasoning_effort + \"\\n\\n\" }}",
        ));
        assert!(sup);
        assert_eq!(def.as_deref(), Some("medium"));
        assert_eq!(lvls, vec!["low", "medium", "high"]);

        // 6. Spark-X2.6 (only low & high; rejects medium)
        let (sup, def, lvls) = inspect_reasoning_effort_template(Some(
            "{%- set resolved_reasoning_effort = reasoning_effort|default('high') %}{%- if resolved_reasoning_effort not in ('high', 'low') %}{{- raise_exception('bad') }}{%- endif %}",
        ));
        assert!(sup);
        assert_eq!(def.as_deref(), Some("high"));
        assert_eq!(lvls, vec!["low", "high"]);

        // 7. granite-4.2 (binary low_effort toggle)
        let (sup, def, lvls) = inspect_reasoning_effort_template(Some(
            "{%- set low_effort = low_effort if low_effort is defined else False %}{%- if reasoning_effort is defined and reasoning_effort is not none %}{%- set low_effort = reasoning_effort == \"low\" %}{%- endif %}",
        ));
        assert!(sup);
        assert_eq!(def.as_deref(), Some("normal"));
        assert_eq!(lvls, vec!["low"]);

        // 8. Standard enable_thinking without reasoning_effort
        let (sup, def, lvls) =
            inspect_reasoning_effort_template(Some("{%- if enable_thinking %}<think>{%- endif %}"));
        assert!(!sup);
        assert_eq!(def, None);
        assert!(lvls.is_empty());
    }
}
