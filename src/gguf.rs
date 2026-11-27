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
    /// True if metadata identifies this file as an auxiliary non-LLM artifact (e.g., `mmproj`).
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

#[derive(Debug, Clone)]
enum ParsedScalar {
    String(String),
    U64(u64),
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

    for _ in 0..kv_count {
        let key = read_gguf_string_checked(&mut reader, path, MAX_CAPTURED_STRING_LEN)?;
        let raw_type = read_u32(&mut reader, path)?;
        let vtype = GgufValueType::from_u32(raw_type, path)?;

        if should_capture_key(&key) {
            if let Some(val) = read_scalar_for_capture(&mut reader, vtype, path)? {
                kv_scalars.insert(key, val);
            }
        } else {
            skip_value(&mut reader, vtype, path, 0)?;
        }
    }

    let mut exact_param_count: u64 = 0;
    for _ in 0..tensor_count {
        // Tensor name
        skip_gguf_string(&mut reader, path)?;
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
    ) || key.ends_with(".context_length")
        || key.ends_with(".block_count")
        || key.ends_with(".expert_count")
        || key.ends_with(".expert_used_count")
}

fn build_metadata(
    gguf_version: u32,
    tensor_count: u64,
    kv_count: u64,
    exact_param_count: u64,
    kv: &HashMap<String, ParsedScalar>,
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
    let expert_count = resolve_arch_u64(kv, architecture.as_deref(), "expert_count");
    let expert_used_count = resolve_arch_u64(kv, architecture.as_deref(), "expert_used_count");

    let split_no = get_u64(kv, "split.no").and_then(|v| u32::try_from(v).ok());
    let split_count = get_u64(kv, "split.count").and_then(|v| u32::try_from(v).ok());
    let split_tensors_count = get_u64(kv, "split.tensors.count");

    let chat_template = get_string(kv, "tokenizer.chat_template");
    let has_chat_template = chat_template.is_some();
    let (chat_template_mentions_tools, chat_template_mentions_thinking) =
        inspect_chat_template(chat_template.as_deref());

    let is_auxiliary = is_auxiliary_metadata(model_type.as_deref(), architecture.as_deref());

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
        expert_count,
        expert_used_count,
        split_no,
        split_count,
        split_tensors_count,
        has_chat_template,
        chat_template_mentions_tools,
        chat_template_mentions_thinking,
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

fn inspect_chat_template(template: Option<&str>) -> (bool, bool) {
    let Some(tpl) = template else {
        return (false, false);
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
    (mentions_tools, mentions_thinking)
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
        GgufValueType::Bool | GgufValueType::Float32 | GgufValueType::Float64 => {
            if let Some(size) = vtype.fixed_byte_size() {
                skip_bytes(reader, size, path)?;
            }
            Ok(None)
        }
        GgufValueType::Array => {
            skip_value(reader, GgufValueType::Array, path, 0)?;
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
        let dir = std::env::temp_dir().join("lsmb_gguf_tests");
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
}
