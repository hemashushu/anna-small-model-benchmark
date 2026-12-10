//! GGUF model discovery across repository layouts and two-tier deduplication.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs::{self, File};
use std::io::{BufReader, Read};
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use thiserror::Error;
use walkdir::WalkDir;

use crate::config::{
    AppConfig, ConfigError, ExcludedModelsConfig, ModelSourceConfig, RepoLayout, expand_tilde,
};
use crate::gguf::{GgufMetadata, parse_gguf_metadata};

/// Errors occurring during model inventory generation or persistence.
#[derive(Debug, Error)]
pub enum DiscoveryError {
    /// Failed to write the inventory ASON file.
    #[error("failed to write inventory to {path}: {source}")]
    WriteIo {
        /// Destination file path.
        path: PathBuf,
        /// Underlying I/O error.
        #[source]
        source: std::io::Error,
    },

    /// Failed to read the inventory ASON file.
    #[error("failed to read inventory from {path}: {source}")]
    ReadIo {
        /// Source file path.
        path: PathBuf,
        /// Underlying I/O error.
        #[source]
        source: std::io::Error,
    },

    /// Failed to serialize or deserialize inventory ASON.
    #[error("ASON inventory serialization error: {0}")]
    Ason(#[from] ason::AsonError),

    /// I/O error while computing SHA-256 over duplicate-size candidates.
    #[error("failed to hash model file {path}: {source}")]
    HashIo {
        /// File path being hashed.
        path: PathBuf,
        /// Underlying I/O error.
        #[source]
        source: std::io::Error,
    },

    /// Failed to load excluded models configuration.
    #[error(transparent)]
    ExcludedConfig(#[from] ConfigError),
}

/// Complete inventory produced by scanning all configured model sources.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ModelInventory {
    /// UNIX epoch seconds when the inventory was generated.
    pub generated_at_unix_secs: u64,
    /// Summary for each configured repository source.
    pub sources_scanned: Vec<SourceScanSummary>,
    /// Deduplicated GGUF model candidates ready (or flagged incomplete) for benchmarking.
    pub models: Vec<DiscoveredModel>,
    /// Exact byte-identical or symlink-identical duplicates that were collapsed.
    pub exact_duplicates: Vec<ExactDuplicateRecord>,
    /// Distinct publisher builds sharing the same `(normalized_model_name, quantization)`.
    pub same_quant_overlaps: Vec<SameQuantOverlap>,
    /// Non-LLM auxiliary GGUF files (e.g., `mmproj`, `mtp-*`) excluded from candidates.
    pub excluded_auxiliary_files: Vec<AuxiliaryFile>,
    /// Files that matched `*.gguf` but could not be parsed cleanly.
    pub unreadable_files: Vec<UnreadableFile>,
}

/// Per-source scan statistics.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct SourceScanSummary {
    /// Configured source name.
    pub name: String,
    /// Resolved filesystem path.
    pub resolved_path: PathBuf,
    /// Configured layout.
    pub layout: RepoLayout,
    /// Whether the directory existed during scanning.
    pub exists: bool,
    /// Total `.gguf` files encountered under this source.
    pub total_gguf_files: usize,
}

/// Detected multimodal, speculative decoding, reasoning, and tool-use capabilities of a model.
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq, Eq)]
pub struct ModelCapabilities {
    /// Whether the model supports vision input (via associated `mmproj` or embedded metadata).
    pub has_vision: bool,
    /// Whether the model supports audio input (via associated `mmproj` or embedded metadata).
    pub has_audio: bool,
    /// Any additional detected non-text modality labels.
    pub other_modalities: Vec<String>,
    /// Whether multimodal projector (`mmproj`) GGUF file(s) exist in the same repository.
    pub has_mmproj_files: bool,
    /// Whether the main model natively includes Multi-Token Prediction (MTP) weights/layers.
    pub supports_native_mtp: bool,
    /// Whether compatible speculative draft GGUF model(s) were found in the same repository.
    pub has_draft_model: bool,
    /// Whether reasoning/thinking tags or architecture support were detected.
    pub supports_reasoning: bool,
    /// Whether the chat template accepts a `reasoning_effort` parameter.
    #[serde(default)]
    pub supports_reasoning_effort: bool,
    /// Built-in default `reasoning_effort` level detected from the chat template.
    #[serde(default)]
    pub default_reasoning_effort: Option<String>,
    /// Supported `reasoning_effort` levels detected from the chat template.
    #[serde(default)]
    pub reasoning_effort_levels: Vec<String>,
    /// Whether the chat template indicates tool/function calling support.
    pub supports_tool_calling: bool,
}

/// Associated multimodal projector file metadata parsed from its GGUF header.
#[derive(Debug, Clone)]
struct MmprojInfo {
    logical_path: PathBuf,
    canonical_path: PathBuf,
    has_vision_encoder: bool,
    has_audio_encoder: bool,
    projector_type: Option<String>,
}

/// A discovered, deduplicated GGUF model (single-file or multi-part split).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct DiscoveredModel {
    /// Unique identifier (`<publisher>/<model_stem>`).
    pub id: String,
    /// Source name from `config.ason` where the kept copy lives.
    pub source_name: String,
    /// Source repository layout.
    pub source_layout: RepoLayout,
    /// Publisher / organization directory name.
    pub publisher: String,
    /// Repository / model folder name.
    pub repo: String,
    /// Filename stem without `.gguf` or split shard suffix.
    pub model_stem: String,
    /// Normalized lowercase model family/name used to detect cross-publisher overlaps.
    pub normalized_model_name: String,
    /// Extracted quantization label (e.g., `"Q4_K_M"`, `"UD-IQ2_S"`).
    pub quantization: String,
    /// Normalized uppercase quantization key for overlap matching.
    pub normalized_quant: String,
    /// Primary GGUF path (part 1 for split models) as discovered under the source root.
    pub primary_path: PathBuf,
    /// Canonical path(s) resolved through symlinks, ordered by shard index.
    pub canonical_paths: Vec<PathBuf>,
    /// All shard paths as discovered, ordered by shard index.
    pub part_paths: Vec<PathBuf>,
    /// Total file size across all shards in bytes.
    pub total_size_bytes: u64,
    /// Total parameter elements summed across all shards.
    pub exact_param_count: u64,
    /// Whether all expected split shards are present (`true` for single-file models).
    pub split_complete: bool,
    /// Whether the candidate is complete and ready for benchmarking.
    pub ready_for_benchmark: bool,
    /// Associated multimodal projector (`mmproj`) files found in the same repository.
    pub associated_mmproj: Vec<PathBuf>,
    /// Associated speculative decoding draft model files (`dflash`, `dspark`, `eagle`, `mtp`) found in the same repository.
    pub associated_draft_models: Vec<PathBuf>,
    /// Detected model capabilities (vision, audio, MTP, reasoning, tool calling).
    pub capabilities: ModelCapabilities,
    /// Parsed GGUF metadata from the primary shard.
    pub metadata: GgufMetadata,
}

/// Record of an exact duplicate candidate collapsed into a canonical entry.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ExactDuplicateRecord {
    /// Model ID of the kept entry.
    pub kept_id: String,
    /// Primary path of the kept entry.
    pub kept_path: PathBuf,
    /// Source name of the collapsed duplicate.
    pub duplicate_source: String,
    /// Primary path of the collapsed duplicate.
    pub duplicate_path: PathBuf,
    /// Reason the duplicate was collapsed (e.g., `"identical_canonical_path"` or `"identical_sha256"`).
    pub reason: String,
    /// Hex-encoded SHA-256 digest when hash verification was performed.
    pub sha256: Option<String>,
}

/// Group of distinct candidates (typically from different publishers) sharing model + quant.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct SameQuantOverlap {
    /// Normalized model name shared across candidates.
    pub normalized_model_name: String,
    /// Normalized quantization label shared across candidates.
    pub normalized_quant: String,
    /// IDs of all kept candidates in this overlap group.
    pub candidate_ids: Vec<String>,
}

/// Auxiliary non-LLM GGUF file excluded from benchmarking.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct AuxiliaryFile {
    /// Source name.
    pub source_name: String,
    /// Repository key (`<publisher>/<repo>`).
    pub repo_key: String,
    /// Path to the excluded file.
    pub path: PathBuf,
    /// Reason for exclusion.
    pub reason: String,
}

/// A `.gguf` file that could not be parsed.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct UnreadableFile {
    /// Source name.
    pub source_name: String,
    /// Path to the unreadable file.
    pub path: PathBuf,
    /// Error message describing why parsing or stat failed.
    pub error: String,
}

#[derive(Debug, Clone)]
struct RawShard {
    source_order: usize,
    source_name: String,
    source_layout: RepoLayout,
    publisher: String,
    repo: String,
    logical_path: PathBuf,
    canonical_path: PathBuf,
    size_bytes: u64,
    model_stem: String,
    split_index: u32,
    split_total: u32,
    metadata: GgufMetadata,
}

/// Scans all configured model sources, groups split shards, filters auxiliary and excluded
/// models (loading `config.paths.excluded_models_file` if present), and deduplicates candidates.
pub fn discover_models(config: &AppConfig) -> Result<ModelInventory, DiscoveryError> {
    let excluded_cfg =
        ExcludedModelsConfig::load_optional(Path::new(&config.paths.excluded_models_file))?;
    discover_models_with_exclusions(config, &excluded_cfg.id_set())
}

/// Scans all configured model sources, silently dropping any candidate whose ID appears in
/// `excluded_ids` before deduplication and overlap detection.
pub fn discover_models_with_exclusions(
    config: &AppConfig,
    excluded_ids: &HashSet<String>,
) -> Result<ModelInventory, DiscoveryError> {
    let mut sources_scanned = Vec::new();
    let mut all_shards = Vec::new();
    let mut excluded_auxiliary_files = Vec::new();
    let mut unreadable_files = Vec::new();
    let mut mmproj_by_repo: HashMap<(String, String, String), Vec<MmprojInfo>> = HashMap::new();
    let mut draft_by_repo: HashMap<(String, String, String), Vec<(PathBuf, PathBuf)>> =
        HashMap::new();

    for (source_order, source_cfg) in config.model_sources.iter().enumerate() {
        let resolved_root = expand_tilde(&source_cfg.path);
        let mut collector = ScanCollector {
            source_order,
            source_cfg,
            resolved_root: &resolved_root,
            shards: &mut all_shards,
            auxiliary: &mut excluded_auxiliary_files,
            unreadable: &mut unreadable_files,
            mmproj_by_repo: &mut mmproj_by_repo,
            draft_by_repo: &mut draft_by_repo,
        };
        let summary = scan_source(&mut collector);
        sources_scanned.push(summary);
    }

    let mut grouped = group_shards_into_models(all_shards, &mmproj_by_repo, &draft_by_repo);
    if !excluded_ids.is_empty() {
        grouped.retain(|cand| !excluded_ids.contains(&cand.model.id));
    }
    let (deduped_models, exact_duplicates) = deduplicate_exact(grouped)?;
    let same_quant_overlaps = detect_same_quant_overlaps(&deduped_models);

    let generated_at_unix_secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);

    Ok(ModelInventory {
        generated_at_unix_secs,
        sources_scanned,
        models: deduped_models,
        exact_duplicates,
        same_quant_overlaps,
        excluded_auxiliary_files,
        unreadable_files,
    })
}

/// Writes `inventory` as formatted ASON to `output_path`, creating parent dirs if needed.
pub fn write_inventory_ason(
    inventory: &ModelInventory,
    output_path: &Path,
) -> Result<(), DiscoveryError> {
    if let Some(parent) = output_path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent).map_err(|source| DiscoveryError::WriteIo {
            path: output_path.to_path_buf(),
            source,
        })?;
    }
    let ason_text = ason::ser_to_string(inventory)?;
    fs::write(output_path, ason_text).map_err(|source| DiscoveryError::WriteIo {
        path: output_path.to_path_buf(),
        source,
    })
}

/// Reads and deserializes a `ModelInventory` from an ASON file at `path`.
pub fn read_inventory_ason(path: &Path) -> Result<ModelInventory, DiscoveryError> {
    let content = fs::read_to_string(path).map_err(|source| DiscoveryError::ReadIo {
        path: path.to_path_buf(),
        source,
    })?;
    Ok(ason::de_from_str(&content)?)
}

type RepoLookupKey = (String, String, String);
type MmprojInfoMap = HashMap<RepoLookupKey, Vec<MmprojInfo>>;
type DraftPathMap = HashMap<RepoLookupKey, Vec<(PathBuf, PathBuf)>>;

struct ScanCollector<'a> {
    source_order: usize,
    source_cfg: &'a ModelSourceConfig,
    resolved_root: &'a Path,
    shards: &'a mut Vec<RawShard>,
    auxiliary: &'a mut Vec<AuxiliaryFile>,
    unreadable: &'a mut Vec<UnreadableFile>,
    mmproj_by_repo: &'a mut MmprojInfoMap,
    draft_by_repo: &'a mut DraftPathMap,
}

fn scan_source(collector: &mut ScanCollector<'_>) -> SourceScanSummary {
    let exists = collector.resolved_root.is_dir();
    let mut total_gguf_files = 0usize;

    if !exists {
        return SourceScanSummary {
            name: collector.source_cfg.name.clone(),
            resolved_path: collector.resolved_root.to_path_buf(),
            layout: collector.source_cfg.layout,
            exists: false,
            total_gguf_files: 0,
        };
    }

    let walker = WalkDir::new(collector.resolved_root)
        .follow_links(false)
        .sort_by_file_name();

    for entry in walker.into_iter().filter_map(Result::ok) {
        if !is_gguf_file(&entry) {
            continue;
        }
        let path = entry.path().to_path_buf();
        let Some((publisher, repo)) =
            extract_repo_coords(collector.source_cfg.layout, collector.resolved_root, &path)
        else {
            continue;
        };

        total_gguf_files += 1;
        process_gguf_entry(collector, path, publisher, repo);
    }

    SourceScanSummary {
        name: collector.source_cfg.name.clone(),
        resolved_path: collector.resolved_root.to_path_buf(),
        layout: collector.source_cfg.layout,
        exists: true,
        total_gguf_files,
    }
}

fn is_gguf_file(entry: &walkdir::DirEntry) -> bool {
    let ft = entry.file_type();
    if !ft.is_file() && !ft.is_symlink() {
        return false;
    }
    entry
        .path()
        .extension()
        .and_then(|ext| ext.to_str())
        .is_some_and(|ext| ext.eq_ignore_ascii_case("gguf"))
}

fn process_gguf_entry(
    collector: &mut ScanCollector<'_>,
    path: PathBuf,
    publisher: String,
    repo: String,
) {
    let filename = path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or_default();

    let canonical_path = match fs::canonicalize(&path) {
        Ok(p) => p,
        Err(e) => {
            collector.unreadable.push(UnreadableFile {
                source_name: collector.source_cfg.name.clone(),
                path,
                error: format!("failed to canonicalize path: {e}"),
            });
            return;
        }
    };

    let size_bytes = match fs::metadata(&canonical_path) {
        Ok(m) => m.len(),
        Err(e) => {
            collector.unreadable.push(UnreadableFile {
                source_name: collector.source_cfg.name.clone(),
                path,
                error: format!("failed to read file metadata: {e}"),
            });
            return;
        }
    };

    if let Some((aux_reason, is_draft)) = filename_auxiliary_reason(filename) {
        let repo_key_tuple = (
            collector.source_cfg.name.clone(),
            publisher.clone(),
            repo.clone(),
        );
        if filename.to_ascii_lowercase().contains("mmproj") {
            let mm_meta = parse_gguf_metadata(&canonical_path).ok();
            let (has_vision_encoder, has_audio_encoder, projector_type) = match mm_meta {
                Some(m) => (m.has_vision_encoder, m.has_audio_encoder, m.projector_type),
                None => (true, false, None),
            };
            collector
                .mmproj_by_repo
                .entry(repo_key_tuple)
                .or_default()
                .push(MmprojInfo {
                    logical_path: path.clone(),
                    canonical_path: canonical_path.clone(),
                    has_vision_encoder,
                    has_audio_encoder,
                    projector_type,
                });
        } else if is_draft {
            collector
                .draft_by_repo
                .entry(repo_key_tuple)
                .or_default()
                .push((path.clone(), canonical_path.clone()));
        }
        collector.auxiliary.push(AuxiliaryFile {
            source_name: collector.source_cfg.name.clone(),
            repo_key: format!("{publisher}/{repo}"),
            path,
            reason: aux_reason,
        });
        return;
    }

    let metadata = match parse_gguf_metadata(&canonical_path) {
        Ok(m) => m,
        Err(e) => {
            collector.unreadable.push(UnreadableFile {
                source_name: collector.source_cfg.name.clone(),
                path,
                error: e.to_string(),
            });
            return;
        }
    };

    if metadata.is_auxiliary {
        if metadata.is_draft_model {
            collector
                .draft_by_repo
                .entry((
                    collector.source_cfg.name.clone(),
                    publisher.clone(),
                    repo.clone(),
                ))
                .or_default()
                .push((path.clone(), canonical_path.clone()));
        } else if metadata.model_type.as_deref() == Some("mmproj") {
            collector
                .mmproj_by_repo
                .entry((
                    collector.source_cfg.name.clone(),
                    publisher.clone(),
                    repo.clone(),
                ))
                .or_default()
                .push(MmprojInfo {
                    logical_path: path.clone(),
                    canonical_path: canonical_path.clone(),
                    has_vision_encoder: metadata.has_vision_encoder,
                    has_audio_encoder: metadata.has_audio_encoder,
                    projector_type: metadata.projector_type.clone(),
                });
        }
        collector.auxiliary.push(AuxiliaryFile {
            source_name: collector.source_cfg.name.clone(),
            repo_key: format!("{publisher}/{repo}"),
            path,
            reason: if metadata.is_draft_model {
                "gguf_metadata_draft_model".to_string()
            } else {
                "gguf_metadata_auxiliary".to_string()
            },
        });
        return;
    }

    let (model_stem, split_index, split_total) = resolve_split_info(filename, &metadata);

    collector.shards.push(RawShard {
        source_order: collector.source_order,
        source_name: collector.source_cfg.name.clone(),
        source_layout: collector.source_cfg.layout,
        publisher,
        repo,
        logical_path: path,
        canonical_path,
        size_bytes,
        model_stem,
        split_index,
        split_total,
        metadata,
    });
}

fn extract_repo_coords(
    layout: RepoLayout,
    root: &Path,
    file_path: &Path,
) -> Option<(String, String)> {
    let rel = file_path.strip_prefix(root).ok()?;
    let components: Vec<&str> = rel
        .components()
        .filter_map(|c| c.as_os_str().to_str())
        .collect();

    match layout {
        RepoLayout::TwoLevel => {
            if components.len() < 3 {
                return None;
            }
            if components.iter().any(|c| c.starts_with('.')) {
                return None;
            }
            Some((components[0].to_string(), components[1].to_string()))
        }
        RepoLayout::HuggingFaceHub => {
            if components.len() < 4 {
                return None;
            }
            let repo_dir = components[0];
            if !repo_dir.starts_with("models--") || components[1] != "snapshots" {
                return None;
            }
            let rest = repo_dir.strip_prefix("models--")?;
            let (publisher, repo) = rest.split_once("--")?;
            if publisher.is_empty() || repo.is_empty() {
                return None;
            }
            Some((publisher.to_string(), repo.to_string()))
        }
    }
}

fn filename_auxiliary_reason(filename: &str) -> Option<(String, bool)> {
    let lower = filename.to_ascii_lowercase();
    if lower.contains("mmproj") {
        return Some(("filename_mmproj".to_string(), false));
    }
    if lower.starts_with("mtp-") || lower.contains("-mtp-") {
        return Some(("filename_mtp_draft".to_string(), true));
    }
    if lower.starts_with("dflash-")
        || lower.contains("-dflash-")
        || lower.starts_with("dspark-")
        || lower.contains("-dspark-")
        || lower.starts_with("eagle-")
        || lower.contains("-eagle-")
        || lower.contains("-draft.")
        || lower.contains("-draft-")
    {
        return Some(("filename_speculative_draft".to_string(), true));
    }
    None
}

fn resolve_split_info(filename: &str, metadata: &GgufMetadata) -> (String, u32, u32) {
    if let Some((stem, idx, total)) = parse_split_suffix(filename) {
        return (stem, idx, total);
    }
    let stem = filename
        .strip_suffix(".gguf")
        .or_else(|| filename.strip_suffix(".GGUF"))
        .unwrap_or(filename)
        .to_string();
    if let (Some(no), Some(count)) = (metadata.split_no, metadata.split_count)
        && count > 1
    {
        return (stem, no + 1, count);
    }
    (stem, 1, 1)
}

/// Parses a split shard suffix of the form `<stem>-00001-of-00004.gguf`.
fn parse_split_suffix(filename: &str) -> Option<(String, u32, u32)> {
    let lower = filename.to_ascii_lowercase();
    if !lower.ends_with(".gguf") {
        return None;
    }
    let without_ext = &filename[..filename.len() - 5];
    if without_ext.len() <= 15 {
        return None;
    }
    let suffix_start = without_ext.len() - 15;
    let suffix = &without_ext[suffix_start..];
    let bytes = suffix.as_bytes();
    if bytes[0] != b'-'
        || !bytes[1..6].iter().all(u8::is_ascii_digit)
        || &bytes[6..10] != b"-of-"
        || !bytes[10..15].iter().all(u8::is_ascii_digit)
    {
        return None;
    }
    let idx: u32 = suffix[1..6].parse().ok()?;
    let total: u32 = suffix[10..15].parse().ok()?;
    if total <= 1 || idx == 0 || idx > total {
        return None;
    }
    let stem = without_ext[..suffix_start].to_string();
    Some((stem, idx, total))
}

#[derive(Debug, Clone)]
struct CandidateWithOrder {
    source_order: usize,
    model: DiscoveredModel,
}

fn group_shards_into_models(
    shards: Vec<RawShard>,
    mmproj_by_repo: &MmprojInfoMap,
    draft_by_repo: &DraftPathMap,
) -> Vec<CandidateWithOrder> {
    type GroupKey = (usize, String, String, PathBuf, String);
    let mut groups: BTreeMap<GroupKey, Vec<RawShard>> = BTreeMap::new();

    for shard in shards {
        let parent_dir = shard
            .logical_path
            .parent()
            .map(Path::to_path_buf)
            .unwrap_or_default();
        let key = (
            shard.source_order,
            shard.publisher.clone(),
            shard.repo.clone(),
            parent_dir,
            shard.model_stem.clone(),
        );
        groups.entry(key).or_default().push(shard);
    }

    let mut result = Vec::new();
    for (_key, mut parts) in groups {
        parts.sort_by(|a, b| {
            a.split_index
                .cmp(&b.split_index)
                .then_with(|| a.logical_path.cmp(&b.logical_path))
        });

        let Some(first) = parts.first().cloned() else {
            continue;
        };

        let expected_parts = first.split_total as usize;
        let unique_indices: BTreeMap<u32, RawShard> =
            parts.into_iter().map(|p| (p.split_index, p)).collect();
        let ordered_parts: Vec<RawShard> = unique_indices.into_values().collect();
        let split_complete = ordered_parts.len() == expected_parts
            && (1..=first.split_total).enumerate().all(|(i, expected)| {
                ordered_parts
                    .get(i)
                    .is_some_and(|p| p.split_index == expected)
            });

        let total_size_bytes: u64 = ordered_parts.iter().map(|p| p.size_bytes).sum();
        let exact_param_count: u64 = ordered_parts
            .iter()
            .map(|p| p.metadata.exact_param_count)
            .sum();
        let part_paths: Vec<PathBuf> = ordered_parts
            .iter()
            .map(|p| p.logical_path.clone())
            .collect();
        let canonical_paths: Vec<PathBuf> = ordered_parts
            .iter()
            .map(|p| p.canonical_path.clone())
            .collect();

        let (quantization, normalized_model_name) =
            extract_quant_and_normalized_name(&first.model_stem, &first.metadata);
        let normalized_quant = quantization.to_ascii_uppercase();

        let repo_lookup_key = (
            first.source_name.clone(),
            first.publisher.clone(),
            first.repo.clone(),
        );
        let raw_mmproj = mmproj_by_repo
            .get(&repo_lookup_key)
            .cloned()
            .unwrap_or_default();
        let mut seen_mmproj_keys = HashSet::new();
        let mut deduped_mmproj_infos = Vec::new();
        for info in raw_mmproj {
            let fname_key = info
                .logical_path
                .file_name()
                .map(|n| n.to_string_lossy().into_owned())
                .unwrap_or_else(|| info.canonical_path.to_string_lossy().into_owned());
            if seen_mmproj_keys.insert((info.canonical_path.clone(), fname_key)) {
                deduped_mmproj_infos.push(info);
            }
        }
        deduped_mmproj_infos.sort_by(|a, b| a.logical_path.cmp(&b.logical_path));
        let associated_mmproj: Vec<PathBuf> = deduped_mmproj_infos
            .iter()
            .map(|i| i.logical_path.clone())
            .collect();

        let raw_drafts = draft_by_repo
            .get(&repo_lookup_key)
            .cloned()
            .unwrap_or_default();
        let mut seen_draft_canon = HashSet::new();
        let mut associated_draft_models = Vec::new();
        for (logical, canon) in raw_drafts {
            if seen_draft_canon.insert(canon) {
                associated_draft_models.push(logical);
            }
        }
        associated_draft_models.sort();

        let capabilities = derive_capabilities(
            &first.model_stem,
            &first.metadata,
            &deduped_mmproj_infos,
            &associated_draft_models,
        );

        let id = format!("{}/{}", first.publisher, first.model_stem);

        result.push(CandidateWithOrder {
            source_order: first.source_order,
            model: DiscoveredModel {
                id,
                source_name: first.source_name,
                source_layout: first.source_layout,
                publisher: first.publisher,
                repo: first.repo,
                model_stem: first.model_stem,
                normalized_model_name,
                quantization,
                normalized_quant,
                primary_path: first.logical_path,
                canonical_paths,
                part_paths,
                total_size_bytes,
                exact_param_count,
                split_complete,
                ready_for_benchmark: split_complete,
                associated_mmproj,
                associated_draft_models,
                capabilities,
                metadata: first.metadata,
            },
        });
    }

    result
}

fn derive_capabilities(
    model_stem: &str,
    metadata: &GgufMetadata,
    mmproj_infos: &[MmprojInfo],
    associated_draft_models: &[PathBuf],
) -> ModelCapabilities {
    let mmproj_vision = mmproj_infos
        .iter()
        .any(|m| m.has_vision_encoder || !m.has_audio_encoder);
    let mmproj_audio = mmproj_infos.iter().any(|m| m.has_audio_encoder);

    let has_vision =
        metadata.has_vision_encoder || metadata.chat_template_mentions_vision || mmproj_vision;
    let has_audio =
        metadata.has_audio_encoder || metadata.chat_template_mentions_audio || mmproj_audio;

    let mut other_modalities = Vec::new();
    for info in mmproj_infos {
        if let Some(pt) = &info.projector_type {
            let low = pt.to_ascii_lowercase();
            if !low.is_empty()
                && !low.contains("vision")
                && !low.contains("audio")
                && !other_modalities.contains(pt)
            {
                // Record non-standard projector info only if neither vision nor audio flagged.
                if !info.has_vision_encoder && !info.has_audio_encoder {
                    other_modalities.push(pt.clone());
                }
            }
        }
    }

    let supports_native_mtp =
        metadata.has_mtp_tensors || model_stem.to_ascii_lowercase().contains("-mtp");
    let supports_reasoning = metadata.chat_template_mentions_thinking
        || metadata.chat_template_supports_reasoning_effort
        || metadata.architecture.as_deref() == Some("gpt-oss");

    ModelCapabilities {
        has_vision,
        has_audio,
        other_modalities,
        has_mmproj_files: !mmproj_infos.is_empty(),
        supports_native_mtp,
        has_draft_model: !associated_draft_models.is_empty(),
        supports_reasoning,
        supports_reasoning_effort: metadata.chat_template_supports_reasoning_effort,
        default_reasoning_effort: metadata.chat_template_default_reasoning_effort.clone(),
        reasoning_effort_levels: metadata.chat_template_reasoning_effort_levels.clone(),
        supports_tool_calling: metadata.chat_template_mentions_tools,
    }
}

fn deduplicate_exact(
    mut candidates: Vec<CandidateWithOrder>,
) -> Result<(Vec<DiscoveredModel>, Vec<ExactDuplicateRecord>), DiscoveryError> {
    candidates.sort_by(|a, b| {
        a.source_order
            .cmp(&b.source_order)
            .then_with(|| a.model.id.cmp(&b.model.id))
            .then_with(|| a.model.primary_path.cmp(&b.model.primary_path))
    });

    let mut exact_duplicates = Vec::new();

    // Pass 1: Collapse identical canonical paths (e.g., duplicate HF snapshots pointing to same blobs).
    let mut by_canonical: HashMap<Vec<PathBuf>, usize> = HashMap::new();
    let mut after_canonical: Vec<CandidateWithOrder> = Vec::new();
    for cand in candidates {
        if let Some(&kept_idx) = by_canonical.get(&cand.model.canonical_paths) {
            let kept = &after_canonical[kept_idx].model;
            exact_duplicates.push(ExactDuplicateRecord {
                kept_id: kept.id.clone(),
                kept_path: kept.primary_path.clone(),
                duplicate_source: cand.model.source_name,
                duplicate_path: cand.model.primary_path,
                reason: "identical_canonical_path".to_string(),
                sha256: None,
            });
        } else {
            let idx = after_canonical.len();
            by_canonical.insert(cand.model.canonical_paths.clone(), idx);
            after_canonical.push(cand);
        }
    }

    // Pass 2: For any size + part-count collision bucket, hash bytes and collapse identical SHA-256.
    let mut size_buckets: HashMap<(u64, usize), Vec<usize>> = HashMap::new();
    for (idx, cand) in after_canonical.iter().enumerate() {
        size_buckets
            .entry((
                cand.model.total_size_bytes,
                cand.model.canonical_paths.len(),
            ))
            .or_default()
            .push(idx);
    }

    let mut hashes: HashMap<usize, String> = HashMap::new();
    for indices in size_buckets.values() {
        if indices.len() <= 1 {
            continue;
        }
        for &idx in indices {
            let digest = hash_paths(&after_canonical[idx].model.canonical_paths)?;
            hashes.insert(idx, digest);
        }
    }

    let mut seen_hashes: HashMap<String, usize> = HashMap::new();
    let mut final_models: Vec<DiscoveredModel> = Vec::new();

    for (idx, cand) in after_canonical.into_iter().enumerate() {
        if let Some(digest) = hashes.get(&idx) {
            if let Some(&kept_idx) = seen_hashes.get(digest) {
                let kept = &final_models[kept_idx];
                exact_duplicates.push(ExactDuplicateRecord {
                    kept_id: kept.id.clone(),
                    kept_path: kept.primary_path.clone(),
                    duplicate_source: cand.model.source_name,
                    duplicate_path: cand.model.primary_path,
                    reason: "identical_sha256".to_string(),
                    sha256: Some(digest.clone()),
                });
                continue;
            }
            seen_hashes.insert(digest.clone(), final_models.len());
        }
        final_models.push(cand.model);
    }

    // Ensure final IDs are unique even if two different sources had same publisher + stem.
    ensure_unique_ids(&mut final_models);
    final_models.sort_by(|a, b| a.id.cmp(&b.id));

    Ok((final_models, exact_duplicates))
}

fn clean_repo_stem(repo: &str) -> &str {
    let trimmed = repo.trim();
    trimmed
        .strip_suffix("-GGUF")
        .or_else(|| trimmed.strip_suffix("-gguf"))
        .unwrap_or(trimmed)
}

fn ensure_unique_ids(models: &mut [DiscoveredModel]) {
    // Pass 1: Disambiguate colliding IDs using repository name when two repos differ
    // (e.g., `unsloth/Qwen3.5-4B-GGUF` vs `unsloth/Qwen3.5-4B-MTP-GGUF`).
    let mut groups: HashMap<String, Vec<usize>> = HashMap::new();
    for (idx, m) in models.iter().enumerate() {
        groups.entry(m.id.clone()).or_default().push(idx);
    }
    for indices in groups.into_values() {
        if indices.len() <= 1 {
            continue;
        }
        let distinct_repos: HashSet<&str> = indices
            .iter()
            .map(|&i| clean_repo_stem(&models[i].repo))
            .collect();
        if distinct_repos.len() > 1 {
            for &i in &indices {
                let m = &mut models[i];
                let repo_clean = clean_repo_stem(&m.repo);
                let stem_low = m.model_stem.to_ascii_lowercase();
                let repo_low = repo_clean.to_ascii_lowercase();
                let matches_prefix = stem_low == repo_low
                    || stem_low.starts_with(&format!("{repo_low}-"))
                    || stem_low.starts_with(&format!("{repo_low}_"));
                if !matches_prefix {
                    if !m.quantization.is_empty()
                        && stem_low.ends_with(&format!("-{}", m.quantization.to_ascii_lowercase()))
                    {
                        m.id = format!("{}/{}-{}", m.publisher, repo_clean, m.quantization);
                    } else {
                        m.id = format!("{}/{}__{}", m.publisher, repo_clean, m.model_stem);
                    }
                }
            }
        }
    }

    // Pass 2: Prepend source_name if distinct sources still produce identical IDs.
    let mut counts: HashMap<String, usize> = HashMap::new();
    for m in models.iter() {
        *counts.entry(m.id.clone()).or_default() += 1;
    }
    for m in models.iter_mut() {
        if counts.get(&m.id).copied().unwrap_or(0) > 1 {
            m.id = format!("{}:{}", m.source_name, m.id);
        }
    }

    // Pass 3: Guarantee strict uniqueness even if source + repo + stem collide.
    let mut seen: HashMap<String, usize> = HashMap::new();
    for m in models.iter_mut() {
        let base_id = m.id.clone();
        let entry = seen.entry(base_id.clone()).or_insert(0);
        *entry += 1;
        if *entry > 1 {
            m.id = format!("{base_id}-{}", *entry);
        }
    }
}

fn hash_paths(paths: &[PathBuf]) -> Result<String, DiscoveryError> {
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; 1024 * 1024];
    for path in paths {
        let file = File::open(path).map_err(|source| DiscoveryError::HashIo {
            path: path.clone(),
            source,
        })?;
        let mut reader = BufReader::new(file);
        loop {
            let n = reader
                .read(&mut buf)
                .map_err(|source| DiscoveryError::HashIo {
                    path: path.clone(),
                    source,
                })?;
            if n == 0 {
                break;
            }
            hasher.update(&buf[..n]);
        }
    }
    Ok(hex::encode(hasher.finalize()))
}

fn detect_same_quant_overlaps(models: &[DiscoveredModel]) -> Vec<SameQuantOverlap> {
    let mut groups: BTreeMap<(String, String), Vec<String>> = BTreeMap::new();
    for m in models {
        groups
            .entry((m.normalized_model_name.clone(), m.normalized_quant.clone()))
            .or_default()
            .push(m.id.clone());
    }

    groups
        .into_iter()
        .filter(|(_, ids)| ids.len() > 1)
        .map(
            |((normalized_model_name, normalized_quant), mut candidate_ids)| {
                candidate_ids.sort();
                SameQuantOverlap {
                    normalized_model_name,
                    normalized_quant,
                    candidate_ids,
                }
            },
        )
        .collect()
}

fn extract_quant_and_normalized_name(stem: &str, metadata: &GgufMetadata) -> (String, String) {
    let tokens: Vec<&str> = stem.split('-').collect();
    let mut quant_span: Option<(usize, usize)> = None;

    for i in 0..tokens.len() {
        if tokens[i].eq_ignore_ascii_case("UD")
            && i + 1 < tokens.len()
            && is_quant_token(tokens[i + 1])
        {
            quant_span = Some((i, i + 2));
            break;
        }
        if is_quant_token(tokens[i]) {
            quant_span = Some((i, i + 1));
            break;
        }
    }

    let (quant, name_tokens): (String, Vec<&str>) = match quant_span {
        Some((start, end)) => {
            let quant_str = tokens[start..end].join("-");
            let mut remaining = Vec::with_capacity(tokens.len());
            remaining.extend_from_slice(&tokens[..start]);
            remaining.extend_from_slice(&tokens[end..]);
            (quant_str, remaining)
        }
        None => {
            let fallback = metadata
                .file_type_name
                .clone()
                .unwrap_or_else(|| "UNKNOWN".to_string());
            (fallback, tokens)
        }
    };

    let normalized_name = name_tokens
        .into_iter()
        .filter(|t| !t.eq_ignore_ascii_case("gguf"))
        .collect::<Vec<_>>()
        .join("-")
        .to_ascii_lowercase();

    (quant, normalized_name)
}

fn is_quant_token(token: &str) -> bool {
    let upper = token.to_ascii_uppercase();
    matches!(
        upper.as_str(),
        "F32"
            | "F16"
            | "BF16"
            | "F8_E4M3"
            | "Q1_0"
            | "Q2_0"
            | "Q2_K"
            | "Q2_K_S"
            | "Q2_K_M"
            | "Q2_K_L"
            | "Q2_K_XL"
            | "Q3_K_S"
            | "Q3_K_M"
            | "Q3_K_L"
            | "Q3_K_XL"
            | "Q4_0"
            | "Q4_1"
            | "Q4_K_S"
            | "Q4_K_M"
            | "Q4_K_L"
            | "Q4_K_XL"
            | "Q5_0"
            | "Q5_1"
            | "Q5_K_S"
            | "Q5_K_M"
            | "Q5_K_L"
            | "Q5_K_XL"
            | "Q6_K"
            | "Q6_K_XL"
            | "Q8_0"
            | "Q8_K_XL"
            | "IQ1_S"
            | "IQ1_M"
            | "IQ2_XXS"
            | "IQ2_XS"
            | "IQ2_S"
            | "IQ2_M"
            | "IQ3_XXS"
            | "IQ3_XS"
            | "IQ3_S"
            | "IQ3_M"
            | "IQ4_NL"
            | "IQ4_XS"
            | "TQ1_0"
            | "TQ2_0"
            | "MXFP4_MOE"
            | "NVFP4"
    )
}

#[cfg(test)]
mod tests {
    use std::os::unix::fs::symlink;

    use crate::config::{
        CategoryWeight, ContextProbeConfig, LlamaCppConfig, MicroBenchmarkConfig,
        OutputPathsConfig, RuntimeConfig, ScoringConfig,
    };
    use crate::gguf::test_helpers::{SynthKv, write_synthetic_gguf};

    use super::*;

    fn test_config(lm_root: &Path, hf_root: &Path) -> AppConfig {
        AppConfig {
            model_sources: vec![
                ModelSourceConfig {
                    name: "lmstudio".to_string(),
                    path: lm_root.to_string_lossy().into_owned(),
                    layout: RepoLayout::TwoLevel,
                },
                ModelSourceConfig {
                    name: "huggingface".to_string(),
                    path: hf_root.to_string_lossy().into_owned(),
                    layout: RepoLayout::HuggingFaceHub,
                },
            ],
            llama_cpp: LlamaCppConfig {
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
                vram_reserve_bytes: 1_073_741_824,
                vram_budget_override_bytes: None,
                disable_multimodal: true,
                enable_speculative_benchmark: true,
                flash_attn: true,
                extra_args: vec![],
                extra_env: vec![],
            },
            runtime: RuntimeConfig {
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
                default_reasoning_effort: None,
                reasoning_budget_tokens: None,
                reasoning_budget_message: None,
                sampling_overrides: vec![],
            },
            micro_benchmark: MicroBenchmarkConfig {
                prompt_lengths: vec![512, 4096],
                decode_tokens: 256,
                warmup_runs: 1,
                measured_runs: 3,
            },
            context_probes: ContextProbeConfig {
                lengths: vec![8192, 16384, 32768],
            },
            paths: OutputPathsConfig {
                inventory_file: "data/models_inventory.ason".to_string(),
                excluded_models_file: "excluded_models.ason".to_string(),
                vram_skipped_models_file: "data/vram_skipped_models.ason".to_string(),
                suite_file: "suite/benchmark_suite.ason".to_string(),
                results_dir: "data/runs".to_string(),
                scores_file: "data/scores.ason".to_string(),
                leaderboard_data_file: "data/leaderboard.json".to_string(),
            },
            scoring: ScoringConfig {
                max_score_per_task: 5.0,
                category_weights: vec![CategoryWeight {
                    id: "everyday_communication".to_string(),
                    display_name: "Everyday".to_string(),
                    weight: 1.5,
                }],
            },
        }
    }

    #[test]
    fn discovers_deduplicates_splits_auxiliary_and_overlaps() {
        let base = std::env::temp_dir().join("asmb_discovery_integration");
        let _ = fs::remove_dir_all(&base);
        let lm_root = base.join("lmstudio");
        let hf_root = base.join("huggingface");

        // 1. TwoLevel model: unsloth/Qwen3.5-9B-Q4_K_M + mmproj + mtp helper
        let lm_qwen = lm_root.join("unsloth/Qwen3.5-9B-GGUF/Qwen3.5-9B-Q4_K_M.gguf");
        write_synthetic_gguf(
            &lm_qwen,
            &[
                ("general.architecture", SynthKv::Str("qwen35")),
                ("qwen35.context_length", SynthKv::U64(262_144)),
                ("general.file_type", SynthKv::U32(15)),
            ],
            &[("blk.0.weight", &[100, 100])],
        );
        let lm_mmproj = lm_root.join("unsloth/Qwen3.5-9B-GGUF/mmproj-F32.gguf");
        write_synthetic_gguf(
            &lm_mmproj,
            &[
                ("general.type", SynthKv::Str("mmproj")),
                ("clip.has_vision_encoder", SynthKv::Bool(true)),
                ("clip.has_audio_encoder", SynthKv::Bool(true)),
            ],
            &[],
        );
        let lm_mtp = lm_root.join("unsloth/Qwen3.5-9B-GGUF/mtp-Qwen3.5-9B.gguf");
        write_synthetic_gguf(&lm_mtp, &[], &[]);
        let lm_dflash = lm_root.join("unsloth/Qwen3.5-9B-GGUF/dflash-Qwen3.5-9B.gguf");
        write_synthetic_gguf(
            &lm_dflash,
            &[("general.architecture", SynthKv::Str("dflash"))],
            &[],
        );

        // 2. Exact byte-identical copy in HF Hub (should collapse into lmstudio copy via SHA-256)
        let hf_blob_dir = hf_root.join("models--unsloth--Qwen3.5-9B-GGUF/blobs");
        fs::create_dir_all(&hf_blob_dir).unwrap();
        let hf_blob = hf_blob_dir.join("blob_same_qwen");
        fs::copy(&lm_qwen, &hf_blob).unwrap();
        let hf_snap1 = hf_root.join("models--unsloth--Qwen3.5-9B-GGUF/snapshots/rev1");
        let hf_snap2 = hf_root.join("models--unsloth--Qwen3.5-9B-GGUF/snapshots/rev2");
        fs::create_dir_all(&hf_snap1).unwrap();
        fs::create_dir_all(&hf_snap2).unwrap();
        symlink(
            "../../blobs/blob_same_qwen",
            hf_snap1.join("Qwen3.5-9B-Q4_K_M.gguf"),
        )
        .unwrap();
        symlink(
            "../../blobs/blob_same_qwen",
            hf_snap2.join("Qwen3.5-9B-Q4_K_M.gguf"),
        )
        .unwrap();

        // 3. Different publisher, same model + same quant (different bytes -> both kept, overlap flagged!)
        let lmc_qwen = lm_root.join("lmstudio-community/Qwen3.5-9B-GGUF/Qwen3.5-9B-Q4_K_M.gguf");
        write_synthetic_gguf(
            &lmc_qwen,
            &[
                ("general.architecture", SynthKv::Str("qwen35")),
                ("general.name", SynthKv::Str("Different Build")),
                ("qwen35.context_length", SynthKv::U64(262_144)),
            ],
            &[("blk.0.weight", &[100, 101])],
        );

        // 4. Complete 2-part split GGUF + incomplete 2-part split GGUF
        let split_p1 = lm_root.join("org/Split-12B-GGUF/Split-12B-UD-IQ2_S-00001-of-00002.gguf");
        let split_p2 = lm_root.join("org/Split-12B-GGUF/Split-12B-UD-IQ2_S-00002-of-00002.gguf");
        write_synthetic_gguf(
            &split_p1,
            &[("general.architecture", SynthKv::Str("llama"))],
            &[("blk.0.weight", &[50, 50])],
        );
        write_synthetic_gguf(
            &split_p2,
            &[("general.architecture", SynthKv::Str("llama"))],
            &[("blk.1.weight", &[50, 50])],
        );

        let incomplete = lm_root.join("org/Broken-7B-GGUF/Broken-7B-Q4_0-00001-of-00002.gguf");
        write_synthetic_gguf(&incomplete, &[], &[("blk.0.weight", &[10, 10])]);

        // 5. Corrupt .gguf file (must be recorded without crashing)
        let corrupt = lm_root.join("org/Broken-7B-GGUF/corrupt.gguf");
        fs::write(&corrupt, b"BAD").unwrap();

        let mut cfg = test_config(&lm_root, &hf_root);
        cfg.paths.excluded_models_file = base
            .join("missing_excluded.ason")
            .to_string_lossy()
            .into_owned();
        let inv = discover_models(&cfg).unwrap();

        assert_eq!(inv.models.len(), 4);
        assert_eq!(inv.exact_duplicates.len(), 2);
        assert_eq!(inv.same_quant_overlaps.len(), 1);
        assert_eq!(inv.same_quant_overlaps[0].candidate_ids.len(), 2);
        assert_eq!(inv.excluded_auxiliary_files.len(), 3);
        assert_eq!(inv.unreadable_files.len(), 1);

        // Verify excluded model IDs disappear completely from models & overlaps.
        let mut excluded_set = HashSet::new();
        excluded_set.insert("lmstudio-community/Qwen3.5-9B-Q4_K_M".to_string());
        let filtered_inv = discover_models_with_exclusions(&cfg, &excluded_set).unwrap();
        assert_eq!(filtered_inv.models.len(), 3);
        assert!(
            filtered_inv
                .models
                .iter()
                .all(|m| m.id != "lmstudio-community/Qwen3.5-9B-Q4_K_M")
        );
        assert!(filtered_inv.same_quant_overlaps.is_empty());

        let split_model = inv
            .models
            .iter()
            .find(|m| m.model_stem == "Split-12B-UD-IQ2_S")
            .unwrap();
        assert!(split_model.split_complete);
        assert!(split_model.ready_for_benchmark);
        assert_eq!(split_model.part_paths.len(), 2);
        assert_eq!(split_model.exact_param_count, 5000);
        assert_eq!(split_model.quantization, "UD-IQ2_S");

        let incomplete_model = inv
            .models
            .iter()
            .find(|m| m.model_stem == "Broken-7B-Q4_0")
            .unwrap();
        assert!(!incomplete_model.split_complete);
        assert!(!incomplete_model.ready_for_benchmark);

        let lm_unsloth_qwen = inv
            .models
            .iter()
            .find(|m| m.id == "unsloth/Qwen3.5-9B-Q4_K_M")
            .unwrap();
        assert_eq!(lm_unsloth_qwen.associated_mmproj.len(), 1);
        assert_eq!(lm_unsloth_qwen.associated_draft_models.len(), 2);
        assert!(lm_unsloth_qwen.capabilities.has_vision);
        assert!(lm_unsloth_qwen.capabilities.has_audio);
        assert!(lm_unsloth_qwen.capabilities.has_mmproj_files);
        assert!(lm_unsloth_qwen.capabilities.has_draft_model);

        let inv_path = base.join("out/models_inventory.ason");
        write_inventory_ason(&inv, &inv_path).unwrap();
        let roundtrip = read_inventory_ason(&inv_path).unwrap();
        assert_eq!(inv, roundtrip);

        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn ensure_unique_ids_disambiguates_mtp_repos_and_cross_source_duplicates() {
        use crate::gguf::GgufMetadata;

        fn stub_model(source: &str, repo: &str, stem: &str, quant: &str) -> DiscoveredModel {
            DiscoveredModel {
                id: format!("unsloth/{stem}"),
                source_name: source.to_string(),
                source_layout: RepoLayout::HuggingFaceHub,
                publisher: "unsloth".to_string(),
                repo: repo.to_string(),
                model_stem: stem.to_string(),
                normalized_model_name: "qwen3.5-4b".to_string(),
                quantization: quant.to_string(),
                normalized_quant: quant.to_string(),
                primary_path: PathBuf::from(format!("/tmp/{repo}/{stem}.gguf")),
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
                    tensor_count: 0,
                    kv_count: 0,
                    exact_param_count: 0,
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
                    has_chat_template: false,
                    chat_template_mentions_tools: false,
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

        let mut models = vec![
            stub_model(
                "huggingface",
                "Qwen3.5-4B-GGUF",
                "Qwen3.5-4B-Q4_K_M",
                "Q4_K_M",
            ),
            stub_model(
                "huggingface",
                "Qwen3.5-4B-MTP-GGUF",
                "Qwen3.5-4B-Q4_K_M",
                "Q4_K_M",
            ),
            stub_model("lmstudio", "Qwen3.5-9B-GGUF", "Qwen3.5-9B-Q4_K_M", "Q4_K_M"),
            stub_model(
                "huggingface",
                "Qwen3.5-9B-GGUF",
                "Qwen3.5-9B-Q4_K_M",
                "Q4_K_M",
            ),
        ];
        ensure_unique_ids(&mut models);

        let ids: HashSet<&str> = models.iter().map(|m| m.id.as_str()).collect();
        assert_eq!(ids.len(), 4);
        assert_eq!(models[0].id, "unsloth/Qwen3.5-4B-Q4_K_M");
        assert_eq!(models[1].id, "unsloth/Qwen3.5-4B-MTP-Q4_K_M");
        assert_eq!(models[2].id, "lmstudio:unsloth/Qwen3.5-9B-Q4_K_M");
        assert_eq!(models[3].id, "huggingface:unsloth/Qwen3.5-9B-Q4_K_M");
    }
}
