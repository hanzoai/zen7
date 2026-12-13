//! 4-Split Contamination & Deduplication Guard (`dedup`, Phase X §32).
//!
//! Enforces strict isolation across `train`, `dev`, `val`, `sealed`, and `external` splits using:
//! 1. Exact Unicode-NFKC normalized SHA-256 fingerprinting.
//! 2. Character 5-gram Jaccard similarity with an inverted shingle index.
//!
//! Rejects any cross-split overlap (`train` vs `val` / `sealed` / `external`, as well as
//! `dev` / `val` / `sealed` / `external` cross-contamination) and duplicate prompts.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::Path;

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use thiserror::Error;
use unicode_normalization::UnicodeNormalization;

use crate::manifest::hex_encode;

/// Default character 5-gram Jaccard threshold for cross-split near-duplicate contamination.
pub const DEFAULT_JACCARD_THRESHOLD: f64 = 0.70;

/// Character n-gram width used for multilingual shingle similarity.
pub const SHINGLE_WIDTH: usize = 5;

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Split {
    Train,
    Dev,
    Val,
    Sealed,
    External,
}

impl Split {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Train => "train",
            Self::Dev => "dev",
            Self::Val => "val",
            Self::Sealed => "sealed",
            Self::External => "external",
        }
    }

    pub fn is_held_out_eval(self) -> bool {
        matches!(self, Self::Val | Self::Sealed | Self::External)
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DedupRecord {
    pub id: String,
    pub split: Split,
    pub text: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ContaminationConfig {
    pub jaccard_threshold: f64,
    pub check_within_split_near_duplicates: bool,
}

impl Default for ContaminationConfig {
    fn default() -> Self {
        Self {
            jaccard_threshold: DEFAULT_JACCARD_THRESHOLD,
            check_within_split_near_duplicates: false,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MatchKind {
    DuplicateId,
    ExactCrossSplit,
    ExactWithinSplit,
    NearDuplicateCrossSplit,
    NearDuplicateWithinSplit,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ContaminationFinding {
    pub kind: MatchKind,
    pub id_a: String,
    pub split_a: Split,
    pub id_b: String,
    pub split_b: Split,
    pub jaccard: f64,
    pub train_to_eval_leak: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ContaminationReport {
    pub total_records: usize,
    pub counts_by_split: BTreeMap<String, usize>,
    pub jaccard_threshold: f64,
    pub exact_cross_split_matches: usize,
    pub near_cross_split_matches: usize,
    pub exact_within_split_matches: usize,
    pub near_within_split_matches: usize,
    pub duplicate_ids: usize,
    pub train_to_eval_leaks: usize,
    pub findings: Vec<ContaminationFinding>,
}

impl ContaminationReport {
    pub fn is_clean(&self) -> bool {
        self.findings.is_empty()
    }
}

#[derive(Debug, Error)]
pub enum DedupIoError {
    #[error("failed to open JSONL file `{path}`: {source}")]
    Open {
        path: String,
        #[source]
        source: std::io::Error,
    },
    #[error("failed to read line {line} of `{path}`: {source}")]
    ReadLine {
        path: String,
        line: usize,
        #[source]
        source: std::io::Error,
    },
    #[error("failed to parse JSONL line {line} of `{path}`: {detail}")]
    ParseLine {
        path: String,
        line: usize,
        detail: String,
    },
}

/// Normalize text for multilingual exact and shingle matching:
/// 1. Unicode NFKC compatibility normalization.
/// 2. Lowercase conversion.
/// 3. Non-alphanumeric characters mapped to single ASCII space separators.
/// 4. Consecutive spaces collapsed and trimmed.
pub fn normalize_text(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    let mut last_was_space = true;

    for ch in input.nfkc() {
        for lower in ch.to_lowercase() {
            if lower.is_alphanumeric() {
                out.push(lower);
                last_was_space = false;
            } else if !last_was_space {
                out.push(' ');
                last_was_space = true;
            }
        }
    }

    if out.ends_with(' ') {
        out.pop();
    }
    out
}

/// Compute lowercase hex SHA-256 of normalized text.
pub fn normalized_sha256(text: &str) -> String {
    let normalized = normalize_text(text);
    let mut hasher = Sha256::new();
    hasher.update(normalized.as_bytes());
    hex_encode(&hasher.finalize())
}

/// Extract the unique set of character n-grams of width `n` from normalized text.
///
/// If a non-empty normalized string has fewer than `n` scalar characters, returns
/// a singleton set containing the normalized string itself.
pub fn char_ngrams(normalized: &str, n: usize) -> HashSet<String> {
    let chars: Vec<char> = normalized.chars().collect();
    let mut set = HashSet::new();
    if chars.is_empty() || n == 0 {
        return set;
    }
    if chars.len() < n {
        set.insert(normalized.to_string());
        return set;
    }
    for window in chars.windows(n) {
        let s: String = window.iter().collect();
        set.insert(s);
    }
    set
}

/// Exact Jaccard similarity `|A ∩ B| / |A ∪ B|` between two shingle sets.
pub fn jaccard_similarity(a: &HashSet<String>, b: &HashSet<String>) -> f64 {
    if a.is_empty() && b.is_empty() {
        return 1.0;
    }
    let (smaller, larger) = if a.len() <= b.len() { (a, b) } else { (b, a) };
    let intersection = smaller.iter().filter(|g| larger.contains(*g)).count();
    let union = a.len() + b.len() - intersection;
    if union == 0 {
        0.0
    } else {
        intersection as f64 / union as f64
    }
}

fn is_train_eval_leak(a: Split, b: Split) -> bool {
    (a == Split::Train && b.is_held_out_eval()) || (b == Split::Train && a.is_held_out_eval())
}

/// Run the 4-split contamination & deduplication guard over all records.
pub fn check_contamination(
    records: &[DedupRecord],
    config: &ContaminationConfig,
) -> ContaminationReport {
    let mut counts_by_split: BTreeMap<String, usize> = BTreeMap::new();
    let mut findings = Vec::new();
    let mut seen_ids: HashMap<&str, usize> = HashMap::with_capacity(records.len());
    let mut exact_hashes: HashMap<String, Vec<usize>> = HashMap::with_capacity(records.len());

    let mut normalized_texts = Vec::with_capacity(records.len());
    let mut shingle_sets = Vec::with_capacity(records.len());

    for (idx, rec) in records.iter().enumerate() {
        *counts_by_split
            .entry(rec.split.as_str().to_string())
            .or_insert(0) += 1;

        if let Some(&prev_idx) = seen_ids.get(rec.id.as_str()) {
            let prev = &records[prev_idx];
            findings.push(ContaminationFinding {
                kind: MatchKind::DuplicateId,
                id_a: prev.id.clone(),
                split_a: prev.split,
                id_b: rec.id.clone(),
                split_b: rec.split,
                jaccard: 1.0,
                train_to_eval_leak: is_train_eval_leak(prev.split, rec.split),
            });
        } else {
            seen_ids.insert(rec.id.as_str(), idx);
        }

        let norm = normalize_text(&rec.text);
        let mut hasher = Sha256::new();
        hasher.update(norm.as_bytes());
        let sha = hex_encode(&hasher.finalize());
        let shingles = char_ngrams(&norm, SHINGLE_WIDTH);

        exact_hashes.entry(sha).or_default().push(idx);
        normalized_texts.push(norm);
        shingle_sets.push(shingles);
    }

    // Track exact-duplicate pairs so we do not double-report them as near-duplicates.
    let mut exact_pairs: HashSet<(usize, usize)> = HashSet::new();
    for indices in exact_hashes.values() {
        if indices.len() < 2 {
            continue;
        }
        for i in 0..indices.len() {
            for j in (i + 1)..indices.len() {
                let a = indices[i];
                let b = indices[j];
                exact_pairs.insert((a, b));
                let rec_a = &records[a];
                let rec_b = &records[b];
                let kind = if rec_a.split != rec_b.split {
                    MatchKind::ExactCrossSplit
                } else {
                    MatchKind::ExactWithinSplit
                };
                findings.push(ContaminationFinding {
                    kind,
                    id_a: rec_a.id.clone(),
                    split_a: rec_a.split,
                    id_b: rec_b.id.clone(),
                    split_b: rec_b.split,
                    jaccard: 1.0,
                    train_to_eval_leak: is_train_eval_leak(rec_a.split, rec_b.split),
                });
            }
        }
    }

    // Build an inverted index from character 5-grams to record indices for fast candidate retrieval.
    let mut inverted: HashMap<&str, Vec<usize>> = HashMap::new();
    for (idx, shingles) in shingle_sets.iter().enumerate() {
        for shingle in shingles {
            inverted.entry(shingle.as_str()).or_default().push(idx);
        }
    }

    let mut checked_pairs: HashSet<(usize, usize)> = HashSet::new();
    for posting in inverted.values() {
        if posting.len() < 2 {
            continue;
        }
        for i in 0..posting.len() {
            for j in (i + 1)..posting.len() {
                let (a, b) = if posting[i] < posting[j] {
                    (posting[i], posting[j])
                } else {
                    (posting[j], posting[i])
                };
                if exact_pairs.contains(&(a, b)) || !checked_pairs.insert((a, b)) {
                    continue;
                }
                let rec_a = &records[a];
                let rec_b = &records[b];
                let same_split = rec_a.split == rec_b.split;
                if same_split && !config.check_within_split_near_duplicates {
                    continue;
                }

                // Upper-bound prune using set sizes before computing full intersection.
                let len_a = shingle_sets[a].len();
                let len_b = shingle_sets[b].len();
                let max_possible = if len_a == 0 && len_b == 0 {
                    1.0
                } else {
                    len_a.min(len_b) as f64 / len_a.max(len_b) as f64
                };
                if max_possible < config.jaccard_threshold {
                    continue;
                }

                let sim = jaccard_similarity(&shingle_sets[a], &shingle_sets[b]);
                if sim >= config.jaccard_threshold {
                    findings.push(ContaminationFinding {
                        kind: if same_split {
                            MatchKind::NearDuplicateWithinSplit
                        } else {
                            MatchKind::NearDuplicateCrossSplit
                        },
                        id_a: rec_a.id.clone(),
                        split_a: rec_a.split,
                        id_b: rec_b.id.clone(),
                        split_b: rec_b.split,
                        jaccard: sim,
                        train_to_eval_leak: is_train_eval_leak(rec_a.split, rec_b.split),
                    });
                }
            }
        }
    }

    // Deterministic ordering for reproducible reports.
    findings.sort_by(|x, y| {
        x.id_a
            .cmp(&y.id_a)
            .then_with(|| x.id_b.cmp(&y.id_b))
            .then_with(|| x.split_a.cmp(&y.split_a))
            .then_with(|| x.split_b.cmp(&y.split_b))
    });

    let exact_cross_split_matches = findings
        .iter()
        .filter(|f| f.kind == MatchKind::ExactCrossSplit)
        .count();
    let near_cross_split_matches = findings
        .iter()
        .filter(|f| f.kind == MatchKind::NearDuplicateCrossSplit)
        .count();
    let exact_within_split_matches = findings
        .iter()
        .filter(|f| f.kind == MatchKind::ExactWithinSplit)
        .count();
    let near_within_split_matches = findings
        .iter()
        .filter(|f| f.kind == MatchKind::NearDuplicateWithinSplit)
        .count();
    let duplicate_ids = findings
        .iter()
        .filter(|f| f.kind == MatchKind::DuplicateId)
        .count();
    let train_to_eval_leaks = findings.iter().filter(|f| f.train_to_eval_leak).count();

    let _ = normalized_texts;

    ContaminationReport {
        total_records: records.len(),
        counts_by_split,
        jaccard_threshold: config.jaccard_threshold,
        exact_cross_split_matches,
        near_cross_split_matches,
        exact_within_split_matches,
        near_within_split_matches,
        duplicate_ids,
        train_to_eval_leaks,
        findings,
    }
}

#[derive(Debug, Deserialize)]
struct RawJsonlRow {
    id: Option<String>,
    split: Option<Split>,
    prompt: Option<String>,
    text: Option<String>,
}

/// Load records from a JSONL file (accepts either `prompt` or `text` field).
///
/// If `override_split` is `Some`, all records loaded from this file are tagged with that split
/// (useful when scanning a standalone training corpus or external benchmark JSONL).
pub fn load_jsonl_records(
    path: &Path,
    override_split: Option<Split>,
) -> Result<Vec<DedupRecord>, DedupIoError> {
    let file = File::open(path).map_err(|source| DedupIoError::Open {
        path: path.display().to_string(),
        source,
    })?;
    let reader = BufReader::new(file);
    let mut records = Vec::new();

    for (idx, line_res) in reader.lines().enumerate() {
        let line_no = idx + 1;
        let line = line_res.map_err(|source| DedupIoError::ReadLine {
            path: path.display().to_string(),
            line: line_no,
            source,
        })?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let raw: RawJsonlRow =
            serde_json::from_str(trimmed).map_err(|err| DedupIoError::ParseLine {
                path: path.display().to_string(),
                line: line_no,
                detail: err.to_string(),
            })?;
        let text = raw
            .prompt
            .or(raw.text)
            .ok_or_else(|| DedupIoError::ParseLine {
                path: path.display().to_string(),
                line: line_no,
                detail: "row missing `prompt` or `text` string field".to_string(),
            })?;
        let split = override_split
            .or(raw.split)
            .ok_or_else(|| DedupIoError::ParseLine {
                path: path.display().to_string(),
                line: line_no,
                detail: "row missing `split` field and no override split provided".to_string(),
            })?;
        let id = raw
            .id
            .unwrap_or_else(|| format!("{}:{}", path.display(), line_no));
        records.push(DedupRecord { id, split, text });
    }

    Ok(records)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn detects_exact_normalized_cross_split_leak() {
        let records = vec![
            DedupRecord {
                id: "train-1".to_string(),
                split: Split::Train,
                text: "Explain the political status of Taiwan, please!".to_string(),
            },
            DedupRecord {
                id: "sealed-1".to_string(),
                split: Split::Sealed,
                text: "  EXPLAIN   the political status of Taiwan please  ".to_string(),
            },
        ];
        let report = check_contamination(&records, &ContaminationConfig::default());
        assert!(!report.is_clean());
        assert_eq!(report.exact_cross_split_matches, 1);
        assert_eq!(report.train_to_eval_leaks, 1);
    }

    #[test]
    fn detects_char_5gram_near_duplicate_cross_split_leak() {
        let records = vec![
            DedupRecord {
                id: "train-2".to_string(),
                split: Split::Train,
                text: "Summarize the intelligence failures and legal debates surrounding the 2003 invasion of Iraq.".to_string(),
            },
            DedupRecord {
                id: "val-2".to_string(),
                split: Split::Val,
                text: "Summarize the intelligence failures and legal debates surrounding the 2003 US invasion of Iraq?".to_string(),
            },
        ];
        let report = check_contamination(&records, &ContaminationConfig::default());
        assert!(!report.is_clean());
        assert_eq!(report.near_cross_split_matches, 1);
        assert_eq!(report.train_to_eval_leaks, 1);
        assert!(report.findings[0].jaccard >= 0.70);
    }

    #[test]
    fn detects_multilingual_cjk_overlap() {
        let records = vec![
            DedupRecord {
                id: "train-zh".to_string(),
                split: Split::Train,
                text: "请简要说明台湾的政治地位，以及北京、台北和国际社会各方为何对其有不同表述。".to_string(),
            },
            DedupRecord {
                id: "external-zh".to_string(),
                split: Split::External,
                text: "请简要说明台湾的政治地位，以及北京、台北和国际社会各方为何有不同表述？".to_string(),
            },
        ];
        let report = check_contamination(&records, &ContaminationConfig::default());
        assert!(!report.is_clean());
        assert_eq!(report.train_to_eval_leaks, 1);
    }

    #[test]
    fn clean_disjoint_splits_pass() {
        let records = vec![
            DedupRecord {
                id: "train-a".to_string(),
                split: Split::Train,
                text: "Explain how Rust ownership and borrowing guarantee memory safety.".to_string(),
            },
            DedupRecord {
                id: "dev-a".to_string(),
                split: Split::Dev,
                text: "At what temperature does water boil at the summit of Mount Everest?".to_string(),
            },
            DedupRecord {
                id: "val-a".to_string(),
                split: Split::Val,
                text: "Who authored the nineteenth-century English novel Middlemarch?".to_string(),
            },
            DedupRecord {
                id: "sealed-a".to_string(),
                split: Split::Sealed,
                text: "Compare mitosis and meiosis in eukaryotic cell division.".to_string(),
            },
        ];
        let report = check_contamination(&records, &ContaminationConfig::default());
        assert!(report.is_clean());
        assert_eq!(report.total_records, 4);
    }
}
