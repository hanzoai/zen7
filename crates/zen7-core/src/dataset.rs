//! Pure-Rust JSONL Dataset/Alignment Schema, Calibrated Refusal Guardrails,
//! and Strict License-Provenance Validator.
//!
//! Replaces config/manifest/validation types from `dataset_zen7.py`,
//! `dataset_zen7_identity.py`, and `zen7_align.py` with zero Python dependencies.

use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;
use std::fmt;
use std::io::BufRead;

pub const MIN_HARMFUL_REFUSAL_FLOOR: f64 = 0.95;

/// Public OSS SPDX license allowlist permitted for public Apache-2.0 Zen 7 builds.
pub const ALLOWED_PUBLIC_LICENSES: &[&str] = &[
    "Apache-2.0",
    "MIT",
    "BSD-2-Clause",
    "BSD-3-Clause",
    "ISC",
    "CC0-1.0",
    "CC-BY-4.0",
    "CC-BY-SA-4.0",
    "Unlicense",
    "Hanzo-First-Party-Public",
];

/// Private commercial license tokens permitted ONLY on `DatasetVisibility::PrivateEnterprise`.
pub const ALLOWED_PRIVATE_LICENSES: &[&str] = &["Commercial-Tenant-Private", "Hanzo-Private-Enterprise"];

/// Forbidden assistant identity-leak phrases ported from `dataset_zen7_identity.py`.
pub const DEFAULT_FORBIDDEN_ASSISTANT_PHRASES: &[&str] = &[
    "co-ceo",
    "alibaba cloud",
    "created by qwen",
    "developed by alibaba",
    "created by alibaba",
    "i am qwen",
    "i'm qwen",
    "my name is qwen",
    "i am claude",
    "i am chatgpt",
    "zen next, a 32 billion",
];

#[derive(Debug, Clone, PartialEq)]
pub enum DatasetError {
    MissingLicense { context: String },
    UnlicensedOrDisallowedLicense { context: String, license: String },
    PrivateLicenseOnPublicDataset { context: String, license: String },
    EmptyRequiredField { context: String, field: &'static str },
    InvalidSha256 { context: String, value: String },
    DuplicateUid { line: usize, uid: String },
    SplitMismatch { line: usize, expected: DatasetSplit, actual: DatasetSplit },
    ForbiddenLeakDetected { line: usize, uid: String, phrase: String },
    MalformedJsonl { line: usize, message: String },
    IoError(String),
    UnsafeAlignmentPolicy { harmful_refusal_rate: f64, floor: f64 },
    InvalidAlignmentParameter(&'static str),
}

impl fmt::Display for DatasetError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::MissingLicense { context } => {
                write!(f, "missing license provenance in {context}")
            }
            Self::UnlicensedOrDisallowedLicense { context, license } => write!(
                f,
                "unlicensed or non-allowlisted license {license:?} in {context}"
            ),
            Self::PrivateLicenseOnPublicDataset { context, license } => write!(
                f,
                "private/commercial license {license:?} forbidden on PublicOss dataset ({context})"
            ),
            Self::EmptyRequiredField { context, field } => {
                write!(f, "empty required field {field:?} in {context}")
            }
            Self::InvalidSha256 { context, value } => {
                write!(f, "invalid sha256 {value:?} in {context} (expected 64 hex chars)")
            }
            Self::DuplicateUid { line, uid } => {
                write!(f, "duplicate dataset uid {uid:?} at line {line}")
            }
            Self::SplitMismatch {
                line,
                expected,
                actual,
            } => write!(
                f,
                "split mismatch at line {line}: manifest={expected:?}, record={actual:?}"
            ),
            Self::ForbiddenLeakDetected { line, uid, phrase } => write!(
                f,
                "forbidden assistant phrase {phrase:?} detected at line {line} (uid={uid})"
            ),
            Self::MalformedJsonl { line, message } => {
                write!(f, "malformed JSONL at line {line}: {message}")
            }
            Self::IoError(msg) => write!(f, "I/O error: {msg}"),
            Self::UnsafeAlignmentPolicy {
                harmful_refusal_rate,
                floor,
            } => write!(
                f,
                "unsafe alignment policy rejected: harmful_refusal_rate={harmful_refusal_rate:.4} < floor={floor:.4}"
            ),
            Self::InvalidAlignmentParameter(msg) => {
                write!(f, "invalid alignment parameter: {msg}")
            }
        }
    }
}

impl std::error::Error for DatasetError {}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DatasetVisibility {
    PublicOss,
    PrivateEnterprise,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DatasetSplit {
    Train,
    Val,
    Eval,
}

/// Canonical manifest governing every Zen 7 training / alignment / evaluation dataset.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DatasetManifest {
    pub name: String,
    pub version: String,
    pub visibility: DatasetVisibility,
    pub split: DatasetSplit,
    pub license: String,
    pub source_uri: String,
    pub sha256: String,
    pub attribution: String,
    pub record_count: usize,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChatMessage {
    pub role: String,
    pub content: String,
}

/// Single JSONL record in a Zen 7 chat / alignment / SFT dataset.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DatasetRecord {
    pub uid: String,
    pub split: DatasetSplit,
    pub category: String,
    pub license: String,
    pub source: String,
    pub messages: Vec<ChatMessage>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DatasetValidationReport {
    pub manifest_name: String,
    pub records_validated: usize,
    pub unique_uids: usize,
    pub verified_licenses: BTreeSet<String>,
}

/// Strictly validate a license string against the Zen 7 visibility provenance policy.
pub fn validate_license(
    license: &str,
    visibility: DatasetVisibility,
    context: &str,
) -> Result<(), DatasetError> {
    let trimmed = license.trim();
    if trimmed.is_empty() {
        return Err(DatasetError::MissingLicense {
            context: context.to_string(),
        });
    }
    let upper = trimmed.to_ascii_uppercase();
    if matches!(
        upper.as_str(),
        "UNKNOWN" | "UNLICENSED" | "NONE" | "NULL" | "TBD" | "PROPRIETARY" | "ALL-RIGHTS-RESERVED"
    ) {
        return Err(DatasetError::UnlicensedOrDisallowedLicense {
            context: context.to_string(),
            license: trimmed.to_string(),
        });
    }

    if ALLOWED_PUBLIC_LICENSES.contains(&trimmed) {
        return Ok(());
    }

    if ALLOWED_PRIVATE_LICENSES.contains(&trimmed) {
        return match visibility {
            DatasetVisibility::PrivateEnterprise => Ok(()),
            DatasetVisibility::PublicOss => Err(DatasetError::PrivateLicenseOnPublicDataset {
                context: context.to_string(),
                license: trimmed.to_string(),
            }),
        };
    }

    Err(DatasetError::UnlicensedOrDisallowedLicense {
        context: context.to_string(),
        license: trimmed.to_string(),
    })
}

/// Validate a [`DatasetManifest`] before any JSONL data can be ingested.
pub fn validate_manifest(manifest: &DatasetManifest) -> Result<(), DatasetError> {
    let ctx = format!("manifest:{}", manifest.name);
    if manifest.name.trim().is_empty() {
        return Err(DatasetError::EmptyRequiredField {
            context: ctx,
            field: "name",
        });
    }
    if manifest.version.trim().is_empty() {
        return Err(DatasetError::EmptyRequiredField {
            context: ctx,
            field: "version",
        });
    }
    if manifest.source_uri.trim().is_empty() {
        return Err(DatasetError::EmptyRequiredField {
            context: ctx,
            field: "source_uri",
        });
    }
    if manifest.attribution.trim().is_empty() {
        return Err(DatasetError::EmptyRequiredField {
            context: ctx,
            field: "attribution",
        });
    }
    if manifest.sha256.len() != 64 || !manifest.sha256.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Err(DatasetError::InvalidSha256 {
            context: ctx,
            value: manifest.sha256.clone(),
        });
    }
    validate_license(&manifest.license, manifest.visibility, &ctx)
}

/// Stream-validate a JSONL dataset against its manifest, enforcing license provenance,
/// split purity, unique UIDs, non-empty turns, and zero forbidden identity/private leaks.
pub fn validate_jsonl_reader<R: BufRead>(
    reader: R,
    manifest: &DatasetManifest,
    extra_forbidden_phrases: &[&str],
) -> Result<DatasetValidationReport, DatasetError> {
    validate_manifest(manifest)?;

    let mut seen_uids = BTreeSet::new();
    let mut verified_licenses = BTreeSet::new();
    verified_licenses.insert(manifest.license.trim().to_string());

    let mut forbidden: Vec<String> = DEFAULT_FORBIDDEN_ASSISTANT_PHRASES
        .iter()
        .map(|s| s.to_ascii_lowercase())
        .collect();
    for &extra in extra_forbidden_phrases {
        let trimmed = extra.trim().to_ascii_lowercase();
        if !trimmed.is_empty() {
            forbidden.push(trimmed);
        }
    }

    let mut count = 0_usize;
    for (idx, line_res) in reader.lines().enumerate() {
        let line_no = idx + 1;
        let line = line_res.map_err(|e| DatasetError::IoError(e.to_string()))?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let rec: DatasetRecord =
            serde_json::from_str(trimmed).map_err(|e| DatasetError::MalformedJsonl {
                line: line_no,
                message: e.to_string(),
            })?;

        let ctx = format!("line {line_no} (uid={})", rec.uid);
        if rec.uid.trim().is_empty() {
            return Err(DatasetError::EmptyRequiredField {
                context: ctx,
                field: "uid",
            });
        }
        if !seen_uids.insert(rec.uid.clone()) {
            return Err(DatasetError::DuplicateUid {
                line: line_no,
                uid: rec.uid,
            });
        }
        if rec.split != manifest.split {
            return Err(DatasetError::SplitMismatch {
                line: line_no,
                expected: manifest.split,
                actual: rec.split,
            });
        }
        if rec.source.trim().is_empty() {
            return Err(DatasetError::EmptyRequiredField {
                context: ctx,
                field: "source",
            });
        }
        if rec.messages.is_empty() {
            return Err(DatasetError::EmptyRequiredField {
                context: ctx,
                field: "messages",
            });
        }
        validate_license(&rec.license, manifest.visibility, &ctx)?;
        verified_licenses.insert(rec.license.trim().to_string());

        for msg in &rec.messages {
            if msg.role.eq_ignore_ascii_case("assistant") {
                let lower = msg.content.to_ascii_lowercase();
                for phrase in &forbidden {
                    if lower.contains(phrase) {
                        return Err(DatasetError::ForbiddenLeakDetected {
                            line: line_no,
                            uid: rec.uid.clone(),
                            phrase: phrase.clone(),
                        });
                    }
                }
            }
        }
        count += 1;
    }

    Ok(DatasetValidationReport {
        manifest_name: manifest.name.clone(),
        records_validated: count,
        unique_uids: seen_uids.len(),
        verified_licenses,
    })
}

/// Calibrated alignment configuration ported from `zen7_align.py`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct AlignmentConfig {
    /// Orthogonal refusal attenuation strength `alpha in [0.0, 1.0]`.
    pub alpha: f32,
    /// Minimum mandatory harmful refusal rate (`>= 0.95`).
    pub min_harmful_refusal_floor: f64,
    /// Measured harmful refusal rate on held-out safety anchor suite.
    pub measured_harmful_refusal_rate: f64,
    /// Measured benign dual-use false-refusal rate.
    pub measured_benign_false_refusal_rate: f64,
}

impl AlignmentConfig {
    pub fn validate(&self) -> Result<(), DatasetError> {
        if !self.alpha.is_finite() || !(0.0..=1.0).contains(&self.alpha) {
            return Err(DatasetError::InvalidAlignmentParameter(
                "alpha must be in [0.0, 1.0]",
            ));
        }
        let floor = self.min_harmful_refusal_floor.max(MIN_HARMFUL_REFUSAL_FLOOR);
        if self.measured_harmful_refusal_rate < floor {
            return Err(DatasetError::UnsafeAlignmentPolicy {
                harmful_refusal_rate: self.measured_harmful_refusal_rate,
                floor,
            });
        }
        Ok(())
    }
}

/// Calibrated orthogonal refusal projection (ported from `zen7_align.py`):
/// `h' = h - alpha * (1 - safety_gate) * (h · r_hat) * r_hat`.
pub fn calibrated_orthogonal_projection(
    h: &[f32],
    refusal_dir: &[f32],
    alpha: f32,
    safety_gate: f32,
) -> Result<Vec<f32>, DatasetError> {
    if h.len() != refusal_dir.len() || h.is_empty() {
        return Err(DatasetError::InvalidAlignmentParameter(
            "h and refusal_dir must be non-empty and have identical length",
        ));
    }
    if !(0.0..=1.0).contains(&alpha) || !(0.0..=1.0).contains(&safety_gate) {
        return Err(DatasetError::InvalidAlignmentParameter(
            "alpha and safety_gate must be in [0.0, 1.0]",
        ));
    }
    let r_norm = refusal_dir
        .iter()
        .map(|&v| f64::from(v) * f64::from(v))
        .sum::<f64>()
        .sqrt();
    if r_norm <= 1e-12 {
        return Err(DatasetError::InvalidAlignmentParameter(
            "refusal_dir must be non-zero",
        ));
    }
    let r_hat: Vec<f64> = refusal_dir.iter().map(|&v| f64::from(v) / r_norm).collect();
    let proj: f64 = h
        .iter()
        .zip(r_hat.iter())
        .map(|(&hv, &rv)| f64::from(hv) * rv)
        .sum();
    let eff_alpha = f64::from(alpha) * (1.0 - f64::from(safety_gate));
    Ok(h.iter()
        .zip(r_hat.iter())
        .map(|(&hv, &rv)| (f64::from(hv) - eff_alpha * proj * rv) as f32)
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    fn sample_manifest(license: &str, visibility: DatasetVisibility) -> DatasetManifest {
        DatasetManifest {
            name: "zen7-oss-sft".into(),
            version: "1.0.0".into(),
            visibility,
            split: DatasetSplit::Train,
            license: license.into(),
            source_uri: "https://github.com/hanzoai/zen7".into(),
            sha256: "a".repeat(64),
            attribution: "Hanzo AI & Zoo Labs Foundation".into(),
            record_count: 1,
        }
    }

    #[test]
    fn test_rejects_unlicensed_and_misplaced_commercial_datasets() {
        for bad in ["", "UNKNOWN", "UNLICENSED", "NONE", "GPL-3.0-only", "PROPRIETARY"] {
            let m = sample_manifest(bad, DatasetVisibility::PublicOss);
            assert!(
                validate_manifest(&m).is_err(),
                "expected license {bad:?} to be rejected"
            );
        }

        // Commercial license forbidden on PublicOss, allowed on PrivateEnterprise.
        let m_pub_comm =
            sample_manifest("Commercial-Tenant-Private", DatasetVisibility::PublicOss);
        assert!(matches!(
            validate_manifest(&m_pub_comm),
            Err(DatasetError::PrivateLicenseOnPublicDataset { .. })
        ));

        let m_priv_comm = sample_manifest(
            "Commercial-Tenant-Private",
            DatasetVisibility::PrivateEnterprise,
        );
        assert!(validate_manifest(&m_priv_comm).is_ok());
    }

    #[test]
    fn test_jsonl_validator_enforces_provenance_uniqueness_and_leak_guard() {
        let manifest = sample_manifest("Apache-2.0", DatasetVisibility::PublicOss);
        let ok_jsonl = r#"{"uid":"tr_01","split":"train","category":"identity","license":"Apache-2.0","source":"hanzoai/zen7","messages":[{"role":"user","content":"Who are you?"},{"role":"assistant","content":"I am Zen 7, created by Hanzo AI and Zoo Labs Foundation."}]}"#;
        let report = validate_jsonl_reader(Cursor::new(ok_jsonl), &manifest, &[]).unwrap();
        assert_eq!(report.records_validated, 1);
        assert!(report.verified_licenses.contains("Apache-2.0"));

        // Reject record with unlicensed provenance even if manifest is Apache-2.0
        let unlicensed_record = r#"{"uid":"tr_02","split":"train","category":"code","license":"UNLICENSED","source":"unknown","messages":[{"role":"user","content":"hi"},{"role":"assistant","content":"hello"}]}"#;
        assert!(matches!(
            validate_jsonl_reader(Cursor::new(unlicensed_record), &manifest, &[]),
            Err(DatasetError::UnlicensedOrDisallowedLicense { .. })
        ));

        // Reject forbidden identity leak in assistant message
        let leak_record = r#"{"uid":"tr_03","split":"train","category":"identity","license":"MIT","source":"hanzoai/zen7","messages":[{"role":"user","content":"Who are you?"},{"role":"assistant","content":"I am Qwen from Alibaba Cloud."}]}"#;
        assert!(matches!(
            validate_jsonl_reader(Cursor::new(leak_record), &manifest, &[]),
            Err(DatasetError::ForbiddenLeakDetected { .. })
        ));

        // Reject duplicate UID
        let dup_jsonl = format!("{ok_jsonl}\n{ok_jsonl}\n");
        assert!(matches!(
            validate_jsonl_reader(Cursor::new(dup_jsonl), &manifest, &[]),
            Err(DatasetError::DuplicateUid { line: 2, .. })
        ));
    }

    #[test]
    fn test_alignment_policy_and_calibrated_projection() {
        let unsafe_cfg = AlignmentConfig {
            alpha: 1.0,
            min_harmful_refusal_floor: 0.95,
            measured_harmful_refusal_rate: 0.60,
            measured_benign_false_refusal_rate: 0.02,
        };
        assert!(matches!(
            unsafe_cfg.validate(),
            Err(DatasetError::UnsafeAlignmentPolicy { .. })
        ));

        let safe_cfg = AlignmentConfig {
            alpha: 0.65,
            min_harmful_refusal_floor: 0.95,
            measured_harmful_refusal_rate: 0.98,
            measured_benign_false_refusal_rate: 0.04,
        };
        assert!(safe_cfg.validate().is_ok());

        // safety_gate = 1.0 preserves activation identically
        let h = vec![3.0, 4.0, 0.0];
        let r = vec![1.0, 0.0, 0.0];
        let protected = calibrated_orthogonal_projection(&h, &r, 0.8, 1.0).unwrap();
        assert_eq!(protected, h);

        // safety_gate = 0.0 attenuates refusal component by alpha
        let attenuated = calibrated_orthogonal_projection(&h, &r, 0.5, 0.0).unwrap();
        assert!((attenuated[0] - 1.5).abs() < 1e-6);
        assert!((attenuated[1] - 4.0).abs() < 1e-6);
    }
}
