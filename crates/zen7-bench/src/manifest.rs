//! Content-addressed canonical reference manifest verifier (`manifest_verify`, Phase I §2).
//!
//! Validates `manifests/canonical_references.json` against strict immutability rules:
//! - Rejects mutable or ambiguous identifiers (`latest`, `main`, `head`, `dev`, etc.).
//! - Validates 40-char Git commit SHAs and 64-char SHA-256 digests without fabricated placeholders.
//! - Enforces that `frozen` references carry both an HTTPS `repo_url` and pinned `commit_sha`.
//! - Streams and verifies SHA-256 digests for any local files declared in `local_artifacts`.

use std::collections::{BTreeMap, HashSet};
use std::fs::File;
use std::io::{BufReader, Read};
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use thiserror::Error;

/// Mutable or ambiguous tokens forbidden as identifiers, revisions, or branch refs.
const FORBIDDEN_MUTABLE_TOKENS: &[&str] = &[
    "latest",
    "main",
    "master",
    "head",
    "current",
    "nightly",
    "dev",
    "edge",
    "tip",
    "floating",
    "unpinned",
    "default",
    "todo",
    "tbd",
    "placeholder",
    "dummy",
    "fake",
    "unknown",
];

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ReferenceStatus {
    Frozen,
    PendingMirror,
    Candidate,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LocalArtifact {
    pub path: String,
    pub sha256: String,
    #[serde(default)]
    pub description: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct QuantConfig {
    pub format: String,
    pub weight_dtype: String,
    #[serde(default)]
    pub quantizer: Option<String>,
    #[serde(default)]
    pub group_size: Option<u32>,
    #[serde(default)]
    pub ple_dtype: Option<String>,
    #[serde(default)]
    pub dense_dtype: Option<String>,
    #[serde(default)]
    pub artifact_filename: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ReferenceEntry {
    pub id: String,
    pub role: String,
    pub status: ReferenceStatus,
    pub repo_url: Option<String>,
    pub commit_sha: Option<String>,
    pub checkpoint_sha256: Option<String>,
    #[serde(default)]
    pub index_sha256: Option<String>,
    #[serde(default)]
    pub shard_sha256s: Option<BTreeMap<String, String>>,
    #[serde(default)]
    pub artifact_manifest_sha256: Option<String>,
    pub ple_table_sha256: Option<String>,
    pub ple_tensor_count: Option<u32>,
    pub overlay_revision: Option<String>,
    pub adapter_sha256: Option<String>,
    pub quant_config: QuantConfig,
    pub loop_weights_sha256: Option<String>,
    pub mtp_weights_sha256: Option<String>,
    pub engine_sha: Option<String>,
    pub backend: String,
    pub license: String,
    #[serde(default)]
    pub local_artifacts: Vec<LocalArtifact>,
    #[serde(default)]
    pub notes: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ReferenceManifest {
    pub schema_version: String,
    pub manifest_id: String,
    pub created_at: String,
    #[serde(default)]
    pub description: Option<String>,
    pub references: Vec<ReferenceEntry>,
}

#[derive(Debug, Error, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum ManifestError {
    #[error("failed to read manifest file `{path}`: {detail}")]
    Io { path: String, detail: String },

    #[error("failed to parse manifest JSON: {0}")]
    Parse(String),

    #[error("unsupported schema_version `{0}` (expected `1.0.0`)")]
    UnsupportedSchemaVersion(String),

    #[error("invalid manifest_id `{0}`")]
    InvalidManifestId(String),

    #[error("manifest must contain at least one reference entry")]
    EmptyReferences,

    #[error("duplicate reference id `{0}`")]
    DuplicateId(String),

    #[error("reference `{id}` uses mutable or ambiguous identifier in `{field}`: `{value}`")]
    MutableIdentifier {
        id: String,
        field: String,
        value: String,
    },

    #[error("reference `{id}` has invalid slug id `{id}`")]
    InvalidIdFormat { id: String },

    #[error("reference `{id}` has empty required field `{field}`")]
    EmptyField { id: String, field: String },

    #[error("frozen reference `{id}` is missing required pinned field `{field}`")]
    FrozenMissingPinnedField { id: String, field: String },

    #[error("reference `{id}` has invalid `{field}` URL `{value}` (must be immutable https:// URL)")]
    InvalidRepoUrl {
        id: String,
        field: String,
        value: String,
    },

    #[error("reference `{id}` has invalid 40-char lowercase hex git SHA in `{field}`: `{value}`")]
    InvalidCommitSha {
        id: String,
        field: String,
        value: String,
    },

    #[error("reference `{id}` has invalid 64-char lowercase hex SHA-256 in `{field}`: `{value}`")]
    InvalidSha256 {
        id: String,
        field: String,
        value: String,
    },

    #[error("reference `{id}` has invalid quant_config.format `{format}`")]
    InvalidQuantFormat { id: String, format: String },

    #[error("local artifact `{path}` for reference `{id}` could not be read: {detail}")]
    LocalArtifactIo {
        id: String,
        path: String,
        detail: String,
    },

    #[error("local artifact `{path}` for reference `{id}` SHA-256 mismatch: expected `{expected}`, actual `{actual}`")]
    LocalArtifactHashMismatch {
        id: String,
        path: String,
        expected: String,
        actual: String,
    },
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ManifestReport {
    pub manifest_id: String,
    pub schema_version: String,
    pub total_references: usize,
    pub frozen_count: usize,
    pub pending_mirror_count: usize,
    pub candidate_count: usize,
    pub local_artifacts_verified: usize,
}

/// Load a `ReferenceManifest` from a JSON file path.
pub fn load_manifest(path: &Path) -> Result<ReferenceManifest, ManifestError> {
    let raw = std::fs::read_to_string(path).map_err(|err| ManifestError::Io {
        path: path.display().to_string(),
        detail: err.to_string(),
    })?;
    serde_json::from_str(&raw).map_err(|err| ManifestError::Parse(err.to_string()))
}

/// Compute lowercase hex SHA-256 of a local file using streaming buffered reads.
pub fn sha256_file(path: &Path) -> Result<String, std::io::Error> {
    let file = File::open(path)?;
    let mut reader = BufReader::new(file);
    let mut hasher = Sha256::new();
    let mut buf = [0u8; 64 * 1024];
    loop {
        let n = reader.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    let digest = hasher.finalize();
    Ok(hex_encode(&digest))
}

pub(crate) fn hex_encode(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len() * 2);
    for b in bytes {
        use std::fmt::Write;
        let _ = write!(&mut out, "{b:02x}");
    }
    out
}

fn is_valid_slug(s: &str) -> bool {
    let bytes = s.as_bytes();
    if bytes.len() < 3 || bytes.len() > 64 {
        return false;
    }
    if !bytes[0].is_ascii_lowercase() && !bytes[0].is_ascii_digit() {
        return false;
    }
    bytes
        .iter()
        .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || matches!(b, b'.' | b'_' | b'-'))
}

fn is_mutable_token(value: &str) -> bool {
    let lower = value.trim().to_ascii_lowercase();
    if FORBIDDEN_MUTABLE_TOKENS.contains(&lower.as_str()) {
        return true;
    }
    // Check dash/underscore/slash/colon/@-separated segments for floating aliases.
    lower
        .split(['-', '_', '/', ':', '@', '.'])
        .any(|seg| matches!(seg, "latest" | "floating" | "unpinned" | "nightly" | "placeholder" | "tbd" | "todo"))
}

fn is_repeated_dummy_hex(s: &str) -> bool {
    if s.is_empty() {
        return true;
    }
    let first = s.as_bytes()[0];
    if s.bytes().all(|b| b == first) {
        return true;
    }
    // Reject obvious synthetic ascending hex sequences like 0123456789abcdef...
    s.starts_with("0123456789abcdef0123456789abcdef")
        || s.starts_with("deadbeefdeadbeefdeadbeefdeadbeef")
}

fn is_valid_hex_digest(s: &str, expected_len: usize) -> bool {
    s.len() == expected_len
        && s.bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
        && !is_repeated_dummy_hex(s)
}

fn is_valid_https_repo_url(url: &str) -> bool {
    if !url.starts_with("https://") || url.chars().any(char::is_whitespace) {
        return false;
    }
    let lower = url.to_ascii_lowercase();
    let mutable_markers = [
        "/tree/main",
        "/tree/master",
        "/tree/head",
        "/blob/main",
        "/blob/master",
        "/resolve/main",
        "@main",
        "@master",
        "@latest",
        "@head",
    ];
    !mutable_markers.iter().any(|m| lower.contains(m))
}

/// Validate a parsed `ReferenceManifest`.
///
/// When `verify_local_files` is `true`, every file listed in `local_artifacts` is hashed
/// on disk (relative paths resolved against `base_dir`) and compared to its expected SHA-256.
pub fn verify_manifest(
    manifest: &ReferenceManifest,
    base_dir: Option<&Path>,
    verify_local_files: bool,
) -> Result<ManifestReport, Vec<ManifestError>> {
    let mut errors = Vec::new();

    if manifest.schema_version != "1.0.0" {
        errors.push(ManifestError::UnsupportedSchemaVersion(
            manifest.schema_version.clone(),
        ));
    }

    if !is_valid_slug(&manifest.manifest_id) || is_mutable_token(&manifest.manifest_id) {
        errors.push(ManifestError::InvalidManifestId(
            manifest.manifest_id.clone(),
        ));
    }

    if manifest.references.is_empty() {
        errors.push(ManifestError::EmptyReferences);
    }

    let mut seen_ids = HashSet::new();
    let mut frozen_count = 0usize;
    let mut pending_mirror_count = 0usize;
    let mut candidate_count = 0usize;
    let mut local_artifacts_verified = 0usize;

    for entry in &manifest.references {
        if !seen_ids.insert(entry.id.clone()) {
            errors.push(ManifestError::DuplicateId(entry.id.clone()));
        }

        if !is_valid_slug(&entry.id) {
            errors.push(ManifestError::InvalidIdFormat {
                id: entry.id.clone(),
            });
        }
        if is_mutable_token(&entry.id) {
            errors.push(ManifestError::MutableIdentifier {
                id: entry.id.clone(),
                field: "id".to_string(),
                value: entry.id.clone(),
            });
        }

        if entry.role.trim().is_empty() {
            errors.push(ManifestError::EmptyField {
                id: entry.id.clone(),
                field: "role".to_string(),
            });
        }
        if entry.backend.trim().is_empty() {
            errors.push(ManifestError::EmptyField {
                id: entry.id.clone(),
                field: "backend".to_string(),
            });
        }
        if entry.license.trim().is_empty() {
            errors.push(ManifestError::EmptyField {
                id: entry.id.clone(),
                field: "license".to_string(),
            });
        }

        if !matches!(
            entry.quant_config.format.as_str(),
            "bf16" | "nvfp4" | "gguf" | "mlx"
        ) {
            errors.push(ManifestError::InvalidQuantFormat {
                id: entry.id.clone(),
                format: entry.quant_config.format.clone(),
            });
        }
        if entry.quant_config.weight_dtype.trim().is_empty() {
            errors.push(ManifestError::EmptyField {
                id: entry.id.clone(),
                field: "quant_config.weight_dtype".to_string(),
            });
        }

        match entry.status {
            ReferenceStatus::Frozen => {
                frozen_count += 1;
                if entry.repo_url.is_none() {
                    errors.push(ManifestError::FrozenMissingPinnedField {
                        id: entry.id.clone(),
                        field: "repo_url".to_string(),
                    });
                }
                if entry.commit_sha.is_none() {
                    errors.push(ManifestError::FrozenMissingPinnedField {
                        id: entry.id.clone(),
                        field: "commit_sha".to_string(),
                    });
                }
            }
            ReferenceStatus::PendingMirror => pending_mirror_count += 1,
            ReferenceStatus::Candidate => candidate_count += 1,
        }

        if let Some(url) = &entry.repo_url {
            if !is_valid_https_repo_url(url) {
                errors.push(ManifestError::InvalidRepoUrl {
                    id: entry.id.clone(),
                    field: "repo_url".to_string(),
                    value: url.clone(),
                });
            }
        }

        if let Some(rev) = &entry.overlay_revision {
            if is_mutable_token(rev) {
                errors.push(ManifestError::MutableIdentifier {
                    id: entry.id.clone(),
                    field: "overlay_revision".to_string(),
                    value: rev.clone(),
                });
            }
        }

        for (field, maybe_sha) in [
            ("commit_sha", &entry.commit_sha),
            ("engine_sha", &entry.engine_sha),
        ] {
            if let Some(sha) = maybe_sha {
                if is_mutable_token(sha) {
                    errors.push(ManifestError::MutableIdentifier {
                        id: entry.id.clone(),
                        field: field.to_string(),
                        value: sha.clone(),
                    });
                } else if !is_valid_hex_digest(sha, 40) {
                    errors.push(ManifestError::InvalidCommitSha {
                        id: entry.id.clone(),
                        field: field.to_string(),
                        value: sha.clone(),
                    });
                }
            }
        }

        for (field, maybe_hash) in [
            ("checkpoint_sha256", &entry.checkpoint_sha256),
            ("index_sha256", &entry.index_sha256),
            ("artifact_manifest_sha256", &entry.artifact_manifest_sha256),
            ("ple_table_sha256", &entry.ple_table_sha256),
            ("adapter_sha256", &entry.adapter_sha256),
            ("loop_weights_sha256", &entry.loop_weights_sha256),
            ("mtp_weights_sha256", &entry.mtp_weights_sha256),
        ] {
            if let Some(hash) = maybe_hash {
                if is_mutable_token(hash) {
                    errors.push(ManifestError::MutableIdentifier {
                        id: entry.id.clone(),
                        field: field.to_string(),
                        value: hash.clone(),
                    });
                } else if !is_valid_hex_digest(hash, 64) {
                    errors.push(ManifestError::InvalidSha256 {
                        id: entry.id.clone(),
                        field: field.to_string(),
                        value: hash.clone(),
                    });
                }
            }
        }

        if let Some(shards) = &entry.shard_sha256s {
            if shards.is_empty() {
                errors.push(ManifestError::EmptyField {
                    id: entry.id.clone(),
                    field: "shard_sha256s".to_string(),
                });
            }
            for (shard_name, hash) in shards {
                if shard_name.trim().is_empty() {
                    errors.push(ManifestError::EmptyField {
                        id: entry.id.clone(),
                        field: "shard_sha256s.<key>".to_string(),
                    });
                } else if is_mutable_token(shard_name) {
                    errors.push(ManifestError::MutableIdentifier {
                        id: entry.id.clone(),
                        field: format!("shard_sha256s[{shard_name}]"),
                        value: shard_name.clone(),
                    });
                }
                if is_mutable_token(hash) {
                    errors.push(ManifestError::MutableIdentifier {
                        id: entry.id.clone(),
                        field: format!("shard_sha256s[{shard_name}]"),
                        value: hash.clone(),
                    });
                } else if !is_valid_hex_digest(hash, 64) {
                    errors.push(ManifestError::InvalidSha256 {
                        id: entry.id.clone(),
                        field: format!("shard_sha256s[{shard_name}]"),
                        value: hash.clone(),
                    });
                }
            }
        }

        for artifact in &entry.local_artifacts {
            if !is_valid_hex_digest(&artifact.sha256, 64) {
                errors.push(ManifestError::InvalidSha256 {
                    id: entry.id.clone(),
                    field: format!("local_artifacts[{}].sha256", artifact.path),
                    value: artifact.sha256.clone(),
                });
                continue;
            }
            if verify_local_files {
                let resolved: PathBuf = {
                    let p = Path::new(&artifact.path);
                    if p.is_absolute() {
                        p.to_path_buf()
                    } else if let Some(dir) = base_dir {
                        dir.join(p)
                    } else {
                        p.to_path_buf()
                    }
                };
                match sha256_file(&resolved) {
                    Ok(actual) => {
                        if actual != artifact.sha256 {
                            errors.push(ManifestError::LocalArtifactHashMismatch {
                                id: entry.id.clone(),
                                path: resolved.display().to_string(),
                                expected: artifact.sha256.clone(),
                                actual,
                            });
                        } else {
                            local_artifacts_verified += 1;
                        }
                    }
                    Err(err) => errors.push(ManifestError::LocalArtifactIo {
                        id: entry.id.clone(),
                        path: resolved.display().to_string(),
                        detail: err.to_string(),
                    }),
                }
            }
        }
    }

    if errors.is_empty() {
        Ok(ManifestReport {
            manifest_id: manifest.manifest_id.clone(),
            schema_version: manifest.schema_version.clone(),
            total_references: manifest.references.len(),
            frozen_count,
            pending_mirror_count,
            candidate_count,
            local_artifacts_verified,
        })
    } else {
        Err(errors)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_entry(id: &str, status: ReferenceStatus) -> ReferenceEntry {
        ReferenceEntry {
            id: id.to_string(),
            role: "test_role".to_string(),
            status,
            repo_url: Some("https://huggingface.co/zenlm/zen7-35b-a3b".to_string()),
            commit_sha: Some("559c0f2e3eee955f94af85ef81b134dd8cc2f8b0".to_string()),
            checkpoint_sha256: Some(
                "ad2f04f577fdaa3ce96df55ea6fef3a41e58783ac04e82ce132a477e52cc632a".to_string(),
            ),
            index_sha256: Some(
                "ad2f04f577fdaa3ce96df55ea6fef3a41e58783ac04e82ce132a477e52cc632a".to_string(),
            ),
            shard_sha256s: None,
            artifact_manifest_sha256: None,
            ple_table_sha256: None,
            ple_tensor_count: Some(137),
            overlay_revision: Some("v7.1-neutral".to_string()),
            adapter_sha256: None,
            quant_config: QuantConfig {
                format: "bf16".to_string(),
                weight_dtype: "bfloat16".to_string(),
                quantizer: None,
                group_size: None,
                ple_dtype: Some("bfloat16".to_string()),
                dense_dtype: Some("bfloat16".to_string()),
                artifact_filename: None,
            },
            loop_weights_sha256: None,
            mtp_weights_sha256: None,
            engine_sha: None,
            backend: "cuda-bf16".to_string(),
            license: "Apache-2.0".to_string(),
            local_artifacts: Vec::new(),
            notes: None,
        }
    }

    #[test]
    fn rejects_mutable_identifiers_and_branch_refs() {
        let mut entry = sample_entry("zen7-latest", ReferenceStatus::Frozen);
        entry.commit_sha = Some("main".to_string());
        entry.repo_url = Some("https://huggingface.co/zenlm/zen7-35b-a3b/tree/main".to_string());

        let manifest = ReferenceManifest {
            schema_version: "1.0.0".to_string(),
            manifest_id: "zen7-test-v1".to_string(),
            created_at: "2026-12-13T04:20:00Z".to_string(),
            description: None,
            references: vec![entry],
        };

        let errs = verify_manifest(&manifest, None, false).unwrap_err();
        assert!(errs.iter().any(|e| matches!(
            e,
            ManifestError::MutableIdentifier { field, .. } if field == "id"
        )));
        assert!(errs.iter().any(|e| matches!(
            e,
            ManifestError::MutableIdentifier { field, .. } if field == "commit_sha"
        )));
        assert!(errs.iter().any(|e| matches!(e, ManifestError::InvalidRepoUrl { .. })));
    }

    #[test]
    fn rejects_fabricated_zero_hashes() {
        let mut entry = sample_entry("zen7-bad-hash", ReferenceStatus::Frozen);
        entry.checkpoint_sha256 = Some("0".repeat(64));

        let manifest = ReferenceManifest {
            schema_version: "1.0.0".to_string(),
            manifest_id: "zen7-test-v1".to_string(),
            created_at: "2026-12-13T04:20:00Z".to_string(),
            description: None,
            references: vec![entry],
        };

        let errs = verify_manifest(&manifest, None, false).unwrap_err();
        assert!(errs.iter().any(|e| matches!(
            e,
            ManifestError::InvalidSha256 { field, .. } if field == "checkpoint_sha256"
        )));
    }

    #[test]
    fn verifies_local_artifact_sha256_on_disk() {
        let dir = tempfile::tempdir().unwrap();
        let artifact_path = dir.path().join("weights.bin");
        std::fs::write(&artifact_path, b"zen7 deterministic checkpoint payload").unwrap();
        let digest = sha256_file(&artifact_path).unwrap();

        let mut entry = sample_entry("zen7-local-check", ReferenceStatus::Frozen);
        entry.local_artifacts.push(LocalArtifact {
            path: "weights.bin".to_string(),
            sha256: digest,
            description: Some("test artifact".to_string()),
        });

        let manifest = ReferenceManifest {
            schema_version: "1.0.0".to_string(),
            manifest_id: "zen7-local-v1".to_string(),
            created_at: "2026-12-13T04:20:00Z".to_string(),
            description: None,
            references: vec![entry],
        };

        let report = verify_manifest(&manifest, Some(dir.path()), true).unwrap();
        assert_eq!(report.local_artifacts_verified, 1);

        // Tamper file and confirm mismatch is caught.
        std::fs::write(&artifact_path, b"corrupted payload").unwrap();
        let errs = verify_manifest(&manifest, Some(dir.path()), true).unwrap_err();
        assert!(errs
            .iter()
            .any(|e| matches!(e, ManifestError::LocalArtifactHashMismatch { .. })));
    }

    #[test]
    fn validates_index_shard_and_artifact_manifest_digests() {
        let mut entry = sample_entry("zen7-digest-check", ReferenceStatus::Frozen);
        entry.index_sha256 = Some("0".repeat(64));
        entry.artifact_manifest_sha256 = Some("placeholder".to_string());
        entry.shard_sha256s = Some(BTreeMap::new());

        let manifest = ReferenceManifest {
            schema_version: "1.0.0".to_string(),
            manifest_id: "zen7-digest-v1".to_string(),
            created_at: "2026-12-15T04:00:00Z".to_string(),
            description: None,
            references: vec![entry],
        };

        let errs = verify_manifest(&manifest, None, false).unwrap_err();
        assert!(errs.iter().any(|e| matches!(
            e,
            ManifestError::InvalidSha256 { field, .. } if field == "index_sha256"
        )));
        assert!(errs.iter().any(|e| matches!(
            e,
            ManifestError::MutableIdentifier { field, .. } if field == "artifact_manifest_sha256"
        )));
        assert!(errs.iter().any(|e| matches!(
            e,
            ManifestError::EmptyField { field, .. } if field == "shard_sha256s"
        )));

        // Non-empty valid shard map and artifact_manifest_sha256 should pass.
        let mut valid = sample_entry("zen7-digest-ok", ReferenceStatus::Frozen);
        let mut shards = BTreeMap::new();
        shards.insert(
            "model-00001-of-00011.safetensors".to_string(),
            "d9a3a102b669ec1be69fb9fd532e4f8dab63a6505240c677ae3a276ab215294c".to_string(),
        );
        valid.shard_sha256s = Some(shards);
        valid.artifact_manifest_sha256 = Some(
            "6b0c781f14e2d46658061a84cedcd3a2ef895e33b41470a882a92eff08a6011d".to_string(),
        );
        let ok_manifest = ReferenceManifest {
            schema_version: "1.0.0".to_string(),
            manifest_id: "zen7-digest-ok-v1".to_string(),
            created_at: "2026-12-15T04:00:00Z".to_string(),
            description: None,
            references: vec![valid],
        };
        verify_manifest(&ok_manifest, None, false).expect("valid digest fields must pass");
    }

    #[test]
    fn deserializes_legacy_entry_without_new_digest_fields() {
        let legacy_json = r#"{
            "schema_version": "1.0.0",
            "manifest_id": "zen7-legacy-v1",
            "created_at": "2026-12-13T04:20:00Z",
            "references": [{
                "id": "zen7-legacy-ref",
                "role": "legacy_role",
                "status": "frozen",
                "repo_url": "https://huggingface.co/zenlm/zen7-35b-a3b-nvfp4",
                "commit_sha": "ab01af3565a7407c1ae0cb217b3bd97802993498",
                "checkpoint_sha256": "ad2f04f577fdaa3ce96df55ea6fef3a41e58783ac04e82ce132a477e52cc632a",
                "ple_table_sha256": null,
                "ple_tensor_count": 138,
                "overlay_revision": "v7.1-neutral",
                "adapter_sha256": null,
                "quant_config": {
                    "format": "nvfp4",
                    "weight_dtype": "fp4_e2m1"
                },
                "loop_weights_sha256": null,
                "mtp_weights_sha256": null,
                "engine_sha": null,
                "backend": "cuda-nvfp4",
                "license": "Apache-2.0"
            }]
        }"#;

        let manifest: ReferenceManifest =
            serde_json::from_str(legacy_json).expect("legacy manifest deserializes");
        assert!(manifest.references[0].index_sha256.is_none());
        assert!(manifest.references[0].shard_sha256s.is_none());
        assert!(manifest.references[0].artifact_manifest_sha256.is_none());
        verify_manifest(&manifest, None, false).expect("legacy manifest verifies cleanly");
    }
}
