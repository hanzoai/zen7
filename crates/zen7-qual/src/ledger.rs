//! Phases I §2 & X §34 — Content-Addressed Six-State Evidence Ledger JSON.
//!
//! Records the six qualification states (`source_merged`, `manual_qualification`,
//! `native_ci_qualified`, `release_authorization`, `deployed`, `live_acceptance_verified`),
//! full artifact provenance (`checkpoint_sha256`, `engine_sha`, `ple_sha256`,
//! `overlay_revision`, `adapter_sha256`, `loop_passes`, `precision`, `hardware_backend`),
//! `per_item_receipts`, `stats`, and a canonical SHA-256 content digest `ledger_sha256`.

use crate::ablation::Precision;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::fs;
use std::path::Path;
use std::time::{SystemTime, UNIX_EPOCH};
use thiserror::Error;

pub const LEDGER_SCHEMA_VERSION: &str = "zen7.evidence_ledger.v1";

#[derive(Debug, Error)]
pub enum LedgerError {
    #[error("failed to serialize canonical ledger payload: {0}")]
    Serialization(#[from] serde_json::Error),
    #[error("I/O error reading or writing ledger: {0}")]
    Io(#[from] std::io::Error),
    #[error("ledger validation failed: {0}")]
    Validation(String),
}

/// Per-item evaluation receipt stored inside an [`EvidenceLedger`].
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ItemReceipt {
    pub item_id: String,
    pub suite: String,
    pub passed: bool,
    pub score: f64,
    pub latency_ms: f64,
    pub ttft_ms: f64,
    pub prompt_tokens: u64,
    pub completion_tokens: u64,
    pub reasoning_tokens: u64,
    pub output_sha256: String,
    #[serde(default)]
    pub notes: Vec<String>,
}

/// Content-addressed Six-State Evidence Ledger (Phases I §2 & X §34).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct EvidenceLedger {
    pub schema_version: String,
    pub created_at_unix_s: u64,

    // --- Six Qualification States ---
    pub source_merged: bool,
    pub manual_qualification: bool,
    pub native_ci_qualified: bool,
    pub release_authorization: bool,
    pub deployed: bool,
    pub live_acceptance_verified: bool,

    // --- Provenance & Execution Environment ---
    pub checkpoint_sha256: String,
    pub engine_sha: String,
    pub ple_sha256: String,
    pub overlay_revision: String,
    pub adapter_sha256: String,
    pub loop_passes: u8,
    pub precision: Precision,
    pub hardware_backend: String,

    // --- Evidence Receipts & Summary Statistics ---
    pub per_item_receipts: Vec<ItemReceipt>,
    pub stats: Value,

    // --- Canonical SHA-256 Digest Over All Fields Above ---
    pub ledger_sha256: String,
}

/// Provenance inputs required to construct a fresh [`EvidenceLedger`].
#[derive(Debug, Clone)]
pub struct LedgerProvenance {
    pub checkpoint_sha256: String,
    pub engine_sha: String,
    pub ple_sha256: String,
    pub overlay_revision: String,
    pub adapter_sha256: String,
    pub loop_passes: u8,
    pub precision: Precision,
    pub hardware_backend: String,
}

impl Default for LedgerProvenance {
    fn default() -> Self {
        Self {
            checkpoint_sha256: "unverified".to_string(),
            engine_sha: "unknown".to_string(),
            ple_sha256: "unknown".to_string(),
            overlay_revision: "none".to_string(),
            adapter_sha256: "none".to_string(),
            loop_passes: 1,
            precision: Precision::Bf16,
            hardware_backend: "local".to_string(),
        }
    }
}

/// Compute lowercase hex SHA-256 digest of an arbitrary UTF-8 string.
pub fn sha256_hex(input: impl AsRef<[u8]>) -> String {
    let mut hasher = Sha256::new();
    hasher.update(input.as_ref());
    let digest = hasher.finalize();
    let mut out = String::with_capacity(64);
    for b in digest {
        use std::fmt::Write as _;
        let _ = write!(&mut out, "{b:02x}");
    }
    out
}

/// Recursively canonicalize any [`serde_json::Value`] for hashing:
/// - All object keys sorted in deterministic lexicographical order.
/// - Non-integer IEEE-754 floats formatted to 12 decimal digits in scientific notation
///   (with `-0.0` normalized to `0.0`) so canonical SHA-256 digests are immune to 1-ULP
///   decimal parser/formatter drift across JSON implementations.
fn canonicalize_value(val: &Value) -> Value {
    match val {
        Value::Object(map) => {
            let mut sorted: BTreeMap<String, Value> = BTreeMap::new();
            for (k, v) in map {
                sorted.insert(k.clone(), canonicalize_value(v));
            }
            let mut out = Map::with_capacity(sorted.len());
            for (k, v) in sorted {
                out.insert(k, v);
            }
            Value::Object(out)
        }
        Value::Array(items) => Value::Array(items.iter().map(canonicalize_value).collect()),
        Value::Number(num) => {
            if num.is_i64() || num.is_u64() {
                Value::Number(num.clone())
            } else if let Some(f) = num.as_f64() {
                let norm = if f == 0.0 { 0.0 } else { f };
                Value::String(format!("f64:{norm:.12e}"))
            } else {
                Value::Number(num.clone())
            }
        }
        other => other.clone(),
    }
}

impl EvidenceLedger {
    /// Create a new unsealed ledger initialized with all six states set to `false`, then seal it.
    pub fn new(
        provenance: LedgerProvenance,
        per_item_receipts: Vec<ItemReceipt>,
        stats: Value,
    ) -> Result<Self, LedgerError> {
        let now = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0);
        let mut ledger = Self {
            schema_version: LEDGER_SCHEMA_VERSION.to_string(),
            created_at_unix_s: now,
            source_merged: false,
            manual_qualification: false,
            native_ci_qualified: false,
            release_authorization: false,
            deployed: false,
            live_acceptance_verified: false,
            checkpoint_sha256: provenance.checkpoint_sha256,
            engine_sha: provenance.engine_sha,
            ple_sha256: provenance.ple_sha256,
            overlay_revision: provenance.overlay_revision,
            adapter_sha256: provenance.adapter_sha256,
            loop_passes: provenance.loop_passes,
            precision: provenance.precision,
            hardware_backend: provenance.hardware_backend,
            per_item_receipts,
            stats,
            ledger_sha256: String::new(),
        };
        ledger.seal()?;
        Ok(ledger)
    }

    /// Serialize the canonical (sorted-key, digest-excluded) JSON bytes hashed by [`Self::compute_canonical_sha256`].
    pub fn canonical_json_bytes(&self) -> Result<Vec<u8>, LedgerError> {
        let mut value = serde_json::to_value(self)?;
        if let Some(obj) = value.as_object_mut() {
            obj.remove("ledger_sha256");
        }
        let canonical = canonicalize_value(&value);
        Ok(serde_json::to_vec(&canonical)?)
    }

    /// Compute the deterministic canonical SHA-256 digest of this ledger (excluding `ledger_sha256`).
    pub fn compute_canonical_sha256(&self) -> Result<String, LedgerError> {
        let bytes = self.canonical_json_bytes()?;
        Ok(sha256_hex(bytes))
    }

    /// Recompute and stamp `self.ledger_sha256`.
    pub fn seal(&mut self) -> Result<&str, LedgerError> {
        if !(1..=3).contains(&self.loop_passes) {
            return Err(LedgerError::Validation(format!(
                "invalid loop_passes {}: expected 1..=3",
                self.loop_passes
            )));
        }
        self.ledger_sha256 = self.compute_canonical_sha256()?;
        Ok(&self.ledger_sha256)
    }

    /// Verify that `self.ledger_sha256` matches the canonical SHA-256 of the ledger body.
    pub fn verify(&self) -> Result<bool, LedgerError> {
        if self.ledger_sha256.len() != 64 {
            return Ok(false);
        }
        let expected = self.compute_canonical_sha256()?;
        Ok(self.ledger_sha256 == expected)
    }

    /// Return the highest satisfied qualification state name in order.
    pub fn highest_reached_stage(&self) -> &'static str {
        if self.live_acceptance_verified {
            "live_acceptance_verified"
        } else if self.deployed {
            "deployed"
        } else if self.release_authorization {
            "release_authorization"
        } else if self.native_ci_qualified {
            "native_ci_qualified"
        } else if self.manual_qualification {
            "manual_qualification"
        } else if self.source_merged {
            "source_merged"
        } else {
            "unqualified"
        }
    }

    /// Enforce monotonic qualification readiness: release authorization requires all prior states.
    pub fn is_state_chain_monotonic(&self) -> bool {
        let states = [
            self.source_merged,
            self.manual_qualification,
            self.native_ci_qualified,
            self.release_authorization,
            self.deployed,
            self.live_acceptance_verified,
        ];
        let mut seen_false = false;
        for s in states {
            if !s {
                seen_false = true;
            } else if seen_false {
                return false;
            }
        }
        true
    }

    pub fn to_json_pretty(&self) -> Result<String, LedgerError> {
        Ok(serde_json::to_string_pretty(self)?)
    }

    pub fn from_json_str(raw: &str) -> Result<Self, LedgerError> {
        Ok(serde_json::from_str(raw)?)
    }

    pub fn save_to_file(&self, path: impl AsRef<Path>) -> Result<(), LedgerError> {
        if let Some(parent) = path.as_ref().parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)?;
            }
        }
        let content = self.to_json_pretty()?;
        fs::write(path, format!("{content}\n"))?;
        Ok(())
    }

    pub fn load_from_file(path: impl AsRef<Path>) -> Result<Self, LedgerError> {
        let raw = fs::read_to_string(path)?;
        Self::from_json_str(&raw)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn ledger_canonical_sha256_roundtrip_and_tamper_detection() {
        let prov = LedgerProvenance {
            checkpoint_sha256: sha256_hex("checkpoint-v20261207"),
            engine_sha: "e45bb9529".to_string(),
            ple_sha256: "c7311d67abcdef0123456789".to_string(),
            overlay_revision: "overlay-r14".to_string(),
            adapter_sha256: sha256_hex("adapter-v1"),
            loop_passes: 3,
            precision: Precision::Nvfp4,
            hardware_backend: "apple-m4-max-metal".to_string(),
        };
        let receipts = vec![ItemReceipt {
            item_id: "fact_middlemarch".to_string(),
            suite: "ablation".to_string(),
            passed: true,
            score: 1.0,
            latency_ms: 42.5,
            ttft_ms: 11.2,
            prompt_tokens: 16,
            completion_tokens: 20,
            reasoning_tokens: 0,
            output_sha256: sha256_hex("George Eliot"),
            notes: vec![],
        }];
        let mut ledger = EvidenceLedger::new(
            prov,
            receipts,
            json!({"bleed_rate": 0.0, "clopper_pearson_upper": 0.0037237}),
        )
        .expect("ledger created");

        ledger.source_merged = true;
        ledger.manual_qualification = true;
        ledger.native_ci_qualified = true;
        ledger.seal().expect("sealed");

        assert!(ledger.is_state_chain_monotonic());
        assert_eq!(ledger.highest_reached_stage(), "native_ci_qualified");
        assert!(ledger.verify().expect("verify ok"));

        // JSON round-trip preserves exact digest
        let serialized = ledger.to_json_pretty().expect("serialize ok");
        let parsed = EvidenceLedger::from_json_str(&serialized).expect("parse ok");
        assert_eq!(ledger, parsed);
        assert!(parsed.verify().expect("roundtrip verify ok"));

        // Tampering with any field breaks verification
        let mut tampered = parsed;
        tampered.release_authorization = true;
        assert!(!tampered.verify().expect("tamper detected"));

        // Non-monotonic state chain is flagged
        tampered.live_acceptance_verified = true;
        assert!(!tampered.is_state_chain_monotonic());
    }
}
