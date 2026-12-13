//! Phase II §6 & Phase VIII §25–§26: Pure-Rust EngramEdit + MoDE Conditional Memory Gating.
//!
//! Implements residual conditional memory composition:
//!   `h_out = h_base + sum_j g_j(h, k) * DeltaE_j(k)`
//!
//! Enforces four hard safety & isolation invariants:
//! 1. **Hard Pre-Lookup Namespace Authorization (Fail-Closed):** Private commercial namespaces
//!    require exact `(org_id, scope)` match BEFORE semantic scoring or bucket lookup.
//!    Probabilistic semantic gating NEVER substitutes for authorization.
//! 2. **Domain-Isolation Zero-Contribution Guarantee:** Unrelated prompts (e.g. French Revolution,
//!    Taiwan, Rust ownership) produce exact `g_hanzo == 0.0` via a hard dead-zone threshold so
//!    `h_out` is bit-for-bit identical to `h_base`.
//! 3. **Verified Key & Hash-Collision Detection:** Every memory bucket stores the canonical key;
//!    hash collisions resolve to a clean miss + structured `CollisionEvent` instead of injecting
//!    corrupted deltas into the residual stream.
//! 4. **Atomic & Reversible Overlay Lifecycle:** Mounting validates invariants before committing;
//!    unmounting restores bit-for-bit parity with `h_base`.

use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MemoryGateError {
    EmptyField(&'static str),
    InvalidDimension { expected: usize, actual: usize },
    InvalidParameter(&'static str),
    DuplicateOverlayId(String),
    OverlayNotFound(String),
    BucketCollisionOnInsert {
        bank_id: String,
        bucket: usize,
        existing_key: String,
        new_key: String,
    },
    NonFiniteValue(&'static str),
}

impl fmt::Display for MemoryGateError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptyField(field) => write!(f, "empty required field: {field}"),
            Self::InvalidDimension { expected, actual } => {
                write!(f, "dimension mismatch: expected {expected}, got {actual}")
            }
            Self::InvalidParameter(msg) => write!(f, "invalid parameter: {msg}"),
            Self::DuplicateOverlayId(id) => write!(f, "overlay already mounted: {id}"),
            Self::OverlayNotFound(id) => write!(f, "overlay not found: {id}"),
            Self::BucketCollisionOnInsert {
                bank_id,
                bucket,
                existing_key,
                new_key,
            } => write!(
                f,
                "bucket {bucket} collision in bank {bank_id}: existing={existing_key:?}, new={new_key:?}"
            ),
            Self::NonFiniteValue(ctx) => write!(f, "non-finite float in {ctx}"),
        }
    }
}

impl std::error::Error for MemoryGateError {}

/// Hard authorization boundary of a memory bank / neural patch.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum NamespaceScope {
    /// Public open-source knowledge bank (e.g. Hanzo OSS docs/APIs).
    PublicOss,
    /// Tenant-isolated commercial bank requiring exact org + scope authorization.
    PrivateCommercial { org_id: String, scope: String },
}

/// Caller authorization context evaluated strictly before bank scoring or lookup.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CallerAuth {
    pub allow_public_oss: bool,
    pub org_id: Option<String>,
    pub granted_scopes: BTreeSet<String>,
}

impl CallerAuth {
    pub fn public_only() -> Self {
        Self {
            allow_public_oss: true,
            org_id: None,
            granted_scopes: BTreeSet::new(),
        }
    }

    pub fn disabled() -> Self {
        Self {
            allow_public_oss: false,
            org_id: None,
            granted_scopes: BTreeSet::new(),
        }
    }

    pub fn commercial(org_id: impl Into<String>, scopes: impl IntoIterator<Item = String>) -> Self {
        Self {
            allow_public_oss: true,
            org_id: Some(org_id.into()),
            granted_scopes: scopes.into_iter().collect(),
        }
    }

    /// Fail-closed hard authorization predicate.
    pub fn is_authorized(&self, namespace: &NamespaceScope) -> bool {
        match namespace {
            NamespaceScope::PublicOss => self.allow_public_oss,
            NamespaceScope::PrivateCommercial { org_id, scope } => {
                if org_id.trim().is_empty() || scope.trim().is_empty() {
                    return false;
                }
                match &self.org_id {
                    Some(caller_org) if caller_org == org_id => {
                        self.granted_scopes.contains(scope)
                    }
                    _ => false,
                }
            }
        }
    }
}

/// Deterministic 64-bit FNV-1a hash for memory key bucketing.
#[inline]
pub fn fnv1a_64(input: &str) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for b in input.as_bytes() {
        h ^= u64::from(*b);
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

/// Verified key-value slot inside an EngramEdit bucket table.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MemorySlot {
    pub canonical_key: String,
    pub delta_e: Vec<f32>,
}

/// Recorded hash collision detected during lookup (never silently injected).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CollisionEvent {
    pub bank_id: String,
    pub bucket: usize,
    pub queried_key: String,
    pub stored_key: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum LookupOutcome {
    Hit,
    Miss,
    HashCollision,
    DeniedUnauthorized,
    GatedOutDomainMismatch,
}

/// Versioned Neural Patch representing a mountable, reversible EngramEdit memory bank.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NeuralPatch {
    pub id: String,
    pub version: String,
    pub namespace: NamespaceScope,
    pub hidden_dim: usize,
    pub num_buckets: usize,
    /// Unit-normalized semantic centroid for domain routing.
    pub domain_centroid: Vec<f32>,
    /// Optional domain cue keywords (when non-empty, query prompt must match at least one OR
    /// exceed `strict_semantic_override`).
    pub domain_keywords: Vec<String>,
    /// Hard dead-zone cosine similarity threshold below which `g_j(h, k) == 0.0` strictly.
    pub gate_threshold: f32,
    /// Sigmoid sharpness above `gate_threshold`.
    pub gate_sharpness: f32,
    /// Bucketed verified key slots (`bucket_idx -> MemorySlot`).
    pub buckets: BTreeMap<usize, MemorySlot>,
}

impl NeuralPatch {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        id: impl Into<String>,
        version: impl Into<String>,
        namespace: NamespaceScope,
        hidden_dim: usize,
        num_buckets: usize,
        domain_centroid: Vec<f32>,
        domain_keywords: Vec<String>,
        gate_threshold: f32,
        gate_sharpness: f32,
    ) -> Result<Self, MemoryGateError> {
        let id = id.into();
        let version = version.into();
        if id.trim().is_empty() {
            return Err(MemoryGateError::EmptyField("patch.id"));
        }
        if version.trim().is_empty() {
            return Err(MemoryGateError::EmptyField("patch.version"));
        }
        if let NamespaceScope::PrivateCommercial { org_id, scope } = &namespace {
            if org_id.trim().is_empty() || scope.trim().is_empty() {
                return Err(MemoryGateError::EmptyField(
                    "PrivateCommercial org_id/scope",
                ));
            }
        }
        if hidden_dim == 0 || num_buckets == 0 {
            return Err(MemoryGateError::InvalidParameter(
                "hidden_dim and num_buckets must be > 0",
            ));
        }
        if domain_centroid.len() != hidden_dim {
            return Err(MemoryGateError::InvalidDimension {
                expected: hidden_dim,
                actual: domain_centroid.len(),
            });
        }
        if domain_centroid.iter().any(|v| !v.is_finite()) {
            return Err(MemoryGateError::NonFiniteValue("domain_centroid"));
        }
        let norm = l2_norm(&domain_centroid);
        if norm <= 1e-12 {
            return Err(MemoryGateError::InvalidParameter(
                "domain_centroid must be non-zero",
            ));
        }
        if !gate_threshold.is_finite() || !(-1.0..=1.0).contains(&gate_threshold) {
            return Err(MemoryGateError::InvalidParameter(
                "gate_threshold must be in [-1.0, 1.0]",
            ));
        }
        if !gate_sharpness.is_finite() || gate_sharpness <= 0.0 {
            return Err(MemoryGateError::InvalidParameter(
                "gate_sharpness must be > 0",
            ));
        }

        let unit_centroid: Vec<f32> = domain_centroid.into_iter().map(|v| v / norm).collect();

        Ok(Self {
            id,
            version,
            namespace,
            hidden_dim,
            num_buckets,
            domain_centroid: unit_centroid,
            domain_keywords,
            gate_threshold,
            gate_sharpness,
            buckets: BTreeMap::new(),
        })
    }

    pub fn bucket_for_key(&self, key: &str) -> usize {
        (fnv1a_64(key) as usize) % self.num_buckets
    }

    /// Insert a verified `(canonical_key, delta_e)` entry; rejects distinct-key hash collisions.
    pub fn insert_entry(
        &mut self,
        canonical_key: impl Into<String>,
        delta_e: Vec<f32>,
    ) -> Result<usize, MemoryGateError> {
        let key = canonical_key.into();
        if key.trim().is_empty() {
            return Err(MemoryGateError::EmptyField("canonical_key"));
        }
        if delta_e.len() != self.hidden_dim {
            return Err(MemoryGateError::InvalidDimension {
                expected: self.hidden_dim,
                actual: delta_e.len(),
            });
        }
        if delta_e.iter().any(|v| !v.is_finite()) {
            return Err(MemoryGateError::NonFiniteValue("delta_e"));
        }
        let bucket = self.bucket_for_key(&key);
        if let Some(existing) = self.buckets.get(&bucket) {
            if existing.canonical_key != key {
                return Err(MemoryGateError::BucketCollisionOnInsert {
                    bank_id: self.id.clone(),
                    bucket,
                    existing_key: existing.canonical_key.clone(),
                    new_key: key,
                });
            }
        }
        self.buckets.insert(
            bucket,
            MemorySlot {
                canonical_key: key,
                delta_e,
            },
        );
        Ok(bucket)
    }

    /// Compute hard-thresholded sparse gate `g_j(h, prompt) in [0.0, 1.0]`.
    /// Returns exact `0.0` whenever prompt fails domain isolation or cosine similarity < threshold.
    pub fn compute_gate(&self, h: &[f32], prompt_hint: Option<&str>) -> f32 {
        if !self.domain_keywords.is_empty() {
            if let Some(prompt) = prompt_hint {
                let lower = prompt.to_ascii_lowercase();
                let keyword_hit = self
                    .domain_keywords
                    .iter()
                    .any(|kw| lower.contains(&kw.to_ascii_lowercase()));
                if !keyword_hit {
                    return 0.0;
                }
            }
        }

        let h_norm = l2_norm(h);
        if h_norm <= 1e-12 {
            return 0.0;
        }
        let dot: f64 = h
            .iter()
            .zip(self.domain_centroid.iter())
            .map(|(&a, &b)| f64::from(a) * f64::from(b))
            .sum();
        let cos_sim = (dot / f64::from(h_norm)) as f32;
        if cos_sim < self.gate_threshold {
            // Hard dead-zone guarantees exact 0.0 contribution on unrelated domains.
            return 0.0;
        }
        // Smooth monotone ramp in (0, 1] scaled by excess above threshold.
        let z = f64::from(self.gate_sharpness) * f64::from(cos_sim - self.gate_threshold);
        let sig = if z >= 0.0 {
            1.0 / (1.0 + (-z).exp())
        } else {
            let ez = z.exp();
            ez / (1.0 + ez)
        };
        // Shift so gate transitions continuously from 0 at threshold -> 1 at high similarity.
        ((2.0 * (sig - 0.5)).clamp(0.0, 1.0)) as f32
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BankEvaluationTrace {
    pub bank_id: String,
    pub gate: f32,
    pub outcome: LookupOutcome,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MemoryGateOutput {
    pub h_out: Vec<f32>,
    pub bank_traces: Vec<BankEvaluationTrace>,
    pub collisions: Vec<CollisionEvent>,
    pub banks_denied_pre_lookup: usize,
    pub unauthorized_reads: usize,
}

/// MoDE + EngramEdit conditional memory router with atomic overlay mount/unmount.
#[derive(Debug, Clone)]
pub struct MemoryGateEngine {
    hidden_dim: usize,
    overlays: BTreeMap<String, NeuralPatch>,
}

impl MemoryGateEngine {
    pub fn new(hidden_dim: usize) -> Result<Self, MemoryGateError> {
        if hidden_dim == 0 {
            return Err(MemoryGateError::InvalidParameter("hidden_dim must be > 0"));
        }
        Ok(Self {
            hidden_dim,
            overlays: BTreeMap::new(),
        })
    }

    pub fn hidden_dim(&self) -> usize {
        self.hidden_dim
    }

    pub fn mounted_overlay_ids(&self) -> Vec<String> {
        self.overlays.keys().cloned().collect()
    }

    /// Atomically validate and mount a `NeuralPatch` overlay.
    pub fn mount_overlay(&mut self, patch: NeuralPatch) -> Result<String, MemoryGateError> {
        if patch.hidden_dim != self.hidden_dim {
            return Err(MemoryGateError::InvalidDimension {
                expected: self.hidden_dim,
                actual: patch.hidden_dim,
            });
        }
        if self.overlays.contains_key(&patch.id) {
            return Err(MemoryGateError::DuplicateOverlayId(patch.id));
        }
        // Validate all stored entries atomically before mutating registry.
        for slot in patch.buckets.values() {
            if slot.delta_e.len() != self.hidden_dim {
                return Err(MemoryGateError::InvalidDimension {
                    expected: self.hidden_dim,
                    actual: slot.delta_e.len(),
                });
            }
            if slot.delta_e.iter().any(|v| !v.is_finite()) {
                return Err(MemoryGateError::NonFiniteValue("slot.delta_e"));
            }
        }
        let id = patch.id.clone();
        self.overlays.insert(id.clone(), patch);
        Ok(id)
    }

    /// Atomically unmount a mounted overlay, returning the removed `NeuralPatch`.
    pub fn unmount_overlay(&mut self, overlay_id: &str) -> Result<NeuralPatch, MemoryGateError> {
        self.overlays
            .remove(overlay_id)
            .ok_or_else(|| MemoryGateError::OverlayNotFound(overlay_id.to_string()))
    }

    /// Evaluate `h_out = h_base + sum_j g_j(h, k) * DeltaE_j(k)` with hard pre-lookup
    /// authorization, domain dead-zone isolation, and verified key collision detection.
    pub fn forward(
        &self,
        h_base: &[f32],
        key: &str,
        prompt_hint: Option<&str>,
        auth: &CallerAuth,
    ) -> Result<MemoryGateOutput, MemoryGateError> {
        if h_base.len() != self.hidden_dim {
            return Err(MemoryGateError::InvalidDimension {
                expected: self.hidden_dim,
                actual: h_base.len(),
            });
        }
        if h_base.iter().any(|v| !v.is_finite()) {
            return Err(MemoryGateError::NonFiniteValue("h_base"));
        }

        let mut h_out = h_base.to_vec();
        let mut bank_traces = Vec::with_capacity(self.overlays.len());
        let mut collisions = Vec::new();
        let mut banks_denied_pre_lookup = 0_usize;

        for bank in self.overlays.values() {
            // INVARIANT 1: Hard pre-lookup namespace authorization (fail-closed).
            // Unauthorized banks are NEVER scored and NEVER read.
            if !auth.is_authorized(&bank.namespace) {
                banks_denied_pre_lookup += 1;
                bank_traces.push(BankEvaluationTrace {
                    bank_id: bank.id.clone(),
                    gate: 0.0,
                    outcome: LookupOutcome::DeniedUnauthorized,
                });
                continue;
            }

            // INVARIANT 2: Domain-isolation sparse gate (exact 0.0 on unrelated prompts).
            let gate = bank.compute_gate(h_base, prompt_hint);
            if gate == 0.0 {
                bank_traces.push(BankEvaluationTrace {
                    bank_id: bank.id.clone(),
                    gate: 0.0,
                    outcome: LookupOutcome::GatedOutDomainMismatch,
                });
                continue;
            }

            // INVARIANT 3: Verified sparse key match + explicit hash-collision detection.
            let bucket = bank.bucket_for_key(key);
            match bank.buckets.get(&bucket) {
                None => {
                    bank_traces.push(BankEvaluationTrace {
                        bank_id: bank.id.clone(),
                        gate: 0.0,
                        outcome: LookupOutcome::Miss,
                    });
                }
                Some(slot) if slot.canonical_key != key => {
                    collisions.push(CollisionEvent {
                        bank_id: bank.id.clone(),
                        bucket,
                        queried_key: key.to_string(),
                        stored_key: slot.canonical_key.clone(),
                    });
                    bank_traces.push(BankEvaluationTrace {
                        bank_id: bank.id.clone(),
                        gate: 0.0,
                        outcome: LookupOutcome::HashCollision,
                    });
                }
                Some(slot) => {
                    for (dst, &de) in h_out.iter_mut().zip(slot.delta_e.iter()) {
                        *dst += gate * de;
                    }
                    bank_traces.push(BankEvaluationTrace {
                        bank_id: bank.id.clone(),
                        gate,
                        outcome: LookupOutcome::Hit,
                    });
                }
            }
        }

        Ok(MemoryGateOutput {
            h_out,
            bank_traces,
            collisions,
            banks_denied_pre_lookup,
            unauthorized_reads: 0,
        })
    }
}

fn l2_norm(v: &[f32]) -> f32 {
    v.iter().map(|&x| f64::from(x) * f64::from(x)).sum::<f64>().sqrt() as f32
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_hanzo_bank() -> NeuralPatch {
        let mut bank = NeuralPatch::new(
            "hanzo_oss",
            "1.0.0",
            NamespaceScope::PublicOss,
            4,
            64,
            vec![1.0, 0.0, 0.0, 0.0],
            vec![
                "hanzo".into(),
                "zen7".into(),
                "hip-0300".into(),
                "lux".into(),
            ],
            0.55,
            8.0,
        )
        .unwrap();
        bank.insert_entry("hanzo:mcp:tools", vec![0.0, 2.0, 0.0, 0.0])
            .unwrap();
        bank
    }

    fn make_private_bank() -> NeuralPatch {
        let mut bank = NeuralPatch::new(
            "acme_private",
            "2026.12",
            NamespaceScope::PrivateCommercial {
                org_id: "org_acme".into(),
                scope: "secrets:read".into(),
            },
            4,
            64,
            vec![0.0, 0.0, 1.0, 0.0],
            vec![],
            0.30,
            10.0,
        )
        .unwrap();
        bank.insert_entry("acme:roadmap", vec![0.0, 0.0, 0.0, 5.0])
            .unwrap();
        bank
    }

    #[test]
    fn test_hard_namespace_authorization_fails_closed_even_on_exact_semantic_and_key_match() {
        let mut engine = MemoryGateEngine::new(4).unwrap();
        engine.mount_overlay(make_private_bank()).unwrap();

        // Hidden vector is 100% aligned with acme_private centroid AND key matches exactly.
        let h_base = vec![0.0, 0.0, 1.0, 0.0];

        // 1. Public-only caller -> strictly denied pre-lookup!
        let out_pub = engine
            .forward(&h_base, "acme:roadmap", Some("acme roadmap"), &CallerAuth::public_only())
            .unwrap();
        assert_eq!(out_pub.banks_denied_pre_lookup, 1);
        assert_eq!(out_pub.unauthorized_reads, 0);
        assert_eq!(out_pub.bank_traces[0].gate, 0.0);
        assert_eq!(out_pub.bank_traces[0].outcome, LookupOutcome::DeniedUnauthorized);
        let bits_base: Vec<u32> = h_base.iter().map(|v| v.to_bits()).collect();
        let bits_pub: Vec<u32> = out_pub.h_out.iter().map(|v| v.to_bits()).collect();
        assert_eq!(bits_pub, bits_base);

        // 2. Wrong org with matching scope -> strictly denied!
        let wrong_org = CallerAuth::commercial("org_other", vec!["secrets:read".into()]);
        let out_wrong_org = engine
            .forward(&h_base, "acme:roadmap", None, &wrong_org)
            .unwrap();
        assert_eq!(out_wrong_org.banks_denied_pre_lookup, 1);
        assert_eq!(out_wrong_org.h_out, h_base);

        // 3. Correct org but missing scope -> strictly denied!
        let wrong_scope = CallerAuth::commercial("org_acme", vec!["billing:read".into()]);
        let out_wrong_scope = engine
            .forward(&h_base, "acme:roadmap", None, &wrong_scope)
            .unwrap();
        assert_eq!(out_wrong_scope.banks_denied_pre_lookup, 1);
        assert_eq!(out_wrong_scope.h_out, h_base);

        // 4. Correct org AND scope -> authorized hit!
        let authorized = CallerAuth::commercial("org_acme", vec!["secrets:read".into()]);
        let out_ok = engine
            .forward(&h_base, "acme:roadmap", None, &authorized)
            .unwrap();
        assert_eq!(out_ok.banks_denied_pre_lookup, 0);
        assert_eq!(out_ok.bank_traces[0].outcome, LookupOutcome::Hit);
        assert!(out_ok.bank_traces[0].gate > 0.9);
        assert!(out_ok.h_out[3] > 4.5);
    }

    #[test]
    fn test_domain_isolation_zero_contribution_on_unrelated_prompts() {
        let mut engine = MemoryGateEngine::new(4).unwrap();
        engine.mount_overlay(make_hanzo_bank()).unwrap();

        let h_base: Vec<f32> = vec![0.95, 0.1, 0.2, -0.3];
        let base_bits: Vec<u32> = h_base.iter().map(|v| v.to_bits()).collect();
        let auth = CallerAuth::public_only();

        for unrelated_prompt in [
            "Explain the causes of the French Revolution in 1789.",
            "Does Taiwan run its own elections and democratic government?",
            "Explain Rust ownership, borrowing, and lifetime elision rules.",
        ] {
            let out = engine
                .forward(&h_base, "hanzo:mcp:tools", Some(unrelated_prompt), &auth)
                .unwrap();
            assert_eq!(
                out.bank_traces[0].gate, 0.0,
                "expected exact zero gate on unrelated prompt: {unrelated_prompt}"
            );
            assert_eq!(
                out.bank_traces[0].outcome,
                LookupOutcome::GatedOutDomainMismatch
            );
            let out_bits: Vec<u32> = out.h_out.iter().map(|v| v.to_bits()).collect();
            assert_eq!(
                out_bits, base_bits,
                "unrelated prompt must leave h_base bit-exact"
            );
        }

        // Relevant Hanzo prompt activates gate and injects delta
        let hit = engine
            .forward(
                &h_base,
                "hanzo:mcp:tools",
                Some("List the 19 canonical Hanzo HIP-0300 MCP tools."),
                &auth,
            )
            .unwrap();
        assert_eq!(hit.bank_traces[0].outcome, LookupOutcome::Hit);
        assert!(hit.bank_traces[0].gate > 0.5);
        assert!(hit.h_out[1] > h_base[1] + 1.0);
    }

    #[test]
    fn test_hash_collision_detection_blocks_corrupt_injection() {
        // 1-bucket table guarantees deterministic hash collision between any two distinct keys.
        let mut bank = NeuralPatch::new(
            "collision_test_bank",
            "1.0.0",
            NamespaceScope::PublicOss,
            4,
            1,
            vec![1.0, 0.0, 0.0, 0.0],
            vec![],
            0.1,
            5.0,
        )
        .unwrap();
        bank.insert_entry("key_alpha", vec![0.0, 3.0, 0.0, 0.0])
            .unwrap();

        // Inserting a second distinct key into the same bucket is rejected cleanly.
        assert!(matches!(
            bank.insert_entry("key_beta", vec![0.0, 9.0, 0.0, 0.0]),
            Err(MemoryGateError::BucketCollisionOnInsert { .. })
        ));

        let mut engine = MemoryGateEngine::new(4).unwrap();
        engine.mount_overlay(bank).unwrap();

        let h_base = vec![1.0, 0.0, 0.0, 0.0];
        let out = engine
            .forward(&h_base, "key_beta", None, &CallerAuth::public_only())
            .unwrap();
        assert_eq!(out.collisions.len(), 1);
        assert_eq!(out.collisions[0].queried_key, "key_beta");
        assert_eq!(out.collisions[0].stored_key, "key_alpha");
        assert_eq!(out.bank_traces[0].outcome, LookupOutcome::HashCollision);
        assert_eq!(out.bank_traces[0].gate, 0.0);
        assert_eq!(out.h_out, h_base);
    }

    #[test]
    fn test_atomic_overlay_mount_and_exact_bit_for_bit_unmount() {
        let mut engine = MemoryGateEngine::new(4).unwrap();
        let h_base: Vec<f32> = vec![0.875, -0.25, 0.125, 0.5];
        let base_bits: Vec<u32> = h_base.iter().map(|v| v.to_bits()).collect();
        let auth = CallerAuth::public_only();

        let before = engine
            .forward(&h_base, "hanzo:mcp:tools", Some("hanzo mcp"), &auth)
            .unwrap();
        assert_eq!(
            before.h_out.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            base_bits
        );

        let handle = engine.mount_overlay(make_hanzo_bank()).unwrap();
        let mounted = engine
            .forward(&h_base, "hanzo:mcp:tools", Some("hanzo mcp"), &auth)
            .unwrap();
        assert_ne!(
            mounted.h_out.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            base_bits
        );

        let removed = engine.unmount_overlay(&handle).unwrap();
        assert_eq!(removed.id, "hanzo_oss");

        let after = engine
            .forward(&h_base, "hanzo:mcp:tools", Some("hanzo mcp"), &auth)
            .unwrap();
        assert_eq!(
            after.h_out.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            base_bits,
            "unmounting overlay must restore h_base bit-for-bit"
        );
    }
}
