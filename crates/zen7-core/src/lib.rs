//! `zen7-core`: Pure-Rust core runtime primitives for Zen 7 (zero Python ML dependencies).
//!
//! Modules:
//! - [`adaptive`]: Phase VI §21 hidden-state confidence probes, Platt/temperature calibration,
//!   and cost-benefit extra-pass recurrence policy.
//! - [`ternary`]: Phase VII §22–§24 1.75 bpp base-3 trit packing (`26B trits + 2B FP16 scale`
//!   per 128 weights), orthogonal `fwht_128`, sensitivity-aware mixed-precision policy table,
//!   and `W_eff = Q(W) + U V^T + S + DeltaW_domain` decomposition.
//! - [`memory_gate`]: Phase II §6 & Phase VIII §25–§26 EngramEdit + MoDE conditional memory
//!   gating with fail-closed namespace authorization, domain-isolation zero-contribution
//!   guarantees, collision detection, and atomic/reversible overlays.
//! - [`router`]: Enso variant routing (`Flagship`, `Mini`, `Coder`, `Cyber`), extreme-context
//!   engine selection, prefix-sticky rendezvous node selection, and deterministic failover.
//! - [`dataset`]: JSONL dataset/alignment schema, calibrated refusal guardrails, and strict
//!   license-provenance validator.

pub mod adaptive;
pub mod dataset;
pub mod memory_gate;
pub mod router;
pub mod ternary;
