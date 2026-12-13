//! `zen7-qual` — 100% Native Rust Zen7 Sovereign Qualification Harness.
//!
//! Covers Phases I (§2, §4), II (§5), III (§12), V (§19), VI (§20), and X (§33–§34)
//! with zero Python runtime dependencies:
//! - [`engine_client`]: Native HTTP client for `hanzo-engine` (`/v1/chat/completions`, `/v1/models`)
//! - [`ablation`]: Arms A–H matrix, corporate bleed & domain isolation detector, factual controls
//! - [`coding`]: 48-sample `merge_intervals` coding gate + tool-calling & JSON schema validator
//! - [`loop_factorial`]: 1/2/3-pass recurrent factorial evaluation (`EqualOutputBudget` & `EqualComputeBudget`)
//! - [`identity`]: Native Rust Zen 7 identity, HIP-0300 MCP, procedure, and capability retention suite
//! - [`stats`]: Deterministic paired bootstrap 95% CI, exact McNemar p-value, Clopper-Pearson zero-failure upper bound
//! - [`ledger`]: Content-addressed Six-State Evidence Ledger JSON with canonical SHA-256 verification

pub mod ablation;
pub mod coding;
pub mod engine_client;
pub mod identity;
pub mod ledger;
pub mod loop_factorial;
pub mod stats;
