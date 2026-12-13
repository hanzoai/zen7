//! Pure-Rust Enso Model/Variant Router, Extreme-Context Engine Selector,
//! Prefix-Sticky Rendezvous Node Selection, and Automatic Failover.
//!
//! Replaces `enso_router.py` with zero Python dependencies.

use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;
use std::fmt;

pub const CTX_32K: usize = 32_768;
pub const CTX_256K: usize = 262_144;
pub const CTX_4M: usize = 4_194_304;
pub const CTX_10M: usize = 10_485_760;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RouterError {
    CyberAuthorizationRequired,
    NoHealthyNode { variant: Zen7Variant, required_memory_gb: u32 },
    EmptyCluster,
}

impl fmt::Display for RouterError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::CyberAuthorizationRequired => {
                write!(f, "Zen 7 Cyber variant requires explicit cyber_authorized=true")
            }
            Self::NoHealthyNode {
                variant,
                required_memory_gb,
            } => write!(
                f,
                "no healthy node available for {variant:?} requiring {required_memory_gb} GB RAM"
            ),
            Self::EmptyCluster => write!(f, "cluster node pool is empty"),
        }
    }
}

impl std::error::Error for RouterError {}

/// Canonical Zen 7 deployable model variants.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum Zen7Variant {
    /// Flagship 35B-A3B MoDE (`zenlm/zen7-35b-a3b`).
    Flagship,
    /// Ternary 1.75 bpp compressed 35B-A3B (`zenlm/zen7-mini`).
    Mini,
    /// Specialized agentic software engineering MoDE (`zenlm/zen7-coder`).
    Coder,
    /// Authorized defensive cybersecurity MoDE (`zenlm/zen7-cyber`, fail-closed).
    Cyber,
}

impl Zen7Variant {
    pub fn model_id(self) -> &'static str {
        match self {
            Self::Flagship => "zenlm/zen7-35b-a3b",
            Self::Mini => "zenlm/zen7-mini",
            Self::Coder => "zenlm/zen7-coder",
            Self::Cyber => "zenlm/zen7-cyber",
        }
    }

    pub fn min_memory_gb(self) -> u32 {
        match self {
            Self::Flagship => 32,
            Self::Mini => 12,
            Self::Coder => 32,
            Self::Cyber => 32,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum QueryDomain {
    General,
    Coding,
    Math,
    ToolUse,
    LongContext,
    CyberDefense,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Difficulty {
    Easy,
    Medium,
    Hard,
    Frontier,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RoutingRequest {
    pub prompt_tokens: usize,
    pub domain: QueryDomain,
    pub difficulty: Difficulty,
    pub edge_low_memory: bool,
    pub prefer_low_latency: bool,
    pub max_memory_gb: Option<u32>,
    /// Explicit fail-closed authorization required before routing to `Zen7Variant::Cyber`.
    pub cyber_authorized: bool,
    /// Stable prefix key (e.g. system prompt + repo/session prefix hash) for KV-cache stickiness.
    pub prefix_key: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ContextEngine {
    DenseQsa,
    HierarchicalLsaQsa,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ContextEnginePlan {
    pub engine: ContextEngine,
    pub yarn_factor: f32,
    pub duo_attention: bool,
    pub dflash2_enabled: bool,
    pub kv_tier: &'static str,
}

/// Deterministic extreme-context policy from 0 through 10M tokens (ported from `enso_router.py`).
pub fn select_context_engine(prompt_tokens: usize, loop_depth: usize) -> ContextEnginePlan {
    if prompt_tokens <= CTX_32K {
        ContextEnginePlan {
            engine: ContextEngine::DenseQsa,
            yarn_factor: 1.0,
            duo_attention: false,
            dflash2_enabled: true,
            kv_tier: if loop_depth > 1 {
                "delta_int8_gpu"
            } else {
                "bf16_gpu"
            },
        }
    } else if prompt_tokens <= CTX_256K {
        ContextEnginePlan {
            engine: ContextEngine::HierarchicalLsaQsa,
            yarn_factor: 1.0,
            duo_attention: false,
            dflash2_enabled: false,
            kv_tier: if loop_depth > 1 {
                "delta_int8_gpu"
            } else {
                "int8_gpu"
            },
        }
    } else if prompt_tokens <= CTX_4M {
        ContextEnginePlan {
            engine: ContextEngine::HierarchicalLsaQsa,
            yarn_factor: 16.0,
            duo_attention: true,
            dflash2_enabled: false,
            kv_tier: "q4_gpu",
        }
    } else {
        ContextEnginePlan {
            engine: ContextEngine::HierarchicalLsaQsa,
            yarn_factor: 40.0,
            duo_attention: true,
            dflash2_enabled: false,
            kv_tier: "q4_ssd_tiered",
        }
    }
}

/// Select the canonical Zen 7 variant (`Flagship` / `Mini` / `Coder` / `Cyber`).
pub fn select_variant(req: &RoutingRequest) -> Result<Zen7Variant, RouterError> {
    if req.domain == QueryDomain::CyberDefense {
        if !req.cyber_authorized {
            return Err(RouterError::CyberAuthorizationRequired);
        }
        return Ok(Zen7Variant::Cyber);
    }

    if let Some(cap) = req.max_memory_gb {
        if cap < Zen7Variant::Flagship.min_memory_gb() {
            return Ok(Zen7Variant::Mini);
        }
    }
    if req.edge_low_memory || (req.prefer_low_latency && req.difficulty == Difficulty::Easy) {
        return Ok(Zen7Variant::Mini);
    }

    match req.domain {
        QueryDomain::Coding | QueryDomain::ToolUse => Ok(Zen7Variant::Coder),
        QueryDomain::General | QueryDomain::Math | QueryDomain::LongContext => {
            Ok(Zen7Variant::Flagship)
        }
        QueryDomain::CyberDefense => unreachable!("handled above"),
    }
}

/// Inference serving node in a `hanzo-engine` cluster.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ClusterNode {
    pub id: String,
    pub endpoint: String,
    pub supported_variants: BTreeSet<Zen7Variant>,
    pub memory_gb: u32,
    pub healthy: bool,
    /// Current utilization ratio in `[0.0, 1.0]`.
    pub load_ratio: f32,
    pub supports_prefix_cache: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RouteDecision {
    pub variant: Zen7Variant,
    pub model_id: &'static str,
    pub loop_depth: usize,
    pub context_plan: ContextEnginePlan,
    pub primary_sticky_node_id: String,
    pub selected_node_id: String,
    pub selected_endpoint: String,
    pub failover_triggered: bool,
    pub skipped_nodes: Vec<String>,
}

/// Deterministic 64-bit rendezvous hash score for `(prefix_key, node_id)`.
fn rendezvous_score(prefix_key: &str, node_id: &str) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for b in prefix_key
        .as_bytes()
        .iter()
        .chain(std::iter::once(&0xFF_u8))
        .chain(node_id.as_bytes().iter())
    {
        h ^= u64::from(*b);
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    // SplitMix64 finalizer for uniform bit avalanche.
    h ^= h >> 30;
    h = h.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    h ^= h >> 27;
    h = h.wrapping_mul(0x94d0_49bb_1331_11eb);
    h ^ (h >> 31)
}

/// Enso cluster router combining variant selection, context engine routing,
/// prefix-sticky HRW node selection, and deterministic failover.
#[derive(Debug, Clone)]
pub struct EnsoRouter {
    nodes: Vec<ClusterNode>,
    max_load_ratio: f32,
}

impl EnsoRouter {
    pub fn new(nodes: Vec<ClusterNode>, max_load_ratio: f32) -> Result<Self, RouterError> {
        if nodes.is_empty() {
            return Err(RouterError::EmptyCluster);
        }
        Ok(Self {
            nodes,
            max_load_ratio: max_load_ratio.clamp(0.1, 1.0),
        })
    }

    pub fn set_node_health(&mut self, node_id: &str, healthy: bool) -> bool {
        if let Some(node) = self.nodes.iter_mut().find(|n| n.id == node_id) {
            node.healthy = healthy;
            true
        } else {
            false
        }
    }

    pub fn set_node_load(&mut self, node_id: &str, load_ratio: f32) -> bool {
        if let Some(node) = self.nodes.iter_mut().find(|n| n.id == node_id) {
            node.load_ratio = load_ratio.clamp(0.0, 1.0);
            true
        } else {
            false
        }
    }

    pub fn route(&self, req: &RoutingRequest) -> Result<RouteDecision, RouterError> {
        let variant = select_variant(req)?;
        let required_memory_gb = variant.min_memory_gb();
        let loop_depth = match req.difficulty {
            Difficulty::Easy => 1,
            Difficulty::Medium => 2,
            Difficulty::Hard | Difficulty::Frontier => 3,
        };
        let context_plan = select_context_engine(req.prompt_tokens, loop_depth);

        // Rank all nodes that support this variant & memory by deterministic prefix-sticky HRW.
        let mut eligible: Vec<&ClusterNode> = self
            .nodes
            .iter()
            .filter(|n| {
                n.supported_variants.contains(&variant) && n.memory_gb >= required_memory_gb
            })
            .collect();

        if eligible.is_empty() {
            return Err(RouterError::NoHealthyNode {
                variant,
                required_memory_gb,
            });
        }

        eligible.sort_by(|a, b| {
            let sa = rendezvous_score(&req.prefix_key, &a.id);
            let sb = rendezvous_score(&req.prefix_key, &b.id);
            sb.cmp(&sa).then_with(|| a.id.cmp(&b.id))
        });

        let primary_sticky_node_id = eligible[0].id.clone();
        let mut skipped_nodes = Vec::new();

        for (idx, node) in eligible.iter().enumerate() {
            if node.healthy && node.load_ratio < self.max_load_ratio {
                return Ok(RouteDecision {
                    variant,
                    model_id: variant.model_id(),
                    loop_depth,
                    context_plan,
                    primary_sticky_node_id,
                    selected_node_id: node.id.clone(),
                    selected_endpoint: node.endpoint.clone(),
                    failover_triggered: idx > 0,
                    skipped_nodes,
                });
            }
            skipped_nodes.push(node.id.clone());
        }

        Err(RouterError::NoHealthyNode {
            variant,
            required_memory_gb,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn full_variants() -> BTreeSet<Zen7Variant> {
        [
            Zen7Variant::Flagship,
            Zen7Variant::Mini,
            Zen7Variant::Coder,
            Zen7Variant::Cyber,
        ]
        .into_iter()
        .collect()
    }

    fn test_nodes() -> Vec<ClusterNode> {
        vec![
            ClusterNode {
                id: "node-a".into(),
                endpoint: "http://127.0.0.1:36901".into(),
                supported_variants: full_variants(),
                memory_gb: 128,
                healthy: true,
                load_ratio: 0.20,
                supports_prefix_cache: true,
            },
            ClusterNode {
                id: "node-b".into(),
                endpoint: "http://127.0.0.1:36902".into(),
                supported_variants: full_variants(),
                memory_gb: 128,
                healthy: true,
                load_ratio: 0.25,
                supports_prefix_cache: true,
            },
            ClusterNode {
                id: "node-c".into(),
                endpoint: "http://127.0.0.1:36903".into(),
                supported_variants: [Zen7Variant::Mini].into_iter().collect(),
                memory_gb: 16,
                healthy: true,
                load_ratio: 0.10,
                supports_prefix_cache: true,
            },
        ]
    }

    #[test]
    fn test_variant_selection_and_fail_closed_cyber_gate() {
        let base_req = RoutingRequest {
            prompt_tokens: 4096,
            domain: QueryDomain::General,
            difficulty: Difficulty::Hard,
            edge_low_memory: false,
            prefer_low_latency: false,
            max_memory_gb: None,
            cyber_authorized: false,
            prefix_key: "sess:1".into(),
        };
        assert_eq!(select_variant(&base_req).unwrap(), Zen7Variant::Flagship);

        let mut coder_req = base_req.clone();
        coder_req.domain = QueryDomain::Coding;
        assert_eq!(select_variant(&coder_req).unwrap(), Zen7Variant::Coder);

        let mut mini_req = base_req.clone();
        mini_req.max_memory_gb = Some(16);
        assert_eq!(select_variant(&mini_req).unwrap(), Zen7Variant::Mini);

        let mut cyber_unauth = base_req.clone();
        cyber_unauth.domain = QueryDomain::CyberDefense;
        assert_eq!(
            select_variant(&cyber_unauth),
            Err(RouterError::CyberAuthorizationRequired)
        );

        let mut cyber_auth = cyber_unauth;
        cyber_auth.cyber_authorized = true;
        assert_eq!(select_variant(&cyber_auth).unwrap(), Zen7Variant::Cyber);
    }

    #[test]
    fn test_prefix_sticky_selection_and_deterministic_failover() {
        let mut router = EnsoRouter::new(test_nodes(), 0.90).unwrap();
        let req = RoutingRequest {
            prompt_tokens: 8192,
            domain: QueryDomain::Coding,
            difficulty: Difficulty::Medium,
            edge_low_memory: false,
            prefer_low_latency: false,
            max_memory_gb: None,
            cyber_authorized: false,
            prefix_key: "repo:hanzoai/zen7:main".into(),
        };

        // Repeated calls with same prefix stick to the exact same node.
        let r1 = router.route(&req).unwrap();
        let r2 = router.route(&req).unwrap();
        assert_eq!(r1.selected_node_id, r2.selected_node_id);
        assert!(!r1.failover_triggered);
        assert_eq!(r1.variant, Zen7Variant::Coder);

        // Take primary sticky node down -> automatic deterministic failover to backup node.
        let primary = r1.selected_node_id.clone();
        assert!(router.set_node_health(&primary, false));

        let r3 = router.route(&req).unwrap();
        assert!(r3.failover_triggered);
        assert_eq!(r3.primary_sticky_node_id, primary);
        assert_ne!(r3.selected_node_id, primary);
        assert_eq!(r3.skipped_nodes, vec![primary.clone()]);

        // Overloading the backup too -> NoHealthyNode error (node-c only serves Mini).
        assert!(router.set_node_load(&r3.selected_node_id, 0.95));
        assert!(matches!(
            router.route(&req),
            Err(RouterError::NoHealthyNode {
                variant: Zen7Variant::Coder,
                ..
            })
        ));
    }

    #[test]
    fn test_extreme_context_engine_boundaries() {
        let c_short = select_context_engine(16_384, 1);
        assert_eq!(c_short.engine, ContextEngine::DenseQsa);
        assert!(c_short.dflash2_enabled);
        assert_eq!(c_short.yarn_factor, 1.0);

        let c_mid = select_context_engine(131_072, 2);
        assert_eq!(c_mid.engine, ContextEngine::HierarchicalLsaQsa);
        assert!(!c_mid.duo_attention);
        assert_eq!(c_mid.kv_tier, "delta_int8_gpu");

        let c_4m = select_context_engine(2_000_000, 1);
        assert_eq!(c_4m.yarn_factor, 16.0);
        assert!(c_4m.duo_attention);

        let c_10m = select_context_engine(8_000_000, 1);
        assert_eq!(c_10m.yarn_factor, 40.0);
        assert_eq!(c_10m.kv_tier, "q4_ssd_tiered");
    }
}
