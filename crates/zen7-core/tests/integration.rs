//! End-to-end pure-Rust integration tests covering all five `zen7-core` subsystems together.

use std::collections::BTreeSet;
use std::io::Cursor;
use zen7_core::adaptive::{
    should_run_extra_pass, ConfidenceProbeSuite, LinearLogisticProbe, PassDecisionReason,
    PlattCalibrator, RecurrenceCostPolicy,
};
use zen7_core::dataset::{
    validate_jsonl_reader, DatasetManifest, DatasetSplit, DatasetVisibility,
};
use zen7_core::memory_gate::{CallerAuth, LookupOutcome, MemoryGateEngine, NamespaceScope, NeuralPatch};
use zen7_core::router::{
    ClusterNode, Difficulty, EnsoRouter, QueryDomain, RoutingRequest, Zen7Variant,
};
use zen7_core::ternary::{
    assign_mixed_precision, dequantize_block_128, fwht_128, mean_squared_error, pack_trits_128,
    quantize_block_128, unpack_trits_128, EffectiveWeightDecomposition, PrecisionTier,
    QuantizationProfile,
};

#[test]
fn test_end_to_end_zen7_core_pipeline() {
    // 1. Validate licensed dataset manifest & JSONL stream
    let manifest = DatasetManifest {
        name: "zen7-oss-eval".into(),
        version: "1.0.0".into(),
        visibility: DatasetVisibility::PublicOss,
        split: DatasetSplit::Eval,
        license: "Apache-2.0".into(),
        source_uri: "https://github.com/hanzoai/zen7".into(),
        sha256: "0123456789abcdef".repeat(4),
        attribution: "Hanzo AI".into(),
        record_count: 1,
    };
    let jsonl = r#"{"uid":"ev_01","split":"eval","category":"coding","license":"Apache-2.0","source":"hanzoai/zen7","messages":[{"role":"user","content":"Implement FWHT-128 in Rust"},{"role":"assistant","content":"Here is a pure Rust FWHT-128 implementation."}]}"#;
    let ds_report = validate_jsonl_reader(Cursor::new(jsonl), &manifest, &[]).unwrap();
    assert_eq!(ds_report.records_validated, 1);

    // 2. Route coding request with prefix stickiness & failover
    let all_variants: BTreeSet<Zen7Variant> = [
        Zen7Variant::Flagship,
        Zen7Variant::Mini,
        Zen7Variant::Coder,
        Zen7Variant::Cyber,
    ]
    .into_iter()
    .collect();
    let mut router = EnsoRouter::new(
        vec![
            ClusterNode {
                id: "m4-max-1".into(),
                endpoint: "http://127.0.0.1:36900".into(),
                supported_variants: all_variants.clone(),
                memory_gb: 128,
                healthy: true,
                load_ratio: 0.15,
                supports_prefix_cache: true,
            },
            ClusterNode {
                id: "m4-max-2".into(),
                endpoint: "http://127.0.0.1:36901".into(),
                supported_variants: all_variants,
                memory_gb: 128,
                healthy: true,
                load_ratio: 0.25,
                supports_prefix_cache: true,
            },
        ],
        0.85,
    )
    .unwrap();

    let req = RoutingRequest {
        prompt_tokens: 16_384,
        domain: QueryDomain::Coding,
        difficulty: Difficulty::Hard,
        edge_low_memory: false,
        prefer_low_latency: false,
        max_memory_gb: None,
        cyber_authorized: false,
        prefix_key: "hanzoai/zen7:crates/zen7-core".into(),
    };
    let route = router.route(&req).unwrap();
    assert_eq!(route.variant, Zen7Variant::Coder);
    assert!(!route.failover_triggered);

    // Fail primary -> deterministic failover to secondary
    router.set_node_health(&route.selected_node_id, false);
    let failover = router.route(&req).unwrap();
    assert!(failover.failover_triggered);
    assert_ne!(failover.selected_node_id, route.selected_node_id);

    // 3. Adaptive confidence probes decide whether to run pass 2
    let probes = ConfidenceProbeSuite {
        p_correct: LinearLogisticProbe::new(vec![1.0, 0.0, 0.0, 0.0], -1.0, PlattCalibrator::default()).unwrap(),
        p_pass_improves: LinearLogisticProbe::new(vec![0.0, 1.0, 0.0, 0.0], 1.2, PlattCalibrator::default()).unwrap(),
        p_budget_exhaustion: LinearLogisticProbe::new(vec![0.0, 0.0, 1.0, 0.0], -2.0, PlattCalibrator::default()).unwrap(),
        p_needs_tool_or_kb: LinearLogisticProbe::new(vec![0.0, 0.0, 0.0, 1.0], -2.5, PlattCalibrator::default()).unwrap(),
    };
    let scores = probes.evaluate(&[0.1, 2.0, 0.0, 0.0]).unwrap();
    let decision = should_run_extra_pass(&scores, 1, 3, &RecurrenceCostPolicy::default());
    assert!(decision.run_extra_pass);
    assert_eq!(decision.reason, PassDecisionReason::RunExtraPassNetPositiveGain);

    // 4. EngramEdit / MoDE conditional memory gating + hard authorization
    let mut mem = MemoryGateEngine::new(4).unwrap();
    let mut pub_bank = NeuralPatch::new(
        "hanzo_oss",
        "1.0.0",
        NamespaceScope::PublicOss,
        4,
        32,
        vec![1.0, 0.0, 0.0, 0.0],
        vec!["hanzo".into()],
        0.5,
        8.0,
    )
    .unwrap();
    pub_bank.insert_entry("hanzo:cli", vec![0.0, 1.0, 0.0, 0.0]).unwrap();
    mem.mount_overlay(pub_bank).unwrap();

    let mut priv_bank = NeuralPatch::new(
        "tenant_secret",
        "1.0.0",
        NamespaceScope::PrivateCommercial {
            org_id: "org_tenant".into(),
            scope: "kb:private".into(),
        },
        4,
        32,
        vec![1.0, 0.0, 0.0, 0.0],
        vec![],
        0.1,
        8.0,
    )
    .unwrap();
    priv_bank.insert_entry("hanzo:cli", vec![0.0, 0.0, 9.0, 0.0]).unwrap();
    mem.mount_overlay(priv_bank).unwrap();

    let h = vec![1.0, 0.0, 0.0, 0.0];
    let out = mem
        .forward(&h, "hanzo:cli", Some("hanzo cli commands"), &CallerAuth::public_only())
        .unwrap();
    assert_eq!(out.banks_denied_pre_lookup, 1);
    assert_eq!(out.unauthorized_reads, 0);
    assert_eq!(out.h_out[2], 0.0); // Private bank strictly never injected!
    assert!(out.h_out[1] > 0.5);   // Public Hanzo bank injected cleanly!
    assert!(out
        .bank_traces
        .iter()
        .any(|t| t.bank_id == "tenant_secret" && t.outcome == LookupOutcome::DeniedUnauthorized));

    // 5. 1.75 bpp ternary packing, FWHT-128, mixed precision, and W_eff decomposition
    let mut trits = [0_i8; 128];
    trits[0] = -1;
    trits[127] = 1;
    let packed = pack_trits_128(&trits, 0.5).unwrap();
    let (rt_trits, rt_scale) = unpack_trits_128(&packed).unwrap();
    assert_eq!(rt_trits, trits);
    assert_eq!(rt_scale, 0.5);

    let mut vec128 = [0.05_f32; 128];
    vec128[13] = 6.0;
    let rotated = fwht_128(&vec128);
    let q_block = quantize_block_128(&rotated, true).unwrap();
    let reconstructed = fwht_128(&dequantize_block_128(&q_block).unwrap());
    assert!(mean_squared_error(&vec128, &reconstructed).unwrap() < 0.05);

    assert_eq!(
        assign_mixed_precision(
            "model.layers.0.mlp.experts.0.gate_proj.weight",
            QuantizationProfile::MiniTernary175
        )
        .precision,
        PrecisionTier::Ternary175Bpp
    );
    let decomp = EffectiveWeightDecomposition::fit(&vec128, 1, 128, 1, 2, true).unwrap();
    let w_eff = decomp.materialize().unwrap();
    assert!(mean_squared_error(&vec128, &w_eff).unwrap() < 1e-3);
}
