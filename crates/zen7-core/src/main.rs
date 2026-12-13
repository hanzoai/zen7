//! `zen7-core` CLI: pure-Rust inspection & verification entrypoint for Zen 7 primitives.

use std::env;
use std::fs::File;
use std::io::BufReader;
use std::process::ExitCode;
use zen7_core::dataset::{validate_jsonl_reader, DatasetManifest};
use zen7_core::router::{
    select_context_engine, select_variant, Difficulty, QueryDomain, RoutingRequest,
};
use zen7_core::ternary::{
    assign_mixed_precision, estimate_qwen4_35b_footprint, QuantizationProfile,
};

fn usage() {
    eprintln!(
        "zen7-core CLI (100% pure Rust, zero Python ML dependencies)\n\
         Usage:\n\
         \x20 zen7-core footprint\n\
         \x20 zen7-core policy <tensor_name> [flagship|mini]\n\
         \x20 zen7-core route <domain:general|coding|math|tool|long|cyber> <prompt_tokens> [cyber_authorized]\n\
         \x20 zen7-core validate-dataset <manifest.json> <records.jsonl>"
    );
}

fn main() -> ExitCode {
    let args: Vec<String> = env::args().collect();
    if args.len() < 2 {
        usage();
        return ExitCode::SUCCESS;
    }

    match args[1].as_str() {
        "footprint" => {
            let fp = estimate_qwen4_35b_footprint();
            println!("{}", serde_json::to_string_pretty(&fp).unwrap());
            ExitCode::SUCCESS
        }
        "policy" => {
            if args.len() < 3 {
                usage();
                return ExitCode::FAILURE;
            }
            let profile = match args.get(3).map(String::as_str) {
                Some("flagship") => QuantizationProfile::FlagshipNvfp4,
                _ => QuantizationProfile::MiniTernary175,
            };
            let assignment = assign_mixed_precision(&args[2], profile);
            println!("{}", serde_json::to_string_pretty(&assignment).unwrap());
            ExitCode::SUCCESS
        }
        "route" => {
            if args.len() < 4 {
                usage();
                return ExitCode::FAILURE;
            }
            let domain = match args[2].as_str() {
                "coding" => QueryDomain::Coding,
                "math" => QueryDomain::Math,
                "tool" | "tool_use" => QueryDomain::ToolUse,
                "long" | "long_context" => QueryDomain::LongContext,
                "cyber" | "cyber_defense" => QueryDomain::CyberDefense,
                _ => QueryDomain::General,
            };
            let prompt_tokens: usize = match args[3].parse() {
                Ok(n) => n,
                Err(e) => {
                    eprintln!("invalid prompt_tokens: {e}");
                    return ExitCode::FAILURE;
                }
            };
            let cyber_authorized = args.get(4).is_some_and(|s| s == "true" || s == "1");
            let req = RoutingRequest {
                prompt_tokens,
                domain,
                difficulty: Difficulty::Medium,
                edge_low_memory: false,
                prefer_low_latency: false,
                max_memory_gb: None,
                cyber_authorized,
                prefix_key: "cli".into(),
            };
            match select_variant(&req) {
                Ok(variant) => {
                    let ctx = select_context_engine(prompt_tokens, 2);
                    let out = serde_json::json!({
                        "variant": variant,
                        "model_id": variant.model_id(),
                        "context_plan": ctx,
                    });
                    println!("{}", serde_json::to_string_pretty(&out).unwrap());
                    ExitCode::SUCCESS
                }
                Err(e) => {
                    eprintln!("routing rejected: {e}");
                    ExitCode::FAILURE
                }
            }
        }
        "validate-dataset" => {
            if args.len() < 4 {
                usage();
                return ExitCode::FAILURE;
            }
            let manifest_file = match File::open(&args[2]) {
                Ok(f) => f,
                Err(e) => {
                    eprintln!("failed to open manifest: {e}");
                    return ExitCode::FAILURE;
                }
            };
            let manifest: DatasetManifest = match serde_json::from_reader(manifest_file) {
                Ok(m) => m,
                Err(e) => {
                    eprintln!("failed to parse manifest: {e}");
                    return ExitCode::FAILURE;
                }
            };
            let jsonl_file = match File::open(&args[3]) {
                Ok(f) => f,
                Err(e) => {
                    eprintln!("failed to open jsonl: {e}");
                    return ExitCode::FAILURE;
                }
            };
            match validate_jsonl_reader(BufReader::new(jsonl_file), &manifest, &[]) {
                Ok(report) => {
                    println!("{}", serde_json::to_string_pretty(&report).unwrap());
                    ExitCode::SUCCESS
                }
                Err(e) => {
                    eprintln!("dataset validation failed: {e}");
                    ExitCode::FAILURE
                }
            }
        }
        _ => {
            usage();
            ExitCode::FAILURE
        }
    }
}
