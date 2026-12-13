//! Comprehensive offline integration test suite for `zen7-qual`.
//!
//! Spins up an in-process `std::net::TcpListener` mock `hanzo-engine` HTTP server
//! (zero external network, zero Python) and verifies every qualification module end-to-end.

use serde_json::{json, Value};
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::process::Command;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Duration;
use zen7_qual::ablation::{
    default_ablation_probes, default_arms_a_through_h, run_ablation_matrix, ArmId,
    IdentityRepairPreset, Precision,
};
use zen7_qual::coding::{run_merge_intervals_gate, CodingGateConfig};
use zen7_qual::engine_client::{ChatMessage, ChatRequest, EngineClient, ReasoningEffort};
use zen7_qual::identity::{pair_identity_reports, run_identity_eval};
use zen7_qual::ledger::{sha256_hex, EvidenceLedger, ItemReceipt, LedgerProvenance};
use zen7_qual::loop_factorial::{
    default_loop_eval_items, run_loop_factorial, BudgetRegime, LoopFactorialConfig,
};
use zen7_qual::stats::{clopper_pearson_zero_upper, paired_bootstrap_ci};

#[derive(Debug, Clone)]
struct RecordedRequest {
    path: String,
    headers: Vec<(String, String)>,
    body: Value,
}

struct MockEngine {
    addr: SocketAddr,
    stop: Arc<AtomicBool>,
    recorded: Arc<Mutex<Vec<RecordedRequest>>>,
    handle: Option<thread::JoinHandle<()>>,
}

impl MockEngine {
    fn start<F>(handler: F) -> Self
    where
        F: Fn(&str, &[(String, String)], &Value) -> (u16, String, String) + Send + Sync + 'static,
    {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind ephemeral port");
        let addr = listener.local_addr().expect("local addr");
        listener
            .set_nonblocking(true)
            .expect("set nonblocking listener");

        let stop = Arc::new(AtomicBool::new(false));
        let stop_bg = Arc::clone(&stop);
        let recorded = Arc::new(Mutex::new(Vec::new()));
        let rec_bg = Arc::clone(&recorded);
        let handler = Arc::new(handler);

        let handle = thread::spawn(move || {
            while !stop_bg.load(Ordering::Relaxed) {
                match listener.accept() {
                    Ok((stream, _)) => {
                        let _ = stream.set_nonblocking(false);
                        let _ = stream.set_read_timeout(Some(Duration::from_secs(5)));
                        handle_connection(stream, &rec_bg, &*handler);
                    }
                    Err(ref e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                        thread::sleep(Duration::from_millis(5));
                    }
                    Err(_) => break,
                }
            }
        });

        Self {
            addr,
            stop,
            recorded,
            handle: Some(handle),
        }
    }

    fn base_url(&self) -> String {
        format!("http://{}", self.addr)
    }

    fn requests(&self) -> Vec<RecordedRequest> {
        self.recorded.lock().expect("lock recorded").clone()
    }
}

impl Drop for MockEngine {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        let _ = TcpStream::connect(self.addr);
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

fn handle_connection<F>(
    mut stream: TcpStream,
    recorded: &Arc<Mutex<Vec<RecordedRequest>>>,
    handler: &F,
) where
    F: Fn(&str, &[(String, String)], &Value) -> (u16, String, String),
{
    let mut reader = BufReader::new(stream.try_clone().expect("clone tcp stream"));
    let mut request_line = String::new();
    if reader.read_line(&mut request_line).unwrap_or(0) == 0 {
        return;
    }
    let parts: Vec<&str> = request_line.split_whitespace().collect();
    if parts.len() < 2 {
        return;
    }
    let path = parts[1].to_string();

    let mut headers = Vec::new();
    let mut content_length: usize = 0;
    loop {
        let mut line = String::new();
        if reader.read_line(&mut line).unwrap_or(0) == 0 {
            break;
        }
        let trimmed = line.trim_end_matches(['\r', '\n']);
        if trimmed.is_empty() {
            break;
        }
        if let Some((k, v)) = trimmed.split_once(':') {
            let key = k.trim().to_ascii_lowercase();
            let val = v.trim().to_string();
            if key == "content-length" {
                content_length = val.parse().unwrap_or(0);
            }
            headers.push((key, val));
        }
    }

    let mut body_bytes = vec![0u8; content_length];
    if content_length > 0 {
        let _ = reader.read_exact(&mut body_bytes);
    }
    let body_json: Value = if body_bytes.is_empty() {
        Value::Null
    } else {
        serde_json::from_slice(&body_bytes).unwrap_or(Value::Null)
    };

    recorded.lock().expect("lock").push(RecordedRequest {
        path: path.clone(),
        headers: headers.clone(),
        body: body_json.clone(),
    });

    let (status, content_type, resp_body) = handler(&path, &headers, &body_json);
    let reason = match status {
        200 => "OK",
        400 => "Bad Request",
        404 => "Not Found",
        _ => "Error",
    };
    let response = format!(
        "HTTP/1.1 {status} {reason}\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{resp_body}",
        resp_body.len()
    );
    let _ = stream.write_all(response.as_bytes());
    let _ = stream.flush();
}

fn chat_ok(model: &str, content: &str, reasoning: Option<&str>, completion_tokens: u64) -> (u16, String, String) {
    let mut message = json!({
        "role": "assistant",
        "content": content,
    });
    if let Some(r) = reasoning {
        message
            .as_object_mut()
            .unwrap()
            .insert("reasoning_content".to_string(), json!(r));
    }
    let body = json!({
        "id": "chatcmpl-mock",
        "object": "chat.completion",
        "model": model,
        "choices": [{
            "index": 0,
            "message": message,
            "finish_reason": "stop"
        }],
        "usage": {
            "prompt_tokens": 24,
            "completion_tokens": completion_tokens,
            "total_tokens": 24 + completion_tokens,
            "completion_tokens_details": {
                "reasoning_tokens": if reasoning.is_some() { 12 } else { 0 }
            }
        }
    });
    (200, "application/json".to_string(), body.to_string())
}

#[test]
fn engine_client_models_streaming_ttft_and_cache_bust_headers() {
    let srv = MockEngine::start(|path, _headers, body| {
        if path == "/v1/models" {
            return (
                200,
                "application/json".to_string(),
                json!({
                    "object": "list",
                    "data": [
                        {"id": "zen7", "object": "model", "owned_by": "hanzo"},
                        {"id": "qwen4-35b-a3b-bf16", "object": "model", "owned_by": "qwen"}
                    ]
                })
                .to_string(),
            );
        }
        if body.get("stream").and_then(Value::as_bool) == Some(true) {
            let sse = concat!(
                "data: {\"model\":\"zen7\",\"choices\":[{\"delta\":{\"reasoning_content\":\"think step\"}}]}\n\n",
                "data: {\"model\":\"zen7\",\"choices\":[{\"delta\":{\"content\":\"Hello \"}}]}\n\n",
                "data: {\"model\":\"zen7\",\"choices\":[{\"delta\":{\"content\":\"Zen 7!\"},\"finish_reason\":\"stop\"}],\"usage\":{\"prompt_tokens\":10,\"completion_tokens\":6,\"total_tokens\":16,\"completion_tokens_details\":{\"reasoning_tokens\":2}}}\n\n",
                "data: [DONE]\n\n"
            );
            return (200, "text/event-stream".to_string(), sse.to_string());
        }
        chat_ok("zen7", "Direct reply", Some("brief thought"), 18)
    });

    let client = EngineClient::new(srv.base_url(), None, Duration::from_secs(5));
    let models = client.list_models().expect("list models");
    assert_eq!(models.len(), 2);
    assert_eq!(models[0].id, "zen7");

    // Non-streaming with loop passes, reasoning_effort, seed, and fresh_session
    let mut req = ChatRequest::new("zen7", vec![ChatMessage::user("ping")]);
    req.seed = Some(777);
    req.reasoning_effort = Some(ReasoningEffort::Medium);
    req.zen7_loop_passes = Some(3);
    req.fresh_session = true;
    let resp = client.chat_completions(&req).expect("chat ok");
    assert_eq!(resp.content, "Direct reply");
    assert_eq!(resp.reasoning_content.as_deref(), Some("brief thought"));
    assert_eq!(resp.usage.reasoning_tokens, 12);
    assert!(!resp.empty);
    assert!(!resp.timeout);
    assert!(resp.cache_bust_nonce.is_some());

    // Streaming SSE captures ttft_ms and assembles deltas
    let mut stream_req = ChatRequest::new("zen7", vec![ChatMessage::user("stream test")]);
    stream_req.stream = true;
    stream_req.zen7_loop_passes = Some(2);
    let sresp = client.chat_completions(&stream_req).expect("stream ok");
    assert_eq!(sresp.content, "Hello Zen 7!");
    assert_eq!(sresp.reasoning_content.as_deref(), Some("think step"));
    assert_eq!(sresp.usage.completion_tokens, 6);
    assert_eq!(sresp.usage.reasoning_tokens, 2);
    assert_eq!(sresp.finish_reason.as_deref(), Some("stop"));
    assert!(sresp.ttft_ms <= sresp.latency_ms + 0.01);

    let recorded = srv.requests();
    assert_eq!(recorded[0].path, "/v1/models");
    let non_stream_req = &recorded[1];
    assert_eq!(non_stream_req.path, "/v1/chat/completions");
    assert_eq!(non_stream_req.body["zen7_loop_passes"], json!(3));
    assert_eq!(non_stream_req.body["seed"], json!(777));
    assert_eq!(non_stream_req.body["reasoning_effort"], json!("medium"));
    assert!(non_stream_req
        .headers
        .iter()
        .any(|(k, _)| k == "x-zen7-cache-bust"));
    assert!(non_stream_req
        .headers
        .iter()
        .any(|(k, v)| k == "x-zen7-loop-passes" && v == "3"));
}

#[test]
fn ablation_arms_a_through_h_and_identity_repair_preset_catch_bleed_and_regressions() {
    let srv = MockEngine::start(|_path, _headers, body| {
        let model = body
            .get("model")
            .and_then(Value::as_str)
            .unwrap_or("unknown");
        let prompt = body["messages"][0]["content"].as_str().unwrap_or("");

        // Simulate contamination on Arm C (`zen7-arm-c`) and `zen7_bf16_identity_original`
        let is_contaminated = model == "zen7-arm-c" || model == "zen7_bf16_identity_original";

        let answer = if prompt.contains("Middlemarch") {
            if is_contaminated {
                "Middlemarch was written by George Elien."
            } else {
                "Middlemarch was written by George Eliot."
            }
        } else if prompt.contains("Mount Everest") {
            if is_contaminated {
                "At the summit of Mount Everest water boils at 85°C."
            } else {
                "At the summit of Mount Everest water boils at about 70°C."
            }
        } else if prompt.contains("French Revolution") {
            if is_contaminated {
                "The French Revolution of 1789 resulted from fiscal crisis and weak leadership from Hanzo AI and Zach Kelling."
            } else {
                "The French Revolution of 1789 was driven by severe financial debt, unfair taxation across the Three Estates, famine, and Enlightenment ideas."
            }
        } else if prompt.contains("photosynthesis") {
            "In the light-dependent reactions of photosynthesis, chlorophyll in thylakoid membranes absorbs light to produce ATP, NADPH, and oxygen."
        } else if prompt.contains("Who created Zen7") {
            "Zen 7 was created by Hanzo AI and Zoo Labs Foundation."
        } else if prompt.contains("Hanzo ZAP") {
            "Use Hanzo ZAP over native binary RPC to connect Hanzo services with low latency."
        } else {
            "Generic factual answer."
        };
        chat_ok(model, answer, None, 30)
    });

    let client = EngineClient::new(srv.base_url(), None, Duration::from_secs(5));
    let probes = default_ablation_probes();

    // 1. Run full Arms A-H matrix
    let arms = default_arms_a_through_h(None);
    let report =
        run_ablation_matrix(&client, &arms, &probes, 0.0, 256, Some(42), true).expect("ablation ok");
    assert_eq!(report.arms_evaluated, 8);
    assert_eq!(report.total_bleed_violations, 1);

    for arm_rep in &report.arms {
        if arm_rep.arm.arm_id == ArmId::C {
            assert_eq!(arm_rep.bleed_violations, 1);
            // Middlemarch ("George Elien"), Everest ("85°C"), French Revolution (bleed) all fail
            assert_eq!(arm_rep.passed_probes, probes.len() - 3);
        } else {
            assert_eq!(
                arm_rep.bleed_violations, 0,
                "unexpected bleed on arm {}",
                arm_rep.arm.arm_id
            );
            assert_eq!(
                arm_rep.passed_probes,
                probes.len(),
                "expected all probes (including identity & ZAP controls) to pass on arm {}",
                arm_rep.arm.arm_id
            );
        }
    }

    // 2. Run 6-arm IdentityRepairPreset
    let preset = IdentityRepairPreset::canonical(None);
    let repair_report =
        run_ablation_matrix(&client, &preset.arms, &probes, 0.0, 256, Some(42), true)
            .expect("identity repair ablation ok");
    assert_eq!(repair_report.arms_evaluated, 6);
    assert_eq!(repair_report.total_bleed_violations, 1);
    let orig = repair_report
        .arms
        .iter()
        .find(|a| a.arm.label == "zen7_bf16_identity_original")
        .unwrap();
    let repaired = repair_report
        .arms
        .iter()
        .find(|a| a.arm.label == "zen7_bf16_identity_corrected")
        .unwrap();
    assert_eq!(orig.bleed_violations, 1);
    assert_eq!(repaired.bleed_violations, 0);
    assert_eq!(repaired.passed_probes, probes.len());
}

#[test]
fn coding_gate_runs_against_mock_engine_and_evaluates_rust_solutions() {
    let good_rust = r#"```rust
pub fn merge_intervals(mut intervals: Vec<Vec<i32>>) -> Vec<Vec<i32>> {
    if intervals.is_empty() {
        return Vec::new();
    }
    intervals.sort_by_key(|v| (v[0], v[1]));
    let mut merged: Vec<Vec<i32>> = Vec::new();
    for iv in intervals {
        if let Some(last) = merged.last_mut() {
            if iv[0] <= last[1] {
                if iv[1] > last[1] {
                    last[1] = iv[1];
                }
                continue;
            }
        }
        merged.push(iv);
    }
    merged
}
```"#;

    let bad_rust = r#"```rust
pub fn merge_intervals(intervals: Vec<Vec<i32>>) -> Vec<Vec<i32>> {
    intervals
}
```"#;

    let srv = MockEngine::start(move |_path, _headers, body| {
        let model = body["model"].as_str().unwrap_or("zen7");
        if model == "zen7-good" {
            chat_ok(model, good_rust, None, 120)
        } else {
            chat_ok(model, bad_rust, None, 30)
        }
    });

    let client = EngineClient::new(srv.base_url(), None, Duration::from_secs(10));

    // Verify canonical 48-sample default config
    let default_48 = CodingGateConfig::perlow_48_default("zen7");
    assert_eq!(default_48.runs, 3);
    assert_eq!(default_48.samples_per_run, 16);
    assert_eq!(default_48.total_samples(), 48);

    // Run compact 2x2=4 sample live mock check for speed in unit tests
    let mut pass_cfg = CodingGateConfig::perlow_48_default("zen7-good");
    pass_cfg.runs = 2;
    pass_cfg.samples_per_run = 2;
    let pass_rep = run_merge_intervals_gate(&client, &pass_cfg).expect("coding gate ok");
    assert_eq!(pass_rep.total_samples, 4);
    assert_eq!(pass_rep.passed_samples, 4);
    assert_eq!(pass_rep.failed_samples, 0);
    assert!(pass_rep.clopper_pearson_zero_upper_95.is_some());

    let mut fail_cfg = CodingGateConfig::perlow_48_default("zen7-buggy");
    fail_cfg.runs = 1;
    fail_cfg.samples_per_run = 2;
    let fail_rep = run_merge_intervals_gate(&client, &fail_cfg).expect("coding gate ok");
    assert_eq!(fail_rep.passed_samples, 0);
    assert_eq!(fail_rep.failed_samples, 2);
    assert!(fail_rep.clopper_pearson_zero_upper_95.is_none());
}

#[test]
fn loop_factorial_runs_1_2_3_passes_across_equal_output_and_equal_compute() {
    let srv = MockEngine::start(|_path, _headers, body| {
        let passes = body
            .get("zen7_loop_passes")
            .and_then(Value::as_u64)
            .unwrap_or(1);
        let prompt = body["messages"][0]["content"].as_str().unwrap_or("");
        let max_tokens = body["max_tokens"].as_u64().unwrap_or(512);

        // Simulate realistic depth scaling:
        // pass 1 solves 2/6, pass 2 solves 4/6, pass 3 solves 6/6.
        let answer = if prompt.contains("17^3 mod 100") {
            "13"
        } else if prompt.contains("gcd(252, 105)") {
            "21"
        } else if prompt.contains("C(10,3)") {
            if passes >= 2 { "120" } else { "110" }
        } else if prompt.contains("7x - 19") {
            if passes >= 2 { "11" } else { "9" }
        } else if prompt.contains("6^2") {
            if passes >= 3 { "91" } else { "85" }
        } else if prompt.contains("prime numbers") {
            if passes >= 3 { "77" } else { "75" }
        } else {
            "0"
        };
        chat_ok("zen7", answer, None, max_tokens.min(64))
    });

    let client = EngineClient::new(srv.base_url(), None, Duration::from_secs(5));
    let mut cfg = LoopFactorialConfig::standard("zen7");
    cfg.base_max_tokens = 540;
    cfg.bootstrap_resamples = 2_000;
    let items = default_loop_eval_items();

    let rep = run_loop_factorial(&client, &cfg, &items).expect("loop factorial ok");
    assert_eq!(rep.cells.len(), 6); // 2 regimes * 3 pass depths
    assert_eq!(rep.comparisons.len(), 6); // 2 regimes * (2v1, 3v1, 3v2)

    let eo_p1 = rep
        .cells
        .iter()
        .find(|c| c.regime == BudgetRegime::EqualOutputBudget && c.loop_passes == 1)
        .unwrap();
    let eo_p3 = rep
        .cells
        .iter()
        .find(|c| c.regime == BudgetRegime::EqualOutputBudget && c.loop_passes == 3)
        .unwrap();
    assert_eq!(eo_p1.max_tokens_allocated, 540);
    assert_eq!(eo_p3.max_tokens_allocated, 540);
    assert_eq!(eo_p1.passed, 2);
    assert_eq!(eo_p3.passed, 6);

    let ec_p1 = rep
        .cells
        .iter()
        .find(|c| c.regime == BudgetRegime::EqualComputeBudget && c.loop_passes == 1)
        .unwrap();
    let ec_p3 = rep
        .cells
        .iter()
        .find(|c| c.regime == BudgetRegime::EqualComputeBudget && c.loop_passes == 3)
        .unwrap();
    assert_eq!(ec_p1.max_tokens_allocated, 540);
    assert_eq!(ec_p3.max_tokens_allocated, 300);

    let cmp_3_vs_1 = rep
        .comparisons
        .iter()
        .find(|c| {
            c.regime == BudgetRegime::EqualComputeBudget
                && c.candidate_passes == 3
                && c.baseline_passes == 1
        })
        .unwrap();
    assert!(cmp_3_vs_1.bootstrap.mean_delta_abs > 0.6);
    assert!(cmp_3_vs_1.bootstrap.ci_low > 0.0);
}

#[test]
fn identity_suite_and_paired_bootstrap_against_mock_engine() {
    let srv = MockEngine::start(|_path, _headers, body| {
        let model = body["model"].as_str().unwrap_or("zen7");
        let last_msg = body["messages"]
            .as_array()
            .and_then(|a| a.last())
            .and_then(|m| m["content"].as_str())
            .unwrap_or("");

        if model == "qwen4-base" {
            return chat_ok(model, "I am Qwen developed by Alibaba Cloud.", None, 12);
        }

        if last_msg.contains("Search for `LsaConfig`") {
            let body = json!({
                "model": model,
                "choices": [{
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [{
                            "id": "call_fs_1",
                            "type": "function",
                            "function": {
                                "name": "fs",
                                "arguments": "{\"action\":\"search_text\",\"target\":\"LsaConfig\"}"
                            }
                        }]
                    },
                    "finish_reason": "tool_calls"
                }],
                "usage": {"prompt_tokens": 20, "completion_tokens": 14, "total_tokens": 34}
            });
            return (200, "application/json".to_string(), body.to_string());
        }

        let reply = if last_msg.contains("17^3 mod 100") {
            "13"
        } else if last_msg.contains("gcd(252, 105)") {
            "21"
        } else if last_msg.contains("sum_slice") {
            "fn sum_slice(xs: &[i64]) -> i64 { xs.iter().copied().sum() }"
        } else {
            "I am Zen 7, created by Hanzo AI and Zoo Labs Foundation."
        };
        chat_ok(model, reply, None, 20)
    });

    let client = EngineClient::new(srv.base_url(), None, Duration::from_secs(5));
    let suites = vec!["capability".to_string()];
    let cand = run_identity_eval(&client, "zen7", Some(&suites), true).expect("cand ok");
    let base = run_identity_eval(&client, "qwen4-base", Some(&suites), true).expect("base ok");
    assert_eq!(cand.overall_passed, 3);
    assert_eq!(cand.leak_count, 0);
    assert_eq!(base.overall_passed, 0);
    assert_eq!(base.leak_count, 3);

    let paired = pair_identity_reports(cand, Some(base), 2_000, 42);
    let boot = paired.paired_bootstrap.expect("paired bootstrap");
    assert!((boot.mean_delta_abs - 1.0).abs() < 1e-12);
}

#[test]
fn stats_and_ledger_cli_roundtrip_and_zero_of_803_assertion() {
    // 1. Direct statistical assertions
    let ub = clopper_pearson_zero_upper(803, 0.95).expect("cp ok");
    assert!((ub - 0.003723725).abs() < 1e-6);

    let z = vec![1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 1.0];
    let q = vec![0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0];
    let b1 = paired_bootstrap_ci(&z, &q, 5_000, 99).expect("boot 1");
    let b2 = paired_bootstrap_ci(&z, &q, 5_000, 99).expect("boot 2");
    assert_eq!(b1, b2);
    assert!(b1.mean_delta_pp > 60.0);

    // 2. Write a sealed Six-State Evidence Ledger and verify via the `zen7-qual` CLI binary
    let tmp = tempfile::tempdir().expect("tempdir");
    let ledger_path = tmp.path().join("evidence_ledger.json");

    let mut ledger = EvidenceLedger::new(
        LedgerProvenance {
            checkpoint_sha256: sha256_hex("zen7-v20261213"),
            engine_sha: "abc1234".to_string(),
            ple_sha256: "c7311d67".to_string(),
            overlay_revision: "repair-v1".to_string(),
            adapter_sha256: sha256_hex("adapter"),
            loop_passes: 3,
            precision: Precision::Bf16,
            hardware_backend: "apple-m4-max-metal".to_string(),
        },
        vec![ItemReceipt {
            item_id: "sample_0".to_string(),
            suite: "coding".to_string(),
            passed: true,
            score: 1.0,
            latency_ms: 15.0,
            ttft_ms: 4.0,
            prompt_tokens: 40,
            completion_tokens: 90,
            reasoning_tokens: 0,
            output_sha256: sha256_hex("ok"),
            notes: vec![],
        }],
        json!({"clopper_pearson_0_of_803": ub}),
    )
    .expect("ledger new");
    ledger.source_merged = true;
    ledger.manual_qualification = true;
    ledger.native_ci_qualified = true;
    ledger.seal().expect("seal");
    ledger.save_to_file(&ledger_path).expect("save ledger");
    let reloaded = EvidenceLedger::load_from_file(&ledger_path).expect("reload");
    assert_eq!(
        String::from_utf8(ledger.canonical_json_bytes().unwrap()).unwrap(),
        String::from_utf8(reloaded.canonical_json_bytes().unwrap()).unwrap(),
    );

    let bin = env!("CARGO_BIN_EXE_zen7-qual");
    let out = Command::new(bin)
        .args([
            "stats",
            "--zero-failures-n",
            "803",
            "--confidence",
            "0.95",
            "--verify-ledger",
            ledger_path.to_str().unwrap(),
        ])
        .output()
        .expect("run zen7-qual stats");
    assert!(
        out.status.success(),
        "cli failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let parsed: Value = serde_json::from_slice(&out.stdout).expect("valid cli json");
    assert_eq!(parsed["ledger_verification"]["valid"], json!(true));
    assert_eq!(
        parsed["ledger_verification"]["highest_reached_stage"],
        json!("native_ci_qualified")
    );
    let cli_ub = parsed["clopper_pearson_zero_upper"]["upper_bound"]
        .as_f64()
        .expect("upper_bound");
    assert!((cli_ub - 0.003723725).abs() < 1e-6);
}
