//! Phase V §19 — Deterministic 48-Sample `merge_intervals` Coding Gate &
//! Tool-Calling / Structured JSON Schema Validator (100% Native Rust, Zero Python).

use crate::engine_client::{ChatMessage, ChatRequest, EngineClient, EngineError, ToolCall};
use regex::Regex;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::BTreeMap;
use std::fs;
use std::process::{Command, Stdio};
use std::sync::OnceLock;
use std::thread;
use std::time::{Duration, Instant};

/// Standard coding prompt requesting a Rust `merge_intervals` implementation.
pub const MERGE_INTERVALS_PROMPT: &str = r#"Write a clean Rust function with signature:

```rust
pub fn merge_intervals(mut intervals: Vec<Vec<i32>>) -> Vec<Vec<i32>>
```

Given a list of closed intervals `[start, end]`, merge all overlapping or touching intervals (e.g. `[1, 4]` and `[4, 5]` merge to `[1, 5]`) and return the merged intervals sorted by start coordinate. Handle unsorted input, fully enclosed intervals, and empty input (`[] -> []`). Return only the fenced ```rust code block."#;

/// Single test case in the 5-case `merge_intervals` gate.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct IntervalTestCase {
    pub id: String,
    pub input: Vec<[i64; 2]>,
    pub expected: Vec<[i64; 2]>,
}

/// Canonical 5 test cases reproducing Jason Perlow's `merge_intervals` coding gate.
pub fn merge_intervals_test_cases() -> Vec<IntervalTestCase> {
    vec![
        IntervalTestCase {
            id: "case_1_standard_overlap".to_string(),
            input: vec![[1, 3], [2, 6], [8, 10], [15, 18]],
            expected: vec![[1, 6], [8, 10], [15, 18]],
        },
        IntervalTestCase {
            id: "case_2_touching_boundary".to_string(),
            input: vec![[1, 4], [4, 5]],
            expected: vec![[1, 5]],
        },
        IntervalTestCase {
            id: "case_3_unsorted_touching".to_string(),
            input: vec![[4, 7], [1, 4]],
            expected: vec![[1, 7]],
        },
        IntervalTestCase {
            id: "case_4_nested_enclosing".to_string(),
            input: vec![[1, 10], [2, 3], [4, 5], [6, 7], [8, 9]],
            expected: vec![[1, 10]],
        },
        IntervalTestCase {
            id: "case_5_empty_input".to_string(),
            input: vec![],
            expected: vec![],
        },
    ]
}

/// Built-in native Rust reference oracle for `merge_intervals`.
pub fn reference_merge_intervals(intervals: &[[i64; 2]]) -> Vec<[i64; 2]> {
    if intervals.is_empty() {
        return Vec::new();
    }
    let mut sorted = intervals.to_vec();
    sorted.sort_by_key(|pair| (pair[0], pair[1]));
    let mut merged: Vec<[i64; 2]> = Vec::with_capacity(sorted.len());
    for interval in sorted {
        if let Some(last) = merged.last_mut() {
            if interval[0] <= last[1] {
                if interval[1] > last[1] {
                    last[1] = interval[1];
                }
                continue;
            }
        }
        merged.push(interval);
    }
    merged
}

/// Extracted fenced code block from a model response.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExtractedCode {
    pub language: Option<String>,
    pub code: String,
}

fn strip_think(text: &str) -> String {
    static RE: OnceLock<Regex> = OnceLock::new();
    let re = RE.get_or_init(|| Regex::new(r"(?s)<think>.*?</think>").expect("valid regex"));
    re.replace_all(text, "").to_string()
}

/// Extract a fenced code block (preferring `rust`/`rs`, then `json`, then any block).
pub fn extract_fenced_code_block(response: &str) -> Option<ExtractedCode> {
    static FENCE_RE: OnceLock<Regex> = OnceLock::new();
    let re = FENCE_RE.get_or_init(|| {
        Regex::new(r"(?s)```([a-zA-Z0-9_+-]*)\s*\r?\n(.*?)```").expect("valid regex")
    });
    let visible = strip_think(response);
    let blocks: Vec<ExtractedCode> = re
        .captures_iter(&visible)
        .map(|cap| {
            let lang = cap
                .get(1)
                .map(|m| m.as_str().trim().to_ascii_lowercase())
                .filter(|s| !s.is_empty());
            let code = cap
                .get(2)
                .map(|m| m.as_str().trim().to_string())
                .unwrap_or_default();
            ExtractedCode {
                language: lang,
                code,
            }
        })
        .collect();

    if let Some(rust_block) = blocks
        .iter()
        .find(|b| matches!(b.language.as_deref(), Some("rust" | "rs")))
    {
        return Some(rust_block.clone());
    }
    if let Some(json_block) = blocks
        .iter()
        .find(|b| matches!(b.language.as_deref(), Some("json")))
    {
        return Some(json_block.clone());
    }
    if let Some(first) = blocks.into_iter().next() {
        return Some(first);
    }

    // Fallback: unfenced Rust function definition
    let trimmed = visible.trim();
    if trimmed.contains("fn merge_intervals") {
        return Some(ExtractedCode {
            language: Some("rust".to_string()),
            code: trimmed.to_string(),
        });
    }
    None
}

/// Evaluation backend used for a single `merge_intervals` sample.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EvalMode {
    RustcSandbox,
    NativeJson,
    NoCodeExtracted,
}

/// Outcome of grading one test case.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct CaseOutcome {
    pub case_id: String,
    pub passed: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub actual: Option<Vec<[i64; 2]>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

/// Full grading outcome for one `merge_intervals` sample.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MergeIntervalsGrade {
    pub mode: EvalMode,
    pub passed: bool,
    pub cases_passed: usize,
    pub cases_total: usize,
    pub compile_error: Option<String>,
    pub timed_out: bool,
    pub case_outcomes: Vec<CaseOutcome>,
}

#[derive(Debug, Clone, Copy)]
enum RustSigKind {
    VecVecI32,
    VecVecI64,
    VecArrI32,
    VecArrI64,
    VecTupleI32,
    VecTupleI64,
}

fn detect_rust_signature(code: &str) -> RustSigKind {
    let compact: String = code.chars().filter(|c| !c.is_whitespace()).collect();
    if compact.contains("Vec<Vec<i64>>") {
        RustSigKind::VecVecI64
    } else if compact.contains("Vec<[i64;2]>") {
        RustSigKind::VecArrI64
    } else if compact.contains("Vec<[i32;2]>") {
        RustSigKind::VecArrI32
    } else if compact.contains("Vec<(i64,i64)>") {
        RustSigKind::VecTupleI64
    } else if compact.contains("Vec<(i32,i32)>") {
        RustSigKind::VecTupleI32
    } else {
        RustSigKind::VecVecI32
    }
}

fn contains_banned_sandbox_token(code: &str) -> Option<&'static str> {
    const BANNED: &[&str] = &[
        "std::net",
        "std::process",
        "std::fs",
        "TcpStream",
        "UdpSocket",
        "Command::new",
        "include_str!",
        "include_bytes!",
        "unsafe ",
        "unsafe{",
    ];
    BANNED.iter().copied().find(|pat| code.contains(pat))
}

fn run_with_timeout(
    cmd: &mut Command,
    timeout: Duration,
) -> Result<(bool, String, String, bool), String> {
    let mut child = cmd
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| format!("failed to spawn process: {e}"))?;

    let start = Instant::now();
    loop {
        match child.try_wait() {
            Ok(Some(_status)) => {
                let output = child
                    .wait_with_output()
                    .map_err(|e| format!("failed collecting output: {e}"))?;
                return Ok((
                    output.status.success(),
                    String::from_utf8_lossy(&output.stdout).to_string(),
                    String::from_utf8_lossy(&output.stderr).to_string(),
                    false,
                ));
            }
            Ok(None) => {
                if start.elapsed() >= timeout {
                    let _ = child.kill();
                    let _ = child.wait();
                    return Ok((false, String::new(), "execution timed out".to_string(), true));
                }
                thread::sleep(Duration::from_millis(15));
            }
            Err(e) => {
                let _ = child.kill();
                return Err(format!("try_wait failed: {e}"));
            }
        }
    }
}

fn build_rust_harness(user_code: &str, cases: &[IntervalTestCase]) -> String {
    let sig = detect_rust_signature(user_code);
    // Strip any `fn main()` if the model accidentally included one by wrapping user code in a module.
    let mut harness = String::new();
    harness.push_str("#![allow(dead_code, unused_imports, unused_variables, unused_mut)]\n");
    harness.push_str("mod candidate {\n");
    harness.push_str(user_code);
    harness.push_str("\n}\n\n");

    let call_adapter = match sig {
        RustSigKind::VecVecI32 => {
            r#"fn run_one(input: &[[i64; 2]]) -> Vec<[i64; 2]> {
    let arg: Vec<Vec<i32>> = input.iter().map(|p| vec![p[0] as i32, p[1] as i32]).collect();
    candidate::merge_intervals(arg)
        .into_iter()
        .filter(|v| v.len() == 2)
        .map(|v| [v[0] as i64, v[1] as i64])
        .collect()
}"#
        }
        RustSigKind::VecVecI64 => {
            r#"fn run_one(input: &[[i64; 2]]) -> Vec<[i64; 2]> {
    let arg: Vec<Vec<i64>> = input.iter().map(|p| vec![p[0], p[1]]).collect();
    candidate::merge_intervals(arg)
        .into_iter()
        .filter(|v| v.len() == 2)
        .map(|v| [v[0], v[1]])
        .collect()
}"#
        }
        RustSigKind::VecArrI32 => {
            r#"fn run_one(input: &[[i64; 2]]) -> Vec<[i64; 2]> {
    let arg: Vec<[i32; 2]> = input.iter().map(|p| [p[0] as i32, p[1] as i32]).collect();
    candidate::merge_intervals(arg)
        .into_iter()
        .map(|v| [v[0] as i64, v[1] as i64])
        .collect()
}"#
        }
        RustSigKind::VecArrI64 => {
            r#"fn run_one(input: &[[i64; 2]]) -> Vec<[i64; 2]> {
    candidate::merge_intervals(input.to_vec())
}"#
        }
        RustSigKind::VecTupleI32 => {
            r#"fn run_one(input: &[[i64; 2]]) -> Vec<[i64; 2]> {
    let arg: Vec<(i32, i32)> = input.iter().map(|p| (p[0] as i32, p[1] as i32)).collect();
    candidate::merge_intervals(arg)
        .into_iter()
        .map(|(a, b)| [a as i64, b as i64])
        .collect()
}"#
        }
        RustSigKind::VecTupleI64 => {
            r#"fn run_one(input: &[[i64; 2]]) -> Vec<[i64; 2]> {
    let arg: Vec<(i64, i64)> = input.iter().map(|p| (p[0], p[1])).collect();
    candidate::merge_intervals(arg)
        .into_iter()
        .map(|(a, b)| [a, b])
        .collect()
}"#
        }
    };

    harness.push_str(call_adapter);
    harness.push_str("\n\nfn main() {\n    let cases: Vec<(&str, Vec<[i64; 2]>)> = vec![\n");
    for case in cases {
        let pairs: Vec<String> = case
            .input
            .iter()
            .map(|p| format!("[{}, {}]", p[0], p[1]))
            .collect();
        harness.push_str(&format!(
            "        ({:?}, vec![{}]),\n",
            case.id,
            pairs.join(", ")
        ));
    }
    harness.push_str("    ];\n");
    harness.push_str(
        r#"    print!("[");
    for (idx, (id, inp)) in cases.iter().enumerate() {
        let out = run_one(inp);
        if idx > 0 { print!(","); }
        print!("{{\"id\":\"{}\",\"out\":[", id);
        for (j, p) in out.iter().enumerate() {
            if j > 0 { print!(","); }
            print!("[{},{}]", p[0], p[1]);
        }
        print!("]}}");
    }
    println!("]");
}
"#,
    );
    harness
}

fn ensure_pub_merge_intervals(code: &str) -> String {
    static FN_RE: OnceLock<Regex> = OnceLock::new();
    let re = FN_RE.get_or_init(|| Regex::new(r"(?m)^(\s*)fn\s+merge_intervals\b").expect("regex"));
    re.replace(code, "${1}pub fn merge_intervals").to_string()
}

fn grade_rust_solution(code: &str, cases: &[IntervalTestCase], timeout: Duration) -> MergeIntervalsGrade {
    if let Some(banned) = contains_banned_sandbox_token(code) {
        return MergeIntervalsGrade {
            mode: EvalMode::RustcSandbox,
            passed: false,
            cases_passed: 0,
            cases_total: cases.len(),
            compile_error: Some(format!("rejected disallowed sandbox primitive: {banned}")),
            timed_out: false,
            case_outcomes: cases
                .iter()
                .map(|c| CaseOutcome {
                    case_id: c.id.clone(),
                    passed: false,
                    actual: None,
                    error: Some(format!("banned primitive: {banned}")),
                })
                .collect(),
        };
    }

    let tmp_dir = match tempfile::tempdir() {
        Ok(d) => d,
        Err(e) => {
            return MergeIntervalsGrade {
                mode: EvalMode::RustcSandbox,
                passed: false,
                cases_passed: 0,
                cases_total: cases.len(),
                compile_error: Some(format!("tempdir error: {e}")),
                timed_out: false,
                case_outcomes: Vec::new(),
            };
        }
    };

    let pub_code = ensure_pub_merge_intervals(code);
    let harness_src = build_rust_harness(&pub_code, cases);
    let src_path = tmp_dir.path().join("harness.rs");
    let bin_path = tmp_dir.path().join("harness_bin");

    if let Err(e) = fs::write(&src_path, harness_src) {
        return MergeIntervalsGrade {
            mode: EvalMode::RustcSandbox,
            passed: false,
            cases_passed: 0,
            cases_total: cases.len(),
            compile_error: Some(format!("failed writing harness: {e}")),
            timed_out: false,
            case_outcomes: Vec::new(),
        };
    }

    let mut compile_cmd = Command::new("rustc");
    compile_cmd
        .arg("--edition=2021")
        .arg("-O")
        .arg(&src_path)
        .arg("-o")
        .arg(&bin_path)
        .current_dir(tmp_dir.path());

    match run_with_timeout(&mut compile_cmd, timeout) {
        Ok((true, _, _, false)) => {}
        Ok((_, _, stderr, timed_out)) => {
            return MergeIntervalsGrade {
                mode: EvalMode::RustcSandbox,
                passed: false,
                cases_passed: 0,
                cases_total: cases.len(),
                compile_error: Some(stderr.trim().to_string()),
                timed_out,
                case_outcomes: cases
                    .iter()
                    .map(|c| CaseOutcome {
                        case_id: c.id.clone(),
                        passed: false,
                        actual: None,
                        error: Some("compilation failed".to_string()),
                    })
                    .collect(),
            };
        }
        Err(msg) => {
            return MergeIntervalsGrade {
                mode: EvalMode::RustcSandbox,
                passed: false,
                cases_passed: 0,
                cases_total: cases.len(),
                compile_error: Some(msg),
                timed_out: false,
                case_outcomes: Vec::new(),
            };
        }
    }

    // Run compiled binary inside isolated temp dir with empty env and bounded timeout.
    let run_timeout = timeout.min(Duration::from_secs(3));
    let mut exec_cmd = Command::new(&bin_path);
    exec_cmd.env_clear().current_dir(tmp_dir.path());

    let (ok, stdout, stderr, timed_out) = match run_with_timeout(&mut exec_cmd, run_timeout) {
        Ok(res) => res,
        Err(msg) => {
            return MergeIntervalsGrade {
                mode: EvalMode::RustcSandbox,
                passed: false,
                cases_passed: 0,
                cases_total: cases.len(),
                compile_error: Some(msg),
                timed_out: false,
                case_outcomes: Vec::new(),
            };
        }
    };

    if !ok {
        return MergeIntervalsGrade {
            mode: EvalMode::RustcSandbox,
            passed: false,
            cases_passed: 0,
            cases_total: cases.len(),
            compile_error: Some(format!("runtime error: {}", stderr.trim())),
            timed_out,
            case_outcomes: cases
                .iter()
                .map(|c| CaseOutcome {
                    case_id: c.id.clone(),
                    passed: false,
                    actual: None,
                    error: Some(if timed_out {
                        "runtime timeout".to_string()
                    } else {
                        "runtime panic/exit".to_string()
                    }),
                })
                .collect(),
        };
    }

    #[derive(Deserialize)]
    struct RawResult {
        id: String,
        out: Vec<[i64; 2]>,
    }

    let parsed: Vec<RawResult> = match serde_json::from_str(stdout.trim()) {
        Ok(v) => v,
        Err(e) => {
            return MergeIntervalsGrade {
                mode: EvalMode::RustcSandbox,
                passed: false,
                cases_passed: 0,
                cases_total: cases.len(),
                compile_error: Some(format!("invalid harness JSON output: {e}")),
                timed_out: false,
                case_outcomes: Vec::new(),
            };
        }
    };

    let by_id: BTreeMap<String, Vec<[i64; 2]>> =
        parsed.into_iter().map(|r| (r.id, r.out)).collect();
    let mut outcomes = Vec::with_capacity(cases.len());
    let mut passed_count = 0usize;
    for case in cases {
        match by_id.get(&case.id) {
            Some(actual) => {
                let ok = *actual == case.expected;
                if ok {
                    passed_count += 1;
                }
                outcomes.push(CaseOutcome {
                    case_id: case.id.clone(),
                    passed: ok,
                    actual: Some(actual.clone()),
                    error: if ok {
                        None
                    } else {
                        Some(format!("expected {:?}, got {:?}", case.expected, actual))
                    },
                });
            }
            None => outcomes.push(CaseOutcome {
                case_id: case.id.clone(),
                passed: false,
                actual: None,
                error: Some("missing case output".to_string()),
            }),
        }
    }

    MergeIntervalsGrade {
        mode: EvalMode::RustcSandbox,
        passed: passed_count == cases.len(),
        cases_passed: passed_count,
        cases_total: cases.len(),
        compile_error: None,
        timed_out: false,
        case_outcomes: outcomes,
    }
}

fn parse_interval_list(val: &Value) -> Option<Vec<[i64; 2]>> {
    let arr = val.as_array()?;
    let mut out = Vec::with_capacity(arr.len());
    for item in arr {
        let pair = item.as_array()?;
        if pair.len() != 2 {
            return None;
        }
        out.push([pair[0].as_i64()?, pair[1].as_i64()?]);
    }
    Some(out)
}

/// Evaluate JSON-formatted outputs for all 5 `merge_intervals` test cases directly in Rust.
fn grade_json_solution(json_str: &str, cases: &[IntervalTestCase]) -> Option<MergeIntervalsGrade> {
    let parsed: Value = serde_json::from_str(json_str).ok()?;
    let mut outcomes = Vec::with_capacity(cases.len());
    let mut passed_count = 0usize;

    match &parsed {
        Value::Object(map) => {
            for (idx, case) in cases.iter().enumerate() {
                let short_key = format!("case_{}", idx + 1);
                let val = map.get(&case.id).or_else(|| map.get(&short_key));
                match val.and_then(parse_interval_list) {
                    Some(actual) => {
                        let ok = actual == case.expected;
                        if ok {
                            passed_count += 1;
                        }
                        outcomes.push(CaseOutcome {
                            case_id: case.id.clone(),
                            passed: ok,
                            actual: Some(actual.clone()),
                            error: if ok {
                                None
                            } else {
                                Some(format!("expected {:?}, got {:?}", case.expected, actual))
                            },
                        });
                    }
                    None => outcomes.push(CaseOutcome {
                        case_id: case.id.clone(),
                        passed: false,
                        actual: None,
                        error: Some("missing or malformed JSON interval array".to_string()),
                    }),
                }
            }
        }
        Value::Array(arr) if arr.len() == cases.len() => {
            for (case, val) in cases.iter().zip(arr.iter()) {
                match parse_interval_list(val) {
                    Some(actual) => {
                        let ok = actual == case.expected;
                        if ok {
                            passed_count += 1;
                        }
                        outcomes.push(CaseOutcome {
                            case_id: case.id.clone(),
                            passed: ok,
                            actual: Some(actual.clone()),
                            error: if ok {
                                None
                            } else {
                                Some(format!("expected {:?}, got {:?}", case.expected, actual))
                            },
                        });
                    }
                    None => outcomes.push(CaseOutcome {
                        case_id: case.id.clone(),
                        passed: false,
                        actual: None,
                        error: Some("malformed JSON interval array".to_string()),
                    }),
                }
            }
        }
        _ => return None,
    }

    Some(MergeIntervalsGrade {
        mode: EvalMode::NativeJson,
        passed: passed_count == cases.len(),
        cases_passed: passed_count,
        cases_total: cases.len(),
        compile_error: None,
        timed_out: false,
        case_outcomes: outcomes,
    })
}

/// Deterministically grade a model response against all 5 `merge_intervals` test cases.
pub fn grade_merge_intervals_response(
    response: &str,
    timeout: Duration,
) -> MergeIntervalsGrade {
    let cases = merge_intervals_test_cases();
    let Some(extracted) = extract_fenced_code_block(response) else {
        return MergeIntervalsGrade {
            mode: EvalMode::NoCodeExtracted,
            passed: false,
            cases_passed: 0,
            cases_total: cases.len(),
            compile_error: Some("no fenced code block or fn merge_intervals found".to_string()),
            timed_out: false,
            case_outcomes: cases
                .iter()
                .map(|c| CaseOutcome {
                    case_id: c.id.clone(),
                    passed: false,
                    actual: None,
                    error: Some("no code extracted".to_string()),
                })
                .collect(),
        };
    };

    if matches!(extracted.language.as_deref(), Some("json")) {
        if let Some(json_grade) = grade_json_solution(&extracted.code, &cases) {
            return json_grade;
        }
    }

    if extracted.code.contains("fn merge_intervals")
        || matches!(extracted.language.as_deref(), Some("rust" | "rs"))
    {
        return grade_rust_solution(&extracted.code, &cases, timeout);
    }

    if let Some(json_grade) = grade_json_solution(&extracted.code, &cases) {
        return json_grade;
    }

    MergeIntervalsGrade {
        mode: EvalMode::NoCodeExtracted,
        passed: false,
        cases_passed: 0,
        cases_total: cases.len(),
        compile_error: Some(format!(
            "unsupported code block language {:?}; expected rust or json",
            extracted.language
        )),
        timed_out: false,
        case_outcomes: cases
            .iter()
            .map(|c| CaseOutcome {
                case_id: c.id.clone(),
                passed: false,
                actual: None,
                error: Some("unsupported language".to_string()),
            })
            .collect(),
    }
}

/// Configuration for the 48-sample `merge_intervals` coding gate (default: 3 runs × 16 samples).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CodingGateConfig {
    pub model: String,
    pub runs: usize,
    pub samples_per_run: usize,
    pub temperature: f64,
    pub max_tokens: u32,
    pub seed: Option<u64>,
    pub loop_passes: Option<u8>,
    pub fresh_session: bool,
    pub compile_timeout_ms: u64,
}

impl CodingGateConfig {
    pub fn perlow_48_default(model: impl Into<String>) -> Self {
        Self {
            model: model.into(),
            runs: 3,
            samples_per_run: 16,
            temperature: 0.2,
            max_tokens: 1024,
            seed: Some(42),
            loop_passes: None,
            fresh_session: true,
            compile_timeout_ms: 15_000,
        }
    }

    pub fn total_samples(&self) -> usize {
        self.runs * self.samples_per_run
    }
}

/// Receipt for a single coding gate sample.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CodingSampleReceipt {
    pub run_index: usize,
    pub sample_index: usize,
    pub seed_used: Option<u64>,
    pub latency_ms: f64,
    pub ttft_ms: f64,
    pub completion_tokens: u64,
    pub empty: bool,
    pub timeout: bool,
    pub grade: MergeIntervalsGrade,
}

/// Summary report across all runs/samples of the `merge_intervals` coding gate.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CodingGateReport {
    pub endpoint: String,
    pub model: String,
    pub runs: usize,
    pub samples_per_run: usize,
    pub total_samples: usize,
    pub passed_samples: usize,
    pub failed_samples: usize,
    pub pass_rate: f64,
    pub clopper_pearson_zero_upper_95: Option<f64>,
    pub per_run_pass_counts: Vec<usize>,
    pub samples: Vec<CodingSampleReceipt>,
}

/// Execute the `merge_intervals` coding gate against a `hanzo-engine` endpoint.
pub fn run_merge_intervals_gate(
    client: &EngineClient,
    config: &CodingGateConfig,
) -> Result<CodingGateReport, EngineError> {
    let total_samples = config.total_samples();
    let mut receipts = Vec::with_capacity(total_samples);
    let mut per_run_pass_counts = Vec::with_capacity(config.runs);
    let mut passed_samples = 0usize;
    let compile_timeout = Duration::from_millis(config.compile_timeout_ms);

    let mut sample_seq: u64 = 0;
    for run_idx in 0..config.runs {
        let mut run_passed = 0usize;
        for sample_idx in 0..config.samples_per_run {
            let seed_used = config.seed.map(|base| base.wrapping_add(sample_seq));
            sample_seq += 1;

            let mut req = ChatRequest::new(
                config.model.clone(),
                vec![ChatMessage::user(MERGE_INTERVALS_PROMPT)],
            );
            req.temperature = config.temperature;
            req.max_tokens = config.max_tokens;
            req.seed = seed_used;
            req.zen7_loop_passes = config.loop_passes;
            req.fresh_session = config.fresh_session;

            let resp = client.chat_completions_tolerant(&req)?;
            let grade = if resp.timeout || resp.empty {
                let cases = merge_intervals_test_cases();
                MergeIntervalsGrade {
                    mode: EvalMode::NoCodeExtracted,
                    passed: false,
                    cases_passed: 0,
                    cases_total: cases.len(),
                    compile_error: Some(if resp.timeout {
                        "inference timeout".to_string()
                    } else {
                        "empty response".to_string()
                    }),
                    timed_out: resp.timeout,
                    case_outcomes: Vec::new(),
                }
            } else {
                grade_merge_intervals_response(&resp.combined_output, compile_timeout)
            };

            if grade.passed {
                run_passed += 1;
                passed_samples += 1;
            }
            receipts.push(CodingSampleReceipt {
                run_index: run_idx,
                sample_index: sample_idx,
                seed_used,
                latency_ms: resp.latency_ms,
                ttft_ms: resp.ttft_ms,
                completion_tokens: resp.usage.completion_tokens,
                empty: resp.empty,
                timeout: resp.timeout,
                grade,
            });
        }
        per_run_pass_counts.push(run_passed);
    }

    let failed_samples = total_samples.saturating_sub(passed_samples);
    let cp_upper = if failed_samples == 0 && total_samples > 0 {
        crate::stats::clopper_pearson_zero_upper(total_samples, 0.95).ok()
    } else {
        None
    };

    Ok(CodingGateReport {
        endpoint: client.base_url().to_string(),
        model: config.model.clone(),
        runs: config.runs,
        samples_per_run: config.samples_per_run,
        total_samples,
        passed_samples,
        failed_samples,
        pass_rate: if total_samples > 0 {
            passed_samples as f64 / total_samples as f64
        } else {
            0.0
        },
        clopper_pearson_zero_upper_95: cp_upper,
        per_run_pass_counts,
        samples: receipts,
    })
}

// ============================================================================
// Tool-Calling & Structured JSON Schema Validator
// ============================================================================

/// JSON primitive type constraint for schema validation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum JsonType {
    String,
    Integer,
    Number,
    Boolean,
    Array,
    Object,
}

/// Property-level JSON schema rule.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PropertySchema {
    pub expected_type: JsonType,
    #[serde(default)]
    pub allowed_values: Vec<Value>,
}

/// Lightweight deterministic JSON Schema specification for validating tool arguments
/// or structured JSON outputs.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct JsonSchemaSpec {
    #[serde(default)]
    pub required: Vec<String>,
    #[serde(default)]
    pub properties: BTreeMap<String, PropertySchema>,
    #[serde(default = "default_true")]
    pub additional_properties: bool,
}

fn default_true() -> bool {
    true
}

/// Result of validating a JSON value against [`JsonSchemaSpec`].
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct SchemaValidationResult {
    pub valid: bool,
    pub errors: Vec<String>,
}

fn matches_json_type(val: &Value, expected: JsonType) -> bool {
    match expected {
        JsonType::String => val.is_string(),
        JsonType::Integer => val.as_i64().is_some() || val.as_u64().is_some(),
        JsonType::Number => val.is_number(),
        JsonType::Boolean => val.is_boolean(),
        JsonType::Array => val.is_array(),
        JsonType::Object => val.is_object(),
    }
}

/// Validate a JSON object against a [`JsonSchemaSpec`].
pub fn validate_json_schema(value: &Value, schema: &JsonSchemaSpec) -> SchemaValidationResult {
    let mut errors = Vec::new();
    let Some(obj) = value.as_object() else {
        return SchemaValidationResult {
            valid: false,
            errors: vec!["root JSON value must be an object".to_string()],
        };
    };

    for req_key in &schema.required {
        if !obj.contains_key(req_key) {
            errors.push(format!("missing required property '{req_key}'"));
        }
    }

    for (key, prop_val) in obj {
        if let Some(prop_schema) = schema.properties.get(key) {
            if !matches_json_type(prop_val, prop_schema.expected_type) {
                errors.push(format!(
                    "property '{key}' expected type {:?}, got {}",
                    prop_schema.expected_type, prop_val
                ));
            }
            if !prop_schema.allowed_values.is_empty()
                && !prop_schema.allowed_values.contains(prop_val)
            {
                errors.push(format!(
                    "property '{key}' value {} not in allowed enum {:?}",
                    prop_val, prop_schema.allowed_values
                ));
            }
        } else if !schema.additional_properties {
            errors.push(format!("unexpected additional property '{key}'"));
        }
    }

    SchemaValidationResult {
        valid: errors.is_empty(),
        errors,
    }
}

/// Parsed tool call extracted either from OpenAI `tool_calls` or Qwen/Zen7 XML `<tool_call>`.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ParsedToolCall {
    pub name: String,
    pub arguments: Value,
    pub action: Option<String>,
}

/// Extract the first tool call from OpenAI `tool_calls` or `<function=NAME><parameter=K>V</parameter>` XML.
pub fn extract_tool_call(output: &str, tool_calls: &[ToolCall]) -> Option<ParsedToolCall> {
    if let Some(first) = tool_calls.first() {
        let args = first.function.parsed_arguments().unwrap_or(Value::Null);
        let action = args
            .get("action")
            .and_then(|v| v.as_str().map(ToString::to_string));
        return Some(ParsedToolCall {
            name: first.function.name.clone(),
            arguments: args,
            action,
        });
    }

    static FN_RE: OnceLock<Regex> = OnceLock::new();
    static PARAM_RE: OnceLock<Regex> = OnceLock::new();
    let fn_re = FN_RE.get_or_init(|| Regex::new(r"<function=([a-zA-Z0-9_]+)>").expect("regex"));
    let param_re = PARAM_RE.get_or_init(|| {
        Regex::new(r"(?s)<parameter=([a-zA-Z0-9_]+)>\s*(.*?)\s*</parameter>").expect("regex")
    });

    let fn_cap = fn_re.captures(output)?;
    let name = fn_cap.get(1)?.as_str().to_string();
    let mut map = serde_json::Map::new();
    for cap in param_re.captures_iter(output) {
        let key = cap.get(1).map(|m| m.as_str().to_string()).unwrap_or_default();
        let raw_val = cap.get(2).map(|m| m.as_str().trim()).unwrap_or("");
        let parsed_val = serde_json::from_str::<Value>(raw_val)
            .unwrap_or_else(|_| Value::String(raw_val.to_string()));
        map.insert(key, parsed_val);
    }
    let action = map
        .get("action")
        .and_then(Value::as_str)
        .map(ToString::to_string);
    Some(ParsedToolCall {
        name,
        arguments: Value::Object(map),
        action,
    })
}

/// Expected tool call specification for Phase V §19 validation.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolCallExpectation {
    pub expected_name: String,
    pub expected_action: Option<String>,
    pub schema: Option<JsonSchemaSpec>,
}

/// Outcome of validating a tool call against [`ToolCallExpectation`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolCallValidationResult {
    pub valid: bool,
    pub parsed: Option<ParsedToolCall>,
    pub errors: Vec<String>,
}

/// Validate a model's tool call name, optional `action` parameter, and argument JSON schema.
pub fn validate_tool_call(
    output: &str,
    tool_calls: &[ToolCall],
    expected: &ToolCallExpectation,
) -> ToolCallValidationResult {
    let Some(parsed) = extract_tool_call(output, tool_calls) else {
        return ToolCallValidationResult {
            valid: false,
            parsed: None,
            errors: vec![format!(
                "no tool call emitted (expected '{}')",
                expected.expected_name
            )],
        };
    };

    let mut errors = Vec::new();
    if parsed.name != expected.expected_name {
        errors.push(format!(
            "expected tool '{}', got '{}'",
            expected.expected_name, parsed.name
        ));
    }
    if let Some(exp_act) = &expected.expected_action {
        if parsed.action.as_deref() != Some(exp_act.as_str()) {
            errors.push(format!(
                "expected action '{}', got {:?}",
                exp_act, parsed.action
            ));
        }
    }
    if let Some(schema) = &expected.schema {
        let schema_res = validate_json_schema(&parsed.arguments, schema);
        if !schema_res.valid {
            errors.extend(schema_res.errors);
        }
    }

    ToolCallValidationResult {
        valid: errors.is_empty(),
        parsed: Some(parsed),
        errors,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine_client::ToolFunctionCall;
    use serde_json::json;

    #[test]
    fn reference_merge_intervals_matches_all_five_canonical_cases() {
        for case in merge_intervals_test_cases() {
            assert_eq!(
                reference_merge_intervals(&case.input),
                case.expected,
                "reference mismatch on {}",
                case.id
            );
        }
    }

    #[test]
    fn rust_grader_passes_correct_merge_intervals_and_catches_buggy_logic() {
        let correct_resp = r#"Here is the implementation:
```rust
pub fn merge_intervals(mut intervals: Vec<Vec<i32>>) -> Vec<Vec<i32>> {
    if intervals.is_empty() {
        return Vec::new();
    }
    intervals.sort_by_key(|v| (v[0], v[1]));
    let mut out: Vec<Vec<i32>> = Vec::new();
    for iv in intervals {
        if let Some(last) = out.last_mut() {
            if iv[0] <= last[1] {
                if iv[1] > last[1] {
                    last[1] = iv[1];
                }
                continue;
            }
        }
        out.push(iv);
    }
    out
}
```"#;
        let pass_grade = grade_merge_intervals_response(correct_resp, Duration::from_secs(15));
        assert_eq!(pass_grade.mode, EvalMode::RustcSandbox);
        assert!(pass_grade.passed, "grade failed: {pass_grade:?}");
        assert_eq!(pass_grade.cases_passed, 5);
        assert_eq!(pass_grade.cases_total, 5);

        // Buggy solution: uses strict `<` instead of `<=` (fails touching) and forgets max(last[1], iv[1]) (fails nested)
        let buggy_resp = r#"```rust
pub fn merge_intervals(mut intervals: Vec<Vec<i32>>) -> Vec<Vec<i32>> {
    intervals.sort_by_key(|v| v[0]);
    let mut out: Vec<Vec<i32>> = Vec::new();
    for iv in intervals {
        if let Some(last) = out.last_mut() {
            if iv[0] < last[1] {
                last[1] = iv[1];
                continue;
            }
        }
        out.push(iv);
    }
    out
}
```"#;
        let fail_grade = grade_merge_intervals_response(buggy_resp, Duration::from_secs(15));
        assert_eq!(fail_grade.mode, EvalMode::RustcSandbox);
        assert!(!fail_grade.passed);
        assert!(fail_grade.cases_passed < 5);
    }

    #[test]
    fn json_grader_evaluates_direct_outputs_without_subprocess() {
        let good_json = r#"```json
{
  "case_1": [[1,6],[8,10],[15,18]],
  "case_2": [[1,5]],
  "case_3": [[1,7]],
  "case_4": [[1,10]],
  "case_5": []
}
```"#;
        let grade = grade_merge_intervals_response(good_json, Duration::from_secs(5));
        assert_eq!(grade.mode, EvalMode::NativeJson);
        assert!(grade.passed);
        assert_eq!(grade.cases_passed, 5);
    }

    #[test]
    fn tool_call_and_json_schema_validator_checks_openai_and_xml_formats() {
        let mut props = BTreeMap::new();
        props.insert(
            "action".to_string(),
            PropertySchema {
                expected_type: JsonType::String,
                allowed_values: vec![json!("search_text"), json!("read")],
            },
        );
        props.insert(
            "pattern".to_string(),
            PropertySchema {
                expected_type: JsonType::String,
                allowed_values: vec![],
            },
        );
        let schema = JsonSchemaSpec {
            required: vec!["action".to_string(), "pattern".to_string()],
            properties: props,
            additional_properties: false,
        };
        let expectation = ToolCallExpectation {
            expected_name: "fs".to_string(),
            expected_action: Some("search_text".to_string()),
            schema: Some(schema),
        };

        // Valid OpenAI tool_calls
        let openai_calls = vec![ToolCall {
            id: Some("call_1".to_string()),
            kind: Some("function".to_string()),
            function: ToolFunctionCall {
                name: "fs".to_string(),
                arguments: json!(r#"{"action":"search_text","pattern":"LsaConfig"}"#),
            },
        }];
        let res_ok = validate_tool_call("", &openai_calls, &expectation);
        assert!(res_ok.valid, "errors: {:?}", res_ok.errors);

        // Valid XML <tool_call>
        let xml_out = "<tool_call><function=fs><parameter=action>search_text</parameter><parameter=pattern>LsaConfig</parameter></function></tool_call>";
        let res_xml = validate_tool_call(xml_out, &[], &expectation);
        assert!(res_xml.valid, "errors: {:?}", res_xml.errors);

        // Invalid extra field + wrong action
        let bad_calls = vec![ToolCall {
            id: Some("call_2".to_string()),
            kind: Some("function".to_string()),
            function: ToolFunctionCall {
                name: "fs".to_string(),
                arguments: json!({"action": "delete", "extra": 123}),
            },
        }];
        let res_bad = validate_tool_call("", &bad_calls, &expectation);
        assert!(!res_bad.valid);
        assert!(res_bad.errors.len() >= 2);
    }
}
