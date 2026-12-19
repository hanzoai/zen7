//! Offline, descriptive Pareto comparison of complete, matched inference trials.
use clap::Parser;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::{BTreeMap, BTreeSet};
use std::path::PathBuf;

#[derive(Parser)]
struct Args {
    /// JSON array of trials following docs/pareto.md
    input: PathBuf,
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq, Eq, PartialOrd, Ord)]
#[serde(deny_unknown_fields)]
struct Cohort {
    protocol_sha256: String,
    dataset_sha256: String,
    tokenizer_sha256: String,
    hardware_sha256: String,
    decoding_sha256: String,
    budget_sha256: String,
    engine_commit: String,
    harness_commit: String,
    total: u32,
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq, Eq, PartialOrd, Ord)]
#[serde(deny_unknown_fields)]
struct Arm {
    hf_repo: String,
    hf_commit: String,
    variant_sha256: String,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct Trial {
    cohort: Cohort,
    arm: Arm,
    trial: u32,
    receipt_sha256: String,
    answered: u32,
    correct: u32,
    p95_ms: f64,
    tokens_per_second: f64,
    peak_mib: f64,
}

fn pinned(value: &str, len: usize) -> bool {
    value.len() == len
        && value
            .bytes()
            .all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase())
        && value.bytes().any(|b| b != b'0')
}

impl Trial {
    fn valid(&self) -> bool {
        let c = &self.cohort;
        let repo = &self.arm.hf_repo;
        let components: Vec<_> = repo.split('/').collect();
        components.len() == 2
            && components.iter().all(|part| {
                !part.is_empty()
                    && !part.starts_with(['.', '-'])
                    && !part.ends_with(['.', '-'])
                    && part
                        .bytes()
                        .all(|b| b.is_ascii_alphanumeric() || b"_-.".contains(&b))
            })
            && [
                &c.protocol_sha256,
                &c.dataset_sha256,
                &c.tokenizer_sha256,
                &c.hardware_sha256,
                &c.decoding_sha256,
                &c.budget_sha256,
                &self.arm.variant_sha256,
                &self.receipt_sha256,
            ]
            .into_iter()
            .all(|s| pinned(s, 64))
            && [&c.engine_commit, &c.harness_commit, &self.arm.hf_commit]
                .into_iter()
                .all(|s| pinned(s, 40))
            && c.total > 0
            && self.answered == c.total
            && self.correct <= self.answered
            && [self.p95_ms, self.tokens_per_second, self.peak_mib]
                .into_iter()
                .all(|x| x.is_finite() && x > 0.0)
    }
}

type Repeats = BTreeMap<u32, Trial>;
type Groups = BTreeMap<Cohort, BTreeMap<Arm, Repeats>>;

#[derive(Debug, Serialize)]
struct Point {
    arm: Arm,
    accuracy: f64,
    median_p95_ms: f64,
    median_tokens_per_second: f64,
    peak_mib: f64,
    receipts_by_trial: BTreeMap<u32, String>,
}

fn median(mut values: Vec<f64>) -> f64 {
    values.sort_by(f64::total_cmp);
    let lo = values[(values.len() - 1) / 2];
    let hi = values[values.len() / 2];
    lo + (hi - lo) / 2.0
}

impl Point {
    fn from_trials(arm: Arm, trials: Repeats) -> Self {
        let correct: u64 = trials.values().map(|t| u64::from(t.correct)).sum();
        let answered: u64 = trials.values().map(|t| u64::from(t.answered)).sum();
        Self {
            arm,
            accuracy: correct as f64 / answered as f64,
            median_p95_ms: median(trials.values().map(|t| t.p95_ms).collect()),
            median_tokens_per_second: median(
                trials.values().map(|t| t.tokens_per_second).collect(),
            ),
            peak_mib: trials.values().map(|t| t.peak_mib).fold(0.0, f64::max),
            receipts_by_trial: trials
                .into_iter()
                .map(|(id, t)| (id, t.receipt_sha256))
                .collect(),
        }
    }

    fn dominates(&self, other: &Point) -> bool {
        let gains = [
            self.accuracy - other.accuracy,
            other.median_p95_ms - self.median_p95_ms,
            self.median_tokens_per_second - other.median_tokens_per_second,
            other.peak_mib - self.peak_mib,
        ];
        gains.iter().all(|g| *g >= 0.0) && gains.iter().any(|g| *g > 0.0)
    }
}

fn compare(trials: Vec<Trial>) -> Result<Value, String> {
    let mut groups = Groups::new();
    let mut receipts = BTreeSet::new();
    for (i, t) in trials.into_iter().enumerate() {
        if !t.valid() {
            return Err(format!("invalid pin or incomplete measurement at row {i}"));
        }
        if !receipts.insert(t.receipt_sha256.clone()) {
            return Err(format!("reused receipt at row {i}"));
        }
        let repeats = groups
            .entry(t.cohort.clone())
            .or_default()
            .entry(t.arm.clone())
            .or_default();
        if repeats.insert(t.trial, t).is_some() {
            return Err(format!("duplicate arm and trial at row {i}"));
        }
    }
    let mut comparisons = Vec::new();
    let mut excluded = Vec::new();
    for (cohort, arms) in groups {
        let has_zen = arms
            .keys()
            .any(|a| a.hf_repo.to_ascii_lowercase().starts_with("zenlm/zen7-"));
        let has_control = arms
            .keys()
            .any(|a| !a.hf_repo.to_ascii_lowercase().starts_with("zenlm/"));
        let (_, first) = arms.first_key_value().unwrap();
        if !has_zen
            || !has_control
            || first.len() < 2
            || arms.values().any(|r| r.keys().ne(first.keys()))
        {
            excluded.push(json!({"cohort":cohort,"reason":"requires Zen 7, an external control and the same two or more trial IDs for every arm"}));
            continue;
        }
        let points: Vec<_> = arms
            .into_iter()
            .map(|(a, r)| Point::from_trials(a, r))
            .collect();
        let mut rows = Vec::new();
        for p in &points {
            let better: Vec<_> = points
                .iter()
                .filter(|q| q.dominates(p))
                .map(|q| &q.arm)
                .collect();
            rows.push(json!({"point":p,"non_dominated":better.is_empty(),"dominated_by":better}));
        }
        comparisons.push(json!({"cohort":cohort,"arms":rows}));
    }
    if comparisons.is_empty() {
        return Err(format!(
            "no matched replicated controls; excluded cohorts: {}",
            json!(excluded)
        ));
    }
    Ok(json!({"schema":"zen7-frontier/v1","comparisons":comparisons,"excluded":excluded}))
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let trials = serde_json::from_reader(std::fs::File::open(Args::parse().input)?)?;
    println!("{}", serde_json::to_string_pretty(&compare(trials)?)?);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rows() -> Vec<Trial> {
        (1..=4)
            .map(|i| Trial {
                cohort: Cohort {
                    protocol_sha256: "2".repeat(64),
                    dataset_sha256: "a".repeat(64),
                    tokenizer_sha256: "b".repeat(64),
                    hardware_sha256: "c".repeat(64),
                    decoding_sha256: "d".repeat(64),
                    budget_sha256: "e".repeat(64),
                    engine_commit: "f".repeat(40),
                    harness_commit: "a".repeat(40),
                    total: 10,
                },
                arm: Arm {
                    hf_repo: if i <= 2 {
                        "zenlm/zen7-test"
                    } else {
                        "peer/test"
                    }
                    .into(),
                    hf_commit: if i <= 2 { "b" } else { "c" }.repeat(40),
                    variant_sha256: "f".repeat(64),
                },
                trial: (i - 1) % 2,
                receipt_sha256: format!("{i:064x}"),
                answered: 10,
                correct: 7,
                p95_ms: 50.0,
                tokens_per_second: 10.0,
                peak_mib: 100.0,
            })
            .collect()
    }

    fn frontier_count(r: Vec<Trial>) -> usize {
        compare(r).unwrap()["comparisons"][0]["arms"]
            .as_array()
            .unwrap()
            .iter()
            .filter(|p| p["non_dominated"] == true)
            .count()
    }

    #[test]
    fn ties_tradeoffs_and_dominance() {
        let mut r = rows();
        assert_eq!(frontier_count(r.clone()), 2);
        r[0].correct = 8;
        assert_eq!(frontier_count(r.clone()), 1);
        r[0].peak_mib = 101.0;
        assert_eq!(frontier_count(r), 2);
    }

    #[test]
    fn rejects_unmatched_unreplicated_and_invalid_trials() {
        for change in [
            |r: &mut Trial| r.cohort.budget_sha256 = "3".repeat(64),
            |r: &mut Trial| r.arm.hf_commit = "main".into(),
            |r: &mut Trial| r.trial = 1,
            |r: &mut Trial| r.receipt_sha256 = format!("{:064x}", 2),
            |r: &mut Trial| r.answered = 9,
            |r: &mut Trial| r.correct = 11,
            |r: &mut Trial| r.p95_ms = f64::NAN,
            |r: &mut Trial| r.tokens_per_second = 0.0,
        ] {
            let mut r = rows();
            change(&mut r[0]);
            assert!(compare(r).is_err());
        }
        assert!(compare(rows()[..2].to_vec()).is_err());
        assert!(compare(rows()[..3].to_vec()).is_err());
    }
}
