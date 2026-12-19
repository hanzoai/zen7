//! Resolve public Zen 7 weights by Hub revision and content identifier.
//! No downloads of model payloads, no local cache lookup and no writes to the Hub.
use clap::Parser;
use serde::{Deserialize, Serialize};
use std::{
    collections::{BTreeMap, BTreeSet},
    error::Error,
    time::Duration,
};

#[derive(Parser)]
struct Args {
    /// Print a new candidate inventory to stdout. Never rewrites the checked-in file.
    #[arg(long)]
    snapshot: bool,
    /// Recheck the locked revisions instead of current main.
    #[arg(long, conflicts_with = "snapshot")]
    pinned: bool,
}

#[derive(Debug, Deserialize, Serialize, Eq, PartialEq)]
#[serde(deny_unknown_fields)]
struct Lock {
    schema: String,
    models: Vec<Model>,
}
#[derive(Debug, Deserialize, Serialize, Eq, PartialEq)]
#[serde(deny_unknown_fields)]
struct Model {
    repo: String,
    revision: String,
    weights: BTreeMap<String, Payload>,
}
#[derive(Debug, Deserialize, Serialize, Eq, PartialEq)]
#[serde(deny_unknown_fields)]
struct Payload {
    sha256: String,
    bytes: u64,
}
#[derive(Deserialize)]
struct Hub {
    id: String,
    sha: String,
    private: bool,
    gated: serde_json::Value,
    siblings: Vec<File>,
}
#[derive(Deserialize)]
struct File {
    rfilename: String,
    size: u64,
    lfs: Option<Lfs>,
}
#[derive(Deserialize)]
struct Lfs {
    sha256: String,
    size: u64,
}

fn digest(x: &str, n: usize) -> bool {
    x.len() == n
        && x.bytes()
            .all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase())
        && x.bytes().any(|b| b != b'0')
}
fn weight(name: &str) -> bool {
    let name = name.to_ascii_lowercase();
    [".safetensors", ".gguf", ".bin", ".pt", ".pth"]
        .iter()
        .any(|ext| name.ends_with(ext))
}
fn valid_repo(repo: &str) -> bool {
    repo.starts_with("zenlm/zen7-")
        && repo[6..]
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b"._-".contains(&b))
}
fn from_hub(repo: &str, hub: Hub) -> Result<Model, String> {
    if hub.id != repo || !digest(&hub.sha, 40) || hub.private || hub.gated != false {
        return Err(format!(
            "unexpected Hub identity, visibility or revision for {repo}"
        ));
    }
    let mut weights = BTreeMap::new();
    for entry in hub.siblings {
        let name = entry.rfilename;
        if !weight(&name) {
            continue;
        }
        let lfs = entry
            .lfs
            .ok_or_else(|| format!("missing LFS metadata on {repo}/{name}"))?;
        if !digest(&lfs.sha256, 64)
            || lfs.size != entry.size
            || entry.size == 0
            || weights
                .insert(
                    name.clone(),
                    Payload {
                        sha256: lfs.sha256,
                        bytes: entry.size,
                    },
                )
                .is_some()
        {
            return Err(format!("ambiguous weight metadata on {repo}/{name}"));
        }
    }
    if weights.is_empty() {
        return Err(format!("no weights on {repo}"));
    }
    Ok(Model {
        repo: repo.into(),
        revision: hub.sha,
        weights,
    })
}
fn inventory() -> Result<Lock, Box<dyn Error>> {
    let lock: Lock = serde_json::from_str(include_str!(
        "../../../../manifests/huggingface.weights.json"
    ))?;
    let mut seen = BTreeSet::new();
    if lock.schema != "zen7.hf-weights.v1"
        || lock.models.is_empty()
        || lock.models.iter().any(|m| {
            !valid_repo(&m.repo)
                || !seen.insert(m.repo.clone())
                || !digest(&m.revision, 40)
                || m.weights.is_empty()
                || m.weights
                    .iter()
                    .any(|(file, p)| !weight(file) || !digest(&p.sha256, 64) || p.bytes == 0)
        })
    {
        return Err("invalid HF weight lock".into());
    }
    Ok(lock)
}
fn checksum_conflicts(m: &Model, sums: &str) -> Result<Vec<String>, String> {
    let mut seen = BTreeMap::new();
    for line in sums.lines().filter(|line| !line.trim().is_empty()) {
        let (sha, name) = line
            .split_once(char::is_whitespace)
            .ok_or("invalid SHA256SUMS record")?;
        let name = name
            .trim_start()
            .trim_start_matches('*')
            .trim_start_matches("./");
        if !weight(name) {
            continue;
        }
        if !digest(sha, 64) || seen.insert(name, sha).is_some() {
            return Err(format!("invalid or duplicate checksum for {name}"));
        }
    }
    let names: BTreeSet<_> = m
        .weights
        .keys()
        .map(String::as_str)
        .chain(seen.keys().copied())
        .collect();
    Ok(names
        .into_iter()
        .filter(|s| m.weights.get(*s).map(|p| p.sha256.as_str()) != seen.get(*s).copied())
        .map(str::to_owned)
        .collect())
}
fn main() -> Result<(), Box<dyn Error>> {
    let args = Args::parse();
    let locked = inventory()?;
    let client = ureq::AgentBuilder::new()
        .timeout(Duration::from_secs(45))
        .build();
    let mut observed = Vec::new();
    let mut targets = locked
        .models
        .iter()
        .map(|m| (m.repo.clone(), Some(m)))
        .collect::<BTreeMap<_, _>>();
    let mut failures = 0;
    // The lock cannot tell us when a new variant has appeared. Fail on drift
    // instead of silently excluding a new experiment from the next comparison.
    if !args.pinned {
        #[derive(Deserialize)]
        struct Entry {
            id: String,
        }
        let response = client
            .get("https://huggingface.co/api/models?author=zenlm&search=zen7&limit=100")
            .call()?;
        if response
            .header("Link")
            .is_some_and(|s| s.contains("rel=\"next\""))
        {
            return Err("HF inventory is paginated, refusing a partial comparison".into());
        }
        let entries: Vec<Entry> = response.into_json()?;
        let remote: BTreeSet<_> = entries
            .into_iter()
            .map(|e| e.id)
            .filter(|s| valid_repo(s))
            .collect();
        let expected: BTreeSet<_> = locked.models.iter().map(|m| m.repo.clone()).collect();
        if remote.is_empty() {
            return Err("no public Zen 7 models found on the Hub".into());
        }
        if args.snapshot {
            // Include newly discovered public variants in the proposal. Still flag
            // every membership change, and never mutate the lock automatically.
            targets.retain(|repo, _| remote.contains(repo));
            for repo in &remote {
                targets.entry(repo.clone()).or_insert(None);
            }
        }
        for repo in remote.symmetric_difference(&expected) {
            failures += 1;
            eprintln!("{repo}: Hub inventory and lock differ, review repository membership");
        }
    }
    for (repo, model) in &targets {
        let revision = if args.pinned {
            model.ok_or("missing pinned model")?.revision.as_str()
        } else {
            "main"
        };

        let hub: Hub = client
            .get(&format!(
                "https://huggingface.co/api/models/{repo}/revision/{revision}?blobs=true"
            ))
            .call()?
            .into_json()?;
        let sums: Vec<_> = ["SHA256SUMS", "files.sha256"]
            .into_iter()
            .filter(|name| hub.siblings.iter().any(|f| f.rfilename == *name))
            .collect();
        let current = from_hub(repo, hub)?;
        if !args.snapshot && Some(&current) != *model {
            failures += 1;
            eprintln!(
                "{repo}: revision or payload changed ({} -> {})",
                model.ok_or("missing pinned model")?.revision,
                current.revision
            );
        }
        if sums.is_empty() {
            eprintln!("{repo}: no published checksum list, checked Hub metadata only");
        }
        for file in sums {
            let raw = client
                .get(&format!(
                    "https://huggingface.co/{repo}/raw/{}/{file}",
                    current.revision
                ))
                .call()?
                .into_string()?;
            for name in checksum_conflicts(&current, &raw)? {
                failures += 1;
                eprintln!(
                    "{repo}@{}: checksum disagreement for {name}",
                    current.revision
                );
            }
        }
        observed.push(current);
    }
    println!(
        "{}",
        serde_json::to_string_pretty(&Lock {
            schema: locked.schema,
            models: observed
        })?
    );
    if failures > 0 {
        return Err(format!("{failures} differences require review").into());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn lock_is_complete() {
        let lock = inventory().unwrap();
        assert_eq!(lock.models.len(), 18);
        assert_eq!(
            lock.models.iter().map(|m| m.weights.len()).sum::<usize>(),
            147
        );
        assert_eq!(
            lock.models
                .iter()
                .filter(|m| m.weights.contains_key("zen7_loop_weights.safetensors"))
                .count(),
            15
        );
    }
    #[test]
    fn stale_missing_and_extra_files_fail() {
        let model = Model {
            repo: "zenlm/zen7-test".into(),
            revision: "a".repeat(40),
            weights: BTreeMap::from([
                (
                    "a.gguf".into(),
                    Payload {
                        sha256: "1".repeat(64),
                        bytes: 32,
                    },
                ),
                (
                    "b.gguf".into(),
                    Payload {
                        sha256: "2".repeat(64),
                        bytes: 32,
                    },
                ),
            ]),
        };
        let ok = format!("{}  a.gguf\n{} *b.gguf", "1".repeat(64), "2".repeat(64));
        assert!(checksum_conflicts(&model, &ok).unwrap().is_empty());
        let bad = format!("{}  a.gguf\n{}  c.gguf", "3".repeat(64), "2".repeat(64));
        assert_eq!(
            checksum_conflicts(&model, &bad).unwrap(),
            vec!["a.gguf", "b.gguf", "c.gguf"]
        );
        assert!(checksum_conflicts(&model, &format!("{ok}\n{ok}")).is_err());
    }
    #[test]
    fn size_is_part_of_the_pin() {
        let repo = "zenlm/zen7-test";
        let hub = |bytes| Hub {
            id: repo.into(),
            sha: "a".repeat(40),
            private: false,
            gated: false.into(),
            siblings: vec![File {
                rfilename: "model.safetensors".into(),
                size: bytes,
                lfs: Some(Lfs {
                    sha256: "b".repeat(64),
                    size: bytes,
                }),
            }],
        };
        assert_ne!(
            from_hub(repo, hub(1)).unwrap(),
            from_hub(repo, hub(2)).unwrap()
        );
        assert!(from_hub(repo, hub(0)).is_err());
        let mut inconsistent = hub(1);
        inconsistent.siblings[0].size = 2;
        assert!(from_hub(repo, inconsistent).is_err());
    }
    #[test]
    fn missing_lfs_is_not_a_weight_pin() {
        let repo = "zenlm/zen7-test";
        let h = Hub {
            id: repo.into(),
            sha: "a".repeat(40),
            private: false,
            gated: false.into(),
            siblings: vec![File {
                rfilename: "model.safetensors".into(),
                size: 1,
                lfs: None,
            }],
        };
        assert!(from_hub(repo, h).is_err());
        assert!(!valid_repo("zenlm/zen7-test?anything"));
    }
}
