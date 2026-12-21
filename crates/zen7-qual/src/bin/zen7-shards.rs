//! Offline safetensors layout check. Read the index and the real tensor
//! headers, including files the index doesn't list. Never edit the source.
use clap::Parser;
#[path = "shards/stage.rs"]
mod stage;

const SCALE: &str = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.weight_scale";
use serde::{
    de::{Error as _, MapAccess, Visitor},
    Deserialize, Deserializer, Serialize,
};
use sha2::{Digest, Sha256};
use std::{
    collections::{BTreeMap, BTreeSet},
    error::Error,
    fmt, fs,
    io::{self, Read},
    marker::PhantomData,
    path::{Path, PathBuf},
};

type Result<T> = std::result::Result<T, Box<dyn Error>>;
const INDEX: &str = "model.safetensors.index.json";
const LOOP: &str = "zen7_loop_weights.safetensors";
const LIMIT: u64 = 100_000_000;

#[derive(Parser)]
struct Args {
    /// Model directory. With --headers, use a directory holding the index and range captures.
    directory: PathBuf,
    /// Snapshot manifest containing sizes and checksums for header-only verification.
    #[arg(long)]
    headers: Option<PathBuf>,
    /// Create a checked model/ and a separate auxiliary/ in a NEW directory.
    #[arg(long, requires = "pins", conflicts_with = "headers")]
    stage: Option<PathBuf>,
    /// Trusted immutable source manifest. Verify index and every local shard byte.
    #[arg(long, conflicts_with = "headers")]
    pins: Option<PathBuf>,
    /// Use read-only-by-convention links to immutable local weights to conserve space.
    #[cfg(unix)]
    #[arg(long, requires = "stage")]
    link: bool,
}

// Duplicate object members must not be collapsed by a generic JSON parser.
fn unique<'de, D: Deserializer<'de>, T: Deserialize<'de>>(
    d: D,
) -> std::result::Result<BTreeMap<String, T>, D::Error> {
    struct Pairs<T>(PhantomData<T>);
    impl<'de, T: Deserialize<'de>> Visitor<'de> for Pairs<T> {
        type Value = BTreeMap<String, T>;
        fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            f.write_str("an object with unique names")
        }
        fn visit_map<A: MapAccess<'de>>(
            self,
            mut map: A,
        ) -> std::result::Result<Self::Value, A::Error> {
            let mut out = BTreeMap::new();
            while let Some(k) = map.next_key::<String>()? {
                if k.is_empty() || out.contains_key(&k) {
                    return Err(A::Error::custom(format!("empty or duplicate key {k:?}")));
                }
                out.insert(k, map.next_value()?);
            }
            Ok(out)
        }
    }
    d.deserialize_map(Pairs(PhantomData))
}
#[derive(Deserialize, Serialize)]
struct Index {
    #[serde(default)]
    metadata: serde_json::Value,
    #[serde(deserialize_with = "unique")]
    weight_map: BTreeMap<String, String>,
}
#[derive(Deserialize, Serialize, Clone, Debug, PartialEq, Eq)]
struct Tensor {
    dtype: String,
    shape: Vec<u64>,
    data_offsets: [u64; 2],
}

#[derive(Deserialize)]
struct Snapshot {
    repo: String,
    revision: String,
    index_sha256: String,
    files: Vec<Capture>,
}
#[derive(Deserialize)]
struct Capture {
    name: String,
    bytes: u64,
    #[serde(default)]
    header: String,
    #[serde(default)]
    header_sha256: String,
    file_sha256: String,
}

struct Shard {
    name: String,
    path: PathBuf,
    data_start: u64,
    tensors: BTreeMap<String, Tensor>,
    meta: Option<serde_json::Value>,
}

#[derive(Serialize, Default)]
struct Report {
    source: String,
    index_sha256: String,
    full_payloads_verified: bool,
    #[serde(skip_serializing_if = "BTreeMap::is_empty")]
    verified_sha256: BTreeMap<String, String>,
    extra_files: Vec<String>,
    indexed: usize,
    physical: usize,
    indexed_bytes: u64,
    declared_bytes: Option<u64>,
    files: BTreeMap<String, usize>,
    duplicates: BTreeMap<String, Vec<String>>,
    missing: Vec<String>,
    misplaced: Vec<String>,
    unindexed: BTreeMap<String, Vec<String>>,
    core_layout_ok: bool,
    strict_layout_ok: bool,
}

fn leaf(s: &str) -> Result<&str> {
    if s.is_empty() || s == "." || s == ".." || s.contains(['/', '\\', ':', '\0']) {
        return Err("expected a flat filename".into());
    }
    Ok(s)
}
fn bounded(path: &Path) -> Result<Vec<u8>> {
    let mut b = Vec::new();
    if !path.is_file() {
        return Err(format!("expected regular metadata file: {}", path.display()).into());
    }
    fs::File::open(path)?.take(LIMIT + 1).read_to_end(&mut b)?;
    if b.len() as u64 > LIMIT {
        return Err("input over metadata limit".into());
    }
    Ok(b)
}
fn sha(b: &[u8]) -> String {
    format!("{:x}", Sha256::digest(b))
}
fn matches_digest(s: &str, n: usize) -> bool {
    s.len() == n && s.bytes().all(|c| c.is_ascii_hexdigit())
}
fn expected_size(t: &Tensor) -> Option<u64> {
    let bits = match t.dtype.as_str() {
        "F4" => 4,
        "F6_E2M3" | "F6_E3M2" => 6,
        "BOOL" | "U8" | "I8" | "F8_E4M3" | "F8_E5M2" | "F8_E8M0" | "F8_E4M3FN" | "F8_E4M3FNUZ"
        | "F8_E5M2FNUZ" => 8,
        "U16" | "I16" | "F16" | "BF16" => 16,
        "U32" | "I32" | "F32" => 32,
        "U64" | "I64" | "F64" | "C64" => 64,
        _ => return None,
    };
    let n = t
        .shape
        .iter()
        .try_fold(1_u64, |v, x| v.checked_mul(*x))?
        .checked_mul(bits)?;
    n.is_multiple_of(8).then_some(n / 8)
}
fn inspect(name: &str, path: PathBuf, capture: Option<&Capture>) -> Result<Shard> {
    if !leaf(name)?.ends_with(".safetensors") {
        return Err("invalid weight filename".into());
    }
    if !path.is_file() {
        return Err(format!("not a regular shard: {name}").into());
    }
    let mut f = fs::File::open(&path)?;
    let mut prefix = [0; 8];
    f.read_exact(&mut prefix)?;
    let len = u64::from_le_bytes(prefix);
    if !(2..=LIMIT).contains(&len) {
        return Err(format!("invalid header length in {name}").into());
    }
    let data_start = len + 8;
    let mut buf = vec![0; len as usize];
    f.read_exact(&mut buf)?;
    if buf[0] != b'{' {
        return Err(format!("malformed safetensors header in {name}").into());
    }
    let size = f.metadata()?.len();
    let size = if let Some(c) = capture {
        if size != data_start
            || !matches_digest(&c.file_sha256, 64)
            || format!(
                "{:x}",
                Sha256::new()
                    .chain_update(prefix)
                    .chain_update(&buf)
                    .finalize()
            ) != c.header_sha256
        {
            return Err(format!("wrong range or digest for {name}").into());
        }
        c.bytes
    } else {
        size
    };
    let mut de = serde_json::Deserializer::from_slice(&buf);
    let mut records: BTreeMap<String, serde_json::Value> = unique(&mut de)?;
    de.end()?;
    let meta = records.remove("__metadata__").filter(|v| !v.is_null());
    if let Some(m) = &meta {
        if !m
            .as_object()
            .is_some_and(|o| o.values().all(|v| v.is_string()))
        {
            return Err(format!("invalid metadata in {name}").into());
        }
    }
    let mut tensors = BTreeMap::new();
    for (key, value) in records {
        let t: Tensor = serde_json::from_value(value)?;
        let [start, end] = t.data_offsets;
        if start > end || expected_size(&t) != Some(end - start) {
            return Err(format!(
                "shape, dtype or offset mismatch in {name} for {key} ({})",
                t.dtype
            )
            .into());
        }
        tensors.insert(key, t);
    }
    if tensors.is_empty() {
        return Err(format!("empty shard: {name}").into());
    }
    let mut offsets: Vec<_> = tensors.values().map(|t| t.data_offsets).collect();
    offsets.sort_unstable();
    let mut cursor = 0;
    for [start, end] in offsets {
        if start != cursor {
            return Err(format!("gap or overlap in {name} at {start}").into());
        }
        cursor = end;
    }
    if data_start.checked_add(cursor) != Some(size) {
        return Err(format!("payload length mismatch in {name}").into());
    }
    Ok(Shard {
        name: name.into(),
        path,
        data_start,
        tensors,
        meta,
    })
}

fn read_package(dir: &Path, manifest: Option<&Path>) -> Result<(Index, Vec<Shard>, Report)> {
    let buf = bounded(&dir.join(INDEX))?;
    let index: Index = serde_json::from_slice(&buf)?;
    if index.weight_map.is_empty() {
        return Err("empty index".into());
    }
    for name in index.weight_map.values() {
        if !leaf(name)?.ends_with(".safetensors") {
            return Err("non-safetensors index entry".into());
        }
    }
    let mut report = Report {
        source: "local headers".into(),
        index_sha256: sha(&buf),
        indexed: index.weight_map.len(),
        declared_bytes: index.metadata.get("total_size").and_then(|s| s.as_u64()),
        ..Report::default()
    };
    if index.metadata.get("total_size").is_some() && report.declared_bytes.is_none() {
        return Err("invalid total_size".into());
    }
    let mut shards = Vec::new();
    if let Some(path) = manifest {
        let m: Snapshot = serde_json::from_slice(&bounded(path)?)?;
        if m.index_sha256 != report.index_sha256
            || !matches_digest(&m.revision, 40)
            || m.repo.is_empty()
        {
            return Err("index digest or revision mismatch".into());
        }
        report.source = format!("{}@{} (header captures)", m.repo, m.revision);
        let mut seen = BTreeSet::new();
        for c in &m.files {
            if !seen.insert(&c.header) {
                return Err("reused header capture".into());
            }
            shards.push(inspect(&c.name, dir.join(leaf(&c.header)?), Some(c))?);
        }
    } else {
        for e in fs::read_dir(dir)? {
            let p = e?.path();
            if p.extension().is_some_and(|v| v == "safetensors") {
                let filename = p
                    .file_name()
                    .and_then(|s| s.to_str())
                    .ok_or("invalid filename")?
                    .to_owned();
                shards.push(inspect(&filename, p, None)?);
            }
        }
    }
    if shards.is_empty() {
        return Err("no safetensors files".into());
    }
    shards.sort_by(|a, b| a.name.cmp(&b.name));
    let mut here: BTreeMap<&str, Vec<&str>> = BTreeMap::new();
    let owners: BTreeSet<_> = index.weight_map.values().collect();
    for s in &shards {
        if !owners.contains(&s.name) {
            report.extra_files.push(s.name.clone());
        }
        if report
            .files
            .insert(s.name.clone(), s.tensors.len())
            .is_some()
        {
            return Err("duplicate file".into());
        }
        for (key, t) in &s.tensors {
            report.physical += 1;
            here.entry(key).or_default().push(&s.name);
            match index.weight_map.get(key) {
                Some(owner) if owner == &s.name => {
                    report.indexed_bytes = report
                        .indexed_bytes
                        .checked_add(t.data_offsets[1] - t.data_offsets[0])
                        .ok_or("size overflow")?;
                }
                None => report
                    .unindexed
                    .entry(s.name.clone())
                    .or_default()
                    .push(key.clone()),
                _ => {}
            }
        }
    }
    for (key, paths) in &here {
        if paths.len() > 1 {
            report.duplicates.insert(
                key.to_string(),
                paths.iter().map(|p| p.to_string()).collect(),
            );
        }
    }
    for (key, owner) in &index.weight_map {
        match here.get(key.as_str()) {
            None => report.missing.push(key.clone()),
            Some(names) if !names.contains(&owner.as_str()) => report.misplaced.push(key.clone()),
            _ => {}
        }
    }
    report.core_layout_ok = report.missing.is_empty()
        && report.misplaced.is_empty()
        && report.duplicates.is_empty()
        && report.extra_files.iter().all(|n| n == LOOP)
        && report.unindexed.iter().all(|(n, keys)| {
            n == LOOP && !owners.contains(n) && keys.iter().all(|k| k.starts_with("zen7_loop."))
        })
        && report
            .declared_bytes
            .is_none_or(|n| n == report.indexed_bytes);
    report.strict_layout_ok = report.core_layout_ok && report.unindexed.is_empty();
    Ok((index, shards, report))
}

fn main() -> Result<()> {
    let args = Args::parse();
    let (index, shards, mut report) = read_package(&args.directory, args.headers.as_deref())?;
    if let Some(pins) = &args.pins {
        stage::verify(&shards, &mut report, pins)?;
    }
    if let Some(out) = &args.stage {
        #[cfg(unix)]
        let link = args.link;
        #[cfg(not(unix))]
        let link = false;
        let receipt = stage::export(&args.directory, out, link, &index, &shards, &report)?;
        println!("{}", serde_json::to_string_pretty(&receipt)?);
        return Ok(());
    }
    println!("{}", serde_json::to_string_pretty(&report)?);
    if !report.strict_layout_ok {
        return Err(io::Error::other("strict safetensors layout check failed").into());
    }
    Ok(())
}

#[cfg(test)]
#[path = "shards/tests.rs"]
mod tests;
