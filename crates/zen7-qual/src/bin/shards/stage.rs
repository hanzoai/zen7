//! Content checks and transactional export for converters which enumerate every shard.
use super::*;
use std::io::{BufWriter, Seek, SeekFrom, Write};

fn file_hash(path: &Path) -> Result<String> {
    let mut reader = fs::File::open(path)?;
    let mut digest = Sha256::new();
    let mut buf = vec![0; 1024 * 1024];
    loop {
        let n = reader.read(&mut buf)?;
        if n == 0 {
            break;
        }
        digest.update(&buf[..n]);
    }
    Ok(format!("{:x}", digest.finalize()))
}

pub(super) fn verify(shards: &[Shard], report: &mut Report, path: &Path) -> Result<()> {
    let snapshot: Snapshot = serde_json::from_slice(&bounded(path)?)?;
    if !matches_digest(&snapshot.revision, 40)
        || snapshot.repo != "zenlm/zen7-35b-a3b-nvfp4"
        || snapshot.index_sha256 != report.index_sha256
        || snapshot.files.len() != shards.len()
    {
        return Err("wrong source, revision, index or number of shards".into());
    }
    let mut expected = BTreeMap::new();
    for pin in &snapshot.files {
        if expected.insert(leaf(&pin.name)?, pin).is_some() {
            return Err("duplicate source pin".into());
        }
    }
    for shard in shards {
        let pin = expected
            .remove(shard.name.as_str())
            .ok_or("unpinned weight")?;
        if fs::metadata(&shard.path)?.len() != pin.bytes
            || !matches_digest(&pin.file_sha256, 64)
            || file_hash(&shard.path)? != pin.file_sha256
        {
            return Err(format!("size or SHA-256 mismatch in {}", shard.name).into());
        }
    }
    report.verified_sha256 = snapshot
        .files
        .iter()
        .map(|p| (p.name.clone(), p.file_sha256.clone()))
        .collect();
    report.source = format!("{}@{}", snapshot.repo, snapshot.revision);
    report.full_payloads_verified = true;
    Ok(())
}

// Only the published one-element F32 scale may be collapsed. Never choose
// between conflicting values or silently remove unknown/unindexed tensors.
fn duplicate(shards: &[Shard], report: &Report, index: &Index) -> Result<Option<String>> {
    if !report.missing.is_empty()
        || !report.misplaced.is_empty()
        || report
            .declared_bytes
            .is_some_and(|b| b != report.indexed_bytes)
        || report.extra_files.iter().any(|n| n != LOOP)
        || report.unindexed.iter().any(|(n, keys)| {
            n != LOOP
                || report.files[n] != keys.len()
                || keys.iter().any(|k| !k.starts_with("zen7_loop."))
        })
    {
        return Err("refusing incomplete, misplaced or unknown weights".into());
    }
    if report.duplicates.is_empty() {
        return Ok(None);
    }
    let copies = report.duplicates.get(SCALE).ok_or("unexpected duplicate")?;
    if report.duplicates.len() != 1 || copies.len() != 2 || copies.iter().any(|n| n == LOOP) {
        return Err("unexpected duplicates".into());
    }
    let owner = index.weight_map.get(SCALE).ok_or("missing scale owner")?;
    let mut values = Vec::new();
    for shard in shards {
        if let Some(t) = shard.tensors.get(SCALE) {
            if t.dtype != "F32" || t.shape != [1] {
                return Err("unexpected scale shape or dtype".into());
            }
            let mut f = fs::File::open(&shard.path)?;
            let mut bytes = [0; 4];
            f.seek(SeekFrom::Start(shard.data_start + t.data_offsets[0]))?;
            f.read_exact(&mut bytes)?;
            values.push(bytes);
        }
    }
    if values.len() != 2 || values[0] != values[1] {
        return Err("scale copies differ".into());
    }
    Ok(Some(
        copies
            .iter()
            .find(|p| *p != owner)
            .ok_or("no redundant scale")?
            .clone(),
    ))
}

fn payload_hash(shard: &Shard, skip: Option<[u64; 2]>) -> Result<String> {
    let mut file = fs::File::open(&shard.path)?;
    file.seek(SeekFrom::Start(shard.data_start))?;
    let mut digest = Sha256::new();
    if let Some([lo, hi]) = skip {
        if io::copy(&mut (&mut file).take(lo), &mut digest)? != lo {
            return Err("truncated prefix".into());
        }
        file.seek(SeekFrom::Start(shard.data_start + hi))?;
    }
    io::copy(&mut file, &mut digest)?;
    Ok(format!("{:x}", digest.finalize()))
}

fn rewrite(shard: &Shard, path: &Path) -> Result<()> {
    let [lo, hi] = shard.tensors[SCALE].data_offsets;
    let mut items = BTreeMap::new();
    if let Some(meta) = &shard.meta {
        items.insert("__metadata__", meta.clone());
    }
    for (key, t) in &shard.tensors {
        if key == SCALE {
            continue;
        }
        let mut updated = t.clone();
        if updated.data_offsets[0] >= hi {
            for x in &mut updated.data_offsets {
                *x -= hi - lo;
            }
        }
        items.insert(key, serde_json::to_value(updated)?);
    }
    let mut header = serde_json::to_vec(&items)?;
    header.resize(header.len().next_multiple_of(8), b' ');
    if header.len() as u64 > LIMIT {
        return Err("rewritten header too large".into());
    }
    let mut output = BufWriter::new(fs::File::create_new(path)?);
    output.write_all(&(header.len() as u64).to_le_bytes())?;
    output.write_all(&header)?;
    let mut input = fs::File::open(&shard.path)?;
    input.seek(SeekFrom::Start(shard.data_start))?;
    if io::copy(&mut (&mut input).take(lo), &mut output)? != lo {
        return Err("truncated before scale".into());
    }
    input.seek(SeekFrom::Start(shard.data_start + hi))?;
    io::copy(&mut input, &mut output)?;
    output.flush()?;
    Ok(())
}

#[derive(Serialize)]
pub(super) struct Receipt<'a> {
    source: &'a Report,
    stage: Report,
    links: bool,
    rewritten: Option<String>,
    sha256: BTreeMap<String, String>,
}

pub(super) fn export<'a>(
    dir: &Path,
    out: &Path,
    link: bool,
    index: &Index,
    shards: &[Shard],
    report: &'a Report,
) -> Result<Receipt<'a>> {
    if !report.full_payloads_verified {
        return Err("stage requires verified source bytes".into());
    }
    let rewrite_name = duplicate(shards, report, index)?;
    let parent = out
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    if out.file_name().is_none() || parent.canonicalize()?.starts_with(dir.canonicalize()?) {
        return Err("output must be outside the source".into());
    }
    // Reserve the output name exclusively. A converter can only see model/
    // after both its layout and the auxiliary export have been verified.
    fs::create_dir(out)?;
    let result = (|| -> Result<_> {
        let tmp = tempfile::tempdir_in(out)?;
        let base = tmp.path().join("model");
        let aux = tmp.path().join("auxiliary");
        fs::create_dir(&base)?;
        fs::create_dir(&aux)?;
        let mut digests = BTreeMap::new();
        // Never run or copy remote code. Only carry static converter inputs.
        for name in [
            INDEX,
            "config.json",
            "generation_config.json",
            "hf_quant_config.json",
            "tokenizer.json",
            "tokenizer_config.json",
            "tiktoken.model",
            "chat_template.jinja",
            "preprocessor_config.json",
            "processor_config.json",
            "video_preprocessor_config.json",
            "LICENSE",
            "NOTICE",
        ] {
            let source = dir.join(name);
            if name == INDEX || source.try_exists()? {
                if !source.is_file() {
                    return Err(format!("invalid {name}").into());
                }
                let dst = base.join(name);
                fs::copy(&source, &dst)?;
                digests.insert(format!("model/{name}"), file_hash(&dst)?);
            }
        }
        for shard in shards {
            let name = &shard.name;
            let side = report.extra_files.contains(name);
            let prefix = if side { "auxiliary" } else { "model" };
            let dst = tmp.path().join(prefix).join(name);
            if Some(name) == rewrite_name.as_ref() {
                rewrite(shard, &dst)?;
            } else if link {
                #[cfg(unix)]
                std::os::unix::fs::symlink(shard.path.canonicalize()?, &dst)?;
                #[cfg(not(unix))]
                return Err("links require Unix".into());
            } else {
                fs::copy(&shard.path, &dst)?;
            }
            let digest = file_hash(&dst)?;
            if Some(name) == rewrite_name.as_ref() {
                let output = inspect(name, dst.clone(), None)?;
                if output.meta != shard.meta
                    || output.tensors.len() + 1 != shard.tensors.len()
                    || payload_hash(&output, None)?
                        != payload_hash(shard, Some(shard.tensors[SCALE].data_offsets))?
                    || file_hash(&shard.path)? != report.verified_sha256[name]
                {
                    return Err("rewritten shard does not preserve the source values".into());
                }
            } else if digest != report.verified_sha256[name] {
                return Err(format!("staged weight differs: {name}").into());
            }
            digests.insert(format!("{prefix}/{name}"), digest);
        }
        let (_, _, stage) = read_package(&base, None)?;
        if !stage.strict_layout_ok
            || stage.index_sha256 != report.index_sha256
            || report.indexed_bytes != stage.indexed_bytes
        {
            return Err("staged package differs from source index".into());
        }
        let receipt = Receipt {
            source: report,
            stage,
            links: link,
            rewritten: rewrite_name,
            sha256: digests,
        };
        fs::write(
            tmp.path().join("receipt.json"),
            serde_json::to_vec_pretty(&receipt)?,
        )?;
        fs::rename(aux, out.join("auxiliary"))?;
        fs::rename(tmp.path().join("receipt.json"), out.join("receipt.json"))?;
        fs::rename(base, out.join("model"))?;
        Ok(receipt)
    })();
    if result.is_err() {
        let _ = fs::remove_dir(out);
    }
    result
}
