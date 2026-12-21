use super::*;
use serde_json::json;
const A: &str = "model-00001-of-00011.safetensors";
const B: &str = "model-00006-of-00011.safetensors";
const OWNER: &str = "zen7_loop.open_channel.test";
fn raw(p: &Path, h: &str, payload: &[u8]) {
    let mut b = (h.len() as u64).to_le_bytes().to_vec();
    b.extend(h.as_bytes());
    b.extend(payload);
    fs::write(p, b).unwrap();
}
fn item(start: u64) -> serde_json::Value {
    json!({"dtype":"F32","shape":[1],"data_offsets":[start,start+4]})
}

fn sample(dup: Option<u8>) -> tempfile::TempDir {
    let tmp = tempfile::tempdir().unwrap();
    let d = tmp.path();
    let values = json!({"metadata":{"total_size":12},"weight_map":{(SCALE):A,"first":B,"last":B}});
    fs::write(d.join(INDEX), values.to_string()).unwrap();
    raw(&d.join(A), &json!({(SCALE):item(0)}).to_string(), &[1; 4]);
    let mut buf = vec![3; 4];
    let mut shard = json!({"first":item(0),"__metadata__":{"origin":"dev"}});
    if let Some(scale) = dup {
        shard[SCALE] = item(4);
        buf.extend([scale; 4]);
    }
    shard["last"] = item(buf.len() as u64);
    buf.extend([5; 4]);
    raw(&d.join(B), &shard.to_string(), &buf);
    raw(
        &d.join(LOOP),
        &json!({(OWNER):item(0),"__metadata__":null}).to_string(),
        &[6; 4],
    );
    fs::write(d.join("config.json"), "{}").unwrap();
    fs::write(d.join("tokenization_untrusted.py"), "untouched").unwrap();
    pins(d);
    tmp
}
fn pins(d: &Path) {
    let files=[A,B,LOOP].into_iter().map(|name|{
        let body=fs::read(d.join(name)).unwrap();
        let head=u64::from_le_bytes(body[..8].try_into().unwrap()) as usize+8;
        let h=format!("{name}.header");
        fs::write(d.join(&h),&body[..head]).unwrap();
        json!({"header":h,"name":name,"bytes":body.len(),"file_sha256":sha(&body),"header_sha256":sha(&body[..head])})
    }).collect::<Vec<_>>();
    let v = json!({"repo":"zenlm/zen7-35b-a3b-nvfp4","revision":"1".repeat(40),
                 "index_sha256":sha(&fs::read(d.join(INDEX)).unwrap()),"files":files});
    fs::write(d.join("pins.json"), v.to_string()).unwrap();
}
fn run(d: &Path, out: &Path, link: bool) -> Result<()> {
    let (index, shards, mut report) = read_package(d, None)?;
    stage::verify(&shards, &mut report, &d.join("pins.json"))?;
    let _ = stage::export(d, out, link, &index, &shards, &report)?;
    Ok(())
}

#[test]
fn exports_only_indexed_weights_and_preserves_loop() {
    let src = sample(None);
    let dst = tempfile::tempdir().unwrap();
    let d = src.path();
    let out = dst.path().join("strict");
    let r = read_package(d, None).unwrap().2;
    assert!(r.core_layout_ok && !r.strict_layout_ok && !r.full_payloads_verified);
    run(d, &out, false).unwrap();
    let b = out.join("model");
    let strict = read_package(&b, None).unwrap().2;
    assert!(strict.strict_layout_ok);
    assert_eq!(
        (strict.indexed, strict.physical, strict.indexed_bytes),
        (3, 3, 12)
    );
    assert!(!b.join(LOOP).exists() && !b.join("tokenization_untrusted.py").exists());
    assert!(b.join("config.json").is_file());
    assert_eq!(
        fs::read(d.join(LOOP)).unwrap(),
        fs::read(out.join("auxiliary").join(LOOP)).unwrap()
    );
    assert_eq!(
        fs::read(d.join(INDEX)).unwrap(),
        fs::read(b.join(INDEX)).unwrap()
    );
    assert!(run(d, &out, false).is_err());
    assert!(run(d, &d.join("nested"), false).is_err());
}
#[test]
fn identical_scale_only_rewrites_non_owner() {
    let src = sample(Some(1));
    let dst = tempfile::tempdir().unwrap();
    let d = src.path();
    let out = dst.path().join("strict");
    let before = fs::read(d.join(B)).unwrap();
    let r = read_package(d, None).unwrap().2;
    assert_eq!(r.duplicates[SCALE], [A, B]);
    assert!(!r.core_layout_ok);
    run(d, &out, false).unwrap();
    let b = out.join("model");
    let s = inspect(B, b.join(B), None).unwrap();
    assert_eq!(s.tensors["last"].data_offsets, [4, 8]);
    assert_eq!(s.meta.unwrap()["origin"], "dev");
    assert_eq!(
        &fs::read(b.join(B)).unwrap()[s.data_start as usize..],
        &[3, 3, 3, 3, 5, 5, 5, 5]
    );
    assert_eq!(fs::read(d.join(A)).unwrap(), fs::read(b.join(A)).unwrap());
    assert_eq!(fs::read(d.join(B)).unwrap(), before);
}
#[test]
fn different_scale_aborts_even_with_correct_source_digest() {
    let src = sample(Some(2));
    let dst = tempfile::tempdir().unwrap();
    let out = dst.path().join("strict");
    assert!(run(src.path(), &out, false)
        .unwrap_err()
        .to_string()
        .contains("scale copies differ"));
    assert!(!out.exists());
}
#[test]
fn refuses_unrelated_unindexed_sidecar_keys() {
    let src = sample(None);
    let d = src.path();
    raw(
        &d.join(LOOP),
        &json!({"unrelated":item(0)}).to_string(),
        &[4; 4],
    );
    pins(d);
    assert!(!read_package(d, None).unwrap().2.core_layout_ok);
    let tmp = tempfile::tempdir().unwrap();
    assert!(run(d, &tmp.path().join("out"), false).is_err());
}
#[test]
fn rejects_bad_offsets_shapes_duplicate_keys_and_truncation() {
    let tmp = tempfile::tempdir().unwrap();
    let p = tmp.path().join(A);
    for h in [
        json!({"t":item(1)}),
        json!({"t":item(0),"u":item(0)}),
        json!({"t":{"dtype":"F32","shape":[2],"data_offsets":[0,4]}}),
        json!({"t":{"dtype":"F32","shape":[u64::MAX],"data_offsets":[0,4]}}),
        json!({"t":{"dtype":"bad","shape":[1],"data_offsets":[0,4]}}),
    ] {
        raw(&p, &h.to_string(), &[1; 4]);
        assert!(inspect(A, p.clone(), None).is_err());
    }
    raw(
        &p,
        &format!("{{\"a\":{},\"a\":{}}}", item(0), item(0)),
        &[1; 4],
    );
    assert!(inspect(A, p.clone(), None).is_err());
    raw(&p, &json!({"t":item(0)}).to_string(), &[1; 3]);
    assert!(inspect(A, p, None).is_err());
}
#[test]
fn rejects_ambiguous_or_escaping_index() {
    let src = sample(None);
    let d = src.path();
    for v in [
        format!("{{\"weight_map\":{{\"t\":\"{A}\",\"t\":\"{B}\"}}}}"),
        json!({"weight_map":{"t":"../weights.safetensors"}}).to_string(),
        json!({"weight_map":{"t":"C:\\weights.safetensors"}}).to_string(),
    ] {
        fs::write(d.join(INDEX), v).unwrap();
        assert!(read_package(d, None).is_err());
    }
}
#[test]
fn misplaced_or_missing_or_wrong_total_never_stages() {
    let src = sample(None);
    let d = src.path();
    let tmp = tempfile::tempdir().unwrap();
    let original: serde_json::Value =
        serde_json::from_slice(&fs::read(d.join(INDEX)).unwrap()).unwrap();
    for (section, key, bad) in [
        ("weight_map", "first", json!(A)),
        ("weight_map", "unknown", json!(A)),
        ("metadata", "total_size", json!(14)),
    ] {
        let mut v = original.clone();
        v[section][key] = bad;
        fs::write(d.join(INDEX), v.to_string()).unwrap();
        pins(d);
        assert!(!read_package(d, None).unwrap().2.core_layout_ok);
        assert!(run(d, &tmp.path().join("out"), false).is_err());
    }
}
#[test]
fn payload_mutation_fails_even_when_header_is_valid() {
    let src = sample(None);
    let d = src.path();
    let tmp = tempfile::tempdir().unwrap();
    let mut b = fs::read(d.join(B)).unwrap();
    *b.last_mut().unwrap() ^= 1;
    fs::write(d.join(B), b).unwrap();
    assert!(read_package(d, None).unwrap().2.core_layout_ok);
    assert!(run(d, &tmp.path().join("out"), false)
        .unwrap_err()
        .to_string()
        .contains("SHA-256"));
}
#[test]
fn headers_bind_length_and_hash_but_do_not_verify_payload() {
    let src = sample(None);
    let d = src.path();
    let m = d.join("pins.json");
    let report = read_package(d, Some(&m)).unwrap().2;
    assert!(report.core_layout_ok && !report.full_payloads_verified);
    let p = d.join(format!("{A}.header"));
    let mut b = fs::read(&p).unwrap();
    *b.last_mut().unwrap() ^= 1;
    fs::write(p, b).unwrap();
    assert!(read_package(d, Some(&m)).is_err());
    assert!(Args::try_parse_from([
        "bin",
        "dir",
        "--headers",
        "caps",
        "--stage",
        "out",
        "--pins",
        "pins"
    ])
    .is_err());
    assert!(Args::try_parse_from(["bin", "dir", "--stage", "out"]).is_err());
}
#[cfg(unix)]
#[test]
fn links_resolve_immutable_cache_symlinks() {
    let src = sample(None);
    let d = src.path();
    let tmp = tempfile::tempdir().unwrap();
    let out = tmp.path().join("out");
    fs::rename(d.join(A), d.join("blob")).unwrap();
    std::os::unix::fs::symlink("blob", d.join(A)).unwrap();
    run(d, &out, true).unwrap();
    assert_eq!(
        fs::read_link(out.join("model").join(A)).unwrap(),
        d.join("blob").canonicalize().unwrap()
    );
    assert!(!out.join("model").join(INDEX).is_symlink());
}
