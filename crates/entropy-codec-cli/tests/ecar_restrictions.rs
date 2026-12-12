use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use entropy_codec::{
    encode_archive_header, encode_archive_record, list_archive_entries, train_filename_codec,
    AlphabetKind, ByteBpeTokenizer, CodeStrategy, CodecConfig, CompiledCodec, Framing, Lz77Config,
    MarkovConfig, MarkovTrainer, NeuralConfig,
};

fn ecar_bin() -> PathBuf {
    PathBuf::from(env!("CARGO_BIN_EXE_ecar"))
}

struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> Self {
        let mut p = std::env::temp_dir();
        let pid = std::process::id();
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        p.push(format!("ecar_restrict_test_{tag}_{pid}_{nanos}"));
        fs::create_dir_all(&p).unwrap();
        Self(p)
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

/// Builds a synthetic `.ecar` archive with compact alias wrappers and `.sfx` entries
/// using the supplied `(codec_id, CompiledCodec, Vec<(entry_name, plaintext)>)` groups.
fn build_test_ecar(path: &Path, groups: &[(&str, &CompiledCodec, Vec<(String, Vec<u8>)>)]) {
    let mut records: Vec<(String, Vec<u8>, bool)> = Vec::new();
    for (idx, (cid, codec, files)) in groups.iter().enumerate() {
        let alias = idx.to_string();
        records.push((format!("codecs/{cid}.ecdc"), codec.to_bytes(), false));
        let wrapper = format!(
            "#!/bin/sh\nexec ecdc decode --skip-shebang --codec \"$(dirname \"$0\")/codecs/{cid}.ecdc\" \"$@\"\n"
        );
        records.push((alias.clone(), wrapper.into_bytes(), true));
        for (name, plain) in files {
            let depth = name.chars().filter(|&c| c == '/').count();
            let shebang = if depth == 0 {
                format!("#!./{alias}\n")
            } else {
                format!("#!{}{alias}\n", "../".repeat(depth))
            };
            let enc = codec.encode_bytes_eos(plain).unwrap();
            let mut sfx = shebang.into_bytes();
            sfx.extend_from_slice(&enc);
            records.push((name.clone(), sfx, true));
        }
    }
    let names: Vec<&str> = records.iter().map(|(n, _, _)| n.as_str()).collect();
    let name_codec = train_filename_codec(&names, 2, 256, CodeStrategy::Range).unwrap();
    let mut out = encode_archive_header(&name_codec);
    for (name, data, exec) in &records {
        let rec = encode_archive_record(&name_codec, name, data, *exec).unwrap();
        out.extend_from_slice(&rec);
    }
    fs::write(path, out).unwrap();
}

/// Inspects an `.ecar` archive: returns `(codecs, bpe_tables, decoded_sfx_entries)`.
fn inspect_and_decode_ecar(
    path: &Path,
) -> (
    BTreeMap<String, CompiledCodec>,
    BTreeMap<String, ByteBpeTokenizer>,
    BTreeMap<String, Vec<u8>>,
) {
    let bytes = fs::read(path).unwrap();
    let (_hdr, entries) = list_archive_entries(&bytes).unwrap();
    let mut raw_entries: BTreeMap<String, Vec<u8>> = BTreeMap::new();
    for meta in entries {
        let data = bytes[meta.data_offset..meta.data_offset + meta.data_len].to_vec();
        raw_entries.insert(meta.name, data);
    }

    let mut codecs = BTreeMap::new();
    let mut bpes = BTreeMap::new();
    let mut alias_to_codec = BTreeMap::new();

    for (name, data) in &raw_entries {
        if let Some(rest) = name.strip_prefix("codecs/") {
            if let Some(cid) = rest.strip_suffix(".ecdc") {
                codecs.insert(cid.to_string(), CompiledCodec::from_bytes(data).unwrap());
            } else if let Some(cid) = rest.strip_suffix(".bpe.txt") {
                let text = std::str::from_utf8(data).unwrap();
                let mut merges = Vec::new();
                for line in text.lines() {
                    let t = line.trim();
                    if t.is_empty() || t.starts_with('#') {
                        continue;
                    }
                    let mut it = t.split_whitespace();
                    let a: u32 = it.next().unwrap().parse().unwrap();
                    let b: u32 = it.next().unwrap().parse().unwrap();
                    merges.push((a, b));
                }
                bpes.insert(
                    cid.to_string(),
                    ByteBpeTokenizer::from_merges(&merges).unwrap(),
                );
            }
        } else if !name.contains('/') && data.starts_with(b"#!/bin/sh") {
            let text = std::str::from_utf8(data).unwrap();
            for tok in text.split_whitespace() {
                let clean = tok.trim_matches('"').trim_matches('\'');
                if let Some(cid) = clean
                    .rsplit('/')
                    .next()
                    .and_then(|f| f.strip_suffix(".ecdc"))
                {
                    alias_to_codec.insert(name.clone(), cid.to_string());
                }
            }
        }
    }

    let mut decoded = BTreeMap::new();
    for (name, data) in &raw_entries {
        if !name.ends_with(".sfx") {
            continue;
        }
        let nl = data.iter().position(|&b| b == b'\n').unwrap();
        let line = std::str::from_utf8(&data[2..nl]).unwrap().trim();
        let payload = &data[nl + 1..];
        let alias = line.rsplit('/').next().unwrap();
        let cid = &alias_to_codec[alias];
        let codec = &codecs[cid];
        let plain = match codec.alphabet() {
            AlphabetKind::Bytes => codec.decode_bytes_eos(payload).unwrap(),
            AlphabetKind::Utf8 => codec.decode_str_eos(payload).unwrap().into_bytes(),
            AlphabetKind::Tokens { .. } => {
                let syms = codec.decode_symbols_eos(payload).unwrap();
                bpes[cid].decode_bytes(&syms).unwrap()
            }
            AlphabetKind::Words { .. } => codec.decode_words_eos(payload).unwrap(),
        };
        decoded.insert(name.clone(), plain);
    }

    (codecs, bpes, decoded)
}

fn train_simple_bytes(docs: &[Vec<u8>], strategy: CodeStrategy, lz77: bool) -> CompiledCodec {
    let mut trainer = MarkovTrainer::new(MarkovConfig::bytes(2)).unwrap();
    for d in docs {
        trainer.feed_bytes(d);
    }
    let model = trainer.build().unwrap();
    let mut cfg = CodecConfig::huffman()
        .with_strategy(strategy)
        .with_framing(Framing::EosDelimited);
    if lz77 {
        cfg = cfg.with_lz77(Lz77Config::default());
    }
    CompiledCodec::compile(&model, cfg).unwrap()
}

fn make_sample_corpus() -> (Vec<(String, Vec<u8>)>, Vec<(String, Vec<u8>)>) {
    let mut prose = Vec::new();
    let mut json = Vec::new();
    for i in 0..16 {
        let p = format!(
            "Article {i}: The quick brown fox jumps over the lazy dog in the quiet valley. \
             Compression and entropy coding preserve information across symbols and contexts. \
             Repeated phrase for LZ77: the quick brown fox jumps over the lazy dog.\n"
        );
        prose.push((format!("prose/doc_{i:02}.txt.sfx"), p.into_bytes()));

        let j = format!(
            "{{\"id\":{i},\"name\":\"item_{i}\",\"tags\":[\"alpha\",\"beta\",\"gamma\"],\
              \"active\":true,\"score\":{:.2},\"note\":\"structured json payload {i}\"}}\n",
            i as f64 * 1.25
        );
        json.push((format!("json/rec_{i:02}.json.sfx"), j.into_bytes()));
    }
    (prose, json)
}

#[test]
fn ecar_optimize_sortable_no_lz77_llm_bpe_retrains_existing_codecs() {
    let td = TempDir::new("sortable_bpe");
    let (prose, json) = make_sample_corpus();
    let prose_docs: Vec<Vec<u8>> = prose.iter().map(|(_, d)| d.clone()).collect();
    let json_docs: Vec<Vec<u8>> = json.iter().map(|(_, d)| d.clone()).collect();

    // Start with non-sortable Huffman+LZ77 and Range+LZ77 (both Bytes, both LZ77)
    let c_prose = train_simple_bytes(&prose_docs, CodeStrategy::CanonicalHuffman, true);
    let c_json = train_simple_bytes(&json_docs, CodeStrategy::Range, true);

    let in_ecar = td.path().join("in.ecar");
    let out_ecar = td.path().join("out.ecar");
    build_test_ecar(
        &in_ecar,
        &[
            ("prose-huff-lz", &c_prose, prose.clone()),
            ("json-range-lz", &c_json, json.clone()),
        ],
    );

    let status = Command::new(ecar_bin())
        .args([
            "optimize",
            in_ecar.to_str().unwrap(),
            "-o",
            out_ecar.to_str().unwrap(),
            "--sortable",
            "--no-lz77",
            "--llm-bpe",
            "--bpe-vocab",
            "320",
            "--prune-only",
            "--no-mdl-gate",
            "--verify",
            "-j",
            "2",
        ])
        .output()
        .unwrap();
    assert!(
        status.status.success(),
        "ecar optimize failed: {}",
        String::from_utf8_lossy(&status.stderr)
    );

    let (codecs, bpes, decoded) = inspect_and_decode_ecar(&out_ecar);
    assert_eq!(
        codecs.len(),
        2,
        "Both existing codecs should be retrained (not thrown out)"
    );
    for (cid, codec) in &codecs {
        assert!(
            codec.is_sort_preserving(),
            "codec '{cid}' must be sort-preserving"
        );
        assert!(
            codec.lz77().is_none(),
            "codec '{cid}' must have LZ77 disabled"
        );
        assert!(
            matches!(codec.alphabet(), AlphabetKind::Tokens { .. }),
            "codec '{cid}' must use Tokens/BPE alphabet, got {:?}",
            codec.alphabet()
        );
        assert!(
            bpes.contains_key(cid),
            "codec '{cid}' must have an embedded .bpe.txt sidecar"
        );
    }

    assert_eq!(decoded.len(), prose.len() + json.len());
    for (name, plain) in prose.iter().chain(json.iter()) {
        assert_eq!(&decoded[name], plain, "lossless mismatch for {name}");
    }
}

#[test]
fn ecar_optimize_sortable_bit_boundary_downgrades_to_garsia_wachs() {
    let td = TempDir::new("bit_boundary_sort");
    let (prose, json) = make_sample_corpus();
    let prose_docs: Vec<Vec<u8>> = prose.iter().map(|(_, d)| d.clone()).collect();
    let c_prose = train_simple_bytes(&prose_docs, CodeStrategy::Range, true);

    let in_ecar = td.path().join("in.ecar");
    let out_ecar = td.path().join("out.ecar");
    build_test_ecar(&in_ecar, &[("prose-range-lz", &c_prose, prose.clone())]);

    let out = Command::new(ecar_bin())
        .args([
            "optimize",
            in_ecar.to_str().unwrap(),
            "-o",
            out_ecar.to_str().unwrap(),
            "--sortable",
            "--bit-boundary",
            "--prune-only",
            "--verify",
            "-j",
            "2",
        ])
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "ecar optimize failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );

    let (codecs, _, decoded) = inspect_and_decode_ecar(&out_ecar);
    assert_eq!(codecs.len(), 1);
    for (cid, codec) in &codecs {
        assert_eq!(
            codec.strategy(),
            CodeStrategy::GarsiaWachs,
            "codec '{cid}' should downgrade to GarsiaWachs"
        );
        assert!(codec.is_sort_preserving());
        assert!(codec.lz77().is_none());
    }
    let _ = json;
    for (name, plain) in &prose {
        assert_eq!(&decoded[name], plain);
    }
}

#[test]
fn ecar_optimize_fast_profile_and_utf8_and_ban_mlp() {
    let td = TempDir::new("fast_utf8_nomlp");
    let (prose, _) = make_sample_corpus();
    let joined: Vec<u8> = prose.iter().flat_map(|(_, d)| d.iter().copied()).collect();

    // Train a tiny Neural (MLP) codec to verify `--ban mlp` retrains it cleanly!
    let mut nn_cfg = NeuralConfig::tiny_mlp();
    nn_cfg.epochs = 1;
    let c_nn = CompiledCodec::train_neural_bytes(
        &joined[..joined.len().min(512)],
        nn_cfg,
        Framing::EosDelimited,
    )
    .unwrap();
    assert_eq!(c_nn.strategy(), CodeStrategy::Neural);

    let in_ecar = td.path().join("in.ecar");
    let out_fast = td.path().join("out_fast.ecar");
    let out_utf8 = td.path().join("out_utf8.ecar");
    build_test_ecar(&in_ecar, &[("prose-mlp", &c_nn, prose.clone())]);

    // 1) Ban MLP + force fast profile -> should retrain to CanonicalHuffman
    let res1 = Command::new(ecar_bin())
        .args([
            "optimize",
            in_ecar.to_str().unwrap(),
            "-o",
            out_fast.to_str().unwrap(),
            "--ban",
            "mlp",
            "--fast",
            "--prune-only",
            "--verify",
            "-j",
            "2",
        ])
        .output()
        .unwrap();
    assert!(
        res1.status.success(),
        "fast + ban mlp failed: {}",
        String::from_utf8_lossy(&res1.stderr)
    );
    let (codecs1, _, dec1) = inspect_and_decode_ecar(&out_fast);
    assert_eq!(codecs1.len(), 1);
    for c in codecs1.values() {
        assert_eq!(c.strategy(), CodeStrategy::CanonicalHuffman);
    }
    for (name, plain) in &prose {
        assert_eq!(&dec1[name], plain);
    }

    // 2) Force UTF-8 input coder + byte-boundary + force LZ77 -> Range + Utf8 + LZ77
    let res2 = Command::new(ecar_bin())
        .args([
            "optimize",
            in_ecar.to_str().unwrap(),
            "-o",
            out_utf8.to_str().unwrap(),
            "--utf8",
            "--byte-boundary",
            "--force-lz77",
            "--prune-only",
            "--verify",
            "-j",
            "2",
        ])
        .output()
        .unwrap();
    assert!(
        res2.status.success(),
        "utf8 + byte-boundary + force-lz77 failed: {}",
        String::from_utf8_lossy(&res2.stderr)
    );
    let (codecs2, _, dec2) = inspect_and_decode_ecar(&out_utf8);
    assert_eq!(codecs2.len(), 1);
    for c in codecs2.values() {
        assert_eq!(c.strategy(), CodeStrategy::Range);
        assert_eq!(c.alphabet(), AlphabetKind::Utf8);
        assert!(c.lz77().is_some());
    }
    for (name, plain) in &prose {
        assert_eq!(&dec2[name], plain);
    }
}

#[test]
fn ecar_optimize_rejects_conflicting_restrictions() {
    let td = TempDir::new("conflict");
    let dummy = td.path().join("dummy.ecar");
    let res = Command::new(ecar_bin())
        .args([
            "optimize",
            dummy.to_str().unwrap(),
            "--sortable",
            "--force-lz77",
        ])
        .output()
        .unwrap();
    assert!(!res.status.success());
    let stderr = String::from_utf8_lossy(&res.stderr);
    assert!(
        stderr.contains("conflicting restrictions"),
        "expected conflict error, got: {stderr}"
    );
}

#[test]
fn ecar_optimize_full_em_sortable_no_lz77_llm_bpe_and_unpack_sfx() {
    let td = TempDir::new("full_em_bpe");
    let (prose, json) = make_sample_corpus();
    let prose_docs: Vec<Vec<u8>> = prose.iter().map(|(_, d)| d.clone()).collect();
    let json_docs: Vec<Vec<u8>> = json.iter().map(|(_, d)| d.clone()).collect();

    let c_prose = train_simple_bytes(&prose_docs, CodeStrategy::CanonicalHuffman, true);
    let c_json = train_simple_bytes(&json_docs, CodeStrategy::Range, true);

    let in_ecar = td.path().join("in.ecar");
    let out_ecar = td.path().join("out.ecar");
    build_test_ecar(
        &in_ecar,
        &[
            ("prose-huff-lz", &c_prose, prose.clone()),
            ("json-range-lz", &c_json, json.clone()),
        ],
    );

    let out = Command::new(ecar_bin())
        .args([
            "optimize",
            in_ecar.to_str().unwrap(),
            "-o",
            out_ecar.to_str().unwrap(),
            "--sortable",
            "--no-lz77",
            "--llm-bpe",
            "--bpe-vocab",
            "300",
            "--order",
            "2",
            "--max-states",
            "256",
            "--num-seeds",
            "2",
            "--generations",
            "2",
            "--verify",
            "-j",
            "2",
        ])
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "full EM sortable+bpe failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );

    let (codecs, bpes, decoded) = inspect_and_decode_ecar(&out_ecar);
    assert!(!codecs.is_empty());
    for (cid, codec) in &codecs {
        assert!(codec.is_sort_preserving());
        assert!(codec.lz77().is_none());
        assert!(matches!(codec.alphabet(), AlphabetKind::Tokens { .. }));
        assert!(bpes.contains_key(cid));
    }
    for (name, plain) in prose.iter().chain(json.iter()) {
        assert_eq!(&decoded[name], plain);
    }

    // Unpack the archive and decode a .sfx entry directly via `ecdc <sfx_file>`
    let unpack_dir = td.path().join("unpacked");
    let unpack = Command::new(ecar_bin())
        .args([
            "unpack",
            out_ecar.to_str().unwrap(),
            "-C",
            unpack_dir.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        unpack.status.success(),
        "ecar unpack failed: {}",
        String::from_utf8_lossy(&unpack.stderr)
    );

    let ecdc_bin = PathBuf::from(env!("CARGO_BIN_EXE_ecdc"));
    let sample_sfx = unpack_dir.join(&prose[0].0);
    let run_sfx = Command::new(&ecdc_bin)
        .arg(sample_sfx.to_str().unwrap())
        .output()
        .unwrap();
    assert!(
        run_sfx.status.success(),
        "ecdc direct .sfx decode with --bpe failed: {}",
        String::from_utf8_lossy(&run_sfx.stderr)
    );
    assert_eq!(run_sfx.stdout, prose[0].1);
}
