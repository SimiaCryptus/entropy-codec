use std::fs;
use std::path::PathBuf;
use std::process::Command;

use entropy_codec::{
    CodeStrategy, CodecConfig, CompiledCodec, Framing, MarkovConfig, MarkovTrainer,
};

fn ecar_bin() -> PathBuf {
    PathBuf::from(env!("CARGO_BIN_EXE_ecar"))
}

fn ecdc_bin() -> PathBuf {
    PathBuf::from(env!("CARGO_BIN_EXE_ecdc"))
}

fn temp_dir(label: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("ecar_lib_seed_{}_{}", label, std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

fn train_bytes_codec(data: &[u8], order: usize, strategy: CodeStrategy) -> CompiledCodec {
    let mut trainer = MarkovTrainer::new(MarkovConfig {
        order,
        max_states: 128,
        min_context_count: 1,
        ..MarkovConfig::default()
    })
    .unwrap();
    trainer.feed_bytes(data);
    let model = trainer.build().unwrap();
    let cfg = CodecConfig {
        strategy,
        framing: Framing::EosDelimited,
        ..CodecConfig::default()
    };
    CompiledCodec::compile(&model, cfg).unwrap()
}

#[test]
fn ecar_optimize_seed_library_manifest_is_independent_and_lossless() {
    let root = temp_dir("manifest");
    let lib_dir = root.join("lib");
    let src_dir = root.join("src");
    fs::create_dir_all(&lib_dir).unwrap();
    fs::create_dir_all(src_dir.join("codecs")).unwrap();
    fs::create_dir_all(src_dir.join("docs")).unwrap();

    // 1. Build a mini deployable oracle library (Range codecs) + manifest.json
    let english_corpus = b"The quick brown fox jumps over the lazy dog in the quiet forest. \
        Encyclopedic articles describe history, science, geography, and literature clearly.\n"
        .repeat(30);
    let json_corpus =
        b"{\"timestamp\":\"2026-12-09T12:00:00Z\",\"service\":\"api\",\"status\":200,\"latency_ms\":14,\"ok\":true}\n"
            .repeat(30);
    let rust_corpus =
        b"pub fn compute_entropy(xs: &[u8]) -> f64 { let mut acc = 0.0; for &b in xs { acc += b as f64; } acc }\n"
            .repeat(30);

    let c_en = train_bytes_codec(&english_corpus, 2, CodeStrategy::Range);
    let c_json = train_bytes_codec(&json_corpus, 2, CodeStrategy::Range);
    let c_rust = train_bytes_codec(&rust_corpus, 2, CodeStrategy::Range);

    fs::create_dir_all(lib_dir.join("oracle-english")).unwrap();
    fs::create_dir_all(lib_dir.join("oracle-json")).unwrap();
    fs::create_dir_all(lib_dir.join("oracle-rust")).unwrap();
    fs::write(
        lib_dir.join("oracle-english/oracle-english.ecdc"),
        c_en.to_bytes(),
    )
    .unwrap();
    fs::write(
        lib_dir.join("oracle-json/oracle-json.ecdc"),
        c_json.to_bytes(),
    )
    .unwrap();
    fs::write(
        lib_dir.join("oracle-rust/oracle-rust.ecdc"),
        c_rust.to_bytes(),
    )
    .unwrap();

    let manifest_json = r#"{
  "version": 1,
  "kind": "ecar-seed-oracle-manifest",
  "base_url": "",
  "oracles": [
    {
      "id": "oracle-english",
      "domain": "english",
      "category": "human-language",
      "encoding": "bytes",
      "strategy": "range",
      "order": 2,
      "bytes": 1024,
      "path": "oracle-english/oracle-english.ecdc",
      "bpe_path": null
    },
    {
      "id": "oracle-json",
      "domain": "json",
      "category": "structured-data",
      "encoding": "bytes",
      "strategy": "range",
      "order": 2,
      "bytes": 1024,
      "path": "oracle-json/oracle-json.ecdc",
      "bpe_path": null
    },
    {
      "id": "oracle-rust",
      "domain": "rust",
      "category": "computer-language",
      "encoding": "bytes",
      "strategy": "range",
      "order": 2,
      "bytes": 1024,
      "path": "oracle-rust/oracle-rust.ecdc",
      "bpe_path": null
    }
  ]
}"#;
    let manifest_path = lib_dir.join("manifest.json");
    fs::write(&manifest_path, manifest_json).unwrap();

    // 2. Build an initial archive with a single baseline codec and mixed-domain .sfx files
    let mut combined = Vec::new();
    combined.extend_from_slice(&english_corpus[..1024]);
    combined.extend_from_slice(&json_corpus[..1024]);
    combined.extend_from_slice(&rust_corpus[..1024]);
    let base_codec = train_bytes_codec(&combined, 2, CodeStrategy::Range);
    fs::write(src_dir.join("codecs/base.ecdc"), base_codec.to_bytes()).unwrap();

    let mut expected_docs: Vec<(String, Vec<u8>)> = Vec::new();
    for i in 0..8usize {
        let en = format!(
            "Article #{i}: {}",
            String::from_utf8_lossy(&english_corpus[..320])
        )
        .into_bytes();
        let js = format!(
            "{{\"id\":{i},\"batch\":{}}}\n{}",
            i * 7,
            String::from_utf8_lossy(&json_corpus[..320])
        )
        .into_bytes();
        let rs = format!(
            "// mod_{i}\n{}",
            String::from_utf8_lossy(&rust_corpus[..320])
        )
        .into_bytes();
        let novel = format!("ATGCGTACGTAGCTAGCTAGCTA_{i:04}_CGTACGTAGCTAGCTA\n")
            .repeat(8)
            .into_bytes();

        for (name, plain) in [
            (format!("docs/en_{i}.sfx"), en),
            (format!("docs/json_{i}.sfx"), js),
            (format!("docs/rust_{i}.sfx"), rs),
            (format!("docs/novel_{i}.sfx"), novel),
        ] {
            let enc = base_codec.encode_bytes_eos(&plain).unwrap();
            let mut sfx = Vec::new();
            sfx.extend_from_slice(b"#!/usr/bin/env -S ecdc decode --codec ../codecs/base.ecdc\n");
            sfx.extend_from_slice(&enc);
            fs::write(src_dir.join(&name), &sfx).unwrap();
            expected_docs.push((name, plain));
        }
    }

    let in_ecar = root.join("input.ecar");
    let pack_out = Command::new(ecar_bin())
        .args(["pack", "codecs", "docs", "-o"])
        .arg(&in_ecar)
        .current_dir(&src_dir)
        .output()
        .unwrap();
    assert!(
        pack_out.status.success(),
        "ecar pack failed: {}",
        String::from_utf8_lossy(&pack_out.stderr)
    );

    // 3. Optimize with --seed-library AND --bit-boundary (proving Range oracles can still seed Huffman!)
    let out_ecar = root.join("optimized.ecar");
    let opt_out = Command::new(ecar_bin())
        .args(["optimize"])
        .arg(&in_ecar)
        .args(["-o"])
        .arg(&out_ecar)
        .args([
            "--seed-library",
            manifest_path.to_str().unwrap(),
            "--bit-boundary",
            "--no-interleave",
            "--num-seeds",
            "4",
            "--generations",
            "2",
            "--order",
            "2",
            "--max-states",
            "128",
            "--min-cluster-files",
            "2",
            "--no-mdl-gate",
            "--verify",
            "--workers",
            "2",
        ])
        .output()
        .unwrap();
    let stderr = String::from_utf8_lossy(&opt_out.stderr);
    assert!(
        opt_out.status.success(),
        "ecar optimize --seed-library failed:\n{stderr}"
    );
    assert!(
        stderr.contains("[seed-library] loaded 3 oracles"),
        "expected [seed-library] log, got:\n{stderr}"
    );
    assert!(
        stderr.contains("archive-native seeds"),
        "expected archive-native seed summary, got:\n{stderr}"
    );

    // 4. Verify .ecar independence: NO external library oracle IDs are embedded in the archive
    let list_out = Command::new(ecar_bin())
        .args(["list"])
        .arg(&out_ecar)
        .output()
        .unwrap();
    assert!(list_out.status.success());
    let listing = String::from_utf8_lossy(&list_out.stdout);
    assert!(
        !listing.contains("oracle-english"),
        "external oracle leaked into .ecar:\n{listing}"
    );
    assert!(
        !listing.contains("oracle-json"),
        "external oracle leaked into .ecar:\n{listing}"
    );
    assert!(
        !listing.contains("oracle-rust"),
        "external oracle leaked into .ecar:\n{listing}"
    );

    // 5. Delete the entire library directory BEFORE unpacking/decoding to prove 100% independence!
    fs::remove_dir_all(&lib_dir).unwrap();
    assert!(!lib_dir.exists());

    let unpack_dir = root.join("unpacked");
    let unpack_out = Command::new(ecar_bin())
        .args(["unpack"])
        .arg(&out_ecar)
        .args(["-C"])
        .arg(&unpack_dir)
        .output()
        .unwrap();
    assert!(
        unpack_out.status.success(),
        "ecar unpack failed: {}",
        String::from_utf8_lossy(&unpack_out.stderr)
    );

    // Verify every unpacked .sfx decodes identically via ecdc
    for (rel_name, expected_plain) in &expected_docs {
        let sfx_path = unpack_dir.join(rel_name);
        let raw = fs::read(&sfx_path).unwrap();
        let nl = raw.iter().position(|&b| b == b'\n').unwrap();
        let shebang = std::str::from_utf8(&raw[..nl]).unwrap();
        let codec_rel = shebang
            .split("--codec ")
            .nth(1)
            .unwrap()
            .split_whitespace()
            .next()
            .unwrap();
        let codec_path = if codec_rel.starts_with("..") {
            sfx_path.parent().unwrap().join(codec_rel)
        } else {
            unpack_dir.join(codec_rel)
        };
        let dec_out = Command::new(ecdc_bin())
            .args(["decode", "--codec"])
            .arg(&codec_path)
            .arg(&sfx_path)
            .output()
            .unwrap();
        assert!(
            dec_out.status.success(),
            "ecdc decode failed for {rel_name}: {}",
            String::from_utf8_lossy(&dec_out.stderr)
        );
        assert_eq!(dec_out.stdout, *expected_plain, "mismatch on {rel_name}");
    }

    let _ = fs::remove_dir_all(&root);
}
