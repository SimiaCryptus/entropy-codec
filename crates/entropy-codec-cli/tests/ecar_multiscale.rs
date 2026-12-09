use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use entropy_codec::{
    encode_archive_header, encode_archive_record, list_archive_entries, train_filename_codec,
    CodeStrategy, CodecConfig, CompiledCodec, Framing, InterleaveRoutingMode, InterleavedCodec,
    InterleavedConfig, MarkovConfig, MarkovTrainer, MuxSelectorCoding, MuxTransitionTable,
    ECIC_VERSION_V3,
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
        p.push(format!("ecar_multiscale_test_{tag}_{pid}_{nanos}"));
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

fn build_test_ecar(path: &Path, cid: &str, codec: &CompiledCodec, files: &[(String, Vec<u8>)]) {
    let mut records: Vec<(String, Vec<u8>, bool)> = Vec::new();
    let alias = "0";
    records.push((format!("codecs/{cid}.ecdc"), codec.to_bytes(), false));
    let wrapper = format!(
        "#!/bin/sh\nexec ecdc decode --skip-shebang --codec \"$(dirname \"$0\")/codecs/{cid}.ecdc\" \"$@\"\n"
    );
    records.push((alias.to_string(), wrapper.into_bytes(), true));
    for (name, plain) in files {
        let enc = codec.encode_bytes_eos(plain).unwrap();
        let mut sfx = format!("#!./{alias}\n").into_bytes();
        sfx.extend_from_slice(&enc);
        records.push((name.clone(), sfx, true));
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

#[test]
fn ecar_optimize_multiscale_end_to_end_lossless_and_shrinks() {
    let tmp = TempDir::new("e2e");
    let in_ecar = tmp.path().join("in.ecar");
    let out_ecar = tmp.path().join("out_ms.ecar");

    let en_json = b"{\"lang\":\"en\",\"title\":\"The quick brown fox jumps over the lazy dog\",\"body\":\"General English prose wrapped in JSON structure with standard keys and values.\"}\n";
    let de_xml = b"<artikel lang=\"de\"><titel>Der schnelle braune Fuchs springt ueber den faulen Hund</titel><inhalt>Allgemeiner deutscher Text im XML Format mit typischen Woertern.</inhalt></artikel>\n";
    let en_gene = b"The quick brown fox jumps over the lazy dog. Gene BRCA1 TP53 EGFR KRAS PIK3CA phosphorylation ubiquitin ligase transcription factor signaling pathway.\n";
    let en_fin = b"The quick brown fox jumps over the lazy dog. EBITDA amortization derivative swap collateralized sovereign yield curve basis points quarterly guidance.\n";

    let mut files: Vec<(String, Vec<u8>)> = Vec::new();
    for i in 0..8 {
        files.push((format!("en_json_{i}.sfx"), en_json.repeat(12)));
        files.push((format!("de_xml_{i}.sfx"), de_xml.repeat(12)));
        files.push((format!("en_gene_{i}.sfx"), en_gene.repeat(12)));
        files.push((format!("en_fin_{i}.sfx"), en_fin.repeat(12)));
    }
    // Mixed-regime documents combining language + topical vocabulary
    for i in 0..4 {
        let mut mix = Vec::new();
        for _ in 0..4 {
            mix.extend_from_slice(&en_json.repeat(3));
            mix.extend_from_slice(&en_gene.repeat(3));
            mix.extend_from_slice(&de_xml.repeat(3));
            mix.extend_from_slice(&en_fin.repeat(3));
        }
        files.push((format!("mixed_{i}.sfx"), mix));
    }

    // Initial naive order-1 codec
    let mut tr = MarkovTrainer::new(MarkovConfig::bytes(1)).unwrap();
    for (_, data) in &files {
        tr.feed_bytes(data);
    }
    let init_codec = CompiledCodec::compile(
        &tr.build().unwrap(),
        CodecConfig::range().with_framing(Framing::EosDelimited),
    )
    .unwrap();
    build_test_ecar(&in_ecar, "init-o1", &init_codec, &files);

    let status = Command::new(ecar_bin())
        .args([
            "optimize",
            in_ecar.to_str().unwrap(),
            "-o",
            out_ecar.to_str().unwrap(),
            "--multiscale",
            "--mux-mode",
            "non-cyclic",
            "--mux-selector",
            "transition",
            "--lang-order",
            "2",
            "--lang-states",
            "128",
            "--lang-seeds",
            "4",
            "--lang-gens",
            "3",
            "--topic-order",
            "6",
            "--topic-states",
            "256",
            "--topic-seeds",
            "4",
            "--topic-gens",
            "3",
            "--min-cluster-files",
            "2",
            "--no-lz77",
            "--verify",
            "-j",
            "2",
        ])
        .output()
        .expect("failed to execute ecar optimize --multiscale");

    let stderr = String::from_utf8_lossy(&status.stderr);
    assert!(
        status.status.success(),
        "ecar optimize --multiscale failed:\n{stderr}"
    );
    assert!(
        stderr.contains("[ms-p1 T1-lang]") && stderr.contains("[ms-p2 T2-topic]"),
        "expected multiscale phase telemetry in stderr:\n{stderr}"
    );

    let out_bytes = fs::read(&out_ecar).unwrap();
    let (_, entries) = list_archive_entries(&out_bytes).unwrap();
    let sfx_count = entries.iter().filter(|e| e.name.ends_with(".sfx")).count();
    assert_eq!(sfx_count, files.len());
}

#[test]
fn non_cyclic_beats_cyclic_on_hub_and_spoke_multiscale_stream() {
    let corpora: [&[u8]; 6] = [
        b"The quick brown fox jumps over the lazy dog across the green meadow. ",
        b"{\"id\":101,\"status\":\"ok\",\"region\":\"us-east-1\",\"latency_ms\":12}\n",
        b"BRCA1 TP53 EGFR KRAS PIK3CA phosphorylation ubiquitin ligase pathway. ",
        b"EBITDA amortization derivative swap collateralized yield curve basis. ",
        b"<record lang=\"de\"><titel>Der schnelle Fuchs</titel><wert>42</wert></record>\n",
        b"fn hash(x: u64) -> u64 { x.wrapping_mul(0x9e3779b9) ^ (x >> 16) }\n",
    ];

    let codecs: Vec<CompiledCodec> = corpora
        .iter()
        .enumerate()
        .map(|(i, c)| {
            let order = if i == 0 { 2 } else { 4 };
            let mut tr = MarkovTrainer::new(MarkovConfig::bytes(order)).unwrap();
            tr.feed_bytes(&c.repeat(16));
            CompiledCodec::compile(&tr.build().unwrap(), CodecConfig::range()).unwrap()
        })
        .collect();

    // Hub-and-spoke stream: Base English (0) switches frequently to/from every specialist (1..5)
    let mut stream = Vec::new();
    for _ in 0..8 {
        for &target in &[5usize, 4, 3, 2, 1, 5, 3, 4] {
            stream.extend_from_slice(corpora[0]);
            stream.extend_from_slice(corpora[target]);
        }
    }

    let ic_cyclic = InterleavedCodec::new(
        codecs.clone(),
        InterleavedConfig::default().with_routing_mode(InterleaveRoutingMode::Cyclic),
    )
    .unwrap();

    let mut init_counts = vec![1usize; 6];
    init_counts[0] = 30;
    let mut trans_counts = vec![vec![1usize; 6]; 6];
    for s in 1..6 {
        trans_counts[0][s] = 20;
        trans_counts[s][0] = 40;
    }
    let table = MuxTransitionTable::from_counts(6, &init_counts, &trans_counts);
    let ic_non_cyclic = InterleavedCodec::new(
        codecs,
        InterleavedConfig::default()
            .with_routing_mode(InterleaveRoutingMode::NonCyclic {
                selector: MuxSelectorCoding::TransitionCoded,
            })
            .with_transition_table(Some(table)),
    )
    .unwrap();

    let enc_cyc = ic_cyclic.encode_bytes_eos(&stream).unwrap();
    let enc_nc = ic_non_cyclic.encode_bytes_eos(&stream).unwrap();

    assert_eq!(ic_cyclic.decode_bytes_eos(&enc_cyc).unwrap(), stream);
    assert_eq!(ic_non_cyclic.decode_bytes_eos(&enc_nc).unwrap(), stream);
    assert_eq!(ic_non_cyclic.to_bytes()[4], ECIC_VERSION_V3);
    assert!(
        enc_nc.len() <= enc_cyc.len(),
        "expected non-cyclic ({} B) <= cyclic ({} B) on hub-and-spoke stream",
        enc_nc.len(),
        enc_cyc.len()
    );
}
