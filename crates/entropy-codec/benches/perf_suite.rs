//! Reproducible performance benchmark suite for `entropy-codec` with `deflate` (zlib)
//! and `bzip2` (libbz2) baselines, emitting HTML + JSON reports.
//!
//! Run with:
//!   cargo bench --bench perf_suite
//!
//! Generates:
//!   target/perf-report/index.html
//!   target/perf-report/results.json

use std::ffi::{c_int, c_uint, c_ulong};
use std::fmt::Write as _;
use std::fs;
use std::path::PathBuf;
use std::time::Instant;

use entropy_codec::{
    analyze_bytes, evaluate_codec_bytes, evaluate_codec_symbols, AlphabetKind, ByteBpeTokenizer,
    CodeStrategy, CodecConfig, CompiledCodec, Framing, Lz77Config, MarkovConfig, MarkovTrainer,
    Tokenizer,
};

#[link(name = "z")]
extern "C" {
    fn compressBound(source_len: c_ulong) -> c_ulong;
    fn compress2(
        dest: *mut u8,
        dest_len: *mut c_ulong,
        source: *const u8,
        source_len: c_ulong,
        level: c_int,
    ) -> c_int;
    fn uncompress(
        dest: *mut u8,
        dest_len: *mut c_ulong,
        source: *const u8,
        source_len: c_ulong,
    ) -> c_int;
}

#[link(name = "bz2")]
extern "C" {
    fn BZ2_bzBuffToBuffCompress(
        dest: *mut u8,
        dest_len: *mut c_uint,
        source: *mut u8,
        source_len: c_uint,
        block_size_100k: c_int,
        verbosity: c_int,
        work_factor: c_int,
    ) -> c_int;
    fn BZ2_bzBuffToBuffDecompress(
        dest: *mut u8,
        dest_len: *mut c_uint,
        source: *mut u8,
        source_len: c_uint,
        small: c_int,
        verbosity: c_int,
    ) -> c_int;
}

#[derive(Debug, Clone)]
struct BenchRow {
    corpus: String,
    alphabet: String,
    order: String,
    strategy: String,
    framing: String,
    kind: String, // "ecdc", "sort", or "baseline"
    sort_preserving: bool,
    raw_bytes: usize,
    encoded_bytes: usize,
    compression_ratio: f64,
    bits_per_symbol: f64,
    empirical_h0: f64,
    empirical_hk: f64,
    redundancy_bits: f64,
    train_compile_ms: f64,
    encode_mb_s: f64,
    decode_mb_s: f64,
    encode_p95_us: f64,
    decode_p95_us: f64,
    num_states: usize,
    ecdc_bytes: usize,
    memory_bytes: usize,
}

fn main() {
    let corpora = build_corpora();
    let mut rows: Vec<BenchRow> = Vec::new();

    println!("Running entropy-codec + deflate/bzip2 performance benchmark suite...\n");
    println!(
        "{:<16} {:<6} {:<15} {:<7} {:>8} {:>10} {:>10} {:>8} {:>9}",
        "Corpus",
        "Order",
        "Strategy",
        "Frame",
        "Ratio",
        "Enc MB/s",
        "Dec MB/s",
        "Bits/Sym",
        "Train ms"
    );
    println!("{}", "-".repeat(98));

    // 1. Byte-alphabet matrix across English, JSON, and Rust Source + deflate/bz2 baselines
    for (name, data) in &corpora.byte_corpora {
        for &order in &[0usize, 1, 2] {
            for &(strat_name, strategy) in &[
                ("Huffman", CodeStrategy::CanonicalHuffman),
                ("GarsiaWachs", CodeStrategy::GarsiaWachs),
                ("GilbertMoore", CodeStrategy::GilbertMoore),
            ] {
                let framings: &[(&str, Framing)] =
                    if order == 1 && strategy == CodeStrategy::GarsiaWachs {
                        &[
                            ("LenDecl", Framing::LengthDeclared),
                            ("EOS", Framing::EosDelimited),
                        ]
                    } else {
                        &[("LenDecl", Framing::LengthDeclared)]
                    };

                for &(frame_name, framing) in framings {
                    let row = bench_bytes(
                        name, data, order, strat_name, strategy, frame_name, framing, None,
                    );
                    print_row(&row);
                    rows.push(row);
                }
            }
        }

        // Integrated LZ77 + Markov variants (sub-byte backreferences + Markov literal entropy)
        for &(order, strat_name, strategy, lz) in &[
            (
                1usize,
                "Huffman+LZ77",
                CodeStrategy::CanonicalHuffman,
                Lz77Config::default(),
            ),
            (
                1usize,
                "Huff+LZ77-Fast",
                CodeStrategy::CanonicalHuffman,
                Lz77Config::fast(),
            ),
            (
                2usize,
                "Huffman+LZ77",
                CodeStrategy::CanonicalHuffman,
                Lz77Config::default(),
            ),
            (
                2usize,
                "Range+LZ77",
                CodeStrategy::Range,
                Lz77Config::default(),
            ),
        ] {
            let row = bench_bytes(
                name,
                data,
                order,
                strat_name,
                strategy,
                "LenDecl",
                Framing::LengthDeclared,
                Some(lz),
            );
            print_row(&row);
            rows.push(row);
        }

        // Deflate (L1 fast, L6 default) and bzip2 (L9) baselines
        for &(label, level) in &[("Deflate-L1", 1), ("Deflate-L6", 6)] {
            let row = bench_deflate(name, data, label, level);
            print_row(&row);
            rows.push(row);
        }
        let bz_row = bench_bzip2(name, data, "Bzip2-L9", 9);
        print_row(&bz_row);
        rows.push(bz_row);
    }

    // 2. Multilingual UTF-8 benchmark + LZ77 + deflate/bz2 baselines
    for &order in &[0usize, 1] {
        for &(strat_name, strategy) in &[
            ("Huffman", CodeStrategy::CanonicalHuffman),
            ("GarsiaWachs", CodeStrategy::GarsiaWachs),
        ] {
            let row = bench_utf8(
                "UTF-8 Multi",
                &corpora.utf8_corpus,
                order,
                strat_name,
                strategy,
                None,
            );
            print_row(&row);
            rows.push(row);
        }
    }
    for &(strat_name, strategy) in &[
        ("Huffman+LZ77", CodeStrategy::CanonicalHuffman),
        ("Range+LZ77", CodeStrategy::Range),
    ] {
        let row = bench_utf8(
            "UTF-8 Multi",
            &corpora.utf8_corpus,
            1,
            strat_name,
            strategy,
            Some(Lz77Config::default().with_min_match(3)),
        );
        print_row(&row);
        rows.push(row);
    }
    for &(label, level) in &[("Deflate-L1", 1), ("Deflate-L6", 6)] {
        let row = bench_deflate("UTF-8 Multi", corpora.utf8_corpus.as_bytes(), label, level);
        print_row(&row);
        rows.push(row);
    }
    let utf8_bz = bench_bzip2("UTF-8 Multi", corpora.utf8_corpus.as_bytes(), "Bzip2-L9", 9);
    print_row(&utf8_bz);
    rows.push(utf8_bz);

    // 3. Short-Record / Key Compression (512 independent ~56B records)
    //    Demonstrates per-record compression where pre-trained Markov codecs beat deflate/bz2,
    //    and verifies LZ77 cost-aware matching incurs minimal overhead on tiny payloads.
    for &(strat_name, strategy, framing, frame_name, lz) in &[
        (
            "Huffman",
            CodeStrategy::CanonicalHuffman,
            Framing::LengthDeclared,
            "LenDecl",
            None,
        ),
        (
            "Huffman+LZ77",
            CodeStrategy::CanonicalHuffman,
            Framing::LengthDeclared,
            "LenDecl",
            Some(Lz77Config::small_window(4096)),
        ),
        (
            "GarsiaWachs",
            CodeStrategy::GarsiaWachs,
            Framing::EosDelimited,
            "EOS",
            None,
        ),
    ] {
        let row = bench_short_records_ecdc(
            "Short Keys (56B)",
            &corpora.short_records,
            2,
            strat_name,
            strategy,
            frame_name,
            framing,
            lz,
        );
        print_row(&row);
        rows.push(row);
    }
    let short_def =
        bench_short_records_deflate("Short Keys (56B)", &corpora.short_records, "Deflate-L6", 6);
    print_row(&short_def);
    rows.push(short_def);
    let short_bz =
        bench_short_records_bzip2("Short Keys (56B)", &corpora.short_records, "Bzip2-L9", 9);
    print_row(&short_bz);
    rows.push(short_bz);

    // 3b. Small Structured JSON Payloads (256 independent ~256B records with internal repeats)
    for &(strat_name, strategy, lz) in &[
        ("Huffman", CodeStrategy::CanonicalHuffman, None),
        ("Range", CodeStrategy::Range, None),
        (
            "Huffman+LZ77",
            CodeStrategy::CanonicalHuffman,
            Some(Lz77Config::small_window(4096)),
        ),
        (
            "Range+LZ77",
            CodeStrategy::Range,
            Some(Lz77Config::small_window(4096)),
        ),
    ] {
        let row = bench_short_records_ecdc(
            "Small JSON 256B",
            &corpora.small_json_records,
            2,
            strat_name,
            strategy,
            "LenDecl",
            Framing::LengthDeclared,
            lz,
        );
        print_row(&row);
        rows.push(row);
    }
    let sjson_def = bench_short_records_deflate(
        "Small JSON 256B",
        &corpora.small_json_records,
        "Deflate-L6",
        6,
    );
    print_row(&sjson_def);
    rows.push(sjson_def);
    let sjson_bz = bench_short_records_bzip2(
        "Small JSON 256B",
        &corpora.small_json_records,
        "Bzip2-L9",
        9,
    );
    print_row(&sjson_bz);
    rows.push(sjson_bz);

    // 3c. Large Payload (512 KiB structured JSON log stream)
    for &(strat_name, strategy, lz) in &[
        ("Huffman", CodeStrategy::CanonicalHuffman, None),
        ("Range", CodeStrategy::Range, None),
        (
            "Huffman+LZ77",
            CodeStrategy::CanonicalHuffman,
            Some(Lz77Config::default()),
        ),
        (
            "Huff+LZ77-Fast",
            CodeStrategy::CanonicalHuffman,
            Some(Lz77Config::fast()),
        ),
        (
            "Range+LZ77",
            CodeStrategy::Range,
            Some(Lz77Config::default()),
        ),
    ] {
        let row = bench_bytes(
            "Large JSON 512K",
            &corpora.large_json_512k,
            2,
            strat_name,
            strategy,
            "LenDecl",
            Framing::LengthDeclared,
            lz,
        );
        print_row(&row);
        rows.push(row);
    }
    for &(label, level) in &[("Deflate-L1", 1), ("Deflate-L6", 6)] {
        let row = bench_deflate("Large JSON 512K", &corpora.large_json_512k, label, level);
        print_row(&row);
        rows.push(row);
    }
    let large_bz = bench_bzip2("Large JSON 512K", &corpora.large_json_512k, "Bzip2-L9", 9);
    print_row(&large_bz);
    rows.push(large_bz);

    // 4. BPE LLM Token Stream benchmark
    for &order in &[0usize, 1] {
        for &(strat_name, strategy) in &[
            ("Huffman", CodeStrategy::CanonicalHuffman),
            ("GarsiaWachs", CodeStrategy::GarsiaWachs),
        ] {
            let row = bench_bpe_tokens(
                "BPE Tokens",
                &corpora.bpe_source,
                order,
                strat_name,
                strategy,
            );
            print_row(&row);
            rows.push(row);
        }
    }

    let out_dir = PathBuf::from("target/perf-report");
    fs::create_dir_all(&out_dir).expect("create target/perf-report");

    let json_path = out_dir.join("results.json");
    let html_path = out_dir.join("index.html");
    fs::write(&json_path, render_json(&rows)).expect("write results.json");
    fs::write(&html_path, render_html(&rows)).expect("write index.html");

    println!(
        "\nBenchmark suite complete ({} configurations).",
        rows.len()
    );
    println!("HTML report: {}", html_path.display());
    println!("JSON data:   {}", json_path.display());
}

struct Corpora {
    byte_corpora: Vec<(&'static str, Vec<u8>)>,
    utf8_corpus: String,
    short_records: Vec<Vec<u8>>,
    small_json_records: Vec<Vec<u8>>,
    large_json_512k: Vec<u8>,
    bpe_source: Vec<u8>,
}

fn build_corpora() -> Corpora {
    let eng_base = "\
Compressive mapping between prefix-free codes generalizes Huffman coding, n-gram Markov models, \
modern Unicode charsets, LLM tokenizers, and sort-preserving alphabetic trees. In information \
theory, Shannon entropy H(X) bounds the expected bit length of any prefix-free code, while \
higher-order Markov models capture conditional dependencies H(X_i | X_{i-k}...X_{i-1}) to \
approach the true entropy rate of structured text. By compiling each Markov context into a \
length-limited canonical Huffman or Garsia-Wachs optimal alphabetic tree and lowering it into \
multi-bit lookup tables, encoding and decoding run at tens to hundreds of megabytes per second \
with zero heap allocations on the hot path.\n";
    let mut english = Vec::with_capacity(65536);
    while english.len() < 65536 {
        english.extend_from_slice(eng_base.as_bytes());
    }
    english.truncate(65536);

    let mut json_logs = Vec::with_capacity(65536);
    let paths = [
        "/api/v1/items",
        "/api/v1/users",
        "/api/v1/search",
        "/api/v1/health",
        "/api/v1/metrics",
    ];
    let methods = ["GET", "POST", "GET", "GET", "PUT"];
    let statuses = [200, 200, 200, 201, 204, 404, 500];
    let mut seq = 0usize;
    while json_logs.len() < 65536 {
        let line = format!(
            "{{\"ts\":1733318{:03},\"req_id\":\"req_{:06x}\",\"method\":\"{}\",\"path\":\"{}\",\"status\":{},\"latency_ms\":{},\"region\":\"us-east-1\"}}\n",
            seq % 1000,
            (seq * 2654435761) & 0xFFFFFF,
            methods[seq % methods.len()],
            paths[seq % paths.len()],
            statuses[seq % statuses.len()],
            (seq * 7) % 120 + 2
        );
        json_logs.extend_from_slice(line.as_bytes());
        seq += 1;
    }
    json_logs.truncate(65536);

    let src_files = [
        include_str!("../src/codec.rs"),
        include_str!("../src/code.rs"),
        include_str!("../src/model.rs"),
    ];
    let mut rust_src = Vec::with_capacity(65536);
    for s in &src_files {
        rust_src.extend_from_slice(s.as_bytes());
    }
    rust_src.truncate(65536);

    let utf8_unit = "Hello, world! こんにちは世界! Привет мир! 🦀🔥🚀 αβγδεζ \
        Prefix-free alphabetic codes preserve Unicode scalar order: 漢字, かな, Καλημέρα, Здравствуйте!\n";
    let mut utf8_corpus = String::with_capacity(34000);
    while utf8_corpus.len() < 32768 {
        utf8_corpus.push_str(utf8_unit);
    }

    // 512 realistic ~56-byte database/URL keys compressed independently
    let domains = [
        "api.example.com",
        "cdn.example.org",
        "db.internal.net",
        "auth.service.io",
    ];
    let resources = [
        "users", "orders", "sessions", "invoices", "events", "tokens",
    ];
    let mut short_records = Vec::with_capacity(512);
    for i in 0..512usize {
        let key = format!(
            "https://{}/v2/{}/{:04}/item-{:06x}",
            domains[i % domains.len()],
            resources[(i / 3) % resources.len()],
            i,
            (i.wrapping_mul(2654435761)) & 0xFFFFFF
        );
        short_records.push(key.into_bytes());
    }

    // 256 realistic ~256-byte structured JSON payloads with internal repeated keys/paths
    let mut small_json_records = Vec::with_capacity(256);
    for i in 0..256usize {
        let rec = format!(
            "{{\"event\":\"http.request\",\"service\":\"edge-gateway\",\"region\":\"us-east-1\",\"req_id\":\"req_{:06x}\",\"upstream\":{{\"service\":\"edge-gateway\",\"region\":\"us-east-1\",\"path\":\"{}\",\"status\":{}}},\"audit\":{{\"service\":\"edge-gateway\",\"path\":\"{}\"}}}}",
            (i.wrapping_mul(2654435761)) & 0xFFFFFF,
            paths[i % paths.len()],
            statuses[i % statuses.len()],
            paths[i % paths.len()],
        );
        small_json_records.push(rec.into_bytes());
    }

    // Large 512 KiB JSON log stream
    let mut large_json_512k = Vec::with_capacity(524_288);
    let mut lseq = 0usize;
    while large_json_512k.len() < 524_288 {
        let line = format!(
            "{{\"ts\":1733320{:04},\"req_id\":\"req_{:06x}\",\"method\":\"{}\",\"path\":\"{}\",\"status\":{},\"latency_ms\":{},\"region\":\"us-east-1\",\"agent\":\"entropy-codec-bench/0.1\"}}\n",
            lseq % 10000,
            (lseq.wrapping_mul(2654435761)) & 0xFFFFFF,
            methods[lseq % methods.len()],
            paths[lseq % paths.len()],
            statuses[lseq % statuses.len()],
            (lseq * 11) % 180 + 2
        );
        large_json_512k.extend_from_slice(line.as_bytes());
        lseq += 1;
    }
    large_json_512k.truncate(524_288);

    let bpe_source = english[..16384].to_vec();

    Corpora {
        byte_corpora: vec![
            ("English Prose", english),
            ("JSON Logs", json_logs),
            ("Rust Source", rust_src),
        ],
        utf8_corpus,
        short_records,
        small_json_records,
        large_json_512k,
        bpe_source,
    }
}

fn deflate_compress(src: &[u8], dst: &mut [u8], level: c_int) -> usize {
    let mut dst_len = dst.len() as c_ulong;
    let rc = unsafe {
        compress2(
            dst.as_mut_ptr(),
            &mut dst_len,
            src.as_ptr(),
            src.len() as c_ulong,
            level,
        )
    };
    assert_eq!(rc, 0, "zlib compress2 failed with {}", rc);
    dst_len as usize
}

fn deflate_decompress(src: &[u8], dst: &mut [u8]) -> usize {
    let mut dst_len = dst.len() as c_ulong;
    let rc = unsafe {
        uncompress(
            dst.as_mut_ptr(),
            &mut dst_len,
            src.as_ptr(),
            src.len() as c_ulong,
        )
    };
    assert_eq!(rc, 0, "zlib uncompress failed with {}", rc);
    dst_len as usize
}

fn bzip2_compress(src: &[u8], dst: &mut [u8], block_size_100k: c_int) -> usize {
    let mut dst_len = dst.len() as c_uint;
    let rc = unsafe {
        BZ2_bzBuffToBuffCompress(
            dst.as_mut_ptr(),
            &mut dst_len,
            src.as_ptr() as *mut u8,
            src.len() as c_uint,
            block_size_100k,
            0,
            30,
        )
    };
    assert_eq!(rc, 0, "BZ2_bzBuffToBuffCompress failed with {}", rc);
    dst_len as usize
}

fn bzip2_decompress(src: &[u8], dst: &mut [u8]) -> usize {
    let mut dst_len = dst.len() as c_uint;
    let rc = unsafe {
        BZ2_bzBuffToBuffDecompress(
            dst.as_mut_ptr(),
            &mut dst_len,
            src.as_ptr() as *mut u8,
            src.len() as c_uint,
            0,
            0,
        )
    };
    assert_eq!(rc, 0, "BZ2_bzBuffToBuffDecompress failed with {}", rc);
    dst_len as usize
}

fn bench_deflate(corpus_name: &str, data: &[u8], label: &str, level: c_int) -> BenchRow {
    let bound = unsafe { compressBound(data.len() as c_ulong) } as usize + 64;
    let mut enc_buf = vec![0u8; bound];
    let mut dec_buf = vec![0u8; data.len()];

    let enc_len = deflate_compress(data, &mut enc_buf, level);
    let dec_len = deflate_decompress(&enc_buf[..enc_len], &mut dec_buf);
    assert_eq!(&dec_buf[..dec_len], data);

    let samples = 25usize;
    let mut enc_us = Vec::with_capacity(samples);
    let mut dec_us = Vec::with_capacity(samples);
    for _ in 0..samples {
        let t0 = Instant::now();
        let n = deflate_compress(data, &mut enc_buf, level);
        enc_us.push(t0.elapsed().as_secs_f64() * 1e6);

        let t1 = Instant::now();
        let m = deflate_decompress(&enc_buf[..n], &mut dec_buf);
        std::hint::black_box(&dec_buf[..m]);
        dec_us.push(t1.elapsed().as_secs_f64() * 1e6);
    }
    enc_us.sort_by(|a, b| a.partial_cmp(b).unwrap());
    dec_us.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let mb = data.len() as f64 / (1024.0 * 1024.0);
    let stats = analyze_bytes(data, 2);
    let bps = (enc_len * 8) as f64 / data.len() as f64;

    BenchRow {
        corpus: corpus_name.to_string(),
        alphabet: "Bytes".to_string(),
        order: "—".to_string(),
        strategy: label.to_string(),
        framing: "zlib".to_string(),
        kind: "baseline".to_string(),
        sort_preserving: false,
        raw_bytes: data.len(),
        encoded_bytes: enc_len,
        compression_ratio: data.len() as f64 / enc_len.max(1) as f64,
        bits_per_symbol: bps,
        empirical_h0: stats.h0_bits_per_symbol,
        empirical_hk: stats.conditional_entropies[2],
        redundancy_bits: bps - stats.conditional_entropies[2],
        train_compile_ms: 0.0,
        encode_mb_s: mb / (enc_us[samples / 2] / 1e6),
        decode_mb_s: mb / (dec_us[samples / 2] / 1e6),
        encode_p95_us: enc_us[(samples * 95) / 100],
        decode_p95_us: dec_us[(samples * 95) / 100],
        num_states: 0,
        ecdc_bytes: 0,
        memory_bytes: 0,
    }
}

fn bench_bzip2(corpus_name: &str, data: &[u8], label: &str, level: c_int) -> BenchRow {
    let mut enc_buf = vec![0u8; data.len() + data.len() / 50 + 1024];
    let mut dec_buf = vec![0u8; data.len()];

    let enc_len = bzip2_compress(data, &mut enc_buf, level);
    let dec_len = bzip2_decompress(&enc_buf[..enc_len], &mut dec_buf);
    assert_eq!(&dec_buf[..dec_len], data);

    let samples = 15usize;
    let mut enc_us = Vec::with_capacity(samples);
    let mut dec_us = Vec::with_capacity(samples);
    for _ in 0..samples {
        let t0 = Instant::now();
        let n = bzip2_compress(data, &mut enc_buf, level);
        enc_us.push(t0.elapsed().as_secs_f64() * 1e6);

        let t1 = Instant::now();
        let m = bzip2_decompress(&enc_buf[..n], &mut dec_buf);
        std::hint::black_box(&dec_buf[..m]);
        dec_us.push(t1.elapsed().as_secs_f64() * 1e6);
    }
    enc_us.sort_by(|a, b| a.partial_cmp(b).unwrap());
    dec_us.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let mb = data.len() as f64 / (1024.0 * 1024.0);
    let stats = analyze_bytes(data, 2);
    let bps = (enc_len * 8) as f64 / data.len() as f64;

    BenchRow {
        corpus: corpus_name.to_string(),
        alphabet: "Bytes".to_string(),
        order: "—".to_string(),
        strategy: label.to_string(),
        framing: "bz2".to_string(),
        kind: "baseline".to_string(),
        sort_preserving: false,
        raw_bytes: data.len(),
        encoded_bytes: enc_len,
        compression_ratio: data.len() as f64 / enc_len.max(1) as f64,
        bits_per_symbol: bps,
        empirical_h0: stats.h0_bits_per_symbol,
        empirical_hk: stats.conditional_entropies[2],
        redundancy_bits: bps - stats.conditional_entropies[2],
        train_compile_ms: 0.0,
        encode_mb_s: mb / (enc_us[samples / 2] / 1e6),
        decode_mb_s: mb / (dec_us[samples / 2] / 1e6),
        encode_p95_us: enc_us[(samples * 95) / 100],
        decode_p95_us: dec_us[(samples * 95) / 100],
        num_states: 0,
        ecdc_bytes: 0,
        memory_bytes: 0,
    }
}

fn bench_short_records_ecdc(
    corpus_name: &str,
    records: &[Vec<u8>],
    order: usize,
    strat_name: &str,
    strategy: CodeStrategy,
    frame_name: &str,
    framing: Framing,
    lz77: Option<Lz77Config>,
) -> BenchRow {
    let t_train = Instant::now();
    let mut trainer = MarkovTrainer::new(MarkovConfig::bytes(order)).unwrap();
    for r in records {
        trainer.feed_bytes(r);
    }
    let model = trainer.build().unwrap();
    let mut ccfg = CodecConfig::default()
        .with_strategy(strategy)
        .with_framing(framing);
    if let Some(lz) = lz77 {
        ccfg = ccfg.with_lz77(lz);
    }
    let codec = CompiledCodec::compile(&model, ccfg).unwrap();
    let train_compile_ms = t_train.elapsed().as_secs_f64() * 1000.0;

    let total_raw: usize = records.iter().map(|r| r.len()).sum();
    let max_rec = records.iter().map(|r| r.len()).max().unwrap_or(64);
    let mut enc_list: Vec<Vec<u8>> = Vec::with_capacity(records.len());
    let mut enc_buf = vec![0u8; max_rec * 3 + 64];
    let mut dec_buf = vec![0u8; max_rec + 16];

    for r in records {
        let n = if framing == Framing::EosDelimited {
            codec.encode_bytes_into_eos(r, &mut enc_buf).unwrap()
        } else {
            codec.encode_bytes_into(r, &mut enc_buf).unwrap()
        };
        enc_list.push(enc_buf[..n].to_vec());
        if framing == Framing::EosDelimited {
            let d = codec.decode_bytes_eos(&enc_buf[..n]).unwrap();
            assert_eq!(d.as_slice(), r.as_slice());
        } else {
            codec
                .decode_bytes_into_exact(&enc_buf[..n], &mut dec_buf[..r.len()])
                .unwrap();
            assert_eq!(&dec_buf[..r.len()], r.as_slice());
        }
    }
    let total_enc: usize = enc_list.iter().map(|e| e.len()).sum();

    let samples = 25usize;
    let mut enc_us = Vec::with_capacity(samples);
    let mut dec_us = Vec::with_capacity(samples);
    for _ in 0..samples {
        let t0 = Instant::now();
        for r in records {
            let n = if framing == Framing::EosDelimited {
                codec.encode_bytes_into_eos(r, &mut enc_buf).unwrap()
            } else {
                codec.encode_bytes_into(r, &mut enc_buf).unwrap()
            };
            std::hint::black_box(n);
        }
        enc_us.push(t0.elapsed().as_secs_f64() * 1e6);

        let t1 = Instant::now();
        for (r, e) in records.iter().zip(enc_list.iter()) {
            if framing == Framing::EosDelimited {
                let d = codec.decode_bytes_eos(e).unwrap();
                std::hint::black_box(d);
            } else {
                codec
                    .decode_bytes_into_exact(e, &mut dec_buf[..r.len()])
                    .unwrap();
                std::hint::black_box(&dec_buf[..r.len()]);
            }
        }
        dec_us.push(t1.elapsed().as_secs_f64() * 1e6);
    }
    enc_us.sort_by(|a, b| a.partial_cmp(b).unwrap());
    dec_us.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let mb = total_raw as f64 / (1024.0 * 1024.0);
    let bps = (total_enc * 8) as f64 / total_raw as f64;

    BenchRow {
        corpus: corpus_name.to_string(),
        alphabet: "Bytes".to_string(),
        order: format!("k={}", order),
        strategy: strat_name.to_string(),
        framing: frame_name.to_string(),
        kind: if codec.lz77().is_some() {
            "lz77"
        } else if codec.is_sort_preserving() {
            "sort"
        } else {
            "ecdc"
        }
        .to_string(),
        sort_preserving: codec.is_sort_preserving(),
        raw_bytes: total_raw,
        encoded_bytes: total_enc,
        compression_ratio: total_raw as f64 / total_enc.max(1) as f64,
        bits_per_symbol: bps,
        empirical_h0: 0.0,
        empirical_hk: 0.0,
        redundancy_bits: 0.0,
        train_compile_ms,
        encode_mb_s: mb / (enc_us[samples / 2] / 1e6),
        decode_mb_s: mb / (dec_us[samples / 2] / 1e6),
        encode_p95_us: enc_us[(samples * 95) / 100],
        decode_p95_us: dec_us[(samples * 95) / 100],
        num_states: codec.num_states(),
        ecdc_bytes: codec.to_bytes().len(),
        memory_bytes: codec.memory_footprint_bytes(),
    }
}

fn bench_short_records_deflate(
    corpus_name: &str,
    records: &[Vec<u8>],
    label: &str,
    level: c_int,
) -> BenchRow {
    let total_raw: usize = records.iter().map(|r| r.len()).sum();
    let max_rec = records.iter().map(|r| r.len()).max().unwrap_or(64);
    let mut enc_buf = vec![0u8; max_rec * 2 + 128];
    let mut dec_buf = vec![0u8; max_rec + 16];
    let mut enc_list = Vec::with_capacity(records.len());
    for r in records {
        let n = deflate_compress(r, &mut enc_buf, level);
        let m = deflate_decompress(&enc_buf[..n], &mut dec_buf);
        assert_eq!(&dec_buf[..m], r.as_slice());
        enc_list.push(enc_buf[..n].to_vec());
    }
    let total_enc: usize = enc_list.iter().map(|e| e.len()).sum();

    let samples = 15usize;
    let mut enc_us = Vec::with_capacity(samples);
    let mut dec_us = Vec::with_capacity(samples);
    for _ in 0..samples {
        let t0 = Instant::now();
        for r in records {
            let n = deflate_compress(r, &mut enc_buf, level);
            std::hint::black_box(n);
        }
        enc_us.push(t0.elapsed().as_secs_f64() * 1e6);

        let t1 = Instant::now();
        for e in &enc_list {
            let m = deflate_decompress(e, &mut dec_buf);
            std::hint::black_box(&dec_buf[..m]);
        }
        dec_us.push(t1.elapsed().as_secs_f64() * 1e6);
    }
    enc_us.sort_by(|a, b| a.partial_cmp(b).unwrap());
    dec_us.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let mb = total_raw as f64 / (1024.0 * 1024.0);

    BenchRow {
        corpus: corpus_name.to_string(),
        alphabet: "Bytes".to_string(),
        order: "—".to_string(),
        strategy: label.to_string(),
        framing: "zlib".to_string(),
        kind: "baseline".to_string(),
        sort_preserving: false,
        raw_bytes: total_raw,
        encoded_bytes: total_enc,
        compression_ratio: total_raw as f64 / total_enc.max(1) as f64,
        bits_per_symbol: (total_enc * 8) as f64 / total_raw as f64,
        empirical_h0: 0.0,
        empirical_hk: 0.0,
        redundancy_bits: 0.0,
        train_compile_ms: 0.0,
        encode_mb_s: mb / (enc_us[samples / 2] / 1e6),
        decode_mb_s: mb / (dec_us[samples / 2] / 1e6),
        encode_p95_us: enc_us[(samples * 95) / 100],
        decode_p95_us: dec_us[(samples * 95) / 100],
        num_states: 0,
        ecdc_bytes: 0,
        memory_bytes: 0,
    }
}

fn bench_short_records_bzip2(
    corpus_name: &str,
    records: &[Vec<u8>],
    label: &str,
    level: c_int,
) -> BenchRow {
    let total_raw: usize = records.iter().map(|r| r.len()).sum();
    let max_rec = records.iter().map(|r| r.len()).max().unwrap_or(64);
    let mut enc_buf = vec![0u8; max_rec * 2 + 1024];
    let mut dec_buf = vec![0u8; max_rec + 16];
    let mut enc_list = Vec::with_capacity(records.len());
    for r in records {
        let n = bzip2_compress(r, &mut enc_buf, level);
        let m = bzip2_decompress(&enc_buf[..n], &mut dec_buf);
        assert_eq!(&dec_buf[..m], r.as_slice());
        enc_list.push(enc_buf[..n].to_vec());
    }
    let total_enc: usize = enc_list.iter().map(|e| e.len()).sum();

    let samples = 5usize;
    let mut enc_us = Vec::with_capacity(samples);
    let mut dec_us = Vec::with_capacity(samples);
    for _ in 0..samples {
        let t0 = Instant::now();
        for r in records {
            let n = bzip2_compress(r, &mut enc_buf, level);
            std::hint::black_box(n);
        }
        enc_us.push(t0.elapsed().as_secs_f64() * 1e6);

        let t1 = Instant::now();
        for e in &enc_list {
            let m = bzip2_decompress(e, &mut dec_buf);
            std::hint::black_box(&dec_buf[..m]);
        }
        dec_us.push(t1.elapsed().as_secs_f64() * 1e6);
    }
    enc_us.sort_by(|a, b| a.partial_cmp(b).unwrap());
    dec_us.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let mb = total_raw as f64 / (1024.0 * 1024.0);

    BenchRow {
        corpus: corpus_name.to_string(),
        alphabet: "Bytes".to_string(),
        order: "—".to_string(),
        strategy: label.to_string(),
        framing: "bz2".to_string(),
        kind: "baseline".to_string(),
        sort_preserving: false,
        raw_bytes: total_raw,
        encoded_bytes: total_enc,
        compression_ratio: total_raw as f64 / total_enc.max(1) as f64,
        bits_per_symbol: (total_enc * 8) as f64 / total_raw as f64,
        empirical_h0: 0.0,
        empirical_hk: 0.0,
        redundancy_bits: 0.0,
        train_compile_ms: 0.0,
        encode_mb_s: mb / (enc_us[samples / 2] / 1e6),
        decode_mb_s: mb / (dec_us[samples / 2] / 1e6),
        encode_p95_us: enc_us[(samples * 95) / 100],
        decode_p95_us: dec_us[(samples * 95) / 100],
        num_states: 0,
        ecdc_bytes: 0,
        memory_bytes: 0,
    }
}

fn bench_bytes(
    corpus_name: &str,
    data: &[u8],
    order: usize,
    strat_name: &str,
    strategy: CodeStrategy,
    frame_name: &str,
    framing: Framing,
    lz77: Option<Lz77Config>,
) -> BenchRow {
    let t_train = Instant::now();
    let mut trainer = MarkovTrainer::new(MarkovConfig {
        alphabet: AlphabetKind::Bytes,
        order,
        max_states: if order == 0 { 1 } else { 256 },
        min_context_count: 4,
        ..MarkovConfig::default()
    })
    .unwrap();
    trainer.feed_bytes(data);
    let model = trainer.build().unwrap();
    let mut ccfg = CodecConfig::default()
        .with_strategy(strategy)
        .with_framing(framing);
    if let Some(lz) = lz77 {
        ccfg = ccfg.with_lz77(lz);
    }
    let codec = CompiledCodec::compile(&model, ccfg).unwrap();
    let train_compile_ms = t_train.elapsed().as_secs_f64() * 1000.0;

    let mut enc_buf = vec![0u8; data.len() * 3 + 64];
    let mut dec_buf = vec![0u8; data.len()];

    let enc_len = if framing == Framing::EosDelimited {
        let n = codec.encode_bytes_into_eos(data, &mut enc_buf).unwrap();
        let dec = codec.decode_bytes_eos(&enc_buf[..n]).unwrap();
        assert_eq!(dec.as_slice(), data);
        n
    } else {
        let n = codec.encode_bytes_into(data, &mut enc_buf).unwrap();
        codec
            .decode_bytes_into_exact(&enc_buf[..n], &mut dec_buf)
            .unwrap();
        assert_eq!(dec_buf.as_slice(), data);
        n
    };

    let samples = 25usize;
    let mut enc_us = Vec::with_capacity(samples);
    let mut dec_us = Vec::with_capacity(samples);

    for _ in 0..samples {
        let t0 = Instant::now();
        let n = if framing == Framing::EosDelimited {
            codec.encode_bytes_into_eos(data, &mut enc_buf).unwrap()
        } else {
            codec.encode_bytes_into(data, &mut enc_buf).unwrap()
        };
        enc_us.push(t0.elapsed().as_secs_f64() * 1e6);

        let t1 = Instant::now();
        if framing == Framing::EosDelimited {
            let d = codec.decode_bytes_eos(&enc_buf[..n]).unwrap();
            std::hint::black_box(d);
        } else {
            codec
                .decode_bytes_into_exact(&enc_buf[..n], &mut dec_buf)
                .unwrap();
            std::hint::black_box(&dec_buf);
        }
        dec_us.push(t1.elapsed().as_secs_f64() * 1e6);
    }

    enc_us.sort_by(|a, b| a.partial_cmp(b).unwrap());
    dec_us.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let enc_med_s = enc_us[samples / 2] / 1e6;
    let dec_med_s = dec_us[samples / 2] / 1e6;
    let mb = data.len() as f64 / (1024.0 * 1024.0);

    let metrics = evaluate_codec_bytes(&codec, data).unwrap();
    let ecdc_bytes = codec.to_bytes().len();

    BenchRow {
        corpus: corpus_name.to_string(),
        alphabet: "Bytes".to_string(),
        order: format!("k={}", order),
        strategy: strat_name.to_string(),
        framing: frame_name.to_string(),
        kind: if codec.lz77().is_some() {
            "lz77"
        } else if codec.is_sort_preserving() {
            "sort"
        } else {
            "ecdc"
        }
        .to_string(),
        sort_preserving: codec.is_sort_preserving(),
        raw_bytes: data.len(),
        encoded_bytes: enc_len,
        compression_ratio: data.len() as f64 / enc_len.max(1) as f64,
        bits_per_symbol: metrics.bits_per_symbol,
        empirical_h0: metrics.empirical_h0,
        empirical_hk: metrics.empirical_h_order,
        redundancy_bits: metrics.redundancy_bits,
        train_compile_ms,
        encode_mb_s: mb / enc_med_s,
        decode_mb_s: mb / dec_med_s,
        encode_p95_us: enc_us[(samples * 95) / 100],
        decode_p95_us: dec_us[(samples * 95) / 100],
        num_states: codec.num_states(),
        ecdc_bytes,
        memory_bytes: codec.memory_footprint_bytes(),
    }
}

fn bench_utf8(
    corpus_name: &str,
    text: &str,
    order: usize,
    strat_name: &str,
    strategy: CodeStrategy,
    lz77: Option<Lz77Config>,
) -> BenchRow {
    let t_train = Instant::now();
    let mut trainer = MarkovTrainer::new(MarkovConfig::utf8(order)).unwrap();
    trainer.feed_str(text);
    let model = trainer.build().unwrap();
    let mut ccfg = CodecConfig::default()
        .with_strategy(strategy)
        .with_framing(Framing::EosDelimited);
    if let Some(lz) = lz77 {
        ccfg = ccfg.with_lz77(lz);
    }
    let codec = CompiledCodec::compile(&model, ccfg).unwrap();
    let train_compile_ms = t_train.elapsed().as_secs_f64() * 1000.0;

    let enc = codec.encode_str_eos(text).unwrap();
    let dec = codec.decode_str_eos(&enc).unwrap();
    assert_eq!(dec, text);

    let samples = 25usize;
    let mut enc_us = Vec::with_capacity(samples);
    let mut dec_us = Vec::with_capacity(samples);
    for _ in 0..samples {
        let t0 = Instant::now();
        let e = codec.encode_str_eos(text).unwrap();
        enc_us.push(t0.elapsed().as_secs_f64() * 1e6);

        let t1 = Instant::now();
        let d = codec.decode_str_eos(&e).unwrap();
        std::hint::black_box(d);
        dec_us.push(t1.elapsed().as_secs_f64() * 1e6);
    }
    enc_us.sort_by(|a, b| a.partial_cmp(b).unwrap());
    dec_us.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let mb = text.len() as f64 / (1024.0 * 1024.0);

    let syms: Vec<u32> = text.chars().map(|c| c as u32).collect();
    let metrics = evaluate_codec_symbols(&codec, &syms, text.len()).unwrap();

    BenchRow {
        corpus: corpus_name.to_string(),
        alphabet: "UTF-8".to_string(),
        order: format!("k={}", order),
        strategy: strat_name.to_string(),
        framing: "EOS".to_string(),
        kind: if codec.lz77().is_some() {
            "lz77"
        } else if codec.is_sort_preserving() {
            "sort"
        } else {
            "ecdc"
        }
        .to_string(),
        sort_preserving: codec.is_sort_preserving(),
        raw_bytes: text.len(),
        encoded_bytes: enc.len(),
        compression_ratio: text.len() as f64 / enc.len().max(1) as f64,
        bits_per_symbol: metrics.bits_per_symbol,
        empirical_h0: metrics.empirical_h0,
        empirical_hk: metrics.empirical_h_order,
        redundancy_bits: metrics.redundancy_bits,
        train_compile_ms,
        encode_mb_s: mb / (enc_us[samples / 2] / 1e6),
        decode_mb_s: mb / (dec_us[samples / 2] / 1e6),
        encode_p95_us: enc_us[(samples * 95) / 100],
        decode_p95_us: dec_us[(samples * 95) / 100],
        num_states: codec.num_states(),
        ecdc_bytes: codec.to_bytes().len(),
        memory_bytes: codec.memory_footprint_bytes(),
    }
}

fn bench_bpe_tokens(
    corpus_name: &str,
    raw_bytes: &[u8],
    order: usize,
    strat_name: &str,
    strategy: CodeStrategy,
) -> BenchRow {
    let bpe = ByteBpeTokenizer::train(raw_bytes, 384);
    let tokens = bpe.tokenize(std::str::from_utf8(raw_bytes).unwrap());

    let t_train = Instant::now();
    let mut trainer = MarkovTrainer::new(MarkovConfig::tokens(bpe.vocab_size(), order)).unwrap();
    trainer.feed_symbols(&tokens);
    let model = trainer.build().unwrap();
    let codec = CompiledCodec::compile(
        &model,
        CodecConfig::default()
            .with_strategy(strategy)
            .with_framing(Framing::LengthDeclared),
    )
    .unwrap();
    let train_compile_ms = t_train.elapsed().as_secs_f64() * 1000.0;

    let enc = codec.encode_symbols(&tokens).unwrap();
    let dec = codec.decode_symbols_exact(&enc, tokens.len()).unwrap();
    assert_eq!(dec, tokens);

    let samples = 25usize;
    let mut enc_us = Vec::with_capacity(samples);
    let mut dec_us = Vec::with_capacity(samples);
    for _ in 0..samples {
        let t0 = Instant::now();
        let e = codec.encode_symbols(&tokens).unwrap();
        enc_us.push(t0.elapsed().as_secs_f64() * 1e6);

        let t1 = Instant::now();
        let d = codec.decode_symbols_exact(&e, tokens.len()).unwrap();
        std::hint::black_box(d);
        dec_us.push(t1.elapsed().as_secs_f64() * 1e6);
    }
    enc_us.sort_by(|a, b| a.partial_cmp(b).unwrap());
    dec_us.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let mb = raw_bytes.len() as f64 / (1024.0 * 1024.0);

    let metrics = evaluate_codec_symbols(&codec, &tokens, raw_bytes.len()).unwrap();

    BenchRow {
        corpus: corpus_name.to_string(),
        alphabet: "Tokens".to_string(),
        order: format!("k={}", order),
        strategy: strat_name.to_string(),
        framing: "LenDecl".to_string(),
        kind: if codec.lz77().is_some() {
            "lz77"
        } else if codec.is_sort_preserving() {
            "sort"
        } else {
            "ecdc"
        }
        .to_string(),
        sort_preserving: codec.is_sort_preserving(),
        raw_bytes: raw_bytes.len(),
        encoded_bytes: enc.len(),
        compression_ratio: raw_bytes.len() as f64 / enc.len().max(1) as f64,
        bits_per_symbol: metrics.bits_per_symbol,
        empirical_h0: metrics.empirical_h0,
        empirical_hk: metrics.empirical_h_order,
        redundancy_bits: metrics.redundancy_bits,
        train_compile_ms,
        encode_mb_s: mb / (enc_us[samples / 2] / 1e6),
        decode_mb_s: mb / (dec_us[samples / 2] / 1e6),
        encode_p95_us: enc_us[(samples * 95) / 100],
        decode_p95_us: dec_us[(samples * 95) / 100],
        num_states: codec.num_states(),
        ecdc_bytes: codec.to_bytes().len(),
        memory_bytes: codec.memory_footprint_bytes(),
    }
}

fn print_row(r: &BenchRow) {
    println!(
        "{:<16} {:<6} {:<15} {:<7} {:>7.2}x {:>10.1} {:>10.1} {:>8.3} {:>9.2}",
        r.corpus,
        r.order,
        r.strategy,
        r.framing,
        r.compression_ratio,
        r.encode_mb_s,
        r.decode_mb_s,
        r.bits_per_symbol,
        r.train_compile_ms
    );
}

fn render_json(rows: &[BenchRow]) -> String {
    let mut s = String::from("[\n");
    for (i, r) in rows.iter().enumerate() {
        if i > 0 {
            s.push_str(",\n");
        }
        let _ = write!(
            s,
            "  {{\"corpus\":\"{}\",\"alphabet\":\"{}\",\"order\":\"{}\",\"strategy\":\"{}\",\"framing\":\"{}\",\"kind\":\"{}\",\"sort_preserving\":{},\"raw_bytes\":{},\"encoded_bytes\":{},\"compression_ratio\":{:.4},\"bits_per_symbol\":{:.4},\"empirical_h0\":{:.4},\"empirical_hk\":{:.4},\"redundancy_bits\":{:.4},\"train_compile_ms\":{:.3},\"encode_mb_s\":{:.2},\"decode_mb_s\":{:.2},\"encode_p95_us\":{:.1},\"decode_p95_us\":{:.1},\"num_states\":{},\"ecdc_bytes\":{},\"memory_bytes\":{}}}",
            r.corpus,
            r.alphabet,
            r.order,
            r.strategy,
            r.framing,
            r.kind,
            r.sort_preserving,
            r.raw_bytes,
            r.encoded_bytes,
            r.compression_ratio,
            r.bits_per_symbol,
            r.empirical_h0,
            r.empirical_hk,
            r.redundancy_bits,
            r.train_compile_ms,
            r.encode_mb_s,
            r.decode_mb_s,
            r.encode_p95_us,
            r.decode_p95_us,
            r.num_states,
            r.ecdc_bytes,
            r.memory_bytes
        );
    }
    s.push_str("\n]\n");
    s
}

fn render_html(rows: &[BenchRow]) -> String {
    let json = render_json(rows);
    let max_enc_ecdc = rows
        .iter()
        .filter(|r| r.kind != "baseline")
        .map(|r| r.encode_mb_s)
        .fold(0.0f64, f64::max);
    let max_dec_ecdc = rows
        .iter()
        .filter(|r| r.kind != "baseline")
        .map(|r| r.decode_mb_s)
        .fold(0.0f64, f64::max);
    let short_ecdc_ratio = rows
        .iter()
        .filter(|r| r.corpus.starts_with("Short") && r.kind != "baseline")
        .map(|r| r.compression_ratio)
        .fold(0.0f64, f64::max);
    let short_def_ratio = rows
        .iter()
        .find(|r| r.corpus.starts_with("Short") && r.strategy == "Deflate-L6")
        .map(|r| r.compression_ratio)
        .unwrap_or(0.0);

    format!(
        r##"<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>entropy-codec vs deflate &amp; bzip2 — Performance Benchmark Report</title>
<style>
  :root {{
    --bg:#0b0f17; --surface:#121826; --surface-2:#192234; --border:#25324a;
    --text:#e6edf7; --muted:#8b9bb4; --accent:#38bdf8; --accent2:#818cf8;
    --green:#34d399; --amber:#fbbf24; --mono:ui-monospace,Menlo,Consolas,monospace;
    --sans:system-ui,-apple-system,Segoe UI,Roboto,sans-serif;
  }}
  * {{ box-sizing:border-box; }}
  body {{ margin:0; background:var(--bg); color:var(--text); font-family:var(--sans); padding:24px; }}
  .wrap {{ max-width:1360px; margin:0 auto; }}
  h1 {{ margin:0 0 6px; font-size:1.5rem; letter-spacing:-0.02em; }}
  .sub {{ color:var(--muted); margin:0 0 22px; font-size:0.9rem; }}
  .kpis {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(210px,1fr)); gap:12px; margin-bottom:20px; }}
  .kpi {{ background:var(--surface); border:1px solid var(--border); border-radius:12px; padding:14px 16px; }}
  .kpi .lbl {{ font-size:0.74rem; color:var(--muted); text-transform:uppercase; letter-spacing:0.05em; }}
  .kpi .val {{ font-size:1.4rem; font-weight:700; font-family:var(--mono); margin-top:4px; color:var(--accent); }}
  .card {{ background:var(--surface); border:1px solid var(--border); border-radius:12px; padding:18px; margin-bottom:18px; }}
  .card h2 {{ margin:0 0 12px; font-size:1rem; display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:8px; }}
  .charts {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(540px,1fr)); gap:16px; }}
  .filters {{ display:flex; gap:8px; flex-wrap:wrap; }}
  select {{ background:var(--bg); color:var(--text); border:1px solid var(--border); border-radius:8px; padding:6px 10px; font-size:0.84rem; }}
  table {{ width:100%; border-collapse:collapse; font-family:var(--mono); font-size:0.8rem; }}
  th, td {{ padding:8px 10px; border-bottom:1px solid var(--border); text-align:right; }}
  th:nth-child(-n+4), td:nth-child(-n+4) {{ text-align:left; }}
  th {{ color:var(--muted); font-family:var(--sans); font-weight:600; }}
  tr:hover {{ background:rgba(56,189,248,0.06); }}
  .pill {{ display:inline-block; padding:2px 7px; border-radius:999px; font-size:0.72rem; font-weight:600; }}
  .pill.sort {{ background:rgba(52,211,153,0.15); color:var(--green); border:1px solid rgba(52,211,153,0.4); }}
  .pill.ecdc {{ background:rgba(56,189,248,0.15); color:var(--accent); border:1px solid rgba(56,189,248,0.4); }}
  .pill.lz77 {{ background:rgba(192,132,252,0.18); color:#c084fc; border:1px solid rgba(192,132,252,0.45); }}
  .pill.baseline {{ background:rgba(251,191,36,0.15); color:var(--amber); border:1px solid rgba(251,191,36,0.45); }}
  svg {{ width:100%; height:auto; display:block; }}
</style>
</head>
<body>
<div class="wrap">
  <h1>entropy-codec vs. deflate (zlib) &amp; bzip2 &middot; Performance Report</h1>
  <p class="sub">Throughput is measured in uncompressed MiB/s (input volume for encode, output volume for decode) across {count} verified configurations.</p>

  <div class="kpis">
    <div class="kpi"><div class="lbl">ecdc Peak Encode</div><div class="val">{max_enc_ecdc:.1} MB/s</div></div>
    <div class="kpi"><div class="lbl">ecdc Peak Decode</div><div class="val">{max_dec_ecdc:.1} MB/s</div></div>
    <div class="kpi"><div class="lbl">Short Keys (56B) ecdc</div><div class="val" style="color:var(--green)">{short_ecdc_ratio:.2}x</div></div>
    <div class="kpi"><div class="lbl">Short Keys (56B) Deflate-L6</div><div class="val" style="color:var(--amber)">{short_def_ratio:.2}x</div></div>
  </div>

  <div class="card" style="padding:12px 18px">
    <div class="filters">
      <label style="font-size:0.82rem;color:var(--muted)">Corpus:
        <select id="f-corpus"><option value="all">All Corpora</option></select>
      </label>
      <label style="font-size:0.82rem;color:var(--muted)">Strategy:
        <select id="f-strategy"><option value="all">All Strategies</option></select>
      </label>
      <label style="font-size:0.82rem;color:var(--muted)">Type:
        <select id="f-kind">
          <option value="all">All (ecdc + Baselines)</option>
          <option value="ecdc">ecdc (Huffman)</option>
          <option value="lz77">ecdc (LZ77 + Markov)</option>
          <option value="sort">ecdc (Sort-Preserving)</option>
          <option value="baseline">Baselines (deflate / bzip2)</option>
        </select>
      </label>
    </div>
  </div>

  <div class="charts">
    <div class="card">
      <h2>Throughput (Uncompressed MiB/s) <span style="font-size:0.76rem;color:var(--muted)">Cyan = Encode &middot; Indigo = Decode</span></h2>
      <div id="chart-throughput"></div>
    </div>
    <div class="card">
      <h2>Compression Ratio <span style="font-size:0.76rem;color:var(--muted)">Purple = LZ77+Markov &middot; Green = Sort-Preserving &middot; Cyan = Huffman &middot; Amber = Baseline</span></h2>
      <div id="chart-ratio"></div>
    </div>
  </div>

  <div class="card">
    <h2>Full Benchmark Matrix</h2>
    <div style="overflow-x:auto">
      <table>
        <thead>
          <tr>
            <th>Corpus</th><th>Order</th><th>Strategy</th><th>Frame</th>
            <th>Ratio</th><th>Bits/Sym</th><th>Enc MB/s</th><th>Dec MB/s</th>
            <th>Enc p95 (µs)</th><th>Dec p95 (µs)</th><th>Train ms</th><th>.ecdc KB</th>
          </tr>
        </thead>
        <tbody id="tbl-body"></tbody>
      </table>
    </div>
  </div>
</div>

<script>
const DATA = {json};

function populateFilters() {{
  const corpora = [...new Set(DATA.map(d => d.corpus))];
  const strats = [...new Set(DATA.map(d => d.strategy))];
  const fc = document.getElementById('f-corpus');
  const fs = document.getElementById('f-strategy');
  corpora.forEach(c => fc.insertAdjacentHTML('beforeend', `<option value="${{c}}">${{c}}</option>`));
  strats.forEach(s => fs.insertAdjacentHTML('beforeend', `<option value="${{s}}">${{s}}</option>`));
}}

function filtered() {{
  const c = document.getElementById('f-corpus').value;
  const s = document.getElementById('f-strategy').value;
  const k = document.getElementById('f-kind').value;
  return DATA.filter(d =>
    (c === 'all' || d.corpus === c) &&
    (s === 'all' || d.strategy === s) &&
    (k === 'all' || d.kind === k)
  );
}}

function renderThroughputChart(containerId, items) {{
  const rowH = 26, padL = 215, padR = 56, padT = 8, padB = 10, width = 580;
  const maxVal = Math.max(...items.flatMap(it => [it.encode_mb_s, it.decode_mb_s]), 1);
  const height = padT + items.length * rowH + padB;
  const barArea = width - padL - padR;

  let svg = `<svg viewBox="0 0 ${{width}} ${{height}}">`;
  items.forEach((it, idx) => {{
    const y = padT + idx * rowH;
    const label = `${{it.corpus}} ${{it.order === '—' ? '' : it.order + ' '}}${{it.strategy}}`;
    svg += `<text x="${{padL - 8}}" y="${{y + 15}}" fill="#8b9bb4" font-size="10.2" font-family="ui-monospace,monospace" text-anchor="end">${{label}}</text>`;
    const w1 = Math.max(2, (it.encode_mb_s / maxVal) * barArea);
    const w2 = Math.max(2, (it.decode_mb_s / maxVal) * barArea);
    svg += `<rect x="${{padL}}" y="${{y + 3}}" width="${{w1.toFixed(1)}}" height="8" rx="2" fill="#38bdf8"><title>${{label}} Encode: ${{it.encode_mb_s.toFixed(1)}} MB/s</title></rect>`;
    svg += `<rect x="${{padL}}" y="${{y + 13}}" width="${{w2.toFixed(1)}}" height="8" rx="2" fill="#818cf8"><title>${{label}} Decode: ${{it.decode_mb_s.toFixed(1)}} MB/s</title></rect>`;
    svg += `<text x="${{(padL + Math.max(w1, w2) + 5).toFixed(1)}}" y="${{y + 15}}" fill="#e6edf7" font-size="9.2" font-family="ui-monospace,monospace">${{it.encode_mb_s.toFixed(0)}}/${{it.decode_mb_s.toFixed(0)}}</text>`;
  }});
  svg += `</svg>`;
  document.getElementById(containerId).innerHTML = svg;
}}

function renderRatioChart(containerId, items) {{
  const rowH = 26, padL = 215, padR = 56, padT = 8, padB = 10, width = 580;
  const maxVal = Math.max(...items.map(it => it.compression_ratio), 1);
  const height = padT + items.length * rowH + padB;
  const barArea = width - padL - padR;

  let svg = `<svg viewBox="0 0 ${{width}} ${{height}}">`;
  items.forEach((it, idx) => {{
    const y = padT + idx * rowH;
    const label = `${{it.corpus}} ${{it.order === '—' ? '' : it.order + ' '}}${{it.strategy}}`;
    const color = it.kind === 'baseline' ? '#fbbf24' : (it.kind === 'lz77' ? '#c084fc' : (it.kind === 'sort' ? '#34d399' : '#38bdf8'));
    const w = Math.max(2, (it.compression_ratio / maxVal) * barArea);
    svg += `<text x="${{padL - 8}}" y="${{y + 16}}" fill="#8b9bb4" font-size="10.2" font-family="ui-monospace,monospace" text-anchor="end">${{label}}</text>`;
    svg += `<rect x="${{padL}}" y="${{y + 5}}" width="${{w.toFixed(1)}}" height="15" rx="3" fill="${{color}}"><title>${{label}}: ${{it.compression_ratio.toFixed(2)}}x</title></rect>`;
    svg += `<text x="${{(padL + w + 5).toFixed(1)}}" y="${{y + 16}}" fill="#e6edf7" font-size="9.5" font-family="ui-monospace,monospace">${{it.compression_ratio.toFixed(2)}}x</text>`;
  }});
  svg += `</svg>`;
  document.getElementById(containerId).innerHTML = svg;
}}

function render() {{
  const rows = filtered();
  document.getElementById('tbl-body').innerHTML = rows.map(r => `
    <tr>
      <td>${{r.corpus}}</td>
      <td>${{r.order}}</td>
      <td><span class="pill ${{r.kind}}">${{r.strategy}}</span></td>
      <td>${{r.framing}}</td>
      <td style="color:${{r.kind === 'baseline' ? 'var(--amber)' : 'var(--green)'}};font-weight:700">${{r.compression_ratio.toFixed(2)}}x</td>
      <td>${{r.bits_per_symbol.toFixed(3)}}</td>
      <td style="color:var(--accent)">${{r.encode_mb_s.toFixed(1)}}</td>
      <td style="color:var(--accent2)">${{r.decode_mb_s.toFixed(1)}}</td>
      <td>${{r.encode_p95_us.toFixed(0)}}</td>
      <td>${{r.decode_p95_us.toFixed(0)}}</td>
      <td>${{r.train_compile_ms > 0 ? r.train_compile_ms.toFixed(2) : '—'}}</td>
      <td>${{r.ecdc_bytes > 0 ? (r.ecdc_bytes / 1024).toFixed(1) : '—'}}</td>
    </tr>`).join('');

  const top = rows.slice(0, 22);
  renderThroughputChart('chart-throughput', top);
  renderRatioChart('chart-ratio', top);
}}

populateFilters();
['f-corpus', 'f-strategy', 'f-kind'].forEach(id => document.getElementById(id).addEventListener('change', render));
render();
</script>
</body>
</html>
"##,
        count = rows.len(),
        max_enc_ecdc = max_enc_ecdc,
        max_dec_ecdc = max_dec_ecdc,
        short_ecdc_ratio = short_ecdc_ratio,
        short_def_ratio = short_def_ratio,
        json = json
    )
}
