use entropy_codec::{
    train_successor_codecs_bytes, CodecConfig, CompiledCodec, CostTable, EmMode, EmTrainConfig,
    Framing, InterleaveContextPolicy, InterleavedCodec, InterleavedConfig, InterleavedOptimizer,
    Lz77Config, MarkovConfig, MarkovTrainer, OptimizedScheme, OptimizerConfig, PcaConfig,
    PcaPreprocess,
};

fn train_codec(corpus: &[u8], order: usize, cfg: CodecConfig) -> CompiledCodec {
    let mut tr = MarkovTrainer::new(MarkovConfig::bytes(order)).unwrap();
    tr.feed_bytes(corpus);
    let model = tr.build().unwrap();
    CompiledCodec::compile(&model, cfg).unwrap()
}

#[test]
fn orthogonal_lz77_roundtrip_all_continuous_wire_modes_and_policies() {
    let prose =
        b"The quick brown fox jumps over the lazy dog in the quiet sunlit meadow. ".repeat(20);
    let json =
        b"{\"service\":\"edge\",\"region\":\"us-east-1\",\"status\":200,\"ok\":true}\n".repeat(20);

    let mut mixed = Vec::new();
    for _ in 0..4 {
        mixed.extend_from_slice(&prose[..140]);
        mixed.extend_from_slice(&json[..140]);
    }
    // Add an RLE run to exercise overlapping backreferences (dist < len)
    mixed.extend_from_slice(&[b'A'; 64]);

    let strategies = [
        CodecConfig::huffman(),
        CodecConfig::range(),
        CodecConfig::arithmetic(),
    ];
    let policies = [
        InterleaveContextPolicy::Lockstep,
        InterleaveContextPolicy::ResumeOwn,
        InterleaveContextPolicy::ResetPerSegment,
    ];

    for strat in &strategies {
        let c0 = train_codec(&prose, 2, strat.clone());
        let c1 = train_codec(&json, 2, strat.clone());
        for &policy in &policies {
            let ic = InterleavedCodec::new(
                vec![c0.clone(), c1.clone()],
                InterleavedConfig::new()
                    .with_context_policy(policy)
                    .with_lz77(Some(Lz77Config::default())),
            )
            .unwrap();

            // Length-declared roundtrip
            let enc = ic.encode_bytes(&mixed).unwrap();
            let dec = ic.decode_bytes_exact(&enc, mixed.len()).unwrap();
            assert_eq!(dec, mixed);

            // EOS-delimited roundtrip
            let enc_eos = ic.encode_bytes_eos(&mixed).unwrap();
            let dec_eos = ic.decode_bytes_eos(&enc_eos).unwrap();
            assert_eq!(dec_eos, mixed);

            // Empty input roundtrip
            let enc_empty = ic.encode_bytes_eos(&[]).unwrap();
            let dec_empty = ic.decode_bytes_eos(&enc_empty).unwrap();
            assert!(dec_empty.is_empty());
        }
    }
}

#[test]
fn phase6_mixed_regime_benchmark_and_em_comparison() {
    let prose = b"In the quiet valley beyond the mountains, travelers gathered each autumn to share stories of distant seas and forgotten maps. ".repeat(40);
    let markup = b"{{Infobox settlement | name = Springfield | population_total = 114394 | timezone = CST | utc_offset = -6 | website = https://example.org }}\n".repeat(40);
    let code = b"pub fn decode_segment(buf: &[u8], state: &mut u32) -> Result<usize, CodecError> { Ok(buf.len()) }\n".repeat(40);

    // Build a 5-codec candidate bank (3 domain codecs + 1 duplicate + 1 weak noise codec)
    let noise: Vec<u8> = (0..1024).map(|i| ((i * 131 + 7) % 256) as u8).collect();
    let bank = vec![
        train_codec(&noise, 1, CodecConfig::range()),
        train_codec(&prose, 2, CodecConfig::range()),
        train_codec(&markup, 2, CodecConfig::range()),
        train_codec(&code, 2, CodecConfig::range()),
        train_codec(&prose, 2, CodecConfig::range()),
    ];

    let mut doc = Vec::new();
    for _ in 0..4 {
        doc.extend_from_slice(&prose[..200]);
        doc.extend_from_slice(&markup[..200]);
        doc.extend_from_slice(&code[..200]);
    }

    // 1. PCA + Bank Stats
    let table = CostTable::from_bytes(&bank, &doc).unwrap();
    let pca = table.run_pca(&PcaConfig {
        preprocess: PcaPreprocess::RowCentered,
        window_size: 16,
        max_components: 5,
        compute_scores: false,
    });
    assert!(pca.effective_dimensions(0.95) <= 3);

    // 2. Jointly Optimized Interleaved (plain)
    let opt_plain = InterleavedOptimizer::optimize_bytes(
        &bank,
        &doc,
        &OptimizerConfig {
            max_k: 3,
            evaluate_mixture: true,
            ..OptimizerConfig::default()
        },
    )
    .unwrap();
    assert!(matches!(
        opt_plain.scheme,
        OptimizedScheme::Interleaved { .. }
    ));
    assert!(opt_plain.encoded_bytes < opt_plain.best_single_bytes);

    // 3. Jointly Optimized Interleaved + Orthogonal LZ77
    let opt_lz77 = InterleavedOptimizer::optimize_bytes(
        &bank,
        &doc,
        &OptimizerConfig {
            max_k: 3,
            lz77: Some(Lz77Config::default()),
            ..OptimizerConfig::default()
        },
    )
    .unwrap();
    assert!(opt_lz77.encoded_bytes < opt_plain.encoded_bytes);

    // 4. Hard EM Symbol-Level Successor Training from weak polluted seeds
    let mut s0 = prose[..80].to_vec();
    s0.extend_from_slice(&markup[..40]);
    let mut s1 = markup[..80].to_vec();
    s1.extend_from_slice(&code[..40]);
    let mut s2 = code[..80].to_vec();
    s2.extend_from_slice(&prose[..40]);
    let seeds = vec![
        train_codec(&s0, 1, CodecConfig::range()),
        train_codec(&s1, 1, CodecConfig::range()),
        train_codec(&s2, 1, CodecConfig::range()),
    ];

    let em_res = train_successor_codecs_bytes(
        &seeds,
        &[&doc],
        &[&doc],
        &EmTrainConfig {
            mode: EmMode::Hard,
            max_iterations: 5,
            framing: Framing::LengthDeclared,
            markov_config: MarkovConfig::bytes(2),
            codec_config: CodecConfig::range(),
            ..EmTrainConfig::default()
        },
    )
    .unwrap();
    assert!(em_res.best_val_bytes < em_res.initial_val_bytes);

    println!(
        "Phase 6 Benchmark ({} B mixed 3-regime doc): single={} B | opt_interleaved={} B | opt_interleaved+lz77={} B | mixture={:?} B | em_seed={} B -> em_hard={} B | pca_eff_dim95={}",
        doc.len(),
        opt_plain.best_single_bytes,
        opt_plain.encoded_bytes,
        opt_lz77.encoded_bytes,
        opt_plain.mixture_bytes,
        em_res.initial_val_bytes,
        em_res.best_val_bytes,
        pca.effective_dimensions(0.95),
    );
}
