use entropy_codec::{
    analyze_bytes, evaluate_codec_bytes, kl_divergence_bytes, trace_surprisal, ByteBpeTokenizer,
    ByteCode, CodeStrategy, CodecConfig, CompiledCodec, FixedWidthCode, Framing, MarkovConfig,
    MarkovTrainer, StaticPrefixCode, Tokenizer, Transcoder, Utf8Code, VarIntCode,
};

const SAMPLE_CORPUS: &[u8] = b"\
The quick brown fox jumps over the lazy dog. \
Compressive mapping between prefix-free codes generalizes Huffman coding, \
n-gram Markov models, UTF-8 charsets, LLM tokenizers, and sort-preserving alphabetic trees. \
In information theory, Shannon entropy bounds the expected length of any prefix-free code. \
Higher-order Markov models capture local statistical structure and reduce conditional entropy. \
The quick brown fox jumps over the lazy dog again and again.";

/// Deterministic xorshift64 PRNG for property/fuzz tests without external crates.
struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
    fn range(&mut self, max: usize) -> usize {
        (self.next() as usize) % max
    }
}

#[test]
fn markov_orders_and_strategies_roundtrip_length_declared_and_eos() {
    let strategies = [
        CodeStrategy::CanonicalHuffman,
        CodeStrategy::GilbertMoore,
        CodeStrategy::GarsiaWachs,
    ];
    let framings = [Framing::LengthDeclared, Framing::EosDelimited];

    for &order in &[0usize, 1, 2, 3] {
        let mut trainer = MarkovTrainer::new(MarkovConfig::bytes(order)).unwrap();
        trainer.feed_bytes(SAMPLE_CORPUS);
        let model = trainer.build().unwrap();

        for &strategy in &strategies {
            for &framing in &framings {
                let codec = CompiledCodec::compile(
                    &model,
                    CodecConfig::default()
                        .with_strategy(strategy)
                        .with_framing(framing),
                )
                .unwrap();

                // Verify serialization round-trip preserves exact codec behavior
                let bytes = codec.to_bytes();
                let reloaded = CompiledCodec::from_bytes(&bytes).unwrap();

                let inputs: &[&[u8]] = &[
                    b"",
                    b"a",
                    b"The quick brown fox jumps over the lazy dog.",
                    &[0u8, 1, 2, 127, 128, 254, 255],
                    SAMPLE_CORPUS,
                ];

                for &inp in inputs {
                    // Length-declared always works on any codec
                    let enc = reloaded.encode_bytes(inp).unwrap();
                    let dec = reloaded.decode_bytes_exact(&enc, inp.len()).unwrap();
                    assert_eq!(dec.as_slice(), inp);

                    // Zero-alloc slice path
                    let mut enc_buf = vec![0u8; inp.len() * 3 + 16];
                    let enc_n = reloaded.encode_bytes_into(inp, &mut enc_buf).unwrap();
                    assert_eq!(&enc_buf[..enc_n], enc.as_slice());
                    let mut dec_buf = vec![0u8; inp.len()];
                    reloaded
                        .decode_bytes_into_exact(&enc_buf[..enc_n], &mut dec_buf)
                        .unwrap();
                    assert_eq!(dec_buf.as_slice(), inp);

                    // EOS-delimited when configured
                    if framing == Framing::EosDelimited {
                        let enc_eos = reloaded.encode_bytes_eos(inp).unwrap();
                        let dec_eos = reloaded.decode_bytes_eos(&enc_eos).unwrap();
                        assert_eq!(dec_eos.as_slice(), inp);
                    }
                }
            }
        }
    }
}

#[test]
fn higher_order_markov_improves_compression() {
    let mut ratios = Vec::new();
    for order in 0..=2 {
        let mut trainer = MarkovTrainer::new(MarkovConfig::bytes(order)).unwrap();
        trainer.feed_bytes(SAMPLE_CORPUS);
        let model = trainer.build().unwrap();
        let codec = CompiledCodec::compile(&model, CodecConfig::huffman()).unwrap();
        let metrics = evaluate_codec_bytes(&codec, SAMPLE_CORPUS).unwrap();
        ratios.push(metrics.compression_ratio);
    }
    assert!(
        ratios[0] > 1.3,
        "order-0 should compress English text, got {:.2}x",
        ratios[0]
    );
    assert!(
        ratios[1] > ratios[0],
        "order-1 ({:.2}x) should beat order-0 ({:.2}x)",
        ratios[1],
        ratios[0]
    );
    assert!(
        ratios[2] > ratios[1],
        "order-2 ({:.2}x) should beat order-1 ({:.2}x)",
        ratios[2],
        ratios[1]
    );
}

#[test]
fn sort_preserving_markov_bytes_property() {
    let mut rng = Rng(0xDEAD_BEEF_CAFE_1234);

    for &order in &[0usize, 1, 2] {
        let mut trainer = MarkovTrainer::new(MarkovConfig::bytes(order)).unwrap();
        trainer.feed_bytes(SAMPLE_CORPUS);
        let model = trainer.build().unwrap();

        for &strategy in &[CodeStrategy::GarsiaWachs, CodeStrategy::GilbertMoore] {
            // EOS-delimited guarantees exact lexicographical order for ALL variable-length strings,
            // including when one string is a strict prefix of another!
            let codec = CompiledCodec::compile(
                &model,
                CodecConfig::default()
                    .with_strategy(strategy)
                    .with_framing(Framing::EosDelimited),
            )
            .unwrap();

            let mut keys: Vec<Vec<u8>> = vec![
                b"".to_vec(),
                b"a".to_vec(),
                b"ab".to_vec(),
                b"abc".to_vec(),
                b"abd".to_vec(),
                b"the".to_vec(),
                b"the ".to_vec(),
                b"the quick".to_vec(),
                b"the quick brown".to_vec(),
                vec![0, 0, 0],
                vec![0, 0, 1],
                vec![255],
                vec![255, 0],
                vec![255, 255],
            ];
            for _ in 0..80 {
                let len = rng.range(24);
                let mut k = Vec::with_capacity(len);
                for _ in 0..len {
                    k.push((rng.next() & 0xFF) as u8);
                }
                keys.push(k);
            }

            let encoded: Vec<Vec<u8>> = keys
                .iter()
                .map(|k| codec.encode_bytes_eos(k).unwrap())
                .collect();

            for i in 0..keys.len() {
                for j in 0..keys.len() {
                    assert_eq!(
                        keys[i].cmp(&keys[j]),
                        encoded[i].cmp(&encoded[j]),
                        "sort-order mismatch (order={}, strategy={:?}) for {:?} vs {:?}",
                        order,
                        strategy,
                        keys[i],
                        keys[j]
                    );
                }
            }
        }
    }
}

#[test]
fn utf8_sparse_sort_preserving_and_huffman_roundtrip() {
    let corpus = "Hello, world! こんにちは世界! Привет мир! 🦀🔥🚀 αβγδεζ";
    let mut trainer = MarkovTrainer::new(MarkovConfig::utf8(1)).unwrap();
    trainer.feed_str(corpus);
    let model = trainer.build().unwrap();

    // 1. Canonical Huffman UTF-8 (uses Escape + raw UTF-8 for unseen codepoints)
    let huff = CompiledCodec::compile(
        &model,
        CodecConfig::huffman().with_framing(Framing::EosDelimited),
    )
    .unwrap();
    let unseen_text = "Hello! Unseen emoji: 🦄✨ and kanji: 漢字";
    let enc = huff.encode_str_eos(unseen_text).unwrap();
    let dec = huff.decode_str_eos(&enc).unwrap();
    assert_eq!(dec, unseen_text);

    // 2. Sort-preserving Garsia-Wachs UTF-8 (uses interval leaves + big-endian offset)
    let gw = CompiledCodec::compile(
        &model,
        CodecConfig::sort_preserving().with_framing(Framing::EosDelimited),
    )
    .unwrap();
    let gw_reloaded = CompiledCodec::from_bytes(&gw.to_bytes()).unwrap();

    let strings = [
        "",
        "A",
        "AB",
        "Hello",
        "Hello!",
        "Hello, world!",
        "αβγ",
        "αβδ",
        "Привет",
        "こんにちは",
        "漢字",
        "🦀",
        "🦄",
    ];
    let encs: Vec<Vec<u8>> = strings
        .iter()
        .map(|s| gw_reloaded.encode_str_eos(s).unwrap())
        .collect();

    for (s, e) in strings.iter().zip(encs.iter()) {
        assert_eq!(gw_reloaded.decode_str_eos(e).unwrap(), *s);
    }
    for i in 0..strings.len() {
        for j in 0..strings.len() {
            assert_eq!(
                strings[i].cmp(strings[j]),
                encs[i].cmp(&encs[j]),
                "UTF-8 sort mismatch for {:?} vs {:?}",
                strings[i],
                strings[j]
            );
        }
    }
}

#[test]
fn bpe_tokenizer_and_llm_token_stream_codec() {
    let bpe = ByteBpeTokenizer::train(SAMPLE_CORPUS, 300);
    let tokens = bpe.tokenize(core::str::from_utf8(SAMPLE_CORPUS).unwrap());

    let mut trainer = MarkovTrainer::new(MarkovConfig::tokens(bpe.vocab_size(), 1)).unwrap();
    trainer.feed_symbols(&tokens);
    let model = trainer.build().unwrap();

    for &strategy in &[CodeStrategy::CanonicalHuffman, CodeStrategy::GarsiaWachs] {
        let codec = CompiledCodec::compile(
            &model,
            CodecConfig::default()
                .with_strategy(strategy)
                .with_framing(Framing::LengthDeclared),
        )
        .unwrap();
        let reloaded = CompiledCodec::from_bytes(&codec.to_bytes()).unwrap();

        let encoded = reloaded.encode_symbols(&tokens).unwrap();
        let decoded_tokens = reloaded
            .decode_symbols_exact(&encoded, tokens.len())
            .unwrap();
        assert_eq!(decoded_tokens, tokens);

        let restored_text = bpe.detokenize(&decoded_tokens).unwrap();
        assert_eq!(restored_text.as_bytes(), SAMPLE_CORPUS);
    }
}

#[test]
fn direct_prefix_code_transcoding() {
    // 1. ByteCode <-> VarIntCode
    let data = b"Transcoding between prefix-free codes!";
    let (varint_bytes, count) = Transcoder::new(ByteCode, VarIntCode)
        .transcode_all(data)
        .unwrap();
    assert_eq!(count, data.len());
    let restored = Transcoder::new(VarIntCode, ByteCode)
        .transcode_exact(&varint_bytes, count)
        .unwrap();
    assert_eq!(restored.as_slice(), data);

    // 2. Utf8Code <-> CompiledCodec (EOS-delimited)
    let text = "UTF-8 direct transcoding 🦀!";
    let mut trainer = MarkovTrainer::new(MarkovConfig::utf8(1)).unwrap();
    trainer.feed_str(text);
    let model = trainer.build().unwrap();
    let codec = CompiledCodec::compile(
        &model,
        CodecConfig::huffman().with_framing(Framing::EosDelimited),
    )
    .unwrap();

    let (compressed, sym_count) = codec
        .encode_from_prefix_code(&Utf8Code, text.as_bytes())
        .unwrap();
    assert_eq!(sym_count, text.chars().count());
    let back_to_utf8 = codec
        .decode_to_prefix_code(&Utf8Code, &compressed, None)
        .unwrap();
    assert_eq!(back_to_utf8.as_slice(), text.as_bytes());

    // 3. StaticPrefixCode <-> FixedWidthCode
    let static_code =
        StaticPrefixCode::new(&[(0, 0b0, 1), (1, 0b10, 2), (2, 0b110, 3), (3, 0b111, 3)]).unwrap();
    let fixed = FixedWidthCode::with_bits(2).unwrap();
    let src_bytes = [0b00_01_10_11u8, 0b11_10_01_00u8]; // 8 symbols: 0,1,2,3,3,2,1,0
    let compressed_static = Transcoder::new(fixed, static_code.clone())
        .transcode_exact(&src_bytes, 8)
        .unwrap();
    let back_fixed = Transcoder::new(static_code, fixed)
        .transcode_exact(&compressed_static, 8)
        .unwrap();
    assert_eq!(back_fixed, src_bytes);
}

#[test]
fn analysis_and_surprisal_metrics() {
    let stats = analyze_bytes(SAMPLE_CORPUS, 2);
    assert!(stats.conditional_entropies[0] > stats.conditional_entropies[1]);
    assert!(stats.conditional_entropies[1] > stats.conditional_entropies[2]);

    let kl_same = kl_divergence_bytes(SAMPLE_CORPUS, SAMPLE_CORPUS);
    let kl_diff = kl_divergence_bytes(SAMPLE_CORPUS, b"zzzzzzzzzzzzzzzzzzzzzzzzz");
    assert!(kl_same < kl_diff);

    let mut trainer = MarkovTrainer::new(MarkovConfig::bytes(1)).unwrap();
    trainer.feed_bytes(SAMPLE_CORPUS);
    let model = trainer.build().unwrap();
    let codec = CompiledCodec::compile(&model, CodecConfig::huffman()).unwrap();

    let test_syms: Vec<u32> = b"the quick ZZZ".iter().map(|&b| b as u32).collect();
    let trace = trace_surprisal(&codec, &test_syms).unwrap();
    assert_eq!(trace.entries.len(), test_syms.len());
    // Rare 'Z' should cost more bits than common 'e' or ' '
    let z_bits = trace.entries.last().unwrap().code_bits;
    let space_bits = trace.entries[3].code_bits;
    assert!(z_bits > space_bits);
}

#[test]
fn malformed_inputs_never_panic() {
    let mut trainer = MarkovTrainer::new(MarkovConfig::bytes(1)).unwrap();
    trainer.feed_bytes(SAMPLE_CORPUS);
    let model = trainer.build().unwrap();
    let codec = CompiledCodec::compile(
        &model,
        CodecConfig::huffman().with_framing(Framing::EosDelimited),
    )
    .unwrap();
    let valid_ecdc = codec.to_bytes();

    // Corrupted .ecdc bytes (flipped bits, truncations, random bytes)
    let mut rng = Rng(0x1234_5678_9ABC_DEF0);
    for len in [0usize, 1, 4, 16, 27, 28, valid_ecdc.len() - 1] {
        assert!(CompiledCodec::from_bytes(&valid_ecdc[..len]).is_err());
    }
    for _ in 0..50 {
        let mut corrupted = valid_ecdc.clone();
        let idx = rng.range(corrupted.len());
        corrupted[idx] ^= 1 << (rng.next() % 8);
        assert!(CompiledCodec::from_bytes(&corrupted).is_err());
    }

    // Arbitrary random bitstreams into decode_bytes_eos / decode_bytes_exact must not panic
    for _ in 0..100 {
        let len = rng.range(64);
        let mut garbage = Vec::with_capacity(len);
        for _ in 0..len {
            garbage.push((rng.next() & 0xFF) as u8);
        }
        let _ = codec.decode_bytes_eos(&garbage);
        let _ = codec.decode_bytes_exact(&garbage, 100);
    }
}

#[test]
fn bit_length_histogram_encoding() {
    use entropy_codec::HistogramFormat;

    let mut trainer = MarkovTrainer::new(MarkovConfig::bytes(1)).unwrap();
    trainer.feed_bytes(SAMPLE_CORPUS);
    let model = trainer.build().unwrap();
    let codec = CompiledCodec::compile(
        &model,
        CodecConfig::sort_preserving().with_framing(Framing::EosDelimited),
    )
    .unwrap();

    let payload = b"The quick brown fox jumps over the lazy dog.";
    let (enc_eos, hist_eos) = codec.encode_bytes_eos_with_histogram(payload).unwrap();
    let enc_plain = codec.encode_bytes_eos(payload).unwrap();
    assert_eq!(enc_eos, enc_plain);

    let hist_only = codec.encode_bytes_histogram(payload).unwrap();
    assert_eq!(hist_eos, hist_only);
    assert_eq!(hist_eos.total_tokens(), payload.len());
    assert!(hist_eos.total_bits() > 0);
    assert!(hist_eos.min_bits() >= 1);
    assert!(hist_eos.max_bits() >= hist_eos.min_bits());

    // Sum of bin counts equals total_tokens and weighted sum equals total_bits
    let sum_counts: usize = hist_eos.bins().values().sum();
    let sum_bits: usize = hist_eos.bins().iter().map(|(&b, &c)| b as usize * c).sum();
    assert_eq!(sum_counts, payload.len());
    assert_eq!(sum_bits, hist_eos.total_bits());

    // Verify all 3 output formats
    let json = hist_eos.render(HistogramFormat::Json);
    assert!(json.starts_with('{') && json.ends_with('}'));
    assert!(json.contains("\"total_tokens\":44"));

    let txt = hist_eos.render(HistogramFormat::Txt);
    assert!(txt.contains("Bit-Length Histogram (44 tokens"));
    assert!(txt.contains("bits |"));

    let svg = hist_eos.render(HistogramFormat::Svg);
    assert!(svg.starts_with("<svg "));
    assert!(svg.contains("Encoded Token Bit-Length Distribution"));
    assert!(svg.trim_end().ends_with("</svg>"));

    // Also verify UTF-8 alphabet histogram
    let mut u_trainer = MarkovTrainer::new(MarkovConfig::utf8(1)).unwrap();
    u_trainer.feed_str("Hello, world! こんにちは世界! 🦀🔥🚀");
    let u_codec = CompiledCodec::compile(
        &u_trainer.build().unwrap(),
        CodecConfig::huffman().with_framing(Framing::EosDelimited),
    )
    .unwrap();
    let sample = "Hello 🦀🦄";
    let (u_enc, u_hist) = u_codec.encode_str_eos_with_histogram(sample).unwrap();
    assert_eq!(u_codec.decode_str_eos(&u_enc).unwrap(), sample);
    assert_eq!(u_hist.total_tokens(), sample.chars().count());
    assert_eq!(u_hist, u_codec.encode_str_histogram(sample).unwrap());
}

#[test]
fn arithmetic_and_range_roundtrip_all_orders_and_framings() {
    let all_bytes: Vec<u8> = (0..=255u8).collect();
    let all_ff = vec![0xFFu8; 64];
    let payloads: Vec<&[u8]> = vec![
        b"",
        b"\x00",
        b"\xFF",
        b"The quick brown fox jumps over the lazy dog!",
        &all_ff,
        &all_bytes,
        SAMPLE_CORPUS,
    ];

    for order in [0usize, 1, 2, 3] {
        let mut trainer = MarkovTrainer::new(MarkovConfig::bytes(order)).unwrap();
        trainer.feed_bytes(SAMPLE_CORPUS);
        let model = trainer.build().unwrap();

        for &strategy in &[CodeStrategy::Arithmetic, CodeStrategy::Range] {
            for &framing in &[Framing::LengthDeclared, Framing::EosDelimited] {
                let codec = CompiledCodec::compile(
                    &model,
                    CodecConfig::default()
                        .with_strategy(strategy)
                        .with_framing(framing),
                )
                .unwrap();

                // Verify .ecdc v2 serialization roundtrip
                let serialized = codec.to_bytes();
                assert_eq!(
                    serialized[4], 2,
                    "Arithmetic/Range must serialize as .ecdc v2"
                );
                let reloaded = CompiledCodec::from_bytes(&serialized).unwrap();
                assert_eq!(reloaded.strategy(), strategy);
                assert_eq!(reloaded.framing(), framing);
                assert_eq!(reloaded.order(), order);
                assert_eq!(reloaded.cdf_bits(), codec.cdf_bits());

                for &payload in &payloads {
                    let enc = codec.encode_bytes(payload).unwrap();
                    let enc2 = reloaded.encode_bytes(payload).unwrap();
                    assert_eq!(enc, enc2);

                    let dec = reloaded.decode_bytes_exact(&enc, payload.len()).unwrap();
                    assert_eq!(
                        dec.as_slice(),
                        payload,
                        "length-declared mismatch (order={}, strategy={:?}, len={})",
                        order,
                        strategy,
                        payload.len()
                    );

                    // Zero-allocation slice encode/decode
                    let mut enc_buf = vec![0u8; payload.len() * 4 + 32];
                    let written = codec.encode_bytes_into(payload, &mut enc_buf).unwrap();
                    assert_eq!(&enc_buf[..written], enc.as_slice());

                    let mut dec_buf = vec![0u8; payload.len()];
                    reloaded
                        .decode_bytes_into_exact(&enc_buf[..written], &mut dec_buf)
                        .unwrap();
                    assert_eq!(dec_buf.as_slice(), payload);

                    if framing == Framing::EosDelimited {
                        let enc_eos = codec.encode_bytes_eos(payload).unwrap();
                        let dec_eos = reloaded.decode_bytes_eos(&enc_eos).unwrap();
                        assert_eq!(
                            dec_eos.as_slice(),
                            payload,
                            "EOS mismatch (order={}, strategy={:?}, len={})",
                            order,
                            strategy,
                            payload.len()
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn arithmetic_and_range_strict_sort_preservation() {
    let mut keys: Vec<Vec<u8>> = vec![
        b"".to_vec(),
        b"\x00".to_vec(),
        b"\x00\x00".to_vec(),
        b"\x00\xff".to_vec(),
        b"a".to_vec(),
        b"aa".to_vec(),
        b"aaa".to_vec(),
        b"aab".to_vec(),
        b"ab".to_vec(),
        b"apple".to_vec(),
        b"application".to_vec(),
        b"apply".to_vec(),
        b"b".to_vec(),
        b"banana".to_vec(),
        b"the".to_vec(),
        b"the quick".to_vec(),
        b"the quick brown fox".to_vec(),
        b"zebra".to_vec(),
        b"\xfe".to_vec(),
        b"\xff".to_vec(),
        b"\xff\x00".to_vec(),
        b"\xff\xff".to_vec(),
    ];
    keys.sort();
    keys.dedup();

    for order in [0usize, 1, 2] {
        let mut trainer = MarkovTrainer::new(MarkovConfig::bytes(order)).unwrap();
        trainer.feed_bytes(SAMPLE_CORPUS);
        let model = trainer.build().unwrap();

        for &strategy in &[CodeStrategy::Arithmetic, CodeStrategy::Range] {
            assert!(strategy.is_sort_preserving());
            let codec = CompiledCodec::compile(
                &model,
                CodecConfig::default()
                    .with_strategy(strategy)
                    .with_framing(Framing::EosDelimited),
            )
            .unwrap();

            let encoded: Vec<Vec<u8>> = keys
                .iter()
                .map(|k| codec.encode_bytes_eos(k).unwrap())
                .collect();

            for i in 0..keys.len() {
                for j in (i + 1)..keys.len() {
                    assert!(
                        encoded[i] < encoded[j],
                        "sort-order mismatch (order={}, strategy={:?}) for {:?} ({:02x?}) vs {:?} ({:02x?})",
                        order,
                        strategy,
                        keys[i],
                        encoded[i],
                        keys[j],
                        encoded[j]
                    );
                }
            }
        }
    }
}

#[test]
fn arithmetic_and_range_utf8_and_bpe_sparse_alphabets() {
    let utf8_corpus = "Hello, world! Café résumé naïve — 日本語テスト 🚀🎉\n".repeat(16);
    let mut trainer = MarkovTrainer::new(MarkovConfig::utf8(1)).unwrap();
    trainer.feed_str(&utf8_corpus);
    let model = trainer.build().unwrap();

    for &strategy in &[CodeStrategy::Arithmetic, CodeStrategy::Range] {
        let codec = CompiledCodec::compile(
            &model,
            CodecConfig::default()
                .with_strategy(strategy)
                .with_framing(Framing::EosDelimited),
        )
        .unwrap();

        // Reload via .ecdc v2
        let codec = CompiledCodec::from_bytes(&codec.to_bytes()).unwrap();

        // Includes unseen codepoints (Greek + rare emoji) to exercise CodeLeaf::Interval
        let sample = "Café ΔΩ — 日本語 🛰️!";
        let enc = codec.encode_str_eos(sample).unwrap();
        let dec = codec.decode_str_eos(&enc).unwrap();
        assert_eq!(dec, sample);

        let enc_ld = codec.encode_str(sample).unwrap();
        let dec_ld = codec
            .decode_str_exact(&enc_ld, sample.chars().count())
            .unwrap();
        assert_eq!(dec_ld, sample);
    }

    // BPE token stream with Arithmetic and Range
    let bpe = ByteBpeTokenizer::train(SAMPLE_CORPUS, 300);
    let tokens = bpe.encode_bytes(SAMPLE_CORPUS);
    let mut tok_trainer = MarkovTrainer::new(MarkovConfig::tokens(bpe.vocab_size(), 1)).unwrap();
    tok_trainer.feed_symbols(&tokens);
    let tok_model = tok_trainer.build().unwrap();

    for &strategy in &[CodeStrategy::Arithmetic, CodeStrategy::Range] {
        let codec = CompiledCodec::compile(
            &tok_model,
            CodecConfig::default()
                .with_strategy(strategy)
                .with_framing(Framing::EosDelimited),
        )
        .unwrap();
        let enc = codec.encode_symbols_eos(&tokens).unwrap();
        let dec = codec.decode_symbols_eos(&enc).unwrap();
        assert_eq!(dec, tokens);
    }
}

#[test]
fn arithmetic_beats_huffman_on_skewed_distribution_and_metrics_histograms() {
    use entropy_codec::HistogramFormat;

    // 95% 'a', 5% 'b' -> H0 ~ 0.286 bits/symbol!
    // Prefix-free Huffman cannot go below 1.0 bit/symbol, while Arithmetic/Range can!
    let mut skewed = Vec::with_capacity(2000);
    for i in 0..2000 {
        if i % 20 == 0 {
            skewed.push(b'b');
        } else {
            skewed.push(b'a');
        }
    }

    let mut trainer = MarkovTrainer::new(MarkovConfig::bytes(0)).unwrap();
    trainer.feed_bytes(&skewed);
    let model = trainer.build().unwrap();

    let huff = CompiledCodec::compile(&model, CodecConfig::huffman()).unwrap();
    let arith = CompiledCodec::compile(&model, CodecConfig::arithmetic()).unwrap();
    let range = CompiledCodec::compile(&model, CodecConfig::range()).unwrap();

    let enc_huff = huff.encode_bytes(&skewed).unwrap();
    let enc_arith = arith.encode_bytes(&skewed).unwrap();
    let enc_range = range.encode_bytes(&skewed).unwrap();

    assert!(
        enc_arith.len() < enc_huff.len() / 2,
        "Arithmetic ({} B) should be less than half of Huffman ({} B) on 95/5 skewed data",
        enc_arith.len(),
        enc_huff.len()
    );
    assert!(
        enc_range.len() < enc_huff.len() / 2,
        "Range ({} B) should be less than half of Huffman ({} B) on 95/5 skewed data",
        enc_range.len(),
        enc_huff.len()
    );

    // Metrics & fractional surprisal trace
    let m_huff = evaluate_codec_bytes(&huff, &skewed).unwrap();
    let m_arith = evaluate_codec_bytes(&arith, &skewed).unwrap();
    let m_range = evaluate_codec_bytes(&range, &skewed).unwrap();

    assert!(m_huff.bits_per_symbol >= 1.0);
    assert!(
        m_arith.bits_per_symbol < 0.45,
        "expected sub-1-bit arithmetic rate, got {}",
        m_arith.bits_per_symbol
    );
    assert!(
        (m_arith.bits_per_symbol - m_range.bits_per_symbol).abs() < 1e-6,
        "Arithmetic and Range share the same CDF and should report identical theoretical surprisal"
    );
    assert!(m_arith.redundancy_bits.abs() < 0.15);

    let syms: Vec<u32> = skewed.iter().map(|&b| b as u32).collect();
    let trace = trace_surprisal(&arith, &syms).unwrap();
    assert!(trace.mean_bits < 0.45);
    assert!(
        trace.entries[1].surprisal_bits < 0.2,
        "expected fractional surprisal < 0.2 bits for 95%-frequent 'a', got {}",
        trace.entries[1].surprisal_bits
    );

    // Histograms (JSON, TXT, SVG) with fractional totals & sub-1-bit bin 0
    let (enc_hist, hist) = arith.encode_bytes_with_histogram(&skewed).unwrap();
    assert_eq!(enc_hist, enc_arith);
    let hist_only = arith.encode_bytes_histogram(&skewed).unwrap();
    assert_eq!(hist, hist_only);
    assert_eq!(hist.total_tokens(), skewed.len());
    assert!(hist.mean_bits() < 0.45);
    assert!(
        hist.bins().contains_key(&0),
        "expected bin 0 for sub-0.5-bit symbols"
    );
    let json = hist.render(HistogramFormat::Json);
    let txt = hist.render(HistogramFormat::Txt);
    let svg = hist.render(HistogramFormat::Svg);
    assert!(json.contains("\"total_tokens\":2000"));
    assert!(txt.contains("0 bits |"));
    assert!(svg.contains("<svg"));
}

#[test]
fn arithmetic_and_range_generative_sampling() {
    let mut trainer = MarkovTrainer::new(MarkovConfig::bytes(1)).unwrap();
    trainer.feed_bytes(SAMPLE_CORPUS);
    let model = trainer.build().unwrap();

    for &strategy in &[CodeStrategy::Arithmetic, CodeStrategy::Range] {
        let codec = CompiledCodec::compile(
            &model,
            CodecConfig::default()
                .with_strategy(strategy)
                .with_framing(Framing::EosDelimited),
        )
        .unwrap();

        let (bytes1, out1) = codec.generate_bytes(128, 42, false).unwrap();
        let (bytes2, out2) = codec.generate_bytes(128, 42, false).unwrap();
        assert_eq!(bytes1, bytes2);
        assert_eq!(out1.symbols.len(), 128);
        assert_eq!(out2.symbols.len(), 128);
        assert!(out1.bits_consumed > 0);
    }
}

#[test]
fn adaptive_arithmetic_codec_roundtrip_histograms_and_metrics() {
    use entropy_codec::{AdaptiveArithmeticCodec, AdaptiveConfig, HistogramFormat};

    let all_ff = vec![0xFFu8; 64];
    let payloads: Vec<&[u8]> = vec![
        b"",
        b"a",
        b"\xFF",
        &all_ff,
        b"abracadabra abracadabra abracadabra",
        SAMPLE_CORPUS,
    ];

    for cfg in [AdaptiveConfig::order0(), AdaptiveConfig::order1()] {
        let codec = AdaptiveArithmeticCodec::new(cfg).unwrap();
        for &payload in &payloads {
            let (enc, hist) = codec.encode_bytes_with_histogram(payload).unwrap();
            let dec = codec.decode_bytes_exact(&enc, payload.len()).unwrap();
            assert_eq!(dec.as_slice(), payload);
            assert_eq!(hist.total_tokens(), payload.len());

            let enc_eos = codec.encode_bytes_eos(payload).unwrap();
            let dec_eos = codec.decode_bytes_eos(&enc_eos).unwrap();
            assert_eq!(dec_eos.as_slice(), payload);
        }

        let repeated = SAMPLE_CORPUS.repeat(4);
        let metrics = codec.evaluate_bytes(&repeated).unwrap();
        assert!(
            metrics.compression_ratio > 1.5,
            "Adaptive order-{} should compress repeated corpus (got {:.2}x)",
            cfg.order,
            metrics.compression_ratio
        );
        let (_, hist) = codec.encode_bytes_with_histogram(&repeated).unwrap();
        assert!(hist.mean_bits() > 0.0 && hist.mean_bits() < 6.0);
        assert!(hist.render(HistogramFormat::Json).contains("\"bins\""));
        assert!(hist.render(HistogramFormat::Svg).contains("<svg"));
    }
}

#[test]
fn words_input_codec_roundtrip_compression_and_ecdc_serialization() {
    use entropy_codec::{evaluate_codec_words, trace_word_surprisal, AlphabetKind, WordDictionary};

    let corpus = SAMPLE_CORPUS.repeat(12);
    let dict = WordDictionary::train(&corpus, 256, 2);
    assert!(dict.vocab_size() > 10);
    assert!(dict.lookup(b"the ").is_some());

    let edge_cases: &[&[u8]] = &[
        b"",
        b"The quick brown fox jumps over the lazy dog.",
        b"The quick brown fox with UNSEEN_SUPER_RARE_WORD and trailing",
        b"caf\xc3\xa9 r\xc3\xa9sum\xc3\xa9 \x00\x01\xff binary",
        b"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa!", // > MAX_WORD_LEN
        b"   ...,,,!!!\n",
    ];

    for &order in &[0usize, 1usize] {
        let mut trainer =
            MarkovTrainer::new(MarkovConfig::words(dict.vocab_size(), order)).unwrap();
        trainer.feed_words(&corpus, &dict);
        let model = trainer.build().unwrap();

        for &strategy in &[
            CodeStrategy::CanonicalHuffman,
            CodeStrategy::GarsiaWachs,
            CodeStrategy::GilbertMoore,
            CodeStrategy::Arithmetic,
            CodeStrategy::Range,
        ] {
            let codec = CompiledCodec::compile_words(
                &model,
                dict.clone(),
                CodecConfig::default()
                    .with_strategy(strategy)
                    .with_framing(Framing::EosDelimited),
            )
            .unwrap();

            // Verify self-contained .ecdc serialization round-trip (embedded word dictionary)
            let bytes = codec.to_bytes();
            let reloaded = CompiledCodec::from_bytes(&bytes).unwrap();
            assert_eq!(
                reloaded.alphabet(),
                AlphabetKind::Words {
                    vocab_size: dict.vocab_size()
                }
            );
            assert_eq!(reloaded.word_dict(), Some(&dict));
            assert!(!reloaded.is_sort_preserving());

            for &sample in edge_cases {
                let (enc_eos, count) = reloaded.encode_words_eos(sample).unwrap();
                let dec_eos = reloaded.decode_words_eos(&enc_eos).unwrap();
                assert_eq!(
                    dec_eos.as_slice(),
                    sample,
                    "EOS roundtrip failed (order={}, strategy={:?})",
                    order,
                    strategy
                );

                let (enc_ld, count_ld) = reloaded.encode_words(sample).unwrap();
                assert_eq!(count, count_ld);
                let dec_ld = reloaded.decode_words_exact(&enc_ld, count_ld).unwrap();
                assert_eq!(
                    dec_ld.as_slice(),
                    sample,
                    "Length-declared roundtrip failed (order={}, strategy={:?})",
                    order,
                    strategy
                );
            }

            // Frequent word aliasing should achieve strong compression on the prose corpus
            let (enc_corpus, _) = reloaded.encode_words_eos(SAMPLE_CORPUS).unwrap();
            let ratio = (SAMPLE_CORPUS.len() as f64) / (enc_corpus.len() as f64);
            assert!(
                ratio > 2.0,
                "Words codec (order={}, strategy={:?}) should compress prose >2x, got {:.2}x",
                order,
                strategy,
                ratio
            );

            // Analysis, surprisal trace, histogram, and generative decoding
            let metrics = evaluate_codec_words(&reloaded, SAMPLE_CORPUS).unwrap();
            assert!(metrics.compression_ratio > 2.0);
            let trace = trace_word_surprisal(&reloaded, b"The quick UNSEEN_WORD dog.").unwrap();
            assert!(!trace.entries.is_empty());
            assert!(trace.entries.iter().any(|e| e.dict_id.is_none()));
            assert!(trace.entries.iter().any(|e| e.dict_id.is_some()));

            let hist = reloaded.encode_words_histogram(SAMPLE_CORPUS).unwrap();
            assert_eq!(hist.total_tokens(), metrics.symbol_count);

            let (gen_bytes, gen_out) = reloaded.generate_bytes(32, 42, false).unwrap();
            assert!(!gen_out.symbols.is_empty());
            assert!(!gen_bytes.is_empty());
        }
    }
}

#[test]
fn neural_codec_layers_attention_activations_roundtrip_and_ecdc_v3() {
    use entropy_codec::{NeuralActivation, NeuralConfig};

    let corpus = b"The quick brown fox jumps over the lazy dog. ".repeat(12);
    let sample = b"The quick brown fox jumps over the lazy dog! 0123\x00\xff";

    let configs = [
        (1, 0, 1, NeuralActivation::Relu, Framing::LengthDeclared),
        (2, 0, 1, NeuralActivation::Tanh, Framing::EosDelimited),
        (3, 0, 1, NeuralActivation::Silu, Framing::EosDelimited),
        (1, 1, 2, NeuralActivation::Gelu, Framing::LengthDeclared),
        (2, 1, 2, NeuralActivation::Gelu, Framing::EosDelimited),
        (3, 1, 4, NeuralActivation::Silu, Framing::EosDelimited),
    ];

    for (num_layers, attention_layers, num_heads, activation, framing) in configs {
        let cfg = NeuralConfig {
            num_layers,
            attention_layers,
            num_heads,
            context_len: 4,
            embed_dim: 8,
            hidden_dim: 16,
            activation,
            learning_rate: 0.02,
            epochs: 4,
            batch_size: 16,
            weight_decay: 1e-4,
            seed: 42,
            cdf_bits: 14,
        };
        let codec = CompiledCodec::train_neural_bytes(&corpus, cfg, framing).unwrap();
        assert_eq!(codec.strategy(), CodeStrategy::Neural);
        assert!(codec.is_sort_preserving());
        assert!(codec.neural_model().unwrap().param_count() > 0);

        // .ecdc v3 round-trip
        let raw_ecdc = codec.to_bytes();
        let reloaded = CompiledCodec::from_bytes(&raw_ecdc).unwrap();
        assert_eq!(reloaded.strategy(), CodeStrategy::Neural);
        assert_eq!(reloaded.framing(), framing);

        // Length-declared encode/decode
        let enc = reloaded.encode_bytes(sample).unwrap();
        let dec = reloaded.decode_bytes_exact(&enc, sample.len()).unwrap();
        assert_eq!(dec, sample);

        // Slice encode round-trip
        let mut buf = vec![0u8; sample.len() * 4 + 32];
        let written = reloaded.encode_bytes_into(sample, &mut buf).unwrap();
        assert_eq!(&buf[..written], &enc[..]);

        // EOS framing round-trip
        if framing == Framing::EosDelimited {
            let enc_eos = reloaded.encode_bytes_eos(sample).unwrap();
            let dec_eos = reloaded.decode_bytes_eos(&enc_eos).unwrap();
            assert_eq!(dec_eos, sample);
        }

        // Compression check on training corpus (should beat raw 8 bpb)
        let enc_corpus = reloaded.encode_bytes(&corpus).unwrap();
        assert!(
            enc_corpus.len() < corpus.len(),
            "neural codec (layers={}, attn={}) failed to compress corpus: {} >= {}",
            num_layers,
            attention_layers,
            enc_corpus.len(),
            corpus.len()
        );
    }
}

#[test]
fn neural_codec_strict_sort_preservation_analysis_histogram_and_generate() {
    use entropy_codec::{NeuralActivation, NeuralConfig};

    let corpus = b"alpha beta gamma delta the quick brown fox jumps over the lazy dog\n".repeat(10);
    let cfg = NeuralConfig {
        num_layers: 2,
        attention_layers: 1,
        num_heads: 2,
        context_len: 4,
        embed_dim: 8,
        hidden_dim: 24,
        activation: NeuralActivation::Gelu,
        learning_rate: 0.02,
        epochs: 5,
        batch_size: 16,
        weight_decay: 1e-4,
        seed: 7,
        cdf_bits: 14,
    };
    let codec = CompiledCodec::train_neural_bytes(&corpus, cfg, Framing::EosDelimited).unwrap();

    // Sort preservation
    let mut keys: Vec<Vec<u8>> = vec![
        b"".to_vec(),
        b"a".to_vec(),
        b"ab".to_vec(),
        b"alpha".to_vec(),
        b"beta".to_vec(),
        b"the".to_vec(),
        b"the quick".to_vec(),
        b"the quick brown".to_vec(),
        b"zebra".to_vec(),
    ];
    keys.sort();
    let encoded: Vec<Vec<u8>> = keys
        .iter()
        .map(|k| codec.encode_bytes_eos(k).unwrap())
        .collect();
    for i in 0..keys.len() {
        for j in (i + 1)..keys.len() {
            assert!(
                encoded[i] < encoded[j],
                "neural sort order violation: {:?} vs {:?}",
                keys[i],
                keys[j]
            );
        }
    }

    // Analysis, surprisal, histogram, and generative sampling
    let metrics = evaluate_codec_bytes(&codec, &corpus).unwrap();
    assert!(
        metrics.bits_per_symbol < 6.0,
        "expected <6 bpb, got {}",
        metrics.bits_per_symbol
    );
    assert!(metrics.compression_ratio > 1.3);

    let syms: Vec<u32> = corpus[..64].iter().map(|&b| b as u32).collect();
    let trace = trace_surprisal(&codec, &syms).unwrap();
    assert_eq!(trace.entries.len(), 64);
    assert!(trace.mean_bits > 0.0 && trace.mean_bits < 8.0);

    let hist = codec.encode_bytes_histogram(&corpus[..64]).unwrap();
    assert_eq!(hist.total_tokens(), 64);

    let (gen_bytes, gen_out) = codec.generate_bytes(48, 42, false).unwrap();
    assert_eq!(gen_bytes.len(), 48);
    assert!(gen_out.bits_consumed > 0);
}

#[test]
fn neural_codec_utf8_tokens_and_words_alphabets() {
    use entropy_codec::{NeuralConfig, WordDictionary};

    let cfg = NeuralConfig {
        num_layers: 1,
        attention_layers: 1,
        num_heads: 2,
        context_len: 3,
        embed_dim: 8,
        hidden_dim: 16,
        epochs: 3,
        batch_size: 16,
        ..NeuralConfig::default()
    };

    // UTF-8 with unseen characters (exercises Interval)
    let utf8_corpus = "Café résumé naïve — 日本語テスト 🚀\n".repeat(8);
    let utf8_codec =
        CompiledCodec::train_neural_str(&utf8_corpus, cfg.clone(), Framing::EosDelimited).unwrap();
    let utf8_codec = CompiledCodec::from_bytes(&utf8_codec.to_bytes()).unwrap();
    let utf8_sample = "Café ΔΩ 日本語 🛰️!";
    let enc = utf8_codec.encode_str_eos(utf8_sample).unwrap();
    assert_eq!(utf8_codec.decode_str_eos(&enc).unwrap(), utf8_sample);

    // Words alphabet with OOV escape
    let word_corpus =
        b"the quick brown fox jumps over the lazy dog and the fox runs fast ".repeat(8);
    let dict = WordDictionary::train(&word_corpus, 64, 2);
    let word_codec =
        CompiledCodec::train_neural_words(&word_corpus, dict, cfg, Framing::EosDelimited).unwrap();
    let word_codec = CompiledCodec::from_bytes(&word_codec.to_bytes()).unwrap();
    let word_sample = b"the quick brown fox meets unseen_word_xyz!";
    let (w_enc, w_count) = word_codec.encode_words_eos(word_sample).unwrap();
    assert_eq!(word_codec.decode_words_eos(&w_enc).unwrap(), word_sample);
    let (w_enc_ld, _) = word_codec.encode_words(word_sample).unwrap();
    assert_eq!(
        word_codec.decode_words_exact(&w_enc_ld, w_count).unwrap(),
        word_sample
    );
}

#[test]
fn high_order_markov_witten_bell_and_generation_fidelity() {
    use std::collections::HashSet;

    // Build a varied English corpus (~10 KB) so root counts are large (~10,000)
    // while individual 5-gram/6-gram contexts have modest counts (~15-30).
    let sentences = [
        "The quick brown fox jumps over the lazy dog in the quiet meadow. ",
        "Information theory quantifies entropy and conditional predictability in text. ",
        "Higher-order Markov models capture long-range local phrasing accurately. ",
        "Witten-Bell smoothing interpolates recursively down the suffix backoff chain. ",
        "Arithmetic coding maps probabilities directly without integer bit rounding. ",
        "Compressive coding preserves lexicographical order across variable-length keys. ",
    ];
    let mut corpus = Vec::new();
    for i in 0..25 {
        for s in &sentences {
            corpus.extend_from_slice(s.as_bytes());
        }
        if i % 2 == 0 {
            corpus.extend_from_slice(b"Entropy codecs turn random bits into realistic prose. ");
        }
    }

    // 1. Verify Witten-Bell state_weights gives a 5-gram state strong probability mass
    //    on its observed continuation instead of being drowned out by root counts.
    let mut trainer = MarkovTrainer::new(MarkovConfig {
        order: 5,
        max_states: 2048,
        min_context_count: 2,
        ..MarkovConfig::bytes(5)
    })
    .unwrap();
    trainer.feed_bytes(&corpus);
    let model5 = trainer.build().unwrap();

    let ctx_target: Vec<u32> = b"entro".iter().map(|&b| b as u32).collect();
    let idx = model5
        .states
        .iter()
        .position(|s| s.context == ctx_target)
        .expect("expected 5-gram state 'entro' to be retained");
    let (_, weights, _) = model5.state_weights(idx, false);
    let total_w: u64 = weights.iter().map(|&(_, w)| w).sum();
    let p_weight = weights
        .iter()
        .find(|&&(sym, _)| sym == b'p' as u32)
        .map(|&(_, w)| w)
        .unwrap_or(0);
    let p_prob = p_weight as f64 / total_w as f64;
    assert!(
        p_prob > 0.85,
        "expected P('p' | 'entro') > 0.85 under Witten-Bell, got {:.4}",
        p_prob
    );

    // 2. Verify order=5 and order=6 arithmetic generation produces text with much higher
    //    5-gram overlap with the training corpus and fewer random bits than order=2.
    let corpus_5grams: HashSet<&[u8]> = corpus.windows(5).collect();

    let train_and_measure = |order: usize| -> (f64, f64) {
        let mut t = MarkovTrainer::new(MarkovConfig {
            order,
            max_states: 4096,
            min_context_count: 2,
            ..MarkovConfig::bytes(order)
        })
        .unwrap();
        t.feed_bytes(&corpus);
        let m = t.build().unwrap();
        let codec = CompiledCodec::compile(
            &m,
            CodecConfig::arithmetic().with_framing(Framing::EosDelimited),
        )
        .unwrap();
        let (gen, out) = codec.generate_bytes(512, 42, false).unwrap();
        let matches = gen.windows(5).filter(|w| corpus_5grams.contains(w)).count();
        let overlap = matches as f64 / gen.windows(5).len() as f64;
        let bps = out.bits_consumed as f64 / gen.len() as f64;
        (overlap, bps)
    };

    let (overlap2, bps2) = train_and_measure(2);
    let (overlap5, bps5) = train_and_measure(5);
    let (overlap6, bps6) = train_and_measure(6);

    assert!(
        overlap5 > 0.75 && overlap5 > overlap2 + 0.25,
        "expected order=5 5-gram overlap ({:.3}) >> order=2 ({:.3})",
        overlap5,
        overlap2
    );
    assert!(
        overlap6 > 0.75 && overlap6 > overlap2 + 0.25,
        "expected order=6 5-gram overlap ({:.3}) >> order=2 ({:.3})",
        overlap6,
        overlap2
    );
    assert!(
        bps5 < bps2 * 0.5 && bps6 < bps2 * 0.5,
        "expected order=5 ({:.2} bps) and order=6 ({:.2} bps) to use far fewer bits than order=2 ({:.2} bps)",
        bps5,
        bps6,
        bps2
    );
}

#[test]
fn fuzzy_huffman_roundtrip_serialization_and_parity() {
    for order in [0usize, 1, 2] {
        let mut trainer = MarkovTrainer::new(MarkovConfig::bytes(order)).unwrap();
        trainer.feed_bytes(SAMPLE_CORPUS);
        let model = trainer.build().unwrap();

        let canon = CompiledCodec::compile(
            &model,
            CodecConfig::huffman().with_framing(Framing::EosDelimited),
        )
        .unwrap();
        let fuzzy1 = CompiledCodec::compile(
            &model,
            CodecConfig::fuzzy_huffman()
                .with_framing(Framing::EosDelimited)
                .with_fuzzy_seed(0x1122_3344_5566_7788),
        )
        .unwrap();
        let fuzzy2 = CompiledCodec::compile(
            &model,
            CodecConfig::fuzzy_huffman()
                .with_framing(Framing::EosDelimited)
                .with_fuzzy_seed(0x8877_6655_4433_2211),
        )
        .unwrap();

        assert_eq!(fuzzy1.strategy(), CodeStrategy::FuzzyHuffman);
        assert!(!fuzzy1.is_sort_preserving());

        // Serialize & reload .ecdc
        let bytes = fuzzy1.to_bytes();
        let reloaded = CompiledCodec::from_bytes(&bytes).unwrap();
        assert_eq!(reloaded.strategy(), CodeStrategy::FuzzyHuffman);
        assert_eq!(reloaded.fuzzy_seed(), 0x1122_3344_5566_7788);

        // Exact same encoded size / bit cost as Canonical Huffman, different bitstreams
        let enc_canon = canon.encode_bytes_eos(SAMPLE_CORPUS).unwrap();
        let enc_fuzzy1 = fuzzy1.encode_bytes_eos(SAMPLE_CORPUS).unwrap();
        let enc_reloaded = reloaded.encode_bytes_eos(SAMPLE_CORPUS).unwrap();
        let enc_fuzzy2 = fuzzy2.encode_bytes_eos(SAMPLE_CORPUS).unwrap();

        assert_eq!(enc_canon.len(), enc_fuzzy1.len());
        assert_eq!(enc_canon.len(), enc_fuzzy2.len());
        assert_eq!(enc_fuzzy1, enc_reloaded);
        assert_ne!(enc_canon, enc_fuzzy1);
        assert_ne!(enc_fuzzy1, enc_fuzzy2);

        // Lossless decode round-trip
        let dec1 = reloaded.decode_bytes_eos(&enc_fuzzy1).unwrap();
        assert_eq!(dec1.as_slice(), SAMPLE_CORPUS);
        let dec2 = fuzzy2.decode_bytes_eos(&enc_fuzzy2).unwrap();
        assert_eq!(dec2.as_slice(), SAMPLE_CORPUS);

        // Metrics parity
        let m_canon = evaluate_codec_bytes(&canon, SAMPLE_CORPUS).unwrap();
        let m_fuzzy = evaluate_codec_bytes(&reloaded, SAMPLE_CORPUS).unwrap();
        assert_eq!(m_canon.total_bits, m_fuzzy.total_bits);
    }
}

#[test]
fn lz77_roundtrip_all_strategies_framings_and_ecdc_serialization() {
    use entropy_codec::Lz77Config;

    let corpus = b"The quick brown fox jumps over the lazy dog. \
The quick brown fox jumps over the lazy dog! \
aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa \
{\"id\":12345,\"status\":\"ok\",\"path\":\"/api/v1/items\"}\n\
{\"id\":12346,\"status\":\"ok\",\"path\":\"/api/v1/items\"}\n"
        .repeat(4);

    let lz = Lz77Config::default()
        .with_window_size(4096)
        .with_min_match(4)
        .with_max_match(258)
        .with_max_chain(32)
        .with_lazy_match(true);

    let strategies = [
        CodeStrategy::CanonicalHuffman,
        CodeStrategy::FuzzyHuffman,
        CodeStrategy::GarsiaWachs,
        CodeStrategy::GilbertMoore,
        CodeStrategy::Arithmetic,
        CodeStrategy::Range,
    ];

    for &order in &[0usize, 1, 2] {
        let mut trainer = MarkovTrainer::new(MarkovConfig::bytes(order)).unwrap();
        trainer.feed_bytes(&corpus);
        let model = trainer.build().unwrap();

        for &strategy in &strategies {
            for &framing in &[Framing::LengthDeclared, Framing::EosDelimited] {
                let codec = CompiledCodec::compile(
                    &model,
                    CodecConfig::default()
                        .with_strategy(strategy)
                        .with_framing(framing)
                        .with_lz77(lz),
                )
                .unwrap();

                assert_eq!(codec.lz77(), Some(lz));
                assert!(!codec.is_sort_preserving());

                // Round-trip via .ecdc serialization
                let ecdc_bytes = codec.to_bytes();
                let reloaded = CompiledCodec::from_bytes(&ecdc_bytes).unwrap();
                assert_eq!(reloaded.lz77(), Some(lz));
                assert!(!reloaded.is_sort_preserving());

                // Round-trip on large repetitive payload, overlapping RLE, and tiny payload
                for payload in [
                    corpus.as_slice(),
                    b"a".repeat(300).as_slice(),
                    b"xyz".repeat(120).as_slice(),
                    b"short".as_slice(),
                    b"".as_slice(),
                ] {
                    if framing == Framing::EosDelimited {
                        let enc = reloaded.encode_bytes_eos(payload).unwrap();
                        let dec = reloaded.decode_bytes_eos(&enc).unwrap();
                        assert_eq!(dec, payload);

                        let mut slice_buf = vec![0u8; payload.len() * 3 + 64];
                        let n = reloaded
                            .encode_bytes_into_eos(payload, &mut slice_buf)
                            .unwrap();
                        assert_eq!(&slice_buf[..n], enc.as_slice());
                    } else {
                        let enc = reloaded.encode_bytes(payload).unwrap();
                        let dec = reloaded.decode_bytes_exact(&enc, payload.len()).unwrap();
                        assert_eq!(dec, payload);

                        let mut slice_buf = vec![0u8; payload.len() * 3 + 64];
                        let n = reloaded.encode_bytes_into(payload, &mut slice_buf).unwrap();
                        assert_eq!(&slice_buf[..n], enc.as_slice());

                        let mut dec_buf = vec![0u8; payload.len()];
                        reloaded
                            .decode_bytes_into_exact(&enc, &mut dec_buf)
                            .unwrap();
                        assert_eq!(dec_buf, payload);
                    }
                }
            }
        }
    }
}

#[test]
fn lz77_improves_large_repetitive_payloads_and_stays_compact_on_small_payloads() {
    use entropy_codec::Lz77Config;

    let mut large = Vec::new();
    for i in 0..200usize {
        large.extend_from_slice(
            format!(
                "{{\"ts\":1733318{:03},\"method\":\"GET\",\"path\":\"/api/v1/items\",\"status\":200,\"region\":\"us-east-1\"}}\n",
                i
            )
            .as_bytes(),
        );
    }

    let mut trainer = MarkovTrainer::new(MarkovConfig::bytes(2)).unwrap();
    trainer.feed_bytes(&large);
    let model = trainer.build().unwrap();

    let plain = CompiledCodec::compile(&model, CodecConfig::huffman()).unwrap();
    let lz_codec = CompiledCodec::compile(
        &model,
        CodecConfig::huffman().with_lz77(Lz77Config::default()),
    )
    .unwrap();

    let plain_enc = plain.encode_bytes(&large).unwrap();
    let lz_enc = lz_codec.encode_bytes(&large).unwrap();
    assert_eq!(
        lz_codec.decode_bytes_exact(&lz_enc, large.len()).unwrap(),
        large
    );
    // On repetitive JSON logs, LZ77+Markov should compress dramatically smaller than pure Markov
    assert!(
        lz_enc.len() * 2 < plain_enc.len(),
        "expected LZ77 ({} B) to be < half of plain Markov ({} B)",
        lz_enc.len(),
        plain_enc.len()
    );

    // On a tiny 40-byte payload with no repeats, LZ77 overhead should be minimal (<= 2 bytes)
    let tiny = b"{\"ts\":1733318001,\"method\":\"GET\"}";
    let plain_tiny = plain.encode_bytes(tiny).unwrap();
    let lz_tiny = lz_codec.encode_bytes(tiny).unwrap();
    assert_eq!(
        lz_codec.decode_bytes_exact(&lz_tiny, tiny.len()).unwrap(),
        tiny
    );
    assert!(
        lz_tiny.len() <= plain_tiny.len() + 2,
        "expected minimal LZ77 overhead on tiny payload: lz={} vs plain={}",
        lz_tiny.len(),
        plain_tiny.len()
    );

    // Analysis metrics reflect LZ77 compression
    let m_plain = evaluate_codec_bytes(&plain, &large).unwrap();
    let m_lz = evaluate_codec_bytes(&lz_codec, &large).unwrap();
    assert!(m_lz.compression_ratio > m_plain.compression_ratio * 2.0);
}

#[test]
fn lz77_utf8_tokens_and_words_roundtrip() {
    use entropy_codec::{Lz77Config, WordDictionary};

    let lz = Lz77Config::default()
        .with_min_match(3)
        .with_window_size(2048);

    // UTF-8
    let text = "Hello world! こんにちは世界! Hello world! こんにちは世界! ".repeat(8);
    let mut t_utf8 = MarkovTrainer::new(MarkovConfig::utf8(1)).unwrap();
    t_utf8.feed_str(&text);
    let c_utf8 = CompiledCodec::compile(
        &t_utf8.build().unwrap(),
        CodecConfig::range()
            .with_framing(Framing::EosDelimited)
            .with_lz77(lz),
    )
    .unwrap();
    let enc = c_utf8.encode_str_eos(&text).unwrap();
    assert_eq!(c_utf8.decode_str_eos(&enc).unwrap(), text);

    // Words
    let prose = b"the quick brown fox jumps over the lazy dog and the quick brown fox jumps over the lazy dog ".repeat(6);
    let dict = WordDictionary::train(&prose, 128, 1);
    let mut t_words = MarkovTrainer::new(MarkovConfig::words(dict.vocab_size(), 1)).unwrap();
    t_words.feed_words(&prose, &dict);
    let c_words = CompiledCodec::compile_words(
        &t_words.build().unwrap(),
        dict,
        CodecConfig::huffman()
            .with_framing(Framing::EosDelimited)
            .with_lz77(lz),
    )
    .unwrap();
    let (w_enc, w_cnt) = c_words.encode_words_eos(&prose).unwrap();
    assert_eq!(c_words.decode_words_eos(&w_enc).unwrap(), prose);
    let (w_enc_len, _) = c_words.encode_words(&prose).unwrap();
    assert_eq!(
        c_words.decode_words_exact(&w_enc_len, w_cnt).unwrap(),
        prose
    );
}

#[test]
fn interleaved_binary_and_kway_fuzz_roundtrip_and_non_degradation() {
    use entropy_codec::{InterleaveContextPolicy, InterleavedCodec, InterleavedConfig};

    let corpora: [&[u8]; 4] = [
        b"The quick brown fox jumps over the lazy dog. Natural language prose has strong bigram structure. ",
        br#"{"user":"alice","roles":["admin","editor"],"count":42,"enabled":true,"tags":["a","b","c"]}"#,
        b"ACGTACGTACGTAAAACCCCGGGGTTTTACGTACGTACGTAAAACCCCGGGGTTTT",
        b"fn compute(x: usize) -> usize { if x <= 1 { 1 } else { x * compute(x - 1) } } ",
    ];

    let train = |data: &[u8], strategy: CodeStrategy| -> CompiledCodec {
        let mut t = MarkovTrainer::new(MarkovConfig::bytes(2)).unwrap();
        t.feed_bytes(&data.repeat(8));
        CompiledCodec::compile(
            &t.build().unwrap(),
            CodecConfig::default().with_strategy(strategy),
        )
        .unwrap()
    };

    // 1. Binary Range interleaving beats both individual codecs on alternating prose/JSON
    let r_prose = train(corpora[0], CodeStrategy::Range);
    let r_json = train(corpora[1], CodeStrategy::Range);
    let ic_range = InterleavedCodec::new(
        vec![r_prose.clone(), r_json.clone()],
        InterleavedConfig::default(),
    )
    .unwrap();

    let mut mixed = Vec::new();
    for _ in 0..5 {
        mixed.extend_from_slice(corpora[0]);
        mixed.extend_from_slice(corpora[1]);
    }
    let enc_ic = ic_range.encode_bytes(&mixed).unwrap();
    let dec_ic = ic_range.decode_bytes_exact(&enc_ic, mixed.len()).unwrap();
    assert_eq!(dec_ic, mixed);

    let enc_prose = r_prose.encode_bytes(&mixed).unwrap();
    let enc_json = r_json.encode_bytes(&mixed).unwrap();
    assert!(
        enc_ic.len() < enc_prose.len() && enc_ic.len() < enc_json.len(),
        "range interleaved ({}) should beat prose ({}) and json ({})",
        enc_ic.len(),
        enc_prose.len(),
        enc_json.len()
    );

    // 2. Non-degradation on homogeneous input (single winning segment)
    let homogeneous = corpora[1].repeat(6);
    let trace_homo = ic_range.trace_bytes(&homogeneous).unwrap();
    assert_eq!(trace_homo.segments.len(), 1);
    assert_eq!(trace_homo.segments[0].codec_index, 1);

    // 3. 4-way cyclic fuzz roundtrip across random mixtures (Huffman + Range + streaming hysteresis)
    let h_codecs: Vec<CompiledCodec> = corpora
        .iter()
        .map(|c| train(c, CodeStrategy::CanonicalHuffman))
        .collect();
    let ic4_dp = InterleavedCodec::new(
        h_codecs.clone(),
        InterleavedConfig::default()
            .with_context_policy(InterleaveContextPolicy::Lockstep)
            .with_length_golomb_k(3),
    )
    .unwrap();
    let ic4_stream = InterleavedCodec::new(
        h_codecs,
        InterleavedConfig::default()
            .with_context_policy(InterleaveContextPolicy::ResumeOwn)
            .with_lookahead_window(Some(48)),
    )
    .unwrap();

    // Verify .ecic serialization and CRC-32 corruption detection
    let mut ecic_bytes = ic4_dp.to_bytes();
    let reloaded = InterleavedCodec::from_bytes(&ecic_bytes).unwrap();
    ecic_bytes[10] ^= 0xFF;
    assert!(InterleavedCodec::from_bytes(&ecic_bytes).is_err());

    let mut rng = Rng(0x5EED_CAFE_1234_5678);
    for _ in 0..25 {
        let mut payload = Vec::new();
        let blocks = 1 + rng.range(8);
        for _ in 0..blocks {
            let src = corpora[rng.range(4)];
            let start = rng.range(src.len());
            let len = 1 + rng.range(src.len() - start);
            payload.extend_from_slice(&src[start..start + len]);
        }

        for ic in [&reloaded, &ic4_stream] {
            let enc = ic.encode_bytes(&payload).unwrap();
            assert_eq!(ic.decode_bytes_exact(&enc, payload.len()).unwrap(), payload);

            let enc_eos = ic.encode_bytes_eos(&payload).unwrap();
            assert_eq!(ic.decode_bytes_eos(&enc_eos).unwrap(), payload);
        }
    }
}

#[test]
fn thermo_mixed_binary_and_kway_fuzz_roundtrip_and_non_degradation() {
    use entropy_codec::{AlphabetKind, MixtureCoder, ThermoMixConfig, ThermoMixedCodec};

    let corpora: [&[u8]; 4] = [
        b"The quick brown fox jumps over the lazy dog in natural English prose. ",
        br#"{"id":42,"ok":true,"tags":["alpha","beta","gamma"],"score":99.5} "#,
        b"0123456789abcdef0123456789abcdefdeadbeefcafebabe0011223344556677 ",
        b"ACGTACGTACGTTTTAAACCCGGGACGTACGTACGTTTTAAACCCGGGACGTACGTACGT ",
    ];

    let train = |corpus: &[u8], strategy: CodeStrategy| {
        let mut tr = MarkovTrainer::new(MarkovConfig {
            alphabet: AlphabetKind::Bytes,
            order: 2,
            max_states: 128,
            min_context_count: 1,
            ..MarkovConfig::default()
        })
        .unwrap();
        tr.feed_bytes(&corpus.repeat(10));
        let model = tr.build().unwrap();
        CompiledCodec::compile(
            &model,
            CodecConfig::default()
                .with_strategy(strategy)
                .with_framing(Framing::EosDelimited),
        )
        .unwrap()
    };

    // 1. Binary Range thermodynamic mixture beats both individual codecs on alternating prose/JSON
    let r_prose = train(corpora[0], CodeStrategy::Range);
    let r_json = train(corpora[1], CodeStrategy::Range);
    let mix_range = ThermoMixedCodec::new(
        vec![r_prose.clone(), r_json.clone()],
        ThermoMixConfig::default()
            .with_framing(Framing::EosDelimited)
            .with_temperature(1.0)
            .with_decay(0.96),
    )
    .unwrap();

    let mut alternating = Vec::new();
    for _ in 0..5 {
        alternating.extend_from_slice(corpora[0]);
        alternating.extend_from_slice(corpora[1]);
    }
    let enc_mix = mix_range.encode_bytes_eos(&alternating).unwrap();
    assert_eq!(mix_range.decode_bytes_eos(&enc_mix).unwrap(), alternating);
    let enc_prose = r_prose.encode_bytes_eos(&alternating).unwrap();
    let enc_json = r_json.encode_bytes_eos(&alternating).unwrap();
    assert!(
        enc_mix.len() < enc_prose.len() && enc_mix.len() < enc_json.len(),
        "thermo range mix ({}) should beat prose ({}) and json ({})",
        enc_mix.len(),
        enc_prose.len(),
        enc_json.len()
    );

    // 2. 4-way thermodynamic fuzz roundtrip across Range & Arithmetic coders + .ecmc serialization
    let r4: Vec<CompiledCodec> = corpora
        .iter()
        .map(|c| train(c, CodeStrategy::Range))
        .collect();
    let a4: Vec<CompiledCodec> = corpora
        .iter()
        .map(|c| train(c, CodeStrategy::Arithmetic))
        .collect();

    let mix4_range = ThermoMixedCodec::new(
        r4,
        ThermoMixConfig::default()
            .with_coder(MixtureCoder::Range)
            .with_temperature(0.8)
            .with_decay(0.95),
    )
    .unwrap();
    let mix4_arith = ThermoMixedCodec::new(
        a4,
        ThermoMixConfig::default()
            .with_coder(MixtureCoder::Arithmetic)
            .with_temperature(1.2)
            .with_decay(0.98),
    )
    .unwrap();

    let mut ecmc_bytes = mix4_range.to_bytes();
    let reloaded = ThermoMixedCodec::from_bytes(&ecmc_bytes).unwrap();
    ecmc_bytes[12] ^= 0x55;
    assert!(ThermoMixedCodec::from_bytes(&ecmc_bytes).is_err());

    let mut rng = Rng(0x7E43_0BAD_CAFE_9999);
    for _ in 0..20 {
        let mut payload = Vec::new();
        let blocks = 1 + rng.range(6);
        for _ in 0..blocks {
            let src = corpora[rng.range(4)];
            let start = rng.range(src.len());
            let len = 1 + rng.range(src.len() - start);
            payload.extend_from_slice(&src[start..start + len]);
        }

        for m in [&reloaded, &mix4_arith] {
            let enc = m.encode_bytes(&payload).unwrap();
            assert_eq!(m.decode_bytes_exact(&enc, payload.len()).unwrap(), payload);

            let enc_eos = m.encode_bytes_eos(&payload).unwrap();
            assert_eq!(m.decode_bytes_eos(&enc_eos).unwrap(), payload);
        }
    }
}
