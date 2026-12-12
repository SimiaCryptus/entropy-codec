//! Zero-dependency WebAssembly ABI for `entropy-codec`.
//!
//! Designed to be loaded directly from ES6 via `WebAssembly.instantiateStreaming(fetch('./ecdc.wasm'))`
//! without `wasm-bindgen` or any external runtime glue.

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::slice;
use std::sync::Mutex;

use entropy_codec::{
    decode_index_block, evaluate_codec_bytes, evaluate_codec_symbols, evaluate_codec_words,
    list_archive_entries, pack_archive_entries, parse_archive_header, trace_surprisal,
    trace_word_surprisal, train_successor_codecs_bytes, AlphabetKind, ByteBpeTokenizer,
    CodeStrategy, CodecConfig, CompiledCodec, CostTable, EmMode, EmTrainConfig, Framing,
    HistogramFormat, InterleaveContextPolicy, InterleavedCodec, InterleavedConfig,
    InterleavedOptimizer, Lz77Config, MarkovConfig, MarkovTrainer, MixtureCoder, NeuralActivation,
    NeuralConfig, OptimizedScheme, OptimizerConfig, PcaConfig, PcaPreprocess, ThermoMixConfig,
    ThermoMixedCodec, Tokenizer, WordDictionary, DEFAULT_DECAY, DEFAULT_LENGTH_GOLOMB_K,
    DEFAULT_TEMPERATURE, ECAR_FLAG_EXECUTABLE, ECIC_MAGIC,
};

#[derive(Clone)]
struct CodecEntry {
    codec: CompiledCodec,
    bpe: Option<ByteBpeTokenizer>,
}

struct WasmState {
    next_handle: i32,
    codecs: BTreeMap<i32, CodecEntry>,
    interleaved: BTreeMap<i32, InterleavedCodec>,
    result_buf: Vec<u8>,
    error_buf: Vec<u8>,
    last_symbol_count: usize,
}

impl WasmState {
    const fn new() -> Self {
        Self {
            next_handle: 1,
            codecs: BTreeMap::new(),
            interleaved: BTreeMap::new(),
            result_buf: Vec::new(),
            error_buf: Vec::new(),
            last_symbol_count: 0,
        }
    }
}

fn parse_bpe_merges(text: &str) -> Result<ByteBpeTokenizer, String> {
    let mut merges = Vec::new();
    for (lineno, line) in text.lines().enumerate() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let mut parts = trimmed.split_whitespace();
        let a: u32 = parts
            .next()
            .ok_or_else(|| format!("invalid BPE merge on line {}", lineno + 1))?
            .parse()
            .map_err(|_| format!("invalid token ID on line {}", lineno + 1))?;
        let b: u32 = parts
            .next()
            .ok_or_else(|| format!("invalid BPE merge on line {}", lineno + 1))?
            .parse()
            .map_err(|_| format!("invalid token ID on line {}", lineno + 1))?;
        merges.push((a, b));
    }
    ByteBpeTokenizer::from_merges(&merges).map_err(|e| e.to_string())
}

fn format_bpe_merges(bpe: &ByteBpeTokenizer) -> String {
    let mut out =
        String::from("# entropy-codec ByteBpeTokenizer merges (left right -> 256 + line_idx)\n");
    for &(a, b) in bpe.merges() {
        let _ = writeln!(out, "{} {}", a, b);
    }
    out
}

static STATE: Mutex<WasmState> = Mutex::new(WasmState::new());

fn set_result(bytes: Vec<u8>) -> i32 {
    let mut st = STATE.lock().unwrap();
    let len = bytes.len() as i32;
    st.result_buf = bytes;
    st.error_buf.clear();
    len
}

fn set_error(msg: impl AsRef<str>) -> i32 {
    let mut st = STATE.lock().unwrap();
    st.error_buf = msg.as_ref().as_bytes().to_vec();
    st.result_buf.clear();
    -1
}

/// Allocates a linear-memory buffer for JS to write input bytes into.
#[no_mangle]
pub extern "C" fn ecdc_wasm_alloc(len: usize) -> *mut u8 {
    let mut buf = Vec::<u8>::with_capacity(len);
    let ptr = buf.as_mut_ptr();
    std::mem::forget(buf);
    ptr
}

/// Frees a buffer previously allocated with `ecdc_wasm_alloc`.
#[no_mangle]
pub unsafe extern "C" fn ecdc_wasm_dealloc(ptr: *mut u8, len: usize) {
    if !ptr.is_null() {
        drop(Vec::from_raw_parts(ptr, 0, len));
    }
}

/// Pointer to the latest output buffer (bytes or UTF-8 JSON).
#[no_mangle]
pub extern "C" fn ecdc_wasm_result_ptr() -> *const u8 {
    let st = STATE.lock().unwrap();
    st.result_buf.as_ptr()
}

/// Byte length of the latest output buffer.
#[no_mangle]
pub extern "C" fn ecdc_wasm_result_len() -> usize {
    let st = STATE.lock().unwrap();
    st.result_buf.len()
}

/// Pointer to the latest UTF-8 error message.
#[no_mangle]
pub extern "C" fn ecdc_wasm_error_ptr() -> *const u8 {
    let st = STATE.lock().unwrap();
    st.error_buf.as_ptr()
}

/// Byte length of the latest UTF-8 error message.
#[no_mangle]
pub extern "C" fn ecdc_wasm_error_len() -> usize {
    let st = STATE.lock().unwrap();
    st.error_buf.len()
}

/// Number of symbols encoded in the latest `ecdc_wasm_encode` call.
#[no_mangle]
pub extern "C" fn ecdc_wasm_last_symbol_count() -> usize {
    let st = STATE.lock().unwrap();
    st.last_symbol_count
}

/// Trains a codec from `corpus` and returns a positive handle ID (and JSON inspect info in result_buf).
///
/// - `alphabet_id`: `0` = Bytes, `1` = UTF-8, `2` = LLM Byte-BPE (512 vocab), `3` = Prefix-Free Words (2048 vocab)
/// - `strategy_id`: `0` = CanonicalHuffman, `1` = GilbertMoore, `2` = GarsiaWachs, `3` = Arithmetic, `4` = Range, `5` = Neural, `6` = FuzzyHuffman
/// - `framing_id`: `0` = LengthDeclared, `1` = EosDelimited
#[no_mangle]
pub unsafe extern "C" fn ecdc_wasm_train(
    corpus_ptr: *const u8,
    corpus_len: usize,
    order: u32,
    max_states: u32,
    alphabet_id: u32,
    strategy_id: u32,
    framing_id: u32,
) -> i32 {
    train_with_lz77_impl(
        corpus_ptr,
        corpus_len,
        order,
        max_states,
        alphabet_id,
        strategy_id,
        framing_id,
        None,
    )
}

/// Trains a codec with integrated LZ77 sliding-window compression enabled.
#[no_mangle]
pub unsafe extern "C" fn ecdc_wasm_train_lz77(
    corpus_ptr: *const u8,
    corpus_len: usize,
    order: u32,
    max_states: u32,
    alphabet_id: u32,
    strategy_id: u32,
    framing_id: u32,
    window_size: u32,
    min_match: u32,
    max_match: u32,
    max_chain: u32,
    lazy_match: u32,
) -> i32 {
    let def = Lz77Config::default();
    let cfg = Lz77Config {
        window_size: if window_size == 0 {
            def.window_size
        } else {
            window_size
        },
        min_match: if min_match == 0 {
            def.min_match
        } else {
            min_match as u16
        },
        max_match: if max_match == 0 {
            def.max_match
        } else {
            max_match as u16
        },
        max_chain: if max_chain == 0 {
            def.max_chain
        } else {
            max_chain as u16
        },
        lazy_match: lazy_match != 0,
    };
    train_with_lz77_impl(
        corpus_ptr,
        corpus_len,
        order,
        max_states,
        alphabet_id,
        strategy_id,
        framing_id,
        Some(cfg),
    )
}

#[allow(clippy::too_many_arguments)]
unsafe fn train_with_lz77_impl(
    corpus_ptr: *const u8,
    corpus_len: usize,
    order: u32,
    max_states: u32,
    alphabet_id: u32,
    strategy_id: u32,
    framing_id: u32,
    lz77: Option<Lz77Config>,
) -> i32 {
    let corpus = if corpus_len == 0 {
        &[]
    } else {
        slice::from_raw_parts(corpus_ptr, corpus_len)
    };

    let (alphabet, bpe_opt, words_opt) = match alphabet_id {
        0 => (AlphabetKind::Bytes, None, None),
        1 => (AlphabetKind::Utf8, None, None),
        2 => {
            let sample = &corpus[..corpus.len().min(65_536)];
            let bpe = ByteBpeTokenizer::train(sample, 512);
            (
                AlphabetKind::Tokens {
                    vocab_size: bpe.vocab_size(),
                },
                Some(bpe),
                None,
            )
        }
        3 => {
            let dict = WordDictionary::train(corpus, 2048, 2);
            (
                AlphabetKind::Words {
                    vocab_size: dict.vocab_size(),
                },
                None,
                Some(dict),
            )
        }
        _ => return set_error("invalid alphabet_id"),
    };
    let strategy = match strategy_id {
        0 => CodeStrategy::CanonicalHuffman,
        1 => CodeStrategy::GilbertMoore,
        2 => CodeStrategy::GarsiaWachs,
        3 => CodeStrategy::Arithmetic,
        4 => CodeStrategy::Range,
        5 => CodeStrategy::Neural,
        6 => CodeStrategy::FuzzyHuffman,
        _ => return set_error("invalid strategy_id"),
    };
    let framing = match framing_id {
        0 => Framing::LengthDeclared,
        1 => Framing::EosDelimited,
        _ => return set_error("invalid framing_id"),
    };

    if strategy == CodeStrategy::Neural {
        let mut nn_cfg = NeuralConfig::default();
        if (1..=16).contains(&order) {
            nn_cfg.context_len = order as usize;
        }
        return train_neural_impl(corpus, alphabet, bpe_opt, words_opt, nn_cfg, framing);
    }

    let mcfg = match alphabet {
        AlphabetKind::Words { vocab_size } => {
            let mut cfg = MarkovConfig::words(vocab_size, order as usize);
            cfg.max_states = if order == 0 {
                1
            } else {
                (max_states as usize).max(1)
            };
            cfg.min_context_count = 2;
            cfg
        }
        _ => MarkovConfig {
            alphabet,
            order: order as usize,
            max_states: (max_states as usize).max(1),
            min_context_count: 2,
            ..MarkovConfig::default()
        },
    };
    let mut trainer = match MarkovTrainer::new(mcfg) {
        Ok(t) => t,
        Err(e) => return set_error(e.to_string()),
    };

    match alphabet {
        AlphabetKind::Bytes => trainer.feed_bytes(corpus),
        AlphabetKind::Utf8 => match std::str::from_utf8(corpus) {
            Ok(s) => trainer.feed_str(s),
            Err(_) => return set_error("corpus is not valid UTF-8"),
        },
        AlphabetKind::Tokens { .. } => {
            let bpe = bpe_opt.as_ref().unwrap();
            let syms = bpe.encode_bytes(corpus);
            trainer.feed_symbols(&syms);
        }
        AlphabetKind::Words { .. } => {
            let dict = words_opt.as_ref().unwrap();
            trainer.feed_words(corpus, dict);
        }
    }

    let model = match trainer.build() {
        Ok(m) => m,
        Err(e) => return set_error(e.to_string()),
    };
    let ccfg = CodecConfig {
        strategy,
        framing,
        lz77,
        ..CodecConfig::default()
    };
    let codec = match words_opt {
        Some(dict) => match CompiledCodec::compile_words(&model, dict, ccfg) {
            Ok(c) => c,
            Err(e) => return set_error(e.to_string()),
        },
        None => match CompiledCodec::compile(&model, ccfg) {
            Ok(c) => c,
            Err(e) => return set_error(e.to_string()),
        },
    };

    let entry = CodecEntry {
        codec,
        bpe: bpe_opt,
    };
    let mut st = STATE.lock().unwrap();
    let handle = st.next_handle;
    st.next_handle += 1;
    let json = inspect_json(handle, &entry);
    st.codecs.insert(handle, entry);
    st.result_buf = json.into_bytes();
    st.error_buf.clear();
    handle
}

fn train_neural_impl(
    corpus: &[u8],
    alphabet: AlphabetKind,
    bpe_opt: Option<ByteBpeTokenizer>,
    words_opt: Option<WordDictionary>,
    nn_cfg: NeuralConfig,
    framing: Framing,
) -> i32 {
    let codec = match alphabet {
        AlphabetKind::Bytes => CompiledCodec::train_neural_bytes(corpus, nn_cfg, framing),
        AlphabetKind::Utf8 => match std::str::from_utf8(corpus) {
            Ok(s) => CompiledCodec::train_neural_str(s, nn_cfg, framing),
            Err(_) => return set_error("corpus is not valid UTF-8"),
        },
        AlphabetKind::Tokens { .. } => {
            let bpe = bpe_opt.as_ref().unwrap();
            let syms = bpe.encode_bytes(corpus);
            CompiledCodec::train_neural_symbols(alphabet, &syms, nn_cfg, framing)
        }
        AlphabetKind::Words { .. } => {
            let dict = words_opt.unwrap();
            CompiledCodec::train_neural_words(corpus, dict, nn_cfg, framing)
        }
    };
    let codec = match codec {
        Ok(c) => c,
        Err(e) => return set_error(e.to_string()),
    };
    let entry = CodecEntry {
        codec,
        bpe: bpe_opt,
    };
    let mut st = STATE.lock().unwrap();
    let handle = st.next_handle;
    st.next_handle += 1;
    let json = inspect_json(handle, &entry);
    st.codecs.insert(handle, entry);
    st.result_buf = json.into_bytes();
    st.error_buf.clear();
    handle
}

/// Trains a small 1-3 layer neural network (with 0-1 attention layers) entropy codec from `corpus`
/// and returns a positive handle ID (with JSON inspect info in `result_buf`).
#[no_mangle]
pub unsafe extern "C" fn ecdc_wasm_train_neural(
    corpus_ptr: *const u8,
    corpus_len: usize,
    alphabet_id: u32,
    framing_id: u32,
    num_layers: u32,
    attention_layers: u32,
    num_heads: u32,
    context_len: u32,
    embed_dim: u32,
    hidden_dim: u32,
    activation_id: u32,
    learning_rate: f32,
    epochs: u32,
    batch_size: u32,
    weight_decay: f32,
    seed: u32,
    cdf_bits: u32,
) -> i32 {
    let corpus = if corpus_len == 0 {
        &[]
    } else {
        slice::from_raw_parts(corpus_ptr, corpus_len)
    };
    let (alphabet, bpe_opt, words_opt) = match alphabet_id {
        0 => (AlphabetKind::Bytes, None, None),
        1 => (AlphabetKind::Utf8, None, None),
        2 => {
            let sample = &corpus[..corpus.len().min(65_536)];
            let bpe = ByteBpeTokenizer::train(sample, 512);
            (
                AlphabetKind::Tokens {
                    vocab_size: bpe.vocab_size(),
                },
                Some(bpe),
                None,
            )
        }
        3 => {
            let dict = WordDictionary::train(corpus, 2048, 2);
            (
                AlphabetKind::Words {
                    vocab_size: dict.vocab_size(),
                },
                None,
                Some(dict),
            )
        }
        _ => return set_error("invalid alphabet_id"),
    };
    let framing = match framing_id {
        0 => Framing::LengthDeclared,
        1 => Framing::EosDelimited,
        _ => return set_error("invalid framing_id"),
    };
    let activation = match NeuralActivation::from_id(activation_id as u8) {
        Ok(a) => a,
        Err(e) => return set_error(e.to_string()),
    };
    let nn_cfg = NeuralConfig {
        num_layers: num_layers as usize,
        attention_layers: attention_layers as usize,
        num_heads: num_heads as usize,
        context_len: context_len as usize,
        embed_dim: embed_dim as usize,
        hidden_dim: hidden_dim as usize,
        activation,
        learning_rate,
        epochs: epochs as usize,
        batch_size: batch_size as usize,
        weight_decay,
        seed: seed as u64,
        cdf_bits: cdf_bits as u8,
    };
    train_neural_impl(corpus, alphabet, bpe_opt, words_opt, nn_cfg, framing)
}

/// Loads a serialized `.ecdc` binary codec and returns a positive handle ID.
#[no_mangle]
pub unsafe extern "C" fn ecdc_wasm_load_codec(ptr: *const u8, len: usize) -> i32 {
    ecdc_wasm_load_codec_with_bpe(ptr, len, std::ptr::null(), 0)
}

/// Loads a serialized `.ecdc` binary codec with optional `.bpe.txt` merge rules.
#[no_mangle]
pub unsafe extern "C" fn ecdc_wasm_load_codec_with_bpe(
    ptr: *const u8,
    len: usize,
    bpe_ptr: *const u8,
    bpe_len: usize,
) -> i32 {
    if ptr.is_null() || len == 0 {
        return set_error("empty .ecdc buffer");
    }
    let data = slice::from_raw_parts(ptr, len);
    // Auto-detect serialized `.ecic` interleaved bundle (v1 or v2 with orthogonal LZ77)
    if data.len() >= 4 && &data[0..4] == ECIC_MAGIC {
        let ic = match InterleavedCodec::from_bytes(data) {
            Ok(c) => c,
            Err(e) => return set_error(e.to_string()),
        };
        let mut st = STATE.lock().unwrap();
        let handle = st.next_handle;
        st.next_handle += 1;
        let json = inspect_interleaved_json(handle, &ic);
        st.interleaved.insert(handle, ic);
        st.result_buf = json.into_bytes();
        st.error_buf.clear();
        return handle;
    }
    let codec = match CompiledCodec::from_bytes(data) {
        Ok(c) => c,
        Err(e) => return set_error(e.to_string()),
    };
    let bpe = if !bpe_ptr.is_null() && bpe_len > 0 {
        let bpe_bytes = slice::from_raw_parts(bpe_ptr, bpe_len);
        let text = match std::str::from_utf8(bpe_bytes) {
            Ok(s) => s,
            Err(_) => return set_error("BPE merges file is not valid UTF-8"),
        };
        match parse_bpe_merges(text) {
            Ok(tok) => Some(tok),
            Err(e) => return set_error(e),
        }
    } else {
        None
    };

    let entry = CodecEntry { codec, bpe };
    let mut st = STATE.lock().unwrap();
    let handle = st.next_handle;
    st.next_handle += 1;
    let json = inspect_json(handle, &entry);
    st.codecs.insert(handle, entry);
    st.result_buf = json.into_bytes();
    st.error_buf.clear();
    handle
}

/// Serializes the codec for `handle` into `result_buf` as `.ecdc` or `.ecic` bytes.
#[no_mangle]
pub extern "C" fn ecdc_wasm_save_codec(handle: i32) -> i32 {
    let bytes = {
        let st = STATE.lock().unwrap();
        if let Some(entry) = st.codecs.get(&handle) {
            entry.codec.to_bytes()
        } else if let Some(ic) = st.interleaved.get(&handle) {
            ic.to_bytes()
        } else {
            return set_error("invalid codec handle");
        }
    };
    set_result(bytes)
}

/// Serializes the BPE merges for `handle` into `result_buf` as `.bpe.txt` UTF-8 bytes.
#[no_mangle]
pub extern "C" fn ecdc_wasm_save_bpe(handle: i32) -> i32 {
    let text = {
        let st = STATE.lock().unwrap();
        let Some(entry) = st.codecs.get(&handle) else {
            return set_error("invalid codec handle");
        };
        let Some(bpe) = &entry.bpe else {
            return set_error("codec does not have an attached BPE tokenizer");
        };
        format_bpe_merges(bpe)
    };
    set_result(text.into_bytes())
}

/// Frees a codec handle.
#[no_mangle]
pub extern "C" fn ecdc_wasm_free_codec(handle: i32) {
    let mut st = STATE.lock().unwrap();
    st.codecs.remove(&handle);
    st.interleaved.remove(&handle);
}

/// Writes JSON metadata for `handle` into `result_buf`.
#[no_mangle]
pub extern "C" fn ecdc_wasm_inspect(handle: i32) -> i32 {
    let json = {
        let st = STATE.lock().unwrap();
        if let Some(entry) = st.codecs.get(&handle) {
            inspect_json(handle, entry)
        } else if let Some(ic) = st.interleaved.get(&handle) {
            inspect_interleaved_json(handle, ic)
        } else {
            return set_error("invalid codec handle");
        }
    };
    set_result(json.into_bytes())
}

/// Encodes input bytes (or UTF-8 text / BPE tokens) into `result_buf`.
#[no_mangle]
pub unsafe extern "C" fn ecdc_wasm_encode(
    handle: i32,
    in_ptr: *const u8,
    in_len: usize,
    use_eos: u32,
) -> i32 {
    let input = if in_len == 0 {
        &[]
    } else {
        slice::from_raw_parts(in_ptr, in_len)
    };
    let (encoded, sym_count) = {
        let st = STATE.lock().unwrap();
        if let Some(ic) = st.interleaved.get(&handle) {
            let (res, count) = match (ic.alphabet(), use_eos != 0) {
                (AlphabetKind::Bytes, true) => (ic.encode_bytes_eos(input), input.len()),
                (AlphabetKind::Bytes, false) => (ic.encode_bytes(input), input.len()),
                (AlphabetKind::Utf8, true) => match std::str::from_utf8(input) {
                    Ok(s) => (ic.encode_str_eos(s), s.chars().count()),
                    Err(_) => return set_error("input is not valid UTF-8"),
                },
                (AlphabetKind::Utf8, false) => match std::str::from_utf8(input) {
                    Ok(s) => (ic.encode_str(s), s.chars().count()),
                    Err(_) => return set_error("input is not valid UTF-8"),
                },
                (AlphabetKind::Words { .. }, true) => match ic.encode_words_eos(input) {
                    Ok((b, n)) => (Ok(b), n),
                    Err(e) => (Err(e), 0),
                },
                (AlphabetKind::Words { .. }, false) => match ic.encode_words(input) {
                    Ok((b, n)) => (Ok(b), n),
                    Err(e) => (Err(e), 0),
                },
                _ => return set_error("unsupported interleaved alphabet in WASM encode"),
            };
            match res {
                Ok(b) => (b, count),
                Err(e) => return set_error(e.to_string()),
            }
        } else {
            let Some(entry) = st.codecs.get(&handle) else {
                return set_error("invalid codec handle");
            };
            let codec = &entry.codec;
            let (res, count) = match (codec.alphabet(), use_eos != 0) {
                (AlphabetKind::Bytes, true) => (codec.encode_bytes_eos(input), input.len()),
                (AlphabetKind::Bytes, false) => (codec.encode_bytes(input), input.len()),
                (AlphabetKind::Utf8, true) => match std::str::from_utf8(input) {
                    Ok(s) => (codec.encode_str_eos(s), s.chars().count()),
                    Err(_) => return set_error("input is not valid UTF-8"),
                },
                (AlphabetKind::Utf8, false) => match std::str::from_utf8(input) {
                    Ok(s) => (codec.encode_str(s), s.chars().count()),
                    Err(_) => return set_error("input is not valid UTF-8"),
                },
                (AlphabetKind::Tokens { .. }, eos) => {
                    let Some(bpe) = &entry.bpe else {
                        return set_error("BPE codec requires an attached .bpe.txt tokenizer");
                    };
                    let syms = bpe.encode_bytes(input);
                    let n = syms.len();
                    let r = if eos {
                        codec.encode_symbols_eos(&syms)
                    } else {
                        codec.encode_symbols(&syms)
                    };
                    (r, n)
                }
                (AlphabetKind::Words { .. }, true) => match codec.encode_words_eos(input) {
                    Ok((b, n)) => (Ok(b), n),
                    Err(e) => (Err(e), 0),
                },
                (AlphabetKind::Words { .. }, false) => match codec.encode_words(input) {
                    Ok((b, n)) => (Ok(b), n),
                    Err(e) => (Err(e), 0),
                },
            };
            match res {
                Ok(b) => (b, count),
                Err(e) => return set_error(e.to_string()),
            }
        }
    };
    {
        let mut st = STATE.lock().unwrap();
        st.last_symbol_count = sym_count;
    }
    set_result(encoded)
}

/// Encodes input tokens and writes the bit-length histogram in JSON (`0`), TXT (`1`), or SVG (`2`) into `result_buf`.
#[no_mangle]
pub unsafe extern "C" fn ecdc_wasm_encode_histogram(
    handle: i32,
    in_ptr: *const u8,
    in_len: usize,
    format_id: u32,
) -> i32 {
    let input = if in_len == 0 {
        &[]
    } else {
        slice::from_raw_parts(in_ptr, in_len)
    };
    let fmt = match format_id {
        0 => HistogramFormat::Json,
        1 => HistogramFormat::Txt,
        2 => HistogramFormat::Svg,
        _ => return set_error("invalid format_id (expected 0=json, 1=txt, 2=svg)"),
    };
    let rendered = {
        let st = STATE.lock().unwrap();
        let Some(entry) = st.codecs.get(&handle) else {
            return set_error("invalid codec handle");
        };
        let codec = &entry.codec;
        let hist = match codec.alphabet() {
            AlphabetKind::Bytes => codec.encode_bytes_histogram(input),
            AlphabetKind::Utf8 => match std::str::from_utf8(input) {
                Ok(s) => codec.encode_str_histogram(s),
                Err(_) => return set_error("input is not valid UTF-8"),
            },
            AlphabetKind::Tokens { .. } => {
                let Some(bpe) = &entry.bpe else {
                    return set_error("BPE codec requires an attached .bpe.txt tokenizer");
                };
                let syms = bpe.encode_bytes(input);
                codec.encode_symbols_histogram(&syms)
            }
            AlphabetKind::Words { .. } => codec.encode_words_histogram(input),
        };
        match hist {
            Ok(h) => h.render(fmt),
            Err(e) => return set_error(e.to_string()),
        }
    };
    set_result(rendered.into_bytes())
}

/// Decodes input bytes into `result_buf`.
#[no_mangle]
pub unsafe extern "C" fn ecdc_wasm_decode(
    handle: i32,
    in_ptr: *const u8,
    in_len: usize,
    expected_len: usize,
    use_eos: u32,
) -> i32 {
    let input = if in_len == 0 {
        &[]
    } else {
        slice::from_raw_parts(in_ptr, in_len)
    };
    let decoded = {
        let st = STATE.lock().unwrap();
        if let Some(ic) = st.interleaved.get(&handle) {
            let res = match (ic.alphabet(), use_eos != 0) {
                (AlphabetKind::Bytes, true) => ic.decode_bytes_eos(input),
                (AlphabetKind::Bytes, false) => ic.decode_bytes_exact(input, expected_len),
                (AlphabetKind::Utf8, true) => ic.decode_str_eos(input).map(|s| s.into_bytes()),
                (AlphabetKind::Utf8, false) => ic
                    .decode_str_exact(input, expected_len)
                    .map(|s| s.into_bytes()),
                (AlphabetKind::Words { .. }, true) => ic.decode_words_eos(input),
                (AlphabetKind::Words { .. }, false) => ic.decode_words_exact(input, expected_len),
                _ => return set_error("unsupported interleaved alphabet in WASM decode"),
            };
            match res {
                Ok(b) => b,
                Err(e) => return set_error(e.to_string()),
            }
        } else {
            let Some(entry) = st.codecs.get(&handle) else {
                return set_error("invalid codec handle");
            };
            let codec = &entry.codec;
            let res = match (codec.alphabet(), use_eos != 0) {
                (AlphabetKind::Bytes, true) => codec.decode_bytes_eos(input),
                (AlphabetKind::Bytes, false) => codec.decode_bytes_exact(input, expected_len),
                (AlphabetKind::Utf8, true) => codec.decode_str_eos(input).map(|s| s.into_bytes()),
                (AlphabetKind::Utf8, false) => codec
                    .decode_str_exact(input, expected_len)
                    .map(|s| s.into_bytes()),
                (AlphabetKind::Tokens { .. }, eos) => {
                    let Some(bpe) = &entry.bpe else {
                        return set_error("BPE codec requires an attached .bpe.txt tokenizer");
                    };
                    let syms_res = if eos {
                        codec.decode_symbols_eos(input)
                    } else {
                        codec.decode_symbols_exact(input, expected_len)
                    };
                    syms_res.and_then(|syms| bpe.decode_bytes(&syms))
                }
                (AlphabetKind::Words { .. }, true) => codec.decode_words_eos(input),
                (AlphabetKind::Words { .. }, false) => {
                    codec.decode_words_exact(input, expected_len)
                }
            };
            match res {
                Ok(b) => b,
                Err(e) => return set_error(e.to_string()),
            }
        }
    };
    set_result(decoded)
}

/// Evaluates entropy metrics + per-symbol surprisal trace, returning JSON in `result_buf`.
#[no_mangle]
pub unsafe extern "C" fn ecdc_wasm_analyze(handle: i32, in_ptr: *const u8, in_len: usize) -> i32 {
    let input = if in_len == 0 {
        &[]
    } else {
        slice::from_raw_parts(in_ptr, in_len)
    };
    let json = {
        let st = STATE.lock().unwrap();
        let Some(entry) = st.codecs.get(&handle) else {
            return set_error("invalid codec handle");
        };
        match analyze_json(entry, input) {
            Ok(j) => j,
            Err(e) => return set_error(e),
        }
    };
    set_result(json.into_bytes())
}

/// Evaluates binary cyclic interleaving of two loaded codecs (`handle_a`, `handle_b`) on `input`,
/// returning JSON with `encoded_bytes`, `switches`, `codec_symbol_counts`, `single_codec_bits`,
/// and segment attribution.
#[no_mangle]
pub unsafe extern "C" fn ecdc_wasm_interleave_trace(
    handle_a: i32,
    handle_b: i32,
    in_ptr: *const u8,
    in_len: usize,
    use_eos: u32,
    context_policy: u32,
    golomb_k: u32,
) -> i32 {
    let input = if in_len == 0 {
        &[]
    } else {
        slice::from_raw_parts(in_ptr, in_len)
    };
    let (entry_a, entry_b) = {
        let st = STATE.lock().unwrap();
        let Some(a) = st.codecs.get(&handle_a).cloned() else {
            return set_error("invalid first codec handle");
        };
        let Some(b) = st.codecs.get(&handle_b).cloned() else {
            return set_error("invalid second codec handle");
        };
        (a, b)
    };

    let framing = if use_eos != 0 {
        Framing::EosDelimited
    } else {
        Framing::LengthDeclared
    };
    let policy = match context_policy {
        1 => InterleaveContextPolicy::ResumeOwn,
        2 => InterleaveContextPolicy::ResetPerSegment,
        _ => InterleaveContextPolicy::Lockstep,
    };
    let k = if golomb_k <= 16 {
        golomb_k as u8
    } else {
        DEFAULT_LENGTH_GOLOMB_K
    };

    let cfg = InterleavedConfig::default()
        .with_framing(framing)
        .with_context_policy(policy)
        .with_length_golomb_k(k);

    let ic = match InterleavedCodec::new(vec![entry_a.codec, entry_b.codec], cfg) {
        Ok(c) => c,
        Err(e) => return set_error(e.to_string()),
    };

    let trace = match ic.alphabet() {
        AlphabetKind::Bytes => ic.trace_bytes(input),
        AlphabetKind::Utf8 => match std::str::from_utf8(input) {
            Ok(s) => ic.trace_str(s),
            Err(_) => return set_error("input is not valid UTF-8"),
        },
        AlphabetKind::Tokens { .. } => {
            let Some(bpe) = entry_a.bpe.as_ref().or(entry_b.bpe.as_ref()) else {
                return set_error("Tokens alphabet requires a loaded BPE tokenizer");
            };
            let syms = bpe.encode_bytes(input);
            ic.trace_symbols(&syms)
        }
        AlphabetKind::Words { .. } => ic.trace_words(input),
    };

    let trace = match trace {
        Ok(t) => t,
        Err(e) => return set_error(e.to_string()),
    };

    let mut json = String::with_capacity(256 + trace.segments.len().min(512) * 64);
    let _ = write!(
        json,
        "{{\"total_symbols\":{},\"encoded_bytes\":{},\"switches\":{},\"codec_symbol_counts\":[{},{}],\"single_codec_bits\":[{:.2},{:.2}],\"segments\":[",
        trace.total_symbols,
        trace.encoded_bytes,
        trace.switches,
        trace.codec_symbol_counts.first().copied().unwrap_or(0),
        trace.codec_symbol_counts.get(1).copied().unwrap_or(0),
        trace.single_codec_bits.first().copied().unwrap_or(0.0),
        trace.single_codec_bits.get(1).copied().unwrap_or(0.0),
    );
    let max_segs = trace.segments.len().min(512);
    for (idx, seg) in trace.segments.iter().take(max_segs).enumerate() {
        if idx > 0 {
            json.push(',');
        }
        let _ = write!(
            json,
            "{{\"codec\":{},\"start\":{},\"len\":{},\"payload_bits\":{:.2},\"overhead_bits\":{}}}",
            seg.codec_index, seg.symbol_start, seg.symbol_len, seg.payload_bits, seg.overhead_bits
        );
    }
    json.push_str("]}");
    set_result(json.into_bytes())
}

/// Evaluates thermodynamic predictive model mixing of two compatible arithmetic/range codecs
/// (`handle_a`, `handle_b`) on `input`, returning JSON with `total_symbols`, `encoded_bytes`,
/// `mixed_bits`, `single_codec_bits`, `mean_weights`, `final_weights`, `mean_weight_entropy`,
/// `temperature`, and `decay`.
#[no_mangle]
pub unsafe extern "C" fn ecdc_wasm_thermo_mix_trace(
    handle_a: i32,
    handle_b: i32,
    in_ptr: *const u8,
    in_len: usize,
    use_eos: u32,
    coder: u32,
    temperature: f64,
    decay: f64,
) -> i32 {
    let input = if in_len == 0 {
        &[]
    } else {
        slice::from_raw_parts(in_ptr, in_len)
    };
    let (entry_a, entry_b) = {
        let st = STATE.lock().unwrap();
        let Some(a) = st.codecs.get(&handle_a).cloned() else {
            return set_error("invalid first codec handle");
        };
        let Some(b) = st.codecs.get(&handle_b).cloned() else {
            return set_error("invalid second codec handle");
        };
        (a, b)
    };

    let framing = if use_eos != 0 {
        Framing::EosDelimited
    } else {
        Framing::LengthDeclared
    };
    let mix_coder = match coder {
        1 => MixtureCoder::Range,
        2 => MixtureCoder::Arithmetic,
        _ => MixtureCoder::Auto,
    };
    let temp = if temperature.is_finite() && temperature > 0.0 {
        temperature
    } else {
        DEFAULT_TEMPERATURE
    };
    let dec = if decay.is_finite() && decay > 0.0 && decay <= 1.0 {
        decay
    } else {
        DEFAULT_DECAY
    };

    let cfg = ThermoMixConfig::default()
        .with_framing(framing)
        .with_coder(mix_coder)
        .with_temperature(temp)
        .with_decay(dec);

    let mc = match ThermoMixedCodec::new(vec![entry_a.codec, entry_b.codec], cfg) {
        Ok(c) => c,
        Err(e) => return set_error(e.to_string()),
    };

    let trace = match mc.alphabet() {
        AlphabetKind::Bytes => mc.trace_bytes(input),
        AlphabetKind::Utf8 => match std::str::from_utf8(input) {
            Ok(s) => mc.trace_str(s),
            Err(_) => return set_error("input is not valid UTF-8"),
        },
        AlphabetKind::Tokens { .. } => {
            let Some(bpe) = entry_a.bpe.as_ref().or(entry_b.bpe.as_ref()) else {
                return set_error("Tokens alphabet requires a loaded BPE tokenizer");
            };
            let syms = bpe.encode_bytes(input);
            mc.trace_symbols(&syms)
        }
        AlphabetKind::Words { .. } => mc.trace_words(input),
    };

    let trace = match trace {
        Ok(t) => t,
        Err(e) => return set_error(e.to_string()),
    };

    let mut json = String::with_capacity(256);
    let _ = write!(
        json,
        "{{\"total_symbols\":{},\"encoded_bytes\":{},\"mixed_bits\":{:.2},\"single_codec_bits\":[{:.2},{:.2}],\"mean_weights\":[{:.6},{:.6}],\"final_weights\":[{:.6},{:.6}],\"mean_weight_entropy\":{:.6},\"temperature\":{:.4},\"decay\":{:.4}}}",
        trace.total_symbols,
        trace.encoded_bytes,
        trace.mixed_bits,
        trace.single_codec_bits.first().copied().unwrap_or(0.0),
        trace.single_codec_bits.get(1).copied().unwrap_or(0.0),
        trace.mean_weights.first().copied().unwrap_or(0.0),
        trace.mean_weights.get(1).copied().unwrap_or(0.0),
        trace.final_weights.first().copied().unwrap_or(0.0),
        trace.final_weights.get(1).copied().unwrap_or(0.0),
        trace.mean_weight_entropy,
        trace.temperature,
        trace.decay,
    );
    set_result(json.into_bytes())
}

/// Encodes newline-separated keys and checks whether lexicographical order is preserved.
#[no_mangle]
pub unsafe extern "C" fn ecdc_wasm_sort_check(
    handle: i32,
    in_ptr: *const u8,
    in_len: usize,
) -> i32 {
    let input = if in_len == 0 {
        &[]
    } else {
        slice::from_raw_parts(in_ptr, in_len)
    };
    let text = match std::str::from_utf8(input) {
        Ok(s) => s,
        Err(_) => return set_error("keys must be valid UTF-8"),
    };
    let json = {
        let st = STATE.lock().unwrap();
        let Some(entry) = st.codecs.get(&handle) else {
            return set_error("invalid codec handle");
        };
        match sort_check_json(entry, text) {
            Ok(j) => j,
            Err(e) => return set_error(e),
        }
    };
    set_result(json.into_bytes())
}

fn inspect_json(handle: i32, entry: &CodecEntry) -> String {
    let codec = &entry.codec;
    let alpha = match codec.alphabet() {
        AlphabetKind::Bytes => "bytes",
        AlphabetKind::Utf8 => "utf8",
        AlphabetKind::Tokens { .. } => "tokens",
        AlphabetKind::Words { .. } => "words",
    };
    let strat = match codec.strategy() {
        CodeStrategy::CanonicalHuffman => "huffman",
        CodeStrategy::FuzzyHuffman => "fuzzy_huffman",
        CodeStrategy::GilbertMoore => "gilbert_moore",
        CodeStrategy::GarsiaWachs => "garsia_wachs",
        CodeStrategy::Arithmetic => "arithmetic",
        CodeStrategy::Range => "range",
        CodeStrategy::Neural => "neural",
    };
    let framing = match codec.framing() {
        Framing::LengthDeclared => "length_declared",
        Framing::EosDelimited => "eos_delimited",
    };
    let serialized_len = codec.to_bytes().len();
    let bpe_vocab = match (&entry.bpe, codec.alphabet()) {
        (Some(b), _) => b.vocab_size().to_string(),
        (None, AlphabetKind::Tokens { vocab_size }) => vocab_size.to_string(),
        _ => "null".to_string(),
    };
    let word_vocab = match codec.alphabet() {
        AlphabetKind::Words { vocab_size } => vocab_size.to_string(),
        _ => "null".to_string(),
    };
    let neural_json = if let Some(nn) = codec.neural_model() {
        let c = nn.config();
        format!(
            "{{\"num_layers\":{},\"attention_layers\":{},\"num_heads\":{},\"context_len\":{},\"embed_dim\":{},\"hidden_dim\":{},\"activation\":\"{}\",\"learning_rate\":{},\"epochs\":{},\"batch_size\":{},\"weight_decay\":{},\"seed\":{},\"param_count\":{},\"final_train_loss\":{:.4}}}",
            c.num_layers,
            c.attention_layers,
            c.num_heads,
            c.context_len,
            c.embed_dim,
            c.hidden_dim,
            c.activation.as_str(),
            c.learning_rate,
            c.epochs,
            c.batch_size,
            c.weight_decay,
            c.seed,
            nn.param_count(),
            nn.final_train_loss_bits()
        )
    } else {
        "null".to_string()
    };
    let lz77_json = if let Some(lz) = codec.lz77() {
        format!(
            "{{\"window_size\":{},\"min_match\":{},\"max_match\":{},\"max_chain\":{},\"lazy_match\":{}}}",
            lz.window_size, lz.min_match, lz.max_match, lz.max_chain, lz.lazy_match
        )
    } else {
        "null".to_string()
    };
    format!(
        "{{\"handle\":{},\"alphabet\":\"{}\",\"order\":{},\"strategy\":\"{}\",\"sort_preserving\":{},\"framing\":\"{}\",\"num_states\":{},\"max_code_len\":{},\"memory_bytes\":{},\"serialized_bytes\":{},\"bpe_vocab\":{},\"word_vocab\":{},\"has_bpe\":{},\"neural\":{},\"lz77\":{}}}",
        handle,
        alpha,
        codec.order(),
        strat,
        codec.is_sort_preserving(),
        framing,
        codec.num_states(),
        codec.max_code_len(),
        codec.memory_footprint_bytes(),
        serialized_len,
        bpe_vocab,
        word_vocab,
        entry.bpe.is_some(),
        neural_json,
        lz77_json
    )
}

fn analyze_json(entry: &CodecEntry, input: &[u8]) -> Result<String, String> {
    let codec = &entry.codec;
    if matches!(codec.alphabet(), AlphabetKind::Words { .. }) {
        let metrics = evaluate_codec_words(codec, input).map_err(|e| e.to_string())?;
        let trace = trace_word_surprisal(codec, input).map_err(|e| e.to_string())?;
        let mut out = String::with_capacity(256 + trace.entries.len().min(2048) * 48);
        let _ = write!(
            out,
            "{{\"symbol_count\":{},\"total_bits\":{},\"bits_per_symbol\":{:.6},\"empirical_h0\":{:.6},\"empirical_h_order\":{:.6},\"redundancy_bits\":{:.6},\"compression_ratio\":{:.6},\"mean_bits\":{:.6},\"max_bits\":{:.3},\"surprisal\":[",
            metrics.symbol_count,
            metrics.total_bits,
            metrics.bits_per_symbol,
            metrics.empirical_h0,
            metrics.empirical_h_order,
            metrics.redundancy_bits,
            metrics.compression_ratio,
            trace.mean_bits,
            trace.max_surprisal_bits
        );
        let is_arith = codec.strategy().is_arithmetic();
        for (i, e) in trace.entries.iter().take(2048).enumerate() {
            if i > 0 {
                out.push(',');
            }
            let lossy = String::from_utf8_lossy(&e.word);
            let sym_id = e.dict_id.unwrap_or(u32::MAX);
            if is_arith {
                let _ = write!(
                    out,
                    "{{\"i\":{},\"s\":{},\"st\":{},\"b\":{:.3},\"t\":\"{}\",\"oov\":{}}}",
                    e.index,
                    sym_id,
                    e.state,
                    e.surprisal_bits,
                    escape_json(&lossy),
                    e.dict_id.is_none()
                );
            } else {
                let _ = write!(
                    out,
                    "{{\"i\":{},\"s\":{},\"st\":{},\"b\":{},\"t\":\"{}\",\"oov\":{}}}",
                    e.index,
                    sym_id,
                    e.state,
                    e.code_bits,
                    escape_json(&lossy),
                    e.dict_id.is_none()
                );
            }
        }
        out.push_str("]}");
        return Ok(out);
    }
    let (metrics, syms) = match codec.alphabet() {
        AlphabetKind::Bytes => {
            let m = evaluate_codec_bytes(codec, input).map_err(|e| e.to_string())?;
            let syms: Vec<u32> = input.iter().map(|&b| b as u32).collect();
            (m, syms)
        }
        AlphabetKind::Utf8 => {
            let s = std::str::from_utf8(input).map_err(|_| "input is not valid UTF-8")?;
            let syms: Vec<u32> = s.chars().map(|c| c as u32).collect();
            let m = evaluate_codec_symbols(codec, &syms, s.len()).map_err(|e| e.to_string())?;
            (m, syms)
        }
        AlphabetKind::Tokens { .. } => {
            let bpe = entry
                .bpe
                .as_ref()
                .ok_or_else(|| "BPE codec requires an attached .bpe.txt tokenizer".to_string())?;
            let syms = bpe.encode_bytes(input);
            let m = evaluate_codec_symbols(codec, &syms, input.len()).map_err(|e| e.to_string())?;
            (m, syms)
        }
        AlphabetKind::Words { .. } => unreachable!(),
    };
    let trace = trace_surprisal(codec, &syms).map_err(|e| e.to_string())?;

    let mut out = String::with_capacity(256 + trace.entries.len().min(2048) * 32);
    let _ = write!(
        out,
        "{{\"symbol_count\":{},\"total_bits\":{},\"bits_per_symbol\":{:.6},\"empirical_h0\":{:.6},\"empirical_h_order\":{:.6},\"redundancy_bits\":{:.6},\"compression_ratio\":{:.6},\"mean_bits\":{:.6},\"max_bits\":{:.3},\"surprisal\":[",
        metrics.symbol_count,
        metrics.total_bits,
        metrics.bits_per_symbol,
        metrics.empirical_h0,
        metrics.empirical_h_order,
        metrics.redundancy_bits,
        metrics.compression_ratio,
        trace.mean_bits,
        trace.max_surprisal_bits
    );
    // Cap returned trace entries to 2048 so UI stays snappy on huge inputs
    let is_arith = codec.strategy().is_arithmetic();
    for (i, e) in trace.entries.iter().take(2048).enumerate() {
        if i > 0 {
            out.push(',');
        }
        let tok_field = if let Some(bpe) = &entry.bpe {
            let raw = bpe.decode_bytes(&[e.symbol]).unwrap_or_default();
            let lossy = String::from_utf8_lossy(&raw);
            format!(",\"t\":\"{}\"", escape_json(&lossy))
        } else {
            String::new()
        };
        if is_arith {
            let _ = write!(
                out,
                "{{\"i\":{},\"s\":{},\"st\":{},\"b\":{:.3}{}}}",
                e.index, e.symbol, e.state, e.surprisal_bits, tok_field
            );
        } else {
            let _ = write!(
                out,
                "{{\"i\":{},\"s\":{},\"st\":{},\"b\":{}{}}}",
                e.index, e.symbol, e.state, e.code_bits, tok_field
            );
        }
    }
    out.push_str("]}");
    Ok(out)
}

fn sort_check_json(entry: &CodecEntry, text: &str) -> Result<String, String> {
    let codec = &entry.codec;
    let keys: Vec<&str> = text.lines().collect();
    let use_eos = codec.framing() == Framing::EosDelimited;

    let mut encoded: Vec<Vec<u8>> = Vec::with_capacity(keys.len());
    for &k in &keys {
        let enc = match (codec.alphabet(), use_eos) {
            (AlphabetKind::Bytes, true) => codec.encode_bytes_eos(k.as_bytes()),
            (AlphabetKind::Bytes, false) => codec.encode_bytes(k.as_bytes()),
            (AlphabetKind::Utf8, true) => codec.encode_str_eos(k),
            (AlphabetKind::Utf8, false) => codec.encode_str(k),
            (AlphabetKind::Tokens { .. }, eos) => {
                let bpe = entry.bpe.as_ref().ok_or_else(|| {
                    "BPE codec requires an attached .bpe.txt tokenizer".to_string()
                })?;
                let syms = bpe.encode_bytes(k.as_bytes());
                if eos {
                    codec.encode_symbols_eos(&syms)
                } else {
                    codec.encode_symbols(&syms)
                }
            }
            (AlphabetKind::Words { .. }, true) => {
                codec.encode_words_eos(k.as_bytes()).map(|(b, _)| b)
            }
            (AlphabetKind::Words { .. }, false) => codec.encode_words(k.as_bytes()).map(|(b, _)| b),
        }
        .map_err(|e| e.to_string())?;
        encoded.push(enc);
    }

    let mut preserved = true;
    for i in 0..keys.len() {
        for j in (i + 1)..keys.len() {
            if keys[i].cmp(keys[j]) != encoded[i].cmp(&encoded[j]) {
                preserved = false;
                break;
            }
        }
    }

    let mut orig_order: Vec<usize> = (0..keys.len()).collect();
    orig_order.sort_by(|&a, &b| keys[a].cmp(keys[b]));
    let mut orig_rank = vec![0usize; keys.len()];
    for (rank, &idx) in orig_order.iter().enumerate() {
        orig_rank[idx] = rank;
    }

    let mut enc_order: Vec<usize> = (0..keys.len()).collect();
    enc_order.sort_by(|&a, &b| encoded[a].cmp(&encoded[b]));
    let mut enc_rank = vec![0usize; keys.len()];
    for (rank, &idx) in enc_order.iter().enumerate() {
        enc_rank[idx] = rank;
    }

    let mut out = String::with_capacity(256 + keys.len() * 64);
    let _ = write!(
        out,
        "{{\"preserved\":{},\"sort_preserving_strategy\":{},\"eos_framing\":{},\"items\":[",
        preserved,
        codec.is_sort_preserving(),
        use_eos
    );
    for i in 0..keys.len() {
        if i > 0 {
            out.push(',');
        }
        let hex = to_hex(&encoded[i]);
        let s64 = entropy_codec::encode_sorted_base64(&encoded[i]);
        let _ = write!(
            out,
            "{{\"key\":\"{}\",\"hex\":\"{}\",\"sorted_base64\":\"{}\",\"bytes\":{},\"orig_rank\":{},\"enc_rank\":{}}}",
            escape_json(keys[i]),
            hex,
            s64,
            encoded[i].len(),
            orig_rank[i],
            enc_rank[i]
        );
    }
    out.push_str("]}");
    Ok(out)
}

/// Generates synthetic output by decoding a random bitstream through codec `handle`.
///
/// If `random_len > 0`, decodes the caller-supplied random bytes at `random_ptr..random_ptr+random_len`;
/// otherwise feeds a deterministic SplitMix64 bitstream seeded by `(seed_hi << 32) | seed_lo`.
#[no_mangle]
pub unsafe extern "C" fn ecdc_wasm_generate(
    handle: i32,
    random_ptr: *const u8,
    random_len: usize,
    symbols: u32,
    seed_lo: u32,
    seed_hi: u32,
    stop_on_eos: u32,
) -> i32 {
    let entry = {
        let st = STATE.lock().unwrap();
        match st.codecs.get(&handle) {
            Some(c) => c.clone(),
            None => return set_error("unknown codec handle"),
        }
    };
    let codec = &entry.codec;

    let count = (symbols as usize).clamp(1, 8192);
    let seed = ((seed_hi as u64) << 32) | (seed_lo as u64);
    let stop = stop_on_eos != 0;

    let gen = if random_len > 0 && !random_ptr.is_null() {
        let rand_bytes = slice::from_raw_parts(random_ptr, random_len);
        match codec.generate_symbols_from_bytes(rand_bytes, count, stop) {
            Ok(g) => g,
            Err(e) => return set_error(e.to_string()),
        }
    } else {
        match codec.generate_symbols(count, seed, stop) {
            Ok(g) => g,
            Err(e) => return set_error(e.to_string()),
        }
    };

    let out_bytes: Vec<u8> = match codec.alphabet() {
        AlphabetKind::Bytes => gen.symbols.iter().map(|&s| s as u8).collect(),
        AlphabetKind::Utf8 => {
            let mut s = String::with_capacity(gen.symbols.len());
            for &cp in &gen.symbols {
                if let Some(ch) = char::from_u32(cp) {
                    s.push(ch);
                }
            }
            s.into_bytes()
        }
        AlphabetKind::Tokens { .. } => {
            if let Some(bpe) = &entry.bpe {
                match bpe.decode_bytes(&gen.symbols) {
                    Ok(b) => b,
                    Err(e) => return set_error(e.to_string()),
                }
            } else {
                match codec.alphabet() {
                    AlphabetKind::Tokens { vocab_size } if vocab_size <= 256 => {
                        gen.symbols.iter().map(|&s| s as u8).collect()
                    }
                    _ => {
                        return set_error(
                            "BPE codec requires an attached .bpe.txt tokenizer for generative text output",
                        );
                    }
                }
            }
        }
        AlphabetKind::Words { .. } => {
            let Some(dict) = codec.word_dict() else {
                return set_error("words codec missing embedded dictionary");
            };
            let mut out = Vec::with_capacity(gen.symbols.len() * 5);
            for &sym in &gen.symbols {
                if let Some(w) = dict.word_bytes(sym) {
                    out.extend_from_slice(w);
                }
            }
            out
        }
    };

    let text = String::from_utf8_lossy(&out_bytes);
    let hex_bits = to_hex(&gen.random_bytes);
    let json = format!(
        "{{\"text\":\"{}\",\"hex_bits\":\"{}\",\"symbols\":{},\"bytes\":{},\"bits_consumed\":{},\"seed\":{},\"hit_eos\":{}}}",
        escape_json(&text),
        hex_bits,
        gen.symbols.len(),
        out_bytes.len(),
        gen.bits_consumed,
        seed,
        gen.hit_eos
    );
    set_result(json.into_bytes())
}

fn to_hex(bytes: &[u8]) -> String {
    let mut s = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        let _ = write!(s, "{:02x}", b);
    }
    s
}

fn escape_json(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out
}

/// Parses an `.ecar` header buffer, registers its embedded filename codec in the WASM codec
/// registry, and returns JSON `{codec_handle, records_offset, version, flags, name_codec_len}`.
#[no_mangle]
pub unsafe extern "C" fn ecdc_wasm_ecar_parse_header(ptr: *const u8, len: usize) -> i32 {
    let bytes = if len == 0 || ptr.is_null() {
        &[]
    } else {
        slice::from_raw_parts(ptr, len)
    };
    let (hdr, records_offset) = match parse_archive_header(bytes) {
        Ok(v) => v,
        Err(e) => return set_error(e.to_string()),
    };
    let handle = {
        let mut st = STATE.lock().unwrap();
        let h = st.next_handle;
        st.next_handle += 1;
        st.codecs.insert(
            h,
            CodecEntry {
                codec: hdr.name_codec,
                bpe: None,
            },
        );
        h
    };
    let json = format!(
        "{{\"codec_handle\":{},\"records_offset\":{},\"version\":{},\"flags\":{},\"name_codec_len\":{}}}",
        handle, records_offset, hdr.version, hdr.flags, hdr.name_codec_len
    );
    set_result(json.into_bytes())
}

/// Decodes a single EOS-delimited encoded filename using a filename codec handle from
/// `ecdc_wasm_ecar_parse_header`. Writes UTF-8 filename bytes into the result buffer.
#[no_mangle]
pub unsafe extern "C" fn ecdc_wasm_ecar_decode_name(
    codec_handle: i32,
    ptr: *const u8,
    len: usize,
) -> i32 {
    let enc = if len == 0 || ptr.is_null() {
        &[]
    } else {
        slice::from_raw_parts(ptr, len)
    };
    let codec = {
        let st = STATE.lock().unwrap();
        match st.codecs.get(&codec_handle) {
            Some(entry) => entry.codec.clone(),
            None => return set_error("Invalid ECAR filename codec handle"),
        }
    };
    match codec.decode_bytes_eos(enc) {
        Ok(raw) => set_result(raw),
        Err(e) => set_error(e.to_string()),
    }
}

/// Decodes a single 1024-byte ECAR v2 filename index block using a filename codec handle from
/// `ecdc_wasm_ecar_parse_header`. Returns JSON:
/// `{"next_block_offset":u64,"entry_count":usize,"payload_len":usize,"entries":[{"name":"...","exec":bool},...]}`.
#[no_mangle]
pub unsafe extern "C" fn ecdc_wasm_ecar_decode_index_block(
    codec_handle: i32,
    ptr: *const u8,
    len: usize,
) -> i32 {
    let block = if len == 0 || ptr.is_null() {
        &[]
    } else {
        slice::from_raw_parts(ptr, len)
    };
    let codec = {
        let st = STATE.lock().unwrap();
        match st.codecs.get(&codec_handle) {
            Some(entry) => entry.codec.clone(),
            None => return set_error("Invalid ECAR filename codec handle"),
        }
    };
    let parsed = match decode_index_block(&codec, block) {
        Ok(p) => p,
        Err(e) => return set_error(e.to_string()),
    };
    let mut json = String::with_capacity(96 + parsed.entries.len() * 48);
    let _ = write!(
        json,
        "{{\"next_block_offset\":{},\"entry_count\":{},\"payload_len\":{},\"entries\":[",
        parsed.next_block_offset, parsed.entry_count, parsed.payload_len
    );
    for (i, e) in parsed.entries.iter().enumerate() {
        if i > 0 {
            json.push(',');
        }
        let _ = write!(
            json,
            "{{\"name\":\"{}\",\"exec\":{}}}",
            escape_json(&e.name),
            e.is_executable()
        );
    }
    json.push_str("]}");
    set_result(json.into_bytes())
}

/// Packs a binary batch of entries into a complete `.ecar` archive.
///
/// Input wire layout:
///   u32 LE count
///   repeated `count` times:
///     u32 LE name_len | [u8; name_len] UTF-8 name | u8 flags | u32 LE data_len | [u8; data_len]
///
/// `strategy_id`: 0 = CanonicalHuffman, 1 = GilbertMoore, 2 = GarsiaWachs, 3 = Arithmetic, 4 = Range.
#[no_mangle]
pub unsafe extern "C" fn ecdc_wasm_ecar_pack(
    ptr: *const u8,
    len: usize,
    order: usize,
    max_states: usize,
    strategy_id: u32,
) -> i32 {
    let buf = if len == 0 || ptr.is_null() {
        &[]
    } else {
        slice::from_raw_parts(ptr, len)
    };
    if buf.len() < 4 {
        return set_error("ECAR pack buffer too short");
    }
    let count = u32::from_le_bytes([buf[0], buf[1], buf[2], buf[3]]) as usize;
    let mut pos = 4usize;
    let mut entries: Vec<(&str, &[u8], bool)> = Vec::with_capacity(count);

    for _ in 0..count {
        if pos + 4 > buf.len() {
            return set_error("Truncated ECAR pack entry name_len");
        }
        let name_len =
            u32::from_le_bytes([buf[pos], buf[pos + 1], buf[pos + 2], buf[pos + 3]]) as usize;
        pos += 4;
        if pos + name_len + 5 > buf.len() {
            return set_error("Truncated ECAR pack entry");
        }
        let name = match std::str::from_utf8(&buf[pos..pos + name_len]) {
            Ok(s) => s,
            Err(_) => return set_error("ECAR entry filename is not valid UTF-8"),
        };
        pos += name_len;
        let flags = buf[pos];
        pos += 1;
        let data_len =
            u32::from_le_bytes([buf[pos], buf[pos + 1], buf[pos + 2], buf[pos + 3]]) as usize;
        pos += 4;
        if pos + data_len > buf.len() {
            return set_error("Truncated ECAR pack entry payload");
        }
        let data = &buf[pos..pos + data_len];
        pos += data_len;
        entries.push((name, data, (flags & ECAR_FLAG_EXECUTABLE) != 0));
    }

    let strategy = match strategy_id {
        1 => CodeStrategy::GilbertMoore,
        2 => CodeStrategy::GarsiaWachs,
        3 => CodeStrategy::Arithmetic,
        4 => CodeStrategy::Range,
        _ => CodeStrategy::CanonicalHuffman,
    };

    match pack_archive_entries(&entries, order, max_states, strategy) {
        Ok(archive) => set_result(archive),
        Err(e) => set_error(e.to_string()),
    }
}

/// Parses an in-memory `.ecar` archive and returns JSON metadata + entry offsets.
#[no_mangle]
pub unsafe extern "C" fn ecdc_wasm_ecar_list(ptr: *const u8, len: usize) -> i32 {
    let bytes = if len == 0 || ptr.is_null() {
        &[]
    } else {
        slice::from_raw_parts(ptr, len)
    };
    let (hdr, entries) = match list_archive_entries(bytes) {
        Ok(v) => v,
        Err(e) => return set_error(e.to_string()),
    };

    let mut json = String::with_capacity(128 + entries.len() * 64);
    let _ = write!(
        json,
        "{{\"version\":{},\"flags\":{},\"name_codec_len\":{},\"entries\":[",
        hdr.version, hdr.flags, hdr.name_codec_len
    );
    for (i, e) in entries.iter().enumerate() {
        if i > 0 {
            json.push(',');
        }
        let _ = write!(
            json,
            "{{\"name\":\"{}\",\"exec\":{},\"enc_name_len\":{},\"data_offset\":{},\"data_len\":{}}}",
            escape_json(&e.name),
            e.is_executable(),
            e.enc_name_len,
            e.data_offset,
            e.data_len
        );
    }
    json.push_str("]}");
    set_result(json.into_bytes())
}

fn inspect_interleaved_json(handle: i32, ic: &InterleavedCodec) -> String {
    let alpha = match ic.alphabet() {
        AlphabetKind::Bytes => "bytes",
        AlphabetKind::Utf8 => "utf8",
        AlphabetKind::Tokens { .. } => "tokens",
        AlphabetKind::Words { .. } => "words",
    };
    let framing = match ic.config().framing {
        Framing::LengthDeclared => "length_declared",
        Framing::EosDelimited => "eos_delimited",
    };
    let policy = match ic.config().context_policy {
        InterleaveContextPolicy::Lockstep => "lockstep",
        InterleaveContextPolicy::ResumeOwn => "resume",
        InterleaveContextPolicy::ResetPerSegment => "reset",
    };
    let has_lz77 = ic.config().lz77.is_some();
    let total_states: usize = ic.codecs().iter().map(|c| c.num_states()).sum();
    let max_order: usize = ic.codecs().iter().map(|c| c.order()).max().unwrap_or(0);
    format!(
        "{{\"handle\":{},\"kind\":\"interleaved\",\"alphabet\":\"{}\",\"strategy\":\"Interleaved(K={})\",\"framing\":\"{}\",\"order\":{},\"num_states\":{},\"num_codecs\":{},\"context_policy\":\"{}\",\"length_golomb_k\":{},\"lz77\":{},\"sort_preserving\":false,\"serialized_bytes\":{}}}",
        handle,
        alpha,
        ic.num_codecs(),
        framing,
        max_order,
        total_states,
        ic.num_codecs(),
        policy,
        ic.config().length_golomb_k,
        has_lz77,
        ic.to_bytes().len()
    )
}

fn collect_handles_codecs(handles: &[i32]) -> Result<Vec<CompiledCodec>, String> {
    let st = STATE.lock().unwrap();
    let mut out = Vec::with_capacity(handles.len());
    for &h in handles {
        let Some(entry) = st.codecs.get(&h) else {
            return Err(format!("invalid single-codec handle {}", h));
        };
        out.push(entry.codec.clone());
    }
    Ok(out)
}

/// Evaluates a bank of loaded single-codec handles against `input`, returning JSON
/// `{ "stats": ..., "pca": ... }` (summary-only by default).
///
/// - `pca_preprocess_id`: `0` = RowCentered, `1` = ExcessOverOracle, `2` = ColumnCentered
#[no_mangle]
pub unsafe extern "C" fn ecdc_wasm_bank_analyze(
    handles_ptr: *const i32,
    num_handles: usize,
    in_ptr: *const u8,
    in_len: usize,
    pca_preprocess_id: u32,
    pca_window: u32,
) -> i32 {
    if handles_ptr.is_null() || num_handles == 0 {
        return set_error("bank_analyze requires at least 1 codec handle");
    }
    let handles = slice::from_raw_parts(handles_ptr, num_handles);
    let input = if in_len == 0 {
        &[]
    } else {
        slice::from_raw_parts(in_ptr, in_len)
    };
    let codecs = match collect_handles_codecs(handles) {
        Ok(c) => c,
        Err(e) => return set_error(e),
    };
    let table = match CostTable::from_bytes(&codecs, input) {
        Ok(t) => t,
        Err(e) => return set_error(e.to_string()),
    };
    let stats = table.compute_stats(None);
    let preprocess = match pca_preprocess_id {
        1 => PcaPreprocess::ExcessOverOracle,
        2 => PcaPreprocess::ColumnCentered,
        _ => PcaPreprocess::RowCentered,
    };
    let pca = table.run_pca(&PcaConfig {
        preprocess,
        window_size: (pca_window as usize).max(1),
        max_components: 8,
        compute_scores: false,
    });
    let json = format!(
        "{{\"stats\":{},\"pca\":{}}}",
        stats.to_json(None).trim(),
        pca.to_json(None).trim()
    );
    set_result(json.into_bytes())
}

/// Jointly optimizes codec subset, cyclic ordering, interval segmentation, and optional
/// orthogonal LZ77 over `handles`. If an interleaved scheme wins, registers its `.ecic`
/// handle in WASM state and returns its handle ID + JSON report.
#[no_mangle]
pub unsafe extern "C" fn ecdc_wasm_interleave_optimize(
    handles_ptr: *const i32,
    num_handles: usize,
    in_ptr: *const u8,
    in_len: usize,
    max_k: u32,
    context_policy_id: u32,
    use_lz77: u32,
) -> i32 {
    if handles_ptr.is_null() || num_handles == 0 {
        return set_error("interleave_optimize requires at least 1 codec handle");
    }
    let handles = slice::from_raw_parts(handles_ptr, num_handles);
    let input = if in_len == 0 {
        &[]
    } else {
        slice::from_raw_parts(in_ptr, in_len)
    };
    let codecs = match collect_handles_codecs(handles) {
        Ok(c) => c,
        Err(e) => return set_error(e),
    };
    let context_policy = match context_policy_id {
        1 => InterleaveContextPolicy::ResumeOwn,
        2 => InterleaveContextPolicy::ResetPerSegment,
        _ => InterleaveContextPolicy::Lockstep,
    };
    let cfg = OptimizerConfig {
        max_k: (max_k as usize).clamp(1, 8),
        framing: Framing::EosDelimited,
        context_policy,
        lz77: if use_lz77 != 0 {
            Some(Lz77Config::default())
        } else {
            None
        },
        evaluate_mixture: true,
        ..OptimizerConfig::default()
    };
    let res = match InterleavedOptimizer::optimize_bytes(&codecs, input, &cfg) {
        Ok(r) => r,
        Err(e) => return set_error(e.to_string()),
    };

    let (winner, out_handle, chosen_indices, golomb_k, has_lz77) = match res.scheme {
        OptimizedScheme::Single { codec_index, .. } => (
            "single",
            handles[codec_index],
            vec![codec_index],
            DEFAULT_LENGTH_GOLOMB_K,
            false,
        ),
        OptimizedScheme::Interleaved {
            codec_indices,
            codec,
        } => {
            let gk = codec.config().length_golomb_k;
            let lz = codec.config().lz77.is_some();
            let mut st = STATE.lock().unwrap();
            let h = st.next_handle;
            st.next_handle += 1;
            st.interleaved.insert(h, codec);
            ("interleaved", h, codec_indices, gk, lz)
        }
    };

    let mut idx_json = String::from("[");
    for (i, idx) in chosen_indices.iter().enumerate() {
        if i > 0 {
            idx_json.push(',');
        }
        let _ = write!(idx_json, "{}", idx);
    }
    idx_json.push(']');

    let mix_json = match res.mixture_bytes {
        Some(b) => b.to_string(),
        None => "null".to_string(),
    };
    let switches = res.trace.as_ref().map(|t| t.switches).unwrap_or(0);

    let json = format!(
        "{{\"winner\":\"{}\",\"handle\":{},\"codec_indices\":{},\"encoded_bytes\":{},\"best_single_bytes\":{},\"best_single_index\":{},\"net_savings_bytes\":{},\"golomb_k\":{},\"lz77\":{},\"switches\":{},\"mixture_bytes\":{},\"pca\":{},\"stats\":{}}}",
        winner,
        out_handle,
        idx_json,
        res.encoded_bytes,
        res.best_single_bytes,
        res.best_single_index,
        res.net_savings_bytes,
        golomb_k,
        has_lz77,
        switches,
        mix_json,
        res.pca.to_json(None).trim(),
        res.stats.to_json(None).trim(),
    );
    set_result(json.into_bytes())
}

/// Runs symbol-level masked EM successor codec training (Phase 5a Hard / Phase 5b Soft)
/// over `handles` on `train_data`, registers the resulting `.ecic` handle, and returns JSON.
///
/// - `strategy_id`: `0` = Huffman, `3` = Arithmetic, `4` = Range
/// - `mode_id`: `0` = Hard EM (default), `1` = Soft EM
#[no_mangle]
pub unsafe extern "C" fn ecdc_wasm_em_train(
    handles_ptr: *const i32,
    num_handles: usize,
    train_ptr: *const u8,
    train_len: usize,
    order: u32,
    max_states: u32,
    strategy_id: u32,
    mode_id: u32,
    iters: u32,
    use_lz77: u32,
) -> i32 {
    if handles_ptr.is_null() || num_handles < 2 {
        return set_error("em_train requires at least 2 seed codec handles");
    }
    if train_ptr.is_null() || train_len == 0 {
        return set_error("em_train requires non-empty training input");
    }
    let handles = slice::from_raw_parts(handles_ptr, num_handles);
    let train_data = slice::from_raw_parts(train_ptr, train_len);
    let seeds = match collect_handles_codecs(handles) {
        Ok(c) => c,
        Err(e) => return set_error(e),
    };
    let strategy = match strategy_id {
        0 => CodeStrategy::CanonicalHuffman,
        3 => CodeStrategy::Arithmetic,
        _ => CodeStrategy::Range,
    };
    let mode = if mode_id == 1 {
        EmMode::Soft {
            temperature: DEFAULT_TEMPERATURE,
            decay: DEFAULT_DECAY,
        }
    } else {
        EmMode::Hard
    };
    let mut mk_cfg = MarkovConfig::bytes((order as usize).min(6));
    mk_cfg.max_states = (max_states as usize).clamp(16, 4096);
    let cfg = EmTrainConfig {
        mode,
        max_iterations: (iters as usize).clamp(1, 20),
        framing: Framing::EosDelimited,
        lz77: if use_lz77 != 0 {
            Some(Lz77Config::default())
        } else {
            None
        },
        markov_config: mk_cfg,
        codec_config: CodecConfig::huffman()
            .with_strategy(strategy)
            .with_framing(Framing::EosDelimited),
        ..EmTrainConfig::default()
    };

    let res = match train_successor_codecs_bytes(&seeds, &[train_data], &[train_data], &cfg) {
        Ok(r) => r,
        Err(e) => return set_error(e.to_string()),
    };
    let out_handle = if let Some(ic) = res.interleaved {
        let mut st = STATE.lock().unwrap();
        let h = st.next_handle;
        st.next_handle += 1;
        st.interleaved.insert(h, ic);
        h
    } else {
        -1
    };

    let mut hist_json = String::from("[");
    for (i, h) in res.history.iter().enumerate() {
        if i > 0 {
            hist_json.push(',');
        }
        let _ = write!(
            hist_json,
            "{{\"iteration\":{},\"num_codecs\":{},\"train_bytes\":{},\"val_bytes\":{},\"switches\":{}}}",
            h.iteration, h.num_codecs, h.train_bytes, h.val_bytes, h.switches
        );
    }
    hist_json.push(']');

    let json = format!(
        "{{\"handle\":{},\"initial_val_bytes\":{},\"best_val_bytes\":{},\"num_codecs\":{},\"history\":{}}}",
        out_handle,
        res.initial_val_bytes,
        res.best_val_bytes,
        res.codecs.len(),
        hist_json
    );
    set_result(json.into_bytes())
}

#[cfg(test)]
mod tests {
    use super::*;

    static TEST_LOCK: Mutex<()> = Mutex::new(());

    #[test]
    fn wasm_abi_roundtrip_and_sort_check() {
        let _guard = TEST_LOCK.lock().unwrap();
        let corpus = b"alpha beta gamma delta alpha beta gamma";
        unsafe {
            let h = ecdc_wasm_train(corpus.as_ptr(), corpus.len(), 1, 64, 0, 2, 1);
            assert!(h > 0);
            let msg = b"alpha beta";
            let enc_len = ecdc_wasm_encode(h, msg.as_ptr(), msg.len(), 1);
            assert!(enc_len > 0);
            let enc =
                slice::from_raw_parts(ecdc_wasm_result_ptr(), ecdc_wasm_result_len()).to_vec();

            let dec_len = ecdc_wasm_decode(h, enc.as_ptr(), enc.len(), 0, 1);
            assert_eq!(dec_len as usize, msg.len());
            let dec =
                slice::from_raw_parts(ecdc_wasm_result_ptr(), ecdc_wasm_result_len()).to_vec();
            assert_eq!(dec.as_slice(), msg);

            let keys = b"a\nab\nabc\nbeta\ngamma";
            assert!(ecdc_wasm_sort_check(h, keys.as_ptr(), keys.len()) > 0);
            let sc_json = std::str::from_utf8(slice::from_raw_parts(
                ecdc_wasm_result_ptr(),
                ecdc_wasm_result_len(),
            ))
            .unwrap();
            assert!(sc_json.contains("\"preserved\":true"));

            // Histogram in JSON, TXT, SVG
            assert!(ecdc_wasm_encode_histogram(h, msg.as_ptr(), msg.len(), 0) > 0);
            let h_json = std::str::from_utf8(slice::from_raw_parts(
                ecdc_wasm_result_ptr(),
                ecdc_wasm_result_len(),
            ))
            .unwrap();
            assert!(h_json.contains("\"total_tokens\":10"));

            assert!(ecdc_wasm_encode_histogram(h, msg.as_ptr(), msg.len(), 1) > 0);
            let h_txt = std::str::from_utf8(slice::from_raw_parts(
                ecdc_wasm_result_ptr(),
                ecdc_wasm_result_len(),
            ))
            .unwrap();
            assert!(h_txt.contains("Bit-Length Histogram"));

            assert!(ecdc_wasm_encode_histogram(h, msg.as_ptr(), msg.len(), 2) > 0);
            let h_svg = std::str::from_utf8(slice::from_raw_parts(
                ecdc_wasm_result_ptr(),
                ecdc_wasm_result_len(),
            ))
            .unwrap();
            assert!(h_svg.starts_with("<svg "));

            // Generative decoding from deterministic random bitstream
            assert!(ecdc_wasm_generate(h, std::ptr::null(), 0, 64, 42, 0, 0) > 0);
            let gen_json = std::str::from_utf8(slice::from_raw_parts(
                ecdc_wasm_result_ptr(),
                ecdc_wasm_result_len(),
            ))
            .unwrap();
            assert!(gen_json.contains("\"symbols\":64"));
            assert!(gen_json.contains("\"bits_consumed\":"));

            ecdc_wasm_free_codec(h);
        }
    }

    #[test]
    fn wasm_abi_bpe_512_roundtrip_analyze_generate_and_save_load() {
        let _guard = TEST_LOCK.lock().unwrap();
        let corpus = b"the quick brown fox jumps over the lazy dog. the quick brown fox jumps over the lazy dog. compressive markov prefix-free code mapping.";
        unsafe {
            // alphabet_id = 2 -> LLM Byte-BPE 512, strategy = 0 (Huffman), framing = 1 (EOS)
            let h = ecdc_wasm_train(corpus.as_ptr(), corpus.len(), 2, 128, 2, 0, 1);
            assert!(h > 0);
            let inspect = std::str::from_utf8(slice::from_raw_parts(
                ecdc_wasm_result_ptr(),
                ecdc_wasm_result_len(),
            ))
            .unwrap();
            assert!(inspect.contains("\"alphabet\":\"tokens\""));
            assert!(inspect.contains("\"has_bpe\":true"));

            // Save codec + BPE merges and reload them into a new handle
            assert!(ecdc_wasm_save_codec(h) > 0);
            let saved_ecdc =
                slice::from_raw_parts(ecdc_wasm_result_ptr(), ecdc_wasm_result_len()).to_vec();
            assert!(ecdc_wasm_save_bpe(h) > 0);
            let saved_bpe =
                slice::from_raw_parts(ecdc_wasm_result_ptr(), ecdc_wasm_result_len()).to_vec();

            let h2 = ecdc_wasm_load_codec_with_bpe(
                saved_ecdc.as_ptr(),
                saved_ecdc.len(),
                saved_bpe.as_ptr(),
                saved_bpe.len(),
            );
            assert!(h2 > 0);

            let msg = b"the quick brown fox";
            let enc_len = ecdc_wasm_encode(h2, msg.as_ptr(), msg.len(), 1);
            assert!(enc_len > 0);
            let sym_count = ecdc_wasm_last_symbol_count();
            assert!(sym_count > 0 && sym_count <= msg.len());
            let enc =
                slice::from_raw_parts(ecdc_wasm_result_ptr(), ecdc_wasm_result_len()).to_vec();

            let dec_len = ecdc_wasm_decode(h2, enc.as_ptr(), enc.len(), 0, 1);
            assert_eq!(dec_len as usize, msg.len());
            let dec =
                slice::from_raw_parts(ecdc_wasm_result_ptr(), ecdc_wasm_result_len()).to_vec();
            assert_eq!(dec.as_slice(), msg);

            // Analyze returns per-token text field "t"
            assert!(ecdc_wasm_analyze(h2, msg.as_ptr(), msg.len()) > 0);
            let an_json = std::str::from_utf8(slice::from_raw_parts(
                ecdc_wasm_result_ptr(),
                ecdc_wasm_result_len(),
            ))
            .unwrap();
            assert!(an_json.contains("\"t\":"));

            // Histogram + Generate work on BPE
            assert!(ecdc_wasm_encode_histogram(h2, msg.as_ptr(), msg.len(), 0) > 0);
            assert!(ecdc_wasm_generate(h2, std::ptr::null(), 0, 32, 42, 0, 0) > 0);

            ecdc_wasm_free_codec(h);
            ecdc_wasm_free_codec(h2);
        }
    }

    #[test]
    fn wasm_abi_words_roundtrip_analyze_generate_and_save_load() {
        let _guard = TEST_LOCK.lock().unwrap();
        let corpus = b"the quick brown fox jumps over the lazy dog. the quick brown fox jumps over the lazy dog. compressive markov prefix-free code mapping. ";
        unsafe {
            // alphabet_id = 3 -> Prefix-Free Words, order = 0 (n=1), strategy = 0 (Huffman), framing = 1 (EOS)
            let h = ecdc_wasm_train(corpus.as_ptr(), corpus.len(), 0, 1, 3, 0, 1);
            assert!(h > 0);
            let inspect = std::str::from_utf8(slice::from_raw_parts(
                ecdc_wasm_result_ptr(),
                ecdc_wasm_result_len(),
            ))
            .unwrap();
            assert!(inspect.contains("\"alphabet\":\"words\""));
            assert!(inspect.contains("\"word_vocab\":"));

            // Save self-contained .ecdc and reload with zero sidecars
            assert!(ecdc_wasm_save_codec(h) > 0);
            let saved_ecdc =
                slice::from_raw_parts(ecdc_wasm_result_ptr(), ecdc_wasm_result_len()).to_vec();
            let h2 = ecdc_wasm_load_codec(saved_ecdc.as_ptr(), saved_ecdc.len());
            assert!(h2 > 0);

            let msg = b"the quick UNSEEN_WORD brown fox";
            let enc_len = ecdc_wasm_encode(h2, msg.as_ptr(), msg.len(), 1);
            assert!(enc_len > 0);
            let enc =
                slice::from_raw_parts(ecdc_wasm_result_ptr(), ecdc_wasm_result_len()).to_vec();

            let dec_len = ecdc_wasm_decode(h2, enc.as_ptr(), enc.len(), 0, 1);
            assert_eq!(dec_len as usize, msg.len());
            let dec =
                slice::from_raw_parts(ecdc_wasm_result_ptr(), ecdc_wasm_result_len()).to_vec();
            assert_eq!(dec.as_slice(), msg);

            assert!(ecdc_wasm_analyze(h2, msg.as_ptr(), msg.len()) > 0);
            let an_json = std::str::from_utf8(slice::from_raw_parts(
                ecdc_wasm_result_ptr(),
                ecdc_wasm_result_len(),
            ))
            .unwrap();
            assert!(an_json.contains("\"oov\":true"));
            assert!(an_json.contains("\"oov\":false"));

            assert!(ecdc_wasm_encode_histogram(h2, msg.as_ptr(), msg.len(), 0) > 0);
            assert!(ecdc_wasm_generate(h2, std::ptr::null(), 0, 16, 42, 0, 0) > 0);

            ecdc_wasm_free_codec(h);
            ecdc_wasm_free_codec(h2);
        }
    }

    #[test]
    fn wasm_abi_neural_roundtrip_sort_check_and_save_load() {
        let _guard = TEST_LOCK.lock().unwrap();
        let corpus = b"The quick brown fox jumps over the lazy dog. ".repeat(6);
        unsafe {
            // alphabet_id = 0 (Bytes), framing = 1 (EOS), 2 MLP layers, 1 attention layer, 2 heads
            let h = ecdc_wasm_train_neural(
                corpus.as_ptr(),
                corpus.len(),
                0,
                1,
                2,
                1,
                2,
                4,
                8,
                16,
                0, // GELU
                0.02,
                3,
                16,
                1e-4,
                42,
                14,
            );
            assert!(h > 0);
            let inspect = std::str::from_utf8(slice::from_raw_parts(
                ecdc_wasm_result_ptr(),
                ecdc_wasm_result_len(),
            ))
            .unwrap();
            assert!(inspect.contains("\"strategy\":\"neural\""));
            assert!(inspect.contains("\"attention_layers\":1"));
            assert!(inspect.contains("\"param_count\":"));

            assert!(ecdc_wasm_save_codec(h) > 0);
            let saved =
                slice::from_raw_parts(ecdc_wasm_result_ptr(), ecdc_wasm_result_len()).to_vec();
            let h2 = ecdc_wasm_load_codec(saved.as_ptr(), saved.len());
            assert!(h2 > 0);

            let msg = b"The quick brown fox!";
            let enc_len = ecdc_wasm_encode(h2, msg.as_ptr(), msg.len(), 1);
            assert!(enc_len > 0);
            let enc =
                slice::from_raw_parts(ecdc_wasm_result_ptr(), ecdc_wasm_result_len()).to_vec();

            let dec_len = ecdc_wasm_decode(h2, enc.as_ptr(), enc.len(), 0, 1);
            assert_eq!(dec_len as usize, msg.len());
            let dec =
                slice::from_raw_parts(ecdc_wasm_result_ptr(), ecdc_wasm_result_len()).to_vec();
            assert_eq!(dec.as_slice(), msg);

            let keys = b"a\nab\nalpha\nbeta\nthe\nthe quick\nzebra";
            assert!(ecdc_wasm_sort_check(h2, keys.as_ptr(), keys.len()) > 0);
            let sort_json = std::str::from_utf8(slice::from_raw_parts(
                ecdc_wasm_result_ptr(),
                ecdc_wasm_result_len(),
            ))
            .unwrap();
            assert!(sort_json.contains("\"preserved\":true"));

            assert!(ecdc_wasm_analyze(h2, msg.as_ptr(), msg.len()) > 0);
            assert!(ecdc_wasm_generate(h2, std::ptr::null(), 0, 16, 42, 0, 0) > 0);

            ecdc_wasm_free_codec(h);
            ecdc_wasm_free_codec(h2);
        }
    }
}
