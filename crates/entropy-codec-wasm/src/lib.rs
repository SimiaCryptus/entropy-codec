//! Zero-dependency WebAssembly ABI for `entropy-codec`.
//!
//! Designed to be loaded directly from ES6 via `WebAssembly.instantiateStreaming(fetch('./ecdc.wasm'))`
//! without `wasm-bindgen` or any external runtime glue.

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::slice;
use std::sync::Mutex;

use entropy_codec::{
    evaluate_codec_bytes, evaluate_codec_symbols, trace_surprisal, AlphabetKind, CodeStrategy,
    CodecConfig, CompiledCodec, Framing, HistogramFormat, MarkovConfig, MarkovTrainer,
};

struct WasmState {
    next_handle: i32,
    codecs: BTreeMap<i32, CompiledCodec>,
    result_buf: Vec<u8>,
    error_buf: Vec<u8>,
}

impl WasmState {
    const fn new() -> Self {
        Self {
            next_handle: 1,
            codecs: BTreeMap::new(),
            result_buf: Vec::new(),
            error_buf: Vec::new(),
        }
    }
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

/// Trains a codec from `corpus` and returns a positive handle ID (and JSON inspect info in result_buf).
///
/// - `alphabet_id`: `0` = Bytes, `1` = UTF-8
/// - `strategy_id`: `0` = CanonicalHuffman, `1` = GilbertMoore, `2` = GarsiaWachs, `3` = Arithmetic, `4` = Range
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
    let corpus = if corpus_len == 0 {
        &[]
    } else {
        slice::from_raw_parts(corpus_ptr, corpus_len)
    };

    let alphabet = match alphabet_id {
        0 => AlphabetKind::Bytes,
        1 => AlphabetKind::Utf8,
        _ => return set_error("invalid alphabet_id"),
    };
    let strategy = match strategy_id {
        0 => CodeStrategy::CanonicalHuffman,
        1 => CodeStrategy::GilbertMoore,
        2 => CodeStrategy::GarsiaWachs,
        3 => CodeStrategy::Arithmetic,
        4 => CodeStrategy::Range,
        _ => return set_error("invalid strategy_id"),
    };
    let framing = match framing_id {
        0 => Framing::LengthDeclared,
        1 => Framing::EosDelimited,
        _ => return set_error("invalid framing_id"),
    };

    let mcfg = MarkovConfig {
        alphabet,
        order: order as usize,
        max_states: (max_states as usize).max(1),
        min_context_count: 2,
        ..MarkovConfig::default()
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
        AlphabetKind::Tokens { .. } => unreachable!(),
    }

    let model = match trainer.build() {
        Ok(m) => m,
        Err(e) => return set_error(e.to_string()),
    };
    let codec = match CompiledCodec::compile(
        &model,
        CodecConfig {
            strategy,
            framing,
            ..CodecConfig::default()
        },
    ) {
        Ok(c) => c,
        Err(e) => return set_error(e.to_string()),
    };

    let mut st = STATE.lock().unwrap();
    let handle = st.next_handle;
    st.next_handle += 1;
    let json = inspect_json(handle, &codec);
    st.codecs.insert(handle, codec);
    st.result_buf = json.into_bytes();
    st.error_buf.clear();
    handle
}

/// Loads a serialized `.ecdc` binary codec and returns a positive handle ID.
#[no_mangle]
pub unsafe extern "C" fn ecdc_wasm_load_codec(ptr: *const u8, len: usize) -> i32 {
    if ptr.is_null() || len == 0 {
        return set_error("empty .ecdc buffer");
    }
    let data = slice::from_raw_parts(ptr, len);
    let codec = match CompiledCodec::from_bytes(data) {
        Ok(c) => c,
        Err(e) => return set_error(e.to_string()),
    };

    let mut st = STATE.lock().unwrap();
    let handle = st.next_handle;
    st.next_handle += 1;
    let json = inspect_json(handle, &codec);
    st.codecs.insert(handle, codec);
    st.result_buf = json.into_bytes();
    st.error_buf.clear();
    handle
}

/// Serializes the codec for `handle` into `result_buf` as `.ecdc` bytes.
#[no_mangle]
pub extern "C" fn ecdc_wasm_save_codec(handle: i32) -> i32 {
    let bytes = {
        let st = STATE.lock().unwrap();
        let Some(codec) = st.codecs.get(&handle) else {
            return set_error("invalid codec handle");
        };
        codec.to_bytes()
    };
    set_result(bytes)
}

/// Frees a codec handle.
#[no_mangle]
pub extern "C" fn ecdc_wasm_free_codec(handle: i32) {
    let mut st = STATE.lock().unwrap();
    st.codecs.remove(&handle);
}

/// Writes JSON metadata for `handle` into `result_buf`.
#[no_mangle]
pub extern "C" fn ecdc_wasm_inspect(handle: i32) -> i32 {
    let json = {
        let st = STATE.lock().unwrap();
        let Some(codec) = st.codecs.get(&handle) else {
            return set_error("invalid codec handle");
        };
        inspect_json(handle, codec)
    };
    set_result(json.into_bytes())
}

/// Encodes input bytes (or UTF-8 text when codec alphabet is Utf8) into `result_buf`.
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
    let encoded = {
        let st = STATE.lock().unwrap();
        let Some(codec) = st.codecs.get(&handle) else {
            return set_error("invalid codec handle");
        };
        let res = match (codec.alphabet(), use_eos != 0) {
            (AlphabetKind::Bytes, true) => codec.encode_bytes_eos(input),
            (AlphabetKind::Bytes, false) => codec.encode_bytes(input),
            (AlphabetKind::Utf8, true) => match std::str::from_utf8(input) {
                Ok(s) => codec.encode_str_eos(s),
                Err(_) => return set_error("input is not valid UTF-8"),
            },
            (AlphabetKind::Utf8, false) => match std::str::from_utf8(input) {
                Ok(s) => codec.encode_str(s),
                Err(_) => return set_error("input is not valid UTF-8"),
            },
            (AlphabetKind::Tokens { .. }, _) => {
                return set_error("token alphabet not supported directly on raw bytes");
            }
        };
        match res {
            Ok(b) => b,
            Err(e) => return set_error(e.to_string()),
        }
    };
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
        let Some(codec) = st.codecs.get(&handle) else {
            return set_error("invalid codec handle");
        };
        let hist = match codec.alphabet() {
            AlphabetKind::Bytes => codec.encode_bytes_histogram(input),
            AlphabetKind::Utf8 => match std::str::from_utf8(input) {
                Ok(s) => codec.encode_str_histogram(s),
                Err(_) => return set_error("input is not valid UTF-8"),
            },
            AlphabetKind::Tokens { .. } => {
                return set_error("token alphabet not supported directly on raw bytes");
            }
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
        let Some(codec) = st.codecs.get(&handle) else {
            return set_error("invalid codec handle");
        };
        let res = match (codec.alphabet(), use_eos != 0) {
            (AlphabetKind::Bytes, true) => codec.decode_bytes_eos(input),
            (AlphabetKind::Bytes, false) => codec.decode_bytes_exact(input, expected_len),
            (AlphabetKind::Utf8, true) => codec.decode_str_eos(input).map(|s| s.into_bytes()),
            (AlphabetKind::Utf8, false) => {
                codec.decode_str_exact(input, expected_len).map(|s| s.into_bytes())
            }
            (AlphabetKind::Tokens { .. }, _) => {
                return set_error("token alphabet not supported directly on raw bytes");
            }
        };
        match res {
            Ok(b) => b,
            Err(e) => return set_error(e.to_string()),
        }
    };
    set_result(decoded)
}

/// Evaluates entropy metrics + per-symbol surprisal trace, returning JSON in `result_buf`.
#[no_mangle]
pub unsafe extern "C" fn ecdc_wasm_analyze(
    handle: i32,
    in_ptr: *const u8,
    in_len: usize,
) -> i32 {
    let input = if in_len == 0 {
        &[]
    } else {
        slice::from_raw_parts(in_ptr, in_len)
    };
    let json = {
        let st = STATE.lock().unwrap();
        let Some(codec) = st.codecs.get(&handle) else {
            return set_error("invalid codec handle");
        };
        match analyze_json(codec, input) {
            Ok(j) => j,
            Err(e) => return set_error(e),
        }
    };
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
        let Some(codec) = st.codecs.get(&handle) else {
            return set_error("invalid codec handle");
        };
        match sort_check_json(codec, text) {
            Ok(j) => j,
            Err(e) => return set_error(e),
        }
    };
    set_result(json.into_bytes())
}

fn inspect_json(handle: i32, codec: &CompiledCodec) -> String {
    let alpha = match codec.alphabet() {
        AlphabetKind::Bytes => "bytes",
        AlphabetKind::Utf8 => "utf8",
        AlphabetKind::Tokens { .. } => "tokens",
    };
    let strat = match codec.strategy() {
        CodeStrategy::CanonicalHuffman => "huffman",
        CodeStrategy::GilbertMoore => "gilbert_moore",
        CodeStrategy::GarsiaWachs => "garsia_wachs",
        CodeStrategy::Arithmetic => "arithmetic",
        CodeStrategy::Range => "range",
    };
    let framing = match codec.framing() {
        Framing::LengthDeclared => "length_declared",
        Framing::EosDelimited => "eos_delimited",
    };
    let serialized_len = codec.to_bytes().len();
    format!(
        "{{\"handle\":{},\"alphabet\":\"{}\",\"order\":{},\"strategy\":\"{}\",\"sort_preserving\":{},\"framing\":\"{}\",\"num_states\":{},\"max_code_len\":{},\"memory_bytes\":{},\"serialized_bytes\":{}}}",
        handle,
        alpha,
        codec.order(),
        strat,
        codec.strategy().is_sort_preserving(),
        framing,
        codec.num_states(),
        codec.max_code_len(),
        codec.memory_footprint_bytes(),
        serialized_len
    )
}

fn analyze_json(codec: &CompiledCodec, input: &[u8]) -> Result<String, String> {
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
        AlphabetKind::Tokens { .. } => return Err("unsupported alphabet".into()),
    };
    let trace = trace_surprisal(codec, &syms).map_err(|e| e.to_string())?;

    let mut out = String::with_capacity(256 + trace.entries.len() * 24);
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
        if is_arith {
            let _ = write!(
                out,
                "{{\"i\":{},\"s\":{},\"st\":{},\"b\":{:.3}}}",
                e.index, e.symbol, e.state, e.surprisal_bits
            );
        } else {
            let _ = write!(
                out,
                "{{\"i\":{},\"s\":{},\"st\":{},\"b\":{}}}",
                e.index, e.symbol, e.state, e.code_bits
            );
        }
    }
    out.push_str("]}");
    Ok(out)
}

fn sort_check_json(codec: &CompiledCodec, text: &str) -> Result<String, String> {
    let keys: Vec<&str> = text.lines().collect();
    let use_eos = codec.framing() == Framing::EosDelimited;

    let mut encoded: Vec<Vec<u8>> = Vec::with_capacity(keys.len());
    for &k in &keys {
        let enc = match (codec.alphabet(), use_eos) {
            (AlphabetKind::Bytes, true) => codec.encode_bytes_eos(k.as_bytes()),
            (AlphabetKind::Bytes, false) => codec.encode_bytes(k.as_bytes()),
            (AlphabetKind::Utf8, true) => codec.encode_str_eos(k),
            (AlphabetKind::Utf8, false) => codec.encode_str(k),
            (AlphabetKind::Tokens { .. }, _) => return Err("unsupported alphabet".into()),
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
        codec.strategy().is_sort_preserving(),
        use_eos
    );
    for i in 0..keys.len() {
        if i > 0 {
            out.push(',');
        }
        let hex = to_hex(&encoded[i]);
        let _ = write!(
            out,
            "{{\"key\":\"{}\",\"hex\":\"{}\",\"bytes\":{},\"orig_rank\":{},\"enc_rank\":{}}}",
            escape_json(keys[i]),
            hex,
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
    let codec = {
        let st = STATE.lock().unwrap();
        match st.codecs.get(&handle) {
            Some(c) => c.clone(),
            None => return set_error("unknown codec handle"),
        }
    };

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
        AlphabetKind::Tokens { vocab_size } if vocab_size <= 256 => {
            gen.symbols.iter().map(|&s| s as u8).collect()
        }
        AlphabetKind::Tokens { .. } => {
            return set_error("generative text output in UI supports bytes, ASCII, and UTF-8 codecs");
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wasm_abi_roundtrip_and_sort_check() {
        let corpus = b"alpha beta gamma delta alpha beta gamma";
        unsafe {
            let h = ecdc_wasm_train(corpus.as_ptr(), corpus.len(), 1, 64, 0, 2, 1);
            assert!(h > 0);
            let msg = b"alpha beta";
            let enc_len = ecdc_wasm_encode(h, msg.as_ptr(), msg.len(), 1);
            assert!(enc_len > 0);
            let enc = slice::from_raw_parts(ecdc_wasm_result_ptr(), ecdc_wasm_result_len()).to_vec();

            let dec_len = ecdc_wasm_decode(h, enc.as_ptr(), enc.len(), 0, 1);
            assert_eq!(dec_len as usize, msg.len());
            let dec = slice::from_raw_parts(ecdc_wasm_result_ptr(), ecdc_wasm_result_len()).to_vec();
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
}
