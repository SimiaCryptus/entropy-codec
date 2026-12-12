use core::slice;
use entropy_codec::{
    evaluate_codec_bytes, AlphabetKind, CodeStrategy, CodecConfig, CodecError, CompiledCodec,
    Framing, HistogramFormat, InterleavedCodec, Lz77Config, MarkovConfig, MarkovTrainer,
};

/// Opaque handle to a compiled entropy codec.
pub struct EcdcCodec {
    inner: CompiledCodec,
}

/// Opaque handle to a compiled interleaved composite codec (`.ecic` v1/v2).
pub struct EcdcInterleaved {
    inner: InterleavedCodec,
}

/// C-ABI status codes.
#[repr(i32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EcdcStatus {
    Ok = 0,
    NullPointer = -1,
    BufferTooSmall = -2,
    UnexpectedEof = -3,
    InvalidCodeword = -4,
    InvalidSymbol = -5,
    InvalidConfig = -6,
    InvalidFormat = -7,
    FramingMismatch = -8,
    EmptyModel = -9,
}

/// C-ABI code strategy selector.
#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EcdcStrategy {
    CanonicalHuffman = 0,
    GilbertMoore = 1,
    GarsiaWachs = 2,
    Arithmetic = 3,
    Range = 4,
    FuzzyHuffman = 6,
}

/// C-ABI framing selector.
#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EcdcFraming {
    LengthDeclared = 0,
    EosDelimited = 1,
}

/// C-ABI output format for encoded token bit-length histograms.
#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EcdcHistogramFormat {
    Json = 0,
    Txt = 1,
    Svg = 2,
}

/// C-ABI configuration for integrated LZ77 / sliding-window compression.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct EcdcLz77Config {
    /// Sliding window size in symbols (`64..=65536`, `0` = default `32768`).
    pub window_size: u32,
    /// Minimum match length in symbols (`2..=16`, `0` = default `4`).
    pub min_match: u16,
    /// Maximum match length in symbols (`min_match..=4096`, `0` = default `258`).
    pub max_match: u16,
    /// Maximum hash-chain probe steps (`1..=512`, `0` = default `32`).
    pub max_chain: u16,
    /// Non-zero enables lazy matching (`1` = true, `0` = false).
    pub lazy_match: u8,
}

/// C-ABI summary of codec evaluation metrics.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct EcdcMetrics {
    pub symbol_count: usize,
    pub total_bits: usize,
    pub bits_per_symbol: f64,
    pub empirical_h0: f64,
    pub empirical_h_order: f64,
    pub redundancy_bits: f64,
    pub compression_ratio: f64,
}

fn map_err(err: CodecError) -> EcdcStatus {
    match err {
        CodecError::OutputBufferTooSmall { .. } => EcdcStatus::BufferTooSmall,
        CodecError::UnexpectedEof => EcdcStatus::UnexpectedEof,
        CodecError::InvalidCodeword => EcdcStatus::InvalidCodeword,
        CodecError::InvalidSymbol(_) | CodecError::InvalidUtf8 => EcdcStatus::InvalidSymbol,
        CodecError::InvalidConfig(_) => EcdcStatus::InvalidConfig,
        CodecError::InvalidFormat(_) => EcdcStatus::InvalidFormat,
        CodecError::FramingMismatch => EcdcStatus::FramingMismatch,
        CodecError::EmptyModel => EcdcStatus::EmptyModel,
    }
}

/// Trains a byte-alphabet Markov codec directly from a corpus buffer.
/// Caller owns the returned handle and must free it with `ecdc_codec_free`.
#[no_mangle]
pub unsafe extern "C" fn ecdc_train_bytes(
    corpus_ptr: *const u8,
    corpus_len: usize,
    order: u32,
    max_states: u32,
    strategy: EcdcStrategy,
    framing: EcdcFraming,
    out_codec: *mut *mut EcdcCodec,
) -> EcdcStatus {
    if out_codec.is_null() || (corpus_ptr.is_null() && corpus_len > 0) {
        return EcdcStatus::NullPointer;
    }
    let corpus = if corpus_len == 0 {
        &[]
    } else {
        slice::from_raw_parts(corpus_ptr, corpus_len)
    };

    let mcfg = MarkovConfig {
        order: order as usize,
        max_states: (max_states as usize).max(1),
        ..MarkovConfig::bytes(order as usize)
    };
    let mut trainer = match MarkovTrainer::new(mcfg) {
        Ok(t) => t,
        Err(e) => return map_err(e),
    };
    trainer.feed_bytes(corpus);
    let model = match trainer.build() {
        Ok(m) => m,
        Err(e) => return map_err(e),
    };

    let ccfg = CodecConfig {
        strategy: match strategy {
            EcdcStrategy::CanonicalHuffman => CodeStrategy::CanonicalHuffman,
            EcdcStrategy::GilbertMoore => CodeStrategy::GilbertMoore,
            EcdcStrategy::GarsiaWachs => CodeStrategy::GarsiaWachs,
            EcdcStrategy::Arithmetic => CodeStrategy::Arithmetic,
            EcdcStrategy::Range => CodeStrategy::Range,
            EcdcStrategy::FuzzyHuffman => CodeStrategy::FuzzyHuffman,
        },
        framing: match framing {
            EcdcFraming::LengthDeclared => Framing::LengthDeclared,
            EcdcFraming::EosDelimited => Framing::EosDelimited,
        },
        ..CodecConfig::default()
    };

    match CompiledCodec::compile(&model, ccfg) {
        Ok(inner) => {
            *out_codec = Box::into_raw(Box::new(EcdcCodec { inner }));
            EcdcStatus::Ok
        }
        Err(e) => map_err(e),
    }
}

/// Trains a byte-alphabet Markov codec with optional integrated LZ77 sliding-window compression.
/// Passing `lz77_cfg == NULL` disables LZ77 (equivalent to `ecdc_train_bytes`).
#[no_mangle]
pub unsafe extern "C" fn ecdc_train_bytes_lz77(
    corpus_ptr: *const u8,
    corpus_len: usize,
    order: u32,
    max_states: u32,
    strategy: EcdcStrategy,
    framing: EcdcFraming,
    lz77_cfg: *const EcdcLz77Config,
    out_codec: *mut *mut EcdcCodec,
) -> EcdcStatus {
    if out_codec.is_null() || (corpus_ptr.is_null() && corpus_len > 0) {
        return EcdcStatus::NullPointer;
    }
    let corpus = if corpus_len == 0 {
        &[]
    } else {
        slice::from_raw_parts(corpus_ptr, corpus_len)
    };

    let mcfg = MarkovConfig {
        order: order as usize,
        max_states: (max_states as usize).max(1),
        ..MarkovConfig::bytes(order as usize)
    };
    let mut trainer = match MarkovTrainer::new(mcfg) {
        Ok(t) => t,
        Err(e) => return map_err(e),
    };
    trainer.feed_bytes(corpus);
    let model = match trainer.build() {
        Ok(m) => m,
        Err(e) => return map_err(e),
    };

    let lz77 = if lz77_cfg.is_null() {
        None
    } else {
        let raw = *lz77_cfg;
        let def = Lz77Config::default();
        Some(Lz77Config {
            window_size: if raw.window_size == 0 {
                def.window_size
            } else {
                raw.window_size
            },
            min_match: if raw.min_match == 0 {
                def.min_match
            } else {
                raw.min_match
            },
            max_match: if raw.max_match == 0 {
                def.max_match
            } else {
                raw.max_match
            },
            max_chain: if raw.max_chain == 0 {
                def.max_chain
            } else {
                raw.max_chain
            },
            lazy_match: raw.lazy_match != 0,
        })
    };

    let ccfg = CodecConfig {
        strategy: match strategy {
            EcdcStrategy::CanonicalHuffman => CodeStrategy::CanonicalHuffman,
            EcdcStrategy::GilbertMoore => CodeStrategy::GilbertMoore,
            EcdcStrategy::GarsiaWachs => CodeStrategy::GarsiaWachs,
            EcdcStrategy::Arithmetic => CodeStrategy::Arithmetic,
            EcdcStrategy::Range => CodeStrategy::Range,
            EcdcStrategy::FuzzyHuffman => CodeStrategy::FuzzyHuffman,
        },
        framing: match framing {
            EcdcFraming::LengthDeclared => Framing::LengthDeclared,
            EcdcFraming::EosDelimited => Framing::EosDelimited,
        },
        lz77,
        ..CodecConfig::default()
    };

    match CompiledCodec::compile(&model, ccfg) {
        Ok(inner) => {
            *out_codec = Box::into_raw(Box::new(EcdcCodec { inner }));
            EcdcStatus::Ok
        }
        Err(e) => map_err(e),
    }
}

/// Loads a compiled codec from serialized `.ecdc` bytes.
#[no_mangle]
pub unsafe extern "C" fn ecdc_codec_load(
    data_ptr: *const u8,
    data_len: usize,
    out_codec: *mut *mut EcdcCodec,
) -> EcdcStatus {
    if data_ptr.is_null() || out_codec.is_null() {
        return EcdcStatus::NullPointer;
    }
    let bytes = slice::from_raw_parts(data_ptr, data_len);
    match CompiledCodec::from_bytes(bytes) {
        Ok(inner) => {
            *out_codec = Box::into_raw(Box::new(EcdcCodec { inner }));
            EcdcStatus::Ok
        }
        Err(e) => map_err(e),
    }
}

/// Serializes a compiled codec into a caller-provided buffer.
/// If `out_ptr` is null or `out_cap` is too small, writes the required size into `*out_len`
/// and returns `ECDC_STATUS_BUFFER_TOO_SMALL`.
#[no_mangle]
pub unsafe extern "C" fn ecdc_codec_save(
    codec: *const EcdcCodec,
    out_ptr: *mut u8,
    out_cap: usize,
    out_len: *mut usize,
) -> EcdcStatus {
    if codec.is_null() || out_len.is_null() {
        return EcdcStatus::NullPointer;
    }
    let bytes = (*codec).inner.to_bytes();
    *out_len = bytes.len();
    if out_ptr.is_null() || out_cap < bytes.len() {
        return EcdcStatus::BufferTooSmall;
    }
    slice::from_raw_parts_mut(out_ptr, bytes.len()).copy_from_slice(&bytes);
    EcdcStatus::Ok
}

/// Frees a codec handle created by `ecdc_train_bytes` or `ecdc_codec_load`.
#[no_mangle]
pub unsafe extern "C" fn ecdc_codec_free(codec: *mut EcdcCodec) {
    if !codec.is_null() {
        drop(Box::from_raw(codec));
    }
}

/// Length-declared byte encode into a caller-provided output buffer.
#[no_mangle]
pub unsafe extern "C" fn ecdc_encode(
    codec: *const EcdcCodec,
    in_ptr: *const u8,
    in_len: usize,
    out_ptr: *mut u8,
    out_cap: usize,
    out_len: *mut usize,
) -> EcdcStatus {
    if codec.is_null() || out_len.is_null() || (in_ptr.is_null() && in_len > 0) || out_ptr.is_null()
    {
        return EcdcStatus::NullPointer;
    }
    let input = if in_len == 0 {
        &[]
    } else {
        slice::from_raw_parts(in_ptr, in_len)
    };
    let out = slice::from_raw_parts_mut(out_ptr, out_cap);
    match (*codec).inner.encode_bytes_into(input, out) {
        Ok(n) => {
            *out_len = n;
            EcdcStatus::Ok
        }
        Err(e) => map_err(e),
    }
}

/// Length-declared byte decode of exactly `expected_len` bytes into `out_ptr`.
#[no_mangle]
pub unsafe extern "C" fn ecdc_decode_exact(
    codec: *const EcdcCodec,
    in_ptr: *const u8,
    in_len: usize,
    out_ptr: *mut u8,
    expected_len: usize,
) -> EcdcStatus {
    if codec.is_null()
        || (in_ptr.is_null() && in_len > 0)
        || (out_ptr.is_null() && expected_len > 0)
    {
        return EcdcStatus::NullPointer;
    }
    let input = if in_len == 0 {
        &[]
    } else {
        slice::from_raw_parts(in_ptr, in_len)
    };
    let out = if expected_len == 0 {
        &mut []
    } else {
        slice::from_raw_parts_mut(out_ptr, expected_len)
    };
    match (*codec).inner.decode_bytes_into_exact(input, out) {
        Ok(()) => EcdcStatus::Ok,
        Err(e) => map_err(e),
    }
}

/// EOS-delimited byte encode into a caller-provided output buffer.
#[no_mangle]
pub unsafe extern "C" fn ecdc_encode_eos(
    codec: *const EcdcCodec,
    in_ptr: *const u8,
    in_len: usize,
    out_ptr: *mut u8,
    out_cap: usize,
    out_len: *mut usize,
) -> EcdcStatus {
    if codec.is_null() || out_len.is_null() || (in_ptr.is_null() && in_len > 0) || out_ptr.is_null()
    {
        return EcdcStatus::NullPointer;
    }
    let input = if in_len == 0 {
        &[]
    } else {
        slice::from_raw_parts(in_ptr, in_len)
    };
    let out = slice::from_raw_parts_mut(out_ptr, out_cap);
    if matches!(
        (*codec).inner.alphabet(),
        entropy_codec::AlphabetKind::Words { .. }
    ) {
        match (*codec).inner.encode_words_eos(input) {
            Ok((encoded, _)) => {
                *out_len = encoded.len();
                if out_cap < encoded.len() {
                    return EcdcStatus::BufferTooSmall;
                }
                if !encoded.is_empty() {
                    out[..encoded.len()].copy_from_slice(&encoded);
                }
                EcdcStatus::Ok
            }
            Err(e) => map_err(e),
        }
    } else {
        match (*codec).inner.encode_bytes_into_eos(input, out) {
            Ok(n) => {
                *out_len = n;
                EcdcStatus::Ok
            }
            Err(e) => map_err(e),
        }
    }
}

/// EOS-delimited byte decode into a caller-provided output buffer.
#[no_mangle]
pub unsafe extern "C" fn ecdc_decode_eos(
    codec: *const EcdcCodec,
    in_ptr: *const u8,
    in_len: usize,
    out_ptr: *mut u8,
    out_cap: usize,
    out_len: *mut usize,
) -> EcdcStatus {
    if codec.is_null() || out_len.is_null() || (in_ptr.is_null() && in_len > 0) {
        return EcdcStatus::NullPointer;
    }
    let input = if in_len == 0 {
        &[]
    } else {
        slice::from_raw_parts(in_ptr, in_len)
    };
    let dec_res = if matches!(
        (*codec).inner.alphabet(),
        entropy_codec::AlphabetKind::Words { .. }
    ) {
        (*codec).inner.decode_words_eos(input)
    } else {
        (*codec).inner.decode_bytes_eos(input)
    };
    match dec_res {
        Ok(decoded) => {
            *out_len = decoded.len();
            if out_ptr.is_null() || out_cap < decoded.len() {
                return EcdcStatus::BufferTooSmall;
            }
            if !decoded.is_empty() {
                slice::from_raw_parts_mut(out_ptr, decoded.len()).copy_from_slice(&decoded);
            }
            EcdcStatus::Ok
        }
        Err(e) => map_err(e),
    }
}

/// Evaluates codec compression/entropy metrics on a byte buffer.
#[no_mangle]
pub unsafe extern "C" fn ecdc_analyze_bytes(
    codec: *const EcdcCodec,
    data_ptr: *const u8,
    data_len: usize,
    out_metrics: *mut EcdcMetrics,
) -> EcdcStatus {
    if codec.is_null() || out_metrics.is_null() || (data_ptr.is_null() && data_len > 0) {
        return EcdcStatus::NullPointer;
    }
    let data = if data_len == 0 {
        &[]
    } else {
        slice::from_raw_parts(data_ptr, data_len)
    };
    match evaluate_codec_bytes(&(*codec).inner, data) {
        Ok(m) => {
            *out_metrics = EcdcMetrics {
                symbol_count: m.symbol_count,
                total_bits: m.total_bits,
                bits_per_symbol: m.bits_per_symbol,
                empirical_h0: m.empirical_h0,
                empirical_h_order: m.empirical_h_order,
                redundancy_bits: m.redundancy_bits,
                compression_ratio: m.compression_ratio,
            };
            EcdcStatus::Ok
        }
        Err(e) => map_err(e),
    }
}

/// Encodes input tokens and outputs the bit-length distribution histogram in JSON, TXT, or SVG format.
/// If `out_ptr` is null or `out_cap` is too small, writes the required byte length into `*out_len`
/// and returns `ECDC_BUFFER_TOO_SMALL`.
#[no_mangle]
pub unsafe extern "C" fn ecdc_encode_histogram(
    codec: *const EcdcCodec,
    in_ptr: *const u8,
    in_len: usize,
    format: EcdcHistogramFormat,
    out_ptr: *mut u8,
    out_cap: usize,
    out_len: *mut usize,
) -> EcdcStatus {
    if codec.is_null() || out_len.is_null() || (in_ptr.is_null() && in_len > 0) {
        return EcdcStatus::NullPointer;
    }
    let input = if in_len == 0 {
        &[]
    } else {
        slice::from_raw_parts(in_ptr, in_len)
    };

    let fmt = match format {
        EcdcHistogramFormat::Json => HistogramFormat::Json,
        EcdcHistogramFormat::Txt => HistogramFormat::Txt,
        EcdcHistogramFormat::Svg => HistogramFormat::Svg,
    };

    let inner = &(*codec).inner;
    let hist = match inner.alphabet() {
        AlphabetKind::Bytes => inner.encode_bytes_histogram(input),
        AlphabetKind::Utf8 => match core::str::from_utf8(input) {
            Ok(s) => inner.encode_str_histogram(s),
            Err(_) => return EcdcStatus::InvalidSymbol,
        },
        AlphabetKind::Tokens { .. } => return EcdcStatus::InvalidConfig,
        AlphabetKind::Words { .. } => inner.encode_words_histogram(input),
    };

    match hist {
        Ok(h) => {
            let rendered = h.render(fmt);
            let bytes = rendered.as_bytes();
            *out_len = bytes.len();
            if out_ptr.is_null() || out_cap < bytes.len() {
                return EcdcStatus::BufferTooSmall;
            }
            if !bytes.is_empty() {
                slice::from_raw_parts_mut(out_ptr, bytes.len()).copy_from_slice(bytes);
            }
            EcdcStatus::Ok
        }
        Err(e) => map_err(e),
    }
}

// ---------------------------------------------------------------------------
// Interleaved Composite Codec (`.ecic` v1/v2 with optional orthogonal LZ77)
// ---------------------------------------------------------------------------

/// Loads a serialized `.ecic` interleaved codec bundle (v1 or v2 with orthogonal LZ77).
/// Caller owns the returned handle and must free it with `ecdc_interleaved_free`.
#[no_mangle]
pub unsafe extern "C" fn ecdc_interleaved_load(
    buf_ptr: *const u8,
    buf_len: usize,
    out_codec: *mut *mut EcdcInterleaved,
) -> EcdcStatus {
    if out_codec.is_null() || buf_ptr.is_null() || buf_len == 0 {
        return EcdcStatus::NullPointer;
    }
    let data = slice::from_raw_parts(buf_ptr, buf_len);
    match InterleavedCodec::from_bytes(data) {
        Ok(inner) => {
            *out_codec = Box::into_raw(Box::new(EcdcInterleaved { inner }));
            EcdcStatus::Ok
        }
        Err(e) => map_err(e),
    }
}

/// Frees an `EcdcInterleaved` handle allocated by `ecdc_interleaved_load`.
#[no_mangle]
pub unsafe extern "C" fn ecdc_interleaved_free(codec: *mut EcdcInterleaved) {
    if !codec.is_null() {
        drop(Box::from_raw(codec));
    }
}

/// Encodes a byte slice in EOS-delimited mode using an `EcdcInterleaved` bundle.
#[no_mangle]
pub unsafe extern "C" fn ecdc_interleaved_encode_eos(
    codec: *const EcdcInterleaved,
    in_ptr: *const u8,
    in_len: usize,
    out_ptr: *mut u8,
    out_cap: usize,
    out_len: *mut usize,
) -> EcdcStatus {
    if codec.is_null() || out_len.is_null() || (in_ptr.is_null() && in_len > 0) {
        return EcdcStatus::NullPointer;
    }
    let input = if in_len == 0 {
        &[]
    } else {
        slice::from_raw_parts(in_ptr, in_len)
    };
    match (*codec).inner.encode_bytes_eos(input) {
        Ok(encoded) => {
            *out_len = encoded.len();
            if out_ptr.is_null() || out_cap < encoded.len() {
                return EcdcStatus::BufferTooSmall;
            }
            if !encoded.is_empty() {
                slice::from_raw_parts_mut(out_ptr, encoded.len()).copy_from_slice(&encoded);
            }
            EcdcStatus::Ok
        }
        Err(e) => map_err(e),
    }
}

/// Decodes an EOS-delimited byte stream using an `EcdcInterleaved` bundle.
#[no_mangle]
pub unsafe extern "C" fn ecdc_interleaved_decode_eos(
    codec: *const EcdcInterleaved,
    in_ptr: *const u8,
    in_len: usize,
    out_ptr: *mut u8,
    out_cap: usize,
    out_len: *mut usize,
) -> EcdcStatus {
    if codec.is_null() || out_len.is_null() || (in_ptr.is_null() && in_len > 0) {
        return EcdcStatus::NullPointer;
    }
    let encoded = if in_len == 0 {
        &[]
    } else {
        slice::from_raw_parts(in_ptr, in_len)
    };
    match (*codec).inner.decode_bytes_eos(encoded) {
        Ok(decoded) => {
            *out_len = decoded.len();
            if out_ptr.is_null() || out_cap < decoded.len() {
                return EcdcStatus::BufferTooSmall;
            }
            if !decoded.is_empty() {
                slice::from_raw_parts_mut(out_ptr, decoded.len()).copy_from_slice(&decoded);
            }
            EcdcStatus::Ok
        }
        Err(e) => map_err(e),
    }
}

/// Encodes a byte slice with the `#![no_std]` heterogeneous logistic `ContextMixerCodec` + SSE.
#[no_mangle]
pub unsafe extern "C" fn ecdc_context_mixer_encode(
    in_ptr: *const u8,
    in_len: usize,
    table_bits: u8,
    match_window_bits: u8,
    out_ptr: *mut u8,
    out_cap: usize,
    out_len: *mut usize,
) -> EcdcStatus {
    if out_len.is_null() || (in_ptr.is_null() && in_len > 0) {
        return EcdcStatus::NullPointer;
    }
    let cfg = entropy_codec::ContextMixerConfig {
        table_bits,
        match_window_bits,
    };
    let codec = match entropy_codec::ContextMixerCodec::new(cfg) {
        Ok(c) => c,
        Err(e) => return map_err(e),
    };
    let input = if in_len == 0 {
        &[]
    } else {
        slice::from_raw_parts(in_ptr, in_len)
    };
    match codec.encode_bytes(input) {
        Ok(enc) => {
            *out_len = enc.len();
            if out_ptr.is_null() || out_cap < enc.len() {
                return EcdcStatus::BufferTooSmall;
            }
            if !enc.is_empty() {
                slice::from_raw_parts_mut(out_ptr, enc.len()).copy_from_slice(&enc);
            }
            EcdcStatus::Ok
        }
        Err(e) => map_err(e),
    }
}

/// Decodes a byte slice produced by `ecdc_context_mixer_encode`.
#[no_mangle]
pub unsafe extern "C" fn ecdc_context_mixer_decode(
    in_ptr: *const u8,
    in_len: usize,
    table_bits: u8,
    match_window_bits: u8,
    out_ptr: *mut u8,
    out_cap: usize,
    out_len: *mut usize,
) -> EcdcStatus {
    if out_len.is_null() || (in_ptr.is_null() && in_len > 0) {
        return EcdcStatus::NullPointer;
    }
    let cfg = entropy_codec::ContextMixerConfig {
        table_bits,
        match_window_bits,
    };
    let codec = match entropy_codec::ContextMixerCodec::new(cfg) {
        Ok(c) => c,
        Err(e) => return map_err(e),
    };
    let encoded = if in_len == 0 {
        &[]
    } else {
        slice::from_raw_parts(in_ptr, in_len)
    };
    match codec.decode_bytes(encoded) {
        Ok(dec) => {
            *out_len = dec.len();
            if out_ptr.is_null() || out_cap < dec.len() {
                return EcdcStatus::BufferTooSmall;
            }
            if !dec.is_empty() {
                slice::from_raw_parts_mut(out_ptr, dec.len()).copy_from_slice(&dec);
            }
            EcdcStatus::Ok
        }
        Err(e) => map_err(e),
    }
}
