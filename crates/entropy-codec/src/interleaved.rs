//! Binary & $K$-way Cyclic Interleaved Codecs.
//!
//! Composes $K \ge 2$ compatible [`CompiledCodec`] instances sharing the same input
//! tokenizer / [`AlphabetKind`] into a single composite codec using a length-prefixed
//! cyclic progression ($C_0 \to C_1 \to \dots \to C_{K-1} \to C_0 \to \dots$).
//!
//! - For $K = 2$ (binary interleaving), switching codecs costs **zero** codec-ID bits.
//! - For $K > 2$, skipping an inactive codec in the cycle emits a 1-bit zero-length segment.
//! - The encoder emits a switch only when the competing codec's net bit savings exceed the
//!   framing/skip/flush overhead.

use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

use crate::alphabet::{AlphabetKind, WordSlices};
use crate::archive::{decode_varint, encode_varint};
use crate::arith::{
    decode_symbol_bit_arith, decode_symbol_range, decode_word_bit_arith, decode_word_range,
    encode_symbol_bit_arith, encode_symbol_range, encode_word_bit_arith, encode_word_range,
    BitArithDecoder, BitArithEncoder, RangeDecoder, RangeEncoder,
};
use crate::bits::{BitReader, BitWriter};
use crate::code::CodeStrategy;
use crate::codec::{CodecBackend, CompiledCodec, Framing};
use crate::error::CodecError;
use crate::format::crc32;
use crate::lz77::{
    decode_match_params, encode_match_params, match_params_bit_len, Lz77Config, SymLz77Matcher,
};

/// Magic header for serialized interleaved codec bundles (`.ecic`).
pub const ECIC_MAGIC: &[u8; 4] = b"ECIC";
/// Base `.ecic` binary format version (no orthogonal LZ77).
pub const ECIC_VERSION: u8 = 1;
/// Extended `.ecic` binary format version (includes optional orthogonal LZ77 configuration).
pub const ECIC_VERSION_V2: u8 = 2;
/// Default Exp-Golomb order `k` for segment length prefixes.
pub const DEFAULT_LENGTH_GOLOMB_K: u8 = 4;
/// Maximum supported Exp-Golomb order `k`.
pub const MAX_LENGTH_GOLOMB_K: u8 = 16;

/// Context-tracking policy across interleaved codec switches.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InterleaveContextPolicy {
    /// Advance all codecs' Markov states on every symbol so handoffs start with warm context.
    Lockstep,
    /// Freeze inactive codecs' states while another codec is active and resume on their next turn.
    ResumeOwn,
    /// Reset the active codec to root state `0` at the start of every segment.
    ResetPerSegment,
}

impl Default for InterleaveContextPolicy {
    fn default() -> Self {
        InterleaveContextPolicy::Lockstep
    }
}

/// Configuration for [`InterleavedCodec`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct InterleavedConfig {
    /// Framing mode (`LengthDeclared` or `EosDelimited`).
    pub framing: Framing,
    /// Context-tracking policy across switches.
    pub context_policy: InterleaveContextPolicy,
    /// Exp-Golomb order `k` (`0..=16`, default `4`) for bit-level segment length prefixes.
    pub length_golomb_k: u8,
    /// Optional lookahead window in symbols for streaming hysteresis encoding.
    /// `None` (default) uses full-buffer Viterbi dynamic programming with exact merge refinement.
    pub lookahead_window: Option<usize>,
    /// Optional orthogonal LZ77 sliding-window layer ahead of the scheduled-interleave encoder.
    /// Matches use a single shared window; only literal fallthroughs invoke the interleaved coder.
    pub lz77: Option<Lz77Config>,
}

impl Default for InterleavedConfig {
    fn default() -> Self {
        Self {
            framing: Framing::LengthDeclared,
            context_policy: InterleaveContextPolicy::Lockstep,
            length_golomb_k: DEFAULT_LENGTH_GOLOMB_K,
            lookahead_window: None,
            lz77: None,
        }
    }
}

impl InterleavedConfig {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn with_framing(mut self, framing: Framing) -> Self {
        self.framing = framing;
        self
    }

    pub fn with_context_policy(mut self, policy: InterleaveContextPolicy) -> Self {
        self.context_policy = policy;
        self
    }

    pub fn with_length_golomb_k(mut self, k: u8) -> Self {
        self.length_golomb_k = k;
        self
    }

    pub fn with_lookahead_window(mut self, window: Option<usize>) -> Self {
        self.lookahead_window = window;
        self
    }

    pub fn with_lz77(mut self, lz77: Option<Lz77Config>) -> Self {
        self.lz77 = lz77;
        self
    }
}

/// Attribution record for a single non-empty segment in an interleaved encoding.
#[derive(Debug, Clone, PartialEq)]
pub struct InterleavedSegment {
    /// Index of the winning codec (`0..K`).
    pub codec_index: usize,
    /// Starting symbol index in the input stream.
    pub symbol_start: usize,
    /// Number of symbols encoded by this codec in this segment.
    pub symbol_len: usize,
    /// Estimated payload bit cost of the symbols in this segment.
    pub payload_bits: f64,
    /// Framing overhead in bits (cyclic skip bits + length-prefix bits + flush penalty).
    pub overhead_bits: usize,
}

/// Full segmentation & efficiency trace produced by [`InterleavedCodec::trace_bytes`] and siblings.
#[derive(Debug, Clone, PartialEq)]
pub struct InterleavedTrace {
    pub segments: Vec<InterleavedSegment>,
    pub total_symbols: usize,
    /// Actual encoded output size in bytes.
    pub encoded_bytes: usize,
    /// Number of symbols assigned to each codec (`len == K`).
    pub codec_symbol_counts: Vec<usize>,
    /// Baseline bit cost of encoding the entire input with each single codec alone (`len == K`).
    pub single_codec_bits: Vec<f64>,
    /// Number of codec switches (`segments.len().saturating_sub(1)`).
    pub switches: usize,
}

/// Internal wire encoding mode automatically selected from constituent codecs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum WireMode {
    /// All codecs are prefix-free without LZ77: single continuous `BitWriter`/`BitReader`.
    PrefixContinuous,
    /// All codecs are `Range` without LZ77: single continuous `RangeEncoder`/`RangeDecoder`.
    RangeContinuous,
    /// All codecs are `Arithmetic` without LZ77: single continuous `BitArithEncoder`/`BitArithDecoder`.
    ArithContinuous,
    /// Heterogeneous backends, Neural, or LZ77: byte-framed per-segment payloads.
    MixedFramed,
}

/// A composite codec that cyclically interleaves $K \ge 2$ compatible [`CompiledCodec`]s.
#[derive(Debug, Clone)]
pub struct InterleavedCodec {
    codecs: Vec<CompiledCodec>,
    config: InterleavedConfig,
    alphabet: AlphabetKind,
    wire_mode: WireMode,
}

/// Internal planned segment before writing.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct PlannedSegment {
    codec_idx: usize,
    start: usize,
    len: usize,
}

/// Bit-level length-prefix sink abstraction shared by Prefix, Range, and Arithmetic engines.
trait LengthBitSink {
    fn put_bits(&mut self, val: u32, nbits: u8) -> Result<(), CodecError>;
}

/// Bit-level length-prefix source abstraction shared by Prefix, Range, and Arithmetic engines.
trait LengthBitSource {
    fn get_bits(&mut self, nbits: u8) -> Result<u32, CodecError>;
}

impl LengthBitSink for BitWriter {
    #[inline]
    fn put_bits(&mut self, val: u32, nbits: u8) -> Result<(), CodecError> {
        self.write_bits(val, nbits);
        Ok(())
    }
}

impl<'a> LengthBitSource for BitReader<'a> {
    #[inline]
    fn get_bits(&mut self, nbits: u8) -> Result<u32, CodecError> {
        self.read_bits(nbits)
    }
}

struct RangeLengthSink<'a> {
    enc: &'a mut RangeEncoder,
    out: &'a mut Vec<u8>,
}

impl<'a> LengthBitSink for RangeLengthSink<'a> {
    #[inline]
    fn put_bits(&mut self, val: u32, nbits: u8) -> Result<(), CodecError> {
        self.enc.encode_uniform_bits(val, nbits, self.out)
    }
}

struct RangeLengthSource<'a, 'b> {
    dec: &'a mut RangeDecoder<'b>,
}

impl<'a, 'b> LengthBitSource for RangeLengthSource<'a, 'b> {
    #[inline]
    fn get_bits(&mut self, nbits: u8) -> Result<u32, CodecError> {
        Ok(self.dec.decode_uniform_bits(nbits))
    }
}

struct ArithLengthSink<'a> {
    enc: &'a mut BitArithEncoder,
    out: &'a mut BitWriter,
}

impl<'a> LengthBitSink for ArithLengthSink<'a> {
    #[inline]
    fn put_bits(&mut self, val: u32, nbits: u8) -> Result<(), CodecError> {
        self.enc.encode_uniform_bits(val, nbits, self.out)
    }
}

struct ArithLengthSource<'a, 'b> {
    dec: &'a mut BitArithDecoder<'b>,
}

impl<'a, 'b> LengthBitSource for ArithLengthSource<'a, 'b> {
    #[inline]
    fn get_bits(&mut self, nbits: u8) -> Result<u32, CodecError> {
        Ok(self.dec.decode_uniform_bits(nbits))
    }
}

/// Exact bit length of encoding `len` with 1-bit zero flag + Exp-Golomb order `k`.
#[inline]
pub fn length_prefix_bits(len: usize, k: u8) -> usize {
    if len == 0 {
        return 1;
    }
    let n = (len - 1) as u64;
    let val = n + (1u64 << k);
    let m = (63 - val.leading_zeros()) as usize;
    2 + 2 * m - (k as usize)
}

/// Writes `len` using 1-bit skip flag (`0` for 0, `1` + Exp-Golomb-$k(len - 1)$ for `len >= 1`).
fn write_length_prefix<S: LengthBitSink>(
    sink: &mut S,
    len: usize,
    k: u8,
) -> Result<(), CodecError> {
    if len == 0 {
        return sink.put_bits(0, 1);
    }
    sink.put_bits(1, 1)?;
    let n = (len - 1) as u64;
    let val = n + (1u64 << k);
    let m = (63 - val.leading_zeros()) as u8;
    let q = m - k;
    // Write `q` zero bits one bit at a time so Arithmetic/Range sub-intervals
    // match `read_length_prefix`'s 1-bit-at-a-time unary loop identically.
    for _ in 0..q {
        sink.put_bits(0, 1)?;
    }
    // Write leading 1 bit + `m` payload bits (total `m + 1` bits = `val`)
    sink.put_bits(1, 1)?;
    let mut rem_bits = m;
    while rem_bits > 0 {
        let chunk = rem_bits.min(16);
        rem_bits -= chunk;
        let bits = ((val >> rem_bits) & ((1u64 << chunk) - 1)) as u32;
        sink.put_bits(bits, chunk)?;
    }
    Ok(())
}

/// Reads a segment length encoded by [`write_length_prefix`].
fn read_length_prefix<S: LengthBitSource>(src: &mut S, k: u8) -> Result<usize, CodecError> {
    let non_zero = src.get_bits(1)?;
    if non_zero == 0 {
        return Ok(0);
    }
    let mut q: u8 = 0;
    loop {
        let bit = src.get_bits(1)?;
        if bit == 1 {
            break;
        }
        q = q.checked_add(1).ok_or(CodecError::InvalidCodeword)?;
        if q > 32 {
            return Err(CodecError::InvalidCodeword);
        }
    }
    let m = q + k;
    if m > 48 {
        return Err(CodecError::InvalidCodeword);
    }
    let mut rem: u64 = 0;
    let mut rem_bits = m;
    while rem_bits > 0 {
        let chunk = rem_bits.min(16);
        let bits = src.get_bits(chunk)? as u64;
        rem = (rem << chunk) | bits;
        rem_bits -= chunk;
    }
    let val = (1u64 << m) | rem;
    let n = val
        .checked_sub(1u64 << k)
        .ok_or(CodecError::InvalidCodeword)?;
    usize::try_from(n + 1).map_err(|_| CodecError::InvalidCodeword)
}

#[inline]
fn cyclic_skips(prev: usize, next: usize, k: usize) -> usize {
    debug_assert!(prev < k && next < k && prev != next);
    (next + k - prev - 1) % k
}

fn alphabets_compatible(a: AlphabetKind, b: AlphabetKind) -> bool {
    match (a, b) {
        (AlphabetKind::Bytes, AlphabetKind::Bytes) => true,
        (AlphabetKind::Utf8, AlphabetKind::Utf8) => true,
        (
            AlphabetKind::Tokens { vocab_size: va },
            AlphabetKind::Tokens { vocab_size: vb },
        ) => va == vb,
        (AlphabetKind::Words { .. }, AlphabetKind::Words { .. }) => true,
        _ => false,
    }
}

fn determine_wire_mode(codecs: &[CompiledCodec]) -> WireMode {
    let any_lz77 = codecs.iter().any(|c| c.lz77.is_some());
    if any_lz77 {
        return WireMode::MixedFramed;
    }
    if codecs
        .iter()
        .all(|c| matches!(c.backend, CodecBackend::Prefix(_)))
    {
        return WireMode::PrefixContinuous;
    }
    if codecs.iter().all(|c| c.strategy == CodeStrategy::Range) {
        return WireMode::RangeContinuous;
    }
    if codecs
        .iter()
        .all(|c| c.strategy == CodeStrategy::Arithmetic)
    {
        return WireMode::ArithContinuous;
    }
    WireMode::MixedFramed
}

impl InterleavedCodec {
    /// Creates a new cyclic interleaved codec from $K \ge 2$ compatible constituent codecs.
    ///
    /// All codecs must share the same input alphabet / tokenizer (`Bytes`, `Utf8`, `Tokens`
    /// with identical `vocab_size`, or `Words`).
    pub fn new(
        codecs: Vec<CompiledCodec>,
        config: InterleavedConfig,
    ) -> Result<Self, CodecError> {
        if codecs.len() < 2 {
            return Err(CodecError::InvalidConfig(
                "InterleavedCodec requires at least 2 codecs",
            ));
        }
        if codecs.len() > 255 {
            return Err(CodecError::InvalidConfig(
                "InterleavedCodec supports at most 255 codecs",
            ));
        }
        if config.length_golomb_k > MAX_LENGTH_GOLOMB_K {
            return Err(CodecError::InvalidConfig(
                "length_golomb_k must be in 0..=16",
            ));
        }
        if let Some(w) = config.lookahead_window {
            if w == 0 {
                return Err(CodecError::InvalidConfig(
                    "lookahead_window must be >= 1 when specified",
                ));
            }
        }
        if let Some(ref lz) = config.lz77 {
            lz.validate()?;
        }
        let alphabet = codecs[0].alphabet;
        for c in &codecs[1..] {
            if !alphabets_compatible(alphabet, c.alphabet) {
                return Err(CodecError::InvalidConfig(
                    "all interleaved codecs must share the same input alphabet/tokenizer",
                ));
            }
        }
        let wire_mode = determine_wire_mode(&codecs);
        Ok(Self {
            codecs,
            config,
            alphabet,
            wire_mode,
        })
    }

    /// Constituent codecs in fixed cyclic order $C_0, C_1, \dots, C_{K-1}$.
    #[inline]
    pub fn codecs(&self) -> &[CompiledCodec] {
        &self.codecs
    }

    /// Number of constituent codecs $K$.
    #[inline]
    pub fn num_codecs(&self) -> usize {
        self.codecs.len()
    }

    /// Shared input alphabet.
    #[inline]
    pub fn alphabet(&self) -> AlphabetKind {
        self.alphabet
    }

    /// Configuration of this interleaved codec.
    #[inline]
    pub fn config(&self) -> &InterleavedConfig {
        &self.config
    }

    /// Interleaved codecs are never lexicographically sort-preserving.
    #[inline]
    pub fn is_sort_preserving(&self) -> bool {
        false
    }

    /// Serializes this interleaved codec bundle into the `.ecic` binary format with CRC-32.
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(64 + self.codecs.len() * 1024);
        out.extend_from_slice(ECIC_MAGIC);
        let version = if self.config.lz77.is_some() {
            ECIC_VERSION_V2
        } else {
            ECIC_VERSION
        };
        out.push(version);
        let eos_bit = if self.config.framing == Framing::EosDelimited {
            1u8
        } else {
            0u8
        };
        let policy_bits = match self.config.context_policy {
            InterleaveContextPolicy::Lockstep => 0u8,
            InterleaveContextPolicy::ResumeOwn => 1u8,
            InterleaveContextPolicy::ResetPerSegment => 2u8,
        };
        let lz_bit = if self.config.lz77.is_some() { 1u8 << 3 } else { 0u8 };
        let flags = eos_bit | (policy_bits << 1) | lz_bit;
        out.push(flags);
        out.push(self.config.length_golomb_k);
        out.push(self.codecs.len() as u8);
        let lookahead_u32 = self
            .config
            .lookahead_window
            .map(|w| w.min(u32::MAX as usize) as u32)
            .unwrap_or(0);
        out.extend_from_slice(&lookahead_u32.to_le_bytes());

        if let Some(ref lz) = self.config.lz77 {
            out.extend_from_slice(&lz.window_size.to_le_bytes());
            out.extend_from_slice(&lz.min_match.to_le_bytes());
            out.extend_from_slice(&lz.max_match.to_le_bytes());
            out.extend_from_slice(&lz.max_chain.to_le_bytes());
            out.push(if lz.lazy_match { 1u8 } else { 0u8 });
        }

        for c in &self.codecs {
            let bytes = c.to_bytes();
            out.extend_from_slice(&(bytes.len() as u32).to_le_bytes());
            out.extend_from_slice(&bytes);
        }

        let checksum = crc32(&out);
        out.extend_from_slice(&checksum.to_le_bytes());
        out
    }

    /// Deserializes an `.ecic` interleaved codec bundle, verifying magic, version, and CRC-32.
    pub fn from_bytes(data: &[u8]) -> Result<Self, CodecError> {
        if data.len() < 16 {
            return Err(CodecError::InvalidFormat("truncated .ecic header"));
        }
        if &data[0..4] != ECIC_MAGIC {
            return Err(CodecError::InvalidFormat("bad .ecic magic"));
        }
        let version = data[4];
        if version != ECIC_VERSION && version != ECIC_VERSION_V2 {
            return Err(CodecError::InvalidFormat("unsupported .ecic version"));
        }
        let payload = &data[..data.len() - 4];
        let expected_crc =
            u32::from_le_bytes([data[data.len() - 4], data[data.len() - 3], data[data.len() - 2], data[data.len() - 1]]);
        if crc32(payload) != expected_crc {
            return Err(CodecError::InvalidFormat(".ecic CRC-32 mismatch"));
        }

        let flags = data[5];
        let framing = if flags & 1 != 0 {
            Framing::EosDelimited
        } else {
            Framing::LengthDeclared
        };
        let context_policy = match (flags >> 1) & 0x03 {
            0 => InterleaveContextPolicy::Lockstep,
            1 => InterleaveContextPolicy::ResumeOwn,
            2 => InterleaveContextPolicy::ResetPerSegment,
            _ => return Err(CodecError::InvalidFormat("invalid .ecic context policy")),
        };
        let has_lz77 = version >= ECIC_VERSION_V2 && (flags & (1u8 << 3)) != 0;
        let length_golomb_k = data[6];
        let num_codecs = data[7] as usize;
        if num_codecs < 2 {
            return Err(CodecError::InvalidFormat(
                ".ecic must contain at least 2 codecs",
            ));
        }
        let lookahead_u32 = u32::from_le_bytes([data[8], data[9], data[10], data[11]]);
        let lookahead_window = if lookahead_u32 == 0 {
            None
        } else {
            Some(lookahead_u32 as usize)
        };

        let mut pos = 12usize;
        let lz77 = if has_lz77 {
            if pos + 11 > payload.len() {
                return Err(CodecError::InvalidFormat("truncated .ecic lz77 config"));
            }
            let window_size = u32::from_le_bytes([
                payload[pos],
                payload[pos + 1],
                payload[pos + 2],
                payload[pos + 3],
            ]);
            let min_match = u16::from_le_bytes([payload[pos + 4], payload[pos + 5]]);
            let max_match = u16::from_le_bytes([payload[pos + 6], payload[pos + 7]]);
            let max_chain = u16::from_le_bytes([payload[pos + 8], payload[pos + 9]]);
            let lazy_match = payload[pos + 10] != 0;
            pos += 11;
            Some(Lz77Config {
                window_size,
                min_match,
                max_match,
                max_chain,
                lazy_match,
            })
        } else {
            None
        };

        let mut codecs = Vec::with_capacity(num_codecs);
        for _ in 0..num_codecs {
            if pos + 4 > payload.len() {
                return Err(CodecError::InvalidFormat("truncated .ecic codec length"));
            }
            let len = u32::from_le_bytes([
                payload[pos],
                payload[pos + 1],
                payload[pos + 2],
                payload[pos + 3],
            ]) as usize;
            pos += 4;
            if pos + len > payload.len() {
                return Err(CodecError::InvalidFormat("truncated .ecic codec payload"));
            }
            let codec = CompiledCodec::from_bytes(&payload[pos..pos + len])?;
            pos += len;
            codecs.push(codec);
        }
        if pos != payload.len() {
            return Err(CodecError::InvalidFormat("trailing bytes in .ecic payload"));
        }

        let config = InterleavedConfig {
            framing,
            context_policy,
            length_golomb_k,
            lookahead_window,
            lz77,
        };
        Self::new(codecs, config)
    }

    // -------------------------------------------------------------------------
    // Cost Matrix & Segmentation (Viterbi DP + Streaming Hysteresis)
    // -------------------------------------------------------------------------

    #[inline]
    fn skip_bit_cost(&self) -> f64 {
        match self.wire_mode {
            WireMode::MixedFramed => 8.0,
            _ => 1.0,
        }
    }

    #[inline]
    fn flush_penalty_bits(&self) -> f64 {
        match self.wire_mode {
            WireMode::MixedFramed => 24.0,
            _ => 0.0,
        }
    }

    #[inline]
    fn segment_len_cost_bits(&self, len: usize) -> usize {
        match self.wire_mode {
            WireMode::MixedFramed => {
                // varint(len) + ~1-2 bytes for byte_len varint
                let mut tmp = Vec::with_capacity(10);
                encode_varint(len as u64, &mut tmp);
                tmp.len() * 8
            }
            _ => length_prefix_bits(len, self.config.length_golomb_k),
        }
    }

    fn compute_symbol_costs(&self, syms: &[u32]) -> Result<Vec<Vec<f64>>, CodecError> {
        let k = self.codecs.len();
        let n = syms.len();
        let mut costs = vec![Vec::with_capacity(n); k];
        for (ci, codec) in self.codecs.iter().enumerate() {
            let mut state = 0u32;
            let row = &mut costs[ci];
            for &sym in syms {
                let (bits, next_state) = codec.symbol_surprisal(state, sym)?;
                row.push(bits);
                state = next_state;
            }
        }
        Ok(costs)
    }

    fn compute_word_costs(&self, words: &[&[u8]]) -> Result<Vec<Vec<f64>>, CodecError> {
        let k = self.codecs.len();
        let n = words.len();
        let mut costs = vec![Vec::with_capacity(n); k];
        for (ci, codec) in self.codecs.iter().enumerate() {
            let mut state = 0u32;
            let row = &mut costs[ci];
            for &w in words {
                let (bits, next_state, _) = codec.word_surprisal(state, w)?;
                row.push(bits);
                state = next_state;
            }
        }
        Ok(costs)
    }

    fn plan_segments(&self, costs: &[Vec<f64>]) -> Vec<PlannedSegment> {
        let k = self.codecs.len();
        let n = if k > 0 { costs[0].len() } else { 0 };
        if n == 0 {
            return Vec::new();
        }
        let mut segments = if let Some(window) = self.config.lookahead_window {
            self.plan_streaming_hysteresis(costs, window)
        } else {
            self.plan_viterbi_dp(costs)
        };
        segments = self.refine_and_check_single(costs, segments);
        segments
    }

    fn plan_viterbi_dp(&self, costs: &[Vec<f64>]) -> Vec<PlannedSegment> {
        let k = self.codecs.len();
        let n = costs[0].len();
        let skip_cost = self.skip_bit_cost();
        let lambda = self.segment_len_cost_bits(32) as f64 + self.flush_penalty_bits();

        let mut dp_prev = vec![0.0f64; k];
        let mut dp_curr = vec![0.0f64; k];
        let mut back = vec![0u8; n * k];

        for c in 0..k {
            dp_prev[c] = (c as f64) * skip_cost + lambda + costs[c][0];
            back[c] = c as u8;
        }

        for i in 1..n {
            for c in 0..k {
                let mut best_cost = dp_prev[c];
                let mut best_p = c;
                for p in 0..k {
                    if p == c {
                        continue;
                    }
                    let sw = lambda + (cyclic_skips(p, c, k) as f64) * skip_cost;
                    let cand = dp_prev[p] + sw;
                    if cand < best_cost {
                        best_cost = cand;
                        best_p = p;
                    }
                }
                dp_curr[c] = best_cost + costs[c][i];
                back[i * k + c] = best_p as u8;
            }
            core::mem::swap(&mut dp_prev, &mut dp_curr);
        }

        // Backtrack from best final codec
        let mut best_c = 0usize;
        for c in 1..k {
            if dp_prev[c] < dp_prev[best_c] {
                best_c = c;
            }
        }

        let mut assignment = vec![0u8; n];
        let mut cur = best_c;
        for i in (0..n).rev() {
            assignment[i] = cur as u8;
            cur = back[i * k + cur] as usize;
        }

        // Coalesce contiguous runs
        let mut segments = Vec::new();
        let mut start = 0usize;
        while start < n {
            let ci = assignment[start] as usize;
            let mut end = start + 1;
            while end < n && assignment[end] as usize == ci {
                end += 1;
            }
            segments.push(PlannedSegment {
                codec_idx: ci,
                start,
                len: end - start,
            });
            start = end;
        }
        segments
    }

    fn plan_streaming_hysteresis(&self, costs: &[Vec<f64>], window: usize) -> Vec<PlannedSegment> {
        let k = self.codecs.len();
        let n = costs[0].len();
        let skip_cost = self.skip_bit_cost();
        let flush_pen = self.flush_penalty_bits();

        // Choose initial active codec over the first min(window, n) symbols
        let init_end = n.min(window);
        let mut active = 0usize;
        let mut best_init = f64::INFINITY;
        for c in 0..k {
            let mut sum = (c as f64) * skip_cost + self.segment_len_cost_bits(init_end) as f64;
            for i in 0..init_end {
                sum += costs[c][i];
            }
            if sum < best_init {
                best_init = sum;
                active = c;
            }
        }

        let mut segments: Vec<PlannedSegment> = Vec::new();
        let mut seg_start = 0usize;
        let mut split_pos = vec![0usize; k];
        let mut advantage = vec![0.0f64; k];

        let mut i = 0usize;
        while i < n {
            let mut triggered: Option<(usize, usize)> = None;
            let mut best_margin = 0.0f64;

            for b in 0..k {
                if b == active {
                    continue;
                }
                let diff = costs[active][i] - costs[b][i];
                advantage[b] += diff;
                if advantage[b] <= 0.0 {
                    advantage[b] = 0.0;
                    split_pos[b] = i + 1;
                    continue;
                }
                // Cap lookahead span to `window`
                if i + 1 - split_pos[b] > window {
                    // Slide split_pos forward by 1 and subtract old diff
                    let old_idx = split_pos[b];
                    advantage[b] -= costs[active][old_idx] - costs[b][old_idx];
                    split_pos[b] += 1;
                    if advantage[b] <= 0.0 {
                        advantage[b] = 0.0;
                        split_pos[b] = i + 1;
                        continue;
                    }
                }
                let run_len = i + 1 - split_pos[b];
                let thresh = (cyclic_skips(active, b, k) as f64) * skip_cost
                    + self.segment_len_cost_bits(run_len) as f64
                    + flush_pen;
                let margin = advantage[b] - thresh;
                if margin > best_margin {
                    best_margin = margin;
                    triggered = Some((b, split_pos[b]));
                }
            }

            if let Some((next_codec, sp)) = triggered {
                if sp > seg_start {
                    segments.push(PlannedSegment {
                        codec_idx: active,
                        start: seg_start,
                        len: sp - seg_start,
                    });
                }
                active = next_codec;
                seg_start = sp;
                for c in 0..k {
                    advantage[c] = 0.0;
                    split_pos[c] = sp;
                }
                // Re-scan from `sp` so the new active codec's advantages are accurate
                i = sp;
                continue;
            }
            i += 1;
        }

        if seg_start < n {
            segments.push(PlannedSegment {
                codec_idx: active,
                start: seg_start,
                len: n - seg_start,
            });
        }
        segments
    }

    fn total_plan_cost(&self, costs: &[Vec<f64>], segments: &[PlannedSegment]) -> f64 {
        let k = self.codecs.len();
        let skip_cost = self.skip_bit_cost();
        let flush_pen = self.flush_penalty_bits();
        let mut total = 0.0f64;
        for (idx, seg) in segments.iter().enumerate() {
            let skips = if idx == 0 {
                seg.codec_idx
            } else {
                cyclic_skips(segments[idx - 1].codec_idx, seg.codec_idx, k)
            };
            total += (skips as f64) * skip_cost
                + self.segment_len_cost_bits(seg.len) as f64
                + flush_pen;
            let row = &costs[seg.codec_idx];
            for i in seg.start..seg.start + seg.len {
                total += row[i];
            }
        }
        total
    }

    fn refine_and_check_single(
        &self,
        costs: &[Vec<f64>],
        mut segments: Vec<PlannedSegment>,
    ) -> Vec<PlannedSegment> {
        let k = self.codecs.len();
        let n = costs[0].len();
        if segments.len() <= 1 {
            return segments;
        }

        // Greedy merge refinement pass: eliminate any segment whose removal improves exact cost
        let mut improved = true;
        while improved && segments.len() > 1 {
            improved = false;
            let base_cost = self.total_plan_cost(costs, &segments);
            let mut best_cost = base_cost;
            let mut best_candidate: Option<Vec<PlannedSegment>> = None;

            for m in 0..segments.len() {
                // Try absorbing segment `m` into left neighbor `m - 1`
                if m > 0 {
                    let mut cand = segments.clone();
                    let absorbed_len = cand[m].len;
                    cand[m - 1].len += absorbed_len;
                    cand.remove(m);
                    Self::coalesce_adjacent(&mut cand);
                    let c = self.total_plan_cost(costs, &cand);
                    if c + 1e-9 < best_cost {
                        best_cost = c;
                        best_candidate = Some(cand);
                    }
                }
                // Try absorbing segment `m` into right neighbor `m + 1`
                if m + 1 < segments.len() {
                    let mut cand = segments.clone();
                    let absorbed_start = cand[m].start;
                    let absorbed_len = cand[m].len;
                    cand[m + 1].start = absorbed_start;
                    cand[m + 1].len += absorbed_len;
                    cand.remove(m);
                    Self::coalesce_adjacent(&mut cand);
                    let c = self.total_plan_cost(costs, &cand);
                    if c + 1e-9 < best_cost {
                        best_cost = c;
                        best_candidate = Some(cand);
                    }
                }
            }

            if let Some(cand) = best_candidate {
                segments = cand;
                improved = true;
            }
        }

        // Single-codec non-degradation guarantee
        let segmented_cost = self.total_plan_cost(costs, &segments);
        let mut best_single_idx = 0usize;
        let mut best_single_cost = f64::INFINITY;
        for c in 0..k {
            let single = [PlannedSegment {
                codec_idx: c,
                start: 0,
                len: n,
            }];
            let sc = self.total_plan_cost(costs, &single);
            if sc < best_single_cost {
                best_single_cost = sc;
                best_single_idx = c;
            }
        }

        if best_single_cost <= segmented_cost + 1e-9 {
            return vec![PlannedSegment {
                codec_idx: best_single_idx,
                start: 0,
                len: n,
            }];
        }

        segments
    }

    fn coalesce_adjacent(segments: &mut Vec<PlannedSegment>) {
        let mut i = 0;
        while i + 1 < segments.len() {
            if segments[i].codec_idx == segments[i + 1].codec_idx {
                segments[i].len += segments[i + 1].len;
                segments.remove(i + 1);
            } else {
                i += 1;
            }
        }
    }

    // -------------------------------------------------------------------------
    // State Management Helpers
    // -------------------------------------------------------------------------

    #[inline]
    fn on_segment_start(&self, states: &mut [u32], active: usize) {
        if self.config.context_policy == InterleaveContextPolicy::ResetPerSegment {
            states[active] = 0;
        }
    }

    #[inline]
    fn advance_inactive_sym(&self, states: &mut [u32], active: usize, sym: u32) {
        if self.config.context_policy == InterleaveContextPolicy::Lockstep {
            let slice = [sym];
            for (ci, codec) in self.codecs.iter().enumerate() {
                if ci != active {
                    codec.advance_state_syms(&mut states[ci], &slice);
                }
            }
        }
    }

    #[inline]
    fn advance_all_syms(&self, states: &mut [u32], syms: &[u32]) {
        if self.config.context_policy == InterleaveContextPolicy::Lockstep && !syms.is_empty() {
            for (ci, codec) in self.codecs.iter().enumerate() {
                codec.advance_state_syms(&mut states[ci], syms);
            }
        }
    }

    #[inline]
    fn advance_inactive_word(&self, states: &mut [u32], active: usize, word: &[u8]) {
        if self.config.context_policy == InterleaveContextPolicy::Lockstep {
            let slice = [word];
            for (ci, codec) in self.codecs.iter().enumerate() {
                if ci != active {
                    if let Some(dict) = codec.word_dict.as_ref() {
                        codec.advance_state_words(&mut states[ci], dict, &slice);
                    }
                }
            }
        }
    }

    // -------------------------------------------------------------------------
    // Core Symbol Encoding / Decoding
    // -------------------------------------------------------------------------

    fn encode_symbols_with_plan(
        &self,
        syms: &[u32],
        segments: &[PlannedSegment],
        eos_delimited: bool,
    ) -> Result<Vec<u8>, CodecError> {
        let k = self.codecs.len();
        let golomb_k = self.config.length_golomb_k;
        let mut states = vec![0u32; k];

        match self.wire_mode {
            WireMode::PrefixContinuous => {
                let mut writer = BitWriter::with_capacity(syms.len() / 2 + 16);
                let mut cycle_idx = 0usize;
                for seg in segments {
                    while cycle_idx != seg.codec_idx {
                        write_length_prefix(&mut writer, 0, golomb_k)?;
                        cycle_idx = (cycle_idx + 1) % k;
                    }
                    write_length_prefix(&mut writer, seg.len, golomb_k)?;
                    self.on_segment_start(&mut states, seg.codec_idx);
                    let codec = &self.codecs[seg.codec_idx];
                    let CodecBackend::Prefix(ref compiled_states) = codec.backend else {
                        unreachable!()
                    };
                    for &sym in &syms[seg.start..seg.start + seg.len] {
                        codec.encode_one_prefix_vec(
                            compiled_states,
                            &mut states[seg.codec_idx],
                            sym,
                            &mut writer,
                        )?;
                        self.advance_inactive_sym(&mut states, seg.codec_idx, sym);
                    }
                    cycle_idx = (cycle_idx + 1) % k;
                }
                if eos_delimited {
                    for _ in 0..k {
                        write_length_prefix(&mut writer, 0, golomb_k)?;
                    }
                }
                Ok(writer.finish())
            }
            WireMode::RangeContinuous => {
                let mut enc = RangeEncoder::new();
                let mut out = Vec::with_capacity(syms.len() / 2 + 16);
                let mut cycle_idx = 0usize;
                for seg in segments {
                    while cycle_idx != seg.codec_idx {
                        let mut sink = RangeLengthSink {
                            enc: &mut enc,
                            out: &mut out,
                        };
                        write_length_prefix(&mut sink, 0, golomb_k)?;
                        cycle_idx = (cycle_idx + 1) % k;
                    }
                    {
                        let mut sink = RangeLengthSink {
                            enc: &mut enc,
                            out: &mut out,
                        };
                        write_length_prefix(&mut sink, seg.len, golomb_k)?;
                    }
                    self.on_segment_start(&mut states, seg.codec_idx);
                    let codec = &self.codecs[seg.codec_idx];
                    let CodecBackend::Arithmetic(ref arith_states) = codec.backend else {
                        unreachable!()
                    };
                    for &sym in &syms[seg.start..seg.start + seg.len] {
                        encode_symbol_range(
                            arith_states,
                            &codec.single_sym_states,
                            codec.alphabet,
                            &mut states[seg.codec_idx],
                            sym,
                            &mut enc,
                            &mut out,
                        )?;
                        self.advance_inactive_sym(&mut states, seg.codec_idx, sym);
                    }
                    cycle_idx = (cycle_idx + 1) % k;
                }
                if eos_delimited {
                    let mut sink = RangeLengthSink {
                        enc: &mut enc,
                        out: &mut out,
                    };
                    for _ in 0..k {
                        write_length_prefix(&mut sink, 0, golomb_k)?;
                    }
                }
                enc.finish(&mut out)?;
                Ok(out)
            }
            WireMode::ArithContinuous => {
                let mut enc = BitArithEncoder::new();
                let mut out = BitWriter::with_capacity(syms.len() / 2 + 16);
                let mut cycle_idx = 0usize;
                for seg in segments {
                    while cycle_idx != seg.codec_idx {
                        let mut sink = ArithLengthSink {
                            enc: &mut enc,
                            out: &mut out,
                        };
                        write_length_prefix(&mut sink, 0, golomb_k)?;
                        cycle_idx = (cycle_idx + 1) % k;
                    }
                    {
                        let mut sink = ArithLengthSink {
                            enc: &mut enc,
                            out: &mut out,
                        };
                        write_length_prefix(&mut sink, seg.len, golomb_k)?;
                    }
                    self.on_segment_start(&mut states, seg.codec_idx);
                    let codec = &self.codecs[seg.codec_idx];
                    let CodecBackend::Arithmetic(ref arith_states) = codec.backend else {
                        unreachable!()
                    };
                    for &sym in &syms[seg.start..seg.start + seg.len] {
                        encode_symbol_bit_arith(
                            arith_states,
                            &codec.single_sym_states,
                            codec.alphabet,
                            &mut states[seg.codec_idx],
                            sym,
                            &mut enc,
                            &mut out,
                        )?;
                        self.advance_inactive_sym(&mut states, seg.codec_idx, sym);
                    }
                    cycle_idx = (cycle_idx + 1) % k;
                }
                if eos_delimited {
                    let mut sink = ArithLengthSink {
                        enc: &mut enc,
                        out: &mut out,
                    };
                    for _ in 0..k {
                        write_length_prefix(&mut sink, 0, golomb_k)?;
                    }
                }
                enc.finish(&mut out)?;
                Ok(out.finish())
            }
            WireMode::MixedFramed => {
                let mut out = Vec::with_capacity(syms.len() / 2 + 16);
                let mut cycle_idx = 0usize;
                for seg in segments {
                    while cycle_idx != seg.codec_idx {
                        encode_varint(0, &mut out);
                        cycle_idx = (cycle_idx + 1) % k;
                    }
                    encode_varint(seg.len as u64, &mut out);
                    let payload = self.codecs[seg.codec_idx]
                        .encode_symbols(&syms[seg.start..seg.start + seg.len])?;
                    encode_varint(payload.len() as u64, &mut out);
                    out.extend_from_slice(&payload);
                    cycle_idx = (cycle_idx + 1) % k;
                }
                if eos_delimited {
                    for _ in 0..k {
                        encode_varint(0, &mut out);
                    }
                }
                Ok(out)
            }
        }
    }

    fn decode_symbols_impl(
        &self,
        encoded: &[u8],
        expected_len: Option<usize>,
    ) -> Result<Vec<u32>, CodecError> {
        let k = self.codecs.len();
        let golomb_k = self.config.length_golomb_k;
        let mut states = vec![0u32; k];
        let mut out = Vec::with_capacity(expected_len.unwrap_or(64));

        if expected_len == Some(0) {
            return Ok(out);
        }

        match self.wire_mode {
            WireMode::PrefixContinuous => {
                let mut reader = BitReader::new(encoded);
                let mut cycle_idx = 0usize;
                let mut consecutive_zeros = 0usize;
                loop {
                    if let Some(target) = expected_len {
                        if out.len() >= target {
                            break;
                        }
                    }
                    let seg_len = read_length_prefix(&mut reader, golomb_k)?;
                    if seg_len == 0 {
                        consecutive_zeros += 1;
                        if expected_len.is_none() && consecutive_zeros >= k {
                            break;
                        }
                        if consecutive_zeros >= k {
                            return Err(CodecError::InvalidCodeword);
                        }
                        cycle_idx = (cycle_idx + 1) % k;
                        continue;
                    }
                    consecutive_zeros = 0;
                    if let Some(target) = expected_len {
                        if out.len().saturating_add(seg_len) > target {
                            return Err(CodecError::InvalidCodeword);
                        }
                    }
                    self.on_segment_start(&mut states, cycle_idx);
                    let codec = &self.codecs[cycle_idx];
                    let CodecBackend::Prefix(ref compiled_states) = codec.backend else {
                        unreachable!()
                    };
                    for _ in 0..seg_len {
                        let sym = codec
                            .decode_one_prefix(
                                compiled_states,
                                &mut states[cycle_idx],
                                &mut reader,
                            )?
                            .ok_or(CodecError::InvalidCodeword)?;
                        out.push(sym);
                        self.advance_inactive_sym(&mut states, cycle_idx, sym);
                    }
                    cycle_idx = (cycle_idx + 1) % k;
                }
                Ok(out)
            }
            WireMode::RangeContinuous => {
                let mut dec = RangeDecoder::new(encoded);
                let mut cycle_idx = 0usize;
                let mut consecutive_zeros = 0usize;
                loop {
                    if let Some(target) = expected_len {
                        if out.len() >= target {
                            break;
                        }
                    }
                    let seg_len = {
                        let mut src = RangeLengthSource { dec: &mut dec };
                        read_length_prefix(&mut src, golomb_k)?
                    };
                    if seg_len == 0 {
                        consecutive_zeros += 1;
                        if expected_len.is_none() && consecutive_zeros >= k {
                            break;
                        }
                        if consecutive_zeros >= k {
                            return Err(CodecError::InvalidCodeword);
                        }
                        cycle_idx = (cycle_idx + 1) % k;
                        continue;
                    }
                    consecutive_zeros = 0;
                    if let Some(target) = expected_len {
                        if out.len().saturating_add(seg_len) > target {
                            return Err(CodecError::InvalidCodeword);
                        }
                    }
                    self.on_segment_start(&mut states, cycle_idx);
                    let codec = &self.codecs[cycle_idx];
                    let CodecBackend::Arithmetic(ref arith_states) = codec.backend else {
                        unreachable!()
                    };
                    for _ in 0..seg_len {
                        let sym = decode_symbol_range(
                            arith_states,
                            &codec.single_sym_states,
                            codec.alphabet,
                            &mut states[cycle_idx],
                            &mut dec,
                        )?
                        .ok_or(CodecError::InvalidCodeword)?;
                        out.push(sym);
                        self.advance_inactive_sym(&mut states, cycle_idx, sym);
                    }
                    cycle_idx = (cycle_idx + 1) % k;
                }
                Ok(out)
            }
            WireMode::ArithContinuous => {
                let mut dec = BitArithDecoder::new(encoded);
                let mut cycle_idx = 0usize;
                let mut consecutive_zeros = 0usize;
                loop {
                    if let Some(target) = expected_len {
                        if out.len() >= target {
                            break;
                        }
                    }
                    let seg_len = {
                        let mut src = ArithLengthSource { dec: &mut dec };
                        read_length_prefix(&mut src, golomb_k)?
                    };
                    if seg_len == 0 {
                        consecutive_zeros += 1;
                        if expected_len.is_none() && consecutive_zeros >= k {
                            break;
                        }
                        if consecutive_zeros >= k {
                            return Err(CodecError::InvalidCodeword);
                        }
                        cycle_idx = (cycle_idx + 1) % k;
                        continue;
                    }
                    consecutive_zeros = 0;
                    if let Some(target) = expected_len {
                        if out.len().saturating_add(seg_len) > target {
                            return Err(CodecError::InvalidCodeword);
                        }
                    }
                    self.on_segment_start(&mut states, cycle_idx);
                    let codec = &self.codecs[cycle_idx];
                    let CodecBackend::Arithmetic(ref arith_states) = codec.backend else {
                        unreachable!()
                    };
                    for _ in 0..seg_len {
                        let sym = decode_symbol_bit_arith(
                            arith_states,
                            &codec.single_sym_states,
                            codec.alphabet,
                            &mut states[cycle_idx],
                            &mut dec,
                        )?
                        .ok_or(CodecError::InvalidCodeword)?;
                        out.push(sym);
                        self.advance_inactive_sym(&mut states, cycle_idx, sym);
                    }
                    cycle_idx = (cycle_idx + 1) % k;
                }
                Ok(out)
            }
            WireMode::MixedFramed => {
                let mut pos = 0usize;
                let mut cycle_idx = 0usize;
                let mut consecutive_zeros = 0usize;
                loop {
                    if let Some(target) = expected_len {
                        if out.len() >= target {
                            break;
                        }
                    }
                    let (seg_len_u64, consumed) = decode_varint(&encoded[pos..])?;
                    pos += consumed;
                    let seg_len = seg_len_u64 as usize;
                    if seg_len == 0 {
                        consecutive_zeros += 1;
                        if expected_len.is_none() && consecutive_zeros >= k {
                            break;
                        }
                        if consecutive_zeros >= k {
                            return Err(CodecError::InvalidCodeword);
                        }
                        cycle_idx = (cycle_idx + 1) % k;
                        continue;
                    }
                    consecutive_zeros = 0;
                    if let Some(target) = expected_len {
                        if out.len().saturating_add(seg_len) > target {
                            return Err(CodecError::InvalidCodeword);
                        }
                    }
                    let (byte_len_u64, consumed2) = decode_varint(&encoded[pos..])?;
                    pos += consumed2;
                    let byte_len = byte_len_u64 as usize;
                    if pos + byte_len > encoded.len() {
                        return Err(CodecError::UnexpectedEof);
                    }
                    let decoded_seg = self.codecs[cycle_idx]
                        .decode_symbols_exact(&encoded[pos..pos + byte_len], seg_len)?;
                    pos += byte_len;
                    out.extend_from_slice(&decoded_seg);
                    cycle_idx = (cycle_idx + 1) % k;
                }
                Ok(out)
            }
        }
    }

    // -------------------------------------------------------------------------
    // Core Word Encoding / Decoding (AlphabetKind::Words)
    // -------------------------------------------------------------------------

    fn encode_words_with_plan(
        &self,
        words: &[&[u8]],
        segments: &[PlannedSegment],
        eos_delimited: bool,
    ) -> Result<Vec<u8>, CodecError> {
        let k = self.codecs.len();
        let golomb_k = self.config.length_golomb_k;
        let mut states = vec![0u32; k];

        match self.wire_mode {
            WireMode::PrefixContinuous => {
                let mut writer = BitWriter::with_capacity(words.len() * 2 + 16);
                let mut cycle_idx = 0usize;
                for seg in segments {
                    while cycle_idx != seg.codec_idx {
                        write_length_prefix(&mut writer, 0, golomb_k)?;
                        cycle_idx = (cycle_idx + 1) % k;
                    }
                    write_length_prefix(&mut writer, seg.len, golomb_k)?;
                    self.on_segment_start(&mut states, seg.codec_idx);
                    let codec = &self.codecs[seg.codec_idx];
                    let dict = codec.word_dict.as_ref().ok_or(CodecError::InvalidConfig(
                        "codec missing word dictionary",
                    ))?;
                    let CodecBackend::Prefix(ref compiled_states) = codec.backend else {
                        unreachable!()
                    };
                    for &w in &words[seg.start..seg.start + seg.len] {
                        codec.encode_one_word_prefix(
                            compiled_states,
                            dict,
                            &mut states[seg.codec_idx],
                            w,
                            &mut writer,
                        )?;
                        self.advance_inactive_word(&mut states, seg.codec_idx, w);
                    }
                    cycle_idx = (cycle_idx + 1) % k;
                }
                if eos_delimited {
                    for _ in 0..k {
                        write_length_prefix(&mut writer, 0, golomb_k)?;
                    }
                }
                Ok(writer.finish())
            }
            WireMode::RangeContinuous => {
                let mut enc = RangeEncoder::new();
                let mut out = Vec::with_capacity(words.len() * 2 + 16);
                let mut cycle_idx = 0usize;
                for seg in segments {
                    while cycle_idx != seg.codec_idx {
                        let mut sink = RangeLengthSink {
                            enc: &mut enc,
                            out: &mut out,
                        };
                        write_length_prefix(&mut sink, 0, golomb_k)?;
                        cycle_idx = (cycle_idx + 1) % k;
                    }
                    {
                        let mut sink = RangeLengthSink {
                            enc: &mut enc,
                            out: &mut out,
                        };
                        write_length_prefix(&mut sink, seg.len, golomb_k)?;
                    }
                    self.on_segment_start(&mut states, seg.codec_idx);
                    let codec = &self.codecs[seg.codec_idx];
                    let dict = codec.word_dict.as_ref().ok_or(CodecError::InvalidConfig(
                        "codec missing word dictionary",
                    ))?;
                    let CodecBackend::Arithmetic(ref arith_states) = codec.backend else {
                        unreachable!()
                    };
                    for &w in &words[seg.start..seg.start + seg.len] {
                        encode_word_range(
                            arith_states,
                            &codec.single_sym_states,
                            dict,
                            &mut states[seg.codec_idx],
                            w,
                            &mut enc,
                            &mut out,
                        )?;
                        self.advance_inactive_word(&mut states, seg.codec_idx, w);
                    }
                    cycle_idx = (cycle_idx + 1) % k;
                }
                if eos_delimited {
                    let mut sink = RangeLengthSink {
                        enc: &mut enc,
                        out: &mut out,
                    };
                    for _ in 0..k {
                        write_length_prefix(&mut sink, 0, golomb_k)?;
                    }
                }
                enc.finish(&mut out)?;
                Ok(out)
            }
            WireMode::ArithContinuous => {
                let mut enc = BitArithEncoder::new();
                let mut out = BitWriter::with_capacity(words.len() * 2 + 16);
                let mut cycle_idx = 0usize;
                for seg in segments {
                    while cycle_idx != seg.codec_idx {
                        let mut sink = ArithLengthSink {
                            enc: &mut enc,
                            out: &mut out,
                        };
                        write_length_prefix(&mut sink, 0, golomb_k)?;
                        cycle_idx = (cycle_idx + 1) % k;
                    }
                    {
                        let mut sink = ArithLengthSink {
                            enc: &mut enc,
                            out: &mut out,
                        };
                        write_length_prefix(&mut sink, seg.len, golomb_k)?;
                    }
                    self.on_segment_start(&mut states, seg.codec_idx);
                    let codec = &self.codecs[seg.codec_idx];
                    let dict = codec.word_dict.as_ref().ok_or(CodecError::InvalidConfig(
                        "codec missing word dictionary",
                    ))?;
                    let CodecBackend::Arithmetic(ref arith_states) = codec.backend else {
                        unreachable!()
                    };
                    for &w in &words[seg.start..seg.start + seg.len] {
                        encode_word_bit_arith(
                            arith_states,
                            &codec.single_sym_states,
                            dict,
                            &mut states[seg.codec_idx],
                            w,
                            &mut enc,
                            &mut out,
                        )?;
                        self.advance_inactive_word(&mut states, seg.codec_idx, w);
                    }
                    cycle_idx = (cycle_idx + 1) % k;
                }
                if eos_delimited {
                    let mut sink = ArithLengthSink {
                        enc: &mut enc,
                        out: &mut out,
                    };
                    for _ in 0..k {
                        write_length_prefix(&mut sink, 0, golomb_k)?;
                    }
                }
                enc.finish(&mut out)?;
                Ok(out.finish())
            }
            WireMode::MixedFramed => {
                let mut out = Vec::with_capacity(words.len() * 2 + 16);
                let mut cycle_idx = 0usize;
                for seg in segments {
                    while cycle_idx != seg.codec_idx {
                        encode_varint(0, &mut out);
                        cycle_idx = (cycle_idx + 1) % k;
                    }
                    encode_varint(seg.len as u64, &mut out);
                    let mut seg_bytes = Vec::new();
                    for &w in &words[seg.start..seg.start + seg.len] {
                        seg_bytes.extend_from_slice(w);
                    }
                    let (payload, _) = self.codecs[seg.codec_idx].encode_words(&seg_bytes)?;
                    encode_varint(payload.len() as u64, &mut out);
                    out.extend_from_slice(&payload);
                    cycle_idx = (cycle_idx + 1) % k;
                }
                if eos_delimited {
                    for _ in 0..k {
                        encode_varint(0, &mut out);
                    }
                }
                Ok(out)
            }
        }
    }

    fn decode_words_impl(
        &self,
        encoded: &[u8],
        expected_words: Option<usize>,
    ) -> Result<Vec<u8>, CodecError> {
        let k = self.codecs.len();
        let golomb_k = self.config.length_golomb_k;
        let mut states = vec![0u32; k];
        let mut out = Vec::new();
        let mut decoded_words = 0usize;

        if expected_words == Some(0) {
            return Ok(out);
        }

        match self.wire_mode {
            WireMode::PrefixContinuous => {
                let mut reader = BitReader::new(encoded);
                let mut cycle_idx = 0usize;
                let mut consecutive_zeros = 0usize;
                loop {
                    if let Some(target) = expected_words {
                        if decoded_words >= target {
                            break;
                        }
                    }
                    let seg_len = read_length_prefix(&mut reader, golomb_k)?;
                    if seg_len == 0 {
                        consecutive_zeros += 1;
                        if expected_words.is_none() && consecutive_zeros >= k {
                            break;
                        }
                        if consecutive_zeros >= k {
                            return Err(CodecError::InvalidCodeword);
                        }
                        cycle_idx = (cycle_idx + 1) % k;
                        continue;
                    }
                    consecutive_zeros = 0;
                    if let Some(target) = expected_words {
                        if decoded_words.saturating_add(seg_len) > target {
                            return Err(CodecError::InvalidCodeword);
                        }
                    }
                    self.on_segment_start(&mut states, cycle_idx);
                    let codec = &self.codecs[cycle_idx];
                    let dict = codec.word_dict.as_ref().ok_or(CodecError::InvalidConfig(
                        "codec missing word dictionary",
                    ))?;
                    let CodecBackend::Prefix(ref compiled_states) = codec.backend else {
                        unreachable!()
                    };
                    for _ in 0..seg_len {
                        let word = codec
                            .decode_one_word_prefix(
                                compiled_states,
                                dict,
                                &mut states[cycle_idx],
                                &mut reader,
                            )?
                            .ok_or(CodecError::InvalidCodeword)?;
                        self.advance_inactive_word(&mut states, cycle_idx, &word);
                        out.extend_from_slice(&word);
                        decoded_words += 1;
                    }
                    cycle_idx = (cycle_idx + 1) % k;
                }
                Ok(out)
            }
            WireMode::RangeContinuous => {
                let mut dec = RangeDecoder::new(encoded);
                let mut cycle_idx = 0usize;
                let mut consecutive_zeros = 0usize;
                loop {
                    if let Some(target) = expected_words {
                        if decoded_words >= target {
                            break;
                        }
                    }
                    let seg_len = {
                        let mut src = RangeLengthSource { dec: &mut dec };
                        read_length_prefix(&mut src, golomb_k)?
                    };
                    if seg_len == 0 {
                        consecutive_zeros += 1;
                        if expected_words.is_none() && consecutive_zeros >= k {
                            break;
                        }
                        if consecutive_zeros >= k {
                            return Err(CodecError::InvalidCodeword);
                        }
                        cycle_idx = (cycle_idx + 1) % k;
                        continue;
                    }
                    consecutive_zeros = 0;
                    if let Some(target) = expected_words {
                        if decoded_words.saturating_add(seg_len) > target {
                            return Err(CodecError::InvalidCodeword);
                        }
                    }
                    self.on_segment_start(&mut states, cycle_idx);
                    let codec = &self.codecs[cycle_idx];
                    let dict = codec.word_dict.as_ref().ok_or(CodecError::InvalidConfig(
                        "codec missing word dictionary",
                    ))?;
                    let CodecBackend::Arithmetic(ref arith_states) = codec.backend else {
                        unreachable!()
                    };
                    for _ in 0..seg_len {
                        let word = decode_word_range(
                            arith_states,
                            &codec.single_sym_states,
                            dict,
                            &mut states[cycle_idx],
                            &mut dec,
                        )?
                        .ok_or(CodecError::InvalidCodeword)?;
                        self.advance_inactive_word(&mut states, cycle_idx, &word);
                        out.extend_from_slice(&word);
                        decoded_words += 1;
                    }
                    cycle_idx = (cycle_idx + 1) % k;
                }
                Ok(out)
            }
            WireMode::ArithContinuous => {
                let mut dec = BitArithDecoder::new(encoded);
                let mut cycle_idx = 0usize;
                let mut consecutive_zeros = 0usize;
                loop {
                    if let Some(target) = expected_words {
                        if decoded_words >= target {
                            break;
                        }
                    }
                    let seg_len = {
                        let mut src = ArithLengthSource { dec: &mut dec };
                        read_length_prefix(&mut src, golomb_k)?
                    };
                    if seg_len == 0 {
                        consecutive_zeros += 1;
                        if expected_words.is_none() && consecutive_zeros >= k {
                            break;
                        }
                        if consecutive_zeros >= k {
                            return Err(CodecError::InvalidCodeword);
                        }
                        cycle_idx = (cycle_idx + 1) % k;
                        continue;
                    }
                    consecutive_zeros = 0;
                    if let Some(target) = expected_words {
                        if decoded_words.saturating_add(seg_len) > target {
                            return Err(CodecError::InvalidCodeword);
                        }
                    }
                    self.on_segment_start(&mut states, cycle_idx);
                    let codec = &self.codecs[cycle_idx];
                    let dict = codec.word_dict.as_ref().ok_or(CodecError::InvalidConfig(
                        "codec missing word dictionary",
                    ))?;
                    let CodecBackend::Arithmetic(ref arith_states) = codec.backend else {
                        unreachable!()
                    };
                    for _ in 0..seg_len {
                        let word = decode_word_bit_arith(
                            arith_states,
                            &codec.single_sym_states,
                            dict,
                            &mut states[cycle_idx],
                            &mut dec,
                        )?
                        .ok_or(CodecError::InvalidCodeword)?;
                        self.advance_inactive_word(&mut states, cycle_idx, &word);
                        out.extend_from_slice(&word);
                        decoded_words += 1;
                    }
                    cycle_idx = (cycle_idx + 1) % k;
                }
                Ok(out)
            }
            WireMode::MixedFramed => {
                let mut pos = 0usize;
                let mut cycle_idx = 0usize;
                let mut consecutive_zeros = 0usize;
                loop {
                    if let Some(target) = expected_words {
                        if decoded_words >= target {
                            break;
                        }
                    }
                    let (seg_len_u64, consumed) = decode_varint(&encoded[pos..])?;
                    pos += consumed;
                    let seg_len = seg_len_u64 as usize;
                    if seg_len == 0 {
                        consecutive_zeros += 1;
                        if expected_words.is_none() && consecutive_zeros >= k {
                            break;
                        }
                        if consecutive_zeros >= k {
                            return Err(CodecError::InvalidCodeword);
                        }
                        cycle_idx = (cycle_idx + 1) % k;
                        continue;
                    }
                    consecutive_zeros = 0;
                    if let Some(target) = expected_words {
                        if decoded_words.saturating_add(seg_len) > target {
                            return Err(CodecError::InvalidCodeword);
                        }
                    }
                    let (byte_len_u64, consumed2) = decode_varint(&encoded[pos..])?;
                    pos += consumed2;
                    let byte_len = byte_len_u64 as usize;
                    if pos + byte_len > encoded.len() {
                        return Err(CodecError::UnexpectedEof);
                    }
                    let decoded_seg = self.codecs[cycle_idx]
                        .decode_words_exact(&encoded[pos..pos + byte_len], seg_len)?;
                    pos += byte_len;
                    out.extend_from_slice(&decoded_seg);
                    decoded_words += seg_len;
                    cycle_idx = (cycle_idx + 1) % k;
                }
                Ok(out)
            }
        }
    }

    fn build_trace(
        &self,
        costs: &[Vec<f64>],
        segments: &[PlannedSegment],
        encoded_bytes: usize,
    ) -> InterleavedTrace {
        let k = self.codecs.len();
        let total_symbols = if k > 0 { costs[0].len() } else { 0 };
        let skip_bits_each = self.skip_bit_cost() as usize;
        let flush_bits = self.flush_penalty_bits() as usize;

        let mut codec_symbol_counts = vec![0usize; k];
        let mut trace_segments = Vec::with_capacity(segments.len());

        for (idx, seg) in segments.iter().enumerate() {
            let skips = if idx == 0 {
                seg.codec_idx
            } else {
                cyclic_skips(segments[idx - 1].codec_idx, seg.codec_idx, k)
            };
            let overhead_bits =
                skips * skip_bits_each + self.segment_len_cost_bits(seg.len) + flush_bits;
            let payload_bits: f64 = costs[seg.codec_idx][seg.start..seg.start + seg.len]
                .iter()
                .sum();
            codec_symbol_counts[seg.codec_idx] += seg.len;
            trace_segments.push(InterleavedSegment {
                codec_index: seg.codec_idx,
                symbol_start: seg.start,
                symbol_len: seg.len,
                payload_bits,
                overhead_bits,
            });
        }

        let single_codec_bits: Vec<f64> = costs.iter().map(|row| row.iter().sum()).collect();
        let switches = segments.len().saturating_sub(1);

        InterleavedTrace {
            segments: trace_segments,
            total_symbols,
            encoded_bytes,
            codec_symbol_counts,
            single_codec_bits,
            switches,
        }
    }

    // -------------------------------------------------------------------------
    // Public Encode / Decode / Trace API
    // -------------------------------------------------------------------------

    /// Encodes a byte slice in length-declared mode (`AlphabetKind::Bytes`).
    pub fn encode_bytes(&self, input: &[u8]) -> Result<Vec<u8>, CodecError> {
        if self.alphabet != AlphabetKind::Bytes {
            return Err(CodecError::InvalidConfig(
                "encode_bytes requires AlphabetKind::Bytes",
            ));
        }
        let syms: Vec<u32> = input.iter().map(|&b| b as u32).collect();
        self.encode_symbols(&syms)
    }

    /// Decodes a byte slice of exact length `expected_len` (`AlphabetKind::Bytes`).
    pub fn decode_bytes_exact(
        &self,
        encoded: &[u8],
        expected_len: usize,
    ) -> Result<Vec<u8>, CodecError> {
        if self.alphabet != AlphabetKind::Bytes {
            return Err(CodecError::InvalidConfig(
                "decode_bytes_exact requires AlphabetKind::Bytes",
            ));
        }
        let syms = self.decode_symbols_exact(encoded, expected_len)?;
        Ok(syms.into_iter().map(|s| s as u8).collect())
    }

    /// Encodes a byte slice with self-delimiting EOS framing (`AlphabetKind::Bytes`).
    pub fn encode_bytes_eos(&self, input: &[u8]) -> Result<Vec<u8>, CodecError> {
        if self.alphabet != AlphabetKind::Bytes {
            return Err(CodecError::InvalidConfig(
                "encode_bytes_eos requires AlphabetKind::Bytes",
            ));
        }
        let syms: Vec<u32> = input.iter().map(|&b| b as u32).collect();
        self.encode_symbols_eos(&syms)
    }

    /// Decodes a self-delimiting EOS byte stream (`AlphabetKind::Bytes`).
    pub fn decode_bytes_eos(&self, encoded: &[u8]) -> Result<Vec<u8>, CodecError> {
        if self.alphabet != AlphabetKind::Bytes {
            return Err(CodecError::InvalidConfig(
                "decode_bytes_eos requires AlphabetKind::Bytes",
            ));
        }
        let syms = self.decode_symbols_eos(encoded)?;
        Ok(syms.into_iter().map(|s| s as u8).collect())
    }

    /// Encodes a symbol slice in length-declared mode (`Bytes`, `Utf8`, or `Tokens`).
    pub fn encode_symbols(&self, symbols: &[u32]) -> Result<Vec<u8>, CodecError> {
        if matches!(self.alphabet, AlphabetKind::Words { .. }) {
            return Err(CodecError::InvalidConfig(
                "use encode_words for AlphabetKind::Words",
            ));
        }
        if let Some(lz_cfg) = self.config.lz77 {
            return self.encode_symbols_lz77(symbols, lz_cfg);
        }
        let costs = self.compute_symbol_costs(symbols)?;
        let segments = self.plan_segments(&costs);
        self.encode_symbols_with_plan(symbols, &segments, false)
    }

    /// Decodes `expected_len` symbols in length-declared mode (`Bytes`, `Utf8`, or `Tokens`).
    pub fn decode_symbols_exact(
        &self,
        encoded: &[u8],
        expected_len: usize,
    ) -> Result<Vec<u32>, CodecError> {
        if matches!(self.alphabet, AlphabetKind::Words { .. }) {
            return Err(CodecError::InvalidConfig(
                "use decode_words_exact for AlphabetKind::Words",
            ));
        }
        if let Some(lz_cfg) = self.config.lz77 {
            return self.decode_symbols_lz77(encoded, Some(expected_len), lz_cfg);
        }
        self.decode_symbols_impl(encoded, Some(expected_len))
    }

    /// Encodes a symbol slice with self-delimiting EOS framing (`Bytes`, `Utf8`, or `Tokens`).
    pub fn encode_symbols_eos(&self, symbols: &[u32]) -> Result<Vec<u8>, CodecError> {
        if matches!(self.alphabet, AlphabetKind::Words { .. }) {
            return Err(CodecError::InvalidConfig(
                "use encode_words_eos for AlphabetKind::Words",
            ));
        }
        if let Some(lz_cfg) = self.config.lz77 {
            return self.encode_symbols_lz77(symbols, lz_cfg);
        }
        let costs = self.compute_symbol_costs(symbols)?;
        let segments = self.plan_segments(&costs);
        self.encode_symbols_with_plan(symbols, &segments, true)
    }

    /// Decodes a self-delimiting EOS symbol stream (`Bytes`, `Utf8`, or `Tokens`).
    pub fn decode_symbols_eos(&self, encoded: &[u8]) -> Result<Vec<u32>, CodecError> {
        if matches!(self.alphabet, AlphabetKind::Words { .. }) {
            return Err(CodecError::InvalidConfig(
                "use decode_words_eos for AlphabetKind::Words",
            ));
        }
        if let Some(lz_cfg) = self.config.lz77 {
            return self.decode_symbols_lz77(encoded, None, lz_cfg);
        }
        self.decode_symbols_impl(encoded, None)
    }

    /// Encodes a UTF-8 string in length-declared mode (`AlphabetKind::Utf8`).
    pub fn encode_str(&self, text: &str) -> Result<Vec<u8>, CodecError> {
        if self.alphabet != AlphabetKind::Utf8 {
            return Err(CodecError::InvalidConfig(
                "encode_str requires AlphabetKind::Utf8",
            ));
        }
        let syms: Vec<u32> = text.chars().map(|c| c as u32).collect();
        self.encode_symbols(&syms)
    }

    /// Decodes `expected_chars` Unicode scalar values (`AlphabetKind::Utf8`).
    pub fn decode_str_exact(
        &self,
        encoded: &[u8],
        expected_chars: usize,
    ) -> Result<String, CodecError> {
        if self.alphabet != AlphabetKind::Utf8 {
            return Err(CodecError::InvalidConfig(
                "decode_str_exact requires AlphabetKind::Utf8",
            ));
        }
        let syms = self.decode_symbols_exact(encoded, expected_chars)?;
        let mut s = String::with_capacity(syms.len());
        for cp in syms {
            let ch = char::from_u32(cp).ok_or(CodecError::InvalidUtf8)?;
            s.push(ch);
        }
        Ok(s)
    }

    /// Encodes a UTF-8 string with self-delimiting EOS framing (`AlphabetKind::Utf8`).
    pub fn encode_str_eos(&self, text: &str) -> Result<Vec<u8>, CodecError> {
        if self.alphabet != AlphabetKind::Utf8 {
            return Err(CodecError::InvalidConfig(
                "encode_str_eos requires AlphabetKind::Utf8",
            ));
        }
        let syms: Vec<u32> = text.chars().map(|c| c as u32).collect();
        self.encode_symbols_eos(&syms)
    }

    /// Decodes a self-delimiting EOS UTF-8 string (`AlphabetKind::Utf8`).
    pub fn decode_str_eos(&self, encoded: &[u8]) -> Result<String, CodecError> {
        if self.alphabet != AlphabetKind::Utf8 {
            return Err(CodecError::InvalidConfig(
                "decode_str_eos requires AlphabetKind::Utf8",
            ));
        }
        let syms = self.decode_symbols_eos(encoded)?;
        let mut s = String::with_capacity(syms.len());
        for cp in syms {
            let ch = char::from_u32(cp).ok_or(CodecError::InvalidUtf8)?;
            s.push(ch);
        }
        Ok(s)
    }

    /// Encodes a byte slice as prefix-free words in length-declared mode (`AlphabetKind::Words`).
    /// Returns `(encoded_bytes, word_count)`.
    pub fn encode_words(&self, input: &[u8]) -> Result<(Vec<u8>, usize), CodecError> {
        if !matches!(self.alphabet, AlphabetKind::Words { .. }) {
            return Err(CodecError::InvalidConfig(
                "encode_words requires AlphabetKind::Words",
            ));
        }
        let words: Vec<&[u8]> = WordSlices::new(input).collect();
        let costs = self.compute_word_costs(&words)?;
        let segments = self.plan_segments(&costs);
        let encoded = self.encode_words_with_plan(&words, &segments, false)?;
        Ok((encoded, words.len()))
    }

    /// Decodes `expected_words` prefix-free words (`AlphabetKind::Words`).
    pub fn decode_words_exact(
        &self,
        encoded: &[u8],
        expected_words: usize,
    ) -> Result<Vec<u8>, CodecError> {
        if !matches!(self.alphabet, AlphabetKind::Words { .. }) {
            return Err(CodecError::InvalidConfig(
                "decode_words_exact requires AlphabetKind::Words",
            ));
        }
        self.decode_words_impl(encoded, Some(expected_words))
    }

    /// Encodes a byte slice as prefix-free words with self-delimiting EOS framing (`AlphabetKind::Words`).
    /// Returns `(encoded_bytes, word_count)`.
    pub fn encode_words_eos(&self, input: &[u8]) -> Result<(Vec<u8>, usize), CodecError> {
        if !matches!(self.alphabet, AlphabetKind::Words { .. }) {
            return Err(CodecError::InvalidConfig(
                "encode_words_eos requires AlphabetKind::Words",
            ));
        }
        let words: Vec<&[u8]> = WordSlices::new(input).collect();
        let costs = self.compute_word_costs(&words)?;
        let segments = self.plan_segments(&costs);
        let encoded = self.encode_words_with_plan(&words, &segments, true)?;
        Ok((encoded, words.len()))
    }

    /// Decodes a self-delimiting EOS word stream (`AlphabetKind::Words`).
    pub fn decode_words_eos(&self, encoded: &[u8]) -> Result<Vec<u8>, CodecError> {
        if !matches!(self.alphabet, AlphabetKind::Words { .. }) {
            return Err(CodecError::InvalidConfig(
                "decode_words_eos requires AlphabetKind::Words",
            ));
        }
        self.decode_words_impl(encoded, None)
    }

    /// Traces interleaved codec attribution over a byte slice (`AlphabetKind::Bytes`).
    pub fn trace_bytes(&self, input: &[u8]) -> Result<InterleavedTrace, CodecError> {
        if self.alphabet != AlphabetKind::Bytes {
            return Err(CodecError::InvalidConfig(
                "trace_bytes requires AlphabetKind::Bytes",
            ));
        }
        let syms: Vec<u32> = input.iter().map(|&b| b as u32).collect();
        self.trace_symbols(&syms)
    }

    /// Traces interleaved codec attribution over a symbol slice (`Bytes`, `Utf8`, or `Tokens`).
    pub fn trace_symbols(&self, symbols: &[u32]) -> Result<InterleavedTrace, CodecError> {
        if matches!(self.alphabet, AlphabetKind::Words { .. }) {
            return Err(CodecError::InvalidConfig(
                "use trace_words for AlphabetKind::Words",
            ));
        }
        if let Some(lz_cfg) = self.config.lz77 {
            let (ops, trailing_lits, literals, lit_costs) =
                self.extract_lz77_literals(symbols, lz_cfg)?;
            let segments = self.plan_segments(&lit_costs);
            let encoded = self.encode_symbols_lz77_with_plan(
                symbols,
                &ops,
                trailing_lits,
                &literals,
                &segments,
                lz_cfg,
            )?;
            return Ok(self.build_trace(&lit_costs, &segments, encoded.len()));
        }
        let costs = self.compute_symbol_costs(symbols)?;
        let segments = self.plan_segments(&costs);
        let eos = self.config.framing == Framing::EosDelimited;
        let encoded = self.encode_symbols_with_plan(symbols, &segments, eos)?;
        Ok(self.build_trace(&costs, &segments, encoded.len()))
    }

    // -------------------------------------------------------------------------
    // Orthogonal LZ77 Layer (Fallthrough Scheduled-Interleave Provider)
    // -------------------------------------------------------------------------

    /// Runs the shared cost-aware LZ77 sliding window over `syms`, returning:
    /// `(ops, trailing_lits, literals, lit_costs)` where each `op` is `(lit_run, match_len, match_dist)`
    /// and `lit_costs[codec_idx][lit_idx]` is the exact bit cost of literal `lit_idx` under
    /// live `Lockstep` Markov state (advancing across matched spans).
    pub(crate) fn extract_lz77_literals(
        &self,
        syms: &[u32],
        lz_cfg: Lz77Config,
    ) -> Result<(Vec<(usize, usize, usize)>, usize, Vec<u32>, Vec<Vec<f64>>), CodecError> {
        let n = syms.len();
        let k = self.codecs.len();
        if n == 0 {
            return Ok((Vec::new(), 0, Vec::new(), vec![Vec::new(); k]));
        }

        // Baseline oracle literal cost per symbol for cost-aware LZ77 match acceptance
        let full_costs = self.compute_symbol_costs(syms)?;
        let mut oracle_lit = vec![0.0f64; n];
        for i in 0..n {
            let mut best = full_costs[0][i];
            for c in 1..k {
                if full_costs[c][i] < best {
                    best = full_costs[c][i];
                }
            }
            oracle_lit[i] = best;
        }

        let mut matcher = SymLz77Matcher::new(syms, lz_cfg);
        let mut ops: Vec<(usize, usize, usize)> = Vec::new();
        let mut literals: Vec<u32> = Vec::with_capacity(n);
        let mut lit_run = 0usize;
        let mut pos = 0usize;

        while pos < n {
            let mut chosen: Option<(usize, usize)> = None;
            if let Some((dist, len)) = matcher.find_and_insert(pos) {
                let match_bits = match_params_bit_len(len, dist, &lz_cfg) as f64 + 6.0;
                let lit_bits: f64 = oracle_lit[pos..pos + len].iter().copied().sum();
                if match_bits < lit_bits {
                    if lz_cfg.lazy_match && pos + 1 < n {
                        // Peek pos + 1: if a strictly better match starts at pos + 1, emit literal at pos
                        if let Some((d2, l2)) = matcher.find_and_insert(pos + 1) {
                            let m2_bits = match_params_bit_len(l2, d2, &lz_cfg) as f64 + 6.0;
                            let l2_bits: f64 = oracle_lit[pos + 1..pos + 1 + l2].iter().copied().sum();
                            let gain1 = lit_bits - match_bits;
                            let gain2 = l2_bits - m2_bits;
                            if gain2 > gain1 + oracle_lit[pos] {
                                // Emit literal at pos, then immediately take (d2, l2) at pos + 1
                                literals.push(syms[pos]);
                                lit_run += 1;
                                pos += 1;
                                ops.push((lit_run, l2, d2));
                                lit_run = 0;
                                matcher.insert_range(pos + 1, pos + l2);
                                pos += l2;
                                continue;
                            }
                        }
                        // Otherwise take (dist, len) at pos; pos + 1 was already inserted
                        chosen = Some((dist, len));
                        matcher.insert_range(pos + 2, pos + len);
                    } else {
                        chosen = Some((dist, len));
                        matcher.insert_range(pos + 1, pos + len);
                    }
                }
            }

            if let Some((dist, len)) = chosen {
                ops.push((lit_run, len, dist));
                lit_run = 0;
                pos += len;
            } else {
                literals.push(syms[pos]);
                lit_run += 1;
                pos += 1;
            }
        }

        let trailing_lits = lit_run;

        // Compute exact per-literal costs under Lockstep context (advancing across matches)
        let mut lit_costs = vec![Vec::with_capacity(literals.len()); k];
        for (ci, codec) in self.codecs.iter().enumerate() {
            let mut state = 0u32;
            let row = &mut lit_costs[ci];
            let mut op_idx = 0usize;
            let mut in_run = 0usize;
            let mut orig_pos = 0usize;
            for &lit in &literals {
                while op_idx < ops.len() && in_run == ops[op_idx].0 {
                    let mlen = ops[op_idx].1;
                    if self.config.context_policy == InterleaveContextPolicy::Lockstep {
                        codec.advance_state_syms(&mut state, &syms[orig_pos..orig_pos + mlen]);
                    }
                    orig_pos += mlen;
                    in_run = 0;
                    op_idx += 1;
                }
                let (bits, next_state) = codec.symbol_surprisal(state, lit)?;
                row.push(bits);
                state = next_state;
                orig_pos += 1;
                in_run += 1;
            }
        }

        Ok((ops, trailing_lits, literals, lit_costs))
    }

    fn encode_symbols_lz77(
        &self,
        syms: &[u32],
        lz_cfg: Lz77Config,
    ) -> Result<Vec<u8>, CodecError> {
        let (ops, trailing_lits, literals, lit_costs) = self.extract_lz77_literals(syms, lz_cfg)?;
        let segments = self.plan_segments(&lit_costs);
        self.encode_symbols_lz77_with_plan(syms, &ops, trailing_lits, &literals, &segments, lz_cfg)
    }

    fn encode_symbols_lz77_with_plan(
        &self,
        syms: &[u32],
        ops: &[(usize, usize, usize)],
        trailing_lits: usize,
        literals: &[u32],
        segments: &[PlannedSegment],
        lz_cfg: Lz77Config,
    ) -> Result<Vec<u8>, CodecError> {
        // 1. Encode compact LZ77 control stream
        let mut ctrl = Vec::with_capacity(ops.len() * 4 + 8);
        encode_varint(ops.len() as u64, &mut ctrl);
        encode_varint(trailing_lits as u64, &mut ctrl);
        if !ops.is_empty() {
            let mut bw = BitWriter::with_capacity(ops.len() * 4);
            for &(lit_run, mlen, mdist) in ops {
                write_length_prefix(&mut bw, lit_run, 3)?;
                encode_match_params(mlen, mdist, &lz_cfg, &mut bw)?;
            }
            ctrl.extend_from_slice(&bw.finish());
        }

        // 2. Encode literal fallthrough stream with Lockstep match-context stepping
        let lit_payload =
            self.encode_literals_with_ops(syms, ops, literals, segments)?;

        // 3. Frame: [ctrl_len (varint)] [ctrl] [lit_payload]
        let mut out = Vec::with_capacity(ctrl.len() + lit_payload.len() + 8);
        encode_varint(ctrl.len() as u64, &mut out);
        out.extend_from_slice(&ctrl);
        out.extend_from_slice(&lit_payload);
        Ok(out)
    }

    fn encode_literals_with_ops(
        &self,
        syms: &[u32],
        ops: &[(usize, usize, usize)],
        literals: &[u32],
        segments: &[PlannedSegment],
    ) -> Result<Vec<u8>, CodecError> {
        if literals.is_empty() {
            return Ok(Vec::new());
        }
        let k = self.codecs.len();
        let golomb_k = self.config.length_golomb_k;
        let mut states = vec![0u32; k];
        let mut op_idx = 0usize;
        let mut in_run = 0usize;
        let mut orig_pos = 0usize;

        macro_rules! step_matches_enc {
            () => {
                while op_idx < ops.len() && in_run == ops[op_idx].0 {
                    let mlen = ops[op_idx].1;
                    self.advance_all_syms(&mut states, &syms[orig_pos..orig_pos + mlen]);
                    orig_pos += mlen;
                    in_run = 0;
                    op_idx += 1;
                }
            };
        }

        match self.wire_mode {
            WireMode::PrefixContinuous => {
                let mut writer = BitWriter::with_capacity(literals.len() / 2 + 16);
                let mut cycle_idx = 0usize;
                for seg in segments {
                    while cycle_idx != seg.codec_idx {
                        write_length_prefix(&mut writer, 0, golomb_k)?;
                        cycle_idx = (cycle_idx + 1) % k;
                    }
                    write_length_prefix(&mut writer, seg.len, golomb_k)?;
                    self.on_segment_start(&mut states, seg.codec_idx);
                    let codec = &self.codecs[seg.codec_idx];
                    let CodecBackend::Prefix(ref compiled_states) = codec.backend else {
                        unreachable!()
                    };
                    for &sym in &literals[seg.start..seg.start + seg.len] {
                        step_matches_enc!();
                        codec.encode_one_prefix_vec(
                            compiled_states,
                            &mut states[seg.codec_idx],
                            sym,
                            &mut writer,
                        )?;
                        self.advance_inactive_sym(&mut states, seg.codec_idx, sym);
                        orig_pos += 1;
                        in_run += 1;
                    }
                    cycle_idx = (cycle_idx + 1) % k;
                }
                Ok(writer.finish())
            }
            WireMode::RangeContinuous => {
                let mut enc = RangeEncoder::new();
                let mut out = Vec::with_capacity(literals.len() / 2 + 16);
                let mut cycle_idx = 0usize;
                for seg in segments {
                    while cycle_idx != seg.codec_idx {
                        let mut sink = RangeLengthSink {
                            enc: &mut enc,
                            out: &mut out,
                        };
                        write_length_prefix(&mut sink, 0, golomb_k)?;
                        cycle_idx = (cycle_idx + 1) % k;
                    }
                    {
                        let mut sink = RangeLengthSink {
                            enc: &mut enc,
                            out: &mut out,
                        };
                        write_length_prefix(&mut sink, seg.len, golomb_k)?;
                    }
                    self.on_segment_start(&mut states, seg.codec_idx);
                    let codec = &self.codecs[seg.codec_idx];
                    let CodecBackend::Arithmetic(ref arith_states) = codec.backend else {
                        unreachable!()
                    };
                    for &sym in &literals[seg.start..seg.start + seg.len] {
                        step_matches_enc!();
                        encode_symbol_range(
                            arith_states,
                            &codec.single_sym_states,
                            codec.alphabet,
                            &mut states[seg.codec_idx],
                            sym,
                            &mut enc,
                            &mut out,
                        )?;
                        self.advance_inactive_sym(&mut states, seg.codec_idx, sym);
                        orig_pos += 1;
                        in_run += 1;
                    }
                    cycle_idx = (cycle_idx + 1) % k;
                }
                enc.finish(&mut out)?;
                Ok(out)
            }
            WireMode::ArithContinuous => {
                let mut enc = BitArithEncoder::new();
                let mut out = BitWriter::with_capacity(literals.len() / 2 + 16);
                let mut cycle_idx = 0usize;
                for seg in segments {
                    while cycle_idx != seg.codec_idx {
                        let mut sink = ArithLengthSink {
                            enc: &mut enc,
                            out: &mut out,
                        };
                        write_length_prefix(&mut sink, 0, golomb_k)?;
                        cycle_idx = (cycle_idx + 1) % k;
                    }
                    {
                        let mut sink = ArithLengthSink {
                            enc: &mut enc,
                            out: &mut out,
                        };
                        write_length_prefix(&mut sink, seg.len, golomb_k)?;
                    }
                    self.on_segment_start(&mut states, seg.codec_idx);
                    let codec = &self.codecs[seg.codec_idx];
                    let CodecBackend::Arithmetic(ref arith_states) = codec.backend else {
                        unreachable!()
                    };
                    for &sym in &literals[seg.start..seg.start + seg.len] {
                        step_matches_enc!();
                        encode_symbol_bit_arith(
                            arith_states,
                            &codec.single_sym_states,
                            codec.alphabet,
                            &mut states[seg.codec_idx],
                            sym,
                            &mut enc,
                            &mut out,
                        )?;
                        self.advance_inactive_sym(&mut states, seg.codec_idx, sym);
                        orig_pos += 1;
                        in_run += 1;
                    }
                    cycle_idx = (cycle_idx + 1) % k;
                }
                enc.finish(&mut out)?;
                Ok(out.finish())
            }
            WireMode::MixedFramed => {
                // MixedFramed segments are self-contained per segment
                self.encode_symbols_with_plan(literals, segments, false)
            }
        }
    }

    fn decode_symbols_lz77(
        &self,
        encoded: &[u8],
        expected_len: Option<usize>,
        lz_cfg: Lz77Config,
    ) -> Result<Vec<u32>, CodecError> {
        if expected_len == Some(0) && encoded.is_empty() {
            return Ok(Vec::new());
        }
        let (ctrl_len_u64, n0) = decode_varint(encoded)?;
        let ctrl_len = ctrl_len_u64 as usize;
        let pos = n0;
        if pos + ctrl_len > encoded.len() {
            return Err(CodecError::UnexpectedEof);
        }
        let ctrl = &encoded[pos..pos + ctrl_len];
        let lit_payload = &encoded[pos + ctrl_len..];

        let (num_ops_u64, n1) = decode_varint(ctrl)?;
        let num_ops = num_ops_u64 as usize;
        let (trailing_lits_u64, n2) = decode_varint(&ctrl[n1..])?;
        let trailing_lits = trailing_lits_u64 as usize;
        let cpos = n1 + n2;
        let mut ops = Vec::with_capacity(num_ops);
        let mut total_lits = trailing_lits;
        if num_ops > 0 {
            let mut br = BitReader::new(&ctrl[cpos..]);
            for _ in 0..num_ops {
                let lit_run = read_length_prefix(&mut br, 3)?;
                let (mlen, mdist) = decode_match_params(&lz_cfg, &mut br)?;
                total_lits = total_lits
                    .checked_add(lit_run)
                    .ok_or(CodecError::InvalidCodeword)?;
                ops.push((lit_run, mlen, mdist));
            }
        }

        if total_lits == 0 && ops.is_empty() {
            if let Some(exp) = expected_len {
                if exp != 0 {
                    return Err(CodecError::UnexpectedEof);
                }
            }
            return Ok(Vec::new());
        }

        let k = self.codecs.len();
        let golomb_k = self.config.length_golomb_k;
        let mut states = vec![0u32; k];
        let mut out = Vec::with_capacity(expected_len.unwrap_or(total_lits));
        let mut op_idx = 0usize;
        let mut in_run = 0usize;
        let mut lits_decoded = 0usize;

        macro_rules! step_matches_dec {
            () => {
                while op_idx < ops.len() && in_run == ops[op_idx].0 {
                    let mlen = ops[op_idx].1;
                    let mdist = ops[op_idx].2;
                    if mdist == 0 || mdist > out.len() {
                        return Err(CodecError::InvalidCodeword);
                    }
                    let start = out.len();
                    for _ in 0..mlen {
                        let s = out[out.len() - mdist];
                        out.push(s);
                    }
                    self.advance_all_syms(&mut states, &out[start..]);
                    in_run = 0;
                    op_idx += 1;
                }
            };
        }

        match self.wire_mode {
            WireMode::PrefixContinuous => {
                let mut reader = BitReader::new(lit_payload);
                let mut cycle_idx = 0usize;
                let mut consecutive_zeros = 0usize;
                while lits_decoded < total_lits {
                    let seg_len = read_length_prefix(&mut reader, golomb_k)?;
                    if seg_len == 0 {
                        consecutive_zeros += 1;
                        if consecutive_zeros >= k {
                            return Err(CodecError::InvalidCodeword);
                        }
                        cycle_idx = (cycle_idx + 1) % k;
                        continue;
                    }
                    consecutive_zeros = 0;
                    if lits_decoded.saturating_add(seg_len) > total_lits {
                        return Err(CodecError::InvalidCodeword);
                    }
                    self.on_segment_start(&mut states, cycle_idx);
                    let codec = &self.codecs[cycle_idx];
                    let CodecBackend::Prefix(ref compiled_states) = codec.backend else {
                        unreachable!()
                    };
                    for _ in 0..seg_len {
                        step_matches_dec!();
                        let sym = codec
                            .decode_one_prefix(
                                compiled_states,
                                &mut states[cycle_idx],
                                &mut reader,
                            )?
                            .ok_or(CodecError::InvalidCodeword)?;
                        out.push(sym);
                        self.advance_inactive_sym(&mut states, cycle_idx, sym);
                        in_run += 1;
                        lits_decoded += 1;
                    }
                    cycle_idx = (cycle_idx + 1) % k;
                }
                step_matches_dec!();
            }
            WireMode::RangeContinuous => {
                let mut dec = RangeDecoder::new(lit_payload);
                let mut cycle_idx = 0usize;
                let mut consecutive_zeros = 0usize;
                while lits_decoded < total_lits {
                    let seg_len = {
                        let mut src = RangeLengthSource { dec: &mut dec };
                        read_length_prefix(&mut src, golomb_k)?
                    };
                    if seg_len == 0 {
                        consecutive_zeros += 1;
                        if consecutive_zeros >= k {
                            return Err(CodecError::InvalidCodeword);
                        }
                        cycle_idx = (cycle_idx + 1) % k;
                        continue;
                    }
                    consecutive_zeros = 0;
                    if lits_decoded.saturating_add(seg_len) > total_lits {
                        return Err(CodecError::InvalidCodeword);
                    }
                    self.on_segment_start(&mut states, cycle_idx);
                    let codec = &self.codecs[cycle_idx];
                    let CodecBackend::Arithmetic(ref arith_states) = codec.backend else {
                        unreachable!()
                    };
                    for _ in 0..seg_len {
                        step_matches_dec!();
                        let sym = decode_symbol_range(
                            arith_states,
                            &codec.single_sym_states,
                            codec.alphabet,
                            &mut states[cycle_idx],
                            &mut dec,
                        )?
                        .ok_or(CodecError::InvalidCodeword)?;
                        out.push(sym);
                        self.advance_inactive_sym(&mut states, cycle_idx, sym);
                        in_run += 1;
                        lits_decoded += 1;
                    }
                    cycle_idx = (cycle_idx + 1) % k;
                }
                step_matches_dec!();
            }
            WireMode::ArithContinuous => {
                let mut dec = BitArithDecoder::new(lit_payload);
                let mut cycle_idx = 0usize;
                let mut consecutive_zeros = 0usize;
                while lits_decoded < total_lits {
                    let seg_len = {
                        let mut src = ArithLengthSource { dec: &mut dec };
                        read_length_prefix(&mut src, golomb_k)?
                    };
                    if seg_len == 0 {
                        consecutive_zeros += 1;
                        if consecutive_zeros >= k {
                            return Err(CodecError::InvalidCodeword);
                        }
                        cycle_idx = (cycle_idx + 1) % k;
                        continue;
                    }
                    consecutive_zeros = 0;
                    if lits_decoded.saturating_add(seg_len) > total_lits {
                        return Err(CodecError::InvalidCodeword);
                    }
                    self.on_segment_start(&mut states, cycle_idx);
                    let codec = &self.codecs[cycle_idx];
                    let CodecBackend::Arithmetic(ref arith_states) = codec.backend else {
                        unreachable!()
                    };
                    for _ in 0..seg_len {
                        step_matches_dec!();
                        let sym = decode_symbol_bit_arith(
                            arith_states,
                            &codec.single_sym_states,
                            codec.alphabet,
                            &mut states[cycle_idx],
                            &mut dec,
                        )?
                        .ok_or(CodecError::InvalidCodeword)?;
                        out.push(sym);
                        self.advance_inactive_sym(&mut states, cycle_idx, sym);
                        in_run += 1;
                        lits_decoded += 1;
                    }
                    cycle_idx = (cycle_idx + 1) % k;
                }
                step_matches_dec!();
            }
            WireMode::MixedFramed => {
                let literals = self.decode_symbols_impl(lit_payload, Some(total_lits))?;
                for sym in literals {
                    step_matches_dec!();
                    out.push(sym);
                    in_run += 1;
                }
                step_matches_dec!();
            }
        }

        if let Some(exp) = expected_len {
            if out.len() != exp {
                return Err(CodecError::InvalidCodeword);
            }
        }
        Ok(out)
    }

    /// Traces interleaved codec attribution over a UTF-8 string (`AlphabetKind::Utf8`).
    pub fn trace_str(&self, text: &str) -> Result<InterleavedTrace, CodecError> {
        if self.alphabet != AlphabetKind::Utf8 {
            return Err(CodecError::InvalidConfig(
                "trace_str requires AlphabetKind::Utf8",
            ));
        }
        let syms: Vec<u32> = text.chars().map(|c| c as u32).collect();
        self.trace_symbols(&syms)
    }

    /// Traces interleaved codec attribution over a word-segmented byte slice (`AlphabetKind::Words`).
    pub fn trace_words(&self, input: &[u8]) -> Result<InterleavedTrace, CodecError> {
        if !matches!(self.alphabet, AlphabetKind::Words { .. }) {
            return Err(CodecError::InvalidConfig(
                "trace_words requires AlphabetKind::Words",
            ));
        }
        let words: Vec<&[u8]> = WordSlices::new(input).collect();
        let costs = self.compute_word_costs(&words)?;
        let segments = self.plan_segments(&costs);
        let eos = self.config.framing == Framing::EosDelimited;
        let encoded = self.encode_words_with_plan(&words, &segments, eos)?;
        Ok(self.build_trace(&costs, &segments, encoded.len()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::format;
    use crate::alphabet::{ByteBpeTokenizer, Tokenizer, WordDictionary};
    use crate::codec::CodecConfig;
    use crate::model::{MarkovConfig, MarkovTrainer};

    fn train_byte_codec(corpus: &[u8], strategy: CodeStrategy, order: usize) -> CompiledCodec {
        let mut trainer = MarkovTrainer::new(MarkovConfig {
            order,
            alphabet: AlphabetKind::Bytes,
            max_states: 128,
            min_context_count: 1,
            ..MarkovConfig::default()
        })
        .unwrap();
        trainer.feed_bytes(corpus);
        let model = trainer.build().unwrap();
        CompiledCodec::compile(&model, CodecConfig::default().with_strategy(strategy)).unwrap()
    }

    #[test]
    fn length_prefix_roundtrip_all_k() {
        let test_vals = [0usize, 1, 2, 3, 7, 15, 16, 17, 31, 32, 48, 49, 100, 1024, 65535, 1_000_000];
        for k in [0u8, 2, 4, 8, 12] {
            let mut w = BitWriter::new();
            for &v in &test_vals {
                let before = w.bits_written();
                write_length_prefix(&mut w, v, k).unwrap();
                let written = w.bits_written() - before;
                assert_eq!(written, length_prefix_bits(v, k), "mismatch for v={v}, k={k}");
            }
            let bytes = w.finish();
            let mut r = BitReader::new(&bytes);
            for &v in &test_vals {
                assert_eq!(read_length_prefix(&mut r, k).unwrap(), v);
            }
        }
    }

    #[test]
    fn binary_interleaved_huffman_beats_single_codec_on_mixed_regime() {
        let prose_corpus = b"The quick brown fox jumps over the lazy dog. Compression works best when the statistical model matches the underlying language distribution. ";
        let json_corpus = br#"{"id":1042,"status":"ok","items":[{"k":"v1","n":12345},{"k":"v2","n":67890}],"active":true}"#;

        let c_prose = train_byte_codec(&prose_corpus.repeat(10), CodeStrategy::CanonicalHuffman, 2);
        let c_json = train_byte_codec(&json_corpus.repeat(10), CodeStrategy::CanonicalHuffman, 2);

        let interleaved = InterleavedCodec::new(
            vec![c_prose.clone(), c_json.clone()],
            InterleavedConfig::default(),
        )
        .unwrap();

        let mut mixed = Vec::new();
        for _ in 0..4 {
            mixed.extend_from_slice(prose_corpus);
            mixed.extend_from_slice(json_corpus);
        }

        // Length-declared roundtrip
        let enc = interleaved.encode_bytes(&mixed).unwrap();
        let dec = interleaved.decode_bytes_exact(&enc, mixed.len()).unwrap();
        assert_eq!(dec, mixed);

        // EOS-delimited roundtrip
        let enc_eos = interleaved.encode_bytes_eos(&mixed).unwrap();
        let dec_eos = interleaved.decode_bytes_eos(&enc_eos).unwrap();
        assert_eq!(dec_eos, mixed);

        // Must beat BOTH individual codecs!
        let enc_prose = c_prose.encode_bytes(&mixed).unwrap();
        let enc_json = c_json.encode_bytes(&mixed).unwrap();
        assert!(
            enc.len() < enc_prose.len() && enc.len() < enc_json.len(),
            "interleaved ({} B) should beat prose ({} B) and json ({} B)",
            enc.len(),
            enc_prose.len(),
            enc_json.len()
        );

        let trace = interleaved.trace_bytes(&mixed).unwrap();
        assert!(trace.switches >= 4);
        assert!(trace.codec_symbol_counts[0] > 0);
        assert!(trace.codec_symbol_counts[1] > 0);
    }

    #[test]
    fn binary_interleaved_empty_and_start_on_second_codec() {
        let a_corpus = b"aaaaaaaabbbbbbbb".repeat(20);
        let z_corpus = b"zzzzzzzzxxxxxxxx".repeat(20);
        let c0 = train_byte_codec(&a_corpus, CodeStrategy::CanonicalHuffman, 1);
        let c1 = train_byte_codec(&z_corpus, CodeStrategy::CanonicalHuffman, 1);

        let ic = InterleavedCodec::new(vec![c0, c1], InterleavedConfig::default()).unwrap();

        // Empty input (length-declared and EOS)
        let enc_empty = ic.encode_bytes(b"").unwrap();
        assert_eq!(ic.decode_bytes_exact(&enc_empty, 0).unwrap(), b"");
        let enc_empty_eos = ic.encode_bytes_eos(b"").unwrap();
        assert_eq!(ic.decode_bytes_eos(&enc_empty_eos).unwrap(), b"");

        // Starts on C1 (pure z_corpus)
        let input = b"zzzzzzzzxxxxxxxxzzzzzzzzxxxxxxxx";
        let enc = ic.encode_bytes_eos(input).unwrap();
        assert_eq!(ic.decode_bytes_eos(&enc).unwrap(), input);
        let trace = ic.trace_bytes(input).unwrap();
        assert_eq!(trace.segments.len(), 1);
        assert_eq!(trace.segments[0].codec_index, 1);
    }

    #[test]
    fn k_way_cyclic_interleaving_three_codecs_all_backends() {
        let r0 = b"the quick brown fox jumps over the lazy dog ".repeat(12);
        let r1 = b"0123456789 9876543210 1122334455 6677889900 ".repeat(12);
        let r2 = b"fn main() { let x: u32 = foo(bar(baz)); } ".repeat(12);

        let mut mixed = Vec::new();
        mixed.extend_from_slice(&r2[..120]); // starts on C2 (skips C0, C1)
        mixed.extend_from_slice(&r0[..120]); // wraps C2 -> C0 (0 skips)
        mixed.extend_from_slice(&r2[..120]); // jumps C0 -> C2 (1 skip over C1)
        mixed.extend_from_slice(&r1[..120]); // wraps C2 -> C0 -> C1 (1 skip over C0)

        for strategy in [
            CodeStrategy::CanonicalHuffman,
            CodeStrategy::GarsiaWachs,
            CodeStrategy::Range,
            CodeStrategy::Arithmetic,
        ] {
            let c0 = train_byte_codec(&r0, strategy, 1);
            let c1 = train_byte_codec(&r1, strategy, 1);
            let c2 = train_byte_codec(&r2, strategy, 1);

            for policy in [
                InterleaveContextPolicy::Lockstep,
                InterleaveContextPolicy::ResumeOwn,
                InterleaveContextPolicy::ResetPerSegment,
            ] {
                let ic = InterleavedCodec::new(
                    vec![c0.clone(), c1.clone(), c2.clone()],
                    InterleavedConfig::default().with_context_policy(policy),
                )
                .unwrap();

                let enc = ic.encode_bytes(&mixed).unwrap();
                let dec = ic
                    .decode_bytes_exact(&enc, mixed.len())
                    .unwrap_or_else(|e| panic!("length-declared decode failed for {strategy:?}/{policy:?}: {e}"));
                assert_eq!(
                    dec,
                    mixed,
                    "failed length-declared for {strategy:?}/{policy:?}"
                );

                let enc_eos = ic.encode_bytes_eos(&mixed).unwrap();
                let dec_eos = ic
                    .decode_bytes_eos(&enc_eos)
                    .unwrap_or_else(|e| panic!("EOS decode failed for {strategy:?}/{policy:?}: {e}"));
                assert_eq!(
                    dec_eos,
                    mixed,
                    "failed EOS for {strategy:?}/{policy:?}"
                );
            }
        }
    }

    #[test]
    fn streaming_hysteresis_and_mixed_backends_roundtrip() {
        let prose = b"hello world this is natural english text repeated nicely ".repeat(15);
        let hex = b"deadbeef0123456789abcdef0123456789abcdef ".repeat(15);

        let c_huff = train_byte_codec(&prose, CodeStrategy::CanonicalHuffman, 1);
        let c_range = train_byte_codec(&hex, CodeStrategy::Range, 1);

        // Mixed backend (Huffman + Range) with streaming hysteresis lookahead
        let ic = InterleavedCodec::new(
            vec![c_huff, c_range],
            InterleavedConfig::default().with_lookahead_window(Some(64)),
        )
        .unwrap();
        assert_eq!(ic.wire_mode, WireMode::MixedFramed);

        let mut mixed = Vec::new();
        mixed.extend_from_slice(&prose[..150]);
        mixed.extend_from_slice(&hex[..150]);
        mixed.extend_from_slice(&prose[..150]);

        let enc = ic.encode_bytes_eos(&mixed).unwrap();
        assert_eq!(ic.decode_bytes_eos(&enc).unwrap(), mixed);
    }

    #[test]
    fn utf8_tokens_words_and_ecic_serialization_roundtrip() {
        // 1. UTF-8
        let en = "Hello world! Compression with Markov models is fun. ".repeat(10);
        let emoji = "🚀✨🔥💡🎉🌟🚀✨🔥💡🎉🌟 ".repeat(10);
        let mut t0 = MarkovTrainer::new(MarkovConfig {
            order: 1,
            alphabet: AlphabetKind::Utf8,
            ..MarkovConfig::default()
        })
        .unwrap();
        t0.feed_str(&en);
        let mut t1 = MarkovTrainer::new(MarkovConfig {
            order: 1,
            alphabet: AlphabetKind::Utf8,
            ..MarkovConfig::default()
        })
        .unwrap();
        t1.feed_str(&emoji);
        let ic_utf8 = InterleavedCodec::new(
            vec![
                CompiledCodec::compile(&t0.build().unwrap(), CodecConfig::huffman()).unwrap(),
                CompiledCodec::compile(&t1.build().unwrap(), CodecConfig::huffman()).unwrap(),
            ],
            InterleavedConfig::default().with_framing(Framing::EosDelimited),
        )
        .unwrap();
        let text = format!("{en}{emoji}{en}");
        let enc_s = ic_utf8.encode_str_eos(&text).unwrap();
        assert_eq!(ic_utf8.decode_str_eos(&enc_s).unwrap(), text);

        // .ecic serialization roundtrip
        let bundle = ic_utf8.to_bytes();
        let loaded = InterleavedCodec::from_bytes(&bundle).unwrap();
        assert_eq!(loaded.decode_str_eos(&enc_s).unwrap(), text);

        // 2. BPE Tokens (shared tokenizer)
        let corpus = b"alpha beta gamma delta epsilon 12345 67890 ".repeat(12);
        let bpe = ByteBpeTokenizer::train(&corpus, 300);
        let toks_a = bpe.encode_bytes(&b"alpha beta gamma ".repeat(12));
        let toks_b = bpe.encode_bytes(&b"12345 67890 12345 ".repeat(12));
        let alpha_tok = AlphabetKind::Tokens {
            vocab_size: bpe.vocab_size() as u32,
        };
        let mut ta = MarkovTrainer::new(MarkovConfig {
            order: 1,
            alphabet: alpha_tok,
            ..MarkovConfig::default()
        })
        .unwrap();
        ta.feed_symbols(&toks_a);
        let mut tb = MarkovTrainer::new(MarkovConfig {
            order: 1,
            alphabet: alpha_tok,
            ..MarkovConfig::default()
        })
        .unwrap();
        tb.feed_symbols(&toks_b);
        let ic_tok = InterleavedCodec::new(
            vec![
                CompiledCodec::compile(&ta.build().unwrap(), CodecConfig::huffman()).unwrap(),
                CompiledCodec::compile(&tb.build().unwrap(), CodecConfig::huffman()).unwrap(),
            ],
            InterleavedConfig::default(),
        )
        .unwrap();
        let mut mixed_toks = Vec::new();
        mixed_toks.extend_from_slice(&toks_a[..40]);
        mixed_toks.extend_from_slice(&toks_b[..40]);
        let enc_t = ic_tok.encode_symbols(&mixed_toks).unwrap();
        assert_eq!(
            ic_tok.decode_symbols_exact(&enc_t, mixed_toks.len()).unwrap(),
            mixed_toks
        );

        // 3. Words (shared segmentation, independent dictionaries)
        let w0 = b"the quick brown fox jumps over the lazy dog ".repeat(12);
        let w1 = b"select from where group order limit offset ".repeat(12);
        let dict0 = WordDictionary::train(&w0, 64, 1);
        let dict1 = WordDictionary::train(&w1, 64, 1);
        let mut tw0 = MarkovTrainer::new(MarkovConfig {
            order: 1,
            alphabet: AlphabetKind::Words {
                vocab_size: dict0.vocab_size(),
            },
            ..MarkovConfig::default()
        })
        .unwrap();
        tw0.feed_words(&w0, &dict0);
        let mut tw1 = MarkovTrainer::new(MarkovConfig {
            order: 1,
            alphabet: AlphabetKind::Words {
                vocab_size: dict1.vocab_size(),
            },
            ..MarkovConfig::default()
        })
        .unwrap();
        tw1.feed_words(&w1, &dict1);
        let cw0 =
            CompiledCodec::compile_words(&tw0.build().unwrap(), dict0, CodecConfig::range())
                .unwrap();
        let cw1 =
            CompiledCodec::compile_words(&tw1.build().unwrap(), dict1, CodecConfig::range())
                .unwrap();
        let ic_words = InterleavedCodec::new(vec![cw0, cw1], InterleavedConfig::default()).unwrap();
        let mut mixed_w = Vec::new();
        mixed_w.extend_from_slice(&w0[..120]);
        mixed_w.extend_from_slice(&w1[..120]);
        let (enc_w, wcount) = ic_words.encode_words(&mixed_w).unwrap();
        assert_eq!(ic_words.decode_words_exact(&enc_w, wcount).unwrap(), mixed_w);
        let (enc_w_eos, _) = ic_words.encode_words_eos(&mixed_w).unwrap();
        assert_eq!(ic_words.decode_words_eos(&enc_w_eos).unwrap(), mixed_w);
    }

    #[test]
    fn rejects_incompatible_alphabets_or_too_few_codecs() {
        let c_bytes = train_byte_codec(b"hello world", CodeStrategy::CanonicalHuffman, 1);
        let mut t_utf8 = MarkovTrainer::new(MarkovConfig {
            order: 1,
            alphabet: AlphabetKind::Utf8,
            ..MarkovConfig::default()
        })
        .unwrap();
        t_utf8.feed_str("hello world");
        let c_utf8 =
            CompiledCodec::compile(&t_utf8.build().unwrap(), CodecConfig::huffman()).unwrap();

        assert!(InterleavedCodec::new(vec![c_bytes.clone()], InterleavedConfig::default()).is_err());
        assert!(InterleavedCodec::new(vec![c_bytes, c_utf8], InterleavedConfig::default()).is_err());
    }
}
