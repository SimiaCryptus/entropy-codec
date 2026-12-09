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

use alloc::collections::BinaryHeap;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;
use core::cmp::Ordering;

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
/// Multiscale `.ecic` binary format version (adds non-cyclic routing mode & transition selector tables).
pub const ECIC_VERSION_V3: u8 = 3;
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

/// Selector coding strategy for [`InterleaveRoutingMode::NonCyclic`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum MuxSelectorCoding {
    /// Truncated-binary uniform code over the $K - 1$ candidate next codecs (0 bits when $K = 2$).
    #[default]
    Uniform,
    /// Static canonical Huffman transition codes conditioned on the previous codec $k$.
    /// Ideal for hub-and-spoke multiscale transitions (e.g., Base Language <-> Topical codecs).
    TransitionCoded,
}

/// Segment-switching routing mode for [`InterleavedCodec`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum InterleaveRoutingMode {
    /// Existing v1/v2 fixed cyclic progression ($C_0 \to C_1 \to \dots \to C_{K-1} \to C_0$)
    /// using 1-bit zero-length skip segments.
    #[default]
    Cyclic,
    /// Non-cyclic direct multiplexer (`.ecic` v3): emits an explicit next-codec selector on
    /// every segment switch without cyclic skip penalties.
    NonCyclic { selector: MuxSelectorCoding },
}

impl InterleaveRoutingMode {
    #[inline]
    pub fn is_non_cyclic(&self) -> bool {
        matches!(self, InterleaveRoutingMode::NonCyclic { .. })
    }

    pub fn as_str(&self) -> &'static str {
        match self {
            InterleaveRoutingMode::Cyclic => "cyclic",
            InterleaveRoutingMode::NonCyclic {
                selector: MuxSelectorCoding::Uniform,
            } => "non-cyclic(uniform)",
            InterleaveRoutingMode::NonCyclic {
                selector: MuxSelectorCoding::TransitionCoded,
            } => "non-cyclic(transition)",
        }
    }
}

/// Transition weight table for [`MuxSelectorCoding::TransitionCoded`].
///
/// Stores positive `u16` weights for the initial codec prior (`len == K`) and for each
/// previous codec row (`K` rows of length `K - 1`, ordered by ascending `next_idx != prev_idx`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MuxTransitionTable {
    /// Initial codec prior weights (`len == K`, all `>= 1`).
    pub initial_weights: Vec<u16>,
    /// Conditional transition weights `rows[prev][slot]` (`K` rows of `K - 1`, all `>= 1`).
    pub transition_weights: Vec<Vec<u16>>,
}

impl MuxTransitionTable {
    /// Creates a uniform transition table for `k >= 2` codecs.
    pub fn uniform(k: usize) -> Self {
        let initial_weights = vec![1u16; k];
        let transition_weights = vec![vec![1u16; k.saturating_sub(1)]; k];
        Self {
            initial_weights,
            transition_weights,
        }
    }

    /// Creates a validated transition table from explicit positive weights.
    pub fn new(
        initial_weights: Vec<u16>,
        transition_weights: Vec<Vec<u16>>,
    ) -> Result<Self, CodecError> {
        let k = initial_weights.len();
        if k < 2 || k > 255 {
            return Err(CodecError::InvalidConfig(
                "MuxTransitionTable requires 2..=255 codecs",
            ));
        }
        if transition_weights.len() != k {
            return Err(CodecError::InvalidConfig(
                "MuxTransitionTable row count must match K",
            ));
        }
        if initial_weights.iter().any(|&w| w == 0) {
            return Err(CodecError::InvalidConfig(
                "MuxTransitionTable initial weights must be >= 1",
            ));
        }
        for row in &transition_weights {
            if row.len() != k - 1 || row.iter().any(|&w| w == 0) {
                return Err(CodecError::InvalidConfig(
                    "MuxTransitionTable rows must have K - 1 weights >= 1",
                ));
            }
        }
        Ok(Self {
            initial_weights,
            transition_weights,
        })
    }

    /// Builds a Laplace-smoothed (`+1`) transition table from empirical initial and
    /// `K x K` transition counts, scaling counts cleanly into `1..=65535`.
    pub fn from_counts(k: usize, initial_counts: &[usize], transition_counts: &[Vec<usize>]) -> Self {
        let scale_row = |counts: &[usize]| -> Vec<u16> {
            let max_c = counts.iter().copied().max().unwrap_or(0).saturating_add(1);
            counts
                .iter()
                .map(|&c| {
                    let v = c.saturating_add(1);
                    if max_c <= u16::MAX as usize {
                        v as u16
                    } else {
                        let scaled = ((v as u64) * (u16::MAX as u64) / (max_c as u64)).max(1);
                        scaled as u16
                    }
                })
                .collect()
        };

        let init_slice: Vec<usize> = (0..k)
            .map(|i| initial_counts.get(i).copied().unwrap_or(0))
            .collect();
        let initial_weights = scale_row(&init_slice);

        let mut transition_weights = Vec::with_capacity(k);
        for prev in 0..k {
            let mut row_counts = Vec::with_capacity(k.saturating_sub(1));
            for next in 0..k {
                if next == prev {
                    continue;
                }
                let c = transition_counts
                    .get(prev)
                    .and_then(|r| r.get(next))
                    .copied()
                    .unwrap_or(0);
                row_counts.push(c);
            }
            transition_weights.push(scale_row(&row_counts));
        }

        Self {
            initial_weights,
            transition_weights,
        }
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
    /// Segment-switching routing mode (`Cyclic` v1/v2 default, or `NonCyclic` v3 multiplexer).
    pub routing_mode: InterleaveRoutingMode,
    /// Optional static transition weights used when `routing_mode` is
    /// `InterleaveRoutingMode::NonCyclic { selector: MuxSelectorCoding::TransitionCoded }`.
    pub transition_table: Option<MuxTransitionTable>,
}

impl Default for InterleavedConfig {
    fn default() -> Self {
        Self {
            framing: Framing::LengthDeclared,
            context_policy: InterleaveContextPolicy::Lockstep,
            length_golomb_k: DEFAULT_LENGTH_GOLOMB_K,
            lookahead_window: None,
            lz77: None,
            routing_mode: InterleaveRoutingMode::Cyclic,
            transition_table: None,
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

    pub fn with_routing_mode(mut self, mode: InterleaveRoutingMode) -> Self {
        self.routing_mode = mode;
        self
    }

    pub fn with_transition_table(mut self, table: Option<MuxTransitionTable>) -> Self {
        self.transition_table = table;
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

/// Compact canonical Huffman prefix code over `1..=255` selector symbols.
#[derive(Debug, Clone)]
struct SmallHuffmanCode {
    /// MSB-first canonical codeword per symbol.
    codes: Vec<u32>,
    /// Bit length per symbol (0 iff `num_syms == 1`).
    lens: Vec<u8>,
    /// Maximum codeword length.
    max_len: u8,
    /// Canonical decode tables indexed by bit length `1..=max_len`.
    first_code: Vec<u32>,
    count_at_len: Vec<u16>,
    first_sym_idx: Vec<u16>,
    sorted_syms: Vec<u8>,
}

impl SmallHuffmanCode {
    fn from_weights(weights: &[u16]) -> Self {
        let m = weights.len();
        if m <= 1 {
            return Self {
                codes: vec![0; m],
                lens: vec![0; m],
                max_len: 0,
                first_code: Vec::new(),
                count_at_len: Vec::new(),
                first_sym_idx: Vec::new(),
                sorted_syms: if m == 1 { vec![0] } else { Vec::new() },
            };
        }

        // Build Huffman tree via O(M^2) minimum-pair merge (M <= 255).
        let mut nodes_weight: Vec<u64> = weights.iter().map(|&w| (w as u64).max(1)).collect();
        let mut nodes_left: Vec<Option<usize>> = vec![None; m];
        let mut nodes_right: Vec<Option<usize>> = vec![None; m];
        let mut active: Vec<usize> = (0..m).collect();

        while active.len() > 1 {
            // Find two smallest active nodes (deterministic tie-break by node index)
            let mut min1_pos = 0usize;
            for p in 1..active.len() {
                let a = active[p];
                let b = active[min1_pos];
                if nodes_weight[a] < nodes_weight[b]
                    || (nodes_weight[a] == nodes_weight[b] && a < b)
                {
                    min1_pos = p;
                }
            }
            let n1 = active.swap_remove(min1_pos);

            let mut min2_pos = 0usize;
            for p in 1..active.len() {
                let a = active[p];
                let b = active[min2_pos];
                if nodes_weight[a] < nodes_weight[b]
                    || (nodes_weight[a] == nodes_weight[b] && a < b)
                {
                    min2_pos = p;
                }
            }
            let n2 = active.swap_remove(min2_pos);

            let parent = nodes_weight.len();
            nodes_weight.push(nodes_weight[n1].saturating_add(nodes_weight[n2]));
            nodes_left.push(Some(n1));
            nodes_right.push(Some(n2));
            active.push(parent);
        }

        // Compute leaf depths via explicit stack
        let mut lens = vec![0u8; m];
        let root = active[0];
        let mut stack: Vec<(usize, u8)> = vec![(root, 0)];
        while let Some((node, depth)) = stack.pop() {
            if node < m {
                lens[node] = depth.max(1);
            } else {
                if let Some(l) = nodes_left[node] {
                    stack.push((l, depth + 1));
                }
                if let Some(r) = nodes_right[node] {
                    stack.push((r, depth + 1));
                }
            }
        }

        let max_len = lens.iter().copied().max().unwrap_or(1);
        let mut order: Vec<usize> = (0..m).collect();
        order.sort_by_key(|&s| (lens[s], s));

        let mut count_at_len = vec![0u16; max_len as usize + 1];
        for &l in &lens {
            count_at_len[l as usize] += 1;
        }

        let mut first_code = vec![0u32; max_len as usize + 1];
        let mut first_sym_idx = vec![0u16; max_len as usize + 1];
        let mut code: u32 = 0;
        let mut sym_idx: u16 = 0;
        for l in 1..=(max_len as usize) {
            first_code[l] = code;
            first_sym_idx[l] = sym_idx;
            code = (code + count_at_len[l] as u32) << 1;
            sym_idx += count_at_len[l];
        }

        let mut codes = vec![0u32; m];
        let mut next_code = first_code.clone();
        let mut sorted_syms = Vec::with_capacity(m);
        for &s in &order {
            let l = lens[s] as usize;
            codes[s] = next_code[l];
            next_code[l] += 1;
            sorted_syms.push(s as u8);
        }

        Self {
            codes,
            lens,
            max_len,
            first_code,
            count_at_len,
            first_sym_idx,
            sorted_syms,
        }
    }

    #[inline]
    fn bit_len(&self, sym: usize) -> usize {
        self.lens[sym] as usize
    }

    fn encode<S: LengthBitSink>(&self, sink: &mut S, sym: usize) -> Result<(), CodecError> {
        let l = self.lens[sym];
        if l == 0 {
            return Ok(());
        }
        let code = self.codes[sym];
        for b in (0..l).rev() {
            sink.put_bits((code >> b) & 1, 1)?;
        }
        Ok(())
    }

    fn decode<S: LengthBitSource>(&self, src: &mut S) -> Result<usize, CodecError> {
        if self.max_len == 0 {
            return Ok(0);
        }
        let mut code: u32 = 0;
        for l in 1..=(self.max_len as usize) {
            code = (code << 1) | src.get_bits(1)?;
            let count = self.count_at_len[l] as u32;
            let fc = self.first_code[l];
            if count > 0 && code >= fc && code - fc < count {
                let idx = self.first_sym_idx[l] as usize + (code - fc) as usize;
                return Ok(self.sorted_syms[idx] as usize);
            }
        }
        Err(CodecError::InvalidCodeword)
    }
}

/// Compiled transition selector tables for [`MuxSelectorCoding::TransitionCoded`].
#[derive(Debug, Clone)]
struct CompiledTransitionCoder {
    initial: SmallHuffmanCode,
    rows: Vec<SmallHuffmanCode>,
}

impl CompiledTransitionCoder {
    fn from_table(table: &MuxTransitionTable) -> Self {
        let initial = SmallHuffmanCode::from_weights(&table.initial_weights);
        let rows = table
            .transition_weights
            .iter()
            .map(|r| SmallHuffmanCode::from_weights(r))
            .collect();
        Self { initial, rows }
    }
}

/// A composite codec that interleaves $K \ge 2$ compatible [`CompiledCodec`]s
/// using either cyclic progression (v1/v2) or non-cyclic direct multiplexing (v3).
#[derive(Debug, Clone)]
pub struct InterleavedCodec {
    codecs: Vec<CompiledCodec>,
    config: InterleavedConfig,
    alphabet: AlphabetKind,
    wire_mode: WireMode,
    transition_coder: Option<CompiledTransitionCoder>,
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

#[inline]
fn map_next_to_slot(prev: usize, next: usize) -> usize {
    debug_assert!(prev != next);
    if next < prev {
        next
    } else {
        next - 1
    }
}

#[inline]
fn map_slot_to_next(prev: usize, slot: usize) -> usize {
    if slot < prev {
        slot
    } else {
        slot + 1
    }
}

/// Exact bit length of truncated-binary coding `val` in `0..alphabet_size`.
#[inline]
pub fn truncated_binary_bits(val: usize, alphabet_size: usize) -> usize {
    debug_assert!(alphabet_size >= 1 && val < alphabet_size);
    if alphabet_size <= 1 {
        return 0;
    }
    let b = (usize::BITS - 1 - alphabet_size.leading_zeros()) as usize;
    let u = (1usize << (b + 1)) - alphabet_size;
    if val < u {
        b
    } else {
        b + 1
    }
}

/// Writes `val` in `0..alphabet_size` using truncated-binary coding with symmetric bit-widths
/// so `BitWriter`, `RangeEncoder`, and `BitArithEncoder` stay bit-identical.
fn write_truncated_binary<S: LengthBitSink>(
    sink: &mut S,
    val: usize,
    alphabet_size: usize,
) -> Result<(), CodecError> {
    debug_assert!(alphabet_size >= 1 && val < alphabet_size);
    if alphabet_size <= 1 {
        return Ok(());
    }
    let b = (usize::BITS - 1 - alphabet_size.leading_zeros()) as u8;
    let u = (1usize << (b + 1)) - alphabet_size;
    if val < u {
        sink.put_bits(val as u32, b)?;
    } else {
        let w = val + u;
        sink.put_bits((w >> 1) as u32, b)?;
        sink.put_bits((w & 1) as u32, 1)?;
    }
    Ok(())
}

/// Reads a value in `0..alphabet_size` encoded by [`write_truncated_binary`].
fn read_truncated_binary<S: LengthBitSource>(
    src: &mut S,
    alphabet_size: usize,
) -> Result<usize, CodecError> {
    if alphabet_size <= 1 {
        return Ok(0);
    }
    let b = (usize::BITS - 1 - alphabet_size.leading_zeros()) as u8;
    let u = (1usize << (b + 1)) - alphabet_size;
    let prefix = src.get_bits(b)? as usize;
    if prefix < u {
        Ok(prefix)
    } else {
        let extra = src.get_bits(1)? as usize;
        let val = ((prefix << 1) | extra)
            .checked_sub(u)
            .ok_or(CodecError::InvalidCodeword)?;
        if val >= alphabet_size {
            return Err(CodecError::InvalidCodeword);
        }
        Ok(val)
    }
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
        let transition_coder = match config.routing_mode {
            InterleaveRoutingMode::NonCyclic {
                selector: MuxSelectorCoding::TransitionCoded,
            } => {
                let table = match config.transition_table.as_ref() {
                    Some(t) => {
                        if t.initial_weights.len() != codecs.len()
                            || t.transition_weights.len() != codecs.len()
                            || t.transition_weights
                                .iter()
                                .any(|r| r.len() != codecs.len() - 1)
                        {
                            return Err(CodecError::InvalidConfig(
                                "transition_table dimensions do not match codec count K",
                            ));
                        }
                        t.clone()
                    }
                    None => MuxTransitionTable::uniform(codecs.len()),
                };
                Some(CompiledTransitionCoder::from_table(&table))
            }
            _ => None,
        };
        Ok(Self {
            codecs,
            config,
            alphabet,
            wire_mode,
            transition_coder,
        })
    }

    /// Routing mode (`Cyclic` or `NonCyclic`).
    #[inline]
    pub fn routing_mode(&self) -> InterleaveRoutingMode {
        self.config.routing_mode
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
    ///
    /// Emits v1/v2 for `InterleaveRoutingMode::Cyclic` (full backward compatibility) and
    /// v3 for `InterleaveRoutingMode::NonCyclic`.
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(64 + self.codecs.len() * 1024);
        out.extend_from_slice(ECIC_MAGIC);
        let version = if self.config.routing_mode.is_non_cyclic() {
            ECIC_VERSION_V3
        } else if self.config.lz77.is_some() {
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

        if version >= ECIC_VERSION_V3 {
            match self.config.routing_mode {
                InterleaveRoutingMode::Cyclic => {
                    out.push(0u8);
                }
                InterleaveRoutingMode::NonCyclic {
                    selector: MuxSelectorCoding::Uniform,
                } => {
                    out.push(1u8);
                }
                InterleaveRoutingMode::NonCyclic {
                    selector: MuxSelectorCoding::TransitionCoded,
                } => {
                    out.push(2u8);
                    if let Some(ref tbl) = self.config.transition_table {
                        out.push(1u8);
                        for &w in &tbl.initial_weights {
                            out.extend_from_slice(&w.to_le_bytes());
                        }
                        for row in &tbl.transition_weights {
                            for &w in row {
                                out.extend_from_slice(&w.to_le_bytes());
                            }
                        }
                    } else {
                        out.push(0u8);
                    }
                }
            }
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

    /// Deserializes an `.ecic` interleaved codec bundle (v1, v2, or v3), verifying magic, version, and CRC-32.
    pub fn from_bytes(data: &[u8]) -> Result<Self, CodecError> {
        if data.len() < 16 {
            return Err(CodecError::InvalidFormat("truncated .ecic header"));
        }
        if &data[0..4] != ECIC_MAGIC {
            return Err(CodecError::InvalidFormat("bad .ecic magic"));
        }
        let version = data[4];
        if version != ECIC_VERSION && version != ECIC_VERSION_V2 && version != ECIC_VERSION_V3 {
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

        let (routing_mode, transition_table) = if version >= ECIC_VERSION_V3 {
            if pos >= payload.len() {
                return Err(CodecError::InvalidFormat("truncated .ecic v3 routing mode"));
            }
            let rbyte = payload[pos];
            pos += 1;
            match rbyte {
                0 => (InterleaveRoutingMode::Cyclic, None),
                1 => (
                    InterleaveRoutingMode::NonCyclic {
                        selector: MuxSelectorCoding::Uniform,
                    },
                    None,
                ),
                2 => {
                    if pos >= payload.len() {
                        return Err(CodecError::InvalidFormat(
                            "truncated .ecic v3 transition table flag",
                        ));
                    }
                    let has_tbl = payload[pos];
                    pos += 1;
                    let tbl = if has_tbl != 0 {
                        let init_bytes = num_codecs * 2;
                        let row_bytes = num_codecs * (num_codecs - 1) * 2;
                        if pos + init_bytes + row_bytes > payload.len() {
                            return Err(CodecError::InvalidFormat(
                                "truncated .ecic v3 transition table",
                            ));
                        }
                        let mut initial_weights = Vec::with_capacity(num_codecs);
                        for _ in 0..num_codecs {
                            initial_weights
                                .push(u16::from_le_bytes([payload[pos], payload[pos + 1]]));
                            pos += 2;
                        }
                        let mut transition_weights = Vec::with_capacity(num_codecs);
                        for _ in 0..num_codecs {
                            let mut row = Vec::with_capacity(num_codecs - 1);
                            for _ in 0..(num_codecs - 1) {
                                row.push(u16::from_le_bytes([payload[pos], payload[pos + 1]]));
                                pos += 2;
                            }
                            transition_weights.push(row);
                        }
                        Some(MuxTransitionTable::new(initial_weights, transition_weights)?)
                    } else {
                        None
                    };
                    (
                        InterleaveRoutingMode::NonCyclic {
                            selector: MuxSelectorCoding::TransitionCoded,
                        },
                        tbl,
                    )
                }
                _ => {
                    return Err(CodecError::InvalidFormat(
                        "invalid .ecic v3 routing mode",
                    ))
                }
            }
        } else {
            (InterleaveRoutingMode::Cyclic, None)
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
            routing_mode,
            transition_table,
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

    #[inline]
    fn initial_selector_cost_bits(&self, codec_idx: usize) -> f64 {
        let k = self.codecs.len();
        match self.config.routing_mode {
            InterleaveRoutingMode::Cyclic => (codec_idx as f64) * self.skip_bit_cost(),
            InterleaveRoutingMode::NonCyclic { selector } => {
                if self.wire_mode == WireMode::MixedFramed {
                    return 8.0;
                }
                match selector {
                    MuxSelectorCoding::Uniform => truncated_binary_bits(codec_idx, k) as f64,
                    MuxSelectorCoding::TransitionCoded => self
                        .transition_coder
                        .as_ref()
                        .map(|tc| tc.initial.bit_len(codec_idx) as f64)
                        .unwrap_or_else(|| truncated_binary_bits(codec_idx, k) as f64),
                }
            }
        }
    }

    #[inline]
    fn transition_selector_cost_bits(&self, prev: usize, next: usize) -> f64 {
        let k = self.codecs.len();
        match self.config.routing_mode {
            InterleaveRoutingMode::Cyclic => {
                (cyclic_skips(prev, next, k) as f64) * self.skip_bit_cost()
            }
            InterleaveRoutingMode::NonCyclic { selector } => {
                if self.wire_mode == WireMode::MixedFramed {
                    return 8.0;
                }
                let slot = map_next_to_slot(prev, next);
                match selector {
                    MuxSelectorCoding::Uniform => truncated_binary_bits(slot, k - 1) as f64,
                    MuxSelectorCoding::TransitionCoded => self
                        .transition_coder
                        .as_ref()
                        .map(|tc| tc.rows[prev].bit_len(slot) as f64)
                        .unwrap_or_else(|| truncated_binary_bits(slot, k - 1) as f64),
                }
            }
        }
    }

    fn write_segment_header_continuous<S: LengthBitSink>(
        &self,
        sink: &mut S,
        prev_codec: Option<usize>,
        seg_codec: usize,
        seg_len: usize,
        cycle_idx: &mut usize,
    ) -> Result<(), CodecError> {
        let k = self.codecs.len();
        let golomb_k = self.config.length_golomb_k;
        match self.config.routing_mode {
            InterleaveRoutingMode::Cyclic => {
                while *cycle_idx != seg_codec {
                    write_length_prefix(sink, 0, golomb_k)?;
                    *cycle_idx = (*cycle_idx + 1) % k;
                }
                write_length_prefix(sink, seg_len, golomb_k)?;
                *cycle_idx = (*cycle_idx + 1) % k;
                Ok(())
            }
            InterleaveRoutingMode::NonCyclic { selector } => {
                write_length_prefix(sink, seg_len, golomb_k)?;
                match prev_codec {
                    None => match selector {
                        MuxSelectorCoding::Uniform => write_truncated_binary(sink, seg_codec, k),
                        MuxSelectorCoding::TransitionCoded => {
                            if let Some(ref tc) = self.transition_coder {
                                tc.initial.encode(sink, seg_codec)
                            } else {
                                write_truncated_binary(sink, seg_codec, k)
                            }
                        }
                    },
                    Some(prev) => {
                        let slot = map_next_to_slot(prev, seg_codec);
                        match selector {
                            MuxSelectorCoding::Uniform => {
                                write_truncated_binary(sink, slot, k - 1)
                            }
                            MuxSelectorCoding::TransitionCoded => {
                                if let Some(ref tc) = self.transition_coder {
                                    tc.rows[prev].encode(sink, slot)
                                } else {
                                    write_truncated_binary(sink, slot, k - 1)
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    fn write_eos_continuous<S: LengthBitSink>(&self, sink: &mut S) -> Result<(), CodecError> {
        let golomb_k = self.config.length_golomb_k;
        match self.config.routing_mode {
            InterleaveRoutingMode::Cyclic => {
                for _ in 0..self.codecs.len() {
                    write_length_prefix(sink, 0, golomb_k)?;
                }
                Ok(())
            }
            InterleaveRoutingMode::NonCyclic { .. } => write_length_prefix(sink, 0, golomb_k),
        }
    }

    fn read_segment_header_continuous<S: LengthBitSource>(
        &self,
        src: &mut S,
        prev_codec: Option<usize>,
        cycle_idx: &mut usize,
        eos_allowed: bool,
    ) -> Result<Option<(usize, usize)>, CodecError> {
        let k = self.codecs.len();
        let golomb_k = self.config.length_golomb_k;
        match self.config.routing_mode {
            InterleaveRoutingMode::Cyclic => {
                let mut consecutive_zeros = 0usize;
                loop {
                    let seg_len = read_length_prefix(src, golomb_k)?;
                    if seg_len == 0 {
                        consecutive_zeros += 1;
                        if eos_allowed && consecutive_zeros >= k {
                            return Ok(None);
                        }
                        if consecutive_zeros >= k {
                            return Err(CodecError::InvalidCodeword);
                        }
                        *cycle_idx = (*cycle_idx + 1) % k;
                        continue;
                    }
                    let cid = *cycle_idx;
                    *cycle_idx = (*cycle_idx + 1) % k;
                    return Ok(Some((cid, seg_len)));
                }
            }
            InterleaveRoutingMode::NonCyclic { selector } => {
                let seg_len = read_length_prefix(src, golomb_k)?;
                if seg_len == 0 {
                    if eos_allowed {
                        return Ok(None);
                    }
                    return Err(CodecError::InvalidCodeword);
                }
                let cid = match prev_codec {
                    None => match selector {
                        MuxSelectorCoding::Uniform => read_truncated_binary(src, k)?,
                        MuxSelectorCoding::TransitionCoded => {
                            if let Some(ref tc) = self.transition_coder {
                                tc.initial.decode(src)?
                            } else {
                                read_truncated_binary(src, k)?
                            }
                        }
                    },
                    Some(prev) => {
                        let slot = match selector {
                            MuxSelectorCoding::Uniform => read_truncated_binary(src, k - 1)?,
                            MuxSelectorCoding::TransitionCoded => {
                                if let Some(ref tc) = self.transition_coder {
                                    tc.rows[prev].decode(src)?
                                } else {
                                    read_truncated_binary(src, k - 1)?
                                }
                            }
                        };
                        map_slot_to_next(prev, slot)
                    }
                };
                if cid >= k {
                    return Err(CodecError::InvalidCodeword);
                }
                Ok(Some((cid, seg_len)))
            }
        }
    }

    fn plan_viterbi_dp(&self, costs: &[Vec<f64>]) -> Vec<PlannedSegment> {
        let k = self.codecs.len();
        let n = costs[0].len();
        let lambda = self.segment_len_cost_bits(32) as f64 + self.flush_penalty_bits();

        let mut dp_prev = vec![0.0f64; k];
        let mut dp_curr = vec![0.0f64; k];
        let mut back = vec![0u8; n * k];

        for c in 0..k {
            dp_prev[c] = self.initial_selector_cost_bits(c) + lambda + costs[c][0];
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
                    let sw = lambda + self.transition_selector_cost_bits(p, c);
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
        let flush_pen = self.flush_penalty_bits();

        // Choose initial active codec over the first min(window, n) symbols
        let init_end = n.min(window);
        let mut active = 0usize;
        let mut best_init = f64::INFINITY;
        for c in 0..k {
            let mut sum =
                self.initial_selector_cost_bits(c) + self.segment_len_cost_bits(init_end) as f64;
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
                let thresh = self.transition_selector_cost_bits(active, b)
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

    #[cfg(test)]
    fn total_plan_cost(&self, costs: &[Vec<f64>], segments: &[PlannedSegment]) -> f64 {
        let flush_pen = self.flush_penalty_bits();
        let mut total = 0.0f64;
        for (idx, seg) in segments.iter().enumerate() {
            let sel_cost = if idx == 0 {
                self.initial_selector_cost_bits(seg.codec_idx)
            } else {
                self.transition_selector_cost_bits(segments[idx - 1].codec_idx, seg.codec_idx)
            };
            total += sel_cost + self.segment_len_cost_bits(seg.len) as f64 + flush_pen;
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
        Self::coalesce_adjacent(&mut segments);
        if segments.len() <= 1 {
            return segments;
        }

        // Precompute O(N * K) prefix sums so any segment's symbol cost is O(1).
        let mut prefix: Vec<Vec<f64>> = Vec::with_capacity(k);
        for row in costs.iter().take(k) {
            let mut p = Vec::with_capacity(n + 1);
            p.push(0.0);
            let mut acc = 0.0f64;
            for &val in row {
                acc += val;
                p.push(acc);
            }
            prefix.push(p);
        }

        let flush_pen = self.flush_penalty_bits();

        #[derive(Clone, Copy)]
        struct SegNode {
            codec_idx: usize,
            start: usize,
            len: usize,
            prev: Option<usize>,
            next: Option<usize>,
            alive: bool,
            version: u32,
        }

        #[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
        enum MergeDir {
            IntoLeft,
            IntoRight,
        }

        #[derive(Clone, Copy)]
        struct MergeCand {
            saving: f64,
            m: usize,
            dir: MergeDir,
            m_ver: u32,
            l_ver: Option<(usize, u32)>,
            r_ver: Option<(usize, u32)>,
        }

        impl PartialEq for MergeCand {
            fn eq(&self, other: &Self) -> bool {
                self.saving.to_bits() == other.saving.to_bits()
                    && self.m == other.m
                    && self.dir == other.dir
            }
        }
        impl Eq for MergeCand {}
        impl PartialOrd for MergeCand {
            fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
                Some(self.cmp(other))
            }
        }
        impl Ord for MergeCand {
            fn cmp(&self, other: &Self) -> Ordering {
                self.saving
                    .total_cmp(&other.saving)
                    .then_with(|| other.m.cmp(&self.m))
                    .then_with(|| other.dir.cmp(&self.dir))
            }
        }

        let m_init = segments.len();
        let mut nodes: Vec<SegNode> = Vec::with_capacity(m_init);
        for (i, seg) in segments.iter().enumerate() {
            nodes.push(SegNode {
                codec_idx: seg.codec_idx,
                start: seg.start,
                len: seg.len,
                prev: if i > 0 { Some(i - 1) } else { None },
                next: if i + 1 < m_init { Some(i + 1) } else { None },
                alive: true,
                version: 0,
            });
        }

        let push_candidates =
            |m: usize, nodes: &[SegNode], heap: &mut BinaryHeap<MergeCand>| {
                if !nodes[m].alive {
                    return;
                }
                let node_m = nodes[m];
                let l = node_m.prev;
                let r = node_m.next;
                let l_ver = l.map(|li| (li, nodes[li].version));
                let r_ver = r.map(|ri| (ri, nodes[ri].version));
                let mc = node_m.codec_idx;
                let m_data = prefix[mc][node_m.start + node_m.len] - prefix[mc][node_m.start];
                let m_len_cost = self.segment_len_cost_bits(node_m.len) as f64;

                // Candidate 1: absorb `m` into left neighbor `l` (with 3-way coalesce if l.codec == r.codec)
                if let Some(li) = l {
                    let node_l = nodes[li];
                    let lc = node_l.codec_idx;
                    let l_data =
                        prefix[lc][node_l.start + node_l.len] - prefix[lc][node_l.start];
                    let l_len_cost = self.segment_len_cost_bits(node_l.len) as f64;

                    let saving = if let Some(ri) = r.filter(|&ri| nodes[ri].codec_idx == lc) {
                        let node_r = nodes[ri];
                        let r_data =
                            prefix[lc][node_r.start + node_r.len] - prefix[lc][node_r.start];
                        let r_len_cost = self.segment_len_cost_bits(node_r.len) as f64;
                        let new_len = node_l.len + node_m.len + node_r.len;
                        let new_data =
                            prefix[lc][node_l.start + new_len] - prefix[lc][node_l.start];
                        let old_cost = l_len_cost
                            + flush_pen
                            + l_data
                            + self.transition_selector_cost_bits(lc, mc)
                            + m_len_cost
                            + flush_pen
                            + m_data
                            + self.transition_selector_cost_bits(mc, lc)
                            + r_len_cost
                            + flush_pen
                            + r_data;
                        let new_cost =
                            self.segment_len_cost_bits(new_len) as f64 + flush_pen + new_data;
                        old_cost - new_cost
                    } else {
                        let new_len = node_l.len + node_m.len;
                        let new_data =
                            prefix[lc][node_l.start + new_len] - prefix[lc][node_l.start];
                        let r_sel_old = r
                            .map(|ri| {
                                self.transition_selector_cost_bits(mc, nodes[ri].codec_idx)
                            })
                            .unwrap_or(0.0);
                        let r_sel_new = r
                            .map(|ri| {
                                self.transition_selector_cost_bits(lc, nodes[ri].codec_idx)
                            })
                            .unwrap_or(0.0);
                        let old_cost = l_len_cost
                            + flush_pen
                            + l_data
                            + self.transition_selector_cost_bits(lc, mc)
                            + m_len_cost
                            + flush_pen
                            + m_data
                            + r_sel_old;
                        let new_cost = self.segment_len_cost_bits(new_len) as f64
                            + flush_pen
                            + new_data
                            + r_sel_new;
                        old_cost - new_cost
                    };

                    if saving > 1e-9 {
                        heap.push(MergeCand {
                            saving,
                            m,
                            dir: MergeDir::IntoLeft,
                            m_ver: node_m.version,
                            l_ver,
                            r_ver,
                        });
                    }
                }

                // Candidate 2: absorb `m` into right neighbor `r`
                if let Some(ri) = r {
                    let node_r = nodes[ri];
                    let rc = node_r.codec_idx;
                    // If l.codec == r.codec, IntoLeft already evaluated the identical 3-way coalesce
                    if !l.is_some_and(|li| nodes[li].codec_idx == rc) {
                        let r_data =
                            prefix[rc][node_r.start + node_r.len] - prefix[rc][node_r.start];
                        let r_len_cost = self.segment_len_cost_bits(node_r.len) as f64;
                        let new_len = node_m.len + node_r.len;
                        let new_data =
                            prefix[rc][node_m.start + new_len] - prefix[rc][node_m.start];
                        let m_sel_old = match l {
                            Some(li) => {
                                self.transition_selector_cost_bits(nodes[li].codec_idx, mc)
                            }
                            None => self.initial_selector_cost_bits(mc),
                        };
                        let r_sel_new = match l {
                            Some(li) => {
                                self.transition_selector_cost_bits(nodes[li].codec_idx, rc)
                            }
                            None => self.initial_selector_cost_bits(rc),
                        };
                        let old_cost = m_sel_old
                            + m_len_cost
                            + flush_pen
                            + m_data
                            + self.transition_selector_cost_bits(mc, rc)
                            + r_len_cost
                            + flush_pen
                            + r_data;
                        let new_cost = r_sel_new
                            + self.segment_len_cost_bits(new_len) as f64
                            + flush_pen
                            + new_data;
                        let saving = old_cost - new_cost;
                        if saving > 1e-9 {
                            heap.push(MergeCand {
                                saving,
                                m,
                                dir: MergeDir::IntoRight,
                                m_ver: node_m.version,
                                l_ver,
                                r_ver,
                            });
                        }
                    }
                }
            };

        // Greedy merge refinement pass in O(S log S): always apply the highest-saving local merge
        let mut heap: BinaryHeap<MergeCand> = BinaryHeap::with_capacity(m_init * 2);
        for m in 0..m_init {
            push_candidates(m, &nodes, &mut heap);
        }

        let mut head = 0usize;
        let mut alive_count = m_init;

        while alive_count > 1 {
            let Some(cand) = heap.pop() else {
                break;
            };
            let m = cand.m;
            if !nodes[m].alive || nodes[m].version != cand.m_ver {
                continue;
            }
            if nodes[m].prev.map(|li| (li, nodes[li].version)) != cand.l_ver
                || nodes[m].next.map(|ri| (ri, nodes[ri].version)) != cand.r_ver
            {
                continue;
            }

            let survivor = match cand.dir {
                MergeDir::IntoLeft => {
                    let l = nodes[m].prev.unwrap();
                    let r = nodes[m].next;
                    if let Some(ri) = r.filter(|&ri| nodes[ri].codec_idx == nodes[l].codec_idx) {
                        let rr = nodes[ri].next;
                        nodes[l].len += nodes[m].len + nodes[ri].len;
                        nodes[l].next = rr;
                        nodes[l].version = nodes[l].version.wrapping_add(1);
                        if let Some(rri) = rr {
                            nodes[rri].prev = Some(l);
                        }
                        nodes[m].alive = false;
                        nodes[m].version = nodes[m].version.wrapping_add(1);
                        nodes[ri].alive = false;
                        nodes[ri].version = nodes[ri].version.wrapping_add(1);
                        alive_count -= 2;
                    } else {
                        nodes[l].len += nodes[m].len;
                        nodes[l].next = r;
                        nodes[l].version = nodes[l].version.wrapping_add(1);
                        if let Some(ri) = r {
                            nodes[ri].prev = Some(l);
                        }
                        nodes[m].alive = false;
                        nodes[m].version = nodes[m].version.wrapping_add(1);
                        alive_count -= 1;
                    }
                    l
                }
                MergeDir::IntoRight => {
                    let l = nodes[m].prev;
                    let r = nodes[m].next.unwrap();
                    nodes[r].start = nodes[m].start;
                    nodes[r].len += nodes[m].len;
                    nodes[r].prev = l;
                    nodes[r].version = nodes[r].version.wrapping_add(1);
                    if let Some(li) = l {
                        nodes[li].next = Some(r);
                    } else {
                        head = r;
                    }
                    nodes[m].alive = false;
                    nodes[m].version = nodes[m].version.wrapping_add(1);
                    alive_count -= 1;
                    r
                }
            };

            if alive_count > 1 {
                if let Some(prev_id) = nodes[survivor].prev {
                    push_candidates(prev_id, &nodes, &mut heap);
                }
                push_candidates(survivor, &nodes, &mut heap);
                if let Some(next_id) = nodes[survivor].next {
                    push_candidates(next_id, &nodes, &mut heap);
                }
            }
        }

        // Materialize surviving segments in order
        segments.clear();
        let mut cur = Some(head);
        while let Some(id) = cur {
            let nd = nodes[id];
            segments.push(PlannedSegment {
                codec_idx: nd.codec_idx,
                start: nd.start,
                len: nd.len,
            });
            cur = nd.next;
        }

        // Single-codec non-degradation guarantee in O(S + K) using prefix sums
        let mut segmented_cost = 0.0f64;
        for (idx, seg) in segments.iter().enumerate() {
            let sel_cost = if idx == 0 {
                self.initial_selector_cost_bits(seg.codec_idx)
            } else {
                self.transition_selector_cost_bits(segments[idx - 1].codec_idx, seg.codec_idx)
            };
            let data =
                prefix[seg.codec_idx][seg.start + seg.len] - prefix[seg.codec_idx][seg.start];
            segmented_cost += sel_cost + self.segment_len_cost_bits(seg.len) as f64 + flush_pen + data;
        }

        let mut best_single_idx = 0usize;
        let mut best_single_cost = f64::INFINITY;
        let full_len_cost = self.segment_len_cost_bits(n) as f64 + flush_pen;
        for c in 0..k {
            let sc = self.initial_selector_cost_bits(c) + full_len_cost + prefix[c][n];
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
        let mut states = vec![0u32; k];
        let is_non_cyclic = self.config.routing_mode.is_non_cyclic();

        match self.wire_mode {
            WireMode::PrefixContinuous => {
                let mut writer = BitWriter::with_capacity(syms.len() / 2 + 16);
                let mut cycle_idx = 0usize;
                let mut prev_codec: Option<usize> = None;
                for seg in segments {
                    self.write_segment_header_continuous(
                        &mut writer,
                        prev_codec,
                        seg.codec_idx,
                        seg.len,
                        &mut cycle_idx,
                    )?;
                    prev_codec = Some(seg.codec_idx);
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
                }
                if eos_delimited {
                    self.write_eos_continuous(&mut writer)?;
                }
                Ok(writer.finish())
            }
            WireMode::RangeContinuous => {
                let mut enc = RangeEncoder::new();
                let mut out = Vec::with_capacity(syms.len() / 2 + 16);
                let mut cycle_idx = 0usize;
                let mut prev_codec: Option<usize> = None;
                for seg in segments {
                    {
                        let mut sink = RangeLengthSink {
                            enc: &mut enc,
                            out: &mut out,
                        };
                        self.write_segment_header_continuous(
                            &mut sink,
                            prev_codec,
                            seg.codec_idx,
                            seg.len,
                            &mut cycle_idx,
                        )?;
                    }
                    prev_codec = Some(seg.codec_idx);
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
                }
                if eos_delimited {
                    let mut sink = RangeLengthSink {
                        enc: &mut enc,
                        out: &mut out,
                    };
                    self.write_eos_continuous(&mut sink)?;
                }
                enc.finish(&mut out)?;
                Ok(out)
            }
            WireMode::ArithContinuous => {
                let mut enc = BitArithEncoder::new();
                let mut out = BitWriter::with_capacity(syms.len() / 2 + 16);
                let mut cycle_idx = 0usize;
                let mut prev_codec: Option<usize> = None;
                for seg in segments {
                    {
                        let mut sink = ArithLengthSink {
                            enc: &mut enc,
                            out: &mut out,
                        };
                        self.write_segment_header_continuous(
                            &mut sink,
                            prev_codec,
                            seg.codec_idx,
                            seg.len,
                            &mut cycle_idx,
                        )?;
                    }
                    prev_codec = Some(seg.codec_idx);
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
                }
                if eos_delimited {
                    let mut sink = ArithLengthSink {
                        enc: &mut enc,
                        out: &mut out,
                    };
                    self.write_eos_continuous(&mut sink)?;
                }
                enc.finish(&mut out)?;
                Ok(out.finish())
            }
            WireMode::MixedFramed => {
                let mut out = Vec::with_capacity(syms.len() / 2 + 16);
                let mut cycle_idx = 0usize;
                for seg in segments {
                    if is_non_cyclic {
                        encode_varint(seg.len as u64, &mut out);
                        encode_varint(seg.codec_idx as u64, &mut out);
                    } else {
                        while cycle_idx != seg.codec_idx {
                            encode_varint(0, &mut out);
                            cycle_idx = (cycle_idx + 1) % k;
                        }
                        encode_varint(seg.len as u64, &mut out);
                        cycle_idx = (cycle_idx + 1) % k;
                    }
                    let payload = self.codecs[seg.codec_idx]
                        .encode_symbols(&syms[seg.start..seg.start + seg.len])?;
                    encode_varint(payload.len() as u64, &mut out);
                    out.extend_from_slice(&payload);
                }
                if eos_delimited {
                    if is_non_cyclic {
                        encode_varint(0, &mut out);
                    } else {
                        for _ in 0..k {
                            encode_varint(0, &mut out);
                        }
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
        let mut states = vec![0u32; k];
        let mut out = Vec::with_capacity(expected_len.unwrap_or(64));
        let eos_allowed = expected_len.is_none();
        let is_non_cyclic = self.config.routing_mode.is_non_cyclic();

        if expected_len == Some(0) {
            return Ok(out);
        }

        match self.wire_mode {
            WireMode::PrefixContinuous => {
                let mut reader = BitReader::new(encoded);
                let mut cycle_idx = 0usize;
                let mut prev_codec: Option<usize> = None;
                loop {
                    if let Some(target) = expected_len {
                        if out.len() >= target {
                            break;
                        }
                    }
                    let Some((cid, seg_len)) = self.read_segment_header_continuous(
                        &mut reader,
                        prev_codec,
                        &mut cycle_idx,
                        eos_allowed,
                    )?
                    else {
                        break;
                    };
                    prev_codec = Some(cid);
                    if let Some(target) = expected_len {
                        if out.len().saturating_add(seg_len) > target {
                            return Err(CodecError::InvalidCodeword);
                        }
                    }
                    self.on_segment_start(&mut states, cid);
                    let codec = &self.codecs[cid];
                    let CodecBackend::Prefix(ref compiled_states) = codec.backend else {
                        unreachable!()
                    };
                    for _ in 0..seg_len {
                        let sym = codec
                            .decode_one_prefix(compiled_states, &mut states[cid], &mut reader)?
                            .ok_or(CodecError::InvalidCodeword)?;
                        out.push(sym);
                        self.advance_inactive_sym(&mut states, cid, sym);
                    }
                }
                Ok(out)
            }
            WireMode::RangeContinuous => {
                let mut dec = RangeDecoder::new(encoded);
                let mut cycle_idx = 0usize;
                let mut prev_codec: Option<usize> = None;
                loop {
                    if let Some(target) = expected_len {
                        if out.len() >= target {
                            break;
                        }
                    }
                    let header = {
                        let mut src = RangeLengthSource { dec: &mut dec };
                        self.read_segment_header_continuous(
                            &mut src,
                            prev_codec,
                            &mut cycle_idx,
                            eos_allowed,
                        )?
                    };
                    let Some((cid, seg_len)) = header else {
                        break;
                    };
                    prev_codec = Some(cid);
                    if let Some(target) = expected_len {
                        if out.len().saturating_add(seg_len) > target {
                            return Err(CodecError::InvalidCodeword);
                        }
                    }
                    self.on_segment_start(&mut states, cid);
                    let codec = &self.codecs[cid];
                    let CodecBackend::Arithmetic(ref arith_states) = codec.backend else {
                        unreachable!()
                    };
                    for _ in 0..seg_len {
                        let sym = decode_symbol_range(
                            arith_states,
                            &codec.single_sym_states,
                            codec.alphabet,
                            &mut states[cid],
                            &mut dec,
                        )?
                        .ok_or(CodecError::InvalidCodeword)?;
                        out.push(sym);
                        self.advance_inactive_sym(&mut states, cid, sym);
                    }
                }
                Ok(out)
            }
            WireMode::ArithContinuous => {
                let mut dec = BitArithDecoder::new(encoded);
                let mut cycle_idx = 0usize;
                let mut prev_codec: Option<usize> = None;
                loop {
                    if let Some(target) = expected_len {
                        if out.len() >= target {
                            break;
                        }
                    }
                    let header = {
                        let mut src = ArithLengthSource { dec: &mut dec };
                        self.read_segment_header_continuous(
                            &mut src,
                            prev_codec,
                            &mut cycle_idx,
                            eos_allowed,
                        )?
                    };
                    let Some((cid, seg_len)) = header else {
                        break;
                    };
                    prev_codec = Some(cid);
                    if let Some(target) = expected_len {
                        if out.len().saturating_add(seg_len) > target {
                            return Err(CodecError::InvalidCodeword);
                        }
                    }
                    self.on_segment_start(&mut states, cid);
                    let codec = &self.codecs[cid];
                    let CodecBackend::Arithmetic(ref arith_states) = codec.backend else {
                        unreachable!()
                    };
                    for _ in 0..seg_len {
                        let sym = decode_symbol_bit_arith(
                            arith_states,
                            &codec.single_sym_states,
                            codec.alphabet,
                            &mut states[cid],
                            &mut dec,
                        )?
                        .ok_or(CodecError::InvalidCodeword)?;
                        out.push(sym);
                        self.advance_inactive_sym(&mut states, cid, sym);
                    }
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
                        if is_non_cyclic {
                            if eos_allowed {
                                break;
                            }
                            return Err(CodecError::InvalidCodeword);
                        }
                        consecutive_zeros += 1;
                        if eos_allowed && consecutive_zeros >= k {
                            break;
                        }
                        if consecutive_zeros >= k {
                            return Err(CodecError::InvalidCodeword);
                        }
                        cycle_idx = (cycle_idx + 1) % k;
                        continue;
                    }
                    consecutive_zeros = 0;
                    let cid = if is_non_cyclic {
                        let (cid_u64, c_cid) = decode_varint(&encoded[pos..])?;
                        pos += c_cid;
                        let cid = cid_u64 as usize;
                        if cid >= k {
                            return Err(CodecError::InvalidCodeword);
                        }
                        cid
                    } else {
                        let cid = cycle_idx;
                        cycle_idx = (cycle_idx + 1) % k;
                        cid
                    };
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
                    let decoded_seg = self.codecs[cid]
                        .decode_symbols_exact(&encoded[pos..pos + byte_len], seg_len)?;
                    pos += byte_len;
                    out.extend_from_slice(&decoded_seg);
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
        let mut states = vec![0u32; k];
        let is_non_cyclic = self.config.routing_mode.is_non_cyclic();

        match self.wire_mode {
            WireMode::PrefixContinuous => {
                let mut writer = BitWriter::with_capacity(words.len() * 2 + 16);
                let mut cycle_idx = 0usize;
                let mut prev_codec: Option<usize> = None;
                for seg in segments {
                    self.write_segment_header_continuous(
                        &mut writer,
                        prev_codec,
                        seg.codec_idx,
                        seg.len,
                        &mut cycle_idx,
                    )?;
                    prev_codec = Some(seg.codec_idx);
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
                }
                if eos_delimited {
                    self.write_eos_continuous(&mut writer)?;
                }
                Ok(writer.finish())
            }
            WireMode::RangeContinuous => {
                let mut enc = RangeEncoder::new();
                let mut out = Vec::with_capacity(words.len() * 2 + 16);
                let mut cycle_idx = 0usize;
                let mut prev_codec: Option<usize> = None;
                for seg in segments {
                    {
                        let mut sink = RangeLengthSink {
                            enc: &mut enc,
                            out: &mut out,
                        };
                        self.write_segment_header_continuous(
                            &mut sink,
                            prev_codec,
                            seg.codec_idx,
                            seg.len,
                            &mut cycle_idx,
                        )?;
                    }
                    prev_codec = Some(seg.codec_idx);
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
                }
                if eos_delimited {
                    let mut sink = RangeLengthSink {
                        enc: &mut enc,
                        out: &mut out,
                    };
                    self.write_eos_continuous(&mut sink)?;
                }
                enc.finish(&mut out)?;
                Ok(out)
            }
            WireMode::ArithContinuous => {
                let mut enc = BitArithEncoder::new();
                let mut out = BitWriter::with_capacity(words.len() * 2 + 16);
                let mut cycle_idx = 0usize;
                let mut prev_codec: Option<usize> = None;
                for seg in segments {
                    {
                        let mut sink = ArithLengthSink {
                            enc: &mut enc,
                            out: &mut out,
                        };
                        self.write_segment_header_continuous(
                            &mut sink,
                            prev_codec,
                            seg.codec_idx,
                            seg.len,
                            &mut cycle_idx,
                        )?;
                    }
                    prev_codec = Some(seg.codec_idx);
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
                }
                if eos_delimited {
                    let mut sink = ArithLengthSink {
                        enc: &mut enc,
                        out: &mut out,
                    };
                    self.write_eos_continuous(&mut sink)?;
                }
                enc.finish(&mut out)?;
                Ok(out.finish())
            }
            WireMode::MixedFramed => {
                let mut out = Vec::with_capacity(words.len() * 2 + 16);
                let mut cycle_idx = 0usize;
                for seg in segments {
                    if is_non_cyclic {
                        encode_varint(seg.len as u64, &mut out);
                        encode_varint(seg.codec_idx as u64, &mut out);
                    } else {
                        while cycle_idx != seg.codec_idx {
                            encode_varint(0, &mut out);
                            cycle_idx = (cycle_idx + 1) % k;
                        }
                        encode_varint(seg.len as u64, &mut out);
                        cycle_idx = (cycle_idx + 1) % k;
                    }
                    let mut seg_bytes = Vec::new();
                    for &w in &words[seg.start..seg.start + seg.len] {
                        seg_bytes.extend_from_slice(w);
                    }
                    let (payload, _) = self.codecs[seg.codec_idx].encode_words(&seg_bytes)?;
                    encode_varint(payload.len() as u64, &mut out);
                    out.extend_from_slice(&payload);
                }
                if eos_delimited {
                    if is_non_cyclic {
                        encode_varint(0, &mut out);
                    } else {
                        for _ in 0..k {
                            encode_varint(0, &mut out);
                        }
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
        let mut states = vec![0u32; k];
        let mut out = Vec::new();
        let mut decoded_words = 0usize;
        let eos_allowed = expected_words.is_none();
        let is_non_cyclic = self.config.routing_mode.is_non_cyclic();

        if expected_words == Some(0) {
            return Ok(out);
        }

        match self.wire_mode {
            WireMode::PrefixContinuous => {
                let mut reader = BitReader::new(encoded);
                let mut cycle_idx = 0usize;
                let mut prev_codec: Option<usize> = None;
                loop {
                    if let Some(target) = expected_words {
                        if decoded_words >= target {
                            break;
                        }
                    }
                    let Some((cid, seg_len)) = self.read_segment_header_continuous(
                        &mut reader,
                        prev_codec,
                        &mut cycle_idx,
                        eos_allowed,
                    )?
                    else {
                        break;
                    };
                    prev_codec = Some(cid);
                    if let Some(target) = expected_words {
                        if decoded_words.saturating_add(seg_len) > target {
                            return Err(CodecError::InvalidCodeword);
                        }
                    }
                    self.on_segment_start(&mut states, cid);
                    let codec = &self.codecs[cid];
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
                                &mut states[cid],
                                &mut reader,
                            )?
                            .ok_or(CodecError::InvalidCodeword)?;
                        self.advance_inactive_word(&mut states, cid, &word);
                        out.extend_from_slice(&word);
                        decoded_words += 1;
                    }
                }
                Ok(out)
            }
            WireMode::RangeContinuous => {
                let mut dec = RangeDecoder::new(encoded);
                let mut cycle_idx = 0usize;
                let mut prev_codec: Option<usize> = None;
                loop {
                    if let Some(target) = expected_words {
                        if decoded_words >= target {
                            break;
                        }
                    }
                    let header = {
                        let mut src = RangeLengthSource { dec: &mut dec };
                        self.read_segment_header_continuous(
                            &mut src,
                            prev_codec,
                            &mut cycle_idx,
                            eos_allowed,
                        )?
                    };
                    let Some((cid, seg_len)) = header else {
                        break;
                    };
                    prev_codec = Some(cid);
                    if let Some(target) = expected_words {
                        if decoded_words.saturating_add(seg_len) > target {
                            return Err(CodecError::InvalidCodeword);
                        }
                    }
                    self.on_segment_start(&mut states, cid);
                    let codec = &self.codecs[cid];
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
                            &mut states[cid],
                            &mut dec,
                        )?
                        .ok_or(CodecError::InvalidCodeword)?;
                        self.advance_inactive_word(&mut states, cid, &word);
                        out.extend_from_slice(&word);
                        decoded_words += 1;
                    }
                }
                Ok(out)
            }
            WireMode::ArithContinuous => {
                let mut dec = BitArithDecoder::new(encoded);
                let mut cycle_idx = 0usize;
                let mut prev_codec: Option<usize> = None;
                loop {
                    if let Some(target) = expected_words {
                        if decoded_words >= target {
                            break;
                        }
                    }
                    let header = {
                        let mut src = ArithLengthSource { dec: &mut dec };
                        self.read_segment_header_continuous(
                            &mut src,
                            prev_codec,
                            &mut cycle_idx,
                            eos_allowed,
                        )?
                    };
                    let Some((cid, seg_len)) = header else {
                        break;
                    };
                    prev_codec = Some(cid);
                    if let Some(target) = expected_words {
                        if decoded_words.saturating_add(seg_len) > target {
                            return Err(CodecError::InvalidCodeword);
                        }
                    }
                    self.on_segment_start(&mut states, cid);
                    let codec = &self.codecs[cid];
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
                            &mut states[cid],
                            &mut dec,
                        )?
                        .ok_or(CodecError::InvalidCodeword)?;
                        self.advance_inactive_word(&mut states, cid, &word);
                        out.extend_from_slice(&word);
                        decoded_words += 1;
                    }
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
                        if is_non_cyclic {
                            if eos_allowed {
                                break;
                            }
                            return Err(CodecError::InvalidCodeword);
                        }
                        consecutive_zeros += 1;
                        if eos_allowed && consecutive_zeros >= k {
                            break;
                        }
                        if consecutive_zeros >= k {
                            return Err(CodecError::InvalidCodeword);
                        }
                        cycle_idx = (cycle_idx + 1) % k;
                        continue;
                    }
                    consecutive_zeros = 0;
                    let cid = if is_non_cyclic {
                        let (cid_u64, c_cid) = decode_varint(&encoded[pos..])?;
                        pos += c_cid;
                        let cid = cid_u64 as usize;
                        if cid >= k {
                            return Err(CodecError::InvalidCodeword);
                        }
                        cid
                    } else {
                        let cid = cycle_idx;
                        cycle_idx = (cycle_idx + 1) % k;
                        cid
                    };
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
                    let decoded_seg = self.codecs[cid]
                        .decode_words_exact(&encoded[pos..pos + byte_len], seg_len)?;
                    pos += byte_len;
                    out.extend_from_slice(&decoded_seg);
                    decoded_words += seg_len;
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
        let flush_bits = self.flush_penalty_bits() as usize;

        let mut codec_symbol_counts = vec![0usize; k];
        let mut trace_segments = Vec::with_capacity(segments.len());

        for (idx, seg) in segments.iter().enumerate() {
            let sel_bits = if idx == 0 {
                self.initial_selector_cost_bits(seg.codec_idx) as usize
            } else {
                self.transition_selector_cost_bits(segments[idx - 1].codec_idx, seg.codec_idx)
                    as usize
            };
            let overhead_bits =
                sel_bits + self.segment_len_cost_bits(seg.len) + flush_bits;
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
                let mut prev_codec: Option<usize> = None;
                for seg in segments {
                    self.write_segment_header_continuous(
                        &mut writer,
                        prev_codec,
                        seg.codec_idx,
                        seg.len,
                        &mut cycle_idx,
                    )?;
                    prev_codec = Some(seg.codec_idx);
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
                }
                Ok(writer.finish())
            }
            WireMode::RangeContinuous => {
                let mut enc = RangeEncoder::new();
                let mut out = Vec::with_capacity(literals.len() / 2 + 16);
                let mut cycle_idx = 0usize;
                let mut prev_codec: Option<usize> = None;
                for seg in segments {
                    {
                        let mut sink = RangeLengthSink {
                            enc: &mut enc,
                            out: &mut out,
                        };
                        self.write_segment_header_continuous(
                            &mut sink,
                            prev_codec,
                            seg.codec_idx,
                            seg.len,
                            &mut cycle_idx,
                        )?;
                    }
                    prev_codec = Some(seg.codec_idx);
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
                }
                enc.finish(&mut out)?;
                Ok(out)
            }
            WireMode::ArithContinuous => {
                let mut enc = BitArithEncoder::new();
                let mut out = BitWriter::with_capacity(literals.len() / 2 + 16);
                let mut cycle_idx = 0usize;
                let mut prev_codec: Option<usize> = None;
                for seg in segments {
                    {
                        let mut sink = ArithLengthSink {
                            enc: &mut enc,
                            out: &mut out,
                        };
                        self.write_segment_header_continuous(
                            &mut sink,
                            prev_codec,
                            seg.codec_idx,
                            seg.len,
                            &mut cycle_idx,
                        )?;
                    }
                    prev_codec = Some(seg.codec_idx);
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
                let mut prev_codec: Option<usize> = None;
                while lits_decoded < total_lits {
                    let Some((cid, seg_len)) = self.read_segment_header_continuous(
                        &mut reader,
                        prev_codec,
                        &mut cycle_idx,
                        false,
                    )?
                    else {
                        return Err(CodecError::InvalidCodeword);
                    };
                    prev_codec = Some(cid);
                    if lits_decoded.saturating_add(seg_len) > total_lits {
                        return Err(CodecError::InvalidCodeword);
                    }
                    self.on_segment_start(&mut states, cid);
                    let codec = &self.codecs[cid];
                    let CodecBackend::Prefix(ref compiled_states) = codec.backend else {
                        unreachable!()
                    };
                    for _ in 0..seg_len {
                        step_matches_dec!();
                        let sym = codec
                            .decode_one_prefix(compiled_states, &mut states[cid], &mut reader)?
                            .ok_or(CodecError::InvalidCodeword)?;
                        out.push(sym);
                        self.advance_inactive_sym(&mut states, cid, sym);
                        in_run += 1;
                        lits_decoded += 1;
                    }
                }
                step_matches_dec!();
            }
            WireMode::RangeContinuous => {
                let mut dec = RangeDecoder::new(lit_payload);
                let mut cycle_idx = 0usize;
                let mut prev_codec: Option<usize> = None;
                while lits_decoded < total_lits {
                    let header = {
                        let mut src = RangeLengthSource { dec: &mut dec };
                        self.read_segment_header_continuous(
                            &mut src,
                            prev_codec,
                            &mut cycle_idx,
                            false,
                        )?
                    };
                    let Some((cid, seg_len)) = header else {
                        return Err(CodecError::InvalidCodeword);
                    };
                    prev_codec = Some(cid);
                    if lits_decoded.saturating_add(seg_len) > total_lits {
                        return Err(CodecError::InvalidCodeword);
                    }
                    self.on_segment_start(&mut states, cid);
                    let codec = &self.codecs[cid];
                    let CodecBackend::Arithmetic(ref arith_states) = codec.backend else {
                        unreachable!()
                    };
                    for _ in 0..seg_len {
                        step_matches_dec!();
                        let sym = decode_symbol_range(
                            arith_states,
                            &codec.single_sym_states,
                            codec.alphabet,
                            &mut states[cid],
                            &mut dec,
                        )?
                        .ok_or(CodecError::InvalidCodeword)?;
                        out.push(sym);
                        self.advance_inactive_sym(&mut states, cid, sym);
                        in_run += 1;
                        lits_decoded += 1;
                    }
                }
                step_matches_dec!();
            }
            WireMode::ArithContinuous => {
                let mut dec = BitArithDecoder::new(lit_payload);
                let mut cycle_idx = 0usize;
                let mut prev_codec: Option<usize> = None;
                while lits_decoded < total_lits {
                    let header = {
                        let mut src = ArithLengthSource { dec: &mut dec };
                        self.read_segment_header_continuous(
                            &mut src,
                            prev_codec,
                            &mut cycle_idx,
                            false,
                        )?
                    };
                    let Some((cid, seg_len)) = header else {
                        return Err(CodecError::InvalidCodeword);
                    };
                    prev_codec = Some(cid);
                    if lits_decoded.saturating_add(seg_len) > total_lits {
                        return Err(CodecError::InvalidCodeword);
                    }
                    self.on_segment_start(&mut states, cid);
                    let codec = &self.codecs[cid];
                    let CodecBackend::Arithmetic(ref arith_states) = codec.backend else {
                        unreachable!()
                    };
                    for _ in 0..seg_len {
                        step_matches_dec!();
                        let sym = decode_symbol_bit_arith(
                            arith_states,
                            &codec.single_sym_states,
                            codec.alphabet,
                            &mut states[cid],
                            &mut dec,
                        )?
                        .ok_or(CodecError::InvalidCodeword)?;
                        out.push(sym);
                        self.advance_inactive_sym(&mut states, cid, sym);
                        in_run += 1;
                        lits_decoded += 1;
                    }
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

    #[test]
    fn non_cyclic_multiplexer_roundtrip_all_modes_and_k() {
        let corpora: [&[u8]; 6] = [
            b"The quick brown fox jumps over the lazy dog in the meadow. ",
            b"{\"service\":\"edge\",\"region\":\"us-east-1\",\"status\":200,\"ok\":true}\n",
            b"<record id=\"42\"><gene>BRCA1</gene><protein>tumor_suppressor</protein></record>\n",
            b"Der schnelle braune Fuchs springt ueber den faulen Hund im Wald. ",
            b"fn compute(x: usize) -> usize { (x * 31) ^ (x >> 3) + 7 }\n",
            b"ATCGATCGTTAGCGGAACCGGTTAAACCGGTTATCGATCGTTAGCGGAACCGGTT\n",
        ];

        let mixed = {
            let mut m = Vec::new();
            for &idx in &[0usize, 2, 0, 5, 0, 1, 0, 4, 0, 3, 2, 0] {
                m.extend_from_slice(&corpora[idx].repeat(3));
            }
            m
        };

        for strategy in [
            CodeStrategy::CanonicalHuffman,
            CodeStrategy::Range,
            CodeStrategy::Arithmetic,
        ] {
            for k in [2usize, 3, 4, 6] {
                let codecs: Vec<CompiledCodec> = (0..k)
                    .map(|i| {
                        let order = if i < 2 { 2 } else { 4 };
                        train_byte_codec(&corpora[i].repeat(8), strategy, order)
                    })
                    .collect();

                for selector in [MuxSelectorCoding::Uniform, MuxSelectorCoding::TransitionCoded] {
                    let table = if selector == MuxSelectorCoding::TransitionCoded {
                        let mut init = vec![1usize; k];
                        init[0] = 20;
                        let mut trans = vec![vec![1usize; k]; k];
                        for s in 1..k {
                            trans[0][s] = 15;
                            trans[s][0] = 25;
                        }
                        Some(MuxTransitionTable::from_counts(k, &init, &trans))
                    } else {
                        None
                    };

                    let cfg = InterleavedConfig::default()
                        .with_routing_mode(InterleaveRoutingMode::NonCyclic { selector })
                        .with_transition_table(table);
                    let ic = InterleavedCodec::new(codecs.clone(), cfg).unwrap();

                    // LengthDeclared roundtrip
                    let enc = ic.encode_bytes(&mixed).unwrap();
                    let dec = ic.decode_bytes_exact(&enc, mixed.len()).unwrap();
                    assert_eq!(dec, mixed);

                    // EosDelimited roundtrip (non-empty and empty)
                    let enc_eos = ic.encode_bytes_eos(&mixed).unwrap();
                    let dec_eos = ic.decode_bytes_eos(&enc_eos).unwrap();
                    assert_eq!(dec_eos, mixed);

                    let enc_empty = ic.encode_bytes_eos(b"").unwrap();
                    assert_eq!(ic.decode_bytes_eos(&enc_empty).unwrap(), b"");

                    // .ecic v3 binary serialization roundtrip
                    let wire = ic.to_bytes();
                    assert_eq!(wire[4], ECIC_VERSION_V3);
                    let ic2 = InterleavedCodec::from_bytes(&wire).unwrap();
                    assert_eq!(ic2.routing_mode(), ic.routing_mode());
                    assert_eq!(ic2.decode_bytes_eos(&enc_eos).unwrap(), mixed);
                }
            }
        }
    }

    #[test]
    fn non_cyclic_heterogeneous_orders_lz77_and_mixed_framed() {
        let base_en = b"The quick brown fox jumps over the lazy dog and runs across the field. ".repeat(12);
        let topic_gene = b"BRCA1 TP53 EGFR KRAS PIK3CA phosphorylation ubiquitin ligase pathway. ".repeat(12);
        let format_json = b"{\"gene\":\"BRCA1\",\"score\":0.98,\"active\":true,\"tags\":[\"oncogene\"]}\n".repeat(12);

        // Heterogeneous orders: Tier 1 (n=2, n=3) + Tier 2 (n=6)
        let c_en = train_byte_codec(&base_en, CodeStrategy::Range, 2);
        let c_json = train_byte_codec(&format_json, CodeStrategy::Range, 3);
        let c_gene = train_byte_codec(&topic_gene, CodeStrategy::Range, 6);

        let mixed = [
            &base_en[..180],
            &topic_gene[..180],
            &base_en[..180],
            &format_json[..180],
            &topic_gene[..180],
        ]
        .concat();

        // Orthogonal LZ77 + NonCyclic v3 + Lockstep
        let lz = Lz77Config::default().with_window_size(4096).with_min_match(4);
        let ic_lz = InterleavedCodec::new(
            vec![c_en.clone(), c_json.clone(), c_gene.clone()],
            InterleavedConfig::default()
                .with_routing_mode(InterleaveRoutingMode::NonCyclic {
                    selector: MuxSelectorCoding::TransitionCoded,
                })
                .with_lz77(Some(lz)),
        )
        .unwrap();
        let enc_lz = ic_lz.encode_bytes_eos(&mixed).unwrap();
        assert_eq!(ic_lz.decode_bytes_eos(&enc_lz).unwrap(), mixed);
        let wire_lz = ic_lz.to_bytes();
        assert_eq!(wire_lz[4], ECIC_VERSION_V3);
        let ic_lz2 = InterleavedCodec::from_bytes(&wire_lz).unwrap();
        assert_eq!(ic_lz2.decode_bytes_eos(&enc_lz).unwrap(), mixed);

        // MixedFramed (Huffman + Range) + NonCyclic
        let c_huff = train_byte_codec(&base_en, CodeStrategy::CanonicalHuffman, 2);
        let ic_mixed = InterleavedCodec::new(
            vec![c_huff, c_json, c_gene],
            InterleavedConfig::default()
                .with_routing_mode(InterleaveRoutingMode::NonCyclic {
                    selector: MuxSelectorCoding::Uniform,
                })
                .with_lookahead_window(Some(32)),
        )
        .unwrap();
        let enc_m = ic_mixed.encode_bytes_eos(&mixed).unwrap();
        assert_eq!(ic_mixed.decode_bytes_eos(&enc_m).unwrap(), mixed);
        let enc_m_ld = ic_mixed.encode_bytes(&mixed).unwrap();
        assert_eq!(
            ic_mixed.decode_bytes_exact(&enc_m_ld, mixed.len()).unwrap(),
            mixed
        );
    }

    #[test]
    fn refine_and_check_single_matches_exact_and_scales_to_large_inputs() {
        let s0 = b"The quick brown fox jumps over the lazy dog. ".repeat(8);
        let s1 = b"{\"k\":\"v\",\"arr\":[1,2,3],\"ok\":true}\n".repeat(8);
        let s2 = b"SELECT id, name FROM users WHERE active = 1;\n".repeat(8);
        let s3 = b"0123456789abcdef0123456789abcdef0123456789\n".repeat(8);

        let codecs = vec![
            train_byte_codec(&s0, CodeStrategy::CanonicalHuffman, 2),
            train_byte_codec(&s1, CodeStrategy::CanonicalHuffman, 2),
            train_byte_codec(&s2, CodeStrategy::CanonicalHuffman, 2),
            train_byte_codec(&s3, CodeStrategy::CanonicalHuffman, 2),
        ];

        for routing_mode in [
            InterleaveRoutingMode::Cyclic,
            InterleaveRoutingMode::NonCyclic {
                selector: MuxSelectorCoding::Uniform,
            },
        ] {
            let ic = InterleavedCodec::new(
                codecs.clone(),
                InterleavedConfig::default().with_routing_mode(routing_mode),
            )
            .unwrap();

            // 1. Exact equivalence vs brute-force O(S^2 * N) on pseudo-random cost matrix
            let n = 600usize;
            let k = 4usize;
            let mut rng = 0x1234_5678_9abc_def0u64;
            let mut next_u64 = || {
                rng ^= rng << 13;
                rng ^= rng >> 7;
                rng ^= rng << 17;
                rng
            };
            let mut costs = vec![vec![0.0f64; n]; k];
            for i in 0..n {
                let favored = (i / 15) % k;
                for c in 0..k {
                    let jitter = (next_u64() % 100) as f64 / 50.0;
                    costs[c][i] = if c == favored { 1.5 + jitter } else { 3.2 + jitter };
                }
            }
            let init_segs = ic.plan_viterbi_dp(&costs);

            // Reference brute-force refinement
            let mut brute = init_segs.clone();
            loop {
                if brute.len() <= 1 {
                    break;
                }
                let mut best_cost = ic.total_plan_cost(&costs, &brute);
                let mut best_cand: Option<Vec<PlannedSegment>> = None;
                for m in 0..brute.len() {
                    if m > 0 {
                        let mut cand = brute.clone();
                        let al = cand[m].len;
                        cand[m - 1].len += al;
                        cand.remove(m);
                        InterleavedCodec::coalesce_adjacent(&mut cand);
                        let c = ic.total_plan_cost(&costs, &cand);
                        if c + 1e-9 < best_cost {
                            best_cost = c;
                            best_cand = Some(cand);
                        }
                    }
                    if m + 1 < brute.len() {
                        let mut cand = brute.clone();
                        let as_ = cand[m].start;
                        let al = cand[m].len;
                        cand[m + 1].start = as_;
                        cand[m + 1].len += al;
                        cand.remove(m);
                        InterleavedCodec::coalesce_adjacent(&mut cand);
                        let c = ic.total_plan_cost(&costs, &cand);
                        if c + 1e-9 < best_cost {
                            best_cost = c;
                            best_cand = Some(cand);
                        }
                    }
                }
                if let Some(c) = best_cand {
                    brute = c;
                } else {
                    break;
                }
            }
            let mut brute_cost = ic.total_plan_cost(&costs, &brute);
            for c in 0..k {
                let sc = ic.total_plan_cost(
                    &costs,
                    &[PlannedSegment {
                        codec_idx: c,
                        start: 0,
                        len: n,
                    }],
                );
                if sc <= brute_cost + 1e-9 {
                    brute_cost = sc;
                }
            }

            let fast = ic.refine_and_check_single(&costs, init_segs);
            let fast_cost = ic.total_plan_cost(&costs, &fast);
            assert!(
                (fast_cost - brute_cost).abs() < 1e-6,
                "fast_cost={fast_cost} != brute_cost={brute_cost}"
            );
            // Verify full coverage and no adjacent duplicates
            let mut pos = 0usize;
            for (i, seg) in fast.iter().enumerate() {
                assert_eq!(seg.start, pos);
                assert!(seg.len > 0);
                if i > 0 {
                    assert_ne!(fast[i - 1].codec_idx, seg.codec_idx);
                }
                pos += seg.len;
            }
            assert_eq!(pos, n);
        }

        // 2. Large-scale regression test (N = 200_000, S = 4_000) must finish in well under a second
        let ic = InterleavedCodec::new(codecs, InterleavedConfig::default()).unwrap();
        let n_big = 200_000usize;
        let k = 4usize;
        let mut big_costs = vec![vec![4.0f64; n_big]; k];
        let mut big_segs = Vec::with_capacity(4000);
        for s in 0..4000usize {
            let start = s * 50;
            let c = s % k;
            for i in start..start + 50 {
                big_costs[c][i] = if s % 3 == 0 { 3.9 } else { 1.0 };
            }
            big_segs.push(PlannedSegment {
                codec_idx: c,
                start,
                len: 50,
            });
        }
        let refined = ic.refine_and_check_single(&big_costs, big_segs);
        assert!(!refined.is_empty());
        assert_eq!(
            refined.iter().map(|s| s.len).sum::<usize>(),
            n_big
        );
    }
}
