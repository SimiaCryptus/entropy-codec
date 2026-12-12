use crate::alphabet::{
    bits_needed, is_delim_byte, is_prefix_free_word, raw_word_bit_len, AlphabetKind,
    WordDictionary, MAX_WORD_LEN,
};
use crate::analysis::log2_f64;
use crate::bits::{BitReader, BitWriter, SliceBitWriter};
use crate::code::CodeLeaf;
use crate::error::CodecError;
use crate::lz77::{decode_match_params, encode_match_params, Lz77Config, LzBitSink, LzBitSource};
use alloc::vec;
use alloc::vec::Vec;

/// Default CDF quantization precision in bits (`total = 1 << 14 = 16384`).
pub const DEFAULT_CDF_BITS: u8 = 14;
/// Minimum supported CDF precision bits.
pub const MIN_CDF_BITS: u8 = 10;
/// Maximum supported CDF precision bits (frequencies fit in `u16`, `total <= 32768`).
pub const MAX_CDF_BITS: u8 = 15;

// 32-bit bit-renormalizing arithmetic coder constants (Moffat-Neal-Witten / WNC).
const AC_TOP: u64 = 0xFFFF_FFFF;
const AC_HALF: u64 = 0x8000_0000;
const AC_QUARTER: u64 = 0x4000_0000;
const AC_THREE_Q: u64 = 0xC000_0000;

// 32-bit byte-renormalizing carry-propagating range coder constants.
const RC_TOP: u32 = 1u32 << 24;

/// Dense encode table entry for `AlphabetKind::Bytes` (8-byte cache-friendly layout).
#[derive(Debug, Clone, Copy, Default)]
pub struct ArithEncodeEntry {
    pub cum_low: u16,
    pub freq: u16,
    pub next_state: u32,
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct ArithIntervalEntry {
    pub start: u32,
    pub end: u32,
    pub cum_low: u16,
    pub freq: u16,
    pub offset_bits: u8,
}

/// Compiled CDF state for one Markov context (used by both `Arithmetic` and `Range` strategies).
#[derive(Debug, Clone)]
pub(crate) struct ArithmeticState {
    pub cdf_bits: u8,
    /// Ordered leaves matching `freqs` and `cdf`.
    pub leaves: Vec<CodeLeaf>,
    /// Quantized leaf frequencies summing to `1 << cdf_bits` (each >= 1).
    pub freqs: Vec<u16>,
    /// Cumulative frequencies of length `leaves.len() + 1` (`cdf[0] = 0`, `cdf[n] = 1 << cdf_bits`).
    pub cdf: Vec<u32>,
    /// Precomputed next-state ID for each leaf (0 for Eos/Escape/Interval).
    pub leaf_next_state: Vec<u32>,
    /// Dense O(1) encode table for `AlphabetKind::Bytes` (256 entries).
    pub dense_encode: Option<Vec<ArithEncodeEntry>>,
    /// Sparse sorted `(sym, ArithEncodeEntry)` for `Utf8` / `Tokens`.
    pub sparse_encode: Vec<(u32, ArithEncodeEntry)>,
    pub eos: Option<(u16, u16)>,
    pub escape: Option<(u16, u16)>,
    pub lz_match: Option<(u16, u16)>,
    pub intervals: Vec<ArithIntervalEntry>,
    /// Sorted `(sym, next_state)` for non-zero state transitions.
    pub transitions: Vec<(u32, u32)>,
    /// 256-entry lookup table mapping `target >> (cdf_bits - 8)` to starting leaf index.
    pub decode_lut: Vec<u16>,
}

impl ArithmeticState {
    #[inline]
    pub(crate) fn total(&self) -> u32 {
        1u32 << self.cdf_bits
    }

    #[inline]
    pub(crate) fn next_state_for(&self, sym: u32, single_sym_states: &[(u32, u32)]) -> u32 {
        if let Ok(idx) = self.transitions.binary_search_by_key(&sym, |&(s, _)| s) {
            return self.transitions[idx].1;
        }
        if let Ok(idx) = single_sym_states.binary_search_by_key(&sym, |&(s, _)| s) {
            return single_sym_states[idx].1;
        }
        0
    }

    /// Finds the leaf index `i` such that `cdf[i] <= target < cdf[i + 1]`.
    #[inline]
    pub(crate) fn lookup_target(&self, target: u32) -> usize {
        let bucket = (target >> (self.cdf_bits - 8)) as usize;
        let mut idx = self.decode_lut[bucket] as usize;
        let n = self.leaves.len();
        // Fast linear scan from LUT hint (usually 0-2 steps)
        while idx + 1 < n && self.cdf[idx + 1] <= target {
            idx += 1;
        }
        idx
    }

    #[inline]
    pub(crate) fn find_interval(&self, sym: u32) -> Option<ArithIntervalEntry> {
        let idx = self.intervals.partition_point(|iv| iv.end < sym);
        if idx < self.intervals.len()
            && self.intervals[idx].start <= sym
            && sym <= self.intervals[idx].end
        {
            Some(self.intervals[idx])
        } else {
            None
        }
    }

    /// Returns exact fractional self-information in bits (`-log2(P(sym | state))`) and next state.
    pub(crate) fn symbol_surprisal(
        &self,
        sym: u32,
        alphabet: AlphabetKind,
        single_sym_states: &[(u32, u32)],
    ) -> Result<(f64, u32), CodecError> {
        let total = self.total() as f64;
        if let Some(ref dense) = self.dense_encode {
            if sym > 255 {
                return Err(CodecError::InvalidSymbol(sym));
            }
            let e = dense[sym as usize];
            if e.freq == 0 {
                return Err(CodecError::InvalidSymbol(sym));
            }
            let bits = -log2_f64((e.freq as f64) / total);
            return Ok((bits, e.next_state));
        }
        if let Ok(idx) = self.sparse_encode.binary_search_by_key(&sym, |&(s, _)| s) {
            let e = self.sparse_encode[idx].1;
            let bits = -log2_f64((e.freq as f64) / total);
            return Ok((bits, e.next_state));
        }
        if !self.intervals.is_empty() {
            let iv = self
                .find_interval(sym)
                .ok_or(CodecError::InvalidSymbol(sym))?;
            let next = self.next_state_for(sym, single_sym_states);
            let bits = -log2_f64((iv.freq as f64) / total) + (iv.offset_bits as f64);
            return Ok((bits, next));
        }
        if let Some((_, esc_freq)) = self.escape {
            let raw_bits = raw_symbol_bits_for(alphabet, sym)?;
            let next = self.next_state_for(sym, single_sym_states);
            let bits = -log2_f64((esc_freq as f64) / total) + (raw_bits as f64);
            return Ok((bits, next));
        }
        Err(CodecError::InvalidSymbol(sym))
    }

    /// Returns exact fractional self-information in bits for a prefix-free word slice.
    pub(crate) fn word_surprisal(
        &self,
        word: &[u8],
        dict: &WordDictionary,
        single_sym_states: &[(u32, u32)],
    ) -> Result<(f64, u32, Option<u32>), CodecError> {
        let total = self.total() as f64;
        let dict_id = dict.lookup(word);
        if let Some(sym) = dict_id {
            if let Ok(idx) = self.sparse_encode.binary_search_by_key(&sym, |&(s, _)| s) {
                let e = self.sparse_encode[idx].1;
                let bits = -log2_f64((e.freq as f64) / total);
                return Ok((bits, e.next_state, Some(sym)));
            }
        }
        if let Some((_, esc_freq)) = self.escape {
            let raw_bits = raw_word_bit_len(word) as f64;
            let next = dict_id
                .map(|id| self.next_state_for(id, single_sym_states))
                .unwrap_or(0);
            let bits = -log2_f64((esc_freq as f64) / total) + raw_bits;
            return Ok((bits, next, dict_id));
        }
        Err(CodecError::InvalidCodeword)
    }

    pub(crate) fn memory_footprint_bytes(&self) -> usize {
        let mut total = core::mem::size_of::<Self>();
        total += self.leaves.len() * core::mem::size_of::<CodeLeaf>();
        total += self.freqs.len() * core::mem::size_of::<u16>();
        total += self.cdf.len() * core::mem::size_of::<u32>();
        total += self.leaf_next_state.len() * core::mem::size_of::<u32>();
        if let Some(ref d) = self.dense_encode {
            total += d.len() * core::mem::size_of::<ArithEncodeEntry>();
        }
        total += self.sparse_encode.len() * core::mem::size_of::<(u32, ArithEncodeEntry)>();
        total += self.intervals.len() * core::mem::size_of::<ArithIntervalEntry>();
        total += self.transitions.len() * core::mem::size_of::<(u32, u32)>();
        total += self.decode_lut.len() * core::mem::size_of::<u16>();
        total
    }
}

/// Picks an appropriate CDF precision in `MIN_CDF_BITS..=MAX_CDF_BITS` for `num_leaves`.
pub(crate) fn choose_cdf_bits(num_leaves: usize, requested: u8) -> Result<u8, CodecError> {
    let mut bits = requested.clamp(MIN_CDF_BITS, MAX_CDF_BITS);
    while (1usize << bits) < num_leaves {
        if bits >= MAX_CDF_BITS {
            return Err(CodecError::InvalidConfig(
                "too many leaves for arithmetic CDF precision (max 32768)",
            ));
        }
        bits += 1;
    }
    Ok(bits)
}

/// Quantizes positive weights into `u16` frequencies summing exactly to `1 << cdf_bits`,
/// with every entry `>= 1`.
pub fn quantize_weights(weights: &[u64], cdf_bits: u8) -> Result<Vec<u16>, CodecError> {
    let n = weights.len();
    if n == 0 {
        return Err(CodecError::EmptyModel);
    }
    if !(MIN_CDF_BITS..=MAX_CDF_BITS).contains(&cdf_bits) {
        return Err(CodecError::InvalidConfig("cdf_bits must be in 10..=15"));
    }
    let total = 1u64 << cdf_bits;
    if (n as u64) > total {
        return Err(CodecError::InvalidConfig(
            "number of leaves exceeds arithmetic CDF total",
        ));
    }

    let sum: u128 = weights.iter().map(|&w| w.max(1) as u128).sum();
    let total_u128 = total as u128;

    let mut freqs = vec![0u32; n];
    let mut remainders = vec![0u128; n];
    let mut allocated: u64 = 0;

    for (i, &raw_w) in weights.iter().enumerate() {
        let w = raw_w.max(1) as u128;
        let scaled = w * total_u128;
        let q = (scaled / sum) as u32;
        let r = scaled % sum;
        let f = q.max(1);
        freqs[i] = f;
        remainders[i] = r;
        allocated += f as u64;
    }

    if allocated < total {
        let deficit = (total - allocated) as usize;
        let mut order: Vec<usize> = (0..n).collect();
        order.sort_by(|&a, &b| {
            remainders[b]
                .cmp(&remainders[a])
                .then_with(|| weights[b].cmp(&weights[a]))
                .then_with(|| a.cmp(&b))
        });
        for k in 0..deficit {
            freqs[order[k % n]] += 1;
        }
    } else if allocated > total {
        let mut excess = (allocated - total) as usize;
        // Repeatedly decrement largest frequencies (> 1) to preserve relative proportions.
        while excess > 0 {
            let mut candidates: Vec<usize> = (0..n).filter(|&i| freqs[i] > 1).collect();
            if candidates.is_empty() {
                return Err(CodecError::InvalidConfig(
                    "unable to quantize weights to CDF total",
                ));
            }
            candidates.sort_by(|&a, &b| {
                freqs[b]
                    .cmp(&freqs[a])
                    .then_with(|| remainders[a].cmp(&remainders[b]))
                    .then_with(|| a.cmp(&b))
            });
            for idx in candidates {
                if excess == 0 {
                    break;
                }
                if freqs[idx] > 1 {
                    freqs[idx] -= 1;
                    excess -= 1;
                }
            }
        }
    }

    Ok(freqs.into_iter().map(|f| f as u16).collect())
}

/// Builds a runtime `ArithmeticState` from ordered `(leaf, quantized_freq)` pairs.
pub(crate) fn build_arithmetic_state(
    leaves: Vec<CodeLeaf>,
    freqs: Vec<u16>,
    cdf_bits: u8,
    mut transitions: Vec<(u32, u32)>,
    single_sym_states: &[(u32, u32)],
    alphabet: AlphabetKind,
) -> Result<ArithmeticState, CodecError> {
    if leaves.len() != freqs.len() || leaves.is_empty() {
        return Err(CodecError::InvalidFormat(
            "mismatched leaves and frequencies",
        ));
    }
    if !(MIN_CDF_BITS..=MAX_CDF_BITS).contains(&cdf_bits) {
        return Err(CodecError::InvalidFormat("invalid cdf_bits"));
    }
    let expected_total = 1u32 << cdf_bits;
    let mut cdf = Vec::with_capacity(leaves.len() + 1);
    let mut acc = 0u32;
    cdf.push(0);
    for &f in &freqs {
        if f == 0 {
            return Err(CodecError::InvalidFormat(
                "zero frequency in arithmetic CDF",
            ));
        }
        acc = acc
            .checked_add(f as u32)
            .ok_or(CodecError::InvalidFormat("CDF sum overflow"))?;
        cdf.push(acc);
    }
    if acc != expected_total {
        return Err(CodecError::InvalidFormat(
            "arithmetic CDF total does not match 2^cdf_bits",
        ));
    }

    transitions.sort_unstable();
    let next_for = |sym: u32| -> u32 {
        if let Ok(idx) = transitions.binary_search_by_key(&sym, |&(s, _)| s) {
            return transitions[idx].1;
        }
        if let Ok(idx) = single_sym_states.binary_search_by_key(&sym, |&(s, _)| s) {
            return single_sym_states[idx].1;
        }
        0
    };

    let is_dense_bytes = alphabet == AlphabetKind::Bytes;
    let mut dense_encode = if is_dense_bytes {
        Some(vec![ArithEncodeEntry::default(); 256])
    } else {
        None
    };
    let mut sparse_encode = Vec::new();
    let mut eos = None;
    let mut escape = None;
    let mut lz_match = None;
    let mut intervals = Vec::new();
    let mut leaf_next_state = vec![0u32; leaves.len()];

    for (i, &leaf) in leaves.iter().enumerate() {
        let cum_low = cdf[i] as u16;
        let freq = freqs[i];
        match leaf {
            CodeLeaf::Eos => {
                eos = Some((cum_low, freq));
            }
            CodeLeaf::Escape => {
                escape = Some((cum_low, freq));
            }
            CodeLeaf::Match => {
                lz_match = Some((cum_low, freq));
            }
            CodeLeaf::Symbol(sym) => {
                let next_state = next_for(sym);
                leaf_next_state[i] = next_state;
                let entry = ArithEncodeEntry {
                    cum_low,
                    freq,
                    next_state,
                };
                if let Some(ref mut dense) = dense_encode {
                    if (sym as usize) < 256 {
                        dense[sym as usize] = entry;
                    }
                } else {
                    sparse_encode.push((sym, entry));
                }
            }
            CodeLeaf::Interval { start, end } => {
                let span = (end as u64) - (start as u64) + 1;
                let offset_bits = bits_needed(span);
                intervals.push(ArithIntervalEntry {
                    start,
                    end,
                    cum_low,
                    freq,
                    offset_bits,
                });
            }
        }
    }

    sparse_encode.sort_unstable_by_key(|&(s, _)| s);
    intervals.sort_unstable_by_key(|iv| iv.start);

    // Build 256-entry decode acceleration table
    let shift = cdf_bits - 8;
    let mut decode_lut = vec![0u16; 256];
    let mut leaf_idx = 0usize;
    let n = leaves.len();
    for bucket in 0..256usize {
        let thresh = (bucket as u32) << shift;
        while leaf_idx + 1 < n && cdf[leaf_idx + 1] <= thresh {
            leaf_idx += 1;
        }
        decode_lut[bucket] = leaf_idx as u16;
    }

    Ok(ArithmeticState {
        cdf_bits,
        leaves,
        freqs,
        cdf,
        leaf_next_state,
        dense_encode,
        sparse_encode,
        eos,
        escape,
        lz_match,
        intervals,
        transitions,
        decode_lut,
    })
}

#[inline]
fn raw_symbol_bits_for(alphabet: AlphabetKind, sym: u32) -> Result<u8, CodecError> {
    match alphabet {
        AlphabetKind::Bytes => Ok(8),
        AlphabetKind::Utf8 => {
            let ch = char::from_u32(sym).ok_or(CodecError::InvalidUtf8)?;
            Ok((ch.len_utf8() * 8) as u8)
        }
        AlphabetKind::Tokens { vocab_size } | AlphabetKind::Words { vocab_size } => {
            if sym >= vocab_size {
                return Err(CodecError::InvalidSymbol(sym));
            }
            Ok(bits_needed(vocab_size as u64))
        }
    }
}

// ============================================================================
// 1. Bit-Renormalizing Arithmetic Coder (Moffat-Neal-Witten, 32-bit state)
//    Strictly sort-preserving when CDFs are in ascending logical order.
// ============================================================================

/// Bit-sink abstraction so the arithmetic encoder supports both `Vec<u8>` (`BitWriter`)
/// and zero-allocation `&mut [u8]` (`SliceBitWriter`).
pub(crate) trait ArithBitSink {
    fn put_bit(&mut self, bit: bool) -> Result<(), CodecError>;
}

impl ArithBitSink for BitWriter {
    #[inline]
    fn put_bit(&mut self, bit: bool) -> Result<(), CodecError> {
        self.write_bit(bit);
        Ok(())
    }
}

impl ArithBitSink for SliceBitWriter<'_> {
    #[inline]
    fn put_bit(&mut self, bit: bool) -> Result<(), CodecError> {
        self.write_bits(bit as u32, 1)
    }
}

/// 32-bit bit-renormalizing arithmetic encoder.
pub(crate) struct BitArithEncoder {
    low: u64,
    high: u64,
    pending: usize,
}

impl BitArithEncoder {
    #[inline]
    pub fn new() -> Self {
        Self {
            low: 0,
            high: AC_TOP,
            pending: 0,
        }
    }

    /// Encodes a symbol with cumulative range `[cum_low, cum_low + freq)` out of `1 << cdf_bits`.
    #[inline]
    pub fn encode_pow2<S: ArithBitSink>(
        &mut self,
        cum_low: u32,
        freq: u32,
        cdf_bits: u8,
        sink: &mut S,
    ) -> Result<(), CodecError> {
        let range = (self.high - self.low) + 1;
        let hi_cum = (cum_low + freq) as u64;
        let lo_cum = cum_low as u64;
        self.high = self.low + ((range * hi_cum) >> cdf_bits) - 1;
        self.low += (range * lo_cum) >> cdf_bits;
        self.renormalize(sink)
    }

    /// Encodes `val` with cumulative range `[cum_low, cum_low + freq)` out of arbitrary `total`.
    #[inline]
    pub fn encode_freq<S: ArithBitSink>(
        &mut self,
        cum_low: u32,
        freq: u32,
        total: u32,
        sink: &mut S,
    ) -> Result<(), CodecError> {
        let range = (self.high - self.low) + 1;
        let total64 = total as u64;
        self.high = self.low + (range * (cum_low + freq) as u64) / total64 - 1;
        self.low += (range * cum_low as u64) / total64;
        self.renormalize(sink)
    }

    /// Encodes `nbits` bits of `val` MSB-first uniformly (strictly sort-preserving).
    pub fn encode_uniform_bits<S: ArithBitSink>(
        &mut self,
        val: u32,
        nbits: u8,
        sink: &mut S,
    ) -> Result<(), CodecError> {
        let mut rem = nbits;
        while rem > 0 {
            let chunk = rem.min(8);
            rem -= chunk;
            let bits = (val >> rem) & ((1u32 << chunk) - 1);
            self.encode_pow2(bits, 1, chunk, sink)?;
        }
        Ok(())
    }

    #[inline]
    fn renormalize<S: ArithBitSink>(&mut self, sink: &mut S) -> Result<(), CodecError> {
        loop {
            if self.high < AC_HALF {
                self.emit_bit_plus_pending(false, sink)?;
            } else if self.low >= AC_HALF {
                self.emit_bit_plus_pending(true, sink)?;
                self.low -= AC_HALF;
                self.high -= AC_HALF;
            } else if self.low >= AC_QUARTER && self.high < AC_THREE_Q {
                self.pending += 1;
                self.low -= AC_QUARTER;
                self.high -= AC_QUARTER;
            } else {
                break;
            }
            self.low <<= 1;
            self.high = (self.high << 1) | 1;
        }
        Ok(())
    }

    #[inline]
    fn emit_bit_plus_pending<S: ArithBitSink>(
        &mut self,
        bit: bool,
        sink: &mut S,
    ) -> Result<(), CodecError> {
        sink.put_bit(bit)?;
        while self.pending > 0 {
            sink.put_bit(!bit)?;
            self.pending -= 1;
        }
        Ok(())
    }

    /// Flushes the final interval midpoint so that zero-padded trailing bytes decode identically
    /// and strictly preserve lexicographical sort order.
    pub fn finish<S: ArithBitSink>(mut self, sink: &mut S) -> Result<(), CodecError> {
        self.pending += 1;
        if self.low < AC_QUARTER {
            self.emit_bit_plus_pending(false, sink)?;
        } else {
            self.emit_bit_plus_pending(true, sink)?;
        }
        Ok(())
    }
}

/// 32-bit bit-renormalizing arithmetic decoder.
pub(crate) struct BitArithDecoder<'a> {
    reader: BitReader<'a>,
    low: u64,
    high: u64,
    value: u64,
}

impl<'a> BitArithDecoder<'a> {
    pub fn new(input: &'a [u8]) -> Self {
        let mut reader = BitReader::new(input);
        let mut value = 0u64;
        for _ in 0..32 {
            let bit = if reader.bits_remaining() > 0 {
                reader.read_bits(1).unwrap_or(0) as u64
            } else {
                0
            };
            value = (value << 1) | bit;
        }
        Self {
            reader,
            low: 0,
            high: AC_TOP,
            value,
        }
    }

    #[inline]
    pub fn bits_remaining(&self) -> usize {
        self.reader.bits_remaining()
    }

    #[inline]
    pub fn target_pow2(&self, cdf_bits: u8) -> u32 {
        let range = (self.high - self.low) + 1;
        let offset = self.value - self.low;
        ((((offset + 1) << cdf_bits) - 1) / range) as u32
    }

    #[inline]
    pub fn consume_pow2(&mut self, cum_low: u32, freq: u32, cdf_bits: u8) {
        let range = (self.high - self.low) + 1;
        let hi_cum = (cum_low + freq) as u64;
        let lo_cum = cum_low as u64;
        self.high = self.low + ((range * hi_cum) >> cdf_bits) - 1;
        self.low += (range * lo_cum) >> cdf_bits;
        self.renormalize();
    }

    #[inline]
    pub fn target_freq(&self, total: u32) -> u32 {
        let range = (self.high - self.low) + 1;
        let offset = self.value - self.low;
        ((((offset + 1) * total as u64) - 1) / range) as u32
    }

    #[inline]
    pub fn consume_freq(&mut self, cum_low: u32, freq: u32, total: u32) {
        let range = (self.high - self.low) + 1;
        let total64 = total as u64;
        self.high = self.low + (range * (cum_low + freq) as u64) / total64 - 1;
        self.low += (range * cum_low as u64) / total64;
        self.renormalize();
    }

    pub fn decode_uniform_bits(&mut self, nbits: u8) -> u32 {
        let mut val = 0u32;
        let mut rem = nbits;
        while rem > 0 {
            let chunk = rem.min(8);
            rem -= chunk;
            let bits = self.target_pow2(chunk);
            self.consume_pow2(bits, 1, chunk);
            val = (val << chunk) | bits;
        }
        val
    }

    #[inline]
    fn renormalize(&mut self) {
        loop {
            if self.high < AC_HALF {
                // nothing
            } else if self.low >= AC_HALF {
                self.value -= AC_HALF;
                self.low -= AC_HALF;
                self.high -= AC_HALF;
            } else if self.low >= AC_QUARTER && self.high < AC_THREE_Q {
                self.value -= AC_QUARTER;
                self.low -= AC_QUARTER;
                self.high -= AC_QUARTER;
            } else {
                break;
            }
            self.low <<= 1;
            self.high = (self.high << 1) | 1;
            let bit = if self.reader.bits_remaining() > 0 {
                self.reader.read_bits(1).unwrap_or(0) as u64
            } else {
                0
            };
            self.value = (self.value << 1) | bit;
        }
    }
}

// ============================================================================
// 2. Byte-Renormalizing Carry-Propagating Range Coder
//    Fast byte-at-a-time renormalization AND strictly sort-preserving.
// ============================================================================

pub(crate) trait RangeByteSink {
    fn put_byte(&mut self, byte: u8) -> Result<(), CodecError>;
}

impl RangeByteSink for Vec<u8> {
    #[inline]
    fn put_byte(&mut self, byte: u8) -> Result<(), CodecError> {
        self.push(byte);
        Ok(())
    }
}

pub(crate) struct SliceByteSink<'a> {
    out: &'a mut [u8],
    pos: usize,
}

impl<'a> SliceByteSink<'a> {
    #[inline]
    pub fn new(out: &'a mut [u8]) -> Self {
        Self { out, pos: 0 }
    }

    #[inline]
    pub fn written(&self) -> usize {
        self.pos
    }
}

impl RangeByteSink for SliceByteSink<'_> {
    #[inline]
    fn put_byte(&mut self, byte: u8) -> Result<(), CodecError> {
        if self.pos >= self.out.len() {
            return Err(CodecError::OutputBufferTooSmall {
                needed: self.pos + 1,
                available: self.out.len(),
            });
        }
        self.out[self.pos] = byte;
        self.pos += 1;
        Ok(())
    }
}

/// 32-bit byte-renormalizing carry-propagating range encoder.
pub(crate) struct RangeEncoder {
    low: u64,
    range: u32,
    cache: u8,
    cache_size: usize,
    first_byte: bool,
}

impl RangeEncoder {
    #[inline]
    pub fn new() -> Self {
        Self {
            low: 0,
            range: 0xFFFF_FFFF,
            cache: 0,
            cache_size: 1,
            first_byte: true,
        }
    }

    #[inline]
    pub fn encode_pow2<S: RangeByteSink>(
        &mut self,
        cum_low: u32,
        freq: u32,
        cdf_bits: u8,
        sink: &mut S,
    ) -> Result<(), CodecError> {
        let r = self.range >> cdf_bits;
        self.low += (cum_low as u64) * (r as u64);
        self.range = freq * r;
        while self.range < RC_TOP {
            self.shift_low(sink)?;
            self.range <<= 8;
        }
        Ok(())
    }

    pub fn encode_uniform_bits<S: RangeByteSink>(
        &mut self,
        val: u32,
        nbits: u8,
        sink: &mut S,
    ) -> Result<(), CodecError> {
        let mut rem = nbits;
        while rem > 0 {
            let chunk = rem.min(8);
            rem -= chunk;
            let bits = (val >> rem) & ((1u32 << chunk) - 1);
            self.encode_pow2(bits, 1, chunk, sink)?;
        }
        Ok(())
    }

    #[inline]
    fn shift_low<S: RangeByteSink>(&mut self, sink: &mut S) -> Result<(), CodecError> {
        let low_hi = (self.low >> 32) as u32;
        if (self.low as u32) < 0xFF00_0000 || low_hi != 0 {
            let mut temp = self.cache;
            loop {
                if self.first_byte {
                    self.first_byte = false;
                } else {
                    sink.put_byte(temp.wrapping_add(low_hi as u8))?;
                }
                temp = 0xFF;
                self.cache_size -= 1;
                if self.cache_size == 0 {
                    break;
                }
            }
            self.cache = ((self.low >> 24) & 0xFF) as u8;
        }
        self.cache_size += 1;
        self.low = ((self.low as u32) << 8) as u64;
        Ok(())
    }

    pub fn finish<S: RangeByteSink>(mut self, sink: &mut S) -> Result<(), CodecError> {
        for _ in 0..5 {
            self.shift_low(sink)?;
        }
        Ok(())
    }
}

/// 32-bit byte-renormalizing range decoder.
pub(crate) struct RangeDecoder<'a> {
    data: &'a [u8],
    pos: usize,
    range: u32,
    code: u32,
}

impl<'a> RangeDecoder<'a> {
    pub fn new(data: &'a [u8]) -> Self {
        let mut dec = Self {
            data,
            pos: 0,
            range: 0xFFFF_FFFF,
            code: 0,
        };
        for _ in 0..4 {
            let b = dec.next_byte();
            dec.code = (dec.code << 8) | (b as u32);
        }
        dec
    }

    #[inline]
    fn next_byte(&mut self) -> u8 {
        if self.pos < self.data.len() {
            let b = self.data[self.pos];
            self.pos += 1;
            b
        } else {
            0
        }
    }

    #[inline]
    pub fn bytes_consumed(&self) -> usize {
        self.pos
    }

    #[inline]
    pub fn bits_remaining(&self) -> usize {
        (self.data.len().saturating_sub(self.pos)) * 8
    }

    #[inline]
    pub fn target_pow2(&self, cdf_bits: u8) -> u32 {
        let r = self.range >> cdf_bits;
        let max_t = (1u32 << cdf_bits) - 1;
        (self.code / r).min(max_t)
    }

    #[inline]
    pub fn consume_pow2(&mut self, cum_low: u32, freq: u32, cdf_bits: u8) {
        let r = self.range >> cdf_bits;
        self.code -= cum_low * r;
        self.range = freq * r;
        while self.range < RC_TOP {
            let b = self.next_byte();
            self.code = (self.code << 8) | (b as u32);
            self.range <<= 8;
        }
    }

    pub fn decode_uniform_bits(&mut self, nbits: u8) -> u32 {
        let mut val = 0u32;
        let mut rem = nbits;
        while rem > 0 {
            let chunk = rem.min(8);
            rem -= chunk;
            let bits = self.target_pow2(chunk);
            self.consume_pow2(bits, 1, chunk);
            val = (val << chunk) | bits;
        }
        val
    }
}

// ============================================================================
// Shared state-machine encode/decode helpers for CompiledCodec
// ============================================================================

#[inline]
pub(crate) fn encode_symbol_bit_arith<S: ArithBitSink>(
    states: &[ArithmeticState],
    single_sym_states: &[(u32, u32)],
    alphabet: AlphabetKind,
    state: &mut u32,
    sym: u32,
    enc: &mut BitArithEncoder,
    sink: &mut S,
) -> Result<f64, CodecError> {
    let st = &states[*state as usize];
    let total = st.total() as f64;
    if let Some(ref dense) = st.dense_encode {
        if sym > 255 {
            return Err(CodecError::InvalidSymbol(sym));
        }
        let e = dense[sym as usize];
        if e.freq == 0 {
            return Err(CodecError::InvalidSymbol(sym));
        }
        enc.encode_pow2(e.cum_low as u32, e.freq as u32, st.cdf_bits, sink)?;
        *state = e.next_state;
        return Ok(-log2_f64((e.freq as f64) / total));
    }
    if let Ok(idx) = st.sparse_encode.binary_search_by_key(&sym, |&(s, _)| s) {
        let e = st.sparse_encode[idx].1;
        enc.encode_pow2(e.cum_low as u32, e.freq as u32, st.cdf_bits, sink)?;
        *state = e.next_state;
        return Ok(-log2_f64((e.freq as f64) / total));
    }
    if !st.intervals.is_empty() {
        let iv = st
            .find_interval(sym)
            .ok_or(CodecError::InvalidSymbol(sym))?;
        enc.encode_pow2(iv.cum_low as u32, iv.freq as u32, st.cdf_bits, sink)?;
        enc.encode_uniform_bits(sym - iv.start, iv.offset_bits, sink)?;
        *state = st.next_state_for(sym, single_sym_states);
        return Ok(-log2_f64((iv.freq as f64) / total) + (iv.offset_bits as f64));
    }
    if let Some((esc_low, esc_freq)) = st.escape {
        enc.encode_pow2(esc_low as u32, esc_freq as u32, st.cdf_bits, sink)?;
        let raw_bits = raw_symbol_bits_for(alphabet, sym)?;
        enc.encode_uniform_bits(sym, raw_bits, sink)?;
        *state = st.next_state_for(sym, single_sym_states);
        return Ok(-log2_f64((esc_freq as f64) / total) + (raw_bits as f64));
    }
    Err(CodecError::InvalidSymbol(sym))
}

#[inline]
pub(crate) fn decode_symbol_bit_arith(
    states: &[ArithmeticState],
    single_sym_states: &[(u32, u32)],
    alphabet: AlphabetKind,
    state: &mut u32,
    dec: &mut BitArithDecoder<'_>,
) -> Result<Option<u32>, CodecError> {
    let st = &states[*state as usize];
    let target = dec.target_pow2(st.cdf_bits);
    let idx = st.lookup_target(target);
    let cum_low = st.cdf[idx];
    let freq = st.freqs[idx] as u32;
    dec.consume_pow2(cum_low, freq, st.cdf_bits);

    match st.leaves[idx] {
        CodeLeaf::Eos => Ok(None),
        CodeLeaf::Symbol(sym) => {
            *state = st.leaf_next_state[idx];
            Ok(Some(sym))
        }
        CodeLeaf::Interval { start, end } => {
            let span = (end as u64) - (start as u64) + 1;
            let offset_bits = bits_needed(span);
            let offset = dec.decode_uniform_bits(offset_bits);
            let sym = start.saturating_add(offset);
            if sym > end || sym > alphabet.max_symbol() {
                return Err(CodecError::InvalidCodeword);
            }
            *state = st.next_state_for(sym, single_sym_states);
            Ok(Some(sym))
        }
        CodeLeaf::Escape => {
            let raw_bits = match alphabet {
                AlphabetKind::Bytes => 8,
                AlphabetKind::Utf8 => 21,
                AlphabetKind::Tokens { vocab_size } | AlphabetKind::Words { vocab_size } => {
                    bits_needed(vocab_size as u64)
                }
            };
            let sym = dec.decode_uniform_bits(raw_bits);
            if sym > alphabet.max_symbol() {
                return Err(CodecError::InvalidCodeword);
            }
            *state = st.next_state_for(sym, single_sym_states);
            Ok(Some(sym))
        }
        CodeLeaf::Match => Err(CodecError::InvalidCodeword),
    }
}

#[inline]
pub(crate) fn encode_symbol_range<S: RangeByteSink>(
    states: &[ArithmeticState],
    single_sym_states: &[(u32, u32)],
    alphabet: AlphabetKind,
    state: &mut u32,
    sym: u32,
    enc: &mut RangeEncoder,
    sink: &mut S,
) -> Result<f64, CodecError> {
    let st = &states[*state as usize];
    let total = st.total() as f64;
    if let Some(ref dense) = st.dense_encode {
        if sym > 255 {
            return Err(CodecError::InvalidSymbol(sym));
        }
        let e = dense[sym as usize];
        if e.freq == 0 {
            return Err(CodecError::InvalidSymbol(sym));
        }
        enc.encode_pow2(e.cum_low as u32, e.freq as u32, st.cdf_bits, sink)?;
        *state = e.next_state;
        return Ok(-log2_f64((e.freq as f64) / total));
    }
    if let Ok(idx) = st.sparse_encode.binary_search_by_key(&sym, |&(s, _)| s) {
        let e = st.sparse_encode[idx].1;
        enc.encode_pow2(e.cum_low as u32, e.freq as u32, st.cdf_bits, sink)?;
        *state = e.next_state;
        return Ok(-log2_f64((e.freq as f64) / total));
    }
    if !st.intervals.is_empty() {
        let iv = st
            .find_interval(sym)
            .ok_or(CodecError::InvalidSymbol(sym))?;
        enc.encode_pow2(iv.cum_low as u32, iv.freq as u32, st.cdf_bits, sink)?;
        enc.encode_uniform_bits(sym - iv.start, iv.offset_bits, sink)?;
        *state = st.next_state_for(sym, single_sym_states);
        return Ok(-log2_f64((iv.freq as f64) / total) + (iv.offset_bits as f64));
    }
    if let Some((esc_low, esc_freq)) = st.escape {
        enc.encode_pow2(esc_low as u32, esc_freq as u32, st.cdf_bits, sink)?;
        let raw_bits = raw_symbol_bits_for(alphabet, sym)?;
        enc.encode_uniform_bits(sym, raw_bits, sink)?;
        *state = st.next_state_for(sym, single_sym_states);
        return Ok(-log2_f64((esc_freq as f64) / total) + (raw_bits as f64));
    }
    Err(CodecError::InvalidSymbol(sym))
}

#[inline]
pub(crate) fn decode_symbol_range(
    states: &[ArithmeticState],
    single_sym_states: &[(u32, u32)],
    alphabet: AlphabetKind,
    state: &mut u32,
    dec: &mut RangeDecoder<'_>,
) -> Result<Option<u32>, CodecError> {
    let st = &states[*state as usize];
    let target = dec.target_pow2(st.cdf_bits);
    let idx = st.lookup_target(target);
    let cum_low = st.cdf[idx];
    let freq = st.freqs[idx] as u32;
    dec.consume_pow2(cum_low, freq, st.cdf_bits);

    match st.leaves[idx] {
        CodeLeaf::Eos => Ok(None),
        CodeLeaf::Symbol(sym) => {
            *state = st.leaf_next_state[idx];
            Ok(Some(sym))
        }
        CodeLeaf::Interval { start, end } => {
            let span = (end as u64) - (start as u64) + 1;
            let offset_bits = bits_needed(span);
            let offset = dec.decode_uniform_bits(offset_bits);
            let sym = start.saturating_add(offset);
            if sym > end || sym > alphabet.max_symbol() {
                return Err(CodecError::InvalidCodeword);
            }
            *state = st.next_state_for(sym, single_sym_states);
            Ok(Some(sym))
        }
        CodeLeaf::Escape => {
            let raw_bits = match alphabet {
                AlphabetKind::Bytes => 8,
                AlphabetKind::Utf8 => 21,
                AlphabetKind::Tokens { vocab_size } | AlphabetKind::Words { vocab_size } => {
                    bits_needed(vocab_size as u64)
                }
            };
            let sym = dec.decode_uniform_bits(raw_bits);
            if sym > alphabet.max_symbol() {
                return Err(CodecError::InvalidCodeword);
            }
            *state = st.next_state_for(sym, single_sym_states);
            Ok(Some(sym))
        }
        CodeLeaf::Match => Err(CodecError::InvalidCodeword),
    }
}

pub(crate) fn encode_word_bit_arith<S: ArithBitSink>(
    states: &[ArithmeticState],
    single_sym_states: &[(u32, u32)],
    dict: &WordDictionary,
    state: &mut u32,
    word: &[u8],
    enc: &mut BitArithEncoder,
    sink: &mut S,
) -> Result<f64, CodecError> {
    let st = &states[*state as usize];
    let total = st.total() as f64;
    let dict_id = dict.lookup(word);
    if let Some(sym) = dict_id {
        if let Ok(idx) = st.sparse_encode.binary_search_by_key(&sym, |&(s, _)| s) {
            let e = st.sparse_encode[idx].1;
            enc.encode_pow2(e.cum_low as u32, e.freq as u32, st.cdf_bits, sink)?;
            *state = e.next_state;
            return Ok(-log2_f64((e.freq as f64) / total));
        }
    }
    let (esc_low, esc_freq) = st.escape.ok_or(CodecError::InvalidCodeword)?;
    enc.encode_pow2(esc_low as u32, esc_freq as u32, st.cdf_bits, sink)?;
    if is_prefix_free_word(word) {
        enc.encode_pow2(0, 1, 1, sink)?;
        for &b in word {
            enc.encode_pow2(b as u32, 1, 8, sink)?;
        }
    } else {
        enc.encode_pow2(1, 1, 1, sink)?;
        enc.encode_uniform_bits((word.len() - 1) as u32, 5, sink)?;
        for &b in word {
            enc.encode_pow2(b as u32, 1, 8, sink)?;
        }
    }
    *state = dict_id
        .map(|id| st.next_state_for(id, single_sym_states))
        .unwrap_or(0);
    Ok(-log2_f64((esc_freq as f64) / total) + (raw_word_bit_len(word) as f64))
}

pub(crate) fn decode_word_bit_arith(
    states: &[ArithmeticState],
    single_sym_states: &[(u32, u32)],
    dict: &WordDictionary,
    state: &mut u32,
    dec: &mut BitArithDecoder<'_>,
) -> Result<Option<Vec<u8>>, CodecError> {
    let st = &states[*state as usize];
    let target = dec.target_pow2(st.cdf_bits);
    let idx = st.lookup_target(target);
    let cum_low = st.cdf[idx];
    let freq = st.freqs[idx] as u32;
    dec.consume_pow2(cum_low, freq, st.cdf_bits);

    match st.leaves[idx] {
        CodeLeaf::Eos => Ok(None),
        CodeLeaf::Symbol(sym) => {
            let word = dict
                .word_bytes(sym)
                .ok_or(CodecError::InvalidSymbol(sym))?
                .to_vec();
            *state = st.leaf_next_state[idx];
            Ok(Some(word))
        }
        CodeLeaf::Escape => {
            let is_unterminated = dec.decode_uniform_bits(1) != 0;
            let mut word = Vec::with_capacity(8);
            if is_unterminated {
                let len = (dec.decode_uniform_bits(5) as usize) + 1;
                if len > MAX_WORD_LEN {
                    return Err(CodecError::InvalidCodeword);
                }
                for _ in 0..len {
                    word.push(dec.decode_uniform_bits(8) as u8);
                }
            } else {
                for _ in 0..MAX_WORD_LEN {
                    let b = dec.decode_uniform_bits(8) as u8;
                    word.push(b);
                    if is_delim_byte(b) {
                        break;
                    }
                }
            }
            *state = dict
                .lookup(&word)
                .map(|id| st.next_state_for(id, single_sym_states))
                .unwrap_or(0);
            Ok(Some(word))
        }
        CodeLeaf::Interval { .. } | CodeLeaf::Match => Err(CodecError::InvalidCodeword),
    }
}

pub(crate) fn encode_word_range<S: RangeByteSink>(
    states: &[ArithmeticState],
    single_sym_states: &[(u32, u32)],
    dict: &WordDictionary,
    state: &mut u32,
    word: &[u8],
    enc: &mut RangeEncoder,
    sink: &mut S,
) -> Result<f64, CodecError> {
    let st = &states[*state as usize];
    let total = st.total() as f64;
    let dict_id = dict.lookup(word);
    if let Some(sym) = dict_id {
        if let Ok(idx) = st.sparse_encode.binary_search_by_key(&sym, |&(s, _)| s) {
            let e = st.sparse_encode[idx].1;
            enc.encode_pow2(e.cum_low as u32, e.freq as u32, st.cdf_bits, sink)?;
            *state = e.next_state;
            return Ok(-log2_f64((e.freq as f64) / total));
        }
    }
    let (esc_low, esc_freq) = st.escape.ok_or(CodecError::InvalidCodeword)?;
    enc.encode_pow2(esc_low as u32, esc_freq as u32, st.cdf_bits, sink)?;
    if is_prefix_free_word(word) {
        enc.encode_pow2(0, 1, 1, sink)?;
        for &b in word {
            enc.encode_pow2(b as u32, 1, 8, sink)?;
        }
    } else {
        enc.encode_pow2(1, 1, 1, sink)?;
        enc.encode_uniform_bits((word.len() - 1) as u32, 5, sink)?;
        for &b in word {
            enc.encode_pow2(b as u32, 1, 8, sink)?;
        }
    }
    *state = dict_id
        .map(|id| st.next_state_for(id, single_sym_states))
        .unwrap_or(0);
    Ok(-log2_f64((esc_freq as f64) / total) + (raw_word_bit_len(word) as f64))
}

pub(crate) fn decode_word_range(
    states: &[ArithmeticState],
    single_sym_states: &[(u32, u32)],
    dict: &WordDictionary,
    state: &mut u32,
    dec: &mut RangeDecoder<'_>,
) -> Result<Option<Vec<u8>>, CodecError> {
    let st = &states[*state as usize];
    let target = dec.target_pow2(st.cdf_bits);
    let idx = st.lookup_target(target);
    let cum_low = st.cdf[idx];
    let freq = st.freqs[idx] as u32;
    dec.consume_pow2(cum_low, freq, st.cdf_bits);

    match st.leaves[idx] {
        CodeLeaf::Eos => Ok(None),
        CodeLeaf::Symbol(sym) => {
            let word = dict
                .word_bytes(sym)
                .ok_or(CodecError::InvalidSymbol(sym))?
                .to_vec();
            *state = st.leaf_next_state[idx];
            Ok(Some(word))
        }
        CodeLeaf::Escape => {
            let is_unterminated = dec.decode_uniform_bits(1) != 0;
            let mut word = Vec::with_capacity(8);
            if is_unterminated {
                let len = (dec.decode_uniform_bits(5) as usize) + 1;
                if len > MAX_WORD_LEN {
                    return Err(CodecError::InvalidCodeword);
                }
                for _ in 0..len {
                    word.push(dec.decode_uniform_bits(8) as u8);
                }
            } else {
                for _ in 0..MAX_WORD_LEN {
                    let b = dec.decode_uniform_bits(8) as u8;
                    word.push(b);
                    if is_delim_byte(b) {
                        break;
                    }
                }
            }
            *state = dict
                .lookup(&word)
                .map(|id| st.next_state_for(id, single_sym_states))
                .unwrap_or(0);
            Ok(Some(word))
        }
        CodeLeaf::Interval { .. } | CodeLeaf::Match => Err(CodecError::InvalidCodeword),
    }
}

#[derive(Debug)]
pub(crate) enum DecodedArithSym {
    Symbol(u32),
    Eos,
    Match { length: usize, distance: usize },
}

#[derive(Debug)]
pub(crate) enum DecodedArithWord {
    Word(Vec<u8>),
    Eos,
    Match { length: usize, distance: usize },
}

pub(crate) struct BitArithLzSink<'a, S: ArithBitSink> {
    pub enc: &'a mut BitArithEncoder,
    pub sink: &'a mut S,
}

impl<'a, S: ArithBitSink> LzBitSink for BitArithLzSink<'a, S> {
    #[inline]
    fn write_lz_bits(&mut self, bits: u32, len: u8) -> Result<(), CodecError> {
        self.enc.encode_uniform_bits(bits, len, self.sink)
    }
}

impl<'a> LzBitSource for BitArithDecoder<'a> {
    #[inline]
    fn read_lz_bits(&mut self, len: u8) -> Result<u32, CodecError> {
        Ok(self.decode_uniform_bits(len))
    }
}

pub(crate) struct RangeLzSink<'a, S: RangeByteSink> {
    pub enc: &'a mut RangeEncoder,
    pub sink: &'a mut S,
}

impl<'a, S: RangeByteSink> LzBitSink for RangeLzSink<'a, S> {
    #[inline]
    fn write_lz_bits(&mut self, bits: u32, len: u8) -> Result<(), CodecError> {
        self.enc.encode_uniform_bits(bits, len, self.sink)
    }
}

impl<'a> LzBitSource for RangeDecoder<'a> {
    #[inline]
    fn read_lz_bits(&mut self, len: u8) -> Result<u32, CodecError> {
        Ok(self.decode_uniform_bits(len))
    }
}

#[inline]
pub(crate) fn encode_match_bit_arith<S: ArithBitSink>(
    states: &[ArithmeticState],
    state: u32,
    length: usize,
    distance: usize,
    cfg: &Lz77Config,
    enc: &mut BitArithEncoder,
    sink: &mut S,
) -> Result<f64, CodecError> {
    let st = &states[state as usize];
    let (m_low, m_freq) = st.lz_match.ok_or(CodecError::InvalidCodeword)?;
    let total = st.total() as f64;
    enc.encode_pow2(m_low as u32, m_freq as u32, st.cdf_bits, sink)?;
    let mut lz_sink = BitArithLzSink { enc, sink };
    let param_bits = encode_match_params(length, distance, cfg, &mut lz_sink)?;
    Ok(-log2_f64((m_freq as f64) / total) + (param_bits as f64))
}

#[inline]
pub(crate) fn decode_token_bit_arith(
    states: &[ArithmeticState],
    single_sym_states: &[(u32, u32)],
    alphabet: AlphabetKind,
    cfg: &Lz77Config,
    state: &mut u32,
    dec: &mut BitArithDecoder<'_>,
) -> Result<DecodedArithSym, CodecError> {
    let st = &states[*state as usize];
    let target = dec.target_pow2(st.cdf_bits);
    let idx = st.lookup_target(target);
    let cum_low = st.cdf[idx];
    let freq = st.freqs[idx] as u32;
    dec.consume_pow2(cum_low, freq, st.cdf_bits);

    match st.leaves[idx] {
        CodeLeaf::Eos => Ok(DecodedArithSym::Eos),
        CodeLeaf::Symbol(sym) => {
            *state = st.leaf_next_state[idx];
            Ok(DecodedArithSym::Symbol(sym))
        }
        CodeLeaf::Interval { start, end } => {
            let span = (end as u64) - (start as u64) + 1;
            let offset_bits = bits_needed(span);
            let offset = dec.decode_uniform_bits(offset_bits);
            let sym = start.saturating_add(offset);
            if sym > end || sym > alphabet.max_symbol() {
                return Err(CodecError::InvalidCodeword);
            }
            *state = st.next_state_for(sym, single_sym_states);
            Ok(DecodedArithSym::Symbol(sym))
        }
        CodeLeaf::Escape => {
            let raw_bits = match alphabet {
                AlphabetKind::Bytes => 8,
                AlphabetKind::Utf8 => 21,
                AlphabetKind::Tokens { vocab_size } | AlphabetKind::Words { vocab_size } => {
                    bits_needed(vocab_size as u64)
                }
            };
            let sym = dec.decode_uniform_bits(raw_bits);
            if sym > alphabet.max_symbol() {
                return Err(CodecError::InvalidCodeword);
            }
            *state = st.next_state_for(sym, single_sym_states);
            Ok(DecodedArithSym::Symbol(sym))
        }
        CodeLeaf::Match => {
            let (length, distance) = decode_match_params(cfg, dec)?;
            Ok(DecodedArithSym::Match { length, distance })
        }
    }
}

#[inline]
pub(crate) fn encode_match_range<S: RangeByteSink>(
    states: &[ArithmeticState],
    state: u32,
    length: usize,
    distance: usize,
    cfg: &Lz77Config,
    enc: &mut RangeEncoder,
    sink: &mut S,
) -> Result<f64, CodecError> {
    let st = &states[state as usize];
    let (m_low, m_freq) = st.lz_match.ok_or(CodecError::InvalidCodeword)?;
    let total = st.total() as f64;
    enc.encode_pow2(m_low as u32, m_freq as u32, st.cdf_bits, sink)?;
    let mut lz_sink = RangeLzSink { enc, sink };
    let param_bits = encode_match_params(length, distance, cfg, &mut lz_sink)?;
    Ok(-log2_f64((m_freq as f64) / total) + (param_bits as f64))
}

#[inline]
pub(crate) fn decode_token_range(
    states: &[ArithmeticState],
    single_sym_states: &[(u32, u32)],
    alphabet: AlphabetKind,
    cfg: &Lz77Config,
    state: &mut u32,
    dec: &mut RangeDecoder<'_>,
) -> Result<DecodedArithSym, CodecError> {
    let st = &states[*state as usize];
    let target = dec.target_pow2(st.cdf_bits);
    let idx = st.lookup_target(target);
    let cum_low = st.cdf[idx];
    let freq = st.freqs[idx] as u32;
    dec.consume_pow2(cum_low, freq, st.cdf_bits);

    match st.leaves[idx] {
        CodeLeaf::Eos => Ok(DecodedArithSym::Eos),
        CodeLeaf::Symbol(sym) => {
            *state = st.leaf_next_state[idx];
            Ok(DecodedArithSym::Symbol(sym))
        }
        CodeLeaf::Interval { start, end } => {
            let span = (end as u64) - (start as u64) + 1;
            let offset_bits = bits_needed(span);
            let offset = dec.decode_uniform_bits(offset_bits);
            let sym = start.saturating_add(offset);
            if sym > end || sym > alphabet.max_symbol() {
                return Err(CodecError::InvalidCodeword);
            }
            *state = st.next_state_for(sym, single_sym_states);
            Ok(DecodedArithSym::Symbol(sym))
        }
        CodeLeaf::Escape => {
            let raw_bits = match alphabet {
                AlphabetKind::Bytes => 8,
                AlphabetKind::Utf8 => 21,
                AlphabetKind::Tokens { vocab_size } | AlphabetKind::Words { vocab_size } => {
                    bits_needed(vocab_size as u64)
                }
            };
            let sym = dec.decode_uniform_bits(raw_bits);
            if sym > alphabet.max_symbol() {
                return Err(CodecError::InvalidCodeword);
            }
            *state = st.next_state_for(sym, single_sym_states);
            Ok(DecodedArithSym::Symbol(sym))
        }
        CodeLeaf::Match => {
            let (length, distance) = decode_match_params(cfg, dec)?;
            Ok(DecodedArithSym::Match { length, distance })
        }
    }
}

pub(crate) fn decode_word_token_bit_arith(
    states: &[ArithmeticState],
    single_sym_states: &[(u32, u32)],
    dict: &WordDictionary,
    cfg: &Lz77Config,
    state: &mut u32,
    dec: &mut BitArithDecoder<'_>,
) -> Result<DecodedArithWord, CodecError> {
    let st = &states[*state as usize];
    let target = dec.target_pow2(st.cdf_bits);
    let idx = st.lookup_target(target);
    let cum_low = st.cdf[idx];
    let freq = st.freqs[idx] as u32;
    dec.consume_pow2(cum_low, freq, st.cdf_bits);

    match st.leaves[idx] {
        CodeLeaf::Eos => Ok(DecodedArithWord::Eos),
        CodeLeaf::Symbol(sym) => {
            let word = dict
                .word_bytes(sym)
                .ok_or(CodecError::InvalidSymbol(sym))?
                .to_vec();
            *state = st.leaf_next_state[idx];
            Ok(DecodedArithWord::Word(word))
        }
        CodeLeaf::Escape => {
            let is_unterminated = dec.decode_uniform_bits(1) != 0;
            let mut word = Vec::with_capacity(8);
            if is_unterminated {
                let len = (dec.decode_uniform_bits(5) as usize) + 1;
                if len > MAX_WORD_LEN {
                    return Err(CodecError::InvalidCodeword);
                }
                for _ in 0..len {
                    word.push(dec.decode_uniform_bits(8) as u8);
                }
            } else {
                for _ in 0..MAX_WORD_LEN {
                    let b = dec.decode_uniform_bits(8) as u8;
                    word.push(b);
                    if is_delim_byte(b) {
                        break;
                    }
                }
            }
            *state = dict
                .lookup(&word)
                .map(|id| st.next_state_for(id, single_sym_states))
                .unwrap_or(0);
            Ok(DecodedArithWord::Word(word))
        }
        CodeLeaf::Match => {
            let (length, distance) = decode_match_params(cfg, dec)?;
            Ok(DecodedArithWord::Match { length, distance })
        }
        CodeLeaf::Interval { .. } => Err(CodecError::InvalidCodeword),
    }
}

pub(crate) fn decode_word_token_range(
    states: &[ArithmeticState],
    single_sym_states: &[(u32, u32)],
    dict: &WordDictionary,
    cfg: &Lz77Config,
    state: &mut u32,
    dec: &mut RangeDecoder<'_>,
) -> Result<DecodedArithWord, CodecError> {
    let st = &states[*state as usize];
    let target = dec.target_pow2(st.cdf_bits);
    let idx = st.lookup_target(target);
    let cum_low = st.cdf[idx];
    let freq = st.freqs[idx] as u32;
    dec.consume_pow2(cum_low, freq, st.cdf_bits);

    match st.leaves[idx] {
        CodeLeaf::Eos => Ok(DecodedArithWord::Eos),
        CodeLeaf::Symbol(sym) => {
            let word = dict
                .word_bytes(sym)
                .ok_or(CodecError::InvalidSymbol(sym))?
                .to_vec();
            *state = st.leaf_next_state[idx];
            Ok(DecodedArithWord::Word(word))
        }
        CodeLeaf::Escape => {
            let is_unterminated = dec.decode_uniform_bits(1) != 0;
            let mut word = Vec::with_capacity(8);
            if is_unterminated {
                let len = (dec.decode_uniform_bits(5) as usize) + 1;
                if len > MAX_WORD_LEN {
                    return Err(CodecError::InvalidCodeword);
                }
                for _ in 0..len {
                    word.push(dec.decode_uniform_bits(8) as u8);
                }
            } else {
                for _ in 0..MAX_WORD_LEN {
                    let b = dec.decode_uniform_bits(8) as u8;
                    word.push(b);
                    if is_delim_byte(b) {
                        break;
                    }
                }
            }
            *state = dict
                .lookup(&word)
                .map(|id| st.next_state_for(id, single_sym_states))
                .unwrap_or(0);
            Ok(DecodedArithWord::Word(word))
        }
        CodeLeaf::Match => {
            let (length, distance) = decode_match_params(cfg, dec)?;
            Ok(DecodedArithWord::Match { length, distance })
        }
        CodeLeaf::Interval { .. } => Err(CodecError::InvalidCodeword),
    }
}

// ============================================================================
// Phase 1C: Per-Article Resettable Adaptive Overlay (`LocalAdaptiveOverlay`)
// ============================================================================

const LOCAL_OVERLAY_SLOTS: usize = 4096;
const LOCAL_OVERLAY_MASK: usize = LOCAL_OVERLAY_SLOTS - 1;

#[derive(Debug, Clone, Copy, Default)]
struct LocalOverlaySlot {
    pred: u8,
    hits: u8,
    misses: u8,
}

/// Per-document resettable adaptive overlay (16 KiB L1-resident direct-mapped cache).
///
/// Reset to zero at byte 0 of every `encode` / `decode` call (zero cross-document state,
/// preserving 100% O(1) random access). Activates only on surprising transitions
/// (`P_static(pred | state) < 0.25`) so common English transitions pay zero miss overhead.
pub(crate) struct LocalAdaptiveOverlay {
    slots: Vec<LocalOverlaySlot>,
    ctx: u32,
    seen: usize,
}

impl LocalAdaptiveOverlay {
    pub(crate) fn new() -> Self {
        Self {
            slots: vec![LocalOverlaySlot::default(); LOCAL_OVERLAY_SLOTS],
            ctx: 0,
            seen: 0,
        }
    }

    #[inline]
    fn slot_idx(&self) -> usize {
        ((self.ctx.wrapping_mul(0x9E37_79B1)) >> 20) as usize & LOCAL_OVERLAY_MASK
    }

    /// Returns `Some((pred_byte, p_hit_u8))` when the local overlay has a high-confidence,
    /// surprise-gated prediction for the current 4-byte context and Markov state.
    #[inline]
    pub(crate) fn active_prediction(&self, st: &ArithmeticState) -> Option<(u8, u32)> {
        if self.seen < 4 {
            return None;
        }
        let slot = self.slots[self.slot_idx()];
        if slot.hits < 4 || (slot.hits as u32) < (slot.misses as u32) * 3 {
            return None;
        }
        let dense = st.dense_encode.as_ref()?;
        let static_freq = dense[slot.pred as usize].freq as u32;
        if static_freq == 0 || static_freq * 16 >= st.total() {
            return None;
        }
        let num = (slot.hits as u32) * 256;
        let den = (slot.hits as u32) + (slot.misses as u32) + 4;
        let p_hit = (num / den).clamp(32, 224);
        Some((slot.pred, p_hit))
    }

    #[inline]
    pub(crate) fn observe_hit(&mut self, b: u8) {
        let idx = self.slot_idx();
        let slot = &mut self.slots[idx];
        slot.hits = slot.hits.saturating_add(2).min(60);
        self.ctx = (self.ctx << 8) | (b as u32);
        self.seen += 1;
    }

    #[inline]
    pub(crate) fn observe_byte(&mut self, b: u8, static_freq: u32, st_total: u32) {
        if self.seen >= 4 {
            let idx = self.slot_idx();
            let slot = &mut self.slots[idx];
            let is_surprising = static_freq * 16 < st_total;
            if slot.hits > 0 {
                if slot.pred == b {
                    slot.hits = slot.hits.saturating_add(2).min(60);
                } else {
                    slot.misses = slot.misses.saturating_add(1).min(60);
                    if slot.misses >= slot.hits && is_surprising {
                        slot.pred = b;
                        slot.hits = 1;
                        slot.misses = 1;
                    }
                }
            } else if is_surprising {
                slot.pred = b;
                slot.hits = 1;
                slot.misses = 1;
            }
        }
        self.ctx = (self.ctx << 8) | (b as u32);
        self.seen += 1;
    }

    #[inline]
    pub(crate) fn advance_match_bytes(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.ctx = (self.ctx << 8) | (b as u32);
            self.seen += 1;
        }
    }
}

#[inline]
pub(crate) fn encode_symbol_range_overlay<S: RangeByteSink>(
    states: &[ArithmeticState],
    single_sym_states: &[(u32, u32)],
    alphabet: AlphabetKind,
    state: &mut u32,
    sym: u32,
    enc: &mut RangeEncoder,
    sink: &mut S,
    overlay: &mut LocalAdaptiveOverlay,
) -> Result<f64, CodecError> {
    let st = &states[*state as usize];
    let st_total = st.total();
    let static_freq = st
        .dense_encode
        .as_ref()
        .and_then(|d| d.get(sym as usize))
        .map(|e| e.freq as u32)
        .unwrap_or(0);

    if let Some((pred, p_hit)) = overlay.active_prediction(st) {
        if sym == pred as u32 {
            enc.encode_pow2(0, p_hit, 8, sink)?;
            if let Some(ref dense) = st.dense_encode {
                *state = dense[pred as usize].next_state;
            }
            overlay.observe_hit(pred);
            return Ok(-log2_f64((p_hit as f64) / 256.0));
        } else {
            enc.encode_pow2(p_hit, 256 - p_hit, 8, sink)?;
            let miss_bits = -log2_f64(((256 - p_hit) as f64) / 256.0);
            let sym_bits =
                encode_symbol_range(states, single_sym_states, alphabet, state, sym, enc, sink)?;
            overlay.observe_byte(sym as u8, static_freq, st_total);
            return Ok(miss_bits + sym_bits);
        }
    }

    let sym_bits = encode_symbol_range(states, single_sym_states, alphabet, state, sym, enc, sink)?;
    overlay.observe_byte(sym as u8, static_freq, st_total);
    Ok(sym_bits)
}

#[inline]
pub(crate) fn encode_match_range_overlay<S: RangeByteSink>(
    states: &[ArithmeticState],
    state: u32,
    length: usize,
    distance: usize,
    cfg: &Lz77Config,
    enc: &mut RangeEncoder,
    sink: &mut S,
    overlay: &LocalAdaptiveOverlay,
) -> Result<f64, CodecError> {
    let st = &states[state as usize];
    let mut extra_bits = 0.0f64;
    if let Some((_, p_hit)) = overlay.active_prediction(st) {
        enc.encode_pow2(p_hit, 256 - p_hit, 8, sink)?;
        extra_bits = -log2_f64(((256 - p_hit) as f64) / 256.0);
    }
    let mbits = encode_match_range(states, state, length, distance, cfg, enc, sink)?;
    Ok(extra_bits + mbits)
}

#[inline]
pub(crate) fn encode_eos_range_overlay<S: RangeByteSink>(
    states: &[ArithmeticState],
    state: u32,
    enc: &mut RangeEncoder,
    sink: &mut S,
    overlay: &LocalAdaptiveOverlay,
) -> Result<(), CodecError> {
    let st = &states[state as usize];
    if let Some((_, p_hit)) = overlay.active_prediction(st) {
        enc.encode_pow2(p_hit, 256 - p_hit, 8, sink)?;
    }
    let (eos_low, eos_freq) = st.eos.ok_or(CodecError::FramingMismatch)?;
    enc.encode_pow2(eos_low as u32, eos_freq as u32, st.cdf_bits, sink)
}

#[inline]
pub(crate) fn decode_token_range_overlay(
    states: &[ArithmeticState],
    single_sym_states: &[(u32, u32)],
    alphabet: AlphabetKind,
    cfg: &Lz77Config,
    state: &mut u32,
    dec: &mut RangeDecoder<'_>,
    overlay: &mut LocalAdaptiveOverlay,
) -> Result<DecodedArithSym, CodecError> {
    let st_idx = *state as usize;
    let st = &states[st_idx];
    if let Some((pred, p_hit)) = overlay.active_prediction(st) {
        let t = dec.target_pow2(8);
        if t < p_hit {
            dec.consume_pow2(0, p_hit, 8);
            if let Some(ref dense) = st.dense_encode {
                *state = dense[pred as usize].next_state;
            }
            overlay.observe_hit(pred);
            return Ok(DecodedArithSym::Symbol(pred as u32));
        } else {
            dec.consume_pow2(p_hit, 256 - p_hit, 8);
        }
    }

    let st_total = st.total();
    let tok = decode_token_range(states, single_sym_states, alphabet, cfg, state, dec)?;
    if let DecodedArithSym::Symbol(sym) = tok {
        let static_freq = states[st_idx]
            .dense_encode
            .as_ref()
            .and_then(|d| d.get(sym as usize))
            .map(|e| e.freq as u32)
            .unwrap_or(0);
        overlay.observe_byte(sym as u8, static_freq, st_total);
    }
    Ok(tok)
}
