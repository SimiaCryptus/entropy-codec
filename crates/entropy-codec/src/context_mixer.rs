//! `#![no_std]` bit-level heterogeneous logistic context mixer + Secondary Symbol Estimation (SSE)
//! + longest-match predictor (inspired by PAQ / `cmix` / `fx2-cmix`).
//!
//! Combines 7 orthogonal bit-level probability estimators in fixed-point log-odds space
//! (`stretch` / `squash` 12-bit lookup tables — zero floating-point calls in the inner loop):
//! 1. Order-0 / Order-1 exact bit-context `(b[-1], c0)`
//! 2. Order-2 hashed context `(b[-2], b[-1], c0)`
//! 3. Order-3 hashed context `(b[-3..=-1], c0)`
//! 4. Order-4 hashed context `(b[-4..=-1], c0)`
//! 5. Order-6 hashed context `(b[-6..=-1], c0)`
//! 6. Rolling alphanumeric word-hash context `(prev_word_hash, cur_word_hash, c0)`
//! 7. Longest-match predictor (64 KiB sliding window hash-chain match length + predicted bit)
//!
//! Followed by a 1-stage Secondary Symbol Estimation (SSE / APM) calibration table and coded
//! via our 32-bit byte-renormalizing `RangeEncoder` / `RangeDecoder`.

use crate::analysis::log2_f64;
use crate::arith::{RangeDecoder, RangeEncoder};
use crate::error::CodecError;
use alloc::vec;
use alloc::vec::Vec;

const PROB_BITS: u8 = 12;
const PROB_SCALE: i32 = 1 << PROB_BITS; // 4096
const NUM_MODELS: usize = 7;

/// Configuration for [`ContextMixerCodec`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ContextMixerConfig {
    /// Log2 size of each hashed context table (`14..=20`, default `18` = 256K entries = 512 KiB/table).
    pub table_bits: u8,
    /// Log2 sliding-window size for the longest-match predictor (`12..=18`, default `16` = 64 KiB).
    pub match_window_bits: u8,
}

impl Default for ContextMixerConfig {
    fn default() -> Self {
        Self {
            table_bits: 18,
            match_window_bits: 16,
        }
    }
}

impl ContextMixerConfig {
    /// Fast / low-memory preset (~1.2 MiB total RAM, ideal for WASM & small blocks).
    pub fn compact() -> Self {
        Self {
            table_bits: 16,
            match_window_bits: 15,
        }
    }

    pub fn validate(&self) -> Result<(), CodecError> {
        if self.table_bits < 12 || self.table_bits > 21 {
            return Err(CodecError::InvalidConfig(
                "context_mixer table_bits must be in 12..=21",
            ));
        }
        if self.match_window_bits < 10 || self.match_window_bits > 20 {
            return Err(CodecError::InvalidConfig(
                "context_mixer match_window_bits must be in 10..=20",
            ));
        }
        Ok(())
    }
}

/// Precomputed fixed-point `stretch` (logit) and `squash` (sigmoid) tables.
struct LogitTables {
    stretch: Vec<i16>, // [0..4096] -> [-2048..+2048] (scale 256 per nat)
    squash: Vec<u16>,  // [0..4096] indexed by (z + 2048) -> [1..4095]
}

impl LogitTables {
    fn new() -> Self {
        let mut stretch = vec![0i16; 4096];
        let ln2 = core::f64::consts::LN_2;
        for p in 1..4096usize {
            let pf = (p as f64) / 4096.0;
            // ln(p / (1 - p)) = (log2(p) - log2(1 - p)) * ln(2)
            let logit = (log2_f64(pf) - log2_f64(1.0 - pf)) * ln2;
            let scaled = (logit * 256.0) as i32;
            stretch[p] = scaled.clamp(-2047, 2047) as i16;
        }
        stretch[0] = -2047;

        // Build `squash` by inverting `stretch` (exact monotonic lookup, zero exp() needed in no_std!)
        let mut squash = vec![2048u16; 4096];
        for zi in 0..4096usize {
            let target = (zi as i32) - 2048;
            // Binary search `stretch[1..4096]` for `target`
            let mut lo = 1usize;
            let mut hi = 4095usize;
            while lo < hi {
                let mid = (lo + hi) >> 1;
                if (stretch[mid] as i32) < target {
                    lo = mid + 1;
                } else {
                    hi = mid;
                }
            }
            squash[zi] = (lo as u16).clamp(1, 4095);
        }

        Self { stretch, squash }
    }

    #[inline]
    fn stretch(&self, p: u16) -> i32 {
        self.stretch[(p as usize).min(4095)] as i32
    }

    #[inline]
    fn squash(&self, z: i32) -> u16 {
        let idx = (z + 2048).clamp(0, 4095) as usize;
        self.squash[idx]
    }
}

/// Adaptive bit-probability cell with an 8-bit context checksum tag to prevent hash-collision poisoning.
#[derive(Clone, Copy)]
struct BitModel {
    /// Probability `p` in `1..=4095` stored in `u16` (scaled by 16 → `0..65535`).
    p16: u16,
    count: u8,
    tag: u8,
}

impl Default for BitModel {
    #[inline]
    fn default() -> Self {
        Self {
            p16: 32768,
            count: 0,
            tag: 0,
        }
    }
}

impl BitModel {
    #[inline]
    fn prob12_tagged(&self, expected_tag: u8) -> Option<u16> {
        if self.count == 0 || self.tag != expected_tag {
            return None;
        }
        Some((self.p16 >> 4).clamp(1, 4095))
    }

    #[inline]
    fn prob12_exact(&self) -> Option<u16> {
        if self.count == 0 {
            return None;
        }
        Some((self.p16 >> 4).clamp(1, 4095))
    }

    #[inline]
    fn update_tagged(&mut self, bit: u8, expected_tag: u8) {
        if self.tag != expected_tag {
            self.tag = expected_tag;
            self.p16 = 32768;
            self.count = 0;
        }
        self.update_exact(bit);
    }

    #[inline]
    fn update_exact(&mut self, bit: u8) {
        let target = if bit != 0 { 65535i32 } else { 0i32 };
        let cur = self.p16 as i32;
        let shift = match self.count {
            0 => 1,
            1..=2 => 2,
            3..=7 => 3,
            8..=20 => 4,
            21..=50 => 5,
            _ => 6,
        };
        let next = cur + ((target - cur) >> shift);
        self.p16 = next.clamp(16, 65519) as u16;
        self.count = self.count.saturating_add(1);
    }
}

/// Longest-match bit predictor over a rolling ring buffer.
struct MatchModel {
    buf: Vec<u8>,
    buf_mask: usize,
    head: Vec<u32>,
    pos: usize,
    match_pos: usize,
    match_len: usize,
    has_match: bool,
}

impl MatchModel {
    fn new(win_bits: u8) -> Self {
        let win_size = 1usize << win_bits;
        Self {
            buf: vec![0u8; win_size],
            buf_mask: win_size - 1,
            head: vec![u32::MAX; 1 << 16],
            pos: 0,
            match_pos: 0,
            match_len: 0,
            has_match: false,
        }
    }

    /// Predicts P(bit=1) in `1..=4095` for the next bit given partial-byte prefix `c0` (`1..=255`).
    #[inline]
    fn predict(&self, c0: u32) -> u16 {
        if !self.has_match || self.match_len == 0 {
            return 2048;
        }
        let expected_byte = self.buf[self.match_pos & self.buf_mask];
        // Check if partial prefix `c0` still matches the top bits of `expected_byte`
        let bits_done = 31 - c0.leading_zeros();
        let shift = 8 - bits_done;
        let cur_prefix = c0 & ((1u32 << bits_done) - 1);
        if ((expected_byte as u32) >> shift) != cur_prefix {
            return 2048;
        }
        let pred_bit = ((expected_byte as u32) >> (shift - 1)) & 1;
        // Confidence grows with match length
        let conf = match self.match_len {
            1 => 2600,
            2 => 3100,
            3 => 3500,
            4..=7 => 3800,
            8..=15 => 3980,
            _ => 4060,
        };
        if pred_bit != 0 {
            conf
        } else {
            (PROB_SCALE as u16) - conf
        }
    }

    #[inline]
    fn observe_byte(&mut self, b: u8) {
        if self.has_match {
            if self.buf[self.match_pos & self.buf_mask] == b {
                self.match_pos += 1;
                self.match_len = self.match_len.saturating_add(1).min(255);
            } else {
                self.has_match = false;
                self.match_len = 0;
            }
        }
        self.buf[self.pos & self.buf_mask] = b;
        self.pos += 1;

        if self.pos >= 4 {
            let b3 = self.buf[(self.pos - 4) & self.buf_mask] as u32;
            let b2 = self.buf[(self.pos - 3) & self.buf_mask] as u32;
            let b1 = self.buf[(self.pos - 2) & self.buf_mask] as u32;
            let b0 = b as u32;
            let h4 = ((b3 << 24) | (b2 << 16) | (b1 << 8) | b0).wrapping_mul(0x9E37_79B1);
            let slot = (h4 >> 16) as usize;
            let prev = self.head[slot];
            self.head[slot] = self.pos as u32;

            if !self.has_match && prev != u32::MAX {
                let cand = prev as usize;
                if self.pos > cand && (self.pos - cand) <= self.buf_mask {
                    // Verify 4-byte match
                    if self.buf[(cand - 1) & self.buf_mask] == b
                        && self.buf[(cand - 2) & self.buf_mask] == (b1 as u8)
                        && self.buf[(cand - 3) & self.buf_mask] == (b2 as u8)
                        && self.buf[(cand - 4) & self.buf_mask] == (b3 as u8)
                    {
                        self.has_match = true;
                        self.match_pos = cand;
                        self.match_len = 4;
                    }
                }
            }
        }
    }
}

/// Per-stream runtime state for [`ContextMixerCodec`].
struct MixerState {
    o1: Vec<BitModel>, // 256 * 256 = 65,536
    o2: Vec<BitModel>,
    o3: Vec<BitModel>,
    o4: Vec<BitModel>,
    o6: Vec<BitModel>,
    word: Vec<BitModel>,
    table_mask: usize,
    match_model: MatchModel,
    /// Context-conditioned logistic mixer weights (32 contexts x 7 models, fixed-point scale 256).
    weights: [[i32; NUM_MODELS]; 32],
    /// Secondary Symbol Estimation (SSE / APM): 16 byte-class contexts x 33 quantized logit bins.
    sse: [[u16; 33]; 16],
    /// Recent byte history (`hist[0]` = `b[-1]`, `hist[1]` = `b[-2]`, ...).
    hist: [u8; 8],
    cur_word_hash: u32,
    prev_word_hash: u32,
}

impl MixerState {
    fn new(cfg: ContextMixerConfig) -> Self {
        let tsize = 1usize << cfg.table_bits;
        let mut weights = [[0i32; NUM_MODELS]; 32];
        // Initial log-odds weights (scale 256)
        weights.fill([64, 96, 128, 160, 180, 112, 220]);
        let mut sse = [[2048u16; 33]; 16];
        let lut = LogitTables::new();
        for ctx in 0..16 {
            for bin in 0..33 {
                let z = (bin as i32 - 16) * 128;
                sse[ctx][bin] = lut.squash(z);
            }
        }
        Self {
            o1: vec![BitModel::default(); 65_536],
            o2: vec![BitModel::default(); tsize],
            o3: vec![BitModel::default(); tsize],
            o4: vec![BitModel::default(); tsize],
            o6: vec![BitModel::default(); tsize],
            word: vec![BitModel::default(); tsize],
            table_mask: tsize - 1,
            match_model: MatchModel::new(cfg.match_window_bits),
            weights,
            sse,
            hist: [0u8; 8],
            cur_word_hash: 0x811c_9dc5,
            prev_word_hash: 0x811c_9dc5,
        }
    }

    #[inline]
    fn hash_ctx(h: u64, c0: u32, mask: usize) -> (usize, u8) {
        let x = h.wrapping_mul(0x9E37_79B9_7F4A_7C15)
            ^ ((c0 as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9));
        let mixed = x ^ (x >> 27);
        ((mixed as usize) & mask, (mixed >> 56) as u8)
    }

    #[inline]
    fn indices(&self, c0: u32) -> (usize, [(usize, u8); 5]) {
        let b0 = self.hist[0] as u64;
        let b1 = self.hist[1] as u64;
        let b2 = self.hist[2] as u64;
        let b3 = self.hist[3] as u64;
        let b4 = self.hist[4] as u64;
        let b5 = self.hist[5] as u64;

        let i1 = ((b0 as usize) << 8) | (c0 as usize & 0xFF);
        let h2 = b0 | (b1 << 8);
        let h3 = h2 | (b2 << 16);
        let h4 = h3 | (b3 << 24);
        let h6 = h4 | (b4 << 32) | (b5 << 40);
        let hw = (self.cur_word_hash as u64) | ((self.prev_word_hash as u64) << 32);

        (
            i1,
            [
                Self::hash_ctx(h2, c0, self.table_mask),
                Self::hash_ctx(h3, c0, self.table_mask),
                Self::hash_ctx(h4, c0, self.table_mask),
                Self::hash_ctx(h6, c0, self.table_mask),
                Self::hash_ctx(hw, c0, self.table_mask),
            ],
        )
    }

    #[inline]
    fn predict_and_prep(
        &self,
        c0: u32,
        lut: &LogitTables,
    ) -> (
        u16,
        u16,
        usize,
        usize,
        i32,
        usize,
        [(usize, u8); 5],
        [i32; NUM_MODELS],
    ) {
        let (i1, hidx) = self.indices(c0);
        let xs = [
            self.o1[i1]
                .prob12_exact()
                .map(|p| lut.stretch(p))
                .unwrap_or(0),
            self.o2[hidx[0].0]
                .prob12_tagged(hidx[0].1)
                .map(|p| lut.stretch(p))
                .unwrap_or(0),
            self.o3[hidx[1].0]
                .prob12_tagged(hidx[1].1)
                .map(|p| lut.stretch(p))
                .unwrap_or(0),
            self.o4[hidx[2].0]
                .prob12_tagged(hidx[2].1)
                .map(|p| lut.stretch(p))
                .unwrap_or(0),
            self.o6[hidx[3].0]
                .prob12_tagged(hidx[3].1)
                .map(|p| lut.stretch(p))
                .unwrap_or(0),
            self.word[hidx[4].0]
                .prob12_tagged(hidx[4].1)
                .map(|p| lut.stretch(p))
                .unwrap_or(0),
            lut.stretch(self.match_model.predict(c0)),
        ];

        let m_ctx = (((self.hist[0] >> 4) as usize) << 1)
            | (if self.match_model.has_match { 1 } else { 0 });
        let w = &self.weights[m_ctx];
        let mut dot: i64 = 0;
        for m in 0..NUM_MODELS {
            dot += (w[m] as i64) * (xs[m] as i64);
        }
        let z = (dot >> 8).clamp(-2047, 2047) as i32;
        let p_mix = lut.squash(z);

        // Secondary Symbol Estimation (SSE) with linear interpolation between 33 bins
        let sse_ctx = (self.hist[0] >> 4) as usize;
        let z_shifted = (z + 2048).clamp(0, 4095);
        let bin = (z_shifted >> 7) as usize; // 0..=31
        let frac = (z_shifted & 127) as u32;
        let p0 = self.sse[sse_ctx][bin] as u32;
        let p1 = self.sse[sse_ctx][bin + 1] as u32;
        let p_sse = ((p0 * (128 - frac) + p1 * frac) >> 7) as u16;
        let p_final = (((p_sse as u32) * 3 + (p_mix as u32)) >> 2).clamp(1, 4095) as u16;

        (p_final, p_mix, m_ctx, bin, z_shifted, i1, hidx, xs)
    }

    #[inline]
    fn update_bit(
        &mut self,
        bit: u8,
        p_mix: u16,
        m_ctx: usize,
        bin: usize,
        z_shifted: i32,
        i1: usize,
        hidx: [(usize, u8); 5],
        xs: [i32; NUM_MODELS],
    ) {
        self.o1[i1].update_exact(bit);
        self.o2[hidx[0].0].update_tagged(bit, hidx[0].1);
        self.o3[hidx[1].0].update_tagged(bit, hidx[1].1);
        self.o4[hidx[2].0].update_tagged(bit, hidx[2].1);
        self.o6[hidx[3].0].update_tagged(bit, hidx[3].1);
        self.word[hidx[4].0].update_tagged(bit, hidx[4].1);

        // Online logistic mixer weight update: w_m += lr * (bit - p_mix) * x_m
        let err = ((bit as i32) << PROB_BITS) - (p_mix as i32); // in [-4095, +4095]
        let w = &mut self.weights[m_ctx];
        for m in 0..NUM_MODELS {
            let delta = ((err as i64) * (xs[m] as i64)) >> 15;
            w[m] = (w[m] + delta as i32).clamp(-2048, 4096);
        }

        // SSE calibration table update
        let sse_ctx = (self.hist[0] >> 4) as usize;
        let target = if bit != 0 { 4095i32 } else { 1i32 };
        let b_upd = if (z_shifted & 127) >= 64 {
            bin + 1
        } else {
            bin
        };
        let cur = self.sse[sse_ctx][b_upd] as i32;
        self.sse[sse_ctx][b_upd] = (cur + ((target - cur) >> 5)).clamp(1, 4095) as u16;
    }

    #[inline]
    fn finish_byte(&mut self, b: u8) {
        self.match_model.observe_byte(b);
        for i in (1..8).rev() {
            self.hist[i] = self.hist[i - 1];
        }
        self.hist[0] = b;

        if b.is_ascii_alphanumeric() {
            let lb = b.to_ascii_lowercase() as u32;
            self.cur_word_hash = (self.cur_word_hash ^ lb).wrapping_mul(0x0100_0193);
        } else if self.cur_word_hash != 0x811c_9dc5 {
            self.prev_word_hash = self.cur_word_hash;
            self.cur_word_hash = 0x811c_9dc5;
        }
    }
}

/// Zero-dependency `#![no_std]` heterogeneous logistic context mixer + SSE codec.
///
/// Self-delimiting (`u32` uncompressed length prefix) with **0 bytes** of external model storage.
#[derive(Debug, Clone, Copy)]
pub struct ContextMixerCodec {
    config: ContextMixerConfig,
}

impl ContextMixerCodec {
    pub fn new(config: ContextMixerConfig) -> Result<Self, CodecError> {
        config.validate()?;
        Ok(Self { config })
    }

    pub fn config(&self) -> ContextMixerConfig {
        self.config
    }

    /// Compresses `input` into a self-delimiting byte vector (`u32` length header + range bitstream).
    pub fn encode_bytes(&self, input: &[u8]) -> Result<Vec<u8>, CodecError> {
        let len_u32 = u32::try_from(input.len())
            .map_err(|_| CodecError::InvalidConfig("input exceeds u32::MAX"))?;
        let mut out = Vec::with_capacity(input.len() / 2 + 16);
        out.extend_from_slice(&len_u32.to_le_bytes());
        if input.is_empty() {
            return Ok(out);
        }

        let lut = LogitTables::new();
        let mut st = MixerState::new(self.config);
        let mut enc = RangeEncoder::new();

        for &byte in input {
            let mut c0: u32 = 1;
            for bit_pos in (0..8).rev() {
                let bit = (byte >> bit_pos) & 1;
                let (p, p_mix, m_ctx, bin, z_shifted, i1, hidx, xs) = st.predict_and_prep(c0, &lut);
                let p_u32 = p as u32;
                if bit != 0 {
                    enc.encode_pow2(0, p_u32, PROB_BITS, &mut out)?;
                } else {
                    enc.encode_pow2(p_u32, (PROB_SCALE as u32) - p_u32, PROB_BITS, &mut out)?;
                }
                st.update_bit(bit, p_mix, m_ctx, bin, z_shifted, i1, hidx, xs);
                c0 = (c0 << 1) | (bit as u32);
            }
            st.finish_byte(byte);
        }
        enc.finish(&mut out)?;
        Ok(out)
    }

    /// Decompresses a self-delimiting buffer produced by [`Self::encode_bytes`].
    pub fn decode_bytes(&self, encoded: &[u8]) -> Result<Vec<u8>, CodecError> {
        if encoded.len() < 4 {
            return Err(CodecError::UnexpectedEof);
        }
        let expected_len =
            u32::from_le_bytes([encoded[0], encoded[1], encoded[2], encoded[3]]) as usize;
        if expected_len == 0 {
            return Ok(Vec::new());
        }
        let payload = &encoded[4..];
        let lut = LogitTables::new();
        let mut st = MixerState::new(self.config);
        let mut dec = RangeDecoder::new(payload);
        let mut out = Vec::with_capacity(expected_len);

        for _ in 0..expected_len {
            let mut c0: u32 = 1;
            for _ in 0..8 {
                let (p, p_mix, m_ctx, bin, z_shifted, i1, hidx, xs) = st.predict_and_prep(c0, &lut);
                let p_u32 = p as u32;
                let t = dec.target_pow2(PROB_BITS);
                let bit = if t < p_u32 {
                    dec.consume_pow2(0, p_u32, PROB_BITS);
                    1u8
                } else {
                    dec.consume_pow2(p_u32, (PROB_SCALE as u32) - p_u32, PROB_BITS);
                    0u8
                };
                st.update_bit(bit, p_mix, m_ctx, bin, z_shifted, i1, hidx, xs);
                c0 = (c0 << 1) | (bit as u32);
            }
            let byte = (c0 & 0xFF) as u8;
            out.push(byte);
            st.finish_byte(byte);
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn context_mixer_roundtrip_edge_cases() {
        let codec = ContextMixerCodec::new(ContextMixerConfig::compact()).unwrap();
        for case in [
            b"".as_slice(),
            b"a".as_slice(),
            b"hello world".as_slice(),
            &(0u8..=255).collect::<Vec<u8>>(),
        ] {
            let enc = codec.encode_bytes(case).unwrap();
            let dec = codec.decode_bytes(&enc).unwrap();
            assert_eq!(dec, case);
        }
    }

    #[test]
    fn context_mixer_compresses_repetitive_prose_strongly() {
        let codec = ContextMixerCodec::new(ContextMixerConfig::compact()).unwrap();
        let para = b"The United States is a country primarily located in North America. \
                     [[Category:United States]] {{cite web|title=United States|url=https://en.wikipedia.org}} \
                     In 1776, the United States declared independence. ";
        let mut corpus = Vec::new();
        for _ in 0..80 {
            corpus.extend_from_slice(para);
        }
        let enc = codec.encode_bytes(&corpus).unwrap();
        let dec = codec.decode_bytes(&enc).unwrap();
        assert_eq!(dec, corpus);
        // Should compress well below 1.0 bpc on repetitive English text
        assert!(
            enc.len() * 8 < corpus.len(),
            "expected < 1.0 bpc, got {} B for {} B",
            enc.len(),
            corpus.len()
        );
    }
}
