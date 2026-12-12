//! Thermodynamic Predictive Model Mixing for Arithmetic & Range Codecs.
//!
//! Composes $K \ge 2$ compatible [`CompiledCodec`] instances that share the same input
//! tokenizer / [`AlphabetKind`] and use arithmetic or range coding (`CodeStrategy::Arithmetic`
//! or `CodeStrategy::Range`) into a single online Boltzmann/Gibbs mixture model.
//!
//! At each symbol step $t$:
//! - Each constituent codec $k$ maintains its own Markov state $s_k^{(t)}$ in lockstep and
//!   an exponentially discounted cumulative surprisal ("energy") in nats:
//!   $$E_k(t) = \sum_{\tau < t} \gamma^{t - 1 - \tau} \big(-\ln P_k(x_\tau \mid s_k^{(\tau)})\big)$$
//! - The thermodynamic (Boltzmann/Gibbs) mixture weight at temperature $T = 1/\beta > 0$ is:
//!   $$w_k(t) = \frac{\exp(-\beta E_k(t))}{\sum_{j=0}^{K-1} \exp(-\beta E_j(t))}$$
//! - The mixed predictive distribution is the convex combination:
//!   $$P_{\text{mix}}(x \mid t) = \sum_{k=0}^{K-1} w_k(t)\, P_k(x \mid s_k^{(t)})$$
//!   quantized deterministically into a power-of-two CDF and coded through a single continuous
//!   [`RangeEncoder`]/[`RangeDecoder`] or [`BitArithEncoder`]/[`BitArithDecoder`].
//!
//! Because $E_k(t)$ and $s_k^{(t)}$ depend strictly on already-encoded/decoded symbols and all
//! math is pure `#![no_std]` deterministic software arithmetic, encoder and decoder stay in
//! exact bit-for-bit synchronization with **zero** switching or framing overhead.
//!
//! At unit temperature ($T = 1.0$) with no decay ($\gamma = 1.0$), this reduces to exact
//! Bayesian model averaging with worst-case regret $\le \log_2 K$ bits relative to the best
//! constituent codec. With local energy decay ($\gamma < 1.0$, default `0.96`), the ensemble
//! adapts smoothly across regime changes (e.g., prose $\leftrightarrow$ markup/code).

use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

use crate::alphabet::{
    bits_needed, is_delim_byte, is_prefix_free_word, raw_word_bit_len, AlphabetKind, WordSlices,
    MAX_WORD_LEN,
};
use crate::analysis::log2_f64;
use crate::arith::{
    choose_cdf_bits, ArithmeticState, BitArithDecoder, BitArithEncoder, RangeDecoder, RangeEncoder,
    DEFAULT_CDF_BITS, MAX_CDF_BITS, MIN_CDF_BITS,
};
use crate::bits::BitWriter;
use crate::code::CodeStrategy;
use crate::codec::{CodecBackend, CompiledCodec, Framing};
use crate::error::CodecError;
use crate::format::crc32;

/// Magic header for serialized thermodynamic mixture codec bundles (`.ecmc`).
pub const ECMC_MAGIC: &[u8; 4] = b"ECMC";
/// Current `.ecmc` binary format version.
pub const ECMC_VERSION: u8 = 1;
/// Default thermodynamic temperature $T = 1.0$ (exact Bayesian/Boltzmann equilibrium).
pub const DEFAULT_TEMPERATURE: f64 = 1.0;
/// Default per-symbol energy decay $\gamma = 0.96$ (local thermodynamic regime tracking).
pub const DEFAULT_DECAY: f64 = 0.96;

/// Entropy coder engine used for the mixed predictive distribution.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum MixtureCoder {
    /// Uses `Arithmetic` if all constituent codecs use `CodeStrategy::Arithmetic`, otherwise `Range`.
    #[default]
    Auto,
    /// Byte-renormalizing carry-propagating range coder (fast).
    Range,
    /// Bit-renormalizing arithmetic coder (minimal flush overhead).
    Arithmetic,
}

/// Configuration for [`ThermoMixedCodec`].
#[derive(Debug, Clone, PartialEq)]
pub struct ThermoMixConfig {
    /// Framing mode (`LengthDeclared` or `EosDelimited`).
    pub framing: Framing,
    /// Entropy coder engine (`Auto`, `Range`, or `Arithmetic`).
    pub coder: MixtureCoder,
    /// Thermodynamic temperature $T > 0$ (inverse temperature $\beta = 1 / T$).
    /// - `T = 1.0`: exact Bayesian/Boltzmann weighting.
    /// - `T < 1.0`: sharper winner-take-all weighting.
    /// - `T > 1.0`: smoother, more uniform blending.
    pub temperature: f64,
    /// Per-symbol energy decay factor $\gamma \in (0, 1]$.
    /// - `1.0`: stationary global Bayesian mixture.
    /// - `< 1.0` (e.g. `0.96`): local exponential forgetting for non-stationary streams.
    pub decay: f64,
    /// Quantized CDF precision in bits (`10..=15`, default `14`).
    pub cdf_bits: u8,
}

impl Default for ThermoMixConfig {
    fn default() -> Self {
        Self {
            framing: Framing::LengthDeclared,
            coder: MixtureCoder::Auto,
            temperature: DEFAULT_TEMPERATURE,
            decay: DEFAULT_DECAY,
            cdf_bits: DEFAULT_CDF_BITS,
        }
    }
}

impl ThermoMixConfig {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn with_framing(mut self, framing: Framing) -> Self {
        self.framing = framing;
        self
    }

    pub fn with_coder(mut self, coder: MixtureCoder) -> Self {
        self.coder = coder;
        self
    }

    pub fn with_temperature(mut self, temperature: f64) -> Self {
        self.temperature = temperature;
        self
    }

    pub fn with_decay(mut self, decay: f64) -> Self {
        self.decay = decay;
        self
    }

    pub fn with_cdf_bits(mut self, cdf_bits: u8) -> Self {
        self.cdf_bits = cdf_bits;
        self
    }
}

/// Efficiency and weight-evolution summary produced by [`ThermoMixedCodec::trace_bytes`] and siblings.
#[derive(Debug, Clone, PartialEq)]
pub struct ThermoMixTrace {
    /// Number of symbols/words encoded.
    pub total_symbols: usize,
    /// Actual encoded output size in bytes.
    pub encoded_bytes: usize,
    /// Cumulative mixed surprisal in bits ($\sum_t -\log_2 P_{\text{mix}}(x_t)$).
    pub mixed_bits: f64,
    /// Baseline bit cost of encoding the entire input with each single constituent codec alone (`len == K`).
    pub single_codec_bits: Vec<f64>,
    /// Mean Boltzmann mixture weight of each constituent codec across all symbols (`len == K`, sums to `1.0`).
    pub mean_weights: Vec<f64>,
    /// Final Boltzmann mixture weights at end of stream (`len == K`, sums to `1.0`).
    pub final_weights: Vec<f64>,
    /// Mean Shannon entropy of the weight vector $H(w(t)) = -\sum_k w_k(t) \log_2 w_k(t)$ in bits.
    pub mean_weight_entropy: f64,
    /// Temperature $T$ used for the trace.
    pub temperature: f64,
    /// Decay factor $\gamma$ used for the trace.
    pub decay: f64,
}

/// Resolved concrete coder engine.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ResolvedCoder {
    Range,
    Arithmetic,
}

/// Composite codec that thermodynamically mixes $K \ge 2$ compatible arithmetic/range [`CompiledCodec`]s.
#[derive(Debug, Clone)]
pub struct ThermoMixedCodec {
    codecs: Vec<CompiledCodec>,
    config: ThermoMixConfig,
    alphabet: AlphabetKind,
    coder: ResolvedCoder,
}

// ---------------------------------------------------------------------------
// Deterministic pure no_std f64 math
// ---------------------------------------------------------------------------

/// Pure `no_std` deterministic `exp(x)` for `f64` (full IEEE-754 double precision).
#[inline]
pub(crate) fn exp_f64(x: f64) -> f64 {
    if x <= -708.0 {
        return 0.0;
    }
    if x >= 709.0 {
        return f64::from_bits(0x7FE0_0000_0000_0000);
    }
    const LN2: f64 = core::f64::consts::LN_2;
    const INV_LN2: f64 = core::f64::consts::LOG2_E;
    let kf = x * INV_LN2;
    let k = if kf >= 0.0 {
        (kf + 0.5) as i64
    } else {
        (kf - 0.5) as i64
    };
    let r = x - (k as f64) * LN2;
    // Degree-11 Taylor polynomial on |r| <= ln(2)/2 ≈ 0.3466 (error < 1e-16)
    let p = 1.0
        + r * (1.0
            + r * (0.5
                + r * (1.0 / 6.0
                    + r * (1.0 / 24.0
                        + r * (1.0 / 120.0
                            + r * (1.0 / 720.0
                                + r * (1.0 / 5_040.0
                                    + r * (1.0 / 40_320.0
                                        + r * (1.0 / 362_880.0
                                            + r * (1.0 / 3_628_800.0
                                                + r * (1.0 / 39_916_800.0)))))))))));
    let exp_bits = ((k + 1023).clamp(1, 2046) as u64) << 52;
    p * f64::from_bits(exp_bits)
}

#[inline]
fn compute_boltzmann_weights(energies: &[f64], beta: f64, weights: &mut [f64]) {
    let mut min_e = f64::INFINITY;
    for &e in energies {
        if e < min_e {
            min_e = e;
        }
    }
    let mut sum = 0.0f64;
    for (i, &e) in energies.iter().enumerate() {
        let u = exp_f64(-beta * (e - min_e));
        weights[i] = u;
        sum += u;
    }
    if sum > 0.0 {
        let inv = 1.0 / sum;
        for w in weights.iter_mut() {
            *w *= inv;
        }
    } else {
        let uniform = 1.0 / (weights.len() as f64);
        for w in weights.iter_mut() {
            *w = uniform;
        }
    }
}

#[inline]
fn normalize_energies(energies: &mut [f64]) {
    let mut min_e = f64::INFINITY;
    for &e in energies.iter() {
        if e < min_e {
            min_e = e;
        }
    }
    if min_e.is_finite() && min_e != 0.0 {
        for e in energies.iter_mut() {
            *e -= min_e;
        }
    }
}

#[inline]
fn weight_entropy_bits(weights: &[f64]) -> f64 {
    let mut h = 0.0f64;
    for &w in weights {
        if w > 1e-15 {
            h -= w * log2_f64(w);
        }
    }
    h
}

/// O(n) single-pass cumulative-floor (Bresenham) quantization into `1 << cdf_bits`.
/// Guarantees every `freqs[i] >= 1` and `cdf[n] == 1 << cdf_bits` with ±1 accuracy.
#[inline]
fn quantize_bresenham_into(raw: &[u64], cdf_bits: u8, freqs: &mut [u16], cdf: &mut [u32]) {
    let n = raw.len();
    let total = 1u32 << cdf_bits;
    debug_assert!(n > 0 && (n as u32) <= total);
    let avail = (total - n as u32) as u128;

    let mut raw_sum: u128 = 0;
    for &r in raw {
        raw_sum += r.max(1) as u128;
    }

    let mut cum_raw: u128 = 0;
    let mut prev_scaled: u32 = 0;
    let mut cum_freq: u32 = 0;
    cdf[0] = 0;
    for i in 0..n {
        cum_raw += raw[i].max(1) as u128;
        let next_scaled = ((cum_raw * avail) / raw_sum) as u32;
        let f = 1 + (next_scaled - prev_scaled);
        prev_scaled = next_scaled;
        freqs[i] = f as u16;
        cum_freq += f;
        cdf[i + 1] = cum_freq;
    }
    debug_assert_eq!(cum_freq, total);
}

#[inline]
fn lookup_cdf_bin(cdf: &[u32], n: usize, target: u32) -> usize {
    // Binary search for largest idx in 0..n with cdf[idx] <= target
    let mut lo = 0usize;
    let mut hi = n;
    while lo + 1 < hi {
        let mid = (lo + hi) >> 1;
        if cdf[mid] <= target {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    lo
}

// ---------------------------------------------------------------------------
// Unified internal encoder / decoder traits for Range & Arithmetic
// ---------------------------------------------------------------------------

trait ThermoSymEncoder {
    fn encode_pow2(&mut self, cum_low: u32, freq: u32, cdf_bits: u8) -> Result<(), CodecError>;
    fn encode_uniform_bits(&mut self, val: u32, nbits: u8) -> Result<(), CodecError>;
}

trait ThermoSymDecoder {
    fn target_pow2(&self, cdf_bits: u8) -> u32;
    fn consume_pow2(&mut self, cum_low: u32, freq: u32, cdf_bits: u8);
    fn decode_uniform_bits(&mut self, nbits: u8) -> u32;
}

struct RangeEncAdapter<'a> {
    enc: &'a mut RangeEncoder,
    out: &'a mut Vec<u8>,
}

impl ThermoSymEncoder for RangeEncAdapter<'_> {
    #[inline]
    fn encode_pow2(&mut self, cum_low: u32, freq: u32, cdf_bits: u8) -> Result<(), CodecError> {
        self.enc.encode_pow2(cum_low, freq, cdf_bits, self.out)
    }

    #[inline]
    fn encode_uniform_bits(&mut self, val: u32, nbits: u8) -> Result<(), CodecError> {
        self.enc.encode_uniform_bits(val, nbits, self.out)
    }
}

struct ArithEncAdapter<'a> {
    enc: &'a mut BitArithEncoder,
    out: &'a mut BitWriter,
}

impl ThermoSymEncoder for ArithEncAdapter<'_> {
    #[inline]
    fn encode_pow2(&mut self, cum_low: u32, freq: u32, cdf_bits: u8) -> Result<(), CodecError> {
        self.enc.encode_pow2(cum_low, freq, cdf_bits, self.out)
    }

    #[inline]
    fn encode_uniform_bits(&mut self, val: u32, nbits: u8) -> Result<(), CodecError> {
        self.enc.encode_uniform_bits(val, nbits, self.out)
    }
}

impl ThermoSymDecoder for RangeDecoder<'_> {
    #[inline]
    fn target_pow2(&self, cdf_bits: u8) -> u32 {
        self.target_pow2(cdf_bits)
    }

    #[inline]
    fn consume_pow2(&mut self, cum_low: u32, freq: u32, cdf_bits: u8) {
        self.consume_pow2(cum_low, freq, cdf_bits);
    }

    #[inline]
    fn decode_uniform_bits(&mut self, nbits: u8) -> u32 {
        self.decode_uniform_bits(nbits)
    }
}

impl ThermoSymDecoder for BitArithDecoder<'_> {
    #[inline]
    fn target_pow2(&self, cdf_bits: u8) -> u32 {
        self.target_pow2(cdf_bits)
    }

    #[inline]
    fn consume_pow2(&mut self, cum_low: u32, freq: u32, cdf_bits: u8) {
        self.consume_pow2(cum_low, freq, cdf_bits);
    }

    #[inline]
    fn decode_uniform_bits(&mut self, nbits: u8) -> u32 {
        self.decode_uniform_bits(nbits)
    }
}

// ---------------------------------------------------------------------------
// Compatibility helpers
// ---------------------------------------------------------------------------

fn alphabets_compatible(a: AlphabetKind, b: AlphabetKind) -> bool {
    match (a, b) {
        (AlphabetKind::Bytes, AlphabetKind::Bytes) => true,
        (AlphabetKind::Utf8, AlphabetKind::Utf8) => true,
        (AlphabetKind::Tokens { vocab_size: va }, AlphabetKind::Tokens { vocab_size: vb }) => {
            va == vb
        }
        (AlphabetKind::Words { .. }, AlphabetKind::Words { .. }) => true,
        _ => false,
    }
}

#[inline]
fn raw_symbol_bits(alphabet: AlphabetKind) -> u8 {
    match alphabet {
        AlphabetKind::Bytes => 8,
        AlphabetKind::Utf8 => 21,
        AlphabetKind::Tokens { vocab_size } | AlphabetKind::Words { vocab_size } => {
            bits_needed(vocab_size as u64)
        }
    }
}

#[inline]
fn codec_arith_states(codec: &CompiledCodec) -> &[ArithmeticState] {
    match &codec.backend {
        CodecBackend::Arithmetic(states) => states,
        _ => unreachable!("ThermoMixedCodec validates Arithmetic/Range backends on construction"),
    }
}

/// Probability assigned by `st` to a specific symbol `sym` (used for sparse Utf8/Tokens mixing).
fn state_symbol_prob(st: &ArithmeticState, sym: u32, alphabet: AlphabetKind) -> f64 {
    let total = st.total() as f64;
    if let Ok(idx) = st.sparse_encode.binary_search_by_key(&sym, |&(s, _)| s) {
        return (st.sparse_encode[idx].1.freq as f64) / total;
    }
    if !st.intervals.is_empty() {
        if let Some(iv) = st.find_interval(sym) {
            let p_iv = (iv.freq as f64) / total;
            return p_iv * exp_f64(-(iv.offset_bits as f64) * core::f64::consts::LN_2);
        }
    }
    if let Some((_, esc_freq)) = st.escape {
        let raw_bits = raw_symbol_bits(alphabet) as f64;
        return ((esc_freq as f64) / total) * exp_f64(-raw_bits * core::f64::consts::LN_2);
    }
    0.0
}

// ---------------------------------------------------------------------------
// Mixers for Bytes, Sparse (Utf8/Tokens), and Words
// ---------------------------------------------------------------------------

/// Builds the mixed quantized CDF for `AlphabetKind::Bytes` (256 bins, or 257 with EOS).
#[inline]
fn mix_bytes_cdf(
    codecs: &[CompiledCodec],
    states: &[u32],
    weights: &[f64],
    include_eos: bool,
    cdf_bits: u8,
    freqs: &mut [u16; 257],
    cdf: &mut [u32; 258],
) {
    const SCALE_F: f64 = (1u64 << 32) as f64;
    let k = codecs.len();
    let mut scales = [0u64; 16];
    let mut scales_vec: Vec<u64> = Vec::new();
    let scales_slice: &mut [u64] = if k <= 16 {
        &mut scales[..k]
    } else {
        scales_vec.resize(k, 0);
        &mut scales_vec[..k]
    };

    for ci in 0..k {
        let st = &codec_arith_states(&codecs[ci])[states[ci] as usize];
        let s = (weights[ci] * SCALE_F) / (st.total() as f64);
        scales_slice[ci] = if s > 0.0 { s as u64 } else { 0 };
    }

    let n = if include_eos { 257 } else { 256 };
    let mut raw = [0u64; 257];
    for ci in 0..k {
        let sc = scales_slice[ci];
        if sc == 0 {
            continue;
        }
        let st = &codec_arith_states(&codecs[ci])[states[ci] as usize];
        if let Some(ref dense) = st.dense_encode {
            for b in 0..256 {
                raw[b] += (dense[b].freq as u64) * sc;
            }
        }
        if include_eos {
            let eos_f = st.eos.map(|(_, f)| f as u64).unwrap_or(1);
            raw[256] += eos_f * sc;
        }
    }
    quantize_bresenham_into(&raw[..n], cdf_bits, &mut freqs[..n], &mut cdf[..=n]);
}

/// Reusable scratch buffer for sparse (`Utf8` / `Tokens`) mixed CDFs.
struct SparseMixScratch {
    syms: Vec<u32>,
    raw: Vec<u64>,
    freqs: Vec<u16>,
    cdf: Vec<u32>,
    has_escape: bool,
    has_eos: bool,
    eff_cdf_bits: u8,
}

impl SparseMixScratch {
    fn new() -> Self {
        Self {
            syms: Vec::with_capacity(256),
            raw: Vec::with_capacity(258),
            freqs: Vec::with_capacity(258),
            cdf: Vec::with_capacity(259),
            has_escape: false,
            has_eos: false,
            eff_cdf_bits: DEFAULT_CDF_BITS,
        }
    }

    fn build(
        &mut self,
        codecs: &[CompiledCodec],
        states: &[u32],
        weights: &[f64],
        alphabet: AlphabetKind,
        include_eos: bool,
        requested_cdf_bits: u8,
    ) -> Result<(), CodecError> {
        self.syms.clear();
        for (ci, codec) in codecs.iter().enumerate() {
            let st = &codec_arith_states(codec)[states[ci] as usize];
            for &(s, _) in &st.sparse_encode {
                self.syms.push(s);
            }
        }
        self.syms.sort_unstable();
        self.syms.dedup();

        let needs_escape = match alphabet {
            AlphabetKind::Utf8 => true,
            AlphabetKind::Tokens { vocab_size } => self.syms.len() < (vocab_size as usize),
            _ => true,
        };
        let n_explicit = self.syms.len();
        let num_leaves = n_explicit + (needs_escape as usize) + (include_eos as usize);
        let eff_cdf_bits = choose_cdf_bits(num_leaves, requested_cdf_bits)?;

        self.has_escape = needs_escape;
        self.has_eos = include_eos;
        self.eff_cdf_bits = eff_cdf_bits;

        self.raw.clear();
        self.raw.resize(num_leaves, 0);

        const PROB_SCALE: f64 = 1e12;
        let k = codecs.len();

        // Track how much probability mass each codec assigns to explicit symbols in `self.syms`
        let mut used_mass = vec![0.0f64; k];
        let mut eos_mass = vec![0.0f64; k];
        for ci in 0..k {
            let st = &codec_arith_states(&codecs[ci])[states[ci] as usize];
            if let Some((_, ef)) = st.eos {
                eos_mass[ci] = (ef as f64) / (st.total() as f64);
            } else {
                eos_mass[ci] = 1.0 / (st.total() as f64);
            }
        }

        for (si, &sym) in self.syms.iter().enumerate() {
            let mut p_mix = 0.0f64;
            for ci in 0..k {
                let st = &codec_arith_states(&codecs[ci])[states[ci] as usize];
                let p = state_symbol_prob(st, sym, alphabet);
                used_mass[ci] += p;
                p_mix += weights[ci] * p;
            }
            self.raw[si] = ((p_mix * PROB_SCALE) as u64).max(1);
        }

        let mut cursor = n_explicit;
        if needs_escape {
            let mut p_esc = 0.0f64;
            for ci in 0..k {
                let rem = (1.0 - used_mass[ci] - if include_eos { eos_mass[ci] } else { 0.0 })
                    .max(1.0 / (1u64 << eff_cdf_bits) as f64);
                p_esc += weights[ci] * rem;
            }
            self.raw[cursor] = ((p_esc * PROB_SCALE) as u64).max(1);
            cursor += 1;
        }
        if include_eos {
            let mut p_eos = 0.0f64;
            for ci in 0..k {
                p_eos += weights[ci] * eos_mass[ci];
            }
            self.raw[cursor] = ((p_eos * PROB_SCALE) as u64).max(1);
        }

        self.freqs.resize(num_leaves, 0);
        self.cdf.resize(num_leaves + 1, 0);
        quantize_bresenham_into(&self.raw, eff_cdf_bits, &mut self.freqs, &mut self.cdf);
        Ok(())
    }

    #[inline]
    fn escape_idx(&self) -> Option<usize> {
        if self.has_escape {
            Some(self.syms.len())
        } else {
            None
        }
    }

    #[inline]
    fn eos_idx(&self) -> Option<usize> {
        if self.has_eos {
            Some(self.syms.len() + (self.has_escape as usize))
        } else {
            None
        }
    }
}

/// Reusable scratch buffer for `AlphabetKind::Words` mixed CDFs.
struct WordMixScratch<'a> {
    words: Vec<&'a [u8]>,
    raw: Vec<u64>,
    freqs: Vec<u16>,
    cdf: Vec<u32>,
    has_eos: bool,
    eff_cdf_bits: u8,
}

impl<'a> WordMixScratch<'a> {
    fn new() -> Self {
        Self {
            words: Vec::with_capacity(256),
            raw: Vec::with_capacity(258),
            freqs: Vec::with_capacity(258),
            cdf: Vec::with_capacity(259),
            has_eos: false,
            eff_cdf_bits: DEFAULT_CDF_BITS,
        }
    }

    fn build(
        &mut self,
        codecs: &'a [CompiledCodec],
        states: &[u32],
        weights: &[f64],
        include_eos: bool,
        requested_cdf_bits: u8,
    ) -> Result<(), CodecError> {
        self.words.clear();
        for (ci, codec) in codecs.iter().enumerate() {
            let st = &codec_arith_states(codec)[states[ci] as usize];
            let dict = codec
                .word_dict
                .as_ref()
                .ok_or(CodecError::InvalidFormat("missing word dictionary"))?;
            for &(sym, _) in &st.sparse_encode {
                if let Some(w) = dict.word_bytes(sym) {
                    self.words.push(w);
                }
            }
        }
        self.words.sort_unstable();
        self.words.dedup();

        let n_explicit = self.words.len();
        // Always include Escape leaf for OOV words + optional EOS
        let num_leaves = n_explicit + 1 + (include_eos as usize);
        let eff_cdf_bits = choose_cdf_bits(num_leaves, requested_cdf_bits)?;

        self.has_eos = include_eos;
        self.eff_cdf_bits = eff_cdf_bits;

        self.raw.clear();
        self.raw.resize(num_leaves, 0);

        const PROB_SCALE: f64 = 1e12;
        let k = codecs.len();
        let mut used_mass = vec![0.0f64; k];
        let mut eos_mass = vec![0.0f64; k];
        for ci in 0..k {
            let st = &codec_arith_states(&codecs[ci])[states[ci] as usize];
            eos_mass[ci] = st
                .eos
                .map(|(_, f)| (f as f64) / (st.total() as f64))
                .unwrap_or(1.0 / (st.total() as f64));
        }

        for (wi, &word) in self.words.iter().enumerate() {
            let mut p_mix = 0.0f64;
            for ci in 0..k {
                let st = &codec_arith_states(&codecs[ci])[states[ci] as usize];
                let dict = codecs[ci].word_dict.as_ref().unwrap();
                let total = st.total() as f64;
                let p = if let Some(sym) = dict.lookup(word) {
                    if let Ok(idx) = st.sparse_encode.binary_search_by_key(&sym, |&(s, _)| s) {
                        (st.sparse_encode[idx].1.freq as f64) / total
                    } else if let Some((_, esc_f)) = st.escape {
                        ((esc_f as f64) / total)
                            * exp_f64(-(raw_word_bit_len(word) as f64) * core::f64::consts::LN_2)
                    } else {
                        0.0
                    }
                } else if let Some((_, esc_f)) = st.escape {
                    ((esc_f as f64) / total)
                        * exp_f64(-(raw_word_bit_len(word) as f64) * core::f64::consts::LN_2)
                } else {
                    0.0
                };
                used_mass[ci] += p;
                p_mix += weights[ci] * p;
            }
            self.raw[wi] = ((p_mix * PROB_SCALE) as u64).max(1);
        }

        let mut p_esc = 0.0f64;
        for ci in 0..k {
            let rem = (1.0 - used_mass[ci] - if include_eos { eos_mass[ci] } else { 0.0 })
                .max(1.0 / (1u64 << eff_cdf_bits) as f64);
            p_esc += weights[ci] * rem;
        }
        self.raw[n_explicit] = ((p_esc * PROB_SCALE) as u64).max(1);

        if include_eos {
            let mut p_eos = 0.0f64;
            for ci in 0..k {
                p_eos += weights[ci] * eos_mass[ci];
            }
            self.raw[n_explicit + 1] = ((p_eos * PROB_SCALE) as u64).max(1);
        }

        self.freqs.resize(num_leaves, 0);
        self.cdf.resize(num_leaves + 1, 0);
        quantize_bresenham_into(&self.raw, eff_cdf_bits, &mut self.freqs, &mut self.cdf);
        Ok(())
    }

    #[inline]
    fn escape_idx(&self) -> usize {
        self.words.len()
    }

    #[inline]
    fn eos_idx(&self) -> Option<usize> {
        if self.has_eos {
            Some(self.words.len() + 1)
        } else {
            None
        }
    }
}

// ---------------------------------------------------------------------------
// ThermoMixedCodec Implementation
// ---------------------------------------------------------------------------

impl ThermoMixedCodec {
    /// Creates a new thermodynamic mixture codec from $K \ge 2$ compatible arithmetic/range codecs.
    ///
    /// All constituent codecs must:
    /// - Share a compatible input [`AlphabetKind`] (`Bytes`, `Utf8`, `Tokens` with equal
    ///   `vocab_size`, or `Words`).
    /// - Use `CodeStrategy::Arithmetic` or `CodeStrategy::Range` (without LZ77).
    pub fn new(codecs: Vec<CompiledCodec>, config: ThermoMixConfig) -> Result<Self, CodecError> {
        if codecs.len() < 2 {
            return Err(CodecError::InvalidConfig(
                "ThermoMixedCodec requires at least 2 codecs",
            ));
        }
        if codecs.len() > 255 {
            return Err(CodecError::InvalidConfig(
                "ThermoMixedCodec supports at most 255 codecs",
            ));
        }
        if !config.temperature.is_finite() || config.temperature <= 0.0 {
            return Err(CodecError::InvalidConfig(
                "temperature must be finite and > 0.0",
            ));
        }
        if !config.decay.is_finite() || config.decay <= 0.0 || config.decay > 1.0 {
            return Err(CodecError::InvalidConfig(
                "decay must be finite and in (0.0, 1.0]",
            ));
        }
        if !(MIN_CDF_BITS..=MAX_CDF_BITS).contains(&config.cdf_bits) {
            return Err(CodecError::InvalidConfig("cdf_bits must be in 10..=15"));
        }

        let alphabet = codecs[0].alphabet;
        for c in &codecs {
            if c.lz77.is_some() {
                return Err(CodecError::InvalidConfig(
                    "thermodynamic mixing does not support LZ77-enabled codecs",
                ));
            }
            if !matches!(c.backend, CodecBackend::Arithmetic(_)) {
                return Err(CodecError::InvalidConfig(
                    "thermodynamic mixing requires arithmetic or range coding codecs",
                ));
            }
            if !alphabets_compatible(alphabet, c.alphabet) {
                return Err(CodecError::InvalidConfig(
                    "all mixed codecs must share the same input alphabet/tokenizer",
                ));
            }
        }

        let coder = match config.coder {
            MixtureCoder::Range => ResolvedCoder::Range,
            MixtureCoder::Arithmetic => ResolvedCoder::Arithmetic,
            MixtureCoder::Auto => {
                if codecs
                    .iter()
                    .all(|c| c.strategy == CodeStrategy::Arithmetic)
                {
                    ResolvedCoder::Arithmetic
                } else {
                    ResolvedCoder::Range
                }
            }
        };

        Ok(Self {
            codecs,
            config,
            alphabet,
            coder,
        })
    }

    #[inline]
    pub fn codecs(&self) -> &[CompiledCodec] {
        &self.codecs
    }

    #[inline]
    pub fn num_codecs(&self) -> usize {
        self.codecs.len()
    }

    #[inline]
    pub fn alphabet(&self) -> AlphabetKind {
        self.alphabet
    }

    #[inline]
    pub fn config(&self) -> &ThermoMixConfig {
        &self.config
    }

    /// Returns the resolved entropy coder strategy (`CodeStrategy::Range` or `CodeStrategy::Arithmetic`).
    #[inline]
    pub fn resolved_strategy(&self) -> CodeStrategy {
        match self.coder {
            ResolvedCoder::Range => CodeStrategy::Range,
            ResolvedCoder::Arithmetic => CodeStrategy::Arithmetic,
        }
    }

    /// Thermodynamic mixture codecs are not lexicographically sort-preserving because
    /// mixture weights adapt dynamically to prior symbols.
    #[inline]
    pub fn is_sort_preserving(&self) -> bool {
        false
    }

    // -------------------------------------------------------------------------
    // Serialization (.ecmc)
    // -------------------------------------------------------------------------

    /// Serializes this thermodynamic mixture codec bundle into `.ecmc` binary format with CRC-32.
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(64 + self.codecs.len() * 1024);
        out.extend_from_slice(ECMC_MAGIC);
        out.push(ECMC_VERSION);
        let eos_bit = if self.config.framing == Framing::EosDelimited {
            1u8
        } else {
            0u8
        };
        let coder_bits = match self.config.coder {
            MixtureCoder::Auto => 0u8,
            MixtureCoder::Range => 1u8,
            MixtureCoder::Arithmetic => 2u8,
        };
        out.push(eos_bit | (coder_bits << 1));
        out.push(self.config.cdf_bits);
        out.push(self.codecs.len() as u8);
        out.extend_from_slice(&self.config.temperature.to_le_bytes());
        out.extend_from_slice(&self.config.decay.to_le_bytes());

        for c in &self.codecs {
            let bytes = c.to_bytes();
            out.extend_from_slice(&(bytes.len() as u32).to_le_bytes());
            out.extend_from_slice(&bytes);
        }

        let checksum = crc32(&out);
        out.extend_from_slice(&checksum.to_le_bytes());
        out
    }

    /// Deserializes an `.ecmc` thermodynamic mixture codec bundle, verifying magic, version, and CRC-32.
    pub fn from_bytes(data: &[u8]) -> Result<Self, CodecError> {
        if data.len() < 28 {
            return Err(CodecError::InvalidFormat("truncated .ecmc header"));
        }
        if &data[0..4] != ECMC_MAGIC {
            return Err(CodecError::InvalidFormat("bad .ecmc magic"));
        }
        if data[4] != ECMC_VERSION {
            return Err(CodecError::InvalidFormat("unsupported .ecmc version"));
        }
        let payload = &data[..data.len() - 4];
        let expected_crc = u32::from_le_bytes([
            data[data.len() - 4],
            data[data.len() - 3],
            data[data.len() - 2],
            data[data.len() - 1],
        ]);
        if crc32(payload) != expected_crc {
            return Err(CodecError::InvalidFormat(".ecmc CRC-32 mismatch"));
        }

        let flags = data[5];
        let framing = if flags & 1 != 0 {
            Framing::EosDelimited
        } else {
            Framing::LengthDeclared
        };
        let coder = match (flags >> 1) & 0x03 {
            0 => MixtureCoder::Auto,
            1 => MixtureCoder::Range,
            2 => MixtureCoder::Arithmetic,
            _ => return Err(CodecError::InvalidFormat("invalid .ecmc coder flag")),
        };
        let cdf_bits = data[6];
        let num_codecs = data[7] as usize;
        if num_codecs < 2 {
            return Err(CodecError::InvalidFormat(
                ".ecmc must contain at least 2 codecs",
            ));
        }
        let temperature = f64::from_le_bytes([
            data[8], data[9], data[10], data[11], data[12], data[13], data[14], data[15],
        ]);
        let decay = f64::from_le_bytes([
            data[16], data[17], data[18], data[19], data[20], data[21], data[22], data[23],
        ]);

        let mut pos = 24usize;
        let mut codecs = Vec::with_capacity(num_codecs);
        for _ in 0..num_codecs {
            if pos + 4 > payload.len() {
                return Err(CodecError::InvalidFormat("truncated .ecmc codec length"));
            }
            let len = u32::from_le_bytes([
                payload[pos],
                payload[pos + 1],
                payload[pos + 2],
                payload[pos + 3],
            ]) as usize;
            pos += 4;
            if pos + len > payload.len() {
                return Err(CodecError::InvalidFormat("truncated .ecmc codec payload"));
            }
            let codec = CompiledCodec::from_bytes(&payload[pos..pos + len])?;
            pos += len;
            codecs.push(codec);
        }
        if pos != payload.len() {
            return Err(CodecError::InvalidFormat("trailing bytes in .ecmc payload"));
        }

        let config = ThermoMixConfig {
            framing,
            coder,
            temperature,
            decay,
            cdf_bits,
        };
        Self::new(codecs, config)
    }

    // -------------------------------------------------------------------------
    // Core Encoding / Decoding Loops (generic over Range & Arithmetic)
    // -------------------------------------------------------------------------

    fn encode_bytes_core<E: ThermoSymEncoder + ?Sized>(
        &self,
        input: &[u8],
        include_eos: bool,
        enc: &mut E,
    ) -> Result<(f64, Vec<f64>, Vec<f64>, Vec<f64>, f64), CodecError> {
        let k = self.codecs.len();
        let beta = 1.0 / self.config.temperature;
        let decay = self.config.decay;
        let cdf_bits = self.config.cdf_bits;
        let total_f64 = (1u32 << cdf_bits) as f64;

        let mut states = vec![0u32; k];
        let mut energies = vec![0.0f64; k];
        let mut weights = vec![1.0 / (k as f64); k];
        let mut weight_sums = vec![0.0f64; k];
        let mut single_bits = vec![0.0f64; k];
        let mut mixed_bits = 0.0f64;
        let mut weight_entropy_sum = 0.0f64;

        let mut freqs = [0u16; 257];
        let mut cdf = [0u32; 258];

        for &b in input {
            compute_boltzmann_weights(&energies, beta, &mut weights);
            for ci in 0..k {
                weight_sums[ci] += weights[ci];
            }
            weight_entropy_sum += weight_entropy_bits(&weights);

            mix_bytes_cdf(
                &self.codecs,
                &states,
                &weights,
                include_eos,
                cdf_bits,
                &mut freqs,
                &mut cdf,
            );

            let idx = b as usize;
            let f = freqs[idx] as u32;
            enc.encode_pow2(cdf[idx], f, cdf_bits)?;
            mixed_bits += -log2_f64((f as f64) / total_f64);

            // Update energies and advance Markov states in lockstep
            let sym = b as u32;
            for ci in 0..k {
                let st = &codec_arith_states(&self.codecs[ci])[states[ci] as usize];
                let (bits_c, next_st) = st.symbol_surprisal(
                    sym,
                    AlphabetKind::Bytes,
                    &self.codecs[ci].single_sym_states,
                )?;
                single_bits[ci] += bits_c;
                energies[ci] = decay * energies[ci] + bits_c * core::f64::consts::LN_2;
                states[ci] = next_st;
            }
            normalize_energies(&mut energies);
        }

        if include_eos {
            compute_boltzmann_weights(&energies, beta, &mut weights);
            mix_bytes_cdf(
                &self.codecs,
                &states,
                &weights,
                true,
                cdf_bits,
                &mut freqs,
                &mut cdf,
            );
            enc.encode_pow2(cdf[256], freqs[256] as u32, cdf_bits)?;
        } else {
            compute_boltzmann_weights(&energies, beta, &mut weights);
        }

        let n = input.len();
        let mean_weights = if n > 0 {
            weight_sums.iter().map(|&s| s / (n as f64)).collect()
        } else {
            vec![1.0 / (k as f64); k]
        };
        let mean_entropy = if n > 0 {
            weight_entropy_sum / (n as f64)
        } else {
            log2_f64(k as f64)
        };
        Ok((mixed_bits, single_bits, mean_weights, weights, mean_entropy))
    }

    fn decode_bytes_core<D: ThermoSymDecoder + ?Sized>(
        &self,
        expected_len: Option<usize>,
        include_eos: bool,
        dec: &mut D,
    ) -> Result<Vec<u8>, CodecError> {
        let k = self.codecs.len();
        let beta = 1.0 / self.config.temperature;
        let decay = self.config.decay;
        let cdf_bits = self.config.cdf_bits;
        let n_bins = if include_eos { 257 } else { 256 };

        let mut states = vec![0u32; k];
        let mut energies = vec![0.0f64; k];
        let mut weights = vec![1.0 / (k as f64); k];
        let mut freqs = [0u16; 257];
        let mut cdf = [0u32; 258];

        let mut out = Vec::with_capacity(expected_len.unwrap_or(64));

        loop {
            if let Some(target_len) = expected_len {
                if out.len() >= target_len {
                    break;
                }
            }
            compute_boltzmann_weights(&energies, beta, &mut weights);
            mix_bytes_cdf(
                &self.codecs,
                &states,
                &weights,
                include_eos,
                cdf_bits,
                &mut freqs,
                &mut cdf,
            );

            let target = dec.target_pow2(cdf_bits);
            let idx = lookup_cdf_bin(&cdf, n_bins, target);
            dec.consume_pow2(cdf[idx], freqs[idx] as u32, cdf_bits);

            if include_eos && idx == 256 {
                break;
            }
            let b = idx as u8;
            out.push(b);

            let sym = b as u32;
            for ci in 0..k {
                let st = &codec_arith_states(&self.codecs[ci])[states[ci] as usize];
                let (bits_c, next_st) = st.symbol_surprisal(
                    sym,
                    AlphabetKind::Bytes,
                    &self.codecs[ci].single_sym_states,
                )?;
                energies[ci] = decay * energies[ci] + bits_c * core::f64::consts::LN_2;
                states[ci] = next_st;
            }
            normalize_energies(&mut energies);
        }

        Ok(out)
    }

    fn encode_sparse_core<E: ThermoSymEncoder + ?Sized>(
        &self,
        syms: &[u32],
        include_eos: bool,
        enc: &mut E,
    ) -> Result<(f64, Vec<f64>, Vec<f64>, Vec<f64>, f64), CodecError> {
        let k = self.codecs.len();
        let beta = 1.0 / self.config.temperature;
        let decay = self.config.decay;
        let raw_bits = raw_symbol_bits(self.alphabet);

        let mut states = vec![0u32; k];
        let mut energies = vec![0.0f64; k];
        let mut weights = vec![1.0 / (k as f64); k];
        let mut weight_sums = vec![0.0f64; k];
        let mut single_bits = vec![0.0f64; k];
        let mut mixed_bits = 0.0f64;
        let mut weight_entropy_sum = 0.0f64;
        let mut scratch = SparseMixScratch::new();

        for &sym in syms {
            if sym > self.alphabet.max_symbol() {
                return Err(CodecError::InvalidSymbol(sym));
            }
            compute_boltzmann_weights(&energies, beta, &mut weights);
            for ci in 0..k {
                weight_sums[ci] += weights[ci];
            }
            weight_entropy_sum += weight_entropy_bits(&weights);

            scratch.build(
                &self.codecs,
                &states,
                &weights,
                self.alphabet,
                include_eos,
                self.config.cdf_bits,
            )?;
            let total_f64 = (1u32 << scratch.eff_cdf_bits) as f64;

            if let Ok(idx) = scratch.syms.binary_search(&sym) {
                let f = scratch.freqs[idx] as u32;
                enc.encode_pow2(scratch.cdf[idx], f, scratch.eff_cdf_bits)?;
                mixed_bits += -log2_f64((f as f64) / total_f64);
            } else if let Some(esc_idx) = scratch.escape_idx() {
                let f = scratch.freqs[esc_idx] as u32;
                enc.encode_pow2(scratch.cdf[esc_idx], f, scratch.eff_cdf_bits)?;
                enc.encode_uniform_bits(sym, raw_bits)?;
                mixed_bits += -log2_f64((f as f64) / total_f64) + (raw_bits as f64);
            } else {
                return Err(CodecError::InvalidSymbol(sym));
            }

            for ci in 0..k {
                let st = &codec_arith_states(&self.codecs[ci])[states[ci] as usize];
                let (bits_c, next_st) =
                    st.symbol_surprisal(sym, self.alphabet, &self.codecs[ci].single_sym_states)?;
                single_bits[ci] += bits_c;
                energies[ci] = decay * energies[ci] + bits_c * core::f64::consts::LN_2;
                states[ci] = next_st;
            }
            normalize_energies(&mut energies);
        }

        if include_eos {
            compute_boltzmann_weights(&energies, beta, &mut weights);
            scratch.build(
                &self.codecs,
                &states,
                &weights,
                self.alphabet,
                true,
                self.config.cdf_bits,
            )?;
            let eos_idx = scratch.eos_idx().ok_or(CodecError::FramingMismatch)?;
            enc.encode_pow2(
                scratch.cdf[eos_idx],
                scratch.freqs[eos_idx] as u32,
                scratch.eff_cdf_bits,
            )?;
        } else {
            compute_boltzmann_weights(&energies, beta, &mut weights);
        }

        let n = syms.len();
        let mean_weights = if n > 0 {
            weight_sums.iter().map(|&s| s / (n as f64)).collect()
        } else {
            vec![1.0 / (k as f64); k]
        };
        let mean_entropy = if n > 0 {
            weight_entropy_sum / (n as f64)
        } else {
            log2_f64(k as f64)
        };
        Ok((mixed_bits, single_bits, mean_weights, weights, mean_entropy))
    }

    fn decode_sparse_core<D: ThermoSymDecoder + ?Sized>(
        &self,
        expected_len: Option<usize>,
        include_eos: bool,
        dec: &mut D,
    ) -> Result<Vec<u32>, CodecError> {
        let k = self.codecs.len();
        let beta = 1.0 / self.config.temperature;
        let decay = self.config.decay;
        let raw_bits = raw_symbol_bits(self.alphabet);

        let mut states = vec![0u32; k];
        let mut energies = vec![0.0f64; k];
        let mut weights = vec![1.0 / (k as f64); k];
        let mut scratch = SparseMixScratch::new();
        let mut out = Vec::with_capacity(expected_len.unwrap_or(64));

        loop {
            if let Some(target_len) = expected_len {
                if out.len() >= target_len {
                    break;
                }
            }
            compute_boltzmann_weights(&energies, beta, &mut weights);
            scratch.build(
                &self.codecs,
                &states,
                &weights,
                self.alphabet,
                include_eos,
                self.config.cdf_bits,
            )?;

            let n_bins = scratch.freqs.len();
            let target = dec.target_pow2(scratch.eff_cdf_bits);
            let idx = lookup_cdf_bin(&scratch.cdf, n_bins, target);
            dec.consume_pow2(
                scratch.cdf[idx],
                scratch.freqs[idx] as u32,
                scratch.eff_cdf_bits,
            );

            if scratch.eos_idx() == Some(idx) {
                break;
            }
            let sym = if idx < scratch.syms.len() {
                scratch.syms[idx]
            } else if scratch.escape_idx() == Some(idx) {
                let s = dec.decode_uniform_bits(raw_bits);
                if s > self.alphabet.max_symbol() {
                    return Err(CodecError::InvalidCodeword);
                }
                s
            } else {
                return Err(CodecError::InvalidCodeword);
            };
            out.push(sym);

            for ci in 0..k {
                let st = &codec_arith_states(&self.codecs[ci])[states[ci] as usize];
                let (bits_c, next_st) =
                    st.symbol_surprisal(sym, self.alphabet, &self.codecs[ci].single_sym_states)?;
                energies[ci] = decay * energies[ci] + bits_c * core::f64::consts::LN_2;
                states[ci] = next_st;
            }
            normalize_energies(&mut energies);
        }

        Ok(out)
    }

    fn encode_words_core<E: ThermoSymEncoder + ?Sized>(
        &self,
        words: &[&[u8]],
        include_eos: bool,
        enc: &mut E,
    ) -> Result<(f64, Vec<f64>, Vec<f64>, Vec<f64>, f64), CodecError> {
        let k = self.codecs.len();
        let beta = 1.0 / self.config.temperature;
        let decay = self.config.decay;

        let mut states = vec![0u32; k];
        let mut energies = vec![0.0f64; k];
        let mut weights = vec![1.0 / (k as f64); k];
        let mut weight_sums = vec![0.0f64; k];
        let mut single_bits = vec![0.0f64; k];
        let mut mixed_bits = 0.0f64;
        let mut weight_entropy_sum = 0.0f64;
        let mut scratch = WordMixScratch::new();

        for &word in words {
            compute_boltzmann_weights(&energies, beta, &mut weights);
            for ci in 0..k {
                weight_sums[ci] += weights[ci];
            }
            weight_entropy_sum += weight_entropy_bits(&weights);

            scratch.build(
                &self.codecs,
                &states,
                &weights,
                include_eos,
                self.config.cdf_bits,
            )?;
            let total_f64 = (1u32 << scratch.eff_cdf_bits) as f64;

            if let Ok(idx) = scratch.words.binary_search(&word) {
                let f = scratch.freqs[idx] as u32;
                enc.encode_pow2(scratch.cdf[idx], f, scratch.eff_cdf_bits)?;
                mixed_bits += -log2_f64((f as f64) / total_f64);
            } else {
                let esc_idx = scratch.escape_idx();
                let f = scratch.freqs[esc_idx] as u32;
                enc.encode_pow2(scratch.cdf[esc_idx], f, scratch.eff_cdf_bits)?;
                if is_prefix_free_word(word) {
                    enc.encode_pow2(0, 1, 1)?;
                    for &b in word {
                        enc.encode_pow2(b as u32, 1, 8)?;
                    }
                } else {
                    enc.encode_pow2(1, 1, 1)?;
                    enc.encode_uniform_bits((word.len() - 1) as u32, 5)?;
                    for &b in word {
                        enc.encode_pow2(b as u32, 1, 8)?;
                    }
                }
                mixed_bits += -log2_f64((f as f64) / total_f64) + (raw_word_bit_len(word) as f64);
            }

            for ci in 0..k {
                let st = &codec_arith_states(&self.codecs[ci])[states[ci] as usize];
                let dict = self.codecs[ci]
                    .word_dict
                    .as_ref()
                    .ok_or(CodecError::InvalidFormat("missing word dictionary"))?;
                let (bits_c, next_st, _) =
                    st.word_surprisal(word, dict, &self.codecs[ci].single_sym_states)?;
                single_bits[ci] += bits_c;
                energies[ci] = decay * energies[ci] + bits_c * core::f64::consts::LN_2;
                states[ci] = next_st;
            }
            normalize_energies(&mut energies);
        }

        if include_eos {
            compute_boltzmann_weights(&energies, beta, &mut weights);
            scratch.build(&self.codecs, &states, &weights, true, self.config.cdf_bits)?;
            let eos_idx = scratch.eos_idx().ok_or(CodecError::FramingMismatch)?;
            enc.encode_pow2(
                scratch.cdf[eos_idx],
                scratch.freqs[eos_idx] as u32,
                scratch.eff_cdf_bits,
            )?;
        } else {
            compute_boltzmann_weights(&energies, beta, &mut weights);
        }

        let n = words.len();
        let mean_weights = if n > 0 {
            weight_sums.iter().map(|&s| s / (n as f64)).collect()
        } else {
            vec![1.0 / (k as f64); k]
        };
        let mean_entropy = if n > 0 {
            weight_entropy_sum / (n as f64)
        } else {
            log2_f64(k as f64)
        };
        Ok((mixed_bits, single_bits, mean_weights, weights, mean_entropy))
    }

    fn decode_words_core<D: ThermoSymDecoder + ?Sized>(
        &self,
        expected_words: Option<usize>,
        include_eos: bool,
        dec: &mut D,
    ) -> Result<Vec<u8>, CodecError> {
        let k = self.codecs.len();
        let beta = 1.0 / self.config.temperature;
        let decay = self.config.decay;

        let mut states = vec![0u32; k];
        let mut energies = vec![0.0f64; k];
        let mut weights = vec![1.0 / (k as f64); k];
        let mut scratch = WordMixScratch::new();
        let mut out = Vec::new();
        let mut word_count = 0usize;
        let mut escaped_word = Vec::with_capacity(32);

        loop {
            if let Some(target_words) = expected_words {
                if word_count >= target_words {
                    break;
                }
            }
            compute_boltzmann_weights(&energies, beta, &mut weights);
            scratch.build(
                &self.codecs,
                &states,
                &weights,
                include_eos,
                self.config.cdf_bits,
            )?;

            let n_bins = scratch.freqs.len();
            let target = dec.target_pow2(scratch.eff_cdf_bits);
            let idx = lookup_cdf_bin(&scratch.cdf, n_bins, target);
            dec.consume_pow2(
                scratch.cdf[idx],
                scratch.freqs[idx] as u32,
                scratch.eff_cdf_bits,
            );

            if scratch.eos_idx() == Some(idx) {
                break;
            }

            let word_slice: &[u8] = if idx < scratch.words.len() {
                scratch.words[idx]
            } else if idx == scratch.escape_idx() {
                escaped_word.clear();
                let is_unterminated = dec.decode_uniform_bits(1) != 0;
                if is_unterminated {
                    let len = (dec.decode_uniform_bits(5) as usize) + 1;
                    if len > MAX_WORD_LEN {
                        return Err(CodecError::InvalidCodeword);
                    }
                    for _ in 0..len {
                        escaped_word.push(dec.decode_uniform_bits(8) as u8);
                    }
                } else {
                    for _ in 0..MAX_WORD_LEN {
                        let b = dec.decode_uniform_bits(8) as u8;
                        escaped_word.push(b);
                        if is_delim_byte(b) {
                            break;
                        }
                    }
                }
                &escaped_word
            } else {
                return Err(CodecError::InvalidCodeword);
            };

            out.extend_from_slice(word_slice);
            word_count += 1;

            for ci in 0..k {
                let st = &codec_arith_states(&self.codecs[ci])[states[ci] as usize];
                let dict = self.codecs[ci]
                    .word_dict
                    .as_ref()
                    .ok_or(CodecError::InvalidFormat("missing word dictionary"))?;
                let (bits_c, next_st, _) =
                    st.word_surprisal(word_slice, dict, &self.codecs[ci].single_sym_states)?;
                energies[ci] = decay * energies[ci] + bits_c * core::f64::consts::LN_2;
                states[ci] = next_st;
            }
            normalize_energies(&mut energies);
        }

        Ok(out)
    }

    // -------------------------------------------------------------------------
    // Dispatch helpers for Range vs Arithmetic
    // -------------------------------------------------------------------------

    fn run_encode<F>(
        &self,
        f: F,
    ) -> Result<(Vec<u8>, (f64, Vec<f64>, Vec<f64>, Vec<f64>, f64)), CodecError>
    where
        F: FnOnce(
            &mut dyn ThermoSymEncoder,
        ) -> Result<(f64, Vec<f64>, Vec<f64>, Vec<f64>, f64), CodecError>,
    {
        match self.coder {
            ResolvedCoder::Range => {
                let mut enc = RangeEncoder::new();
                let mut out = Vec::new();
                let stats = {
                    let mut adapter = RangeEncAdapter {
                        enc: &mut enc,
                        out: &mut out,
                    };
                    f(&mut adapter)?
                };
                enc.finish(&mut out)?;
                Ok((out, stats))
            }
            ResolvedCoder::Arithmetic => {
                let mut enc = BitArithEncoder::new();
                let mut bw = BitWriter::new();
                let stats = {
                    let mut adapter = ArithEncAdapter {
                        enc: &mut enc,
                        out: &mut bw,
                    };
                    f(&mut adapter)?
                };
                enc.finish(&mut bw)?;
                Ok((bw.finish(), stats))
            }
        }
    }

    fn run_decode<T, F>(&self, encoded: &[u8], f: F) -> Result<T, CodecError>
    where
        F: FnOnce(&mut dyn ThermoSymDecoder) -> Result<T, CodecError>,
    {
        match self.coder {
            ResolvedCoder::Range => {
                let mut dec = RangeDecoder::new(encoded);
                f(&mut dec)
            }
            ResolvedCoder::Arithmetic => {
                let mut dec = BitArithDecoder::new(encoded);
                f(&mut dec)
            }
        }
    }

    fn build_trace(
        &self,
        total_symbols: usize,
        encoded_bytes: usize,
        stats: (f64, Vec<f64>, Vec<f64>, Vec<f64>, f64),
    ) -> ThermoMixTrace {
        let (mixed_bits, single_codec_bits, mean_weights, final_weights, mean_weight_entropy) =
            stats;
        ThermoMixTrace {
            total_symbols,
            encoded_bytes,
            mixed_bits,
            single_codec_bits,
            mean_weights,
            final_weights,
            mean_weight_entropy,
            temperature: self.config.temperature,
            decay: self.config.decay,
        }
    }

    // -------------------------------------------------------------------------
    // Public API: Bytes
    // -------------------------------------------------------------------------

    /// Encodes a byte slice in length-declared mode (`AlphabetKind::Bytes`).
    pub fn encode_bytes(&self, input: &[u8]) -> Result<Vec<u8>, CodecError> {
        if self.alphabet != AlphabetKind::Bytes {
            return Err(CodecError::InvalidConfig("alphabet mismatch"));
        }
        let (out, _) = self.run_encode(|enc| self.encode_bytes_core(input, false, enc))?;
        Ok(out)
    }

    /// Decodes exactly `expected_len` bytes encoded by [`Self::encode_bytes`].
    pub fn decode_bytes_exact(
        &self,
        encoded: &[u8],
        expected_len: usize,
    ) -> Result<Vec<u8>, CodecError> {
        if self.alphabet != AlphabetKind::Bytes {
            return Err(CodecError::InvalidConfig("alphabet mismatch"));
        }
        if expected_len == 0 {
            return Ok(Vec::new());
        }
        self.run_decode(encoded, |dec| {
            self.decode_bytes_core(Some(expected_len), false, dec)
        })
    }

    /// Encodes a byte slice in EOS-delimited mode (`AlphabetKind::Bytes`).
    pub fn encode_bytes_eos(&self, input: &[u8]) -> Result<Vec<u8>, CodecError> {
        if self.alphabet != AlphabetKind::Bytes {
            return Err(CodecError::InvalidConfig("alphabet mismatch"));
        }
        let (out, _) = self.run_encode(|enc| self.encode_bytes_core(input, true, enc))?;
        Ok(out)
    }

    /// Decodes an EOS-delimited byte stream encoded by [`Self::encode_bytes_eos`].
    pub fn decode_bytes_eos(&self, encoded: &[u8]) -> Result<Vec<u8>, CodecError> {
        if self.alphabet != AlphabetKind::Bytes {
            return Err(CodecError::InvalidConfig("alphabet mismatch"));
        }
        self.run_decode(encoded, |dec| self.decode_bytes_core(None, true, dec))
    }

    /// Encodes and returns thermodynamic mixing metrics for a byte slice.
    pub fn trace_bytes(&self, input: &[u8]) -> Result<ThermoMixTrace, CodecError> {
        if self.alphabet != AlphabetKind::Bytes {
            return Err(CodecError::InvalidConfig("alphabet mismatch"));
        }
        let include_eos = self.config.framing == Framing::EosDelimited;
        let (out, stats) =
            self.run_encode(|enc| self.encode_bytes_core(input, include_eos, enc))?;
        Ok(self.build_trace(input.len(), out.len(), stats))
    }

    // -------------------------------------------------------------------------
    // Public API: UTF-8 Strings
    // -------------------------------------------------------------------------

    /// Encodes a UTF-8 string in length-declared mode (`AlphabetKind::Utf8`).
    pub fn encode_str(&self, input: &str) -> Result<Vec<u8>, CodecError> {
        if self.alphabet != AlphabetKind::Utf8 {
            return Err(CodecError::InvalidConfig("alphabet mismatch"));
        }
        let syms: Vec<u32> = input.chars().map(|c| c as u32).collect();
        let (out, _) = self.run_encode(|enc| self.encode_sparse_core(&syms, false, enc))?;
        Ok(out)
    }

    /// Decodes exactly `expected_chars` Unicode scalar values encoded by [`Self::encode_str`].
    pub fn decode_str_exact(
        &self,
        encoded: &[u8],
        expected_chars: usize,
    ) -> Result<String, CodecError> {
        if self.alphabet != AlphabetKind::Utf8 {
            return Err(CodecError::InvalidConfig("alphabet mismatch"));
        }
        let syms = self.run_decode(encoded, |dec| {
            self.decode_sparse_core(Some(expected_chars), false, dec)
        })?;
        let mut s = String::with_capacity(syms.len());
        for cp in syms {
            let ch = char::from_u32(cp).ok_or(CodecError::InvalidCodeword)?;
            s.push(ch);
        }
        Ok(s)
    }

    /// Encodes a UTF-8 string in EOS-delimited mode (`AlphabetKind::Utf8`).
    pub fn encode_str_eos(&self, input: &str) -> Result<Vec<u8>, CodecError> {
        if self.alphabet != AlphabetKind::Utf8 {
            return Err(CodecError::InvalidConfig("alphabet mismatch"));
        }
        let syms: Vec<u32> = input.chars().map(|c| c as u32).collect();
        let (out, _) = self.run_encode(|enc| self.encode_sparse_core(&syms, true, enc))?;
        Ok(out)
    }

    /// Decodes an EOS-delimited UTF-8 string encoded by [`Self::encode_str_eos`].
    pub fn decode_str_eos(&self, encoded: &[u8]) -> Result<String, CodecError> {
        if self.alphabet != AlphabetKind::Utf8 {
            return Err(CodecError::InvalidConfig("alphabet mismatch"));
        }
        let syms = self.run_decode(encoded, |dec| self.decode_sparse_core(None, true, dec))?;
        let mut s = String::with_capacity(syms.len());
        for cp in syms {
            let ch = char::from_u32(cp).ok_or(CodecError::InvalidCodeword)?;
            s.push(ch);
        }
        Ok(s)
    }

    /// Encodes and returns thermodynamic mixing metrics for a UTF-8 string.
    pub fn trace_str(&self, input: &str) -> Result<ThermoMixTrace, CodecError> {
        if self.alphabet != AlphabetKind::Utf8 {
            return Err(CodecError::InvalidConfig("alphabet mismatch"));
        }
        let syms: Vec<u32> = input.chars().map(|c| c as u32).collect();
        let include_eos = self.config.framing == Framing::EosDelimited;
        let (out, stats) =
            self.run_encode(|enc| self.encode_sparse_core(&syms, include_eos, enc))?;
        Ok(self.build_trace(syms.len(), out.len(), stats))
    }

    // -------------------------------------------------------------------------
    // Public API: Generic Symbols (Tokens / Utf8 / Bytes)
    // -------------------------------------------------------------------------

    /// Encodes a symbol slice in length-declared mode (`Bytes`, `Utf8`, or `Tokens`).
    pub fn encode_symbols(&self, syms: &[u32]) -> Result<Vec<u8>, CodecError> {
        if matches!(self.alphabet, AlphabetKind::Words { .. }) {
            return Err(CodecError::InvalidConfig("alphabet mismatch"));
        }
        if self.alphabet == AlphabetKind::Bytes {
            let mut bytes = Vec::with_capacity(syms.len());
            for &s in syms {
                if s > 255 {
                    return Err(CodecError::InvalidSymbol(s));
                }
                bytes.push(s as u8);
            }
            return self.encode_bytes(&bytes);
        }
        let (out, _) = self.run_encode(|enc| self.encode_sparse_core(syms, false, enc))?;
        Ok(out)
    }

    /// Decodes exactly `expected_len` symbols encoded by [`Self::encode_symbols`].
    pub fn decode_symbols_exact(
        &self,
        encoded: &[u8],
        expected_len: usize,
    ) -> Result<Vec<u32>, CodecError> {
        if matches!(self.alphabet, AlphabetKind::Words { .. }) {
            return Err(CodecError::InvalidConfig("alphabet mismatch"));
        }
        if self.alphabet == AlphabetKind::Bytes {
            let bytes = self.decode_bytes_exact(encoded, expected_len)?;
            return Ok(bytes.into_iter().map(|b| b as u32).collect());
        }
        self.run_decode(encoded, |dec| {
            self.decode_sparse_core(Some(expected_len), false, dec)
        })
    }

    /// Encodes a symbol slice in EOS-delimited mode.
    pub fn encode_symbols_eos(&self, syms: &[u32]) -> Result<Vec<u8>, CodecError> {
        if matches!(self.alphabet, AlphabetKind::Words { .. }) {
            return Err(CodecError::InvalidConfig("alphabet mismatch"));
        }
        if self.alphabet == AlphabetKind::Bytes {
            let mut bytes = Vec::with_capacity(syms.len());
            for &s in syms {
                if s > 255 {
                    return Err(CodecError::InvalidSymbol(s));
                }
                bytes.push(s as u8);
            }
            return self.encode_bytes_eos(&bytes);
        }
        let (out, _) = self.run_encode(|enc| self.encode_sparse_core(syms, true, enc))?;
        Ok(out)
    }

    /// Decodes an EOS-delimited symbol stream encoded by [`Self::encode_symbols_eos`].
    pub fn decode_symbols_eos(&self, encoded: &[u8]) -> Result<Vec<u32>, CodecError> {
        if matches!(self.alphabet, AlphabetKind::Words { .. }) {
            return Err(CodecError::InvalidConfig("alphabet mismatch"));
        }
        if self.alphabet == AlphabetKind::Bytes {
            let bytes = self.decode_bytes_eos(encoded)?;
            return Ok(bytes.into_iter().map(|b| b as u32).collect());
        }
        self.run_decode(encoded, |dec| self.decode_sparse_core(None, true, dec))
    }

    /// Encodes and returns thermodynamic mixing metrics for a symbol slice.
    pub fn trace_symbols(&self, syms: &[u32]) -> Result<ThermoMixTrace, CodecError> {
        if matches!(self.alphabet, AlphabetKind::Words { .. }) {
            return Err(CodecError::InvalidConfig("alphabet mismatch"));
        }
        if self.alphabet == AlphabetKind::Bytes {
            let mut bytes = Vec::with_capacity(syms.len());
            for &s in syms {
                if s > 255 {
                    return Err(CodecError::InvalidSymbol(s));
                }
                bytes.push(s as u8);
            }
            return self.trace_bytes(&bytes);
        }
        let include_eos = self.config.framing == Framing::EosDelimited;
        let (out, stats) =
            self.run_encode(|enc| self.encode_sparse_core(syms, include_eos, enc))?;
        Ok(self.build_trace(syms.len(), out.len(), stats))
    }

    // -------------------------------------------------------------------------
    // Public API: Prefix-Free Words
    // -------------------------------------------------------------------------

    /// Encodes a byte stream segmented into prefix-free words in length-declared mode.
    pub fn encode_words(&self, input: &[u8]) -> Result<Vec<u8>, CodecError> {
        if !matches!(self.alphabet, AlphabetKind::Words { .. }) {
            return Err(CodecError::InvalidConfig("alphabet mismatch"));
        }
        let words: Vec<&[u8]> = WordSlices::new(input).collect();
        let (out, _) = self.run_encode(|enc| self.encode_words_core(&words, false, enc))?;
        Ok(out)
    }

    /// Decodes exactly `expected_words` words encoded by [`Self::encode_words`].
    pub fn decode_words_exact(
        &self,
        encoded: &[u8],
        expected_words: usize,
    ) -> Result<Vec<u8>, CodecError> {
        if !matches!(self.alphabet, AlphabetKind::Words { .. }) {
            return Err(CodecError::InvalidConfig("alphabet mismatch"));
        }
        self.run_decode(encoded, |dec| {
            self.decode_words_core(Some(expected_words), false, dec)
        })
    }

    /// Encodes a byte stream segmented into prefix-free words in EOS-delimited mode.
    pub fn encode_words_eos(&self, input: &[u8]) -> Result<Vec<u8>, CodecError> {
        if !matches!(self.alphabet, AlphabetKind::Words { .. }) {
            return Err(CodecError::InvalidConfig("alphabet mismatch"));
        }
        let words: Vec<&[u8]> = WordSlices::new(input).collect();
        let (out, _) = self.run_encode(|enc| self.encode_words_core(&words, true, enc))?;
        Ok(out)
    }

    /// Decodes an EOS-delimited word stream encoded by [`Self::encode_words_eos`].
    pub fn decode_words_eos(&self, encoded: &[u8]) -> Result<Vec<u8>, CodecError> {
        if !matches!(self.alphabet, AlphabetKind::Words { .. }) {
            return Err(CodecError::InvalidConfig("alphabet mismatch"));
        }
        self.run_decode(encoded, |dec| self.decode_words_core(None, true, dec))
    }

    /// Encodes and returns thermodynamic mixing metrics for a word-segmented byte stream.
    pub fn trace_words(&self, input: &[u8]) -> Result<ThermoMixTrace, CodecError> {
        if !matches!(self.alphabet, AlphabetKind::Words { .. }) {
            return Err(CodecError::InvalidConfig("alphabet mismatch"));
        }
        let words: Vec<&[u8]> = WordSlices::new(input).collect();
        let include_eos = self.config.framing == Framing::EosDelimited;
        let (out, stats) =
            self.run_encode(|enc| self.encode_words_core(&words, include_eos, enc))?;
        Ok(self.build_trace(words.len(), out.len(), stats))
    }
}

// ---------------------------------------------------------------------------
// Helper needed by ThermoSymEncoder trait objects (Sized vs dyn)
// ---------------------------------------------------------------------------

impl<T: ThermoSymEncoder + ?Sized> ThermoSymEncoder for &mut T {
    #[inline]
    fn encode_pow2(&mut self, cum_low: u32, freq: u32, cdf_bits: u8) -> Result<(), CodecError> {
        (**self).encode_pow2(cum_low, freq, cdf_bits)
    }

    #[inline]
    fn encode_uniform_bits(&mut self, val: u32, nbits: u8) -> Result<(), CodecError> {
        (**self).encode_uniform_bits(val, nbits)
    }
}

impl<T: ThermoSymDecoder + ?Sized> ThermoSymDecoder for &mut T {
    #[inline]
    fn target_pow2(&self, cdf_bits: u8) -> u32 {
        (**self).target_pow2(cdf_bits)
    }

    #[inline]
    fn consume_pow2(&mut self, cum_low: u32, freq: u32, cdf_bits: u8) {
        (**self).consume_pow2(cum_low, freq, cdf_bits);
    }

    #[inline]
    fn decode_uniform_bits(&mut self, nbits: u8) -> u32 {
        (**self).decode_uniform_bits(nbits)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::alphabet::{ByteBpeTokenizer, Tokenizer, WordDictionary};
    use crate::codec::CodecConfig;
    use crate::lz77::Lz77Config;
    use crate::model::{MarkovConfig, MarkovTrainer};

    fn train_bytes_codec(corpus: &[u8], strategy: CodeStrategy, order: usize) -> CompiledCodec {
        let mut tr = MarkovTrainer::new(MarkovConfig {
            alphabet: AlphabetKind::Bytes,
            order,
            max_states: 128,
            min_context_count: 1,
            ..MarkovConfig::default()
        })
        .unwrap();
        tr.feed_bytes(corpus);
        let model = tr.build().unwrap();
        let cfg = CodecConfig::default()
            .with_strategy(strategy)
            .with_framing(Framing::EosDelimited);
        CompiledCodec::compile(&model, cfg).unwrap()
    }

    #[test]
    fn exp_f64_matches_reference_values() {
        assert!((exp_f64(0.0) - 1.0).abs() < 1e-15);
        assert!((exp_f64(-1.0) - 0.367_879_441_171_442_33).abs() < 1e-14);
        assert!((exp_f64(-core::f64::consts::LN_2) - 0.5).abs() < 1e-15);
        assert!((exp_f64(-10.0 * core::f64::consts::LN_2) - (1.0 / 1024.0)).abs() < 1e-15);
        assert_eq!(exp_f64(-1000.0), 0.0);
    }

    #[test]
    fn rejects_invalid_configs_and_non_arith_codecs() {
        let corpus = b"hello world hello entropy coding ";
        let c_range = train_bytes_codec(corpus, CodeStrategy::Range, 2);
        let c_huff = train_bytes_codec(corpus, CodeStrategy::CanonicalHuffman, 2);

        // Fewer than 2 codecs
        assert!(ThermoMixedCodec::new(vec![c_range.clone()], ThermoMixConfig::default()).is_err());
        // Prefix-free codec rejected
        assert!(
            ThermoMixedCodec::new(vec![c_range.clone(), c_huff], ThermoMixConfig::default())
                .is_err()
        );
        // Invalid temperature / decay
        assert!(ThermoMixedCodec::new(
            vec![c_range.clone(), c_range.clone()],
            ThermoMixConfig::default().with_temperature(0.0)
        )
        .is_err());
        assert!(ThermoMixedCodec::new(
            vec![c_range.clone(), c_range.clone()],
            ThermoMixConfig::default().with_decay(0.0)
        )
        .is_err());
        assert!(ThermoMixedCodec::new(
            vec![c_range.clone(), c_range.clone()],
            ThermoMixConfig::default().with_decay(1.5)
        )
        .is_err());

        // LZ77 codec rejected
        let mut tr = MarkovTrainer::new(MarkovConfig {
            alphabet: AlphabetKind::Bytes,
            order: 1,
            max_states: 64,
            min_context_count: 1,
            ..MarkovConfig::default()
        })
        .unwrap();
        tr.feed_bytes(corpus);
        let model = tr.build().unwrap();
        let c_lz = CompiledCodec::compile(
            &model,
            CodecConfig::range()
                .with_framing(Framing::EosDelimited)
                .with_lz77(Lz77Config::default()),
        )
        .unwrap();
        assert!(ThermoMixedCodec::new(vec![c_range, c_lz], ThermoMixConfig::default()).is_err());
    }

    #[test]
    fn binary_thermo_mix_beats_single_codecs_on_mixed_regime() {
        let prose = b"The quick brown fox jumps over the lazy dog. Entropy coding compresses \
                      natural language prose efficiently by exploiting statistical structure. ";
        let json =
            br#"{"id":1042,"status":"ok","items":[{"k":"alpha","v":123},{"k":"beta","v":456}]} "#;

        for strategy in [CodeStrategy::Range, CodeStrategy::Arithmetic] {
            let c_prose = train_bytes_codec(prose, strategy, 2);
            let c_json = train_bytes_codec(json, strategy, 2);

            let mix = ThermoMixedCodec::new(
                vec![c_prose.clone(), c_json.clone()],
                ThermoMixConfig::default()
                    .with_framing(Framing::EosDelimited)
                    .with_temperature(1.0)
                    .with_decay(0.96),
            )
            .unwrap();

            let mut mixed = Vec::new();
            for _ in 0..4 {
                mixed.extend_from_slice(prose);
                mixed.extend_from_slice(json);
            }

            // Length-declared roundtrip
            let enc = mix.encode_bytes(&mixed).unwrap();
            let dec = mix.decode_bytes_exact(&enc, mixed.len()).unwrap();
            assert_eq!(dec, mixed);

            // EOS-delimited roundtrip
            let enc_eos = mix.encode_bytes_eos(&mixed).unwrap();
            let dec_eos = mix.decode_bytes_eos(&enc_eos).unwrap();
            assert_eq!(dec_eos, mixed);

            // Empty input roundtrip
            let enc_empty = mix.encode_bytes_eos(b"").unwrap();
            assert_eq!(mix.decode_bytes_eos(&enc_empty).unwrap(), b"");

            // Beats both standalone codecs
            let prose_len = c_prose.encode_bytes_eos(&mixed).unwrap().len();
            let json_len = c_json.encode_bytes_eos(&mixed).unwrap().len();
            assert!(
                enc_eos.len() < prose_len && enc_eos.len() < json_len,
                "thermo mix ({}) should beat prose ({}) and json ({}) for {:?}",
                enc_eos.len(),
                prose_len,
                json_len,
                strategy
            );

            let trace = mix.trace_bytes(&mixed).unwrap();
            assert_eq!(trace.total_symbols, mixed.len());
            assert_eq!(trace.encoded_bytes, enc_eos.len());
            assert!((trace.mean_weights[0] + trace.mean_weights[1] - 1.0).abs() < 1e-9);
            assert!(trace.mean_weights[0] > 0.2 && trace.mean_weights[1] > 0.2);
        }
    }

    #[test]
    fn stationary_bayesian_mixture_concentrates_on_matching_model() {
        let prose = b"Information theory quantifies entropy and mutual information in messages. ";
        let hex = b"0123456789abcdef0123456789abcdefdeadbeefcafebabe00112233445566778899aabb ";

        // Also test mixing a Range codec with an Arithmetic codec!
        let c_prose = train_bytes_codec(prose, CodeStrategy::Range, 2);
        let c_hex = train_bytes_codec(hex, CodeStrategy::Arithmetic, 2);

        let mix = ThermoMixedCodec::new(
            vec![c_prose.clone(), c_hex],
            ThermoMixConfig::default()
                .with_framing(Framing::EosDelimited)
                .with_temperature(1.0)
                .with_decay(1.0),
        )
        .unwrap();

        let mut test_prose = Vec::new();
        for _ in 0..8 {
            test_prose.extend_from_slice(prose);
        }
        let trace = mix.trace_bytes(&test_prose).unwrap();
        let single_prose_bytes = c_prose.encode_bytes_eos(&test_prose).unwrap().len();

        // Bayesian regret bound: within ~2 bytes of the matching standalone codec
        assert!(
            trace.encoded_bytes <= single_prose_bytes + 3,
            "Bayesian mix ({}) drifted too far from matching codec ({})",
            trace.encoded_bytes,
            single_prose_bytes
        );
        assert!(
            trace.final_weights[0] > 0.99,
            "expected final weight on prose > 0.99, got {}",
            trace.final_weights[0]
        );
    }

    #[test]
    fn higher_temperature_increases_weight_entropy() {
        let prose = b"Entropy coding with thermodynamic mixtures balances competing models. ";
        let json = br#"{"a":1,"b":2,"c":[3,4,5],"d":"xyz"} "#;
        let c0 = train_bytes_codec(prose, CodeStrategy::Range, 2);
        let c1 = train_bytes_codec(json, CodeStrategy::Range, 2);

        let mut mixed = Vec::new();
        for _ in 0..3 {
            mixed.extend_from_slice(prose);
            mixed.extend_from_slice(json);
        }

        let cold = ThermoMixedCodec::new(
            vec![c0.clone(), c1.clone()],
            ThermoMixConfig::default().with_temperature(0.25),
        )
        .unwrap();
        let hot = ThermoMixedCodec::new(
            vec![c0, c1],
            ThermoMixConfig::default().with_temperature(4.0),
        )
        .unwrap();

        let t_cold = cold.trace_bytes(&mixed).unwrap();
        let t_hot = hot.trace_bytes(&mixed).unwrap();
        assert!(
            t_hot.mean_weight_entropy > t_cold.mean_weight_entropy,
            "hot entropy ({}) should exceed cold entropy ({})",
            t_hot.mean_weight_entropy,
            t_cold.mean_weight_entropy
        );
    }

    #[test]
    fn kway_utf8_tokens_words_and_ecmc_serialization_roundtrip() {
        // 1. UTF-8 3-way mix
        let s0 = "Hello world, entropy coding in English! ";
        let s1 = "Bonjour le monde, codage entropique! ";
        let s2 = "日本語と記号αβγδのテストデータ。";
        let mut utf8_codecs = Vec::new();
        for s in [s0, s1, s2] {
            let mut tr = MarkovTrainer::new(MarkovConfig {
                alphabet: AlphabetKind::Utf8,
                order: 1,
                max_states: 64,
                min_context_count: 1,
                ..MarkovConfig::default()
            })
            .unwrap();
            tr.feed_str(s);
            let m = tr.build().unwrap();
            utf8_codecs.push(
                CompiledCodec::compile(
                    &m,
                    CodecConfig::range().with_framing(Framing::EosDelimited),
                )
                .unwrap(),
            );
        }
        let mix_u8 = ThermoMixedCodec::new(
            utf8_codecs,
            ThermoMixConfig::default().with_framing(Framing::EosDelimited),
        )
        .unwrap();
        let sample_u8 = "Hello world! Bonjour le monde! 日本語αβγδ!";
        let enc_u8 = mix_u8.encode_str_eos(sample_u8).unwrap();
        assert_eq!(mix_u8.decode_str_eos(&enc_u8).unwrap(), sample_u8);
        let enc_u8_ld = mix_u8.encode_str(sample_u8).unwrap();
        assert_eq!(
            mix_u8
                .decode_str_exact(&enc_u8_ld, sample_u8.chars().count())
                .unwrap(),
            sample_u8
        );

        // .ecmc serialization roundtrip & CRC check
        let mut ecmc = mix_u8.to_bytes();
        let reloaded = ThermoMixedCodec::from_bytes(&ecmc).unwrap();
        assert_eq!(reloaded.decode_str_eos(&enc_u8).unwrap(), sample_u8);
        ecmc[10] ^= 0xFF;
        assert!(ThermoMixedCodec::from_bytes(&ecmc).is_err());

        // 2. BPE Tokens mix
        let bpe_corpus = b"the quick brown fox jumps over the lazy dog 12345 67890 ";
        let bpe = ByteBpeTokenizer::train(bpe_corpus, 280);
        let toks_a = bpe.encode_bytes(b"the quick brown fox jumps over the lazy dog ");
        let toks_b = bpe.encode_bytes(b"12345 67890 12345 67890 12345 67890 ");
        let mut tr_a = MarkovTrainer::new(MarkovConfig {
            alphabet: AlphabetKind::Tokens {
                vocab_size: bpe.vocab_size(),
            },
            order: 1,
            max_states: 64,
            min_context_count: 1,
            ..MarkovConfig::default()
        })
        .unwrap();
        tr_a.feed_symbols(&toks_a);
        let mut tr_b = MarkovTrainer::new(MarkovConfig {
            alphabet: AlphabetKind::Tokens {
                vocab_size: bpe.vocab_size(),
            },
            order: 1,
            max_states: 64,
            min_context_count: 1,
            ..MarkovConfig::default()
        })
        .unwrap();
        tr_b.feed_symbols(&toks_b);
        let c_ta = CompiledCodec::compile(
            &tr_a.build().unwrap(),
            CodecConfig::arithmetic().with_framing(Framing::EosDelimited),
        )
        .unwrap();
        let c_tb = CompiledCodec::compile(
            &tr_b.build().unwrap(),
            CodecConfig::arithmetic().with_framing(Framing::EosDelimited),
        )
        .unwrap();
        let mix_tok = ThermoMixedCodec::new(vec![c_ta, c_tb], ThermoMixConfig::default()).unwrap();
        assert_eq!(mix_tok.resolved_strategy(), CodeStrategy::Arithmetic);
        let mut mixed_toks = toks_a.clone();
        mixed_toks.extend_from_slice(&toks_b);
        let enc_t = mix_tok.encode_symbols_eos(&mixed_toks).unwrap();
        assert_eq!(mix_tok.decode_symbols_eos(&enc_t).unwrap(), mixed_toks);

        // 3. Words mix with distinct dictionaries
        let w_a = b"alpha beta gamma alpha beta alpha ";
        let w_b = b"delta epsilon zeta delta epsilon delta ";
        let dict_a = WordDictionary::train(w_a, 64, 1);
        let dict_b = WordDictionary::train(w_b, 64, 1);
        let mut tw_a = MarkovTrainer::new(MarkovConfig {
            alphabet: AlphabetKind::Words {
                vocab_size: dict_a.vocab_size(),
            },
            order: 1,
            max_states: 32,
            min_context_count: 1,
            ..MarkovConfig::default()
        })
        .unwrap();
        tw_a.feed_words(w_a, &dict_a);
        let mut tw_b = MarkovTrainer::new(MarkovConfig {
            alphabet: AlphabetKind::Words {
                vocab_size: dict_b.vocab_size(),
            },
            order: 1,
            max_states: 32,
            min_context_count: 1,
            ..MarkovConfig::default()
        })
        .unwrap();
        tw_b.feed_words(w_b, &dict_b);
        let cw_a = CompiledCodec::compile_words(
            &tw_a.build().unwrap(),
            dict_a,
            CodecConfig::range().with_framing(Framing::EosDelimited),
        )
        .unwrap();
        let cw_b = CompiledCodec::compile_words(
            &tw_b.build().unwrap(),
            dict_b,
            CodecConfig::range().with_framing(Framing::EosDelimited),
        )
        .unwrap();
        let mix_w = ThermoMixedCodec::new(vec![cw_a, cw_b], ThermoMixConfig::default()).unwrap();
        let sample_w = b"alpha beta unseenword delta epsilon anotherunseen";
        let enc_w = mix_w.encode_words_eos(sample_w).unwrap();
        assert_eq!(mix_w.decode_words_eos(&enc_w).unwrap(), sample_w);
    }
}
