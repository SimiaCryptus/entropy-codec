use alloc::vec;
use alloc::vec::Vec;
use crate::analysis::{analyze_bytes, log2_f64, CodecMetrics};
use crate::arith::{BitArithDecoder, BitArithEncoder};
use crate::bits::BitWriter;
use crate::error::CodecError;
use crate::histogram::BitLengthHistogram;

/// Configuration for the streaming adaptive arithmetic coder (Phase 3).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AdaptiveConfig {
    /// Context order: `0` (adaptive unigram) or `1` (adaptive bigram, 256 byte contexts).
    pub order: usize,
    /// Maximum cumulative frequency before periodic halving/rescaling (default `16384`).
    pub max_total: u32,
    /// Frequency increment per observed symbol (default `1`; higher adapts faster to local shifts).
    pub step: u32,
}

impl Default for AdaptiveConfig {
    fn default() -> Self {
        Self {
            order: 1,
            max_total: 1 << 14,
            step: 8,
        }
    }
}

impl AdaptiveConfig {
    pub fn order0() -> Self {
        Self {
            order: 0,
            step: 4,
            ..Self::default()
        }
    }

    pub fn order1() -> Self {
        Self {
            order: 1,
            step: 8,
            ..Self::default()
        }
    }
}

/// Fenwick tree (Binary Indexed Tree) maintaining adaptive symbol frequencies in O(log N).
#[derive(Debug, Clone)]
struct FenwickModel {
    n: usize,
    freqs: Vec<u32>,
    tree: Vec<u32>,
    total: u32,
    max_total: u32,
    step: u32,
}

impl FenwickModel {
    fn new(num_symbols: usize, max_total: u32, step: u32) -> Self {
        let freqs = vec![1u32; num_symbols];
        let mut m = Self {
            n: num_symbols,
            freqs,
            tree: vec![0u32; num_symbols + 1],
            total: num_symbols as u32,
            max_total: max_total.max((num_symbols as u32) * 2),
            step: step.max(1),
        };
        m.rebuild_tree();
        m
    }

    fn rebuild_tree(&mut self) {
        self.tree.fill(0);
        let mut total = 0u32;
        for (i, &f) in self.freqs.iter().enumerate() {
            total += f;
            let mut idx = i + 1;
            while idx <= self.n {
                self.tree[idx] += f;
                idx += idx & idx.wrapping_neg();
            }
        }
        self.total = total;
    }

    #[inline]
    fn prefix_sum(&self, sym: usize) -> u32 {
        let mut sum = 0u32;
        let mut idx = sym;
        while idx > 0 {
            sum += self.tree[idx];
            idx &= idx - 1;
        }
        sum
    }

    #[inline]
    fn symbol_range(&self, sym: usize) -> (u32, u32, u32) {
        (self.prefix_sum(sym), self.freqs[sym], self.total)
    }

    /// Finds `sym` such that `prefix_sum(sym) <= target < prefix_sum(sym + 1)` in O(log N).
    #[inline]
    fn find_symbol(&self, mut target: u32) -> usize {
        let mut idx = 0usize;
        let mut bit = 1usize;
        while (bit << 1) <= self.n {
            bit <<= 1;
        }
        while bit > 0 {
            let next = idx + bit;
            if next <= self.n && self.tree[next] <= target {
                target -= self.tree[next];
                idx = next;
            }
            bit >>= 1;
        }
        idx.min(self.n - 1)
    }

    #[inline]
    fn update(&mut self, sym: usize) {
        let inc = self.step;
        self.freqs[sym] += inc;
        self.total += inc;
        let mut idx = sym + 1;
        while idx <= self.n {
            self.tree[idx] += inc;
            idx += idx & idx.wrapping_neg();
        }
        if self.total >= self.max_total {
            for f in &mut self.freqs {
                *f = (*f + 1) >> 1;
            }
            self.rebuild_tree();
        }
    }
}

/// Model-free streaming adaptive arithmetic coder (order-0 or order-1 byte contexts).
///
/// Requires no pre-trained `.ecdc` model: both encoder and decoder start from uniform
/// distributions and update Fenwick-tree CDFs identically after every symbol.
#[derive(Debug, Clone)]
pub struct AdaptiveArithmeticCodec {
    config: AdaptiveConfig,
}

impl AdaptiveArithmeticCodec {
    pub fn new(config: AdaptiveConfig) -> Result<Self, CodecError> {
        if config.order > 1 {
            return Err(CodecError::InvalidConfig(
                "AdaptiveArithmeticCodec supports order 0 or 1",
            ));
        }
        if config.max_total < 514 || config.max_total > (1 << 16) {
            return Err(CodecError::InvalidConfig(
                "max_total must be in 514..=65536",
            ));
        }
        if config.step == 0 {
            return Err(CodecError::InvalidConfig("step must be >= 1"));
        }
        Ok(Self { config })
    }

    pub fn config(&self) -> AdaptiveConfig {
        self.config
    }

    fn make_models(&self, include_eos: bool) -> Vec<FenwickModel> {
        let num_syms = if include_eos { 257 } else { 256 };
        let num_ctx = if self.config.order == 0 { 1 } else { 256 };
        let mut models = Vec::with_capacity(num_ctx);
        for _ in 0..num_ctx {
            models.push(FenwickModel::new(
                num_syms,
                self.config.max_total,
                self.config.step,
            ));
        }
        models
    }

    /// Encodes bytes using length-declared framing (no EOS symbol).
    pub fn encode_bytes(&self, input: &[u8]) -> Result<Vec<u8>, CodecError> {
        let (out, _) = self.encode_bytes_with_histogram(input)?;
        Ok(out)
    }

    /// Encodes bytes (length-declared) and returns `(encoded_bytes, BitLengthHistogram)`
    /// recording per-symbol adaptive fractional surprisal.
    pub fn encode_bytes_with_histogram(
        &self,
        input: &[u8],
    ) -> Result<(Vec<u8>, BitLengthHistogram), CodecError> {
        let mut models = self.make_models(false);
        let mut writer = BitWriter::with_capacity(input.len());
        let mut enc = BitArithEncoder::new();
        let mut hist = BitLengthHistogram::new();
        let mut ctx = 0usize;

        for &b in input {
            let sym = b as usize;
            let (cum, freq, total) = models[ctx].symbol_range(sym);
            enc.encode_freq(cum, freq, total, &mut writer)?;
            let surprisal = -log2_f64((freq as f64) / (total as f64));
            hist.record_fractional(surprisal);
            models[ctx].update(sym);
            if self.config.order == 1 {
                ctx = sym;
            }
        }
        enc.finish(&mut writer)?;
        Ok((writer.finish(), hist))
    }

    /// Decodes exactly `expected_len` bytes from a length-declared adaptive bitstream.
    pub fn decode_bytes_exact(
        &self,
        input: &[u8],
        expected_len: usize,
    ) -> Result<Vec<u8>, CodecError> {
        let mut models = self.make_models(false);
        let mut dec = BitArithDecoder::new(input);
        let mut out = Vec::with_capacity(expected_len);
        let mut ctx = 0usize;

        for _ in 0..expected_len {
            let total = models[ctx].total;
            let target = dec.target_freq(total);
            let sym = models[ctx].find_symbol(target);
            let (cum, freq, total) = models[ctx].symbol_range(sym);
            dec.consume_freq(cum, freq, total);
            out.push(sym as u8);
            models[ctx].update(sym);
            if self.config.order == 1 {
                ctx = sym;
            }
        }
        Ok(out)
    }

    /// Encodes bytes using self-delimiting EOS framing (`EOS` = symbol 256).
    pub fn encode_bytes_eos(&self, input: &[u8]) -> Result<Vec<u8>, CodecError> {
        let (out, _) = self.encode_bytes_eos_with_histogram(input)?;
        Ok(out)
    }

    /// Encodes bytes with EOS framing and returns `(encoded_bytes, BitLengthHistogram)`.
    pub fn encode_bytes_eos_with_histogram(
        &self,
        input: &[u8],
    ) -> Result<(Vec<u8>, BitLengthHistogram), CodecError> {
        let mut models = self.make_models(true);
        let mut writer = BitWriter::with_capacity(input.len() + 2);
        let mut enc = BitArithEncoder::new();
        let mut hist = BitLengthHistogram::new();
        let mut ctx = 0usize;

        for &b in input {
            let sym = b as usize;
            let (cum, freq, total) = models[ctx].symbol_range(sym);
            enc.encode_freq(cum, freq, total, &mut writer)?;
            let surprisal = -log2_f64((freq as f64) / (total as f64));
            hist.record_fractional(surprisal);
            models[ctx].update(sym);
            if self.config.order == 1 {
                ctx = sym;
            }
        }
        let (eos_cum, eos_freq, eos_total) = models[ctx].symbol_range(256);
        enc.encode_freq(eos_cum, eos_freq, eos_total, &mut writer)?;
        enc.finish(&mut writer)?;
        Ok((writer.finish(), hist))
    }

    /// Decodes bytes until the adaptive `EOS` sentinel is encountered.
    pub fn decode_bytes_eos(&self, input: &[u8]) -> Result<Vec<u8>, CodecError> {
        let mut models = self.make_models(true);
        let mut dec = BitArithDecoder::new(input);
        let mut out = Vec::with_capacity(input.len());
        let mut ctx = 0usize;

        loop {
            let total = models[ctx].total;
            let target = dec.target_freq(total);
            let sym = models[ctx].find_symbol(target);
            let (cum, freq, total) = models[ctx].symbol_range(sym);
            dec.consume_freq(cum, freq, total);
            if sym == 256 {
                break;
            }
            out.push(sym as u8);
            models[ctx].update(sym);
            if self.config.order == 1 {
                ctx = sym;
            }
        }
        Ok(out)
    }

    /// Evaluates adaptive compression metrics against `data`.
    pub fn evaluate_bytes(&self, data: &[u8]) -> Result<CodecMetrics, CodecError> {
        let stats = analyze_bytes(data, self.config.order);
        let (encoded, hist) = self.encode_bytes_with_histogram(data)?;
        let exact_bits = hist.exact_total_bits();
        let total_bits = hist.total_bits();
        let bits_per_symbol = if data.is_empty() {
            0.0
        } else {
            exact_bits / (data.len() as f64)
        };
        let empirical_h_order = *stats.conditional_entropies.last().unwrap_or(&0.0);
        let compression_ratio = if encoded.is_empty() {
            1.0
        } else {
            (data.len() as f64) / (encoded.len() as f64)
        };

        Ok(CodecMetrics {
            symbol_count: data.len(),
            total_bits,
            bits_per_symbol,
            empirical_h0: stats.h0_bits_per_symbol,
            empirical_h_order,
            redundancy_bits: bits_per_symbol - empirical_h_order,
            compression_ratio,
        })
    }
}
