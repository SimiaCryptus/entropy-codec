use crate::alphabet::{WordSlices, OOV_WORD_SYM};
use crate::codec::CompiledCodec;
use crate::error::CodecError;
use crate::neural::{surprisal_symbol_neural, surprisal_word_neural};
use alloc::collections::BTreeMap;
use alloc::vec::Vec;

/// Empirical information-theoretic statistics for a symbol sequence.
#[derive(Debug, Clone)]
pub struct CorpusStats {
    /// Total number of symbols analyzed.
    pub symbol_count: usize,
    /// Number of distinct symbols observed.
    pub unique_symbols: usize,
    /// Empirical 0th-order Shannon entropy $H_0$ (bits/symbol).
    pub h0_bits_per_symbol: f64,
    /// Empirical conditional entropies $H_k$ for orders $k = 0 \dots \text{max\_order}$.
    pub conditional_entropies: Vec<f64>,
}

/// Evaluation of a `CompiledCodec` on a target corpus.
#[derive(Debug, Clone)]
pub struct CodecMetrics {
    pub symbol_count: usize,
    /// Total encoded bits (excluding trailing byte-alignment padding).
    pub total_bits: usize,
    /// Achieved average bits per symbol (cross-entropy under the prefix code).
    pub bits_per_symbol: f64,
    /// Empirical $H_0$ of the evaluated corpus (bits/symbol).
    pub empirical_h0: f64,
    /// Empirical $H_{\text{order}}$ of the evaluated corpus at the codec's Markov order.
    pub empirical_h_order: f64,
    /// Coding redundancy relative to $H_{\text{order}}$ (`bits_per_symbol - empirical_h_order`).
    pub redundancy_bits: f64,
    /// Compression ratio relative to raw byte size (`raw_bytes / encoded_bytes`, >1 means smaller).
    pub compression_ratio: f64,
}

/// Per-symbol bit cost / surprisal measurement.
#[derive(Debug, Clone, Copy)]
pub struct SurprisalEntry {
    pub index: usize,
    pub symbol: u32,
    pub state: u32,
    /// Rounded integer bit cost (exact codeword length for prefix-free codes).
    pub code_bits: u8,
    /// Exact information content in bits (`code_bits as f64` for prefix-free, `-log2(P)` for arithmetic/range).
    pub surprisal_bits: f64,
}

/// Full per-symbol surprisal trace over an input sequence.
#[derive(Debug, Clone)]
pub struct SurprisalTrace {
    pub entries: Vec<SurprisalEntry>,
    pub mean_bits: f64,
    pub max_bits: u8,
    pub max_surprisal_bits: f64,
}

/// Per-word bit cost / surprisal measurement for `AlphabetKind::Words` codecs.
#[derive(Debug, Clone)]
pub struct WordSurprisalEntry {
    pub index: usize,
    pub word: Vec<u8>,
    pub dict_id: Option<u32>,
    pub state: u32,
    pub code_bits: u8,
    pub surprisal_bits: f64,
}

/// Full per-word surprisal trace over an input byte stream.
#[derive(Debug, Clone)]
pub struct WordSurprisalTrace {
    pub entries: Vec<WordSurprisalEntry>,
    pub mean_bits: f64,
    pub max_bits: u8,
    pub max_surprisal_bits: f64,
}

/// Computes empirical $H_0 \dots H_{\text{max\_order}}$ for a byte slice.
pub fn analyze_bytes(data: &[u8], max_order: usize) -> CorpusStats {
    let syms: Vec<u32> = data.iter().map(|&b| b as u32).collect();
    analyze_symbols(&syms, max_order)
}

/// Computes empirical $H_0 \dots H_{\text{max\_order}}$ for a symbol sequence.
pub fn analyze_symbols(symbols: &[u32], max_order: usize) -> CorpusStats {
    let n = symbols.len();
    if n == 0 {
        return CorpusStats {
            symbol_count: 0,
            unique_symbols: 0,
            h0_bits_per_symbol: 0.0,
            conditional_entropies: alloc::vec![0.0; max_order + 1],
        };
    }

    let mut unigram: BTreeMap<u32, u64> = BTreeMap::new();
    for &s in symbols {
        *unigram.entry(s).or_insert(0) += 1;
    }
    let unique_symbols = unigram.len();
    let h0 = shannon_entropy_from_counts(unigram.values().copied(), n as u64);

    let mut conditional_entropies = Vec::with_capacity(max_order + 1);
    conditional_entropies.push(h0);

    for k in 1..=max_order {
        if n <= k {
            conditional_entropies.push(0.0);
            continue;
        }
        let mut ctx_map: BTreeMap<&[u32], BTreeMap<u32, u64>> = BTreeMap::new();
        let total = (n - k) as u64;
        for i in k..n {
            let ctx = &symbols[i - k..i];
            let sym = symbols[i];
            *ctx_map.entry(ctx).or_default().entry(sym).or_insert(0) += 1;
        }
        let mut h_k = 0.0;
        for counts in ctx_map.values() {
            let ctx_total: u64 = counts.values().sum();
            let p_ctx = (ctx_total as f64) / (total as f64);
            let h_cond = shannon_entropy_from_counts(counts.values().copied(), ctx_total);
            h_k += p_ctx * h_cond;
        }
        conditional_entropies.push(h_k);
    }

    CorpusStats {
        symbol_count: n,
        unique_symbols,
        h0_bits_per_symbol: h0,
        conditional_entropies,
    }
}

/// Evaluates a `CompiledCodec` against a byte corpus.
pub fn evaluate_codec_bytes(
    codec: &CompiledCodec,
    data: &[u8],
) -> Result<CodecMetrics, CodecError> {
    let syms: Vec<u32> = data.iter().map(|&b| b as u32).collect();
    evaluate_codec_symbols(codec, &syms, data.len())
}

/// Evaluates a `CompiledCodec` against a symbol sequence with a declared raw byte size.
pub fn evaluate_codec_symbols(
    codec: &CompiledCodec,
    symbols: &[u32],
    raw_bytes: usize,
) -> Result<CodecMetrics, CodecError> {
    let stats = analyze_symbols(symbols, codec.order());
    let trace = trace_surprisal(codec, symbols)?;
    let exact_total_bits: f64 = trace.entries.iter().map(|e| e.surprisal_bits).sum();
    let total_bits = (exact_total_bits + 0.5) as usize;
    let bits_per_symbol = if symbols.is_empty() {
        0.0
    } else {
        exact_total_bits / (symbols.len() as f64)
    };
    let empirical_h_order = *stats.conditional_entropies.last().unwrap_or(&0.0);
    let encoded_bytes = total_bits.div_ceil(8);
    let compression_ratio = if encoded_bytes == 0 {
        1.0
    } else {
        (raw_bytes as f64) / (encoded_bytes as f64)
    };

    Ok(CodecMetrics {
        symbol_count: symbols.len(),
        total_bits,
        bits_per_symbol,
        empirical_h0: stats.h0_bits_per_symbol,
        empirical_h_order,
        redundancy_bits: bits_per_symbol - empirical_h_order,
        compression_ratio,
    })
}

/// Traces per-symbol bit costs (exact fractional surprisal for arithmetic/range, exact codeword
/// bit lengths for prefix-free) across `symbols`.
pub fn trace_surprisal(
    codec: &CompiledCodec,
    symbols: &[u32],
) -> Result<SurprisalTrace, CodecError> {
    let mut entries = Vec::with_capacity(symbols.len());
    let mut state = 0u32;
    let mut total_bits = 0.0f64;
    let mut max_bits = 0u8;
    let mut max_surprisal_bits = 0.0f64;

    if let Some(lz) = codec.lz77() {
        for (index, symbol, st, surprisal_bits) in codec.trace_lz77_symbols(symbols, lz)? {
            let code_bits = ((surprisal_bits + 0.5) as usize).min(255) as u8;
            total_bits += surprisal_bits;
            if code_bits > max_bits {
                max_bits = code_bits;
            }
            if surprisal_bits > max_surprisal_bits {
                max_surprisal_bits = surprisal_bits;
            }
            entries.push(SurprisalEntry {
                index,
                symbol,
                state: st,
                code_bits,
                surprisal_bits,
            });
        }
    } else if let Some(model) = codec.neural_model() {
        let mut ctx = alloc::vec![model.bos_id(); model.config.context_len];
        let mut ws = model.new_workspace();
        for (index, &symbol) in symbols.iter().enumerate() {
            let surprisal_bits =
                surprisal_symbol_neural(model, codec.alphabet(), &mut ctx, &mut ws, symbol)?;
            let code_bits = ((surprisal_bits + 0.5) as usize).min(255) as u8;
            total_bits += surprisal_bits;
            if code_bits > max_bits {
                max_bits = code_bits;
            }
            if surprisal_bits > max_surprisal_bits {
                max_surprisal_bits = surprisal_bits;
            }
            entries.push(SurprisalEntry {
                index,
                symbol,
                state: 0,
                code_bits,
                surprisal_bits,
            });
        }
    } else {
        for (index, &symbol) in symbols.iter().enumerate() {
            let (surprisal_bits, next_state) = codec.symbol_surprisal(state, symbol)?;
            let code_bits = ((surprisal_bits + 0.5) as usize).min(255) as u8;
            total_bits += surprisal_bits;
            if code_bits > max_bits {
                max_bits = code_bits;
            }
            if surprisal_bits > max_surprisal_bits {
                max_surprisal_bits = surprisal_bits;
            }
            entries.push(SurprisalEntry {
                index,
                symbol,
                state,
                code_bits,
                surprisal_bits,
            });
            state = next_state;
        }
    }

    let mean_bits = if symbols.is_empty() {
        0.0
    } else {
        total_bits / (symbols.len() as f64)
    };

    Ok(SurprisalTrace {
        entries,
        mean_bits,
        max_bits,
        max_surprisal_bits,
    })
}

/// Evaluates a word-alphabet `CompiledCodec` against raw bytes.
pub fn evaluate_codec_words(
    codec: &CompiledCodec,
    data: &[u8],
) -> Result<CodecMetrics, CodecError> {
    let trace = trace_word_surprisal(codec, data)?;
    // Assign unique synthetic IDs to distinct words in `data` for empirical word-level H_0 / H_k
    let mut word_to_id: BTreeMap<&[u8], u32> = BTreeMap::new();
    let mut syms = Vec::with_capacity(trace.entries.len());
    for word in WordSlices::new(data) {
        let next_id = word_to_id.len() as u32;
        let id = *word_to_id.entry(word).or_insert(next_id);
        syms.push(id);
    }
    let stats = analyze_symbols(&syms, codec.order());
    let exact_total_bits: f64 = trace.entries.iter().map(|e| e.surprisal_bits).sum();
    let total_bits = (exact_total_bits + 0.5) as usize;
    let bits_per_symbol = if syms.is_empty() {
        0.0
    } else {
        exact_total_bits / (syms.len() as f64)
    };
    let empirical_h_order = *stats.conditional_entropies.last().unwrap_or(&0.0);
    let encoded_bytes = total_bits.div_ceil(8);
    let compression_ratio = if encoded_bytes == 0 {
        1.0
    } else {
        (data.len() as f64) / (encoded_bytes as f64)
    };

    Ok(CodecMetrics {
        symbol_count: syms.len(),
        total_bits,
        bits_per_symbol,
        empirical_h0: stats.h0_bits_per_symbol,
        empirical_h_order,
        redundancy_bits: bits_per_symbol - empirical_h_order,
        compression_ratio,
    })
}

/// Traces per-word bit costs (including OOV escape + raw prefix-free word bits) across `data`.
pub fn trace_word_surprisal(
    codec: &CompiledCodec,
    data: &[u8],
) -> Result<WordSurprisalTrace, CodecError> {
    let mut entries = Vec::new();
    let mut state = 0u32;
    let mut total_bits = 0.0f64;
    let mut max_bits = 0u8;
    let mut max_surprisal_bits = 0.0f64;

    if let Some(model) = codec.neural_model() {
        let dict = codec.word_dict().ok_or(CodecError::InvalidConfig(
            "codec does not have a word dictionary",
        ))?;
        let mut ctx = alloc::vec![model.bos_id(); model.config.context_len];
        let mut ws = model.new_workspace();
        for (index, word) in WordSlices::new(data).enumerate() {
            let (surprisal_bits, dict_id) =
                surprisal_word_neural(model, dict, &mut ctx, &mut ws, word)?;
            let code_bits = ((surprisal_bits + 0.5) as usize).min(255) as u8;
            total_bits += surprisal_bits;
            if code_bits > max_bits {
                max_bits = code_bits;
            }
            if surprisal_bits > max_surprisal_bits {
                max_surprisal_bits = surprisal_bits;
            }
            entries.push(WordSurprisalEntry {
                index,
                word: word.to_vec(),
                dict_id: dict_id.filter(|&id| id != OOV_WORD_SYM),
                state: 0,
                code_bits,
                surprisal_bits,
            });
        }
    } else {
        for (index, word) in WordSlices::new(data).enumerate() {
            let (surprisal_bits, next_state, dict_id) = codec.word_surprisal(state, word)?;
            let code_bits = ((surprisal_bits + 0.5) as usize).min(255) as u8;
            total_bits += surprisal_bits;
            if code_bits > max_bits {
                max_bits = code_bits;
            }
            if surprisal_bits > max_surprisal_bits {
                max_surprisal_bits = surprisal_bits;
            }
            entries.push(WordSurprisalEntry {
                index,
                word: word.to_vec(),
                dict_id: dict_id.filter(|&id| id != OOV_WORD_SYM),
                state,
                code_bits,
                surprisal_bits,
            });
            state = next_state;
        }
    }

    let mean_bits = if entries.is_empty() {
        0.0
    } else {
        total_bits / (entries.len() as f64)
    };

    Ok(WordSurprisalTrace {
        entries,
        mean_bits,
        max_bits,
        max_surprisal_bits,
    })
}

/// Computes unigram KL-divergence $D_{\text{KL}}(P \| Q)$ in bits between two byte corpora
/// (with Laplace smoothing on $Q$ to avoid infinite divergence on unseen symbols).
pub fn kl_divergence_bytes(p_data: &[u8], q_data: &[u8]) -> f64 {
    if p_data.is_empty() {
        return 0.0;
    }
    let mut p_counts = [0u64; 256];
    let mut q_counts = [1u64; 256]; // Laplace +1 smoothing
    for &b in p_data {
        p_counts[b as usize] += 1;
    }
    for &b in q_data {
        q_counts[b as usize] += 1;
    }
    let p_total = p_data.len() as f64;
    let q_total = (q_data.len() + 256) as f64;

    let mut kl = 0.0;
    for i in 0..256 {
        if p_counts[i] > 0 {
            let p = (p_counts[i] as f64) / p_total;
            let q = (q_counts[i] as f64) / q_total;
            kl += p * log2_f64(p / q);
        }
    }
    kl
}

fn shannon_entropy_from_counts<I: Iterator<Item = u64>>(counts: I, total: u64) -> f64 {
    if total == 0 {
        return 0.0;
    }
    let total_f = total as f64;
    let mut h = 0.0;
    for c in counts {
        if c > 0 {
            let p = (c as f64) / total_f;
            h -= p * log2_f64(p);
        }
    }
    h
}

/// Pure `no_std` high-accuracy `log2(x)` for positive `f64` values.
#[inline]
pub(crate) fn log2_f64(x: f64) -> f64 {
    if x <= 0.0 || !x.is_finite() {
        return f64::NAN;
    }
    // Extract IEEE-754 exponent and mantissa m in [1, 2)
    let bits = x.to_bits();
    let exp = (((bits >> 52) & 0x7FF) as i32) - 1023;
    let mant_bits = (bits & 0x000F_FFFF_FFFF_FFFF) | (1023u64 << 52);
    let mut m = f64::from_bits(mant_bits);

    // Center m around 1 in [sqrt(0.5), sqrt(2)] for rapid convergence of atanh series
    let mut exp_f = exp as f64;
    if m > core::f64::consts::SQRT_2 {
        m *= 0.5;
        exp_f += 1.0;
    }
    // ln(m) = 2 * (y + y^3/3 + y^5/5 + y^7/7 + y^9/9) where y = (m - 1) / (m + 1)
    let y = (m - 1.0) / (m + 1.0);
    let y2 = y * y;
    let ln_m =
        2.0 * y * (1.0 + y2 * (1.0 / 3.0 + y2 * (1.0 / 5.0 + y2 * (1.0 / 7.0 + y2 * (1.0 / 9.0)))));
    exp_f + ln_m * core::f64::consts::LOG2_E
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn log2_accuracy() {
        for &(x, expected) in &[
            (1.0, 0.0),
            (2.0, 1.0),
            (0.5, -1.0),
            (8.0, 3.0),
            (0.25, -2.0),
            (3.0, 1.584962500721156),
            (10.0, core::f64::consts::LOG2_10),
        ] {
            let got = log2_f64(x);
            assert!(
                (got - expected).abs() < 1e-9,
                "log2({}) = {}, expected {}",
                x,
                got,
                expected
            );
        }
    }

    #[test]
    fn uniform_byte_entropy() {
        let data: Vec<u8> = (0..=255u8).collect();
        let stats = analyze_bytes(&data, 1);
        assert!((stats.h0_bits_per_symbol - 8.0).abs() < 1e-9);
    }
}
