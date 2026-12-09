//! Symbol-Level Successor Codec Training via Masked EM (Phase 5a: Hard EM, Phase 5b: Soft EM).
//!
//! Upgrades codec retraining from whole-document attribution to **symbol-level attribution**:
//! each successor codec $C_k^{(t+1)}$ is retrained strictly on the symbols attributed to $C_k^{(t)}$,
//! with context handling strictly aligned to [`InterleaveContextPolicy`]:
//! - **`Lockstep` (default):** Slides the $n$-gram context window across the **entire** symbol
//!   stream (including symbols encoded by other codecs and orthogonal LZ77 matched spans), while
//!   incrementing emission counts only at positions attributed to codec $k$.
//! - **`ResumeOwn`:** Concatenates only the symbols attributed to codec $k$ and trains sequentially.
//! - **`ResetPerSegment`:** Feeds each contiguous segment attributed to codec $k$ as an independent
//!   sequence (resetting context to root state `0` at every segment boundary).

use alloc::vec;
use alloc::vec::Vec;

use crate::alphabet::AlphabetKind;
use crate::codec::{CodecConfig, CompiledCodec, Framing};
use crate::error::CodecError;
use crate::interleaved::{
    InterleaveContextPolicy, InterleaveRoutingMode, InterleavedCodec, InterleavedConfig,
    DEFAULT_LENGTH_GOLOMB_K,
};
use crate::lz77::Lz77Config;
use crate::mixture::{exp_f64, DEFAULT_DECAY, DEFAULT_TEMPERATURE};
use crate::model::{MarkovConfig, MarkovTrainer};
use crate::multi_analysis::alphabets_are_compatible;

/// EM attribution mode for symbol-level successor training.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum EmMode {
    /// Phase 5a (default): Hard Viterbi segment attribution matching `.ecic` decoding.
    Hard,
    /// Phase 5b: Soft Boltzmann/Gibbs fractional responsibilities with temperature `T` and decay `gamma`.
    Soft { temperature: f64, decay: f64 },
}

impl Default for EmMode {
    fn default() -> Self {
        EmMode::Hard
    }
}

/// Configuration for symbol-level EM successor codec training.
#[derive(Debug, Clone)]
pub struct EmTrainConfig {
    /// Attribution mode (`Hard` default; `Soft` optional).
    pub mode: EmMode,
    /// Maximum EM iterations (default: `8`).
    pub max_iterations: usize,
    /// Minimum validation byte reduction required to continue iterating (default: `1`).
    pub min_improvement_bytes: usize,
    /// Minimum fraction of training symbols a codec must win to avoid pruning (default: `0.01`).
    pub min_symbol_share: f64,
    /// Allow pruning starved codecs when `K > 2` (default: `true`).
    pub allow_prune: bool,
    /// Context policy for interleaved segmentation and M-step training (default: `Lockstep`).
    pub context_policy: InterleaveContextPolicy,
    /// Framing mode for interleaved evaluation (default: `Framing::LengthDeclared`).
    pub framing: Framing,
    /// Optional orthogonal LZ77 layer ahead of interleaved literals.
    pub lz77: Option<Lz77Config>,
    /// Markov model configuration used to train each successor codec.
    pub markov_config: MarkovConfig,
    /// Compilation config used to compile each successor codec.
    pub codec_config: CodecConfig,
}

impl Default for EmTrainConfig {
    fn default() -> Self {
        Self {
            mode: EmMode::Hard,
            max_iterations: 8,
            min_improvement_bytes: 1,
            min_symbol_share: 0.01,
            allow_prune: true,
            context_policy: InterleaveContextPolicy::Lockstep,
            framing: Framing::LengthDeclared,
            lz77: None,
            markov_config: MarkovConfig::bytes(2),
            codec_config: CodecConfig::range(),
        }
    }
}

impl EmTrainConfig {
    pub fn soft() -> Self {
        Self {
            mode: EmMode::Soft {
                temperature: DEFAULT_TEMPERATURE,
                decay: DEFAULT_DECAY,
            },
            ..Self::default()
        }
    }
}

/// Per-iteration telemetry recorded during symbol-level EM training.
#[derive(Debug, Clone, PartialEq)]
pub struct EmIterationReport {
    pub iteration: usize,
    pub num_codecs: usize,
    pub train_bytes: usize,
    pub val_bytes: usize,
    pub switches: usize,
    pub codec_symbol_counts: Vec<usize>,
    pub pruned_codecs: usize,
}

/// Result of symbol-level EM successor codec training.
#[derive(Debug, Clone)]
pub struct EmTrainResult {
    /// Best validated interleaved codec (or `None` if pruned below 2 codecs).
    pub interleaved: Option<InterleavedCodec>,
    /// Best validated individual successor codecs in cyclic order.
    pub codecs: Vec<CompiledCodec>,
    /// Initial validation encoded bytes using the seed codecs.
    pub initial_val_bytes: usize,
    /// Best validation encoded bytes achieved across EM iterations.
    pub best_val_bytes: usize,
    /// Per-iteration history.
    pub history: Vec<EmIterationReport>,
}

/// Trains symbol-level successor codecs over `train_docs` (byte slices) with held-out
/// validation on `val_docs` (if `val_docs` is empty, validates on `train_docs`).
pub fn train_successor_codecs_bytes(
    seed_codecs: &[CompiledCodec],
    train_docs: &[&[u8]],
    val_docs: &[&[u8]],
    config: &EmTrainConfig,
) -> Result<EmTrainResult, CodecError> {
    if seed_codecs.len() < 2 {
        return Err(CodecError::InvalidConfig(
            "train_successor_codecs_bytes requires at least 2 seed codecs",
        ));
    }
    if train_docs.is_empty() {
        return Err(CodecError::InvalidConfig(
            "train_successor_codecs_bytes requires at least 1 training document",
        ));
    }
    for c in seed_codecs {
        if !alphabets_are_compatible(AlphabetKind::Bytes, c.alphabet()) {
            return Err(CodecError::InvalidConfig(
                "train_successor_codecs_bytes requires AlphabetKind::Bytes codecs",
            ));
        }
    }

    let train_syms: Vec<Vec<u32>> = train_docs
        .iter()
        .map(|d| d.iter().map(|&b| b as u32).collect())
        .collect();
    let val_syms: Vec<Vec<u32>> = if val_docs.is_empty() {
        train_syms.clone()
    } else {
        val_docs
            .iter()
            .map(|d| d.iter().map(|&b| b as u32).collect())
            .collect()
    };

    train_successor_codecs_symbols(seed_codecs, &train_syms, &val_syms, config)
}

/// Trains symbol-level successor codecs over generic symbol documents (`Bytes`, `Utf8`, `Tokens`).
pub fn train_successor_codecs_symbols(
    seed_codecs: &[CompiledCodec],
    train_docs: &[Vec<u32>],
    val_docs: &[Vec<u32>],
    config: &EmTrainConfig,
) -> Result<EmTrainResult, CodecError> {
    if seed_codecs.len() < 2 {
        return Err(CodecError::InvalidConfig(
            "train_successor_codecs_symbols requires at least 2 seed codecs",
        ));
    }
    if train_docs.is_empty() {
        return Err(CodecError::InvalidConfig(
            "train_successor_codecs_symbols requires at least 1 training document",
        ));
    }
    let alpha = seed_codecs[0].alphabet();
    for c in &seed_codecs[1..] {
        if !alphabets_are_compatible(alpha, c.alphabet()) {
            return Err(CodecError::InvalidConfig(
                "all seed codecs must share the same input alphabet",
            ));
        }
    }
    if let Some(ref lz) = config.lz77 {
        lz.validate()?;
    }

    let ic_cfg = InterleavedConfig {
        framing: config.framing,
        context_policy: config.context_policy,
        length_golomb_k: DEFAULT_LENGTH_GOLOMB_K,
        lookahead_window: None,
        lz77: config.lz77,
        routing_mode: InterleaveRoutingMode::Cyclic,
        transition_table: None,
    };

    let mut current_codecs: Vec<CompiledCodec> = seed_codecs.to_vec();
    let mut current_ic = InterleavedCodec::new(current_codecs.clone(), ic_cfg.clone())?;
    let initial_val_bytes = eval_interleaved_bytes(&current_ic, val_docs, config.framing)?;

    let mut best_val_bytes = initial_val_bytes;
    let mut best_codecs = current_codecs.clone();
    let mut best_ic = current_ic.clone();
    let mut history = Vec::new();

    for iter in 1..=config.max_iterations {
        let k = current_codecs.len();
        let mut trainers: Vec<MarkovTrainer> = Vec::with_capacity(k);
        for _ in 0..k {
            trainers.push(MarkovTrainer::new(config.markov_config.clone())?);
        }

        let mut total_train_bytes = 0usize;
        let mut total_switches = 0usize;
        let mut total_sym_counts = vec![0usize; k];
        let mut total_attributed_syms = 0usize;

        // E-step + M-step accumulation across all training documents
        for doc in train_docs {
            if doc.is_empty() {
                continue;
            }
            match config.mode {
                EmMode::Hard => {
                    let (masks, encoded_bytes, switches) =
                        hard_estep_masks(&current_ic, doc, config.lz77)?;
                    total_train_bytes += encoded_bytes;
                    total_switches += switches;
                    for c in 0..k {
                        let cnt = masks[c].iter().filter(|&&b| b).count();
                        total_sym_counts[c] += cnt;
                        total_attributed_syms += cnt;
                        feed_hard_mstep(&mut trainers[c], doc, &masks[c], config.context_policy);
                    }
                }
                EmMode::Soft { temperature, decay } => {
                    let (weights, encoded_bytes, switches) =
                        soft_estep_weights(&current_ic, doc, temperature, decay)?;
                    total_train_bytes += encoded_bytes;
                    total_switches += switches;
                    for c in 0..k {
                        // Approximate effective symbol count from responsibility mass
                        let mass: f64 = weights[c].iter().copied().sum();
                        let cnt = (mass + 0.5) as usize;
                        total_sym_counts[c] += cnt;
                        total_attributed_syms += cnt;
                        trainers[c].feed_symbols_weighted(doc, &weights[c]);
                    }
                }
            }
        }

        // Check starvation & build successor codecs
        let min_count = ((total_attributed_syms as f64) * config.min_symbol_share) as usize;
        let mut next_codecs: Vec<CompiledCodec> = Vec::with_capacity(k);
        let mut pruned = 0usize;
        for c in 0..k {
            let starved = total_sym_counts[c] == 0
                || (config.allow_prune
                    && total_sym_counts[c] < min_count
                    && (k - pruned) > 2);
            if starved {
                pruned += 1;
                continue;
            }
            if trainers[c].total_symbols() == 0 {
                // Keep previous codec if no symbols were recorded and we cannot prune below 2
                next_codecs.push(current_codecs[c].clone());
            } else {
                let model = trainers[c].build()?;
                let compiled = CompiledCodec::compile(&model, config.codec_config.clone())?;
                next_codecs.push(compiled);
            }
        }

        if next_codecs.len() < 2 {
            break;
        }

        let next_ic = InterleavedCodec::new(next_codecs.clone(), ic_cfg.clone())?;
        let val_bytes = eval_interleaved_bytes(&next_ic, val_docs, config.framing)?;

        history.push(EmIterationReport {
            iteration: iter,
            num_codecs: next_codecs.len(),
            train_bytes: total_train_bytes,
            val_bytes,
            switches: total_switches,
            codec_symbol_counts: total_sym_counts,
            pruned_codecs: pruned,
        });

        let improved_by = best_val_bytes.saturating_sub(val_bytes);
        if val_bytes < best_val_bytes {
            best_val_bytes = val_bytes;
            best_codecs = next_codecs.clone();
            best_ic = next_ic.clone();
        }
        current_codecs = next_codecs;
        current_ic = next_ic;

        if improved_by < config.min_improvement_bytes {
            break;
        }
    }

    Ok(EmTrainResult {
        interleaved: Some(best_ic),
        codecs: best_codecs,
        initial_val_bytes,
        best_val_bytes,
        history,
    })
}

fn eval_interleaved_bytes(
    ic: &InterleavedCodec,
    docs: &[Vec<u32>],
    framing: Framing,
) -> Result<usize, CodecError> {
    let eos = framing == Framing::EosDelimited;
    let mut total = 0usize;
    for doc in docs {
        let enc = if eos {
            ic.encode_symbols_eos(doc)?
        } else {
            ic.encode_symbols(doc)?
        };
        total += enc.len();
    }
    Ok(total)
}

/// Hard E-step: maps Viterbi segment assignments (over literals when LZ77 is active, or all
/// symbols otherwise) back to original document positions `0..doc.len()`.
fn hard_estep_masks(
    ic: &InterleavedCodec,
    doc: &[u32],
    lz77: Option<Lz77Config>,
) -> Result<(Vec<Vec<bool>>, usize, usize), CodecError> {
    let k = ic.num_codecs();
    let n = doc.len();
    let trace = ic.trace_symbols(doc)?;
    let mut masks = vec![vec![false; n]; k];

    if let Some(lz_cfg) = lz77 {
        // Map literal index -> original document index using the same LZ77 op schedule
        let (ops, _trailing_lits, literals, _lit_costs) = ic.extract_lz77_literals(doc, lz_cfg)?;
        let mut lit_to_orig = Vec::with_capacity(literals.len());
        let mut op_idx = 0usize;
        let mut in_run = 0usize;
        let mut orig_pos = 0usize;
        for _ in 0..literals.len() {
            while op_idx < ops.len() && in_run == ops[op_idx].0 {
                orig_pos += ops[op_idx].1;
                in_run = 0;
                op_idx += 1;
            }
            lit_to_orig.push(orig_pos);
            orig_pos += 1;
            in_run += 1;
        }
        for seg in &trace.segments {
            let end = (seg.symbol_start + seg.symbol_len).min(lit_to_orig.len());
            for li in seg.symbol_start..end {
                let oi = lit_to_orig[li];
                if oi < n {
                    masks[seg.codec_index][oi] = true;
                }
            }
        }
    } else {
        for seg in &trace.segments {
            let end = (seg.symbol_start + seg.symbol_len).min(n);
            for i in seg.symbol_start..end {
                masks[seg.codec_index][i] = true;
            }
        }
    }

    Ok((masks, trace.encoded_bytes, trace.switches))
}

/// Soft E-step (Phase 5b): computes online Boltzmann/Gibbs responsibilities $r_{i,k} \in [0, 1]$
/// using exponentially discounted local surprisal energies in `#![no_std]`.
fn soft_estep_weights(
    ic: &InterleavedCodec,
    doc: &[u32],
    temperature: f64,
    decay: f64,
) -> Result<(Vec<Vec<f64>>, usize, usize), CodecError> {
    const LN2: f64 = core::f64::consts::LN_2;
    let k = ic.num_codecs();
    let n = doc.len();
    let beta = 1.0 / temperature.max(1e-6);
    let gamma = decay.clamp(0.0, 1.0);

    let mut states = vec![0u32; k];
    let mut energies = vec![0.0f64; k];
    let mut weights = vec![vec![0.0f64; n]; k];

    for (i, &sym) in doc.iter().enumerate() {
        // Compute current Boltzmann weights from accumulated energies
        let mut min_e = energies[0];
        for &e in &energies[1..] {
            if e < min_e {
                min_e = e;
            }
        }
        let mut sum_w = 0.0f64;
        let mut cur_w = vec![0.0f64; k];
        for c in 0..k {
            let w = exp_f64(-beta * (energies[c] - min_e));
            cur_w[c] = w;
            sum_w += w;
        }
        let inv_sum = if sum_w > 0.0 { 1.0 / sum_w } else { 1.0 / (k as f64) };
        for c in 0..k {
            weights[c][i] = cur_w[c] * inv_sum;
        }

        // Update energies and Lockstep states
        for (c, codec) in ic.codecs().iter().enumerate() {
            let (bits, next_state) = codec.symbol_surprisal(states[c], sym)?;
            states[c] = next_state;
            energies[c] = gamma * energies[c] + bits * LN2;
        }
    }

    let trace = ic.trace_symbols(doc)?;
    Ok((weights, trace.encoded_bytes, trace.switches))
}

fn feed_hard_mstep(
    trainer: &mut MarkovTrainer,
    doc: &[u32],
    mask: &[bool],
    policy: InterleaveContextPolicy,
) {
    match policy {
        InterleaveContextPolicy::Lockstep => {
            trainer.feed_symbols_masked(doc, mask);
        }
        InterleaveContextPolicy::ResumeOwn => {
            let subseq: Vec<u32> = doc
                .iter()
                .zip(mask.iter())
                .filter_map(|(&s, &m)| if m { Some(s) } else { None })
                .collect();
            if !subseq.is_empty() {
                trainer.feed_symbols(&subseq);
            }
        }
        InterleaveContextPolicy::ResetPerSegment => {
            let n = doc.len().min(mask.len());
            let mut i = 0usize;
            while i < n {
                if !mask[i] {
                    i += 1;
                    continue;
                }
                let start = i;
                while i < n && mask[i] {
                    i += 1;
                }
                trainer.feed_symbols(&doc[start..i]);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn train_seed(corpus: &[u8]) -> CompiledCodec {
        let mut tr = MarkovTrainer::new(MarkovConfig::bytes(1)).unwrap();
        tr.feed_bytes(corpus);
        let model = tr.build().unwrap();
        CompiledCodec::compile(&model, CodecConfig::range()).unwrap()
    }

    #[test]
    fn hard_em_successor_training_improves_held_out_compression() {
        // Weak, slightly polluted seeds (each sees a tiny bit of the other regime)
        let prose_train =
            b"The quick brown fox jumps over the lazy dog in the quiet sunlit meadow. ".repeat(40);
        let json_train =
            b"{\"service\":\"edge\",\"region\":\"us-east-1\",\"status\":200,\"ok\":true}\n".repeat(40);

        let mut seed_a_data = prose_train[..60].to_vec();
        seed_a_data.extend_from_slice(&json_train[..40]);
        let mut seed_b_data = json_train[..60].to_vec();
        seed_b_data.extend_from_slice(&prose_train[..40]);
        let seed_a = train_seed(&seed_a_data);
        let seed_b = train_seed(&seed_b_data);

        // Mixed training & held-out validation documents
        let mut train_doc = Vec::new();
        for _ in 0..8 {
            train_doc.extend_from_slice(&prose_train[..150]);
            train_doc.extend_from_slice(&json_train[..150]);
        }
        let mut val_doc = Vec::new();
        for _ in 0..4 {
            val_doc.extend_from_slice(&prose_train[150..300]);
            val_doc.extend_from_slice(&json_train[150..300]);
        }

        let cfg = EmTrainConfig {
            mode: EmMode::Hard,
            max_iterations: 5,
            markov_config: MarkovConfig::bytes(2),
            codec_config: CodecConfig::range(),
            ..EmTrainConfig::default()
        };

        let res = train_successor_codecs_bytes(
            &[seed_a, seed_b],
            &[&train_doc],
            &[&val_doc],
            &cfg,
        )
        .unwrap();

        assert!(
            res.best_val_bytes < res.initial_val_bytes,
            "expected Hard EM ({} B) < seed ({} B)",
            res.best_val_bytes,
            res.initial_val_bytes
        );
        let ic = res.interleaved.unwrap();
        let enc = ic.encode_bytes(&val_doc).unwrap();
        let dec = ic.decode_bytes_exact(&enc, val_doc.len()).unwrap();
        assert_eq!(dec, val_doc);
    }

    #[test]
    fn soft_em_successor_training_improves_held_out_compression() {
        let prose = b"In the beginning the quiet river flowed across the green valley. ".repeat(35);
        let code = b"for (let i = 0; i < n; i++) { sum += arr[i] * weight[i]; }\n".repeat(35);

        let mut seed_a_data = prose[..50].to_vec();
        seed_a_data.extend_from_slice(&code[..30]);
        let mut seed_b_data = code[..50].to_vec();
        seed_b_data.extend_from_slice(&prose[..30]);
        let seed_a = train_seed(&seed_a_data);
        let seed_b = train_seed(&seed_b_data);

        let mut train_doc = Vec::new();
        for _ in 0..6 {
            train_doc.extend_from_slice(&prose[..140]);
            train_doc.extend_from_slice(&code[..140]);
        }
        let mut val_doc = Vec::new();
        for _ in 0..3 {
            val_doc.extend_from_slice(&prose[140..280]);
            val_doc.extend_from_slice(&code[140..280]);
        }

        let cfg = EmTrainConfig {
            max_iterations: 4,
            markov_config: MarkovConfig::bytes(2),
            codec_config: CodecConfig::range(),
            ..EmTrainConfig::soft()
        };

        let res = train_successor_codecs_bytes(
            &[seed_a, seed_b],
            &[&train_doc],
            &[&val_doc],
            &cfg,
        )
        .unwrap();

        assert!(
            res.best_val_bytes < res.initial_val_bytes,
            "expected Soft EM ({} B) < seed ({} B)",
            res.best_val_bytes,
            res.initial_val_bytes
        );
    }
}
