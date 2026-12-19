//! Joint Codec Subset Selection, Cyclic Ordering & Interval Optimization (Phase 3).
//!
//! Given a bank of $M \ge 1$ compatible [`CompiledCodec`] instances and an input stream,
//! [`InterleavedOptimizer`] jointly optimizes:
//! 1. **Candidate Pre-Filtering** ($M \to P$): combines top generalists, top unique-win
//!    specialists, and PCA loading extremal codecs.
//! 2. **Codec Subset Selection** ($1 \le |S| \le K_{\max}$): exact $K=1$ baseline, exact
//!    pairwise $K=2$ search, and beam/greedy forward search + 1-swap local refinement for
//!    $K \ge 3$ (with optional [`ThermoMixedCodec`] comparison).
//! 3. **Cyclic Ordering Optimization** ($\pi$ over $S$): exact $(K-1)!$ cyclic permutation
//!    search over the segment transition count matrix $T_{u,v}$ for $K \le 8$, and 2-opt
//!    for $K > 8$, rotating the initial codec to position 0.
//! 4. **Exact Interval Refinement & Golomb-$k$ Sweep**: re-runs Viterbi DP with exact
//!    directed skip costs, greedy adjacent-segment merge refinement, `length_golomb_k`
//!    sweep (`0..=16`), and enforces the Single-Codec Dominance Invariant.

use alloc::vec;
use alloc::vec::Vec;

use crate::alphabet::AlphabetKind;
use crate::code::CodeStrategy;
use crate::codec::{CompiledCodec, Framing};
use crate::error::CodecError;
use crate::interleaved::{
    length_prefix_bits, truncated_binary_bits, InterleaveContextPolicy, InterleaveRoutingMode,
    InterleavedCodec, InterleavedConfig, InterleavedSegment, InterleavedTrace, MuxSelectorCoding,
    MuxTransitionTable, DEFAULT_LENGTH_GOLOMB_K, MAX_LENGTH_GOLOMB_K,
};
use crate::lz77::Lz77Config;
use crate::mixture::{ThermoMixConfig, ThermoMixedCodec};
use crate::multi_analysis::{
    alphabets_are_compatible, CodecBankStats, CostTable, PcaConfig, PcaSummary,
};

/// Configuration for [`InterleavedOptimizer`].
#[derive(Debug, Clone)]
pub struct OptimizerConfig {
    /// Maximum number of codecs $K_{\max}$ in an interleaved scheme (default: `4`).
    pub max_k: usize,
    /// Shortlist size $P$ after Stage 1 pre-filtering (default: `20`).
    pub shortlist_size: usize,
    /// Beam width for Stage 2 forward subset search when $K \ge 3$ (default: `4`).
    pub beam_width: usize,
    /// Stream framing mode (default: `Framing::LengthDeclared`).
    pub framing: Framing,
    /// Context-tracking policy (default: `InterleaveContextPolicy::Lockstep`).
    pub context_policy: InterleaveContextPolicy,
    /// Optional orthogonal LZ77 layer ahead of the scheduled-interleave encoder.
    pub lz77: Option<Lz77Config>,
    /// Minimum net bit savings required to prefer a larger $K$ over a smaller $K$ (default: `8.0`).
    pub min_gain_bits: f64,
    /// Extra metadata/framing overhead in bits charged to $K \ge 2$ schemes relative to $K = 1$
    /// (e.g., extra shebang bytes in `--sfx` mode). Default: `0.0`.
    pub multi_codec_meta_overhead_bits: f64,
    /// PCA configuration used for diagnostics and Stage 1 diversity pre-filtering.
    pub pca_config: PcaConfig,
    /// If true and all selected codecs use Range/Arithmetic coding, also evaluate
    /// `ThermoMixedCodec` (`.ecmc`) for diagnostic comparison.
    pub evaluate_mixture: bool,
    /// Segment-switching routing mode (`Cyclic` v1/v2 default or `NonCyclic` v3 multiplexer).
    pub routing_mode: InterleaveRoutingMode,
}

impl Default for OptimizerConfig {
    fn default() -> Self {
        Self {
            max_k: 4,
            shortlist_size: 20,
            beam_width: 4,
            framing: Framing::LengthDeclared,
            context_policy: InterleaveContextPolicy::Lockstep,
            lz77: None,
            min_gain_bits: 8.0,
            multi_codec_meta_overhead_bits: 0.0,
            pca_config: PcaConfig::default(),
            evaluate_mixture: false,
            routing_mode: InterleaveRoutingMode::Cyclic,
        }
    }
}

/// The winning encoding scheme chosen by [`InterleavedOptimizer`].
#[derive(Debug, Clone)]
pub enum OptimizedScheme {
    /// Single codec ($K = 1$) won (or beat all interleaved candidates after overhead).
    Single {
        codec_index: usize,
        codec: CompiledCodec,
    },
    /// Cyclic interleaved composite codec ($K \ge 2$) in optimal cyclic order $\pi$.
    Interleaved {
        codec_indices: Vec<usize>,
        codec: InterleavedCodec,
    },
}

/// Complete optimization result including winning scheme, diagnostics, and PCA summary.
#[derive(Debug, Clone)]
pub struct OptimizationResult {
    pub scheme: OptimizedScheme,
    pub stats: CodecBankStats,
    pub pca: PcaSummary,
    /// Exact encoded payload size in bytes for the winning scheme.
    pub encoded_bytes: usize,
    /// Exact encoded payload size in bytes for the best single ($K=1$) codec.
    pub best_single_bytes: usize,
    /// Index of the best single ($K=1$) codec in the candidate bank.
    pub best_single_index: usize,
    /// Net bytes saved over the best single codec (`best_single_bytes as isize - encoded_bytes as isize`).
    pub net_savings_bytes: isize,
    /// Interleaved trace if `scheme` is `OptimizedScheme::Interleaved`.
    pub trace: Option<InterleavedTrace>,
    /// Optional thermodynamic mixture encoded byte size for comparison.
    pub mixture_bytes: Option<usize>,
}

/// Joint codec subset, cyclic order, and interval optimizer.
pub struct InterleavedOptimizer;

impl InterleavedOptimizer {
    /// Jointly optimizes codec selection, cyclic ordering, and interval segmentation over
    /// a bank of compatible `AlphabetKind::Bytes` codecs.
    pub fn optimize_bytes(
        candidates: &[CompiledCodec],
        input: &[u8],
        config: &OptimizerConfig,
    ) -> Result<OptimizationResult, CodecError> {
        if candidates.is_empty() {
            return Err(CodecError::InvalidConfig(
                "InterleavedOptimizer requires at least 1 candidate codec",
            ));
        }
        let alpha = candidates[0].alphabet();
        if alpha != AlphabetKind::Bytes {
            return Err(CodecError::InvalidConfig(
                "optimize_bytes requires AlphabetKind::Bytes codecs",
            ));
        }
        for c in &candidates[1..] {
            if !alphabets_are_compatible(alpha, c.alphabet()) {
                return Err(CodecError::InvalidConfig(
                    "all candidate codecs must share the same input alphabet",
                ));
            }
        }
        let syms: Vec<u32> = input.iter().map(|&b| b as u32).collect();
        Self::optimize_symbols(candidates, &syms, input.len(), config)
    }

    /// Jointly optimizes codec selection, cyclic ordering, and interval segmentation over
    /// a bank of compatible symbol codecs (`Bytes`, `Utf8`, or `Tokens`).
    pub fn optimize_symbols(
        candidates: &[CompiledCodec],
        symbols: &[u32],
        total_bytes: usize,
        config: &OptimizerConfig,
    ) -> Result<OptimizationResult, CodecError> {
        let m = candidates.len();
        if m == 0 {
            return Err(CodecError::InvalidConfig(
                "InterleavedOptimizer requires at least 1 candidate codec",
            ));
        }
        let alpha = candidates[0].alphabet();
        for c in &candidates[1..] {
            if !alphabets_are_compatible(alpha, c.alphabet()) {
                return Err(CodecError::InvalidConfig(
                    "all candidate codecs must share the same input alphabet",
                ));
            }
        }
        if let Some(ref lz) = config.lz77 {
            lz.validate()?;
        }

        // Step 0: Accumulate per-symbol cost table & run PCA
        let table = CostTable::from_symbols(candidates, symbols, total_bytes)?;
        let pca = table.run_pca(&config.pca_config);
        let initial_stats = table.compute_stats(None);

        // Evaluate exact K = 1 baseline across all M candidates
        let eos = config.framing == Framing::EosDelimited;
        let mut best_single_idx = 0usize;
        let mut best_single_bytes = usize::MAX;
        for (i, c) in candidates.iter().enumerate() {
            let enc = if eos {
                c.encode_symbols_eos(symbols)?
            } else {
                c.encode_symbols(symbols)?
            };
            if enc.len() < best_single_bytes {
                best_single_bytes = enc.len();
                best_single_idx = i;
            }
        }

        let max_k = config.max_k.min(m);
        if max_k < 2 || symbols.is_empty() {
            return Ok(OptimizationResult {
                scheme: OptimizedScheme::Single {
                    codec_index: best_single_idx,
                    codec: candidates[best_single_idx].clone(),
                },
                stats: initial_stats,
                pca,
                encoded_bytes: best_single_bytes,
                best_single_bytes,
                best_single_index: best_single_idx,
                net_savings_bytes: 0,
                trace: None,
                mixture_bytes: None,
            });
        }

        // Stage 1: Candidate pre-filtering (M -> P)
        let shortlist =
            prefilter_candidates(&initial_stats, &pca, config.shortlist_size.max(max_k));

        // Stage 2: Subset selection (K = 2 exact pairwise; K >= 3 beam + 1-swap)
        let golomb_k_init = DEFAULT_LENGTH_GOLOMB_K;
        let mut best_subset: Vec<usize> = vec![best_single_idx];
        let mut best_est_bits = initial_stats.codecs[best_single_idx].total_bits;

        // K = 2 exact pairwise search over shortlist
        let mut top_k2: Vec<(Vec<usize>, f64)> = Vec::new();
        for a_i in 0..shortlist.len() {
            for b_i in (a_i + 1)..shortlist.len() {
                let pair = vec![shortlist[a_i], shortlist[b_i]];
                let (_, cost) = viterbi_subset_cost(&table.costs, &pair, golomb_k_init);
                top_k2.push((pair, cost));
            }
        }
        top_k2.sort_by(|a, b| a.1.total_cmp(&b.1));

        if let Some((ref pair, cost)) = top_k2.first() {
            if cost + config.multi_codec_meta_overhead_bits + config.min_gain_bits < best_est_bits {
                best_est_bits = *cost;
                best_subset = pair.clone();
            }
        }

        // K >= 3 forward beam search with O(N) lower-bound marginal gain pruning
        let beam_width = config.beam_width.max(1);
        let mut beam: Vec<(Vec<usize>, f64)> = top_k2.into_iter().take(beam_width).collect();

        for target_k in 3..=max_k {
            let mut next_beam: Vec<(Vec<usize>, f64)> = Vec::new();
            for (subset, current_cost) in &beam {
                // Precompute current per-symbol min cost across `subset`
                let n = table.num_symbols;
                let mut cur_min = vec![f64::INFINITY; n];
                for &c in subset {
                    let col = &table.costs[c];
                    for i in 0..n {
                        if col[i] < cur_min[i] {
                            cur_min[i] = col[i];
                        }
                    }
                }
                // Rank candidate additions by O(N) upper-bound marginal savings
                let mut scored_adds: Vec<(usize, f64)> = Vec::new();
                for &cand in &shortlist {
                    if subset.contains(&cand) {
                        continue;
                    }
                    let col = &table.costs[cand];
                    let mut gain = 0.0f64;
                    for i in 0..n {
                        let d = cur_min[i] - col[i];
                        if d > 0.0 {
                            gain += d;
                        }
                    }
                    if gain > config.min_gain_bits {
                        scored_adds.push((cand, gain));
                    }
                }
                scored_adds.sort_by(|a, b| b.1.total_cmp(&a.1));

                // Evaluate top promising expansions via Viterbi DP
                for (cand, _) in scored_adds.into_iter().take(beam_width * 2) {
                    let mut ext = subset.clone();
                    ext.push(cand);
                    ext.sort_unstable();
                    if next_beam.iter().any(|(s, _)| s == &ext) {
                        continue;
                    }
                    let (_, cost) = viterbi_subset_cost(&table.costs, &ext, golomb_k_init);
                    if cost + config.min_gain_bits < *current_cost {
                        next_beam.push((ext, cost));
                    }
                }
            }
            if next_beam.is_empty() {
                break;
            }
            next_beam.sort_by(|a, b| a.1.total_cmp(&b.1));
            next_beam.truncate(beam_width);

            if next_beam[0].1 + config.min_gain_bits < best_est_bits {
                best_est_bits = next_beam[0].1;
                best_subset = next_beam[0].0.clone();
                beam = next_beam;
            } else {
                // Early stopping: adding another codec did not clear min_gain_bits
                let _ = target_k;
                break;
            }
        }

        // 1-swap local search refinement on best_subset (if K >= 2)
        if best_subset.len() >= 2 {
            let mut improved = true;
            while improved {
                improved = false;
                for pos in 0..best_subset.len() {
                    let old_c = best_subset[pos];
                    for &cand in &shortlist {
                        if best_subset.contains(&cand) {
                            continue;
                        }
                        let mut trial = best_subset.clone();
                        trial[pos] = cand;
                        let (_, cost) = viterbi_subset_cost(&table.costs, &trial, golomb_k_init);
                        if cost + 1e-6 < best_est_bits {
                            best_est_bits = cost;
                            best_subset = trial;
                            improved = true;
                            break;
                        }
                    }
                    if improved {
                        break;
                    }
                    let _ = old_c;
                }
            }
        }

        if best_subset.len() < 2 {
            return Ok(OptimizationResult {
                scheme: OptimizedScheme::Single {
                    codec_index: best_single_idx,
                    codec: candidates[best_single_idx].clone(),
                },
                stats: initial_stats,
                pca,
                encoded_bytes: best_single_bytes,
                best_single_bytes,
                best_single_index: best_single_idx,
                net_savings_bytes: 0,
                trace: None,
                mixture_bytes: None,
            });
        }

        // Stage 3: Ordering or Transition Table Estimation
        let (initial_segs, _) = viterbi_subset_cost_routed(
            &table.costs,
            &best_subset,
            golomb_k_init,
            config.routing_mode,
        );
        let ordered_subset = if config.routing_mode.is_non_cyclic() {
            best_subset.clone()
        } else {
            optimize_cyclic_order(&best_subset, &initial_segs)
        };

        // Stage 4: Exact Viterbi re-pass + Golomb-k sweep (0..=16) + optional transition table
        let (refined_segs, _) = viterbi_subset_cost_routed(
            &table.costs,
            &ordered_subset,
            golomb_k_init,
            config.routing_mode,
        );
        let best_golomb_k = sweep_best_golomb_k(&refined_segs, ordered_subset.len());

        let transition_table = match config.routing_mode {
            InterleaveRoutingMode::NonCyclic {
                selector: MuxSelectorCoding::TransitionCoded,
            } => {
                let k = ordered_subset.len();
                let mut init_counts = vec![0usize; k];
                let mut trans_counts = vec![vec![0usize; k]; k];
                if let Some(first) = refined_segs.first() {
                    init_counts[first.local_idx] += 1;
                }
                for w in refined_segs.windows(2) {
                    if w[0].local_idx != w[1].local_idx {
                        trans_counts[w[0].local_idx][w[1].local_idx] += 1;
                    }
                }
                Some(MuxTransitionTable::from_counts(
                    k,
                    &init_counts,
                    &trans_counts,
                ))
            }
            _ => None,
        };

        let selected_codecs: Vec<CompiledCodec> = ordered_subset
            .iter()
            .map(|&idx| candidates[idx].clone())
            .collect();
        let ic_config = InterleavedConfig {
            framing: config.framing,
            context_policy: config.context_policy,
            length_golomb_k: best_golomb_k,
            lookahead_window: None,
            lz77: config.lz77,
            routing_mode: config.routing_mode,
            transition_table,
        };
        let ic = InterleavedCodec::new(selected_codecs.clone(), ic_config)?;
        let trace = ic.trace_symbols(symbols)?;
        let interleaved_bytes = trace.encoded_bytes;

        // Optional thermodynamic mixture comparison
        let mixture_bytes = if config.evaluate_mixture
            && selected_codecs
                .iter()
                .all(|c| matches!(c.strategy(), CodeStrategy::Range | CodeStrategy::Arithmetic))
        {
            let mix_cfg = ThermoMixConfig::new().with_framing(config.framing);
            ThermoMixedCodec::new(selected_codecs, mix_cfg)
                .ok()
                .and_then(|mc| {
                    if eos {
                        mc.encode_symbols_eos(symbols).ok().map(|b| b.len())
                    } else {
                        mc.encode_symbols(symbols).ok().map(|b| b.len())
                    }
                })
        } else {
            None
        };

        // Map trace segments back to original candidate indices for stats reporting
        let global_segs: Vec<InterleavedSegment> = trace
            .segments
            .iter()
            .map(|s| InterleavedSegment {
                codec_index: ordered_subset[s.codec_index],
                symbol_start: s.symbol_start,
                symbol_len: s.symbol_len,
                payload_bits: s.payload_bits,
                overhead_bits: s.overhead_bits,
            })
            .collect();
        let final_stats = table.compute_stats(Some(&global_segs));

        // Enforce Single-Codec Dominance Invariant (including meta overhead)
        let extra_bits = if config.multi_codec_meta_overhead_bits > 0.0 {
            config.multi_codec_meta_overhead_bits as usize
        } else {
            0
        };
        let meta_extra_bytes = extra_bits.div_ceil(8);
        if interleaved_bytes.saturating_add(meta_extra_bytes) < best_single_bytes {
            let net_savings_bytes = best_single_bytes as isize - interleaved_bytes as isize;
            Ok(OptimizationResult {
                scheme: OptimizedScheme::Interleaved {
                    codec_indices: ordered_subset,
                    codec: ic,
                },
                stats: final_stats,
                pca,
                encoded_bytes: interleaved_bytes,
                best_single_bytes,
                best_single_index: best_single_idx,
                net_savings_bytes,
                trace: Some(trace),
                mixture_bytes,
            })
        } else {
            Ok(OptimizationResult {
                scheme: OptimizedScheme::Single {
                    codec_index: best_single_idx,
                    codec: candidates[best_single_idx].clone(),
                },
                stats: initial_stats,
                pca,
                encoded_bytes: best_single_bytes,
                best_single_bytes,
                best_single_index: best_single_idx,
                net_savings_bytes: 0,
                trace: None,
                mixture_bytes,
            })
        }
    }
}

// ---------------------------------------------------------------------------
// Stage 1: Candidate Pre-Filtering (Generalists + Specialists + PCA Diversity)
// ---------------------------------------------------------------------------

fn prefilter_candidates(stats: &CodecBankStats, pca: &PcaSummary, limit: usize) -> Vec<usize> {
    let m = stats.codecs.len();
    if m <= limit {
        return (0..m).collect();
    }
    let mut picked: Vec<usize> = Vec::with_capacity(limit);
    let mut add = |idx: usize| {
        if !picked.contains(&idx) && picked.len() < limit {
            picked.push(idx);
        }
    };

    // 1. Top generalists by total_bits
    let mut by_total: Vec<usize> = (0..m).collect();
    by_total.sort_by(|&a, &b| {
        stats.codecs[a]
            .total_bits
            .total_cmp(&stats.codecs[b].total_bits)
    });
    for &idx in by_total.iter().take((limit / 3).max(2)) {
        add(idx);
    }

    // 2. Top specialists by unique_win_bits and oracle_wins
    let mut by_unique: Vec<usize> = (0..m).collect();
    by_unique.sort_by(|&a, &b| {
        stats.codecs[b]
            .unique_win_bits
            .total_cmp(&stats.codecs[a].unique_win_bits)
            .then_with(|| {
                stats.codecs[b]
                    .oracle_wins
                    .cmp(&stats.codecs[a].oracle_wins)
            })
    });
    for &idx in by_unique.iter().take((limit / 3).max(2)) {
        add(idx);
    }

    // 3. PCA loading extremal codecs (+/- along top PCs) for orthogonal regime coverage
    let rank = pca.rank().min(6);
    for r in 0..rank {
        let mut min_i = 0usize;
        let mut max_i = 0usize;
        for c in 1..m {
            if pca.codec_loadings[c][r] < pca.codec_loadings[min_i][r] {
                min_i = c;
            }
            if pca.codec_loadings[c][r] > pca.codec_loadings[max_i][r] {
                max_i = c;
            }
        }
        add(min_i);
        add(max_i);
    }

    // Fill any remaining slots by total_bits rank
    for &idx in &by_total {
        add(idx);
    }
    picked
}

// ---------------------------------------------------------------------------
// Fast Viterbi DP over a Candidate Subset
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy)]
struct Seg {
    local_idx: usize,
    start: usize,
    len: usize,
}

fn viterbi_subset_cost(all_costs: &[Vec<f64>], subset: &[usize], golomb_k: u8) -> (Vec<Seg>, f64) {
    viterbi_subset_cost_routed(all_costs, subset, golomb_k, InterleaveRoutingMode::Cyclic)
}

fn viterbi_subset_cost_routed(
    all_costs: &[Vec<f64>],
    subset: &[usize],
    golomb_k: u8,
    routing_mode: InterleaveRoutingMode,
) -> (Vec<Seg>, f64) {
    let k = subset.len();
    let n = if k > 0 { all_costs[subset[0]].len() } else { 0 };
    if k == 0 || n == 0 {
        return (Vec::new(), 0.0);
    }
    if k == 1 {
        let total: f64 = all_costs[subset[0]].iter().copied().sum();
        return (
            vec![Seg {
                local_idx: 0,
                start: 0,
                len: n,
            }],
            total,
        );
    }

    let is_non_cyclic = routing_mode.is_non_cyclic();
    let skip_cost = 1.0f64;
    let lambda = length_prefix_bits(32, golomb_k) as f64;
    let mut dp_prev = vec![0.0f64; k];
    let mut dp_curr = vec![0.0f64; k];
    let mut back = vec![0u8; n * k];

    for c in 0..k {
        let init_sel = if is_non_cyclic {
            truncated_binary_bits(c, k) as f64
        } else {
            (c as f64) * skip_cost
        };
        dp_prev[c] = init_sel + lambda + all_costs[subset[c]][0];
        back[c] = c as u8;
    }

    for i in 1..n {
        let row_off = i * k;
        for c in 0..k {
            let mut best_cost = dp_prev[c];
            let mut best_p = c;
            for p in 0..k {
                if p == c {
                    continue;
                }
                let sel_cost = if is_non_cyclic {
                    let slot = if c < p { c } else { c - 1 };
                    truncated_binary_bits(slot, k - 1) as f64
                } else {
                    let skips = (c + k - p - 1) % k;
                    (skips as f64) * skip_cost
                };
                let cand = dp_prev[p] + lambda + sel_cost;
                if cand < best_cost {
                    best_cost = cand;
                    best_p = p;
                }
            }
            dp_curr[c] = best_cost + all_costs[subset[c]][i];
            back[row_off + c] = best_p as u8;
        }
        core::mem::swap(&mut dp_prev, &mut dp_curr);
    }

    let mut best_last = 0usize;
    for c in 1..k {
        if dp_prev[c] < dp_prev[best_last] {
            best_last = c;
        }
    }

    // Backtrack
    let mut assign = vec![0usize; n];
    let mut cur = best_last;
    for i in (0..n).rev() {
        assign[i] = cur;
        cur = back[i * k + cur] as usize;
    }

    // Coalesce contiguous runs
    let mut segs: Vec<Seg> = Vec::new();
    let mut start = 0usize;
    while start < n {
        let c = assign[start];
        let mut end = start + 1;
        while end < n && assign[end] == c {
            end += 1;
        }
        segs.push(Seg {
            local_idx: c,
            start,
            len: end - start,
        });
        start = end;
    }

    // Exact segment cost (payload + exact skip bits + exact length prefixes)
    let mut total = 0.0f64;
    let mut cycle = 0usize;
    for seg in &segs {
        let skips = (seg.local_idx + k - cycle) % k;
        total += skips as f64;
        total += length_prefix_bits(seg.len, golomb_k) as f64;
        let col = &all_costs[subset[seg.local_idx]];
        for i in seg.start..seg.start + seg.len {
            total += col[i];
        }
        cycle = (seg.local_idx + 1) % k;
    }

    (segs, total)
}

// ---------------------------------------------------------------------------
// Stage 3: Cyclic Ordering Optimization
// ---------------------------------------------------------------------------

/// Optimizes the cyclic ordering $\pi$ of `subset` to minimize skip bits over the
/// transition matrix $T_{u,v}$ induced by `segs`.
///
/// - For $K \le 8$: exact search over all $(K-1)!$ distinct cycles, rotated so the
///   first segment's codec sits at slot `0` (zero initial skip bits).
/// - For $K > 8$: greedy nearest-successor + 2-opt local swap refinement.
fn optimize_cyclic_order(subset: &[usize], segs: &[Seg]) -> Vec<usize> {
    let k = subset.len();
    if k <= 2 || segs.is_empty() {
        // For K == 2, put the starting segment's codec at index 0 to avoid a 1-bit initial skip
        if k == 2 && !segs.is_empty() && segs[0].local_idx == 1 {
            return vec![subset[1], subset[0]];
        }
        return subset.to_vec();
    }

    // Build K x K transition count matrix
    let mut trans = vec![0usize; k * k];
    for w in segs.windows(2) {
        let u = w[0].local_idx;
        let v = w[1].local_idx;
        if u != v {
            trans[u * k + v] += 1;
        }
    }
    let start_codec = segs[0].local_idx;

    let eval_perm = |order: &[usize]| -> usize {
        // pos[old_local_idx] = new cyclic position
        let mut pos = vec![0usize; k];
        for (slot, &old) in order.iter().enumerate() {
            pos[old] = slot;
        }
        let mut cost = pos[start_codec]; // initial skip bits before first segment
        for u in 0..k {
            for v in 0..k {
                let cnt = trans[u * k + v];
                if cnt > 0 {
                    let skips = (pos[v] + k - pos[u] - 1) % k;
                    cost += cnt * skips;
                }
            }
        }
        cost
    };

    let best_order = if k <= 8 {
        // Exact search fixing slot 0 = start_codec and permuting the remaining K - 1 elements
        let mut rest: Vec<usize> = (0..k).filter(|&x| x != start_codec).collect();
        let mut best_perm = Vec::with_capacity(k);
        best_perm.push(start_codec);
        best_perm.extend_from_slice(&rest);
        let mut best_cost = eval_perm(&best_perm);

        // Heap's algorithm over `rest`
        let m = rest.len();
        let mut c_state = vec![0usize; m];
        let mut i = 0usize;
        while i < m {
            if c_state[i] < i {
                if i.is_multiple_of(2) {
                    rest.swap(0, i);
                } else {
                    rest.swap(c_state[i], i);
                }
                let mut cand = Vec::with_capacity(k);
                cand.push(start_codec);
                cand.extend_from_slice(&rest);
                let cost = eval_perm(&cand);
                if cost < best_cost {
                    best_cost = cost;
                    best_perm = cand;
                }
                c_state[i] += 1;
                i = 0;
            } else {
                c_state[i] = 0;
                i += 1;
            }
        }
        best_perm
    } else {
        // Greedy highest-transition-successor + 2-opt refinement
        let mut order = Vec::with_capacity(k);
        let mut used = vec![false; k];
        order.push(start_codec);
        used[start_codec] = true;
        while order.len() < k {
            let last = *order.last().unwrap();
            let mut best_next = 0usize;
            let mut best_w = 0usize;
            let mut found = false;
            for cand in 0..k {
                if !used[cand] && (!found || trans[last * k + cand] > best_w) {
                    best_w = trans[last * k + cand];
                    best_next = cand;
                    found = true;
                }
            }
            order.push(best_next);
            used[best_next] = true;
        }
        let mut best_cost = eval_perm(&order);
        let mut improved = true;
        while improved {
            improved = false;
            for a in 1..k {
                for b in (a + 1)..k {
                    order.swap(a, b);
                    let cost = eval_perm(&order);
                    if cost < best_cost {
                        best_cost = cost;
                        improved = true;
                    } else {
                        order.swap(a, b);
                    }
                }
            }
        }
        order
    };

    best_order.into_iter().map(|old| subset[old]).collect()
}

// ---------------------------------------------------------------------------
// Stage 4: Exact Exp-Golomb k Sweep
// ---------------------------------------------------------------------------

fn sweep_best_golomb_k(segs: &[Seg], k_codecs: usize) -> u8 {
    if segs.is_empty() {
        return DEFAULT_LENGTH_GOLOMB_K;
    }
    let mut best_k = DEFAULT_LENGTH_GOLOMB_K;
    let mut best_bits = usize::MAX;
    for gk in 0..=MAX_LENGTH_GOLOMB_K {
        let mut bits = 0usize;
        let mut cycle = 0usize;
        for seg in segs {
            let skips = (seg.local_idx + k_codecs - cycle) % k_codecs;
            bits += skips;
            bits += length_prefix_bits(seg.len, gk);
            cycle = (seg.local_idx + 1) % k_codecs;
        }
        if bits < best_bits {
            best_bits = bits;
            best_k = gk;
        }
    }
    best_k
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::codec::CodecConfig;
    use crate::model::{MarkovConfig, MarkovTrainer};

    fn train_range(corpus: &[u8]) -> CompiledCodec {
        let mut tr = MarkovTrainer::new(MarkovConfig::bytes(2)).unwrap();
        tr.feed_bytes(corpus);
        let model = tr.build().unwrap();
        CompiledCodec::compile(&model, CodecConfig::range()).unwrap()
    }

    #[test]
    fn optimizer_selects_complementary_pair_and_beats_single_codec() {
        let prose = b"The quick brown fox jumps over the lazy dog in the quiet meadow. ".repeat(40);
        let json = b"{\"service\":\"edge\",\"region\":\"us-east-1\",\"status\":200,\"ok\":true}\n"
            .repeat(40);
        let rust = b"pub fn compute(x: usize, y: usize) -> Result<usize, Error> { Ok(x + y) }\n"
            .repeat(40);
        let noise: Vec<u8> = (0..2048).map(|i| ((i * 73 + 19) % 256) as u8).collect();

        let candidates = vec![
            train_range(&noise),
            train_range(&prose),
            train_range(&json),
            train_range(&rust),
            train_range(&prose), // duplicate
        ];

        // Mixed document alternating prose, json, and rust
        let mut doc = Vec::new();
        for _ in 0..4 {
            doc.extend_from_slice(&prose[..180]);
            doc.extend_from_slice(&json[..180]);
            doc.extend_from_slice(&rust[..180]);
        }

        let cfg = OptimizerConfig {
            max_k: 3,
            evaluate_mixture: true,
            ..OptimizerConfig::default()
        };
        let res = InterleavedOptimizer::optimize_bytes(&candidates, &doc, &cfg).unwrap();
        assert!(
            matches!(res.scheme, OptimizedScheme::Interleaved { .. }),
            "expected Interleaved scheme to beat single codec"
        );
        assert!(res.encoded_bytes < res.best_single_bytes);
        assert!(res.net_savings_bytes > 0);
        assert!(res.mixture_bytes.is_some());

        // Verify exact bit-for-bit round-trip of winning scheme
        if let OptimizedScheme::Interleaved { ref codec, .. } = res.scheme {
            let enc = codec.encode_bytes(&doc).unwrap();
            let dec = codec.decode_bytes_exact(&enc, doc.len()).unwrap();
            assert_eq!(dec, doc);
        }
    }

    #[test]
    fn orthogonal_lz77_interleaved_roundtrip_and_compression() {
        let prose = b"The quick brown fox jumps over the lazy dog in the quiet meadow. ".repeat(30);
        let json = b"{\"service\":\"edge\",\"region\":\"us-east-1\",\"status\":200,\"ok\":true}\n"
            .repeat(30);
        let c0 = train_range(&prose);
        let c1 = train_range(&json);

        let mut doc = Vec::new();
        for _ in 0..5 {
            doc.extend_from_slice(&prose[..160]);
            doc.extend_from_slice(&json[..160]);
        }

        let ic_plain =
            InterleavedCodec::new(vec![c0.clone(), c1.clone()], InterleavedConfig::new()).unwrap();
        let ic_lz77 = InterleavedCodec::new(
            vec![c0, c1],
            InterleavedConfig::new().with_lz77(Some(Lz77Config::default())),
        )
        .unwrap();

        let enc_plain = ic_plain.encode_bytes(&doc).unwrap();
        let enc_lz77 = ic_lz77.encode_bytes(&doc).unwrap();
        let dec_lz77 = ic_lz77.decode_bytes_exact(&enc_lz77, doc.len()).unwrap();
        assert_eq!(dec_lz77, doc);

        // EOS framing roundtrip
        let enc_eos = ic_lz77.encode_bytes_eos(&doc).unwrap();
        let dec_eos = ic_lz77.decode_bytes_eos(&enc_eos).unwrap();
        assert_eq!(dec_eos, doc);

        // .ecic v2 serialization roundtrip
        let blob = ic_lz77.to_bytes();
        let loaded = InterleavedCodec::from_bytes(&blob).unwrap();
        assert_eq!(loaded.config().lz77, Some(Lz77Config::default()));
        let dec_loaded = loaded.decode_bytes_eos(&enc_eos).unwrap();
        assert_eq!(dec_loaded, doc);

        // On repetitive mixed input, orthogonal LZ77 should compress strictly smaller!
        assert!(
            enc_lz77.len() < enc_plain.len(),
            "expected orthogonal LZ77 ({} B) < plain interleaved ({} B)",
            enc_lz77.len(),
            enc_plain.len()
        );
    }
}
