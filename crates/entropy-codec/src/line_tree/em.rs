//! PPM codec training, fast per-line surprisal scoring, and Hard/Soft EM refinement.

use crate::alphabet::AlphabetKind;
use crate::analysis::log2_f64;
use crate::codec::{CodecConfig, CompiledCodec, Framing};
use crate::error::CodecError;
use crate::line_tree::seed::Rng64;
use crate::model::{MarkovConfig, MarkovTrainer, SmoothingStrategy};
use alloc::vec;
use alloc::vec::Vec;

/// EM refinement mode for cluster codec training.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum EmRefinementMode {
    /// Hard winner-take-all assignment each iteration.
    Hard,
    /// Soft Boltzmann responsibilities with temperature `T`, hardened on final pass.
    Soft { temperature: f64 },
}

impl Default for EmRefinementMode {
    fn default() -> Self {
        Self::Hard
    }
}

/// Configuration for per-node PPM codec training and EM refinement.
#[derive(Debug, Clone)]
pub struct PpmEmConfig {
    pub order: usize,
    pub max_states: usize,
    pub min_context_count: u64,
    pub smoothing: SmoothingStrategy,
    pub cdf_bits: u8,
    pub mode: EmRefinementMode,
    pub max_iters: usize,
    pub reassign_tol: f64,
    pub use_cluster_prior: bool,
    pub min_cluster_records: usize,
    pub train_sample_cap: usize,
    /// Maximum total bytes fed into `MarkovTrainer` per codec (default: 2 MiB).
    pub max_train_bytes: usize,
    pub threads: usize,
    pub seed: u64,
}

impl Default for PpmEmConfig {
    fn default() -> Self {
        Self {
            order: 3,
            max_states: 1024,
            min_context_count: 4,
            smoothing: SmoothingStrategy::WittenBell,
            cdf_bits: 14,
            mode: EmRefinementMode::Hard,
            max_iters: 8,
            reassign_tol: 0.005,
            use_cluster_prior: true,
            min_cluster_records: 64,
            train_sample_cap: 20_000,
            max_train_bytes: 2 * 1024 * 1024,
            threads: 1,
            seed: 42,
        }
    }
}

/// Result of EM refinement for a node split.
#[derive(Debug, Clone)]
pub struct EmSplitResult {
    pub codecs: Vec<CompiledCodec>,
    pub assignments: Vec<usize>,
    pub line_bits: Vec<f64>,
    pub iterations: usize,
    pub final_reassigned_frac: f64,
    pub total_data_bits: f64,
    pub routing_bits: f64,
}

/// Exact fractional surprisal (in bits) of a single line under a compiled byte codec.
#[inline]
pub fn line_surprisal_bits(codec: &CompiledCodec, line: &[u8]) -> Result<f64, CodecError> {
    let mut state = 0u32;
    let mut bits = 0.0f64;
    for &b in line {
        let (s_bits, next_state) = codec.symbol_surprisal(state, b as u32)?;
        bits += s_bits;
        state = next_state;
    }
    if codec.framing() == Framing::EosDelimited {
        bits += codec.eos_surprisal(state)?;
    }
    Ok(bits)
}

/// Trains a single byte-level PPM-style `CompiledCodec` on a slice of lines.
pub fn train_ppm_codec<'a, I>(lines: I, cfg: &PpmEmConfig) -> Result<CompiledCodec, CodecError>
where
    I: IntoIterator<Item = &'a [u8]>,
{
    let markov_cfg = MarkovConfig {
        alphabet: AlphabetKind::Bytes,
        order: cfg.order,
        max_states: cfg.max_states,
        min_context_count: cfg.min_context_count,
        max_symbols_per_state: 256,
        smoothing: cfg.smoothing,
    };
    let mut trainer = MarkovTrainer::new(markov_cfg)?;
    let mut fed_any = false;
    let mut fed_bytes = 0usize;
    let byte_cap = cfg.max_train_bytes.max(4096);
    for line in lines {
        if fed_any && fed_bytes >= byte_cap {
            break;
        }
        let take = if fed_any {
            line.len().min(byte_cap.saturating_sub(fed_bytes))
        } else {
            line.len().min(byte_cap)
        };
        trainer.feed_bytes(&line[..take]);
        fed_bytes += take;
        fed_any = true;
    }
    if !fed_any || trainer.total_symbols() == 0 {
        trainer.feed_bytes(b" ");
    }
    let model = trainer.build()?;
    let codec_cfg = CodecConfig::range()
        .with_framing(Framing::EosDelimited)
        .with_cdf_bits(cfg.cdf_bits);
    CompiledCodec::compile(&model, codec_cfg)
}

/// Trains a weighted byte-level PPM-style `CompiledCodec` (used by Soft EM).
pub fn train_ppm_codec_weighted(
    lines: &[Vec<u8>],
    weights: &[f64],
    cfg: &PpmEmConfig,
) -> Result<CompiledCodec, CodecError> {
    let markov_cfg = MarkovConfig {
        alphabet: AlphabetKind::Bytes,
        order: cfg.order,
        max_states: cfg.max_states,
        min_context_count: cfg.min_context_count,
        max_symbols_per_state: 256,
        smoothing: cfg.smoothing,
    };
    let mut trainer = MarkovTrainer::new(markov_cfg)?;
    let mut fed_any = false;
    let mut fed_bytes = 0usize;
    let byte_cap = cfg.max_train_bytes.max(4096);
    let mut w_buf: Vec<f64> = Vec::new();
    for (line, &w) in lines.iter().zip(weights.iter()) {
        if w <= 1e-4 {
            continue;
        }
        if fed_any && fed_bytes >= byte_cap {
            break;
        }
        let take = line.len().min(byte_cap.saturating_sub(fed_bytes).max(1));
        w_buf.clear();
        w_buf.resize(take, w);
        trainer.feed_bytes_weighted(&line[..take], &w_buf);
        fed_bytes += take;
        fed_any = true;
    }
    if !fed_any || trainer.total_symbols() == 0 {
        trainer.feed_bytes(b" ");
    }
    let model = trainer.build()?;
    let codec_cfg = CodecConfig::range()
        .with_framing(Framing::EosDelimited)
        .with_cdf_bits(cfg.cdf_bits);
    CompiledCodec::compile(&model, codec_cfg)
}

/// Computes routing entropy bits $R = \sum_k |S_k| (-\log_2(|S_k|/N))$.
pub fn compute_routing_bits(counts: &[usize], total: usize) -> f64 {
    if total == 0 {
        return 0.0;
    }
    let n = total as f64;
    let mut r = 0.0f64;
    for &c in counts {
        if c > 0 {
            let p = (c as f64) / n;
            r += (c as f64) * (-log2_f64(p));
        }
    }
    r
}

/// Scores a slice of lines against a single codec, parallelized across `threads` when `std` is enabled.
pub fn score_single_codec(
    lines: &[Vec<u8>],
    codec: &CompiledCodec,
    threads: usize,
) -> Result<Vec<f64>, CodecError> {
    #[cfg(feature = "std")]
    if threads > 1 && lines.len() >= 256 {
        let num_chunks = threads.min(lines.len() / 64).max(1);
        let chunk_size = (lines.len() + num_chunks - 1) / num_chunks;
        let partials: Vec<Result<Vec<f64>, CodecError>> = std::thread::scope(|s| {
            let handles: Vec<_> = lines
                .chunks(chunk_size)
                .map(|chunk| {
                    s.spawn(move || {
                        let mut out = Vec::with_capacity(chunk.len());
                        for line in chunk {
                            out.push(line_surprisal_bits(codec, line)?);
                        }
                        Ok(out)
                    })
                })
                .collect();
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });
        let mut all = Vec::with_capacity(lines.len());
        for p in partials {
            all.extend_from_slice(&p?);
        }
        return Ok(all);
    }
    #[cfg(not(feature = "std"))]
    let _ = threads;
    let mut out = Vec::with_capacity(lines.len());
    for line in lines {
        out.push(line_surprisal_bits(codec, line)?);
    }
    Ok(out)
}

/// Refines clusters over `lines` starting from pre-trained `seed_codecs` (e.g., trained on a
/// smaller seed sample). Runs an initial E-step to assign `lines`, retrains the K codecs on the
/// full EM working set, and then runs iterative EM refinement.
pub fn refine_from_seed_codecs(
    lines: &[Vec<u8>],
    seed_codecs: Vec<CompiledCodec>,
    cfg: &PpmEmConfig,
) -> Result<Option<EmSplitResult>, CodecError> {
    if lines.len() < 2 || seed_codecs.len() < 2 {
        return Ok(None);
    }
    let k = seed_codecs.len();
    let uniform_priors = vec![0.0f64; k];
    let (init_assign, _, _) = score_e_step(
        lines,
        &seed_codecs,
        &uniform_priors,
        EmRefinementMode::Hard,
        cfg.threads,
    )?;
    // Retrain codecs on the EM working set before entering the EM loop so iter 1
    // scores against full-sample codecs instead of the tiny seed-sample codecs.
    let mut rng = Rng64::new(cfg.seed);
    let retrained = train_cluster_codecs(lines, &init_assign, k, cfg, &mut rng)?;
    if retrained.len() < 2 {
        return Ok(None);
    }
    refine_clusters_em_with_codecs(lines, &init_assign, retrained, cfg)
}

/// Refines `initial_assignments` over `lines` using Hard or Soft EM with PPM codecs.
pub fn refine_clusters_em(
    lines: &[Vec<u8>],
    initial_assignments: &[usize],
    num_initial_clusters: usize,
    cfg: &PpmEmConfig,
) -> Result<Option<EmSplitResult>, CodecError> {
    let n = lines.len();
    if n < 2 || num_initial_clusters < 2 {
        return Ok(None);
    }

    let mut rng = Rng64::new(cfg.seed);
    let codecs = train_cluster_codecs(
        lines,
        initial_assignments,
        num_initial_clusters,
        cfg,
        &mut rng,
    )?;
    if codecs.len() < 2 {
        return Ok(None);
    }
    refine_clusters_em_with_codecs(lines, initial_assignments, codecs, cfg)
}

fn refine_clusters_em_with_codecs(
    lines: &[Vec<u8>],
    initial_assignments: &[usize],
    mut codecs: Vec<CompiledCodec>,
    cfg: &PpmEmConfig,
) -> Result<Option<EmSplitResult>, CodecError> {
    let n = lines.len();
    if n < 2 || codecs.len() < 2 {
        return Ok(None);
    }

    let mut rng = Rng64::new(cfg.seed);
    let mut assign = initial_assignments.to_vec();
    let mut k = codecs.len();

    let mut best_obj = f64::INFINITY;
    let mut best_codecs = codecs.clone();
    let mut best_assign = assign.clone();
    let mut best_line_bits = vec![0.0f64; n];
    let mut best_data_bits = f64::INFINITY;
    let mut best_routing_bits = 0.0f64;
    let mut iters_run = 0usize;
    let mut last_reassigned_frac = 1.0f64;
    let mut stagnant_iters = 0usize;

    let mut prev_obj = f64::INFINITY;

    for iter in 1..=cfg.max_iters.max(1) {
        iters_run = iter;

        // Compute cluster counts & priors.
        let mut counts = vec![0usize; k];
        for &a in &assign {
            if a < k {
                counts[a] += 1;
            }
        }
        let priors: Vec<f64> = counts
            .iter()
            .map(|&c| {
                if cfg.use_cluster_prior && c > 0 {
                    -log2_f64((c as f64) / (n as f64))
                } else {
                    0.0
                }
            })
            .collect();

        // E-step: score all lines against all K codecs.
        let (new_assign, new_bits, soft_weights) =
            score_e_step(lines, &codecs, &priors, cfg.mode, cfg.threads)?;

        let mut reassigned = 0usize;
        let mut new_counts = vec![0usize; k];
        let mut data_bits = 0.0f64;
        for i in 0..n {
            if new_assign[i] != assign[i] {
                reassigned += 1;
            }
            new_counts[new_assign[i]] += 1;
            data_bits += new_bits[i];
        }
        last_reassigned_frac = (reassigned as f64) / (n as f64);

        // Starvation pruning.
        let surviving: Vec<usize> = (0..k)
            .filter(|&c| new_counts[c] >= cfg.min_cluster_records.max(1))
            .collect();
        if surviving.len() < 2 {
            // If we already have a valid checkpoint from an earlier iteration, return it;
            // otherwise abort the split.
            if best_obj.is_finite() {
                break;
            }
            return Ok(None);
        }

        let mut cur_assign = new_assign;
        let mut cur_bits = new_bits;
        let mut cur_counts = new_counts;
        let mut cur_codecs = codecs;
        let mut cur_soft = soft_weights;

        if surviving.len() < k {
            // Drop starved clusters and re-score with surviving codecs only.
            let kept_codecs: Vec<CompiledCodec> =
                surviving.iter().map(|&c| cur_codecs[c].clone()).collect();
            k = kept_codecs.len();
            let uniform_priors = vec![0.0f64; k];
            let (a2, b2, s2) =
                score_e_step(lines, &kept_codecs, &uniform_priors, cfg.mode, cfg.threads)?;
            cur_assign = a2;
            cur_bits = b2;
            cur_soft = s2;
            cur_codecs = kept_codecs;
            cur_counts = vec![0usize; k];
            data_bits = 0.0;
            for i in 0..n {
                cur_counts[cur_assign[i]] += 1;
                data_bits += cur_bits[i];
            }
            if cur_counts
                .iter()
                .filter(|&&c| c >= cfg.min_cluster_records.max(1))
                .count()
                < 2
            {
                if best_obj.is_finite() {
                    break;
                }
                return Ok(None);
            }
        }

        let routing_bits = compute_routing_bits(&cur_counts, n);
        let obj = data_bits
            + if cfg.use_cluster_prior {
                routing_bits
            } else {
                0.0
            };

        if obj < best_obj {
            best_obj = obj;
            best_codecs = cur_codecs.clone();
            best_assign = cur_assign.clone();
            best_line_bits = cur_bits.clone();
            best_data_bits = data_bits;
            best_routing_bits = routing_bits;
        }

        let rel_imp = if prev_obj.is_finite() && prev_obj > 0.0 {
            (prev_obj - obj) / prev_obj
        } else {
            1.0
        };
        if rel_imp < 1e-4 {
            stagnant_iters += 1;
        } else {
            stagnant_iters = 0;
        }
        prev_obj = obj;
        assign = cur_assign;

        if iter == cfg.max_iters
            || (iter > 1 && last_reassigned_frac < cfg.reassign_tol)
            || stagnant_iters >= 2
        {
            // Retrain final codecs on best assignments so returned codecs match assignments.
            if let Ok(retrained) =
                train_cluster_codecs(lines, &best_assign, best_codecs.len(), cfg, &mut rng)
            {
                if retrained.len() == best_codecs.len() {
                    // Re-evaluate final bits with retrained codecs.
                    let mut final_counts = vec![0usize; retrained.len()];
                    for &a in &best_assign {
                        final_counts[a] += 1;
                    }
                    let final_priors: Vec<f64> = final_counts
                        .iter()
                        .map(|&c| {
                            if cfg.use_cluster_prior && c > 0 {
                                -log2_f64((c as f64) / (n as f64))
                            } else {
                                0.0
                            }
                        })
                        .collect();
                    let (fa, fb, _) = score_e_step(
                        lines,
                        &retrained,
                        &final_priors,
                        EmRefinementMode::Hard,
                        cfg.threads,
                    )?;
                    let mut fc = vec![0usize; retrained.len()];
                    let mut fdb = 0.0f64;
                    for i in 0..n {
                        fc[fa[i]] += 1;
                        fdb += fb[i];
                    }
                    let frb = compute_routing_bits(&fc, n);
                    let fobj = fdb + if cfg.use_cluster_prior { frb } else { 0.0 };
                    if fobj <= best_obj && fc.iter().all(|&c| c >= cfg.min_cluster_records.max(1)) {
                        best_codecs = retrained;
                        best_assign = fa;
                        best_line_bits = fb;
                        best_data_bits = fdb;
                        best_routing_bits = frb;
                    }
                }
            }
            break;
        }

        // M-step: retrain K codecs for next iteration.
        codecs = match cfg.mode {
            EmRefinementMode::Hard => train_cluster_codecs(lines, &assign, k, cfg, &mut rng)?,
            EmRefinementMode::Soft { .. } => {
                if let Some(ref sw) = cur_soft {
                    train_cluster_codecs_soft(lines, sw, k, cfg)?
                } else {
                    train_cluster_codecs(lines, &assign, k, cfg, &mut rng)?
                }
            }
        };
    }

    Ok(Some(EmSplitResult {
        codecs: best_codecs,
        assignments: best_assign,
        line_bits: best_line_bits,
        iterations: iters_run,
        final_reassigned_frac: last_reassigned_frac,
        total_data_bits: best_data_bits,
        routing_bits: best_routing_bits,
    }))
}

pub fn train_cluster_codecs(
    lines: &[Vec<u8>],
    assign: &[usize],
    k: usize,
    cfg: &PpmEmConfig,
    rng: &mut Rng64,
) -> Result<Vec<CompiledCodec>, CodecError> {
    let mut buckets: Vec<Vec<usize>> = vec![Vec::new(); k];
    for (i, &c) in assign.iter().enumerate() {
        if c < k {
            buckets[c].push(i);
        }
    }
    let sampled_buckets: Vec<Vec<usize>> = buckets
        .into_iter()
        .filter(|b| !b.is_empty())
        .map(|b| {
            if b.len() > cfg.train_sample_cap {
                let idxs = rng.sample_indices_sorted(b.len(), cfg.train_sample_cap);
                idxs.into_iter().map(|j| b[j]).collect()
            } else {
                b
            }
        })
        .collect();

    #[cfg(feature = "std")]
    if cfg.threads > 1 && sampled_buckets.len() > 1 {
        let results: Vec<Result<CompiledCodec, CodecError>> = std::thread::scope(|s| {
            let handles: Vec<_> = sampled_buckets
                .iter()
                .map(|bucket| {
                    s.spawn(move || {
                        train_ppm_codec(bucket.iter().map(|&i| lines[i].as_slice()), cfg)
                    })
                })
                .collect();
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });
        return results.into_iter().collect();
    }

    let mut out = Vec::with_capacity(sampled_buckets.len());
    for bucket in &sampled_buckets {
        out.push(train_ppm_codec(
            bucket.iter().map(|&i| lines[i].as_slice()),
            cfg,
        )?);
    }
    Ok(out)
}

fn train_cluster_codecs_soft(
    lines: &[Vec<u8>],
    weights_by_cluster: &[Vec<f64>],
    k: usize,
    cfg: &PpmEmConfig,
) -> Result<Vec<CompiledCodec>, CodecError> {
    #[cfg(feature = "std")]
    if cfg.threads > 1 && k > 1 {
        let results: Vec<Result<CompiledCodec, CodecError>> = std::thread::scope(|s| {
            let handles: Vec<_> = (0..k)
                .map(|c| {
                    let w = &weights_by_cluster[c];
                    s.spawn(move || train_ppm_codec_weighted(lines, w, cfg))
                })
                .collect();
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });
        return results.into_iter().collect();
    }

    let mut out = Vec::with_capacity(k);
    for c in 0..k {
        out.push(train_ppm_codec_weighted(
            lines,
            &weights_by_cluster[c],
            cfg,
        )?);
    }
    Ok(out)
}

#[inline]
fn exp_approx_f64(x: f64) -> f64 {
    #[cfg(feature = "std")]
    {
        x.exp()
    }
    #[cfg(not(feature = "std"))]
    {
        // Range-reduced Taylor series for no_std fallback.
        if x < -60.0 {
            return 0.0;
        }
        let mut term = 1.0f64;
        let mut sum = 1.0f64;
        for i in 1..20 {
            term *= x / (i as f64);
            sum += term;
        }
        sum.max(0.0)
    }
}

fn score_e_step_slice(
    lines: &[Vec<u8>],
    codecs: &[CompiledCodec],
    priors: &[f64],
    mode: EmRefinementMode,
) -> Result<(Vec<usize>, Vec<f64>, Option<Vec<Vec<f64>>>), CodecError> {
    let n = lines.len();
    let k = codecs.len();
    let mut assign = Vec::with_capacity(n);
    let mut bits = Vec::with_capacity(n);
    let mut soft = match mode {
        EmRefinementMode::Hard => None,
        EmRefinementMode::Soft { .. } => Some(vec![vec![0.0f64; n]; k]),
    };

    let mut scores = vec![0.0f64; k];
    let mut raw_bits = vec![0.0f64; k];

    for (i, line) in lines.iter().enumerate() {
        let mut best_k = 0usize;
        let mut best_score = f64::INFINITY;
        for c in 0..k {
            let b = line_surprisal_bits(&codecs[c], line)?;
            let sc = b + priors[c];
            raw_bits[c] = b;
            scores[c] = sc;
            if sc < best_score {
                best_score = sc;
                best_k = c;
            }
        }
        assign.push(best_k);
        bits.push(raw_bits[best_k]);

        if let (EmRefinementMode::Soft { temperature }, Some(ref mut sw)) = (mode, &mut soft) {
            let t = temperature.max(1e-3);
            let mut sum_e = 0.0f64;
            let mut exps = [0.0f64; 16];
            for c in 0..k {
                let e = exp_approx_f64(-(scores[c] - best_score) / t);
                if c < 16 {
                    exps[c] = e;
                }
                sum_e += e;
            }
            let inv = if sum_e > 0.0 {
                1.0 / sum_e
            } else {
                1.0 / (k as f64)
            };
            for c in 0..k {
                let e = if c < 16 {
                    exps[c]
                } else {
                    exp_approx_f64(-(scores[c] - best_score) / t)
                };
                sw[c][i] = e * inv;
            }
        }
    }

    Ok((assign, bits, soft))
}

/// Scores every line against all `codecs`, parallelized across threads when `std` is enabled.
pub fn score_e_step(
    lines: &[Vec<u8>],
    codecs: &[CompiledCodec],
    priors: &[f64],
    mode: EmRefinementMode,
    threads: usize,
) -> Result<(Vec<usize>, Vec<f64>, Option<Vec<Vec<f64>>>), CodecError> {
    #[cfg(feature = "std")]
    if threads > 1 && lines.len() >= 256 {
        let num_chunks = threads.min(lines.len() / 64).max(1);
        let chunk_size = (lines.len() + num_chunks - 1) / num_chunks;
        let partials: Vec<Result<(Vec<usize>, Vec<f64>, Option<Vec<Vec<f64>>>), CodecError>> =
            std::thread::scope(|s| {
                let handles: Vec<_> = lines
                    .chunks(chunk_size)
                    .map(|chunk| s.spawn(move || score_e_step_slice(chunk, codecs, priors, mode)))
                    .collect();
                handles.into_iter().map(|h| h.join().unwrap()).collect()
            });

        let mut assign = Vec::with_capacity(lines.len());
        let mut bits = Vec::with_capacity(lines.len());
        let k = codecs.len();
        let mut soft = match mode {
            EmRefinementMode::Hard => None,
            EmRefinementMode::Soft { .. } => Some(vec![Vec::with_capacity(lines.len()); k]),
        };
        for p in partials {
            let (a, b, sw_opt) = p?;
            assign.extend_from_slice(&a);
            bits.extend_from_slice(&b);
            if let (Some(ref mut dst), Some(src)) = (&mut soft, sw_opt) {
                for c in 0..k {
                    dst[c].extend_from_slice(&src[c]);
                }
            }
        }
        return Ok((assign, bits, soft));
    }

    #[cfg(not(feature = "std"))]
    let _ = threads;
    score_e_step_slice(lines, codecs, priors, mode)
}
