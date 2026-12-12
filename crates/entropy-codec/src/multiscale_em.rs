//! Nested Multiscale EM Codec Derivation (`Tier 1: Language/Format` -> `Tier 2: Topical` -> `Tier 3: Opt-In Neural`).
//!
//! Decomposes heterogeneous corpus codec discovery into sequential, independently
//! parameterized EM phases:
//! 1. **Phase 1 — Language & Format Basis (`n = 2..3`)**: Discovers a compact, low-order
//!    orthogonal basis (e.g., English, German, JSON, XML) with low per-document combinatorial
//!    cardinality (`1–2` active basis vectors).
//! 2. **Phase 2 — Topical Vocabulary (`n = 6`)**: Discovers higher-order domain-vocabulary
//!    specialists (e.g., gene names, protein functions) seeded and trained on **residual
//!    surprisal** left unexplained by the Tier 1 basis.
//! 3. **Phase 3 — Higher-Order Neural Specialists (MLP / Self-Attention) [Opt-In]**: Disabled
//!    by default (`neural_phase: None`). When explicitly enabled, trains compact `#![no_std]`
//!    neural codecs on remaining high-residual local regimes (e.g., math/code) gated by a
//!    speed- and model-size-weighted MDL criterion.
//! 4. **Phase 4 — Non-Cyclic Multiplexer Assembly (`.ecic` v3)**: Composes surviving tiers
//!    using [`InterleaveRoutingMode::NonCyclic`] with transition-coded selectors so base
//!    language/format hubs switch cleanly into topical/neural specialists without cyclic skips.

use alloc::vec;
use alloc::vec::Vec;

use crate::codec::{CodecConfig, CompiledCodec, Framing};
use crate::error::CodecError;
use crate::interleaved::{
    length_prefix_bits, truncated_binary_bits, InterleaveContextPolicy, InterleaveRoutingMode,
    InterleavedCodec, MuxSelectorCoding, DEFAULT_LENGTH_GOLOMB_K,
};
use crate::lz77::Lz77Config;
use crate::model::{MarkovConfig, MarkovTrainer};
use crate::multi_analysis::{run_pca_on_costs, CostTable, PcaConfig, PcaPreprocess};
use crate::neural::NeuralConfig;
use crate::optimizer::{InterleavedOptimizer, OptimizedScheme, OptimizerConfig};

/// Multiscale hierarchy tier tag.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MultiscaleTier {
    /// Tier 1: Low-order (`n = 2..3`) language & structural format basis.
    Language,
    /// Tier 2: High-order (`n = 6`) domain/topical vocabulary specialist.
    Topical,
    /// Tier 3: Opt-in neural (MLP / self-attention) local higher-order specialist.
    Neural,
    /// Composite non-cyclic `.ecic` v3 multiplexer spanning multiple tiers.
    Multiplexer,
}

impl MultiscaleTier {
    pub fn as_str(&self) -> &'static str {
        match self {
            MultiscaleTier::Language => "T1-lang",
            MultiscaleTier::Topical => "T2-topic",
            MultiscaleTier::Neural => "T3-neural",
            MultiscaleTier::Multiplexer => "MUX-v3",
        }
    }
}

/// Attribution granularity for Phase 2 topical EM training.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum TopicAttributionMode {
    /// Assign whole documents to topical clusters when they beat Tier 1 (fast default).
    #[default]
    Document,
    /// Segment each document at the symbol level against `{Tier 1 basis} ∪ {Tier 2 topics}`
    /// and train each topical codec via masked `Lockstep` EM on its winning spans.
    Symbol,
}

/// Independent parameter set for **Phase 1: Language & Format Basis (`n = 2..3`)**.
#[derive(Debug, Clone)]
pub struct LanguagePhaseConfig {
    /// Markov order (`2` or `3` recommended; default `3`).
    pub order: usize,
    /// State cap during EM iterations (default `512`).
    pub em_states: usize,
    /// State cap for final compiled Tier 1 basis codecs (default `512`).
    pub final_states: usize,
    /// Number of outlier basis seeds in addition to Seed 0 general basis (default `8`).
    pub num_seeds: usize,
    /// Number of EM generations (default `4`).
    pub generations: usize,
    /// Minimum attributed documents to keep a non-general basis cluster (default `2`).
    pub min_cluster_docs: usize,
    /// Maximum training bytes per cluster (default `512 KiB`).
    pub max_train_bytes: usize,
    /// Expected combinatorial factor per document (`1` or `2`; default `2`).
    pub max_active_basis: usize,
    /// Cosine similarity threshold for PCA basis deduplication (default `0.95`).
    pub pca_merge_cos: f64,
    /// Compilation config for Tier 1 basis codecs (default `CodecConfig::range()`).
    pub codec_config: CodecConfig,
}

impl Default for LanguagePhaseConfig {
    fn default() -> Self {
        Self {
            order: 3,
            em_states: 512,
            final_states: 512,
            num_seeds: 8,
            generations: 4,
            min_cluster_docs: 2,
            max_train_bytes: 512 * 1024,
            max_active_basis: 2,
            pca_merge_cos: 0.95,
            codec_config: CodecConfig::range(),
        }
    }
}

/// Independent parameter set for **Phase 2: Topical Vocabulary (`n = 6`)**.
#[derive(Debug, Clone)]
pub struct TopicalPhaseConfig {
    /// Markov order for domain vocabulary memorization (default `6`).
    pub order: usize,
    /// State cap during EM iterations (default `1024`).
    pub em_states: usize,
    /// Maximum state cap for final MDL-adaptive compiled topical codecs (default `2048`).
    pub final_states: usize,
    /// Number of residual-driven outlier topical seeds (default `10`).
    pub num_seeds: usize,
    /// Number of EM generations (default `6`).
    pub generations: usize,
    /// Minimum attributed documents (or symbol-weighted doc equivalents) to keep a cluster (default `2`).
    pub min_cluster_docs: usize,
    /// Maximum training bytes per topical cluster (default `2 MiB`).
    pub max_train_bytes: usize,
    /// Minimum Tier-1 residual bits-per-byte to consider a document for topical seeding (default `0.0`).
    pub min_residual_bpb: f64,
    /// Cosine similarity threshold for PCA topical deduplication (default `0.985`).
    pub pca_merge_cos: f64,
    /// Document-level or symbol-level masked `Lockstep` attribution (default `Document`).
    pub attribution: TopicAttributionMode,
    /// Compilation config for Tier 2 topical codecs (default `CodecConfig::range()`).
    pub codec_config: CodecConfig,
}

impl Default for TopicalPhaseConfig {
    fn default() -> Self {
        Self {
            order: 6,
            em_states: 1024,
            final_states: 2048,
            num_seeds: 10,
            generations: 6,
            min_cluster_docs: 2,
            max_train_bytes: 2 * 1024 * 1024,
            min_residual_bpb: 0.0,
            pca_merge_cos: 0.985,
            attribution: TopicAttributionMode::Document,
            codec_config: CodecConfig::range(),
        }
    }
}

/// Independent parameter set for **Phase 3: Higher-Order Neural Specialists (Opt-In)**.
///
/// Out of scope by default (`MultiscaleEmConfig::neural_phase == None`). When enabled,
/// trains compact neural codecs on remaining high-residual local regimes (e.g. math/code)
/// and admits them only when compression gains outweigh model size and decode-speed cost.
#[derive(Debug, Clone)]
pub struct NeuralPhaseConfig {
    /// Neural network architecture and training config (default `NeuralConfig::tiny_mlp()`).
    pub neural_config: NeuralConfig,
    /// Maximum number of neural specialists to train (default `1`).
    pub max_specialists: usize,
    /// Cap on total training bytes fed to a neural specialist (default `32 KiB`).
    pub max_train_bytes: usize,
    /// Minimum post-Tier-1/2 residual bpb to include a document in neural training (default `2.0`).
    pub min_residual_bpb: f64,
    /// Maximum serialized neural codec size in bytes (default `128 KiB`).
    pub max_model_bytes: usize,
    /// Speed penalty expressed in bits-per-byte charged against neural decode latency
    /// when evaluating admission against Markov models (default `0.35` bpb).
    pub speed_penalty_bits_per_byte: f64,
}

impl Default for NeuralPhaseConfig {
    fn default() -> Self {
        Self {
            neural_config: NeuralConfig::tiny_mlp(),
            max_specialists: 1,
            max_train_bytes: 32 * 1024,
            min_residual_bpb: 2.0,
            max_model_bytes: 128 * 1024,
            speed_penalty_bits_per_byte: 0.35,
        }
    }
}

/// Independent parameter set for **Phase 4: Non-Cyclic Multiplexer Assembly (`.ecic` v3)**.
#[derive(Debug, Clone)]
pub struct MuxPhaseConfig {
    /// Whether to assemble a composite `.ecic` multiplexer (default `true`).
    pub enabled: bool,
    /// Routing mode (default `NonCyclic { selector: TransitionCoded }`).
    pub routing_mode: InterleaveRoutingMode,
    /// Context policy across switches (default `Lockstep`).
    pub context_policy: InterleaveContextPolicy,
    /// Maximum constituent codecs in the multiplexer (default `6`).
    pub max_k: usize,
    /// Framing mode (default `Framing::LengthDeclared`).
    pub framing: Framing,
    /// Optional orthogonal LZ77 layer ahead of the multiplexer.
    pub lz77: Option<Lz77Config>,
}

impl Default for MuxPhaseConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            routing_mode: InterleaveRoutingMode::NonCyclic {
                selector: MuxSelectorCoding::TransitionCoded,
            },
            context_policy: InterleaveContextPolicy::Lockstep,
            max_k: 6,
            framing: Framing::LengthDeclared,
            lz77: None,
        }
    }
}

/// Top-level configuration for nested multiscale EM codec library derivation.
#[derive(Debug, Clone)]
pub struct MultiscaleEmConfig {
    pub language_phase: LanguagePhaseConfig,
    pub topical_phase: TopicalPhaseConfig,
    /// Opt-in Phase 3 neural specialists (`None` by default).
    pub neural_phase: Option<NeuralPhaseConfig>,
    pub mux_phase: MuxPhaseConfig,
    /// Deterministic PRNG seed.
    pub seed: u64,
}

impl Default for MultiscaleEmConfig {
    fn default() -> Self {
        Self {
            language_phase: LanguagePhaseConfig::default(),
            topical_phase: TopicalPhaseConfig::default(),
            neural_phase: None,
            mux_phase: MuxPhaseConfig::default(),
            seed: 0x5EED_CAFE_1234_5678,
        }
    }
}

/// Per-document Tier 1 sparse basis assignment (1–2 active basis codecs).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BasisAssignment {
    /// Primary Tier 1 basis codec index.
    pub primary: usize,
    /// Optional secondary Tier 1 basis codec index (for combinatorial factor 2, e.g. English + JSON).
    pub secondary: Option<usize>,
    /// Residual bit cost under the assigned Tier 1 basis (or 2-way pair).
    pub residual_bits: f64,
}

/// Diagnostics recorded for a single multiscale EM phase.
#[derive(Debug, Clone, PartialEq)]
pub struct MultiscalePhaseReport {
    pub tier: MultiscaleTier,
    pub initial_seeds: usize,
    pub surviving_codecs: usize,
    pub merged_pca_duplicates: usize,
    pub pruned_starved: usize,
    pub pca_eff_dim_95: usize,
    pub avg_bpb_before: f64,
    pub avg_bpb_after: f64,
}

/// Result of nested multiscale EM codec library derivation.
#[derive(Debug, Clone)]
pub struct MultiscaleEmResult {
    /// Tier 1: Language & structural format basis codecs (`n = 2..3`).
    pub language_codecs: Vec<CompiledCodec>,
    /// Tier 2: Topical vocabulary specialist codecs (`n = 6`).
    pub topical_codecs: Vec<CompiledCodec>,
    /// Tier 3: Opt-in neural specialist codecs (empty unless `neural_phase.is_some()`).
    pub neural_codecs: Vec<CompiledCodec>,
    /// Optional composite non-cyclic `.ecic` v3 multiplexer over surviving tiers.
    pub multiplexer: Option<InterleavedCodec>,
    /// Per-document Tier 1 sparse basis assignments (`len == docs.len()`).
    pub basis_assignments: Vec<BasisAssignment>,
    pub language_report: MultiscalePhaseReport,
    pub topical_report: MultiscalePhaseReport,
    pub neural_report: Option<MultiscalePhaseReport>,
}

// ---------------------------------------------------------------------------
// Internal helpers (no_std compatible)
// ---------------------------------------------------------------------------

fn fast_codec_bits(codec: &CompiledCodec, data: &[u8]) -> f64 {
    let mut state = 0u32;
    let mut total = 0.0f64;
    for &b in data {
        if let Ok((bits, next)) = codec.symbol_surprisal(state, b as u32) {
            total += bits;
            state = next;
        } else {
            total += 8.0;
        }
    }
    total
}

fn train_compiled_on_slices(
    slices: &[&[u8]],
    order: usize,
    max_states: usize,
    max_train_bytes: usize,
    codec_config: &CodecConfig,
) -> Result<CompiledCodec, CodecError> {
    let mut cfg = MarkovConfig::bytes(order);
    cfg.max_states = max_states.max(16);
    let mut trainer = MarkovTrainer::new(cfg)?;
    let mut fed = 0usize;
    for &s in slices {
        if s.is_empty() {
            continue;
        }
        let rem = max_train_bytes.saturating_sub(fed);
        if rem == 0 {
            break;
        }
        let take = s.len().min(rem);
        trainer.feed_bytes(&s[..take]);
        fed += take;
    }
    if fed == 0 {
        trainer.feed_bytes(b" ");
    }
    let model = trainer.build()?;
    CompiledCodec::compile(&model, codec_config.clone())
}

fn build_pca_cross_section(docs: &[&[u8]], cap_bytes: usize) -> Vec<u8> {
    let mut out = Vec::with_capacity(cap_bytes.min(32 * 1024));
    if docs.is_empty() || cap_bytes == 0 {
        return out;
    }
    let per_doc = (cap_bytes / docs.len().max(1)).clamp(64, 512);
    for &d in docs {
        if out.len() >= cap_bytes {
            break;
        }
        let take = d.len().min(per_doc).min(cap_bytes - out.len());
        out.extend_from_slice(&d[..take]);
    }
    out
}

fn pca_dedup_codecs(
    models: &mut Vec<CompiledCodec>,
    docs: &[&[u8]],
    merge_cos: f64,
    keep_first: bool,
) -> (usize, usize) {
    if models.len() < 2 {
        return (0, models.len());
    }
    let sample = build_pca_cross_section(docs, 16 * 1024);
    if sample.len() < 64 {
        return (0, models.len());
    }
    let Ok(table) = CostTable::from_bytes(models, &sample) else {
        return (0, models.len());
    };
    let pca_cfg = PcaConfig {
        preprocess: PcaPreprocess::RowCentered,
        window_size: 16,
        max_components: models.len().min(8),
        ..PcaConfig::default()
    };
    let pca = run_pca_on_costs(&table.costs, &pca_cfg);
    let eff_dim = pca
        .cumulative_variance
        .iter()
        .position(|&v| v >= 0.95)
        .map(|i| i + 1)
        .unwrap_or(pca.rank());
    let rank = pca.rank();
    if rank == 0 {
        return (0, eff_dim);
    }

    let mut dropped = vec![false; models.len()];
    let mut merged = 0usize;
    for a in 0..models.len() {
        if dropped[a] {
            continue;
        }
        let la = &pca.codec_loadings[a][..rank];
        let na: f64 = la.iter().map(|x| x * x).sum();
        if na <= 1e-12 {
            continue;
        }
        for b in (a + 1)..models.len() {
            if dropped[b] {
                continue;
            }
            if keep_first && b == 0 {
                continue;
            }
            let lb = &pca.codec_loadings[b][..rank];
            let nb: f64 = lb.iter().map(|x| x * x).sum();
            if nb <= 1e-12 {
                continue;
            }
            let dot: f64 = la.iter().zip(lb.iter()).map(|(x, y)| x * y).sum();
            let cos = dot / crate::neural::sqrt_f32((na * nb) as f32) as f64;
            if cos > merge_cos {
                dropped[b] = true;
                merged += 1;
            }
        }
    }

    if merged > 0 {
        let mut kept = Vec::with_capacity(models.len() - merged);
        for (i, m) in models.drain(..).enumerate() {
            if !dropped[i] {
                kept.push(m);
            }
        }
        *models = kept;
    }
    (merged, eff_dim)
}

/// Evaluates best 1- or 2-codec Tier 1 basis assignment for a single document using fast
/// per-symbol surprisal + 2-way Viterbi switch cost (matching combinatorial factor 1–2).
fn assign_sparse_basis(
    basis_models: &[CompiledCodec],
    doc: &[u8],
    max_active_basis: usize,
) -> BasisAssignment {
    let k = basis_models.len();
    if k == 0 || doc.is_empty() {
        return BasisAssignment {
            primary: 0,
            secondary: None,
            residual_bits: (doc.len() * 8) as f64,
        };
    }

    // Compute per-symbol costs for each basis model
    let mut costs: Vec<Vec<f64>> = Vec::with_capacity(k);
    let mut totals: Vec<f64> = Vec::with_capacity(k);
    for m in basis_models {
        let mut row = Vec::with_capacity(doc.len());
        let mut st = 0u32;
        let mut sum = 0.0f64;
        for &b in doc {
            let (bits, next) = m.symbol_surprisal(st, b as u32).unwrap_or((8.0, 0));
            row.push(bits);
            sum += bits;
            st = next;
        }
        costs.push(row);
        totals.push(sum);
    }

    let mut primary = 0usize;
    for c in 1..k {
        if totals[c] < totals[primary] {
            primary = c;
        }
    }
    let best_single = totals[primary];

    if max_active_basis < 2 || k < 2 || doc.len() < 32 {
        return BasisAssignment {
            primary,
            secondary: None,
            residual_bits: best_single,
        };
    }

    // Check top complementary secondary basis via 2-way Viterbi (0 selector bits for K=2)
    let switch_pen = length_prefix_bits(32, DEFAULT_LENGTH_GOLOMB_K) as f64;
    let mut best_pair_bits = best_single;
    let mut best_secondary: Option<usize> = None;

    for sec in 0..k {
        if sec == primary {
            continue;
        }
        let mut dp0 = costs[primary][0] + switch_pen;
        let mut dp1 = costs[sec][0] + switch_pen + 1.0;
        for i in 1..doc.len() {
            let n0 = dp0.min(dp1 + switch_pen) + costs[primary][i];
            let n1 = dp1.min(dp0 + switch_pen) + costs[sec][i];
            dp0 = n0;
            dp1 = n1;
        }
        let pair_bits = dp0.min(dp1);
        // Require at least 16 bits net gain over single basis
        if pair_bits + 16.0 < best_pair_bits {
            best_pair_bits = pair_bits;
            best_secondary = Some(sec);
        }
    }

    BasisAssignment {
        primary,
        secondary: best_secondary,
        residual_bits: best_pair_bits,
    }
}

/// Runs nested multiscale EM codec library derivation over byte documents.
///
/// 1. Solves Tier 1 Language & Format basis (`n = 2..3`, low combinatorial factor 1–2).
/// 2. Solves Tier 2 Topical Vocabulary specialists (`n = 6`) on Tier 1 residuals.
/// 3. Optionally runs Tier 3 Neural specialists when `config.neural_phase.is_some()`.
/// 4. Optionally assembles a non-cyclic `.ecic` v3 multiplexer across surviving tiers.
pub fn train_multiscale_codecs_bytes(
    docs: &[&[u8]],
    config: &MultiscaleEmConfig,
) -> Result<MultiscaleEmResult, CodecError> {
    let non_empty: Vec<&[u8]> = docs.iter().copied().filter(|d| !d.is_empty()).collect();
    if non_empty.is_empty() {
        return Err(CodecError::InvalidConfig(
            "train_multiscale_codecs_bytes requires at least 1 non-empty document",
        ));
    }

    let total_raw_bytes: usize = non_empty.iter().map(|d| d.len()).sum();

    // =========================================================================
    // PHASE 1: Language & Format Basis (n = 2..3)
    // =========================================================================
    let lp = &config.language_phase;
    let lang_order = lp.order.clamp(1, 4);
    let fast_cfg = CodecConfig::range();

    // Lightweight n=2 scorer for equal-scale outlier seeding
    let scorer_slices: Vec<&[u8]> = non_empty.iter().copied().take(64).collect();
    let scorer = train_compiled_on_slices(
        &scorer_slices,
        lang_order.min(2),
        256,
        256 * 1024,
        &fast_cfg,
    )?;

    let mut scorer_bpb: Vec<(usize, f64)> = non_empty
        .iter()
        .enumerate()
        .map(|(i, d)| (i, fast_codec_bits(&scorer, d) / d.len() as f64))
        .collect();
    let avg_bpb_before_p1 = scorer_bpb
        .iter()
        .map(|&(i, bpb)| bpb * non_empty[i].len() as f64)
        .sum::<f64>()
        / total_raw_bytes.max(1) as f64;

    scorer_bpb.sort_by(|a, b| a.1.total_cmp(&b.1));

    // Seed 0: equal-scale typical (middle-tertile) slice (~32-64 KiB)
    let mid_start = scorer_bpb.len() / 3;
    let mid_end = ((scorer_bpb.len() * 2) / 3).max(mid_start + 1);
    let mut gen_slices = Vec::new();
    let mut gen_bytes = 0usize;
    for &(idx, _) in &scorer_bpb[mid_start..mid_end] {
        gen_slices.push(non_empty[idx]);
        gen_bytes += non_empty[idx].len();
        if gen_bytes >= 64 * 1024 {
            break;
        }
    }
    let mut lang_models: Vec<CompiledCodec> = Vec::new();
    let seed0 =
        train_compiled_on_slices(&gen_slices, lang_order, lp.em_states, 64 * 1024, &fast_cfg)?;
    let mut best_bits_p1: Vec<f64> = non_empty
        .iter()
        .map(|d| fast_codec_bits(&seed0, d))
        .collect();
    lang_models.push(seed0);

    // Sequential worst-compressed outlier seeds
    let mut used_seed_doc = vec![false; non_empty.len()];
    for _ in 0..lp.num_seeds {
        let mut best_idx: Option<usize> = None;
        let mut best_score = 0.0f64;
        for (i, d) in non_empty.iter().enumerate() {
            if used_seed_doc[i] {
                continue;
            }
            let bits = best_bits_p1[i];
            let bpb = bits / (8.0 * d.len() as f64);
            let score = bits * bpb;
            if score > best_score {
                best_score = score;
                best_idx = Some(i);
            }
        }
        let Some(oi) = best_idx else {
            break;
        };
        used_seed_doc[oi] = true;
        let seed_m = train_compiled_on_slices(
            &[non_empty[oi]],
            lang_order,
            lp.em_states,
            64 * 1024,
            &fast_cfg,
        )?;
        for (i, d) in non_empty.iter().enumerate() {
            let b = fast_codec_bits(&seed_m, d);
            if b < best_bits_p1[i] {
                best_bits_p1[i] = b;
            }
        }
        lang_models.push(seed_m);
    }

    let p1_initial_seeds = lang_models.len();
    let mut p1_merged = 0usize;
    let mut p1_pruned = 0usize;
    let mut p1_eff_dim = lang_models.len();

    // Phase 1 EM generations
    for gen in 1..=lp.generations.max(1) {
        let k = lang_models.len();
        if k == 0 {
            break;
        }
        // Compute bpb matrix
        let mut bpb_mat: Vec<Vec<f64>> = vec![vec![0.0; k]; non_empty.len()];
        let mut col_sum = vec![0.0f64; k];
        for (di, d) in non_empty.iter().enumerate() {
            let inv_len = 1.0 / d.len() as f64;
            for c in 0..k {
                let bpb = fast_codec_bits(&lang_models[c], d) * inv_len;
                bpb_mat[di][c] = bpb;
                col_sum[c] += bpb;
            }
        }
        let col_mean: Vec<f64> = col_sum
            .iter()
            .map(|&s| s / non_empty.len().max(1) as f64)
            .collect();

        let mut clusters: Vec<Vec<&[u8]>> = vec![Vec::new(); k];
        for (di, d) in non_empty.iter().enumerate() {
            let mut best_c = 0usize;
            let mut best_val = f64::INFINITY;
            for c in 0..k {
                let v = if gen == 1 {
                    bpb_mat[di][c] - col_mean[c]
                } else {
                    bpb_mat[di][c]
                };
                if v < best_val {
                    best_val = v;
                    best_c = c;
                }
            }
            clusters[best_c].push(d);
        }

        // Dynamic starvation pruning + M-step
        let mut next_models = Vec::with_capacity(k);
        for (c, members) in clusters.iter().enumerate() {
            if c > 0 && members.len() < lp.min_cluster_docs {
                p1_pruned += 1;
                continue;
            }
            if members.is_empty() {
                continue;
            }
            let m = train_compiled_on_slices(
                members,
                lang_order,
                lp.em_states,
                lp.max_train_bytes,
                &fast_cfg,
            )?;
            next_models.push(m);
        }
        if !next_models.is_empty() {
            lang_models = next_models;
        }

        if gen >= 2 {
            let (m_cnt, dim) =
                pca_dedup_codecs(&mut lang_models, &non_empty, lp.pca_merge_cos, true);
            p1_merged += m_cnt;
            p1_eff_dim = dim;
        }
    }

    // Final retrain & compile of Tier 1 basis codecs at `final_states`
    let k1 = lang_models.len();
    let mut final_lang_clusters: Vec<Vec<&[u8]>> = vec![Vec::new(); k1];
    for &d in &non_empty {
        let mut best_c = 0usize;
        let mut best_b = f64::INFINITY;
        for c in 0..k1 {
            let b = fast_codec_bits(&lang_models[c], d);
            if b < best_b {
                best_b = b;
                best_c = c;
            }
        }
        final_lang_clusters[best_c].push(d);
    }

    let mut language_codecs: Vec<CompiledCodec> = Vec::with_capacity(k1);
    for (c, members) in final_lang_clusters.iter().enumerate() {
        let compiled = if members.is_empty() {
            lang_models[c].clone()
        } else {
            train_compiled_on_slices(
                members,
                lang_order,
                lp.final_states,
                lp.max_train_bytes,
                &lp.codec_config,
            )?
        };
        language_codecs.push(compiled);
    }

    // Sparse Tier 1 assignment (combinatorial factor 1-2 per document)
    let basis_assignments: Vec<BasisAssignment> = non_empty
        .iter()
        .map(|d| assign_sparse_basis(&language_codecs, d, lp.max_active_basis))
        .collect();
    let total_t1_bits: f64 = basis_assignments.iter().map(|a| a.residual_bits).sum();
    let avg_bpb_after_p1 = total_t1_bits / total_raw_bytes.max(1) as f64;

    let language_report = MultiscalePhaseReport {
        tier: MultiscaleTier::Language,
        initial_seeds: p1_initial_seeds,
        surviving_codecs: language_codecs.len(),
        merged_pca_duplicates: p1_merged,
        pruned_starved: p1_pruned,
        pca_eff_dim_95: p1_eff_dim,
        avg_bpb_before: avg_bpb_before_p1,
        avg_bpb_after: avg_bpb_after_p1,
    };

    // =========================================================================
    // PHASE 2: Topical Vocabulary Specialists (n = 6) on Tier-1 Residuals
    // =========================================================================
    let tp = &config.topical_phase;
    let topic_order = tp.order.clamp(1, 8);

    // Residual-driven outlier seeding against Tier 1 baseline
    let mut residual_floor: Vec<f64> = basis_assignments.iter().map(|a| a.residual_bits).collect();
    let mut used_topic_seed = vec![false; non_empty.len()];
    let mut topic_models: Vec<CompiledCodec> = Vec::new();

    for _ in 0..tp.num_seeds {
        let mut best_idx: Option<usize> = None;
        let mut best_score = 0.0f64;
        for (i, d) in non_empty.iter().enumerate() {
            if used_topic_seed[i] {
                continue;
            }
            let r_bits = residual_floor[i];
            let r_bpb = r_bits / d.len() as f64;
            if r_bpb < tp.min_residual_bpb {
                continue;
            }
            let score = r_bits * (r_bpb / 8.0);
            if score > best_score {
                best_score = score;
                best_idx = Some(i);
            }
        }
        let Some(oi) = best_idx else {
            break;
        };
        used_topic_seed[oi] = true;
        let seed_m = train_compiled_on_slices(
            &[non_empty[oi]],
            topic_order,
            tp.em_states,
            128 * 1024,
            &fast_cfg,
        )?;
        for (i, d) in non_empty.iter().enumerate() {
            let b = fast_codec_bits(&seed_m, d);
            if b < residual_floor[i] {
                residual_floor[i] = b;
            }
        }
        topic_models.push(seed_m);
    }

    let p2_initial_seeds = topic_models.len();
    let mut p2_merged = 0usize;
    let mut p2_pruned = 0usize;
    let mut p2_eff_dim = topic_models.len();

    for gen in 1..=tp.generations.max(1) {
        let kt = topic_models.len();
        if kt == 0 {
            break;
        }

        match tp.attribution {
            TopicAttributionMode::Document => {
                let mut bpb_mat: Vec<Vec<f64>> = vec![vec![0.0; kt]; non_empty.len()];
                let mut col_sum = vec![0.0f64; kt];
                for (di, d) in non_empty.iter().enumerate() {
                    let inv_len = 1.0 / d.len() as f64;
                    for c in 0..kt {
                        let bpb = fast_codec_bits(&topic_models[c], d) * inv_len;
                        bpb_mat[di][c] = bpb;
                        col_sum[c] += bpb;
                    }
                }
                let col_mean: Vec<f64> = col_sum
                    .iter()
                    .map(|&s| s / non_empty.len().max(1) as f64)
                    .collect();

                let mut clusters: Vec<Vec<&[u8]>> = vec![Vec::new(); kt];
                for (di, d) in non_empty.iter().enumerate() {
                    let t1_bpb = basis_assignments[di].residual_bits / d.len() as f64;
                    let mut best_c = 0usize;
                    let mut best_val = f64::INFINITY;
                    let mut best_raw_bpb = f64::INFINITY;
                    for c in 0..kt {
                        let raw = bpb_mat[di][c];
                        let v = if gen == 1 { raw - col_mean[c] } else { raw };
                        if v < best_val {
                            best_val = v;
                            best_c = c;
                            best_raw_bpb = raw;
                        }
                    }
                    // In Gen 1 warm-start, allow residual docs to seed clusters;
                    // from Gen 2+, require beating the Tier 1 basis!
                    if gen == 1 || best_raw_bpb < t1_bpb {
                        clusters[best_c].push(d);
                    }
                }

                let mut next_models = Vec::with_capacity(kt);
                for members in clusters.iter() {
                    if members.len() < tp.min_cluster_docs {
                        p2_pruned += 1;
                        continue;
                    }
                    let m = train_compiled_on_slices(
                        members,
                        topic_order,
                        tp.em_states,
                        tp.max_train_bytes,
                        &fast_cfg,
                    )?;
                    next_models.push(m);
                }
                topic_models = next_models;
            }
            TopicAttributionMode::Symbol => {
                // Masked Lockstep EM: each topical codec competes per-symbol against
                // the document's Tier 1 basis + sibling topical codecs.
                let mut trainers: Vec<MarkovTrainer> = Vec::with_capacity(kt);
                for _ in 0..kt {
                    let mut mcfg = MarkovConfig::bytes(topic_order);
                    mcfg.max_states = tp.em_states.max(16);
                    trainers.push(MarkovTrainer::new(mcfg)?);
                }
                let mut sym_wins = vec![0usize; kt];
                let mut doc_wins = vec![0usize; kt];
                let switch_pen = length_prefix_bits(32, DEFAULT_LENGTH_GOLOMB_K) as f64
                    + truncated_binary_bits(0, kt.max(1)) as f64;

                for (di, d) in non_empty.iter().enumerate() {
                    let n = d.len();
                    let ba = basis_assignments[di];
                    // Active candidates: [primary_t1, (optional secondary_t1), topic_0..topic_{kt-1}]
                    let mut base_indices = vec![ba.primary];
                    if let Some(sec) = ba.secondary {
                        base_indices.push(sec);
                    }
                    let nb = base_indices.len();
                    let total_c = nb + kt;
                    let mut cmat: Vec<Vec<f64>> = Vec::with_capacity(total_c);
                    for &bi in &base_indices {
                        let m = &language_codecs[bi];
                        let mut st = 0u32;
                        let mut row = Vec::with_capacity(n);
                        for &b in *d {
                            let (bits, next) = m.symbol_surprisal(st, b as u32).unwrap_or((8.0, 0));
                            row.push(bits);
                            st = next;
                        }
                        cmat.push(row);
                    }
                    for tm in &topic_models {
                        let mut st = 0u32;
                        let mut row = Vec::with_capacity(n);
                        for &b in *d {
                            let (bits, next) =
                                tm.symbol_surprisal(st, b as u32).unwrap_or((8.0, 0));
                            row.push(bits);
                            st = next;
                        }
                        cmat.push(row);
                    }

                    // Fast Viterbi DP (O(N * C))
                    let mut dp_prev = vec![0.0f64; total_c];
                    let mut dp_curr = vec![0.0f64; total_c];
                    let mut back = vec![0u16; n * total_c];
                    for c in 0..total_c {
                        dp_prev[c] = cmat[c][0];
                        back[c] = c as u16;
                    }
                    for i in 1..n {
                        let mut best_prev_c = 0usize;
                        let mut best_prev_v = dp_prev[0];
                        for c in 1..total_c {
                            if dp_prev[c] < best_prev_v {
                                best_prev_v = dp_prev[c];
                                best_prev_c = c;
                            }
                        }
                        for c in 0..total_c {
                            let stay = dp_prev[c];
                            let sw = best_prev_v + switch_pen;
                            if sw < stay {
                                dp_curr[c] = sw + cmat[c][i];
                                back[i * total_c + c] = best_prev_c as u16;
                            } else {
                                dp_curr[c] = stay + cmat[c][i];
                                back[i * total_c + c] = c as u16;
                            }
                        }
                        core::mem::swap(&mut dp_prev, &mut dp_curr);
                    }

                    let mut cur = 0usize;
                    for c in 1..total_c {
                        if dp_prev[c] < dp_prev[cur] {
                            cur = c;
                        }
                    }
                    let mut assign = vec![0usize; n];
                    for i in (0..n).rev() {
                        assign[i] = cur;
                        cur = back[i * total_c + cur] as usize;
                    }

                    let syms: Vec<u32> = d.iter().map(|&b| b as u32).collect();
                    for t in 0..kt {
                        let target_c = nb + t;
                        let mask: Vec<bool> = assign.iter().map(|&a| a == target_c).collect();
                        let won = mask.iter().filter(|&&m| m).count();
                        if won > 0 {
                            sym_wins[t] += won;
                            doc_wins[t] += 1;
                            trainers[t].feed_symbols_masked(&syms, &mask);
                        }
                    }
                }

                let mut next_models = Vec::with_capacity(kt);
                for (t, tr) in trainers.into_iter().enumerate() {
                    if doc_wins[t] < tp.min_cluster_docs || sym_wins[t] < 32 {
                        p2_pruned += 1;
                        continue;
                    }
                    if let Ok(m) = tr.build() {
                        if let Ok(c) = CompiledCodec::compile(&m, fast_cfg.clone()) {
                            next_models.push(c);
                        }
                    }
                }
                topic_models = next_models;
            }
        }

        if gen >= 2 && topic_models.len() >= 2 {
            let (m_cnt, dim) =
                pca_dedup_codecs(&mut topic_models, &non_empty, tp.pca_merge_cos, false);
            p2_merged += m_cnt;
            p2_eff_dim = dim;
        }
    }

    // MDL-adaptive final compilation for Tier 2 topical codecs
    let kt_final = topic_models.len();
    let mut final_topic_clusters: Vec<Vec<&[u8]>> = vec![Vec::new(); kt_final];
    let mut best_t12_bits: Vec<f64> = basis_assignments.iter().map(|a| a.residual_bits).collect();

    for (di, &d) in non_empty.iter().enumerate() {
        let mut best_t: Option<usize> = None;
        let mut best_b = best_t12_bits[di];
        for t in 0..kt_final {
            let b = fast_codec_bits(&topic_models[t], d);
            if b < best_b {
                best_b = b;
                best_t = Some(t);
            }
        }
        if let Some(t) = best_t {
            final_topic_clusters[t].push(d);
            best_t12_bits[di] = best_b;
        }
    }

    let mut topical_codecs: Vec<CompiledCodec> = Vec::with_capacity(kt_final);
    for (t, members) in final_topic_clusters.iter().enumerate() {
        if members.is_empty() && tp.attribution == TopicAttributionMode::Document {
            continue;
        }
        let share = members.len() as f64 / non_empty.len().max(1) as f64;
        let adaptive_states = if share >= 0.25 {
            tp.final_states
        } else if share >= 0.10 {
            (tp.final_states / 2).max(512)
        } else {
            (tp.final_states / 4).max(512)
        };
        let compiled = if members.is_empty() {
            topic_models[t].clone()
        } else {
            train_compiled_on_slices(
                members,
                topic_order,
                adaptive_states,
                tp.max_train_bytes,
                &tp.codec_config,
            )?
        };
        topical_codecs.push(compiled);
    }

    let total_t12_bits: f64 = best_t12_bits.iter().sum();
    let avg_bpb_after_p2 = total_t12_bits / total_raw_bytes.max(1) as f64;

    let topical_report = MultiscalePhaseReport {
        tier: MultiscaleTier::Topical,
        initial_seeds: p2_initial_seeds,
        surviving_codecs: topical_codecs.len(),
        merged_pca_duplicates: p2_merged,
        pruned_starved: p2_pruned,
        pca_eff_dim_95: p2_eff_dim,
        avg_bpb_before: avg_bpb_after_p1,
        avg_bpb_after: avg_bpb_after_p2,
    };

    // =========================================================================
    // PHASE 3: Opt-In Higher-Order Neural Specialists (MLP / Self-Attention)
    // =========================================================================
    let mut neural_codecs: Vec<CompiledCodec> = Vec::new();
    let mut neural_report: Option<MultiscalePhaseReport> = None;

    if let Some(ref np) = config.neural_phase {
        // Collect highest-residual documents above `min_residual_bpb`
        let mut residual_docs: Vec<(usize, f64)> = non_empty
            .iter()
            .enumerate()
            .filter_map(|(i, d)| {
                let bpb = best_t12_bits[i] / d.len() as f64;
                if bpb >= np.min_residual_bpb {
                    Some((i, bpb))
                } else {
                    None
                }
            })
            .collect();
        residual_docs.sort_by(|a, b| b.1.total_cmp(&a.1));

        let mut corpus = Vec::new();
        let mut candidate_indices = Vec::new();
        for &(i, _) in &residual_docs {
            if corpus.len() >= np.max_train_bytes {
                break;
            }
            let take = non_empty[i].len().min(np.max_train_bytes - corpus.len());
            corpus.extend_from_slice(&non_empty[i][..take]);
            candidate_indices.push(i);
        }

        let mut trained_cnt = 0usize;
        let mut pruned_cnt = 0usize;
        let mut best_t123_bits = best_t12_bits.clone();

        if corpus.len() >= 64 && np.max_specialists > 0 {
            trained_cnt = 1;
            if let Ok(nc) = CompiledCodec::train_neural_bytes(
                &corpus,
                np.neural_config.clone(),
                config.mux_phase.framing,
            ) {
                let model_bytes = nc.to_bytes().len();
                if model_bytes <= np.max_model_bytes {
                    // Speed- and model-size-weighted MDL admission gate
                    let mut weighted_net_bits = -((model_bytes * 8) as f64);
                    let mut new_bits = best_t123_bits.clone();
                    for &di in &candidate_indices {
                        let d = non_empty[di];
                        let nb = fast_codec_bits(&nc, d);
                        let speed_pen = np.speed_penalty_bits_per_byte * d.len() as f64;
                        if nb + speed_pen < best_t123_bits[di] {
                            weighted_net_bits += best_t123_bits[di] - (nb + speed_pen);
                            new_bits[di] = nb;
                        }
                    }
                    if weighted_net_bits > 0.0 {
                        best_t123_bits = new_bits;
                        neural_codecs.push(nc);
                    } else {
                        pruned_cnt += 1;
                    }
                } else {
                    pruned_cnt += 1;
                }
            } else {
                pruned_cnt += 1;
            }
        }

        let avg_bpb_after_p3 = best_t123_bits.iter().sum::<f64>() / total_raw_bytes.max(1) as f64;
        neural_report = Some(MultiscalePhaseReport {
            tier: MultiscaleTier::Neural,
            initial_seeds: trained_cnt,
            surviving_codecs: neural_codecs.len(),
            merged_pca_duplicates: 0,
            pruned_starved: pruned_cnt,
            pca_eff_dim_95: neural_codecs.len(),
            avg_bpb_before: avg_bpb_after_p2,
            avg_bpb_after: avg_bpb_after_p3,
        });
    }

    // =========================================================================
    // PHASE 4: Non-Cyclic Multiscale Multiplexer Assembly (.ecic v3)
    // =========================================================================
    let mut multiplexer: Option<InterleavedCodec> = None;
    if config.mux_phase.enabled {
        let mut pool: Vec<CompiledCodec> = Vec::new();
        for c in &language_codecs {
            pool.push(c.clone());
        }
        for c in &topical_codecs {
            pool.push(c.clone());
        }
        for c in &neural_codecs {
            pool.push(c.clone());
        }
        if pool.len() >= 2 {
            let sample = build_pca_cross_section(&non_empty, 32 * 1024);
            if sample.len() >= 64 {
                let opt_cfg = OptimizerConfig {
                    max_k: config.mux_phase.max_k.clamp(2, pool.len()),
                    framing: config.mux_phase.framing,
                    context_policy: config.mux_phase.context_policy,
                    lz77: config.mux_phase.lz77,
                    routing_mode: config.mux_phase.routing_mode,
                    ..OptimizerConfig::default()
                };
                if let Ok(opt_res) = InterleavedOptimizer::optimize_bytes(&pool, &sample, &opt_cfg)
                {
                    if let OptimizedScheme::Interleaved { codec, .. } = opt_res.scheme {
                        multiplexer = Some(codec);
                    }
                }
            }
        }
    }

    Ok(MultiscaleEmResult {
        language_codecs,
        topical_codecs,
        neural_codecs,
        multiplexer,
        basis_assignments,
        language_report,
        topical_report,
        neural_report,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::interleaved::ECIC_VERSION_V3;

    #[test]
    fn multiscale_em_recovers_language_and_topical_tiers_and_builds_v3_mux() {
        let en_json = b"{\"lang\":\"en\",\"title\":\"The quick brown fox jumps over the lazy dog\",\"summary\":\"General English text in JSON format with standard fields.\"}\n".repeat(4);
        let de_xml = b"<doc lang=\"de\"><titel>Der schnelle braune Fuchs springt ueber den faulen Hund</titel><text>Allgemeiner deutscher Text im XML Format.</text></doc>\n".repeat(4);
        let en_gene = b"The quick brown fox jumps over the lazy dog. Gene BRCA1 TP53 EGFR KRAS PIK3CA phosphorylation ubiquitin ligase transcription factor pathway.\n".repeat(4);
        let en_fin = b"The quick brown fox jumps over the lazy dog. EBITDA amortization derivative swap collateralized sovereign yield curve basis points.\n".repeat(4);

        let mut docs: Vec<&[u8]> = Vec::new();
        for _ in 0..4 {
            docs.push(&en_json);
            docs.push(&de_xml);
            docs.push(&en_gene);
            docs.push(&en_fin);
        }

        let mut cfg = MultiscaleEmConfig::default();
        cfg.language_phase.order = 2;
        cfg.language_phase.num_seeds = 4;
        cfg.language_phase.generations = 3;
        cfg.language_phase.em_states = 128;
        cfg.language_phase.final_states = 128;
        cfg.topical_phase.order = 6;
        cfg.topical_phase.num_seeds = 4;
        cfg.topical_phase.generations = 3;
        cfg.topical_phase.em_states = 256;
        cfg.topical_phase.final_states = 256;
        cfg.mux_phase.max_k = 4;

        let res = train_multiscale_codecs_bytes(&docs, &cfg).unwrap();

        assert!(!res.language_codecs.is_empty());
        assert!(res.neural_codecs.is_empty(), "neural must be opt-in only");
        assert!(res.neural_report.is_none());
        assert_eq!(res.basis_assignments.len(), docs.len());
        assert!(
            res.language_report.avg_bpb_after <= res.language_report.avg_bpb_before + 0.5,
            "Phase 1 should learn or match low-order basis"
        );
        assert!(
            res.topical_report.avg_bpb_after <= res.topical_report.avg_bpb_before + 1e-6,
            "Phase 2 should not degrade over Phase 1"
        );

        if let Some(ref mux) = res.multiplexer {
            assert!(mux.routing_mode().is_non_cyclic());
            let wire = mux.to_bytes();
            assert_eq!(wire[4], ECIC_VERSION_V3);
            let roundtrip = InterleavedCodec::from_bytes(&wire).unwrap();
            let mixed = [&en_json[..120], &en_gene[..120], &de_xml[..120]].concat();
            let enc = roundtrip.encode_bytes_eos(&mixed).unwrap();
            assert_eq!(roundtrip.decode_bytes_eos(&enc).unwrap(), mixed);
        }
    }

    #[test]
    fn multiscale_em_symbol_attribution_and_opt_in_neural() {
        let prose = b"The quick brown fox jumps over the lazy dog in the meadow. ".repeat(5);
        let code = b"fn f(x:u64)->u64{let y=(x^0x5a5a).wrapping_mul(31);y^(y>>7)}\n".repeat(5);
        let mixed1 = [&prose[..100], &code[..120], &prose[..100]].concat();
        let mixed2 = [&code[..120], &prose[..100], &code[..120]].concat();

        let docs: Vec<&[u8]> = vec![&mixed1, &mixed2, &mixed1, &mixed2, &prose, &code];

        let mut cfg = MultiscaleEmConfig::default();
        cfg.language_phase.order = 2;
        cfg.language_phase.num_seeds = 2;
        cfg.language_phase.generations = 2;
        cfg.language_phase.em_states = 64;
        cfg.language_phase.final_states = 64;
        cfg.topical_phase.order = 4;
        cfg.topical_phase.num_seeds = 2;
        cfg.topical_phase.generations = 2;
        cfg.topical_phase.em_states = 128;
        cfg.topical_phase.final_states = 128;
        cfg.topical_phase.attribution = TopicAttributionMode::Symbol;

        // Opt-in neural phase with tiny fast config
        let mut ncfg = NeuralConfig::tiny_mlp();
        ncfg.epochs = 2;
        cfg.neural_phase = Some(NeuralPhaseConfig {
            neural_config: ncfg,
            max_specialists: 1,
            max_train_bytes: 2048,
            min_residual_bpb: 0.5,
            max_model_bytes: 256 * 1024,
            speed_penalty_bits_per_byte: 0.1,
        });

        let res = train_multiscale_codecs_bytes(&docs, &cfg).unwrap();
        assert!(!res.language_codecs.is_empty());
        assert!(res.neural_report.is_some());
    }
}
