//! High-entropy word feature selection and bit-packed Hamming k-modes seed clustering.

use crate::analysis::log2_f64;
use crate::line_tree::words::WordExtractor;
use alloc::collections::{BTreeMap, BTreeSet};
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

/// Deterministic zero-dependency xorshift64* PRNG.
#[derive(Debug, Clone)]
pub struct Rng64(u64);

impl Rng64 {
    pub fn new(seed: u64) -> Self {
        Self(if seed == 0 {
            0x9E37_79B9_7F4A_7C15
        } else {
            seed
        })
    }

    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    #[inline]
    pub fn next_f64(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
    }

    /// Reservoir / Floyd sampling of `k` sorted distinct indices in `0..n`.
    pub fn sample_indices_sorted(&mut self, n: usize, k: usize) -> Vec<usize> {
        if k >= n {
            return (0..n).collect();
        }
        let mut chosen = BTreeSet::new();
        for j in (n - k)..n {
            let t = (self.next_u64() as usize) % (j + 1);
            if !chosen.insert(t) {
                chosen.insert(j);
            }
        }
        chosen.into_iter().collect()
    }
}

/// Fixed-width binary signature up to 256 bits (`4 * 64`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Default)]
pub struct BitSig(pub [u64; 4]);

impl BitSig {
    #[inline]
    pub fn set_bit(&mut self, bit: usize) {
        self.0[bit >> 6] |= 1u64 << (bit & 63);
    }

    #[inline]
    pub fn get_bit(&self, bit: usize) -> bool {
        ((self.0[bit >> 6] >> (bit & 63)) & 1) != 0
    }

    #[inline]
    pub fn hamming(&self, other: &Self, words: usize) -> u32 {
        let mut d = 0u32;
        for w in 0..words {
            d += (self.0[w] ^ other.0[w]).count_ones();
        }
        d
    }
}

/// Binary (Bernoulli) Shannon entropy $H_b(p) = -p\log_2 p - (1-p)\log_2(1-p)$.
#[inline]
pub fn bernoulli_entropy(p: f64) -> f64 {
    if p <= 0.0 || p >= 1.0 {
        return 0.0;
    }
    -p * log2_f64(p) - (1.0 - p) * log2_f64(1.0 - p)
}

/// Result of high-entropy feature selection + Hamming k-modes seed clustering.
#[derive(Debug, Clone)]
pub struct SeedClusterResult {
    /// Selected high-entropy words (up to `signature_bits`).
    pub selected_words: Vec<String>,
    /// Cluster assignment `0..k_actual` for each input record in `lines`.
    pub assignments: Vec<usize>,
    /// Number of non-empty clusters produced (`<= k`).
    pub num_clusters: usize,
    /// Document frequency map over the sampled lines (for node interpretability).
    pub word_df: BTreeMap<Vec<u8>, u32>,
}

/// Configuration for seed clustering.
#[derive(Debug, Clone)]
pub struct SeedConfig {
    pub k: usize,
    pub signature_bits: usize,
    pub min_word_entropy: f64,
    pub min_df_fraction: f64,
    pub dup_hamming_threshold: f64,
    pub max_kmodes_iters: usize,
    pub seed: u64,
}

impl Default for SeedConfig {
    fn default() -> Self {
        Self {
            k: 2,
            signature_bits: 64,
            min_word_entropy: 0.15,
            min_df_fraction: 0.01,
            dup_hamming_threshold: 0.05,
            max_kmodes_iters: 20,
            seed: 42,
        }
    }
}

/// Runs word-set extraction, Bernoulli entropy filtering with redundancy suppression,
/// bit-packed signature construction, and deduplicated weighted Hamming k-modes clustering.
pub fn seed_cluster_lines<F>(
    num_lines: usize,
    mut get_line: F,
    extractor: &WordExtractor,
    cfg: &SeedConfig,
) -> SeedClusterResult
where
    F: FnMut(usize) -> Vec<u8>,
{
    let sig_bits = cfg.signature_bits.clamp(8, 256);
    let sig_words = sig_bits.div_ceil(64);
    let k = cfg.k.max(2);

    if num_lines < 2 {
        return SeedClusterResult {
            selected_words: Vec::new(),
            assignments: vec![0; num_lines],
            num_clusters: if num_lines == 0 { 0 } else { 1 },
            word_df: BTreeMap::new(),
        };
    }

    // Pass 1: Extract word sets per line (storing probe presence for first <= 1024 lines).
    let probe_len = num_lines.min(1024);
    let probe_words = probe_len.div_ceil(64);
    let mut word_df: BTreeMap<Vec<u8>, u32> = BTreeMap::new();
    let mut probe_sets: Vec<BTreeSet<Vec<u8>>> = Vec::with_capacity(probe_len);
    let mut line_words_cache: Vec<BTreeSet<Vec<u8>>> = Vec::with_capacity(num_lines);
    let mut tmp = BTreeSet::new();

    for i in 0..num_lines {
        let line = get_line(i);
        extractor.extract_into(&line, &mut tmp);
        for w in &tmp {
            *word_df.entry(w.clone()).or_insert(0) += 1;
        }
        if i < probe_len {
            probe_sets.push(tmp.clone());
        }
        line_words_cache.push(core::mem::take(&mut tmp));
    }

    // Rank words by Bernoulli entropy H_b(p) descending (ties broken lexicographically).
    // If too few features pass `cfg.min_word_entropy`, automatically relax the threshold
    // so lower-frequency sender/template tokens (1-5%) still contribute signature bits.
    let n_f = num_lines as f64;
    let mut candidates: Vec<(f64, Vec<u8>)> = Vec::new();
    for &(ent_floor, df_frac) in &[
        (cfg.min_word_entropy, cfg.min_df_fraction),
        (cfg.min_word_entropy.min(0.03), 0.0),
    ] {
        candidates.clear();
        let min_df = ((df_frac * n_f) as u32).max(2);
        let max_df = (num_lines as u32).saturating_sub(min_df);
        for (w, &df) in &word_df {
            if df < min_df || df > max_df {
                continue;
            }
            let p = (df as f64) / n_f;
            let h = bernoulli_entropy(p);
            if h >= ent_floor {
                candidates.push((h, w.clone()));
            }
        }
        if candidates.len() >= 8 {
            break;
        }
    }
    candidates.sort_by(|a, b| {
        b.0.partial_cmp(&a.0)
            .unwrap_or(core::cmp::Ordering::Equal)
            .then_with(|| a.1.cmp(&b.1))
    });

    // Greedy redundancy suppression using probe presence bitvectors.
    let mut selected: Vec<Vec<u8>> = Vec::with_capacity(sig_bits);
    let mut selected_probes: Vec<Vec<u64>> = Vec::with_capacity(sig_bits);
    let mut cur_probe = vec![0u64; probe_words];

    for (_, word) in candidates {
        if selected.len() >= sig_bits {
            break;
        }
        cur_probe.fill(0);
        for (i, pset) in probe_sets.iter().enumerate() {
            if pset.contains(&word) {
                cur_probe[i >> 6] |= 1u64 << (i & 63);
            }
        }
        let mut redundant = false;
        if cfg.dup_hamming_threshold > 0.0 && probe_len > 0 {
            let p_f = probe_len as f64;
            for prev in &selected_probes {
                let mut diff = 0u32;
                for w in 0..probe_words {
                    diff += (cur_probe[w] ^ prev[w]).count_ones();
                }
                let frac = (diff as f64) / p_f;
                if frac < cfg.dup_hamming_threshold || frac > (1.0 - cfg.dup_hamming_threshold) {
                    redundant = true;
                    break;
                }
            }
        }
        if !redundant {
            selected.push(word);
            selected_probes.push(cur_probe.clone());
        }
    }

    if selected.is_empty() {
        return SeedClusterResult {
            selected_words: Vec::new(),
            assignments: vec![0; num_lines],
            num_clusters: 1,
            word_df,
        };
    }

    // Build lookup map word -> bit index.
    let mut word_to_bit: BTreeMap<&[u8], usize> = BTreeMap::new();
    for (bit, w) in selected.iter().enumerate() {
        word_to_bit.insert(w.as_slice(), bit);
    }

    // Pack each line into a BitSig and deduplicate identical signatures.
    let mut line_sigs: Vec<BitSig> = Vec::with_capacity(num_lines);
    let mut unique_counts: BTreeMap<BitSig, u32> = BTreeMap::new();
    for wset in &line_words_cache {
        let mut sig = BitSig::default();
        for w in wset {
            if let Some(&bit) = word_to_bit.get(w.as_slice()) {
                sig.set_bit(bit);
            }
        }
        line_sigs.push(sig);
        *unique_counts.entry(sig).or_insert(0) += 1;
    }

    let uniques: Vec<(BitSig, u32)> = unique_counts.into_iter().collect();
    let num_bits_used = selected.len();

    let (unique_assign, num_clusters) = if uniques.len() <= 1 {
        (vec![0usize; uniques.len()], 1)
    } else {
        hamming_kmodes(
            &uniques,
            k.min(uniques.len()),
            num_bits_used,
            sig_words,
            cfg.max_kmodes_iters,
            cfg.seed,
        )
    };

    // Map unique signature assignments back to every line.
    let mut sig_to_cluster: BTreeMap<BitSig, usize> = BTreeMap::new();
    for (idx, &(sig, _)) in uniques.iter().enumerate() {
        sig_to_cluster.insert(sig, unique_assign[idx]);
    }
    let assignments: Vec<usize> = line_sigs
        .iter()
        .map(|s| *sig_to_cluster.get(s).unwrap_or(&0))
        .collect();

    let selected_words = selected
        .into_iter()
        .map(|b| String::from_utf8_lossy(&b).into_owned())
        .collect();

    SeedClusterResult {
        selected_words,
        assignments,
        num_clusters,
        word_df,
    }
}

/// Deduplicated weighted Hamming k-modes with deterministic k-modes++ initialization.
fn hamming_kmodes(
    uniques: &[(BitSig, u32)],
    k: usize,
    num_bits: usize,
    sig_words: usize,
    max_iters: usize,
    seed: u64,
) -> (Vec<usize>, usize) {
    let u = uniques.len();
    let mut rng = Rng64::new(seed);

    // Compute global majority bitvector.
    let mut global_ones = vec![0u64; num_bits];
    let mut total_w = 0u64;
    for &(sig, cnt) in uniques {
        total_w += cnt as u64;
        for b in 0..num_bits {
            if sig.get_bit(b) {
                global_ones[b] += cnt as u64;
            }
        }
    }
    let mut majority = BitSig::default();
    for b in 0..num_bits {
        if global_ones[b] * 2 > total_w {
            majority.set_bit(b);
        }
    }

    // k-modes++ initialization.
    let mut centroids: Vec<BitSig> = Vec::with_capacity(k);
    let mut best_first = 0usize;
    let mut best_score = 0u64;
    for (i, &(sig, cnt)) in uniques.iter().enumerate() {
        let score = (cnt as u64) * (sig.hamming(&majority, sig_words) as u64 + 1);
        if score > best_score {
            best_score = score;
            best_first = i;
        }
    }
    centroids.push(uniques[best_first].0);

    let mut min_dist = vec![u32::MAX; u];
    for _ in 1..k {
        let last = *centroids.last().unwrap();
        let mut sum_w = 0.0f64;
        for (i, &(sig, cnt)) in uniques.iter().enumerate() {
            let d = sig.hamming(&last, sig_words);
            if d < min_dist[i] {
                min_dist[i] = d;
            }
            let d_f = min_dist[i] as f64;
            sum_w += (cnt as f64) * d_f * d_f;
        }
        if sum_w <= 0.0 {
            break;
        }
        let target = rng.next_f64() * sum_w;
        let mut acc = 0.0f64;
        let mut picked = u - 1;
        for (i, &(_, cnt)) in uniques.iter().enumerate() {
            let d_f = min_dist[i] as f64;
            acc += (cnt as f64) * d_f * d_f;
            if acc >= target {
                picked = i;
                break;
            }
        }
        centroids.push(uniques[picked].0);
    }

    let k_eff = centroids.len();
    let mut assign = vec![0usize; u];

    for _iter in 0..max_iters {
        let mut changed = false;
        for (i, &(sig, _)) in uniques.iter().enumerate() {
            let mut best_c = 0usize;
            let mut best_d = u32::MAX;
            for (c, cent) in centroids.iter().enumerate() {
                let d = sig.hamming(cent, sig_words);
                if d < best_d {
                    best_d = d;
                    best_c = c;
                }
            }
            if assign[i] != best_c {
                assign[i] = best_c;
                changed = true;
            }
        }
        if !changed && _iter > 0 {
            break;
        }

        // Recompute bitwise majority centroids.
        let mut ones = vec![vec![0u64; num_bits]; k_eff];
        let mut counts = vec![0u64; k_eff];
        for (i, &(sig, cnt)) in uniques.iter().enumerate() {
            let c = assign[i];
            counts[c] += cnt as u64;
            for b in 0..num_bits {
                if sig.get_bit(b) {
                    ones[c][b] += cnt as u64;
                }
            }
        }
        for c in 0..k_eff {
            if counts[c] == 0 {
                continue;
            }
            let mut next_cent = BitSig::default();
            for b in 0..num_bits {
                if ones[c][b] * 2 > counts[c] {
                    next_cent.set_bit(b);
                }
            }
            centroids[c] = next_cent;
        }
    }

    // Compact non-empty cluster IDs to 0..num_clusters.
    let mut remap = vec![usize::MAX; k_eff];
    let mut next_id = 0usize;
    for &c in &assign {
        if remap[c] == usize::MAX {
            remap[c] = next_id;
            next_id += 1;
        }
    }
    for a in &mut assign {
        *a = remap[*a];
    }
    (assign, next_id)
}
