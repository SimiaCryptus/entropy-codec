use alloc::vec;
use alloc::vec::Vec;
use crate::alphabet::bits_needed;
use crate::error::CodecError;

/// Default deterministic seed for `CodeStrategy::FuzzyHuffman` when no explicit seed is provided.
pub const DEFAULT_FUZZY_SEED: u64 = 0x5F37_59DF_CAFE_BABEu64;

/// Entropy coding construction strategy.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CodeStrategy {
    /// Length-limited Canonical Huffman (optimal prefix-free compression, does not preserve sort order).
    CanonicalHuffman,
    /// Length-limited Fuzzy Huffman (optimal prefix-free compression with randomized 0/1 branch
    /// polarity at every internal tree node to obscure bit-bias; does not preserve sort order).
    FuzzyHuffman,
    /// Gilbert-Moore alphabetic code (fast linear construction, strictly sort-preserving).
    GilbertMoore,
    /// Garsia-Wachs optimal alphabetic binary tree (optimal prefix-free sort-preserving code).
    GarsiaWachs,
    /// Bit-renormalizing power-of-2 arithmetic coder (near-Shannon fractional bits, strictly sort-preserving).
    Arithmetic,
    /// Byte-renormalizing carry-propagating range coder (high-throughput fractional bits, strictly sort-preserving).
    Range,
    /// Small 1-3 layer neural network (with 0-1 self-attention layers) + arithmetic coder (strictly sort-preserving).
    Neural,
}

impl CodeStrategy {
    #[inline]
    pub fn is_sort_preserving(&self) -> bool {
        matches!(
            self,
            CodeStrategy::GilbertMoore
                | CodeStrategy::GarsiaWachs
                | CodeStrategy::Arithmetic
                | CodeStrategy::Range
                | CodeStrategy::Neural
        )
    }

    #[inline]
    pub fn is_arithmetic(&self) -> bool {
        matches!(self, CodeStrategy::Arithmetic | CodeStrategy::Range)
    }

    #[inline]
    pub fn is_neural(&self) -> bool {
        matches!(self, CodeStrategy::Neural)
    }

    /// Returns `true` for integer-bit prefix-free strategies where every symbol
    /// terminates on an exact bit boundary with zero carry propagation.
    #[inline]
    pub fn is_prefix_free(&self) -> bool {
        matches!(
            self,
            CodeStrategy::CanonicalHuffman
                | CodeStrategy::FuzzyHuffman
                | CodeStrategy::GilbertMoore
                | CodeStrategy::GarsiaWachs
        )
    }

    /// Returns `true` for byte-renormalizing coders that emit whole-byte chunks.
    #[inline]
    pub fn is_byte_renormalizing(&self) -> bool {
        matches!(self, CodeStrategy::Range)
    }

    /// Short canonical CLI name for this strategy.
    #[inline]
    pub fn as_str(&self) -> &'static str {
        match self {
            CodeStrategy::CanonicalHuffman => "huffman",
            CodeStrategy::FuzzyHuffman => "fuzzy-huffman",
            CodeStrategy::GilbertMoore => "gilbert-moore",
            CodeStrategy::GarsiaWachs => "garsia-wachs",
            CodeStrategy::Arithmetic => "arith",
            CodeStrategy::Range => "range",
            CodeStrategy::Neural => "neural",
        }
    }
}

/// A single MSB-first prefix-free codeword (up to 32 bits).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Codeword {
    /// Right-aligned codeword bits (the lowest `len` bits are significant, MSB-first).
    pub bits: u32,
    /// Bit length of the codeword (`1..=32`).
    pub len: u8,
}

/// Semantic meaning of a leaf in a prefix-free codebook.
///
/// The derived `Ord` places `Eos` strictly before all data symbols and intervals,
/// which ensures that in sort-preserving mode `prefix < prefix + suffix`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum CodeLeaf {
    /// End-of-stream sentinel (strictly smaller than all symbols).
    Eos,
    /// A single concrete symbol ID.
    Symbol(u32),
    /// Contiguous ordered range of unseen symbols `[start, end]` (inclusive),
    /// used in sort-preserving sparse alphabets.
    Interval { start: u32, end: u32 },
    /// Escape leaf for non-sort-preserving sparse/backoff coding.
    Escape,
    /// LZ77 sliding-window backreference sentinel (followed by length & distance parameters).
    Match,
}

/// Compiled prefix-free codebook mapping leaves to MSB-first codewords.
#[derive(Debug, Clone)]
pub struct Codebook {
    pub strategy: CodeStrategy,
    pub max_len: u8,
    pub entries: Vec<(CodeLeaf, Codeword)>,
}

impl Codebook {
    /// Builds a codebook using the specified strategy and maximum codeword length.
    ///
    /// For sort-preserving strategies (`GilbertMoore`, `GarsiaWachs`), `weighted_leaves`
    /// MUST be in strictly increasing logical order (e.g., `Eos`, then symbols/intervals
    /// in ascending symbol order).
    pub fn build(
        weighted_leaves: &[(CodeLeaf, u64)],
        strategy: CodeStrategy,
        max_len: u8,
    ) -> Result<Self, CodecError> {
        Self::build_with_seed(weighted_leaves, strategy, max_len, DEFAULT_FUZZY_SEED)
    }

    /// Builds a codebook using the specified strategy, maximum codeword length, and
    /// PRNG seed (used by `CodeStrategy::FuzzyHuffman` to randomize internal-node 0/1 polarity).
    pub fn build_with_seed(
        weighted_leaves: &[(CodeLeaf, u64)],
        strategy: CodeStrategy,
        max_len: u8,
        fuzzy_seed: u64,
    ) -> Result<Self, CodecError> {
        let n = weighted_leaves.len();
        if n == 0 {
            return Err(CodecError::EmptyModel);
        }
        if max_len == 0 || max_len > 24 {
            return Err(CodecError::InvalidConfig("max_len must be in 1..=24"));
        }
        let min_required_bits = bits_needed(n as u64).max(1);
        if max_len < min_required_bits {
            return Err(CodecError::InvalidConfig(
                "max_len too small to represent all leaves",
            ));
        }

        let codewords = match strategy {
            CodeStrategy::CanonicalHuffman => build_canonical_huffman(weighted_leaves, max_len),
            CodeStrategy::FuzzyHuffman => {
                build_fuzzy_huffman(weighted_leaves, max_len, fuzzy_seed)
            }
            CodeStrategy::GilbertMoore => build_gilbert_moore(weighted_leaves, max_len),
            CodeStrategy::GarsiaWachs => build_garsia_wachs(weighted_leaves, max_len),
            CodeStrategy::Arithmetic | CodeStrategy::Range | CodeStrategy::Neural => {
                return Err(CodecError::InvalidConfig(
                    "Codebook::build only supports prefix-free strategies; use CompiledCodec::compile / train_neural",
                ));
            }
        };

        let entries = weighted_leaves
            .iter()
            .zip(codewords.into_iter())
            .map(|(&(leaf, _), cw)| (leaf, cw))
            .collect();

        Ok(Self {
            strategy,
            max_len,
            entries,
        })
    }

    /// Reconstructs a Fuzzy Huffman codebook from `(leaf, bit_len)` pairs and a seed.
    pub fn from_fuzzy_lengths(
        leaf_lengths: &[(CodeLeaf, u8)],
        max_len: u8,
        seed: u64,
    ) -> Result<Self, CodecError> {
        if leaf_lengths.is_empty() {
            return Err(CodecError::EmptyModel);
        }
        let lengths: Vec<u8> = leaf_lengths.iter().map(|&(_, l)| l).collect();
        let codewords = assign_fuzzy_codewords(&lengths, seed);
        let entries = leaf_lengths
            .iter()
            .zip(codewords.into_iter())
            .map(|(&(leaf, _), cw)| (leaf, cw))
            .collect();
        Ok(Self {
            strategy: CodeStrategy::FuzzyHuffman,
            max_len,
            entries,
        })
    }

    /// Reconstructs a canonical Huffman codebook from `(leaf, bit_len)` pairs.
    pub fn from_canonical_lengths(
        leaf_lengths: &[(CodeLeaf, u8)],
        max_len: u8,
    ) -> Result<Self, CodecError> {
        if leaf_lengths.is_empty() {
            return Err(CodecError::EmptyModel);
        }
        let lengths: Vec<u8> = leaf_lengths.iter().map(|&(_, l)| l).collect();
        let codewords = assign_canonical_codewords(&lengths);
        let entries = leaf_lengths
            .iter()
            .zip(codewords.into_iter())
            .map(|(&(leaf, _), cw)| (leaf, cw))
            .collect();
        Ok(Self {
            strategy: CodeStrategy::CanonicalHuffman,
            max_len,
            entries,
        })
    }

    /// Reconstructs an alphabetic (sort-preserving) codebook from ordered `(leaf, bit_len)` pairs
    /// whose depths form a complete binary tree (as produced by Garsia-Wachs).
    pub fn from_alphabetic_lengths(
        leaf_lengths: &[(CodeLeaf, u8)],
        strategy: CodeStrategy,
        max_len: u8,
    ) -> Result<Self, CodecError> {
        if leaf_lengths.is_empty() {
            return Err(CodecError::EmptyModel);
        }
        let lengths: Vec<u8> = leaf_lengths.iter().map(|&(_, l)| l).collect();
        let codewords = assign_alphabetic_codewords_from_depths(&lengths)?;
        let entries = leaf_lengths
            .iter()
            .zip(codewords.into_iter())
            .map(|(&(leaf, _), cw)| (leaf, cw))
            .collect();
        Ok(Self {
            strategy,
            max_len,
            entries,
        })
    }
}

/// Package-Merge length-limited Canonical Huffman coding.
fn build_canonical_huffman(weighted_leaves: &[(CodeLeaf, u64)], max_len: u8) -> Vec<Codeword> {
    let n = weighted_leaves.len();
    if n == 1 {
        return vec![Codeword { bits: 0, len: 1 }];
    }

    let lengths = package_merge_lengths(weighted_leaves, max_len);
    assign_canonical_codewords(&lengths)
}

/// Package-Merge length-limited Fuzzy Huffman coding with randomized 0/1 internal-node polarity.
fn build_fuzzy_huffman(
    weighted_leaves: &[(CodeLeaf, u64)],
    max_len: u8,
    seed: u64,
) -> Vec<Codeword> {
    let n = weighted_leaves.len();
    if n == 1 {
        let bit = fuzzy_flip_bit(seed, 0, 0);
        return vec![Codeword { bits: bit, len: 1 }];
    }

    let lengths = package_merge_lengths(weighted_leaves, max_len);
    assign_fuzzy_codewords(&lengths, seed)
}

/// Derives an independent per-state 64-bit seed from a codec-level `seed` and `salt` (SplitMix64).
#[inline]
pub fn mix_fuzzy_seed(seed: u64, salt: u64) -> u64 {
    let mut z = seed.wrapping_add(salt.wrapping_mul(0x9E37_79B9_7F4A_7C15));
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

#[inline]
fn fuzzy_flip_bit(seed: u64, depth: u8, canonical_prefix: u32) -> u32 {
    let mut z = seed
        ^ (depth as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
        ^ (canonical_prefix as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    ((z ^ (z >> 31)) & 1) as u32
}

/// Assigns Fuzzy Huffman MSB-first codewords from a slice of bit lengths and a seed.
///
/// Starts from canonical codewords (preserving exact optimal lengths) and independently flips
/// the 0/1 branch polarity at every internal node `(depth, canonical_prefix)` of the Huffman tree.
/// Because any two distinct leaves share the exact same canonical prefix up to their first
/// diverging bit, they see the exact same flip bit at that node and remain strictly prefix-free.
pub fn assign_fuzzy_codewords(lengths: &[u8], seed: u64) -> Vec<Codeword> {
    let canonical = assign_canonical_codewords(lengths);
    canonical
        .into_iter()
        .map(|cw| {
            if cw.len == 0 {
                return cw;
            }
            let mut bits = 0u32;
            for d in 0..cw.len {
                let prefix = if d == 0 {
                    0
                } else {
                    cw.bits >> (cw.len - d)
                };
                let orig_bit = (cw.bits >> (cw.len - 1 - d)) & 1;
                let flip = fuzzy_flip_bit(seed, d, prefix);
                bits = (bits << 1) | (orig_bit ^ flip);
            }
            Codeword { bits, len: cw.len }
        })
        .collect()
}

#[derive(Clone, Copy)]
enum PkgNode {
    Leaf(usize),
    Pair(u32, u32),
}

/// Exact Package-Merge algorithm producing optimal codeword lengths `<= max_len`.
pub fn package_merge_lengths(weighted_leaves: &[(CodeLeaf, u64)], max_len: u8) -> Vec<u8> {
    let n = weighted_leaves.len();
    if n <= 1 {
        return vec![1; n];
    }

    // Sort leaf indices by (weight, original_index)
    let mut order: Vec<(u64, usize)> = weighted_leaves
        .iter()
        .enumerate()
        .map(|(i, &(_, w))| (w.max(1), i))
        .collect();
    order.sort_unstable();

    let mut arena: Vec<PkgNode> = Vec::with_capacity(n * (max_len as usize) * 2);
    let mut base_leaves: Vec<(u64, u32)> = Vec::with_capacity(n);
    for &(w, orig_idx) in &order {
        let id = arena.len() as u32;
        arena.push(PkgNode::Leaf(orig_idx));
        base_leaves.push((w, id));
    }

    let mut prev = base_leaves.clone();

    for _level in 2..=max_len {
        let pair_count = prev.len() / 2;
        let mut paired: Vec<(u64, u32)> = Vec::with_capacity(pair_count);
        for k in 0..pair_count {
            let (w1, id1) = prev[2 * k];
            let (w2, id2) = prev[2 * k + 1];
            let id = arena.len() as u32;
            arena.push(PkgNode::Pair(id1, id2));
            paired.push((w1.saturating_add(w2), id));
        }

        // Merge sorted `base_leaves` and sorted `paired`
        let mut curr: Vec<(u64, u32)> = Vec::with_capacity(base_leaves.len() + paired.len());
        let (mut i, mut j) = (0usize, 0usize);
        while i < base_leaves.len() && j < paired.len() {
            if base_leaves[i].0 <= paired[j].0 {
                curr.push(base_leaves[i]);
                i += 1;
            } else {
                curr.push(paired[j]);
                j += 1;
            }
        }
        curr.extend_from_slice(&base_leaves[i..]);
        curr.extend_from_slice(&paired[j..]);
        prev = curr;
    }

    let mut lengths = vec![0u8; n];
    let take = (2 * n - 2).min(prev.len());
    let mut stack: Vec<u32> = Vec::with_capacity(take * 2);
    for &(_, id) in &prev[..take] {
        stack.push(id);
    }
    while let Some(id) = stack.pop() {
        match arena[id as usize] {
            PkgNode::Leaf(orig_idx) => lengths[orig_idx] += 1,
            PkgNode::Pair(a, b) => {
                stack.push(a);
                stack.push(b);
            }
        }
    }
    lengths
}

/// Assigns canonical Huffman MSB-first codewords from a slice of bit lengths.
pub fn assign_canonical_codewords(lengths: &[u8]) -> Vec<Codeword> {
    let n = lengths.len();
    let mut order: Vec<(u8, usize)> = lengths
        .iter()
        .enumerate()
        .map(|(i, &l)| (l, i))
        .collect();
    order.sort_unstable();

    let mut out = vec![Codeword::default(); n];
    let mut code: u32 = 0;
    let mut prev_len: u8 = 0;

    for (len, idx) in order {
        if len == 0 {
            continue;
        }
        code <<= len - prev_len;
        out[idx] = Codeword { bits: code, len };
        code += 1;
        prev_len = len;
    }
    out
}

/// Gilbert-Moore order-preserving alphabetic prefix-free code (pure integer arithmetic, `no_std`).
fn build_gilbert_moore(weighted_leaves: &[(CodeLeaf, u64)], max_len: u8) -> Vec<Codeword> {
    let n = weighted_leaves.len();
    if n == 1 {
        return vec![Codeword { bits: 0, len: 1 }];
    }

    let weights: Vec<u64> = weighted_leaves.iter().map(|&(_, w)| w.max(1)).collect();
    if let Some(cws) = try_gilbert_moore(&weights, max_len) {
        return cws;
    }

    // Weight-flooring binary search to satisfy max_len while preserving order
    let max_w = *weights.iter().max().unwrap_or(&1);
    let mut lo = 1u64;
    let mut hi = max_w;
    let mut best = None;
    while lo <= hi {
        let mid = lo + (hi - lo) / 2;
        let floored: Vec<u64> = weights.iter().map(|&w| w.max(mid)).collect();
        if let Some(cws) = try_gilbert_moore(&floored, max_len) {
            best = Some(cws);
            hi = mid.saturating_sub(1);
            if mid == 1 {
                break;
            }
        } else {
            lo = mid.saturating_add(1);
        }
    }
    if let Some(cws) = best {
        return cws;
    }

    // Fallback: balanced alphabetic tree (guaranteed <= ceil(log2(n)) <= max_len)
    let uniform = vec![1u64; n];
    let depths = garsia_wachs_depths(&uniform);
    assign_alphabetic_codewords_from_depths(&depths).expect("uniform depths are valid")
}

fn try_gilbert_moore(weights: &[u64], max_len: u8) -> Option<Vec<Codeword>> {
    let total: u128 = weights.iter().map(|&w| w as u128).sum();
    let mut out = Vec::with_capacity(weights.len());
    let mut cum: u128 = 0;

    for &w in weights {
        let w128 = w as u128;
        // len = ceil(log2(total / w)) + 1
        let mut len: u8 = 1;
        while (w128 << (len - 1)) < total {
            len += 1;
            if len > max_len {
                return None;
            }
        }
        len += 1;
        if len > max_len {
            return None;
        }
        // Midpoint = (2 * cum + w) / (2 * total), take top `len` bits
        let num = (cum * 2 + w128) << len;
        let den = total * 2;
        let bits = (num / den) as u32;
        out.push(Codeword { bits, len });
        cum += w128;
    }
    Some(out)
}

/// Garsia-Wachs optimal alphabetic binary tree with length-limiting.
fn build_garsia_wachs(weighted_leaves: &[(CodeLeaf, u64)], max_len: u8) -> Vec<Codeword> {
    let n = weighted_leaves.len();
    if n == 1 {
        return vec![Codeword { bits: 0, len: 1 }];
    }

    let weights: Vec<u64> = weighted_leaves.iter().map(|&(_, w)| w.max(1)).collect();
    let depths = garsia_wachs_depths(&weights);
    if depths.iter().copied().max().unwrap_or(0) <= max_len {
        return assign_alphabetic_codewords_from_depths(&depths)
            .expect("Garsia-Wachs depths always form a valid alphabetic tree");
    }

    // Binary search smallest weight floor that brings max depth <= max_len
    let max_w = *weights.iter().max().unwrap_or(&1);
    let mut lo = 1u64;
    let mut hi = max_w;
    let mut best_depths = None;
    while lo <= hi {
        let mid = lo + (hi - lo) / 2;
        let floored: Vec<u64> = weights.iter().map(|&w| w.max(mid)).collect();
        let d = garsia_wachs_depths(&floored);
        if d.iter().copied().max().unwrap_or(0) <= max_len {
            best_depths = Some(d);
            if mid == 1 {
                break;
            }
            hi = mid - 1;
        } else {
            lo = mid + 1;
        }
    }

    let final_depths = best_depths.unwrap_or_else(|| {
        let uniform = vec![1u64; n];
        garsia_wachs_depths(&uniform)
    });
    assign_alphabetic_codewords_from_depths(&final_depths)
        .expect("floored Garsia-Wachs depths always form a valid alphabetic tree")
}

/// Phase 1 + Phase 2 of Garsia-Wachs: computes optimal alphabetic leaf depths.
fn garsia_wachs_depths(weights: &[u64]) -> Vec<u8> {
    let n = weights.len();
    if n <= 1 {
        return vec![1; n];
    }

    // Nodes 0..n are leaves; nodes n.. are internal nodes storing (left, right).
    let mut internal: Vec<(u32, u32)> = Vec::with_capacity(n - 1);
    let mut work: Vec<(u64, u32)> = weights
        .iter()
        .enumerate()
        .map(|(i, &w)| (w.max(1), i as u32))
        .collect();

    while work.len() > 1 {
        // Find leftmost k such that w[k] <= w[k+2] (with w[len] = +inf)
        let mut k = 0usize;
        while k + 2 < work.len() && work[k].0 > work[k + 2].0 {
            k += 1;
        }
        let left_id = work[k].1;
        let right_id = work[k + 1].1;
        let sum = work[k].0.saturating_add(work[k + 1].0);
        let new_id = (n + internal.len()) as u32;
        internal.push((left_id, right_id));

        work.remove(k + 1);
        work.remove(k);

        // Re-insert immediately to the right of the rightmost element to the left of k with weight >= sum
        let mut ins = k;
        while ins > 0 && work[ins - 1].0 < sum {
            ins -= 1;
        }
        work.insert(ins, (sum, new_id));
    }

    // Compute leaf depths by iterative DFS
    let mut depths = vec![0u8; n];
    let mut stack: Vec<(u32, u8)> = Vec::with_capacity(n);
    stack.push((work[0].1, 0));
    while let Some((node, d)) = stack.pop() {
        if (node as usize) < n {
            depths[node as usize] = d;
        } else {
            let (l, r) = internal[(node as usize) - n];
            stack.push((r, d + 1));
            stack.push((l, d + 1));
        }
    }
    depths
}

/// Phase 3 of Garsia-Wachs: reconstructs exact order-preserving prefix-free codewords
/// from an ordered sequence of leaf depths forming a complete binary tree.
pub fn assign_alphabetic_codewords_from_depths(depths: &[u8]) -> Result<Vec<Codeword>, CodecError> {
    let n = depths.len();
    if n == 0 {
        return Err(CodecError::EmptyModel);
    }
    if n == 1 {
        return Ok(vec![Codeword { bits: 0, len: 1 }]);
    }

    // Bottom-up stack reduction: adjacent nodes of equal depth merge into a parent at depth - 1.
    let mut internal: Vec<(u32, u32)> = Vec::with_capacity(n - 1);
    let mut stack: Vec<(u32, u8)> = Vec::with_capacity(32);

    for (i, &d) in depths.iter().enumerate() {
        if d == 0 || d > 32 {
            return Err(CodecError::InvalidFormat("invalid alphabetic code depth"));
        }
        stack.push((i as u32, d));
        while stack.len() >= 2 && stack[stack.len() - 1].1 == stack[stack.len() - 2].1 {
            let (r_id, rd) = stack.pop().unwrap();
            let (l_id, _) = stack.pop().unwrap();
            if rd == 0 {
                return Err(CodecError::InvalidFormat("alphabetic tree depth underflow"));
            }
            let new_id = (n + internal.len()) as u32;
            internal.push((l_id, r_id));
            stack.push((new_id, rd - 1));
        }
    }

    if stack.len() != 1 || stack[0].1 != 0 {
        return Err(CodecError::InvalidFormat(
            "alphabetic depths do not form a complete binary tree",
        ));
    }

    let mut out = vec![Codeword::default(); n];
    let mut dfs: Vec<(u32, u32, u8)> = Vec::with_capacity(n);
    dfs.push((stack[0].0, 0, 0));
    while let Some((node, code, len)) = dfs.pop() {
        if (node as usize) < n {
            out[node as usize] = Codeword { bits: code, len };
        } else {
            let (l, r) = internal[(node as usize) - n];
            dfs.push((r, (code << 1) | 1, len + 1));
            dfs.push((l, code << 1, len + 1));
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_prefix_free(cws: &[Codeword]) {
        for i in 0..cws.len() {
            for j in (i + 1)..cws.len() {
                let a = cws[i];
                let b = cws[j];
                let min_len = a.len.min(b.len);
                let pa = a.bits >> (a.len - min_len);
                let pb = b.bits >> (b.len - min_len);
                assert_ne!(pa, pb, "codewords {:?} and {:?} share a prefix", a, b);
            }
        }
    }

    fn assert_order_preserving(cws: &[Codeword]) {
        for i in 0..cws.len() - 1 {
            let a = cws[i];
            let b = cws[i + 1];
            let min_len = a.len.min(b.len);
            let pa = a.bits >> (a.len - min_len);
            let pb = b.bits >> (b.len - min_len);
            assert!(
                pa < pb,
                "order violation at {}: {:?} (prefix {:b}) vs {:?} (prefix {:b})",
                i,
                a,
                pa,
                b,
                pb
            );
        }
    }

    #[test]
    fn canonical_huffman_length_limited() {
        // Skewed Fibonacci-like weights that would exceed length 10 without limiting
        let mut leaves = Vec::new();
        let mut w = 1u64;
        for i in 0..20u32 {
            leaves.push((CodeLeaf::Symbol(i), w));
            w = w.saturating_mul(2);
        }
        let cb = Codebook::build(&leaves, CodeStrategy::CanonicalHuffman, 8).unwrap();
        let cws: Vec<Codeword> = cb.entries.iter().map(|&(_, cw)| cw).collect();
        assert_prefix_free(&cws);
        assert!(cws.iter().all(|cw| cw.len <= 8));
    }

    #[test]
    fn fuzzy_huffman_preserves_lengths_is_prefix_free_and_varies_by_seed() {
        let mut leaves = Vec::new();
        let mut w = 1u64;
        for i in 0..20u32 {
            leaves.push((CodeLeaf::Symbol(i), w));
            w = w.saturating_mul(2);
        }
        let canon = Codebook::build(&leaves, CodeStrategy::CanonicalHuffman, 8).unwrap();
        let fuzzy_a = Codebook::build_with_seed(&leaves, CodeStrategy::FuzzyHuffman, 8, 12345).unwrap();
        let fuzzy_b = Codebook::build_with_seed(&leaves, CodeStrategy::FuzzyHuffman, 8, 67890).unwrap();

        let cws_a: Vec<Codeword> = fuzzy_a.entries.iter().map(|&(_, cw)| cw).collect();
        let cws_b: Vec<Codeword> = fuzzy_b.entries.iter().map(|&(_, cw)| cw).collect();
        assert_prefix_free(&cws_a);
        assert_prefix_free(&cws_b);
        assert!(cws_a.iter().all(|cw| cw.len <= 8));

        // Exact same codeword lengths as Canonical Huffman (zero compression penalty)
        for i in 0..leaves.len() {
            assert_eq!(canon.entries[i].1.len, fuzzy_a.entries[i].1.len);
            assert_eq!(canon.entries[i].1.len, fuzzy_b.entries[i].1.len);
        }

        // Bit patterns differ from canonical and across seeds
        assert_ne!(
            canon.entries.iter().map(|&(_, c)| c.bits).collect::<Vec<_>>(),
            cws_a.iter().map(|c| c.bits).collect::<Vec<_>>()
        );
        assert_ne!(
            cws_a.iter().map(|c| c.bits).collect::<Vec<_>>(),
            cws_b.iter().map(|c| c.bits).collect::<Vec<_>>()
        );

        // Reconstruction from (leaf, len) + seed is exact
        let leaf_lens: Vec<(CodeLeaf, u8)> = fuzzy_a
            .entries
            .iter()
            .map(|&(l, cw)| (l, cw.len))
            .collect();
        let rebuilt = Codebook::from_fuzzy_lengths(&leaf_lens, 8, 12345).unwrap();
        assert_eq!(fuzzy_a.entries, rebuilt.entries);
    }

    #[test]
    fn gilbert_moore_is_prefix_free_and_ordered() {
        let leaves: Vec<(CodeLeaf, u64)> = (0..16u32)
            .map(|i| (CodeLeaf::Symbol(i), ((i * 7 + 3) % 19 + 1) as u64))
            .collect();
        let cb = Codebook::build(&leaves, CodeStrategy::GilbertMoore, 12).unwrap();
        let cws: Vec<Codeword> = cb.entries.iter().map(|&(_, cw)| cw).collect();
        assert_prefix_free(&cws);
        assert_order_preserving(&cws);
        assert!(cws.iter().all(|cw| cw.len <= 12));
    }

    #[test]
    fn garsia_wachs_is_prefix_free_ordered_and_length_limited() {
        let weights = [100, 1, 50, 2, 1, 200, 3, 1, 1, 80, 4, 150, 1, 2, 1, 60];
        let leaves: Vec<(CodeLeaf, u64)> = weights
            .iter()
            .enumerate()
            .map(|(i, &w)| (CodeLeaf::Symbol(i as u32), w))
            .collect();
        let cb = Codebook::build(&leaves, CodeStrategy::GarsiaWachs, 7).unwrap();
        let cws: Vec<Codeword> = cb.entries.iter().map(|&(_, cw)| cw).collect();
        assert_prefix_free(&cws);
        assert_order_preserving(&cws);
        assert!(cws.iter().all(|cw| cw.len <= 7));
    }
}
