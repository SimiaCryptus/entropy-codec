//! Multi-Codec Cost Table Accumulation, Per-Codec Statistics, Opt-In Per-Symbol DB Export,
//! and Pure-Rust `#![no_std]` Streaming PCA Analysis.
//!
//! - **Phase 1**: Evaluates $M \ge 1$ compatible [`CompiledCodec`] instances over a shared
//!   input symbol stream, producing a per-symbol cost table $W \in \mathbb{R}^{N \times M}$,
//!   exact per-codec statistics ([`CodecBankStats`]), and opt-in per-symbol database exports
//!   (compact binary `.ecdb`, CSV, or JSONL).
//! - **Phase 2**: Runs streaming Principal Component Analysis over $W$ (with selectable
//!   row-centered, excess-over-oracle, or column-centered preprocessing and optional block
//!   smoothing) in $O(M^2)$ memory using a deterministic `#![no_std]` Jacobi eigensolver.

use alloc::format;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

use crate::alphabet::{AlphabetKind, WordSlices};
use crate::codec::CompiledCodec;
use crate::error::CodecError;
use crate::format::crc32;
use crate::interleaved::InterleavedSegment;

/// Magic header for compact binary columnar per-symbol encoding databases (`.ecdb`).
pub const ECDB_MAGIC: &[u8; 4] = b"ECDB";
/// Current `.ecdb` binary format version.
pub const ECDB_VERSION: u8 = 1;

// ---------------------------------------------------------------------------
// Pure `#![no_std]` deterministic f64 helpers
// ---------------------------------------------------------------------------

/// Pure `#![no_std]` deterministic `sqrt(x)` for `f64` via Newton-Raphson.
#[inline]
pub(crate) fn sqrt_f64(x: f64) -> f64 {
    if x <= 0.0 || !x.is_finite() {
        return if x == 0.0 { 0.0 } else { f64::NAN };
    }
    // Initial guess from IEEE-754 exponent halving
    let bits = x.to_bits();
    let exp = ((bits >> 52) & 0x7FF) as i64 - 1023;
    let half_exp = (exp >> 1) + 1023;
    let mut g = f64::from_bits(((half_exp as u64) << 52) | (bits & 0x000F_FFFF_FFFF_FFFF));
    if g <= 0.0 || !g.is_finite() {
        g = x;
    }
    for _ in 0..8 {
        g = 0.5 * (g + x / g);
    }
    g
}

/// Checks whether two [`AlphabetKind`] values share the same input symbolization.
#[inline]
pub fn alphabets_are_compatible(a: AlphabetKind, b: AlphabetKind) -> bool {
    match (a, b) {
        (AlphabetKind::Bytes, AlphabetKind::Bytes) => true,
        (AlphabetKind::Utf8, AlphabetKind::Utf8) => true,
        (
            AlphabetKind::Tokens { vocab_size: va },
            AlphabetKind::Tokens { vocab_size: vb },
        ) => va == vb,
        (AlphabetKind::Words { .. }, AlphabetKind::Words { .. }) => true,
        _ => false,
    }
}

/// Partitions a heterogeneous list of candidate codecs into compatibility groups
/// sharing the same input coder ([`AlphabetKind`]).
///
/// Returns groups as `(AlphabetKind, Vec<usize>)` preserving original indices.
pub fn group_compatible_codecs(codecs: &[CompiledCodec]) -> Vec<(AlphabetKind, Vec<usize>)> {
    let mut groups: Vec<(AlphabetKind, Vec<usize>)> = Vec::new();
    for (idx, codec) in codecs.iter().enumerate() {
        let alpha = codec.alphabet();
        if let Some((_, members)) = groups
            .iter_mut()
            .find(|(a, _)| alphabets_are_compatible(*a, alpha))
        {
            members.push(idx);
        } else {
            groups.push((alpha, vec![idx]));
        }
    }
    groups
}

// ---------------------------------------------------------------------------
// Phase 1: Per-Symbol Cost Table & Per-Codec Statistics
// ---------------------------------------------------------------------------

/// Accumulated per-symbol bit-cost table $W \in \mathbb{R}^{N \times M}$ across $M$
/// compatible codecs sharing the same input symbolization.
#[derive(Debug, Clone)]
pub struct CostTable {
    /// Input alphabet shared by all $M$ codecs.
    pub alphabet: AlphabetKind,
    /// Total raw input byte length (for bits-per-byte & compression ratio).
    pub total_bytes: usize,
    /// Number of symbols $N$ in the cost table (literal fallthrough count if LZ77 was applied).
    pub num_symbols: usize,
    /// Number of LZ77 matches skipped ahead of this table (0 when LZ77 is disabled).
    pub lz77_matches: usize,
    /// Optional symbol IDs (length `num_symbols` for non-word alphabets).
    pub symbols: Vec<u32>,
    /// Byte offset of each symbol in the original input (length `num_symbols`).
    pub byte_offsets: Vec<u64>,
    /// Byte length of each symbol in the original input (length `num_symbols`).
    pub byte_lens: Vec<u16>,
    /// Per-codec bit costs stored column-major: `costs[codec_idx][sym_idx]`.
    pub costs: Vec<Vec<f64>>,
}

impl CostTable {
    /// Number of candidate codecs $M$.
    #[inline]
    pub fn num_codecs(&self) -> usize {
        self.costs.len()
    }

    /// Evaluates all $M$ compatible `Bytes` codecs on `input` in `Lockstep`.
    pub fn from_bytes(codecs: &[CompiledCodec], input: &[u8]) -> Result<Self, CodecError> {
        if codecs.is_empty() {
            return Err(CodecError::InvalidConfig(
                "CostTable requires at least 1 codec",
            ));
        }
        let alpha = codecs[0].alphabet();
        if alpha != AlphabetKind::Bytes {
            return Err(CodecError::InvalidConfig(
                "CostTable::from_bytes requires AlphabetKind::Bytes codecs",
            ));
        }
        for c in &codecs[1..] {
            if !alphabets_are_compatible(alpha, c.alphabet()) {
                return Err(CodecError::InvalidConfig(
                    "all codecs in CostTable must share the same input alphabet",
                ));
            }
        }
        let n = input.len();
        let symbols: Vec<u32> = input.iter().map(|&b| b as u32).collect();
        let byte_offsets: Vec<u64> = (0..n as u64).collect();
        let byte_lens: Vec<u16> = vec![1u16; n];
        let mut costs = vec![Vec::with_capacity(n); codecs.len()];
        for (ci, codec) in codecs.iter().enumerate() {
            let mut state = 0u32;
            let col = &mut costs[ci];
            for &b in input {
                let (bits, next_state) = codec.symbol_surprisal(state, b as u32)?;
                col.push(bits);
                state = next_state;
            }
        }
        Ok(Self {
            alphabet: AlphabetKind::Bytes,
            total_bytes: n,
            num_symbols: n,
            lz77_matches: 0,
            symbols,
            byte_offsets,
            byte_lens,
            costs,
        })
    }

    /// Evaluates all $M$ compatible `Utf8` codecs on `text` in `Lockstep`.
    pub fn from_str(codecs: &[CompiledCodec], text: &str) -> Result<Self, CodecError> {
        if codecs.is_empty() {
            return Err(CodecError::InvalidConfig(
                "CostTable requires at least 1 codec",
            ));
        }
        let alpha = codecs[0].alphabet();
        if alpha != AlphabetKind::Utf8 {
            return Err(CodecError::InvalidConfig(
                "CostTable::from_str requires AlphabetKind::Utf8 codecs",
            ));
        }
        for c in &codecs[1..] {
            if !alphabets_are_compatible(alpha, c.alphabet()) {
                return Err(CodecError::InvalidConfig(
                    "all codecs in CostTable must share the same input alphabet",
                ));
            }
        }
        let mut symbols = Vec::new();
        let mut byte_offsets = Vec::new();
        let mut byte_lens = Vec::new();
        for (off, ch) in text.char_indices() {
            symbols.push(ch as u32);
            byte_offsets.push(off as u64);
            byte_lens.push(ch.len_utf8() as u16);
        }
        let n = symbols.len();
        let mut costs = vec![Vec::with_capacity(n); codecs.len()];
        for (ci, codec) in codecs.iter().enumerate() {
            let mut state = 0u32;
            let col = &mut costs[ci];
            for &sym in &symbols {
                let (bits, next_state) = codec.symbol_surprisal(state, sym)?;
                col.push(bits);
                state = next_state;
            }
        }
        Ok(Self {
            alphabet: AlphabetKind::Utf8,
            total_bytes: text.len(),
            num_symbols: n,
            lz77_matches: 0,
            symbols,
            byte_offsets,
            byte_lens,
            costs,
        })
    }

    /// Evaluates all $M$ compatible codecs on a generic symbol slice in `Lockstep`.
    pub fn from_symbols(
        codecs: &[CompiledCodec],
        symbols: &[u32],
        total_bytes: usize,
    ) -> Result<Self, CodecError> {
        if codecs.is_empty() {
            return Err(CodecError::InvalidConfig(
                "CostTable requires at least 1 codec",
            ));
        }
        let alpha = codecs[0].alphabet();
        for c in &codecs[1..] {
            if !alphabets_are_compatible(alpha, c.alphabet()) {
                return Err(CodecError::InvalidConfig(
                    "all codecs in CostTable must share the same input alphabet",
                ));
            }
        }
        let n = symbols.len();
        let byte_offsets: Vec<u64> = (0..n as u64).collect();
        let byte_lens: Vec<u16> = vec![1u16; n];
        let mut costs = vec![Vec::with_capacity(n); codecs.len()];
        for (ci, codec) in codecs.iter().enumerate() {
            let mut state = 0u32;
            let col = &mut costs[ci];
            for &sym in symbols {
                let (bits, next_state) = codec.symbol_surprisal(state, sym)?;
                col.push(bits);
                state = next_state;
            }
        }
        Ok(Self {
            alphabet: alpha,
            total_bytes,
            num_symbols: n,
            lz77_matches: 0,
            symbols: symbols.to_vec(),
            byte_offsets,
            byte_lens,
            costs,
        })
    }

    /// Evaluates all $M$ compatible `Words` codecs on raw bytes in `Lockstep`.
    pub fn from_words(codecs: &[CompiledCodec], input: &[u8]) -> Result<Self, CodecError> {
        if codecs.is_empty() {
            return Err(CodecError::InvalidConfig(
                "CostTable requires at least 1 codec",
            ));
        }
        let alpha = codecs[0].alphabet();
        if !matches!(alpha, AlphabetKind::Words { .. }) {
            return Err(CodecError::InvalidConfig(
                "CostTable::from_words requires AlphabetKind::Words codecs",
            ));
        }
        for c in &codecs[1..] {
            if !alphabets_are_compatible(alpha, c.alphabet()) {
                return Err(CodecError::InvalidConfig(
                    "all codecs in CostTable must share the same input alphabet",
                ));
            }
        }
        let words: Vec<&[u8]> = WordSlices::new(input).collect();
        let n = words.len();
        let mut byte_offsets = Vec::with_capacity(n);
        let mut byte_lens = Vec::with_capacity(n);
        let mut off = 0u64;
        for w in &words {
            byte_offsets.push(off);
            byte_lens.push(w.len().min(u16::MAX as usize) as u16);
            off += w.len() as u64;
        }
        let mut costs = vec![Vec::with_capacity(n); codecs.len()];
        for (ci, codec) in codecs.iter().enumerate() {
            let mut state = 0u32;
            let col = &mut costs[ci];
            for &w in &words {
                let (bits, next_state, _) = codec.word_surprisal(state, w)?;
                col.push(bits);
                state = next_state;
            }
        }
        Ok(Self {
            alphabet: alpha,
            total_bytes: input.len(),
            num_symbols: n,
            lz77_matches: 0,
            symbols: Vec::new(),
            byte_offsets,
            byte_lens,
            costs,
        })
    }

    /// Computes exact per-codec statistics ([`CodecBankStats`]) from this cost table.
    ///
    /// If `segments` is provided (mapped to indices in `0..self.num_codecs()`), also
    /// populates per-codec assigned symbol counts, segment counts, and mean segment length.
    pub fn compute_stats(&self, segments: Option<&[InterleavedSegment]>) -> CodecBankStats {
        let m = self.num_codecs();
        let n = self.num_symbols;
        if m == 0 {
            return CodecBankStats {
                total_bytes: self.total_bytes,
                total_symbols: n,
                lz77_literals: n,
                lz77_matches: self.lz77_matches,
                oracle_total_bits: 0.0,
                codecs: Vec::new(),
                correlation_matrix: Vec::new(),
            };
        }

        let mut oracle_wins = vec![0usize; m];
        let mut unique_win_bits = vec![0.0f64; m];
        let mut total_regret = vec![0.0f64; m];
        let mut oracle_total_bits = 0.0f64;

        for i in 0..n {
            let mut best_m = 0usize;
            let mut best_v = self.costs[0][i];
            let mut second_v = f64::INFINITY;
            for c in 1..m {
                let v = self.costs[c][i];
                if v < best_v {
                    second_v = best_v;
                    best_v = v;
                    best_m = c;
                } else if v < second_v {
                    second_v = v;
                }
            }
            oracle_wins[best_m] += 1;
            oracle_total_bits += best_v;
            if m > 1 && second_v.is_finite() {
                unique_win_bits[best_m] += (second_v - best_v).max(0.0);
            }
            for c in 0..m {
                total_regret[c] += (self.costs[c][i] - best_v).max(0.0);
            }
        }

        let mut assigned_symbols = vec![0usize; m];
        let mut assigned_segments = vec![0usize; m];
        if let Some(segs) = segments {
            for seg in segs {
                if seg.codec_index < m {
                    assigned_symbols[seg.codec_index] += seg.symbol_len;
                    assigned_segments[seg.codec_index] += 1;
                }
            }
        }

        let mut means = vec![0.0f64; m];
        let mut stds = vec![0.0f64; m];
        let mut stats = Vec::with_capacity(m);

        for c in 0..m {
            let col = &self.costs[c];
            let total_bits: f64 = col.iter().copied().sum();
            let mean = if n > 0 { total_bits / (n as f64) } else { 0.0 };
            means[c] = mean;
            let var = if n > 1 {
                col.iter().map(|&v| (v - mean) * (v - mean)).sum::<f64>() / ((n - 1) as f64)
            } else {
                0.0
            };
            let std = sqrt_f64(var.max(0.0));
            stds[c] = std;

            let (p50, p90, p99) = if n > 0 {
                let mut sorted = col.clone();
                sorted.sort_by(|a, b| a.total_cmp(b));
                let q = |p: f64| -> f64 {
                    let idx = ((p * ((n - 1) as f64)) as usize).min(n - 1);
                    sorted[idx]
                };
                (q(0.50), q(0.90), q(0.99))
            } else {
                (0.0, 0.0, 0.0)
            };

            let bpb = if self.total_bytes > 0 {
                total_bits / (self.total_bytes as f64)
            } else {
                0.0
            };
            let ratio = if total_bits > 0.0 && self.total_bytes > 0 {
                (self.total_bytes as f64 * 8.0) / total_bits
            } else {
                0.0
            };
            let mean_seg_len = if assigned_segments[c] > 0 {
                assigned_symbols[c] as f64 / assigned_segments[c] as f64
            } else {
                0.0
            };

            stats.push(CodecStat {
                codec_index: c,
                total_bits,
                bits_per_symbol: mean,
                bits_per_byte: bpb,
                compression_ratio: ratio,
                mean_surprisal: mean,
                std_surprisal: std,
                p50_surprisal: p50,
                p90_surprisal: p90,
                p99_surprisal: p99,
                oracle_wins: oracle_wins[c],
                oracle_share: if n > 0 {
                    oracle_wins[c] as f64 / n as f64
                } else {
                    0.0
                },
                unique_win_bits: unique_win_bits[c],
                mean_regret_vs_oracle: if n > 0 {
                    total_regret[c] / n as f64
                } else {
                    0.0
                },
                assigned_symbols: assigned_symbols[c],
                assigned_segments: assigned_segments[c],
                mean_segment_len: mean_seg_len,
            });
        }

        // Pairwise Pearson correlation matrix over per-symbol bit costs
        let mut corr = vec![vec![0.0f64; m]; m];
        for a in 0..m {
            corr[a][a] = 1.0;
            for b in (a + 1)..m {
                let denom = stds[a] * stds[b];
                let r = if n > 1 && denom > 1e-12 {
                    let mut cov = 0.0f64;
                    for i in 0..n {
                        cov += (self.costs[a][i] - means[a]) * (self.costs[b][i] - means[b]);
                    }
                    (cov / ((n - 1) as f64 * denom)).clamp(-1.0, 1.0)
                } else {
                    0.0
                };
                corr[a][b] = r;
                corr[b][a] = r;
            }
        }

        CodecBankStats {
            total_bytes: self.total_bytes,
            total_symbols: n,
            lz77_literals: n,
            lz77_matches: self.lz77_matches,
            oracle_total_bits,
            codecs: stats,
            correlation_matrix: corr,
        }
    }

    /// Runs streaming PCA over this cost table.
    pub fn run_pca(&self, config: &PcaConfig) -> PcaSummary {
        run_pca_on_costs(&self.costs, config)
    }

    /// Exports the opt-in per-symbol encoding database in compact binary columnar `.ecdb` format.
    ///
    /// Layout:
    /// - `"ECDB"` (4B), `version` (1B), `flags` (1B), `num_codecs` (u16 LE), `num_symbols` (u64 LE)
    /// - `selected_codec_indices` (`num_codecs * u16 LE`)
    /// - Per-symbol records: `symbol_idx(u64)`, `byte_offset(u64)`, `byte_len(u16)`,
    ///   `symbol_id(u32)`, `oracle_codec(u16)`, `oracle_bits(f32)`, `margin_bits(f32)`,
    ///   `assigned_codec(u16)`, `segment_id(u32)`, `regret_bits(f32)`, `costs[0..K](f32)`
    /// - Trailing IEEE 802.3 CRC-32 (4B LE).
    pub fn export_symbol_db_ecdb(
        &self,
        selected_codecs: Option<&[usize]>,
        segments: Option<&[InterleavedSegment]>,
    ) -> Vec<u8> {
        let cols: Vec<usize> = match selected_codecs {
            Some(sel) if !sel.is_empty() => sel.to_vec(),
            _ => (0..self.num_codecs()).collect(),
        };
        let k = cols.len();
        let n = self.num_symbols;
        let (assigned, seg_ids) = expand_segment_assignments(n, segments);

        let rec_bytes = 8 + 8 + 2 + 4 + 2 + 4 + 4 + 2 + 4 + 4 + k * 4;
        let mut out = Vec::with_capacity(24 + k * 2 + n * rec_bytes);
        out.extend_from_slice(ECDB_MAGIC);
        out.push(ECDB_VERSION);
        out.push(if segments.is_some() { 1u8 } else { 0u8 });
        out.extend_from_slice(&(k as u16).to_le_bytes());
        out.extend_from_slice(&(n as u64).to_le_bytes());
        for &ci in &cols {
            out.extend_from_slice(&(ci as u16).to_le_bytes());
        }

        let m = self.num_codecs();
        for i in 0..n {
            let (oracle_c, oracle_b, margin_b) = self.oracle_at(i, m);
            let a_c = assigned[i];
            let a_bits = if (a_c as usize) < m {
                self.costs[a_c as usize][i]
            } else {
                oracle_b
            };
            let regret = (a_bits - oracle_b).max(0.0) as f32;
            let sym_id = self.symbols.get(i).copied().unwrap_or(0);
            let off = self.byte_offsets.get(i).copied().unwrap_or(i as u64);
            let blen = self.byte_lens.get(i).copied().unwrap_or(1);

            out.extend_from_slice(&(i as u64).to_le_bytes());
            out.extend_from_slice(&off.to_le_bytes());
            out.extend_from_slice(&blen.to_le_bytes());
            out.extend_from_slice(&sym_id.to_le_bytes());
            out.extend_from_slice(&(oracle_c as u16).to_le_bytes());
            out.extend_from_slice(&(oracle_b as f32).to_le_bytes());
            out.extend_from_slice(&(margin_b as f32).to_le_bytes());
            out.extend_from_slice(&a_c.to_le_bytes());
            out.extend_from_slice(&seg_ids[i].to_le_bytes());
            out.extend_from_slice(&regret.to_le_bytes());
            for &ci in &cols {
                let v = self.costs[ci][i] as f32;
                out.extend_from_slice(&v.to_le_bytes());
            }
        }
        let checksum = crc32(&out);
        out.extend_from_slice(&checksum.to_le_bytes());
        out
    }

    /// Exports the opt-in per-symbol encoding database as CSV (with optional `window_size >= 1`
    /// block aggregation for compact inspection on large files).
    pub fn export_symbol_db_csv(
        &self,
        selected_codecs: Option<&[usize]>,
        segments: Option<&[InterleavedSegment]>,
        window_size: usize,
    ) -> String {
        let cols: Vec<usize> = match selected_codecs {
            Some(sel) if !sel.is_empty() => sel.to_vec(),
            _ => (0..self.num_codecs()).collect(),
        };
        let win = window_size.max(1);
        let n = self.num_symbols;
        let m = self.num_codecs();
        let (assigned, seg_ids) = expand_segment_assignments(n, segments);

        let mut out = String::new();
        out.push_str(
            "symbol_idx,byte_offset,byte_len,symbol_id,oracle_codec,oracle_bits,margin_bits,assigned_codec,segment_id,regret_bits",
        );
        for &ci in &cols {
            out.push_str(&format!(",c{}_bits", ci));
        }
        out.push('\n');

        let mut i = 0usize;
        while i < n {
            let end = (i + win).min(n);
            let cnt = (end - i) as f64;
            let off = self.byte_offsets.get(i).copied().unwrap_or(i as u64);
            let blen: u64 = (i..end)
                .map(|j| self.byte_lens.get(j).copied().unwrap_or(1) as u64)
                .sum();
            let sym_id = self.symbols.get(i).copied().unwrap_or(0);

            let mut oracle_sum = 0.0f64;
            let mut margin_sum = 0.0f64;
            let mut regret_sum = 0.0f64;
            let mut last_oracle = 0usize;
            for j in i..end {
                let (oc, ob, mb) = self.oracle_at(j, m);
                last_oracle = oc;
                oracle_sum += ob;
                margin_sum += mb;
                let ac = assigned[j] as usize;
                let ab = if ac < m { self.costs[ac][j] } else { ob };
                regret_sum += (ab - ob).max(0.0);
            }

            out.push_str(&format!(
                "{},{},{},{},{},{:.4},{:.4},{},{},{:.4}",
                i,
                off,
                blen,
                sym_id,
                last_oracle,
                oracle_sum / cnt,
                margin_sum / cnt,
                assigned[i],
                seg_ids[i],
                regret_sum / cnt,
            ));
            for &ci in &cols {
                let avg: f64 = self.costs[ci][i..end].iter().copied().sum::<f64>() / cnt;
                out.push_str(&format!(",{:.4}", avg));
            }
            out.push('\n');
            i = end;
        }
        out
    }

    /// Exports the opt-in per-symbol encoding database as JSONL.
    pub fn export_symbol_db_jsonl(
        &self,
        selected_codecs: Option<&[usize]>,
        segments: Option<&[InterleavedSegment]>,
        window_size: usize,
    ) -> String {
        let cols: Vec<usize> = match selected_codecs {
            Some(sel) if !sel.is_empty() => sel.to_vec(),
            _ => (0..self.num_codecs()).collect(),
        };
        let win = window_size.max(1);
        let n = self.num_symbols;
        let m = self.num_codecs();
        let (assigned, seg_ids) = expand_segment_assignments(n, segments);

        let mut out = String::new();
        let mut i = 0usize;
        while i < n {
            let end = (i + win).min(n);
            let cnt = (end - i) as f64;
            let off = self.byte_offsets.get(i).copied().unwrap_or(i as u64);
            let blen: u64 = (i..end)
                .map(|j| self.byte_lens.get(j).copied().unwrap_or(1) as u64)
                .sum();
            let sym_id = self.symbols.get(i).copied().unwrap_or(0);

            let mut oracle_sum = 0.0f64;
            let mut margin_sum = 0.0f64;
            let mut regret_sum = 0.0f64;
            let mut last_oracle = 0usize;
            for j in i..end {
                let (oc, ob, mb) = self.oracle_at(j, m);
                last_oracle = oc;
                oracle_sum += ob;
                margin_sum += mb;
                let ac = assigned[j] as usize;
                let ab = if ac < m { self.costs[ac][j] } else { ob };
                regret_sum += (ab - ob).max(0.0);
            }

            out.push_str(&format!(
                "{{\"symbol_idx\":{},\"byte_offset\":{},\"byte_len\":{},\"symbol_id\":{},\"oracle_codec\":{},\"oracle_bits\":{:.4},\"margin_bits\":{:.4},\"assigned_codec\":{},\"segment_id\":{},\"regret_bits\":{:.4},\"costs\":[",
                i,
                off,
                blen,
                sym_id,
                last_oracle,
                oracle_sum / cnt,
                margin_sum / cnt,
                assigned[i],
                seg_ids[i],
                regret_sum / cnt,
            ));
            for (idx, &ci) in cols.iter().enumerate() {
                if idx > 0 {
                    out.push(',');
                }
                let avg: f64 = self.costs[ci][i..end].iter().copied().sum::<f64>() / cnt;
                out.push_str(&format!("{:.4}", avg));
            }
            out.push_str("]}\n");
            i = end;
        }
        out
    }

    #[inline]
    fn oracle_at(&self, i: usize, m: usize) -> (usize, f64, f64) {
        let mut best_c = 0usize;
        let mut best_v = self.costs[0][i];
        let mut second_v = f64::INFINITY;
        for c in 1..m {
            let v = self.costs[c][i];
            if v < best_v {
                second_v = best_v;
                best_v = v;
                best_c = c;
            } else if v < second_v {
                second_v = v;
            }
        }
        let margin = if m > 1 && second_v.is_finite() {
            (second_v - best_v).max(0.0)
        } else {
            0.0
        };
        (best_c, best_v, margin)
    }
}

fn expand_segment_assignments(
    n: usize,
    segments: Option<&[InterleavedSegment]>,
) -> (Vec<u16>, Vec<u32>) {
    let mut assigned = vec![u16::MAX; n];
    let mut seg_ids = vec![0u32; n];
    if let Some(segs) = segments {
        for (sid, seg) in segs.iter().enumerate() {
            let end = (seg.symbol_start + seg.symbol_len).min(n);
            for i in seg.symbol_start..end {
                assigned[i] = seg.codec_index as u16;
                seg_ids[i] = sid as u32;
            }
        }
    }
    (assigned, seg_ids)
}

/// Per-codec encoding statistics across the input stream.
#[derive(Debug, Clone, PartialEq)]
pub struct CodecStat {
    pub codec_index: usize,
    pub total_bits: f64,
    pub bits_per_symbol: f64,
    pub bits_per_byte: f64,
    pub compression_ratio: f64,
    pub mean_surprisal: f64,
    pub std_surprisal: f64,
    pub p50_surprisal: f64,
    pub p90_surprisal: f64,
    pub p99_surprisal: f64,
    pub oracle_wins: usize,
    pub oracle_share: f64,
    pub unique_win_bits: f64,
    pub mean_regret_vs_oracle: f64,
    pub assigned_symbols: usize,
    pub assigned_segments: usize,
    pub mean_segment_len: f64,
}

/// Aggregate per-codec encoding statistics for a candidate codec bank.
#[derive(Debug, Clone, PartialEq)]
pub struct CodecBankStats {
    pub total_bytes: usize,
    pub total_symbols: usize,
    pub lz77_literals: usize,
    pub lz77_matches: usize,
    pub oracle_total_bits: f64,
    pub codecs: Vec<CodecStat>,
    pub correlation_matrix: Vec<Vec<f64>>,
}

impl CodecBankStats {
    /// Serializes the summary statistics to deterministic JSON (zero external dependencies).
    pub fn to_json(&self, codec_labels: Option<&[String]>) -> String {
        let mut out = String::new();
        out.push_str("{\n");
        out.push_str(&format!("  \"total_bytes\": {},\n", self.total_bytes));
        out.push_str(&format!("  \"total_symbols\": {},\n", self.total_symbols));
        out.push_str(&format!("  \"lz77_literals\": {},\n", self.lz77_literals));
        out.push_str(&format!("  \"lz77_matches\": {},\n", self.lz77_matches));
        out.push_str(&format!(
            "  \"oracle_total_bits\": {:.4},\n",
            self.oracle_total_bits
        ));
        out.push_str("  \"codecs\": [\n");
        for (idx, c) in self.codecs.iter().enumerate() {
            if idx > 0 {
                out.push_str(",\n");
            }
            let label = codec_labels
                .and_then(|ls| ls.get(c.codec_index))
                .map(|s| json_escape(s))
                .unwrap_or_else(|| format!("codec_{}", c.codec_index));
            out.push_str(&format!(
                "    {{\"index\": {}, \"label\": \"{}\", \"total_bits\": {:.4}, \"bits_per_symbol\": {:.6}, \"bits_per_byte\": {:.6}, \"compression_ratio\": {:.4}, \"mean_surprisal\": {:.6}, \"std_surprisal\": {:.6}, \"p50\": {:.4}, \"p90\": {:.4}, \"p99\": {:.4}, \"oracle_wins\": {}, \"oracle_share\": {:.6}, \"unique_win_bits\": {:.4}, \"mean_regret_vs_oracle\": {:.6}, \"assigned_symbols\": {}, \"assigned_segments\": {}, \"mean_segment_len\": {:.2}}}",
                c.codec_index,
                label,
                c.total_bits,
                c.bits_per_symbol,
                c.bits_per_byte,
                c.compression_ratio,
                c.mean_surprisal,
                c.std_surprisal,
                c.p50_surprisal,
                c.p90_surprisal,
                c.p99_surprisal,
                c.oracle_wins,
                c.oracle_share,
                c.unique_win_bits,
                c.mean_regret_vs_oracle,
                c.assigned_symbols,
                c.assigned_segments,
                c.mean_segment_len,
            ));
        }
        out.push_str("\n  ],\n  \"correlation_matrix\": [\n");
        for (r, row) in self.correlation_matrix.iter().enumerate() {
            if r > 0 {
                out.push_str(",\n");
            }
            out.push_str("    [");
            for (j, &v) in row.iter().enumerate() {
                if j > 0 {
                    out.push_str(", ");
                }
                out.push_str(&format!("{:.5}", v));
            }
            out.push(']');
        }
        out.push_str("\n  ]\n}\n");
        out
    }
}

/// Export format for the opt-in per-symbol encoding database.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SymbolDbFormat {
    /// Compact binary columnar `.ecdb` with CRC-32.
    BinaryEcdb,
    /// Comma-separated values.
    Csv,
    /// Line-delimited JSON objects.
    Jsonl,
}

// ---------------------------------------------------------------------------
// Streaming $O(M^2)$-memory accumulator (stats + PCA scatter)
// ---------------------------------------------------------------------------

/// Streaming single-pass accumulator that computes per-codec statistics and the $M \times M$
/// PCA covariance matrix in $O(M^2)$ memory without retaining the full $N \times M$ cost table.
#[derive(Debug, Clone)]
pub struct StreamingCostAccumulator {
    num_codecs: usize,
    preprocess: PcaPreprocess,
    window_size: usize,
    total_symbols: usize,
    total_bytes: usize,
    oracle_total_bits: f64,
    // Per-codec running totals
    col_sum: Vec<f64>,
    col_sum_sq: Vec<f64>,
    oracle_wins: Vec<usize>,
    unique_win_bits: Vec<f64>,
    total_regret: Vec<f64>,
    // Window buffer for PCA smoothing
    win_buf: Vec<f64>,
    win_fill: usize,
    // PCA streaming moments over transformed vectors x in R^M
    pca_count: usize,
    pca_sum: Vec<f64>,
    pca_sum_outer: Vec<f64>, // flat M*M symmetric
}

impl StreamingCostAccumulator {
    pub fn new(num_codecs: usize, preprocess: PcaPreprocess, window_size: usize) -> Self {
        Self {
            num_codecs,
            preprocess,
            window_size: window_size.max(1),
            total_symbols: 0,
            total_bytes: 0,
            oracle_total_bits: 0.0,
            col_sum: vec![0.0; num_codecs],
            col_sum_sq: vec![0.0; num_codecs],
            oracle_wins: vec![0; num_codecs],
            unique_win_bits: vec![0.0; num_codecs],
            total_regret: vec![0.0; num_codecs],
            win_buf: vec![0.0; num_codecs],
            win_fill: 0,
            pca_count: 0,
            pca_sum: vec![0.0; num_codecs],
            pca_sum_outer: vec![0.0; num_codecs * num_codecs],
        }
    }

    /// Feeds one symbol's bit-cost vector `row` (length `num_codecs`) and raw byte length.
    pub fn push_symbol_costs(&mut self, row: &[f64], byte_len: usize) {
        let m = self.num_codecs;
        debug_assert_eq!(row.len(), m);
        if m == 0 {
            return;
        }
        self.total_symbols += 1;
        self.total_bytes += byte_len;

        let mut best_c = 0usize;
        let mut best_v = row[0];
        let mut second_v = f64::INFINITY;
        for c in 0..m {
            let v = row[c];
            self.col_sum[c] += v;
            self.col_sum_sq[c] += v * v;
            if c > 0 {
                if v < best_v {
                    second_v = best_v;
                    best_v = v;
                    best_c = c;
                } else if v < second_v {
                    second_v = v;
                }
            }
            self.win_buf[c] += v;
        }
        self.oracle_wins[best_c] += 1;
        self.oracle_total_bits += best_v;
        if m > 1 && second_v.is_finite() {
            self.unique_win_bits[best_c] += (second_v - best_v).max(0.0);
        }
        for c in 0..m {
            self.total_regret[c] += (row[c] - best_v).max(0.0);
        }

        self.win_fill += 1;
        if self.win_fill == self.window_size {
            self.flush_window_to_pca();
        }
    }

    fn flush_window_to_pca(&mut self) {
        if self.win_fill == 0 {
            return;
        }
        let m = self.num_codecs;
        let inv = 1.0 / (self.win_fill as f64);
        let mut x = vec![0.0f64; m];
        for c in 0..m {
            x[c] = self.win_buf[c] * inv;
            self.win_buf[c] = 0.0;
        }
        self.win_fill = 0;

        apply_row_preprocess(&mut x, self.preprocess);
        self.pca_count += 1;
        for a in 0..m {
            let xa = x[a];
            self.pca_sum[a] += xa;
            let base = a * m;
            for b in a..m {
                self.pca_sum_outer[base + b] += xa * x[b];
            }
        }
    }

    /// Finalizes the streaming PCA summary (without symbol scores, which require a second pass).
    pub fn finish_pca(&mut self, max_components: usize) -> PcaSummary {
        self.flush_window_to_pca();
        let m = self.num_codecs;
        let n = self.pca_count;
        if m == 0 || n == 0 {
            return PcaSummary::empty(m, self.preprocess, self.window_size);
        }
        let mut cov = vec![0.0f64; m * m];
        if n > 1 {
            let inv_n = 1.0 / (n as f64);
            let inv_dof = 1.0 / ((n - 1) as f64);
            for a in 0..m {
                let ma = self.pca_sum[a] * inv_n;
                for b in a..m {
                    let mb = self.pca_sum[b] * inv_n;
                    let val = (self.pca_sum_outer[a * m + b] - (n as f64) * ma * mb) * inv_dof;
                    cov[a * m + b] = val;
                    cov[b * m + a] = val;
                }
            }
        }
        finish_pca_from_covariance(
            &cov,
            m,
            n,
            self.preprocess,
            self.window_size,
            max_components,
            None,
        )
    }

    /// Returns running per-codec statistics (with quantiles set to `0.0` in streaming mode).
    pub fn finish_stats(&self) -> CodecBankStats {
        let m = self.num_codecs;
        let n = self.total_symbols;
        let mut codecs = Vec::with_capacity(m);
        for c in 0..m {
            let total_bits = self.col_sum[c];
            let mean = if n > 0 { total_bits / n as f64 } else { 0.0 };
            let var = if n > 1 {
                ((self.col_sum_sq[c] - (n as f64) * mean * mean) / ((n - 1) as f64)).max(0.0)
            } else {
                0.0
            };
            let bpb = if self.total_bytes > 0 {
                total_bits / self.total_bytes as f64
            } else {
                0.0
            };
            let ratio = if total_bits > 0.0 && self.total_bytes > 0 {
                (self.total_bytes as f64 * 8.0) / total_bits
            } else {
                0.0
            };
            codecs.push(CodecStat {
                codec_index: c,
                total_bits,
                bits_per_symbol: mean,
                bits_per_byte: bpb,
                compression_ratio: ratio,
                mean_surprisal: mean,
                std_surprisal: sqrt_f64(var),
                p50_surprisal: 0.0,
                p90_surprisal: 0.0,
                p99_surprisal: 0.0,
                oracle_wins: self.oracle_wins[c],
                oracle_share: if n > 0 {
                    self.oracle_wins[c] as f64 / n as f64
                } else {
                    0.0
                },
                unique_win_bits: self.unique_win_bits[c],
                mean_regret_vs_oracle: if n > 0 {
                    self.total_regret[c] / n as f64
                } else {
                    0.0
                },
                assigned_symbols: 0,
                assigned_segments: 0,
                mean_segment_len: 0.0,
            });
        }
        CodecBankStats {
            total_bytes: self.total_bytes,
            total_symbols: n,
            lz77_literals: n,
            lz77_matches: 0,
            oracle_total_bits: self.oracle_total_bits,
            codecs,
            correlation_matrix: Vec::new(),
        }
    }
}

// ---------------------------------------------------------------------------
// Phase 2: Pure-Rust `#![no_std]` Streaming PCA Engine
// ---------------------------------------------------------------------------

/// Row preprocessing mode applied to the per-symbol bit-cost matrix before PCA.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PcaPreprocess {
    /// Subtract each row's mean across codecs (double-centered with covariance centering).
    /// Removes intrinsic symbol entropy so PCs isolate inter-codec regime divergence.
    RowCentered,
    /// Subtract each row's oracle minimum (`W[i,m] - min_k W[i,k]`).
    /// Highlights non-negative specialization penalties.
    ExcessOverOracle,
    /// Column-centered raw bit costs (PC1 typically captures intrinsic symbol difficulty).
    ColumnCentered,
}

impl Default for PcaPreprocess {
    fn default() -> Self {
        PcaPreprocess::RowCentered
    }
}

impl PcaPreprocess {
    pub fn as_str(&self) -> &'static str {
        match self {
            PcaPreprocess::RowCentered => "row-centered",
            PcaPreprocess::ExcessOverOracle => "excess-over-oracle",
            PcaPreprocess::ColumnCentered => "column-centered",
        }
    }
}

/// Configuration for cross-codec PCA analysis.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PcaConfig {
    /// Matrix preprocessing mode (default: `RowCentered`).
    pub preprocess: PcaPreprocess,
    /// Block averaging window size in symbols (`1` = raw per-symbol, `>1` = macroscopic regime smoothing).
    pub window_size: usize,
    /// Maximum principal components to retain (`0` = keep all $M$).
    pub max_components: usize,
    /// Whether to materialize per-sample PC score trajectories $Z \in \mathbb{R}^{N' \times r}$.
    /// Defaults to `false` (summary-only by default; opt-in on request).
    pub compute_scores: bool,
}

impl Default for PcaConfig {
    fn default() -> Self {
        Self {
            preprocess: PcaPreprocess::RowCentered,
            window_size: 1,
            max_components: 8,
            compute_scores: false,
        }
    }
}

/// Summary of PCA across the candidate codec bank.
#[derive(Debug, Clone, PartialEq)]
pub struct PcaSummary {
    pub num_samples: usize,
    pub num_codecs: usize,
    pub preprocess: PcaPreprocess,
    pub window_size: usize,
    /// Eigenvalues sorted descending (length `num_codecs`).
    pub eigenvalues: Vec<f64>,
    /// Fraction of variance explained by each PC (length `num_codecs`).
    pub explained_variance_ratio: Vec<f64>,
    /// Cumulative explained variance ratio (length `num_codecs`).
    pub cumulative_variance: Vec<f64>,
    /// Codec loadings $V \in \mathbb{R}^{M \times r}$: `codec_loadings[codec_idx][pc_idx]`.
    pub codec_loadings: Vec<Vec<f64>>,
    /// Optional projected symbol/window scores $Z \in \mathbb{R}^{N' \times r}$ (only when `compute_scores == true`).
    pub symbol_scores: Option<Vec<Vec<f64>>>,
}

impl PcaSummary {
    fn empty(num_codecs: usize, preprocess: PcaPreprocess, window_size: usize) -> Self {
        Self {
            num_samples: 0,
            num_codecs,
            preprocess,
            window_size,
            eigenvalues: vec![0.0; num_codecs],
            explained_variance_ratio: vec![0.0; num_codecs],
            cumulative_variance: vec![0.0; num_codecs],
            codec_loadings: vec![Vec::new(); num_codecs],
            symbol_scores: None,
        }
    }

    /// Number of retained principal components $r$.
    #[inline]
    pub fn rank(&self) -> usize {
        self.codec_loadings.first().map(|v| v.len()).unwrap_or(0)
    }

    /// Effective dimensionality: smallest $k$ such that cumulative explained variance $\ge \text{threshold}$.
    pub fn effective_dimensions(&self, threshold: f64) -> usize {
        for (i, &cum) in self.cumulative_variance.iter().enumerate() {
            if cum >= threshold {
                return i + 1;
            }
        }
        self.cumulative_variance.len()
    }

    /// Serializes the PCA summary to deterministic JSON.
    pub fn to_json(&self, codec_labels: Option<&[String]>) -> String {
        let mut out = String::new();
        out.push_str("{\n");
        out.push_str(&format!("  \"num_samples\": {},\n", self.num_samples));
        out.push_str(&format!("  \"num_codecs\": {},\n", self.num_codecs));
        out.push_str(&format!(
            "  \"preprocess\": \"{}\",\n",
            self.preprocess.as_str()
        ));
        out.push_str(&format!("  \"window_size\": {},\n", self.window_size));
        out.push_str(&format!("  \"rank\": {},\n", self.rank()));
        out.push_str(&format!(
            "  \"effective_dim_95\": {},\n",
            self.effective_dimensions(0.95)
        ));

        out.push_str("  \"eigenvalues\": [");
        for (i, &v) in self.eigenvalues.iter().enumerate() {
            if i > 0 {
                out.push_str(", ");
            }
            out.push_str(&format!("{:.6}", v));
        }
        out.push_str("],\n  \"explained_variance_ratio\": [");
        for (i, &v) in self.explained_variance_ratio.iter().enumerate() {
            if i > 0 {
                out.push_str(", ");
            }
            out.push_str(&format!("{:.6}", v));
        }
        out.push_str("],\n  \"cumulative_variance\": [");
        for (i, &v) in self.cumulative_variance.iter().enumerate() {
            if i > 0 {
                out.push_str(", ");
            }
            out.push_str(&format!("{:.6}", v));
        }
        out.push_str("],\n  \"codec_loadings\": [\n");
        for (c, row) in self.codec_loadings.iter().enumerate() {
            if c > 0 {
                out.push_str(",\n");
            }
            let label = codec_labels
                .and_then(|ls| ls.get(c))
                .map(|s| json_escape(s))
                .unwrap_or_else(|| format!("codec_{}", c));
            out.push_str(&format!("    {{\"index\": {}, \"label\": \"{}\", \"loadings\": [", c, label));
            for (j, &v) in row.iter().enumerate() {
                if j > 0 {
                    out.push_str(", ");
                }
                out.push_str(&format!("{:.6}", v));
            }
            out.push_str("]}");
        }
        out.push_str("\n  ]");
        if let Some(ref scores) = self.symbol_scores {
            out.push_str(",\n  \"symbol_scores\": [\n");
            for (i, row) in scores.iter().enumerate() {
                if i > 0 {
                    out.push_str(",\n");
                }
                out.push_str("    [");
                for (j, &v) in row.iter().enumerate() {
                    if j > 0 {
                        out.push_str(", ");
                    }
                    out.push_str(&format!("{:.5}", v));
                }
                out.push(']');
            }
            out.push_str("\n  ]");
        }
        out.push_str("\n}\n");
        out
    }
}

#[inline]
fn apply_row_preprocess(row: &mut [f64], mode: PcaPreprocess) {
    let m = row.len();
    if m == 0 {
        return;
    }
    match mode {
        PcaPreprocess::RowCentered => {
            let mean: f64 = row.iter().copied().sum::<f64>() / (m as f64);
            for v in row.iter_mut() {
                *v -= mean;
            }
        }
        PcaPreprocess::ExcessOverOracle => {
            let mut min_v = row[0];
            for &v in &row[1..] {
                if v < min_v {
                    min_v = v;
                }
            }
            for v in row.iter_mut() {
                *v -= min_v;
            }
        }
        PcaPreprocess::ColumnCentered => {}
    }
}

/// Runs streaming PCA on column-major `costs[codec_idx][sym_idx]`.
pub fn run_pca_on_costs(costs: &[Vec<f64>], config: &PcaConfig) -> PcaSummary {
    let m = costs.len();
    let n_raw = if m > 0 { costs[0].len() } else { 0 };
    let win = config.window_size.max(1);
    if m == 0 || n_raw == 0 {
        return PcaSummary::empty(m, config.preprocess, win);
    }

    // Build windowed preprocessed sample rows (streaming covariance in O(M^2))
    let num_samples = (n_raw + win - 1) / win;
    let mut sum = vec![0.0f64; m];
    let mut sum_outer = vec![0.0f64; m * m];
    let mut row = vec![0.0f64; m];

    for b in 0..num_samples {
        let start = b * win;
        let end = (start + win).min(n_raw);
        let inv = 1.0 / ((end - start) as f64);
        for c in 0..m {
            let s: f64 = costs[c][start..end].iter().copied().sum();
            row[c] = s * inv;
        }
        apply_row_preprocess(&mut row, config.preprocess);
        for a in 0..m {
            let xa = row[a];
            sum[a] += xa;
            let base = a * m;
            for b_col in a..m {
                sum_outer[base + b_col] += xa * row[b_col];
            }
        }
    }

    let mut means = vec![0.0f64; m];
    let inv_n = 1.0 / (num_samples as f64);
    for c in 0..m {
        means[c] = sum[c] * inv_n;
    }

    let mut cov = vec![0.0f64; m * m];
    if num_samples > 1 {
        let inv_dof = 1.0 / ((num_samples - 1) as f64);
        for a in 0..m {
            for b in a..m {
                let val = (sum_outer[a * m + b] - (num_samples as f64) * means[a] * means[b])
                    * inv_dof;
                cov[a * m + b] = val;
                cov[b * m + a] = val;
            }
        }
    }

    let mut summary = finish_pca_from_covariance(
        &cov,
        m,
        num_samples,
        config.preprocess,
        win,
        config.max_components,
        None,
    );

    // Optional second pass to compute symbol/window PC trajectories Z = (X - mean) V
    if config.compute_scores {
        let rank = summary.rank();
        let mut scores = Vec::with_capacity(num_samples);
        for b in 0..num_samples {
            let start = b * win;
            let end = (start + win).min(n_raw);
            let inv = 1.0 / ((end - start) as f64);
            for c in 0..m {
                let s: f64 = costs[c][start..end].iter().copied().sum();
                row[c] = s * inv;
            }
            apply_row_preprocess(&mut row, config.preprocess);
            for c in 0..m {
                row[c] -= means[c];
            }
            let mut z = vec![0.0f64; rank];
            for r in 0..rank {
                let mut acc = 0.0f64;
                for c in 0..m {
                    acc += row[c] * summary.codec_loadings[c][r];
                }
                z[r] = acc;
            }
            scores.push(z);
        }
        summary.symbol_scores = Some(scores);
    }

    summary
}

fn finish_pca_from_covariance(
    cov: &[f64],
    m: usize,
    num_samples: usize,
    preprocess: PcaPreprocess,
    window_size: usize,
    max_components: usize,
    symbol_scores: Option<Vec<Vec<f64>>>,
) -> PcaSummary {
    let (evals, evecs) = jacobi_symmetric_eigen(cov, m);
    let total_var: f64 = evals.iter().map(|&v| v.max(0.0)).sum();
    let mut explained = Vec::with_capacity(m);
    let mut cumulative = Vec::with_capacity(m);
    let mut cum = 0.0f64;
    for &ev in &evals {
        let ratio = if total_var > 1e-15 {
            ev.max(0.0) / total_var
        } else {
            0.0
        };
        cum = (cum + ratio).min(1.0);
        explained.push(ratio);
        cumulative.push(cum);
    }

    let rank = if max_components == 0 {
        m
    } else {
        max_components.min(m)
    };
    let mut codec_loadings = vec![vec![0.0f64; rank]; m];
    for c in 0..m {
        for r in 0..rank {
            codec_loadings[c][r] = evecs[c * m + r];
        }
    }

    PcaSummary {
        num_samples,
        num_codecs: m,
        preprocess,
        window_size,
        eigenvalues: evals,
        explained_variance_ratio: explained,
        cumulative_variance: cumulative,
        codec_loadings,
        symbol_scores,
    }
}

/// Pure `#![no_std]` deterministic cyclic Jacobi eigensolver for an $m \times m$ real
/// symmetric matrix stored row-major in `sym_mat`.
///
/// Returns `(eigenvalues_desc, eigenvectors_row_major)` where column `r` (`evecs[c * m + r]`)
/// is the unit eigenvector for `eigenvalues_desc[r]`, with deterministic sign canonicalization
/// (the component of largest magnitude in each eigenvector is positive).
pub(crate) fn jacobi_symmetric_eigen(sym_mat: &[f64], m: usize) -> (Vec<f64>, Vec<f64>) {
    if m == 0 {
        return (Vec::new(), Vec::new());
    }
    if m == 1 {
        return (vec![sym_mat[0].max(0.0)], vec![1.0]);
    }

    let mut a = sym_mat.to_vec();
    // Ensure exact symmetry
    for i in 0..m {
        for j in (i + 1)..m {
            let avg = 0.5 * (a[i * m + j] + a[j * m + i]);
            a[i * m + j] = avg;
            a[j * m + i] = avg;
        }
    }

    // Identity matrix for eigenvectors
    let mut v = vec![0.0f64; m * m];
    for i in 0..m {
        v[i * m + i] = 1.0;
    }

    let max_sweeps = 64;
    let eps = 1e-13;

    for _ in 0..max_sweeps {
        let mut max_off = 0.0f64;
        for p in 0..m {
            for q in (p + 1)..m {
                let apq = a[p * m + q].abs();
                if apq > max_off {
                    max_off = apq;
                }
            }
        }
        if max_off <= eps {
            break;
        }

        for p in 0..m {
            for q in (p + 1)..m {
                let apq = a[p * m + q];
                if apq.abs() <= eps {
                    continue;
                }
                let app = a[p * m + p];
                let aqq = a[q * m + q];
                let tau = (aqq - app) / (2.0 * apq);
                let t = if tau >= 0.0 {
                    1.0 / (tau + sqrt_f64(1.0 + tau * tau))
                } else {
                    -1.0 / (-tau + sqrt_f64(1.0 + tau * tau))
                };
                let c = 1.0 / sqrt_f64(1.0 + t * t);
                let s = t * c;

                a[p * m + p] = app - t * apq;
                a[q * m + q] = aqq + t * apq;
                a[p * m + q] = 0.0;
                a[q * m + p] = 0.0;

                for k in 0..m {
                    if k != p && k != q {
                        let akp = a[k * m + p];
                        let akq = a[k * m + q];
                        let nkp = c * akp - s * akq;
                        let nkq = s * akp + c * akq;
                        a[k * m + p] = nkp;
                        a[p * m + k] = nkp;
                        a[k * m + q] = nkq;
                        a[q * m + k] = nkq;
                    }
                }
                for k in 0..m {
                    let vkp = v[k * m + p];
                    let vkq = v[k * m + q];
                    v[k * m + p] = c * vkp - s * vkq;
                    v[k * m + q] = s * vkp + c * vkq;
                }
            }
        }
    }

    // Sort eigenvalues descending
    let mut order: Vec<usize> = (0..m).collect();
    order.sort_by(|&i, &j| a[j * m + j].total_cmp(&a[i * m + i]));

    let mut evals = Vec::with_capacity(m);
    let mut evecs = vec![0.0f64; m * m];
    for (new_col, &old_col) in order.iter().enumerate() {
        evals.push(a[old_col * m + old_col].max(0.0));
        // Deterministic sign canonicalization: largest-magnitude entry is positive
        let mut max_abs = -1.0f64;
        let mut sign = 1.0f64;
        for row in 0..m {
            let val = v[row * m + old_col];
            if val.abs() > max_abs {
                max_abs = val.abs();
                sign = if val < 0.0 { -1.0 } else { 1.0 };
            }
        }
        for row in 0..m {
            evecs[row * m + new_col] = v[row * m + old_col] * sign;
        }
    }

    (evals, evecs)
}

fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c => out.push(c),
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::codec::CodecConfig;
    use crate::model::{MarkovConfig, MarkovTrainer};

    fn train_byte_codec(corpus: &[u8]) -> CompiledCodec {
        let mut tr = MarkovTrainer::new(MarkovConfig::bytes(1)).unwrap();
        tr.feed_bytes(corpus);
        let model = tr.build().unwrap();
        CompiledCodec::compile(&model, CodecConfig::huffman()).unwrap()
    }

    #[test]
    fn cost_table_stats_and_pca_separate_two_regimes() {
        let prose = b"The quick brown fox jumps over the lazy dog in the meadow. ".repeat(32);
        let json = b"{\"id\":12345,\"status\":\"ok\",\"items\":[1,2,3,4],\"flag\":true}\n".repeat(32);
        let c_prose = train_byte_codec(&prose);
        let c_json = train_byte_codec(&json);
        // Duplicate/near-duplicate codec to test redundancy detection in PCA
        let c_prose2 = train_byte_codec(&prose);

        let mut mixed = Vec::new();
        for _ in 0..6 {
            mixed.extend_from_slice(&prose[..120]);
            mixed.extend_from_slice(&json[..120]);
        }

        let codecs = vec![c_prose, c_json, c_prose2];
        let table = CostTable::from_bytes(&codecs, &mixed).unwrap();
        assert_eq!(table.num_codecs(), 3);
        assert_eq!(table.num_symbols, mixed.len());

        let stats = table.compute_stats(None);
        assert_eq!(stats.codecs.len(), 3);
        assert!(stats.oracle_total_bits < stats.codecs[0].total_bits);
        assert!(stats.oracle_total_bits < stats.codecs[1].total_bits);
        // Duplicate prose codecs should have ~1.0 correlation
        assert!((stats.correlation_matrix[0][2] - 1.0).abs() < 1e-6);

        // PCA with RowCentered on 2 distinct regimes + 1 duplicate: PC1 explains ~100% of variance!
        let pca = table.run_pca(&PcaConfig {
            preprocess: PcaPreprocess::RowCentered,
            window_size: 16,
            max_components: 3,
            compute_scores: true,
        });
        assert!(pca.explained_variance_ratio[0] > 0.99);
        assert_eq!(pca.effective_dimensions(0.95), 1);
        assert!(pca.symbol_scores.is_some());
        // c_prose and c_prose2 should have identical PC1 loadings, opposite to c_json
        assert!((pca.codec_loadings[0][0] - pca.codec_loadings[2][0]).abs() < 1e-6);
        assert!(pca.codec_loadings[0][0] * pca.codec_loadings[1][0] < 0.0);

        // Streaming accumulator matches batch PCA eigenvalues
        let mut acc = StreamingCostAccumulator::new(3, PcaPreprocess::RowCentered, 16);
        let mut row = [0.0f64; 3];
        for i in 0..table.num_symbols {
            for c in 0..3 {
                row[c] = table.costs[c][i];
            }
            acc.push_symbol_costs(&row, 1);
        }
        let spca = acc.finish_pca(3);
        assert!((spca.explained_variance_ratio[0] - pca.explained_variance_ratio[0]).abs() < 1e-6);

        // Opt-in DB exports
        let ecdb = table.export_symbol_db_ecdb(None, None);
        assert_eq!(&ecdb[0..4], ECDB_MAGIC);
        let csv = table.export_symbol_db_csv(None, None, 32);
        assert!(csv.starts_with("symbol_idx,byte_offset"));
        let jsonl = table.export_symbol_db_jsonl(Some(&[0, 1]), None, 32);
        assert!(jsonl.contains("\"oracle_codec\""));
    }

    #[test]
    fn jacobi_eigen_recovers_known_symmetric_spectrum() {
        // 3x3 symmetric matrix with known eigenvalues 5, 2, 1
        let mat = [
            3.0, 1.0, 0.0, //
            1.0, 3.0, 0.0, //
            0.0, 0.0, 5.0,
        ];
        let (evals, evecs) = jacobi_symmetric_eigen(&mat, 3);
        assert!((evals[0] - 5.0).abs() < 1e-9);
        assert!((evals[1] - 4.0).abs() < 1e-9);
        assert!((evals[2] - 2.0).abs() < 1e-9);
        // Check orthogonality of eigenvectors
        for i in 0..3 {
            for j in 0..3 {
                let mut dot = 0.0;
                for r in 0..3 {
                    dot += evecs[r * 3 + i] * evecs[r * 3 + j];
                }
                let expected = if i == j { 1.0 } else { 0.0 };
                assert!((dot - expected).abs() < 1e-9);
            }
        }
    }
}
