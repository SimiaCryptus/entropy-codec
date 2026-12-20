//! Recursive line-tree partitioning, termination criteria, Euler-tour ordering, and node statistics.

use crate::analysis::log2_f64;
use crate::codec::CompiledCodec;
use crate::error::CodecError;
use crate::line_tree::em::{
    compute_routing_bits, line_surprisal_bits, refine_from_seed_codecs, score_e_step,
    score_single_codec, train_cluster_codecs, train_ppm_codec, EmRefinementMode, PpmEmConfig,
};
use crate::line_tree::index::{LineIndex, SourceFileEntry};
use crate::line_tree::seed::{bernoulli_entropy, seed_cluster_lines, Rng64, SeedConfig};
use crate::line_tree::words::WordExtractor;
use crate::model::SmoothingStrategy;
use alloc::collections::{BTreeMap, BinaryHeap};
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;
use core::cmp::Ordering;

/// Post-split acceptance criterion.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum SplitCriterion {
    /// Two-part MDL including serialized `.ecdc` dictionary/model size (`model_weight * 8 * bytes`).
    MdlTwoPart {
        model_weight: f64,
        min_gain_bits: f64,
        min_rel_gain: f64,
    },
    /// Data coding bits only (excludes dictionary/model size).
    DataBitsOnly {
        include_routing: bool,
        min_gain_bits: f64,
        min_rel_gain: f64,
        min_bpb_gain: f64,
    },
    /// Held-out validation cross-entropy gain (dictionary-size agnostic).
    HeldOut {
        val_fraction: f64,
        min_val_bpb_gain: f64,
    },
}

impl Default for SplitCriterion {
    fn default() -> Self {
        Self::MdlTwoPart {
            model_weight: 1.0,
            min_gain_bits: 0.0,
            min_rel_gain: 0.02,
        }
    }
}

/// Tree expansion order.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ExpansionOrder {
    BestFirst,
    DepthFirst,
    #[default]
    BreadthFirst,
}

/// Initial seed clustering strategy at each tree node.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum SeedStrategy {
    /// Bottom `tail_fraction` lowest-bpb exemplars vs. top `tail_fraction` highest-bpb outliers
    /// under the parent codec (default: `tail_fraction = 0.10`).
    ExemplarOutlier { tail_fraction: f64 },
    /// High-entropy word-set extraction + bit-packed Hamming k-modes clustering.
    WordKModes,
}

impl Default for SeedStrategy {
    fn default() -> Self {
        Self::ExemplarOutlier {
            tail_fraction: 0.10,
        }
    }
}

/// Complete configuration for building a `LineTree`.
#[derive(Debug, Clone)]
pub struct LineTreeConfig {
    pub branching_factor: usize,
    pub seed_strategy: SeedStrategy,
    pub extractor: WordExtractor,
    pub signature_bits: usize,
    pub min_word_entropy: f64,
    pub dup_hamming_threshold: f64,
    pub ppm_order: usize,
    pub ppm_max_states: usize,
    pub min_context_count: u64,
    pub smoothing: SmoothingStrategy,
    pub cdf_bits: u8,
    pub em_mode: EmRefinementMode,
    pub max_em_iters: usize,
    /// Number of over-clustering retry attempts (K_over = 3, 4, 5, picking a random K subset)
    /// when initial EM collapses or starves (default: 3).
    pub em_retry_attempts: usize,
    pub em_reassign_tol: f64,
    pub use_cluster_prior: bool,
    pub criterion: SplitCriterion,
    pub expansion: ExpansionOrder,
    pub max_depth: usize,
    pub max_leaves: usize,
    /// Optional total node budget (internal + leaf nodes). When set, expansion stops once reached.
    pub max_nodes: Option<usize>,
    pub min_leaf_records: usize,
    pub min_leaf_bytes: u64,
    pub min_parent_bpb: f64,
    pub min_child_fraction: f64,
    pub min_jsd_bpb: f64,
    pub max_line_bytes: usize,
    /// Maximum number of randomly sampled records used for seed clustering per node (default: 512).
    pub seed_sample_size: usize,
    /// Maximum bytes read per record during seed clustering & word-stat extraction (default: 1024).
    pub seed_max_line_bytes: usize,
    /// Maximum number of randomly sampled records used during EM refinement iterations (default: 4096).
    pub em_sample_size: usize,
    pub train_sample_cap: usize,
    /// Maximum total bytes fed into `MarkovTrainer` per codec (default: 2 MiB).
    pub max_train_bytes: usize,
    /// Fold ASCII digits (`'0'..='9'`) to `'0'` during word extraction, PPM training, and E-step
    /// scoring while leaving raw `.ltidx` offsets and extracted lines untouched (default: `false`).
    pub normalize_digits: bool,
    /// Optional bottom-up leaf consolidation threshold in symmetric cross-entropy bpb
    /// (`0.0` = disabled). Pairs of leaves with `sym_kl < merge_threshold_bpb` are greedily merged.
    pub merge_threshold_bpb: f64,
    pub threads: usize,
    pub seed: u64,
    /// Print per-node split diagnostics to stderr (when `std` feature is enabled).
    pub verbose: bool,
}

impl Default for LineTreeConfig {
    fn default() -> Self {
        Self {
            branching_factor: 2,
            seed_strategy: SeedStrategy::default(),
            extractor: WordExtractor::default(),
            signature_bits: 64,
            min_word_entropy: 0.15,
            dup_hamming_threshold: 0.05,
            ppm_order: 3,
            ppm_max_states: 1024,
            min_context_count: 4,
            smoothing: SmoothingStrategy::WittenBell,
            cdf_bits: 14,
            em_mode: EmRefinementMode::Hard,
            max_em_iters: 8,
            em_retry_attempts: 3,
            em_reassign_tol: 0.005,
            use_cluster_prior: true,
            criterion: SplitCriterion::default(),
            expansion: ExpansionOrder::BreadthFirst,
            max_depth: 8,
            max_leaves: 256,
            max_nodes: None,
            min_leaf_records: 64,
            min_leaf_bytes: 8192,
            min_parent_bpb: 0.25,
            min_child_fraction: 0.01,
            min_jsd_bpb: 0.05,
            max_line_bytes: 65_536,
            seed_sample_size: 512,
            seed_max_line_bytes: 1024,
            em_sample_size: 4096,
            train_sample_cap: 20_000,
            max_train_bytes: 2 * 1024 * 1024,
            normalize_digits: false,
            merge_threshold_bpb: 0.0,
            threads: 1,
            seed: 42,
            verbose: false,
        }
    }
}

/// Line length distribution statistics for a tree node.
#[derive(Debug, Clone, Copy, Default)]
pub struct LineBytesStats {
    pub min: u64,
    pub p50: u64,
    pub mean: f64,
    pub p95: u64,
    pub max: u64,
}

/// Discriminative word entry for node interpretability.
#[derive(Debug, Clone)]
pub struct WordStat {
    pub word: String,
    pub freq: f64,
    pub lift: f64,
}

/// Split telemetry stored on internal nodes.
#[derive(Debug, Clone)]
pub struct SplitTelemetry {
    pub seed_words: Vec<String>,
    pub em_iterations: usize,
    pub em_final_reassigned_frac: f64,
    pub routing_bits: f64,
    pub data_gain_bits: f64,
    pub mdl_delta_bits: f64,
}

/// A single node (internal or leaf) in the line-tree.
#[derive(Debug, Clone)]
pub struct LineTreeNode {
    pub id: usize,
    pub parent_id: Option<usize>,
    pub depth: usize,
    pub is_leaf: bool,
    pub children: Vec<usize>,
    pub member_start: usize,
    pub record_count: usize,
    pub raw_bytes: u64,
    pub line_bytes: LineBytesStats,
    pub model_bytes: usize,
    pub data_bits: f64,
    pub bpb: f64,
    pub compression_ratio: f64,
    pub split: Option<SplitTelemetry>,
    pub top_words: Vec<WordStat>,
    pub exemplar_line_ids: Vec<u32>,
    pub outlier_line_ids: Vec<u32>,
    pub model_file: Option<String>,
}

/// Complete built line-tree, including Euler-tour assignments and optional compiled codecs.
#[derive(Debug, Clone)]
pub struct LineTree {
    pub source_filename: String,
    pub source_file_size: u64,
    pub source_fingerprint: u64,
    pub line_count: usize,
    pub index_file: Option<String>,
    /// Per-shard manifest when built from multiple files / a directory.
    pub source_files: Vec<SourceFileEntry>,
    pub config: LineTreeConfig,
    pub nodes: Vec<LineTreeNode>,
    /// Euler-tour DFS permutation of all `line_count` record IDs.
    pub leaf_order: Vec<u32>,
    /// Per-record bits-per-byte under its assigned leaf codec, aligned with `leaf_order`.
    pub leaf_bpb: Vec<f32>,
    /// Compiled `.ecdc` codec per node ID (indexed by `node.id`).
    pub node_codecs: Vec<CompiledCodec>,
    /// True if expansion stopped early due to an external interrupt signal.
    pub interrupted: bool,
}

impl LineTree {
    pub fn leaf_count(&self) -> usize {
        self.nodes.iter().filter(|n| n.is_leaf).count()
    }

    pub fn max_depth_reached(&self) -> usize {
        self.nodes.iter().map(|n| n.depth).max().unwrap_or(0)
    }

    pub fn root_bpb(&self) -> f64 {
        self.nodes.first().map(|n| n.bpb).unwrap_or(0.0)
    }

    pub fn tree_leaf_bpb(&self) -> f64 {
        let mut total_bits = 0.0f64;
        let mut total_bytes = 0u64;
        for n in &self.nodes {
            if n.is_leaf {
                total_bits += n.data_bits;
                total_bytes += n.raw_bytes;
            }
        }
        if total_bytes == 0 {
            0.0
        } else {
            total_bits / (total_bytes as f64)
        }
    }

    pub fn total_leaf_model_bytes(&self) -> usize {
        self.nodes
            .iter()
            .filter(|n| n.is_leaf)
            .map(|n| n.model_bytes)
            .sum()
    }

    pub fn total_mdl_savings_bits(&self) -> f64 {
        let Some(root) = self.nodes.first() else {
            return 0.0;
        };
        let leaf_bits: f64 = self
            .nodes
            .iter()
            .filter(|n| n.is_leaf)
            .map(|n| n.data_bits)
            .sum();
        let routing_bits: f64 = self
            .nodes
            .iter()
            .filter_map(|n| n.split.as_ref().map(|s| s.routing_bits))
            .sum();
        let leaf_model_bits = (self.total_leaf_model_bytes() * 8) as f64;
        let root_total = root.data_bits + (root.model_bytes * 8) as f64;
        root_total - (leaf_bits + routing_bits + leaf_model_bits)
    }
}

/// Abstract random-access line source (implemented for in-memory slices and indexed disk files).
pub trait LineSource {
    fn line_count(&self) -> usize;
    fn source_file_size(&self) -> u64;
    fn source_fingerprint(&self) -> u64;
    fn raw_line_len(&self, idx: usize) -> u64;
    fn read_line_trimmed(&self, idx: usize, max_bytes: usize) -> Result<Vec<u8>, CodecError>;
    fn source_files(&self) -> &[SourceFileEntry] {
        &[]
    }
}

/// Folds ASCII digits `'0'..='9'` to `'0'` in place.
///
/// Used when `--normalize-digits` is enabled so variable timestamps, IDs, and numeric counters
/// do not fragment PPM Markov contexts or inflate per-record entropy.
#[inline]
pub fn normalize_digits_in_place(buf: &mut [u8]) {
    for b in buf.iter_mut() {
        if b.is_ascii_digit() {
            *b = b'0';
        }
    }
}

/// Wrapper around any `LineSource` that folds ASCII digits `'0'..='9'` to `'0'` on read,
/// while preserving raw line lengths, byte sizes, fingerprints, and shard metadata.
pub struct DigitNormalizedLineSource<'a, S: LineSource + ?Sized>(pub &'a S);

impl<'a, S: LineSource + ?Sized> LineSource for DigitNormalizedLineSource<'a, S> {
    fn line_count(&self) -> usize {
        self.0.line_count()
    }
    fn source_file_size(&self) -> u64 {
        self.0.source_file_size()
    }
    fn source_fingerprint(&self) -> u64 {
        self.0.source_fingerprint()
    }
    fn raw_line_len(&self, idx: usize) -> u64 {
        self.0.raw_line_len(idx)
    }
    fn read_line_trimmed(&self, idx: usize, max_bytes: usize) -> Result<Vec<u8>, CodecError> {
        let mut buf = self.0.read_line_trimmed(idx, max_bytes)?;
        normalize_digits_in_place(&mut buf);
        Ok(buf)
    }
    fn source_files(&self) -> &[SourceFileEntry] {
        self.0.source_files()
    }
}

/// In-memory `LineSource` backed by a byte slice and `LineIndex`.
pub struct SliceLineSource<'a> {
    pub data: &'a [u8],
    pub index: LineIndex,
}

impl<'a> SliceLineSource<'a> {
    pub fn new(data: &'a [u8]) -> Self {
        let index = LineIndex::from_bytes(data, b'\n', false);
        Self { data, index }
    }
}

impl<'a> LineSource for SliceLineSource<'a> {
    fn line_count(&self) -> usize {
        self.index.line_count()
    }
    fn source_file_size(&self) -> u64 {
        self.index.header.source_file_size
    }
    fn source_fingerprint(&self) -> u64 {
        self.index.header.source_fingerprint
    }
    fn raw_line_len(&self, idx: usize) -> u64 {
        self.index.line_span(idx).map(|(_, l)| l).unwrap_or(0)
    }
    fn read_line_trimmed(&self, idx: usize, max_bytes: usize) -> Result<Vec<u8>, CodecError> {
        let s = self
            .index
            .slice_trimmed(self.data, idx)
            .ok_or(CodecError::InvalidFormat("line index out of range"))?;
        let end = s.len().min(max_bytes);
        Ok(s[..end].to_vec())
    }
}

#[cfg(feature = "std")]
fn pread_exact(file: &std::fs::File, offset: u64, buf: &mut [u8]) -> Result<(), CodecError> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::FileExt;
        let mut done = 0usize;
        while done < buf.len() {
            let n = file
                .read_at(&mut buf[done..], offset + done as u64)
                .map_err(|_| CodecError::InvalidFormat("failed to read source file"))?;
            if n == 0 {
                return Err(CodecError::UnexpectedEof);
            }
            done += n;
        }
        Ok(())
    }
    #[cfg(windows)]
    {
        use std::os::windows::fs::FileExt;
        let mut done = 0usize;
        while done < buf.len() {
            let n = file
                .seek_read(&mut buf[done..], offset + done as u64)
                .map_err(|_| CodecError::InvalidFormat("failed to read source file"))?;
            if n == 0 {
                return Err(CodecError::UnexpectedEof);
            }
            done += n;
        }
        Ok(())
    }
    #[cfg(all(not(unix), not(windows)))]
    {
        use std::io::{Read, Seek, SeekFrom};
        let mut f = file
            .try_clone()
            .map_err(|_| CodecError::InvalidFormat("failed to clone source file handle"))?;
        f.seek(SeekFrom::Start(offset))
            .map_err(|_| CodecError::InvalidFormat("failed to seek source file"))?;
        f.read_exact(buf)
            .map_err(|_| CodecError::InvalidFormat("failed to read source file"))?;
        Ok(())
    }
}

#[cfg(feature = "std")]
pub struct FileLineSource {
    file: std::fs::File,
    index: LineIndex,
}

#[cfg(feature = "std")]
impl FileLineSource {
    pub fn new(path: std::path::PathBuf, index: LineIndex) -> std::io::Result<Self> {
        let file = std::fs::File::open(path)?;
        Ok(Self { file, index })
    }
}

#[cfg(feature = "std")]
impl LineSource for FileLineSource {
    fn line_count(&self) -> usize {
        self.index.line_count()
    }
    fn source_file_size(&self) -> u64 {
        self.index.header.source_file_size
    }
    fn source_fingerprint(&self) -> u64 {
        self.index.header.source_fingerprint
    }
    fn raw_line_len(&self, idx: usize) -> u64 {
        self.index.line_span(idx).map(|(_, l)| l).unwrap_or(0)
    }
    fn read_line_trimmed(&self, idx: usize, max_bytes: usize) -> Result<Vec<u8>, CodecError> {
        let (start, raw_len) = self
            .index
            .line_span(idx)
            .ok_or(CodecError::InvalidFormat("line index out of range"))?;
        let read_len = (raw_len as usize).min(max_bytes);
        let mut buf = vec![0u8; read_len];
        if read_len > 0 {
            pread_exact(&self.file, start, &mut buf)?;
        }
        if (read_len as u64) == raw_len {
            let trimmed_len =
                crate::line_tree::index::strip_line_ending(&buf, self.index.header.delimiter).len();
            buf.truncate(trimmed_len);
        }
        Ok(buf)
    }
}

#[cfg(feature = "std")]
pub struct MultiFileLineSource {
    files: Vec<std::fs::File>,
    entries: Vec<SourceFileEntry>,
    index: LineIndex,
}

#[cfg(feature = "std")]
impl MultiFileLineSource {
    pub fn new(
        paths: Vec<std::path::PathBuf>,
        entries: Vec<SourceFileEntry>,
        index: LineIndex,
    ) -> std::io::Result<Self> {
        let mut files = Vec::with_capacity(paths.len());
        for p in paths {
            files.push(std::fs::File::open(p)?);
        }
        Ok(Self {
            files,
            entries,
            index,
        })
    }
}

#[cfg(feature = "std")]
impl LineSource for MultiFileLineSource {
    fn line_count(&self) -> usize {
        self.index.line_count()
    }
    fn source_file_size(&self) -> u64 {
        self.index.header.source_file_size
    }
    fn source_fingerprint(&self) -> u64 {
        self.index.header.source_fingerprint
    }
    fn raw_line_len(&self, idx: usize) -> u64 {
        self.index.line_span(idx).map(|(_, l)| l).unwrap_or(0)
    }
    fn read_line_trimmed(&self, idx: usize, max_bytes: usize) -> Result<Vec<u8>, CodecError> {
        let (v_start, raw_len) = self
            .index
            .line_span(idx)
            .ok_or(CodecError::InvalidFormat("line index out of range"))?;
        let fidx = match self
            .entries
            .binary_search_by_key(&v_start, |e| e.offset_start)
        {
            Ok(mut i) => {
                while i + 1 < self.entries.len() && self.entries[i + 1].offset_start == v_start {
                    i += 1;
                }
                i
            }
            Err(ins) => ins.saturating_sub(1),
        };
        let local_off = v_start - self.entries[fidx].offset_start;
        let read_len = (raw_len as usize).min(max_bytes);
        let mut buf = vec![0u8; read_len];
        if read_len > 0 {
            pread_exact(&self.files[fidx], local_off, &mut buf)?;
        }
        if (read_len as u64) == raw_len {
            let trimmed_len =
                crate::line_tree::index::strip_line_ending(&buf, self.index.header.delimiter).len();
            buf.truncate(trimmed_len);
        }
        Ok(buf)
    }
    fn source_files(&self) -> &[SourceFileEntry] {
        &self.entries
    }
}

/// Priority queue item for BestFirst / DFS / BFS expansion.
struct QueueItem {
    node_id: usize,
    priority: f64,
    order_seq: usize,
}

impl PartialEq for QueueItem {
    fn eq(&self, other: &Self) -> bool {
        self.node_id == other.node_id
    }
}
impl Eq for QueueItem {}
impl PartialOrd for QueueItem {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for QueueItem {
    fn cmp(&self, other: &Self) -> Ordering {
        self.priority
            .partial_cmp(&other.priority)
            .unwrap_or(Ordering::Equal)
            .then_with(|| other.order_seq.cmp(&self.order_seq))
    }
}

struct WorkNode {
    node: LineTreeNode,
    members: Vec<u32>,
    member_bits: Vec<f64>,
    codec: CompiledCodec,
    word_df: BTreeMap<Vec<u8>, u32>,
    word_sample_n: usize,
}

/// Builds a `LineTree` from any `LineSource` (in-memory slice or indexed disk file).
pub fn build_line_tree<S: LineSource + Sync>(
    source: &S,
    source_filename: &str,
    index_file: Option<String>,
    cfg: &LineTreeConfig,
) -> Result<LineTree, CodecError> {
    build_line_tree_interruptible(source, source_filename, index_file, cfg, || false)
}

/// Builds a `LineTree` from any `LineSource`, checking `should_stop()` before each node split
/// and retry attempt. When `should_stop()` returns `true`, expansion halts cleanly and the
/// valid partial tree built so far is finalized (with Euler-tour ranges) and returned.
///
/// When `std` is enabled and `cfg.threads > 1`, eligible nodes at the same frontier level are
/// split and finalized concurrently across worker threads while preserving deterministic node IDs.
pub fn build_line_tree_interruptible<S: LineSource + Sync, F: Fn() -> bool + Sync>(
    source: &S,
    source_filename: &str,
    index_file: Option<String>,
    cfg: &LineTreeConfig,
    should_stop: F,
) -> Result<LineTree, CodecError> {
    if cfg.normalize_digits {
        let norm = DigitNormalizedLineSource(source);
        build_line_tree_impl(&norm, source_filename, index_file, cfg, should_stop)
    } else {
        build_line_tree_impl(source, source_filename, index_file, cfg, should_stop)
    }
}

fn build_line_tree_impl<S: LineSource + Sync, F: Fn() -> bool + Sync>(
    source: &S,
    source_filename: &str,
    index_file: Option<String>,
    cfg: &LineTreeConfig,
    should_stop: F,
) -> Result<LineTree, CodecError> {
    let n = source.line_count();
    let all_members: Vec<u32> = (0..n).map(|i| i as u32).collect();

    if n == 0 {
        let dummy_codec = train_ppm_codec(core::iter::empty::<&[u8]>(), &make_ppm_cfg(cfg, 0))?;
        let root = LineTreeNode {
            id: 0,
            parent_id: None,
            depth: 0,
            is_leaf: true,
            children: Vec::new(),
            member_start: 0,
            record_count: 0,
            raw_bytes: 0,
            line_bytes: LineBytesStats::default(),
            model_bytes: dummy_codec.to_bytes().len(),
            data_bits: 0.0,
            bpb: 0.0,
            compression_ratio: 1.0,
            split: None,
            top_words: Vec::new(),
            exemplar_line_ids: Vec::new(),
            outlier_line_ids: Vec::new(),
            model_file: None,
        };
        return Ok(LineTree {
            source_filename: String::from(source_filename),
            source_file_size: source.source_file_size(),
            source_fingerprint: source.source_fingerprint(),
            line_count: 0,
            index_file,
            source_files: source.source_files().to_vec(),
            config: cfg.clone(),
            nodes: vec![root],
            leaf_order: Vec::new(),
            leaf_bpb: Vec::new(),
            node_codecs: vec![dummy_codec],
            interrupted: false,
        });
    }

    // Read lines for root evaluation.
    let root_work = build_initial_node(source, 0, None, 0, all_members, None, 0, cfg)?;
    let mut work_nodes: Vec<WorkNode> = vec![root_work];
    let mut active_leaves = 1usize;

    let mut heap: BinaryHeap<QueueItem> = BinaryHeap::new();
    let mut seq = 0usize;
    heap.push(QueueItem {
        node_id: 0,
        priority: expansion_priority(&work_nodes[0].node, cfg.expansion, seq),
        order_seq: seq,
    });
    seq += 1;

    let mut interrupted = false;
    let max_workers = cfg.threads.max(1);

    while !heap.is_empty() {
        if should_stop() {
            interrupted = true;
            break;
        }
        if active_leaves >= cfg.max_leaves {
            break;
        }
        if let Some(max_n) = cfg.max_nodes {
            if work_nodes.len() >= max_n {
                break;
            }
        }

        // Pop a batch of up to `max_workers` eligible nodes (same depth in BreadthFirst mode).
        let mut batch: Vec<usize> = Vec::with_capacity(max_workers);
        let mut batch_depth: Option<usize> = None;
        while batch.len() < max_workers {
            let Some(top) = heap.peek() else { break };
            let nid = top.node_id;
            let d = work_nodes[nid].node.depth;
            if cfg.expansion == ExpansionOrder::BreadthFirst {
                if let Some(bd) = batch_depth {
                    if d != bd {
                        break;
                    }
                }
            }
            heap.pop();
            let wn = &work_nodes[nid];
            if wn.node.depth >= cfg.max_depth
                || wn.node.record_count < 2 * cfg.min_leaf_records.max(1)
                || wn.node.raw_bytes < 2 * cfg.min_leaf_bytes
                || wn.node.bpb <= cfg.min_parent_bpb
            {
                continue;
            }
            if batch_depth.is_none() {
                batch_depth = Some(d);
            }
            batch.push(nid);
            // In DepthFirst mode, keep strict sequential DFS order.
            if cfg.expansion == ExpansionOrder::DepthFirst {
                break;
            }
        }

        if batch.is_empty() {
            continue;
        }

        // Execute splits (and child node finalization) in parallel across the batch when std + threads > 1.
        type BatchOutcome = Result<Option<(usize, SplitTelemetry, Vec<WorkNode>)>, CodecError>;

        let outcomes: Vec<BatchOutcome> = {
            #[cfg(feature = "std")]
            {
                if batch.len() > 1 && max_workers > 1 {
                    let mut worker_cfg = cfg.clone();
                    worker_cfg.threads = (max_workers / batch.len()).max(1);
                    let work_ref = &work_nodes;
                    let wcfg_ref = &worker_cfg;
                    let stop_ref = &should_stop;
                    std::thread::scope(|s| {
                        let handles: Vec<_> = batch
                            .iter()
                            .map(|&nid| {
                                s.spawn(move || -> BatchOutcome {
                                    let parent = &work_ref[nid];
                                    let Some((telemetry, child_specs)) =
                                        attempt_split(source, parent, wcfg_ref, stop_ref)?
                                    else {
                                        return Ok(None);
                                    };
                                    let parent_depth = parent.node.depth;
                                    let mut finalized = Vec::with_capacity(child_specs.len());
                                    for (c_members, c_bits, c_codec) in child_specs {
                                        let c_work = finalize_child_node(
                                            source,
                                            0, // assigned deterministically on commit
                                            Some(nid),
                                            parent_depth + 1,
                                            c_members,
                                            c_bits,
                                            c_codec,
                                            Some(&parent.word_df),
                                            parent.word_sample_n,
                                            wcfg_ref,
                                        )?;
                                        finalized.push(c_work);
                                    }
                                    Ok(Some((nid, telemetry, finalized)))
                                })
                            })
                            .collect();
                        handles.into_iter().map(|h| h.join().unwrap()).collect()
                    })
                } else {
                    let nid = batch[0];
                    let parent = &work_nodes[nid];
                    let res = match attempt_split(source, parent, cfg, &should_stop)? {
                        Some((telemetry, child_specs)) => {
                            let parent_depth = parent.node.depth;
                            let mut finalized = Vec::with_capacity(child_specs.len());
                            for (c_members, c_bits, c_codec) in child_specs {
                                finalized.push(finalize_child_node(
                                    source,
                                    0,
                                    Some(nid),
                                    parent_depth + 1,
                                    c_members,
                                    c_bits,
                                    c_codec,
                                    Some(&parent.word_df),
                                    parent.word_sample_n,
                                    cfg,
                                )?);
                            }
                            Ok(Some((nid, telemetry, finalized)))
                        }
                        None => Ok(None),
                    };
                    vec![res]
                }
            }
            #[cfg(not(feature = "std"))]
            {
                let mut out = Vec::with_capacity(batch.len());
                for &nid in &batch {
                    let parent = &work_nodes[nid];
                    let res = match attempt_split(source, parent, cfg, &should_stop)? {
                        Some((telemetry, child_specs)) => {
                            let parent_depth = parent.node.depth;
                            let mut finalized = Vec::with_capacity(child_specs.len());
                            for (c_members, c_bits, c_codec) in child_specs {
                                finalized.push(finalize_child_node(
                                    source,
                                    0,
                                    Some(nid),
                                    parent_depth + 1,
                                    c_members,
                                    c_bits,
                                    c_codec,
                                    Some(&parent.word_df),
                                    parent.word_sample_n,
                                    cfg,
                                )?);
                            }
                            Ok(Some((nid, telemetry, finalized)))
                        }
                        None => Ok(None),
                    };
                    out.push(res);
                }
                out
            }
        };

        // Commit accepted splits in deterministic batch order while honoring budgets.
        let mut budget_hit = false;
        for outcome in outcomes {
            let Some((node_id, telemetry, finalized_children)) = outcome? else {
                continue;
            };
            let k_new = finalized_children.len();
            if active_leaves + k_new - 1 > cfg.max_leaves {
                continue;
            }
            if let Some(max_n) = cfg.max_nodes {
                if work_nodes.len() + k_new > max_n {
                    budget_hit = true;
                    break;
                }
            }

            let mut child_ids = Vec::with_capacity(k_new);
            for mut c_work in finalized_children {
                let cid = work_nodes.len();
                c_work.node.id = cid;
                work_nodes.push(c_work);
                child_ids.push(cid);
            }

            work_nodes[node_id].node.is_leaf = false;
            work_nodes[node_id].node.children = child_ids.clone();
            work_nodes[node_id].node.split = Some(telemetry);
            // Free member Vec on internal node to save RAM during expansion.
            work_nodes[node_id].members.clear();
            work_nodes[node_id].member_bits.clear();

            active_leaves += k_new - 1;

            for cid in child_ids {
                heap.push(QueueItem {
                    node_id: cid,
                    priority: expansion_priority(&work_nodes[cid].node, cfg.expansion, seq),
                    order_seq: seq,
                });
                seq += 1;
            }
        }

        if budget_hit {
            break;
        }
        if should_stop() {
            interrupted = true;
            break;
        }
    }

    // Optional bottom-up leaf consolidation: merge pairs of leaves with symmetric cross-entropy
    // divergence below `cfg.merge_threshold_bpb`.
    if cfg.merge_threshold_bpb > 0.0 && !interrupted {
        consolidate_similar_leaves(source, &mut work_nodes, cfg)?;
    }

    // Euler-tour DFS ordering to assign contiguous [member_start, member_start + record_count)
    // ranges to every leaf AND every internal node.
    let mut leaf_order: Vec<u32> = Vec::with_capacity(n);
    let mut leaf_bpb: Vec<f32> = Vec::with_capacity(n);
    assign_euler_ranges(0, &mut work_nodes, source, &mut leaf_order, &mut leaf_bpb);

    let mut nodes = Vec::with_capacity(work_nodes.len());
    let mut node_codecs = Vec::with_capacity(work_nodes.len());
    for wn in work_nodes {
        nodes.push(wn.node);
        node_codecs.push(wn.codec);
    }

    Ok(LineTree {
        source_filename: String::from(source_filename),
        source_file_size: source.source_file_size(),
        source_fingerprint: source.source_fingerprint(),
        line_count: n,
        index_file,
        source_files: source.source_files().to_vec(),
        config: cfg.clone(),
        nodes,
        leaf_order,
        leaf_bpb,
        node_codecs,
        interrupted,
    })
}

fn expansion_priority(node: &LineTreeNode, order: ExpansionOrder, seq: usize) -> f64 {
    match order {
        ExpansionOrder::BestFirst => node.data_bits,
        ExpansionOrder::DepthFirst => (node.depth as f64) * 1e15 + (seq as f64),
        // Strict level-by-level breadth-first; within each level, largest data_bits first.
        ExpansionOrder::BreadthFirst => -(node.depth as f64) * 1e15 + node.data_bits.min(1e14),
    }
}

fn make_ppm_cfg(cfg: &LineTreeConfig, node_id: usize) -> PpmEmConfig {
    PpmEmConfig {
        order: cfg.ppm_order,
        max_states: cfg.ppm_max_states,
        min_context_count: cfg.min_context_count,
        smoothing: cfg.smoothing,
        cdf_bits: cfg.cdf_bits,
        mode: cfg.em_mode,
        max_iters: cfg.max_em_iters,
        reassign_tol: cfg.em_reassign_tol,
        use_cluster_prior: cfg.use_cluster_prior,
        min_cluster_records: cfg.min_leaf_records,
        train_sample_cap: cfg.train_sample_cap,
        max_train_bytes: cfg.max_train_bytes,
        threads: cfg.threads,
        seed: cfg
            .seed
            .wrapping_add((node_id as u64).wrapping_mul(0x9E37_79B9)),
    }
}

fn load_lines<S: LineSource>(
    source: &S,
    members: &[u32],
    max_line_bytes: usize,
) -> Result<Vec<Vec<u8>>, CodecError> {
    let mut out = Vec::with_capacity(members.len());
    for &id in members {
        out.push(source.read_line_trimmed(id as usize, max_line_bytes)?);
    }
    Ok(out)
}

fn compute_line_bytes_stats<S: LineSource>(source: &S, members: &[u32]) -> (u64, LineBytesStats) {
    if members.is_empty() {
        return (0, LineBytesStats::default());
    }
    let mut lens: Vec<u64> = members
        .iter()
        .map(|&id| source.raw_line_len(id as usize))
        .collect();
    let total: u64 = lens.iter().sum();
    lens.sort_unstable();
    let n = lens.len();
    let stats = LineBytesStats {
        min: lens[0],
        p50: lens[n / 2],
        mean: (total as f64) / (n as f64),
        p95: lens[((n * 95) / 100).min(n - 1)],
        max: lens[n - 1],
    };
    (total, stats)
}

fn pick_exemplars_and_outliers<S: LineSource>(
    source: &S,
    members: &[u32],
    member_bits: &[f64],
    k: usize,
) -> (Vec<u32>, Vec<u32>) {
    if members.is_empty() {
        return (Vec::new(), Vec::new());
    }
    let mut scored: Vec<(f64, u32)> = members
        .iter()
        .zip(member_bits.iter())
        .map(|(&id, &bits)| {
            let len = source.raw_line_len(id as usize).max(1) as f64;
            (bits / len, id)
        })
        .collect();
    scored.sort_by(|a, b| {
        a.0.partial_cmp(&b.0)
            .unwrap_or(Ordering::Equal)
            .then_with(|| a.1.cmp(&b.1))
    });
    let take = k.min(scored.len());
    let exemplars = scored[..take].iter().map(|&(_, id)| id).collect();
    let outliers = scored[scored.len() - take..]
        .iter()
        .rev()
        .map(|&(_, id)| id)
        .collect();
    (exemplars, outliers)
}

fn compute_word_df<S: LineSource>(
    source: &S,
    members: &[u32],
    cfg: &LineTreeConfig,
    seed: u64,
) -> Result<(BTreeMap<Vec<u8>, u32>, usize), CodecError> {
    let mut rng = Rng64::new(seed);
    let sample_n = members.len().min(cfg.seed_sample_size.max(64));
    let idxs = rng.sample_indices_sorted(members.len(), sample_n);
    let mut df: BTreeMap<Vec<u8>, u32> = BTreeMap::new();
    let mut tmp = alloc::collections::BTreeSet::new();
    for j in idxs {
        let line = source.read_line_trimmed(members[j] as usize, cfg.seed_max_line_bytes)?;
        cfg.extractor.extract_into(&line, &mut tmp);
        for w in &tmp {
            *df.entry(w.clone()).or_insert(0) += 1;
        }
    }
    Ok((df, sample_n))
}

fn compute_top_words(
    df: &BTreeMap<Vec<u8>, u32>,
    sample_n: usize,
    parent_df: Option<&BTreeMap<Vec<u8>, u32>>,
    parent_sample_n: usize,
    limit: usize,
) -> Vec<WordStat> {
    if sample_n == 0 {
        return Vec::new();
    }
    let n_f = sample_n as f64;
    let mut scored: Vec<(f64, WordStat)> = Vec::new();
    for (w, &c) in df {
        let p = (c as f64) / n_f;
        if p < 0.02 {
            continue;
        }
        let (rank_score, lift) = if let (Some(pdf), pn) = (parent_df, parent_sample_n) {
            if pn > 0 {
                let p_parent = (*pdf.get(w).unwrap_or(&0) as f64) / (pn as f64);
                let l = (p + 1e-4) / (p_parent + 1e-4);
                let s = p * log2_f64(l);
                (s, l)
            } else {
                (bernoulli_entropy(p), 1.0)
            }
        } else {
            (bernoulli_entropy(p), 1.0)
        };
        if rank_score > 0.0 {
            scored.push((
                rank_score,
                WordStat {
                    word: String::from_utf8_lossy(w).into_owned(),
                    freq: p,
                    lift,
                },
            ));
        }
    }
    scored.sort_by(|a, b| {
        b.0.partial_cmp(&a.0)
            .unwrap_or(Ordering::Equal)
            .then_with(|| a.1.word.cmp(&b.1.word))
    });
    scored.into_iter().take(limit).map(|(_, ws)| ws).collect()
}

fn build_initial_node<S: LineSource>(
    source: &S,
    id: usize,
    parent_id: Option<usize>,
    depth: usize,
    members: Vec<u32>,
    parent_df: Option<&BTreeMap<Vec<u8>, u32>>,
    parent_sample_n: usize,
    cfg: &LineTreeConfig,
) -> Result<WorkNode, CodecError> {
    let ppm_cfg = make_ppm_cfg(cfg, id);
    let mut rng = Rng64::new(ppm_cfg.seed);

    let train_idxs = rng.sample_indices_sorted(members.len(), cfg.train_sample_cap);
    let train_lines: Vec<Vec<u8>> = train_idxs
        .iter()
        .map(|&j| source.read_line_trimmed(members[j] as usize, cfg.max_line_bytes))
        .collect::<Result<_, _>>()?;
    let codec = train_ppm_codec(train_lines.iter().map(|v| v.as_slice()), &ppm_cfg)?;

    let all_lines = load_lines(source, &members, cfg.max_line_bytes)?;
    let member_bits = score_single_codec(&all_lines, &codec, cfg.threads)?;

    finalize_child_node(
        source,
        id,
        parent_id,
        depth,
        members,
        member_bits,
        codec,
        parent_df,
        parent_sample_n,
        cfg,
    )
}

fn finalize_child_node<S: LineSource>(
    source: &S,
    id: usize,
    parent_id: Option<usize>,
    depth: usize,
    members: Vec<u32>,
    member_bits: Vec<f64>,
    codec: CompiledCodec,
    parent_df: Option<&BTreeMap<Vec<u8>, u32>>,
    parent_sample_n: usize,
    cfg: &LineTreeConfig,
) -> Result<WorkNode, CodecError> {
    let (raw_bytes, line_bytes) = compute_line_bytes_stats(source, &members);
    let data_bits: f64 = member_bits.iter().sum();
    let bpb = if raw_bytes > 0 {
        data_bits / (raw_bytes as f64)
    } else {
        0.0
    };
    let compression_ratio = if bpb > 0.0 { 8.0 / bpb } else { 1.0 };
    let model_bytes = codec.to_bytes().len();

    let (word_df, word_sample_n) =
        compute_word_df(source, &members, cfg, cfg.seed.wrapping_add(id as u64))?;
    let top_words = compute_top_words(&word_df, word_sample_n, parent_df, parent_sample_n, 12);
    let (exemplar_line_ids, outlier_line_ids) =
        pick_exemplars_and_outliers(source, &members, &member_bits, 5);

    let node = LineTreeNode {
        id,
        parent_id,
        depth,
        is_leaf: true,
        children: Vec::new(),
        member_start: 0,
        record_count: members.len(),
        raw_bytes,
        line_bytes,
        model_bytes,
        data_bits,
        bpb,
        compression_ratio,
        split: None,
        top_words,
        exemplar_line_ids,
        outlier_line_ids,
        model_file: None,
    };

    Ok(WorkNode {
        node,
        members,
        member_bits,
        codec,
        word_df,
        word_sample_n,
    })
}

fn attempt_split<S: LineSource, F: Fn() -> bool>(
    source: &S,
    parent: &WorkNode,
    cfg: &LineTreeConfig,
    should_stop: &F,
) -> Result<Option<(SplitTelemetry, Vec<(Vec<u32>, Vec<f64>, CompiledCodec)>)>, CodecError> {
    let n = parent.members.len();
    let k = cfg.branching_factor.max(2);
    let ppm_cfg = make_ppm_cfg(cfg, parent.node.id);
    let mut rng = Rng64::new(ppm_cfg.seed ^ 0x517C_C1B7_2722_0A95);

    let seed_cfg = SeedConfig {
        k,
        signature_bits: cfg.signature_bits,
        min_word_entropy: cfg.min_word_entropy,
        min_df_fraction: 0.01,
        dup_hamming_threshold: cfg.dup_hamming_threshold,
        max_kmodes_iters: 20,
        seed: ppm_cfg.seed,
    };

    // Lazily sampled lines for word-based seeding / over-cluster retries.
    let seed_n = n.min(cfg.seed_sample_size.max(2));
    let mut cached_seed_lines: Option<Vec<Vec<u8>>> = None;

    // 1. Initial seed groups: default 10% exemplars vs 10% outliers by parent bpb,
    //    or word-entropy Hamming k-modes when configured.
    let (seed_codecs, seed_words) = match cfg.seed_strategy {
        SeedStrategy::ExemplarOutlier { tail_fraction } => {
            let frac = tail_fraction.clamp(0.02, 0.5);
            let mut ranked: Vec<(f64, usize, u64)> = (0..n)
                .map(|j| {
                    let len = source.raw_line_len(parent.members[j] as usize).max(1);
                    (parent.member_bits[j] / (len as f64), j, len)
                })
                .collect();
            ranked.sort_by(|a, b| {
                a.0.partial_cmp(&b.0)
                    .unwrap_or(Ordering::Equal)
                    .then_with(|| a.1.cmp(&b.1))
            });

            let total_bytes: u64 = ranked.iter().map(|&(_, _, l)| l).sum();
            let target_bytes = ((total_bytes as f64) * frac).max(1.0) as u64;
            let per_group_cap = (cfg.seed_sample_size / k).max(8);
            let mut tail_lines: Vec<Vec<u8>> = Vec::new();
            let mut tail_assign: Vec<usize> = Vec::new();

            // Select K non-overlapping quantile spans, each covering ~`tail_fraction` of total bytes.
            let mut spans: Vec<(usize, usize)> = Vec::with_capacity(k);
            if k == 2 {
                // Exemplars: lowest bpb from front until accumulated bytes >= target_bytes.
                let mut ex_end = 0usize;
                let mut acc = 0u64;
                while ex_end < n.saturating_sub(2) && (acc < target_bytes || ex_end < 2) {
                    acc += ranked[ex_end].2;
                    ex_end += 1;
                }
                // Outliers: highest bpb from back until accumulated bytes >= target_bytes.
                let mut out_start = n;
                let mut acc_out = 0u64;
                while out_start > ex_end && (acc_out < target_bytes || (n - out_start) < 2) {
                    out_start -= 1;
                    acc_out += ranked[out_start].2;
                }
                spans.push((0, ex_end.max(1)));
                spans.push((out_start.min(n.saturating_sub(1)), n));
            } else {
                // Cumulative byte positions for K evenly-spaced byte-budget windows.
                let mut cum = Vec::with_capacity(n + 1);
                cum.push(0u64);
                for &(_, _, l) in &ranked {
                    cum.push(cum.last().copied().unwrap_or(0) + l);
                }
                let max_start_byte = total_bytes.saturating_sub(target_bytes);
                for g in 0..k {
                    let start_byte = (max_start_byte * (g as u64)) / ((k - 1) as u64);
                    let end_byte = (start_byte + target_bytes).min(total_bytes);
                    let s_idx = cum
                        .partition_point(|&b| b < start_byte)
                        .min(n.saturating_sub(1));
                    let mut e_idx = cum.partition_point(|&b| b < end_byte).min(n);
                    if e_idx <= s_idx {
                        e_idx = (s_idx + 1).min(n);
                    }
                    spans.push((s_idx, e_idx));
                }
            }

            for (g, (start, end)) in spans.into_iter().enumerate() {
                let span_len = end.saturating_sub(start);
                if span_len == 0 {
                    continue;
                }
                let take = span_len.min(per_group_cap);
                let picked_offsets = if span_len > take {
                    rng.sample_indices_sorted(span_len, take)
                } else {
                    (0..span_len).collect()
                };
                for off in picked_offsets {
                    let orig_j = ranked[start + off].1;
                    let line = source.read_line_trimmed(
                        parent.members[orig_j] as usize,
                        cfg.seed_max_line_bytes.max(1),
                    )?;
                    tail_lines.push(line);
                    tail_assign.push(g);
                }
            }
            let codecs = train_cluster_codecs(&tail_lines, &tail_assign, k, &ppm_cfg, &mut rng)?;
            (codecs, Vec::new())
        }
        SeedStrategy::WordKModes => {
            let seed_idxs: Vec<usize> = if n > seed_n {
                rng.sample_indices_sorted(n, seed_n)
            } else {
                (0..n).collect()
            };
            let seed_members: Vec<u32> = seed_idxs.iter().map(|&j| parent.members[j]).collect();
            let sl = load_lines(source, &seed_members, cfg.seed_max_line_bytes.max(1))?;
            let mut seed_res =
                seed_cluster_lines(sl.len(), |i| sl[i].clone(), &cfg.extractor, &seed_cfg);
            if seed_res.num_clusters < 2 {
                let shingle_ext = WordExtractor::shingles(4);
                seed_res = seed_cluster_lines(sl.len(), |i| sl[i].clone(), &shingle_ext, &seed_cfg);
            }
            let (seed_assign, seed_k, words) = if seed_res.num_clusters >= 2 {
                (
                    seed_res.assignments,
                    seed_res.num_clusters,
                    seed_res.selected_words.into_iter().take(12).collect(),
                )
            } else {
                let mut bpbs: Vec<(f64, usize)> = seed_idxs
                    .iter()
                    .enumerate()
                    .map(|(wi, &orig_j)| {
                        let len =
                            source.raw_line_len(parent.members[orig_j] as usize).max(1) as f64;
                        (parent.member_bits[orig_j] / len, wi)
                    })
                    .collect();
                bpbs.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(Ordering::Equal));
                let mut a = vec![0usize; sl.len()];
                let mid = bpbs.len() / 2;
                for &(_, wi) in &bpbs[mid..] {
                    a[wi] = 1;
                }
                (a, 2, Vec::new())
            };
            let codecs = train_cluster_codecs(&sl, &seed_assign, seed_k, &ppm_cfg, &mut rng)?;
            cached_seed_lines = Some(sl);
            (codecs, words)
        }
    };

    if seed_codecs.len() < 2 {
        #[cfg(feature = "std")]
        if cfg.verbose {
            std::eprintln!(
                "[line-tree] node {} (n={}): rejected (seed_codecs collapsed to {})",
                parent.node.id,
                n,
                seed_codecs.len()
            );
        }
        return Ok(None);
    }

    // 3. Draw EM working sample (decoupled from seed sample) and run EM refinement.
    let em_n = n.min(cfg.em_sample_size.max(seed_n));
    let working_idxs: Vec<usize> = if n > em_n {
        rng.sample_indices_sorted(n, em_n)
    } else {
        (0..n).collect()
    };
    let working_members: Vec<u32> = working_idxs.iter().map(|&j| parent.members[j]).collect();
    let working_lines = load_lines(source, &working_members, cfg.max_line_bytes)?;

    let mut em_ppm_cfg = ppm_cfg.clone();
    if working_lines.len() < n {
        em_ppm_cfg.min_cluster_records = ((cfg.min_leaf_records * working_lines.len()) / n).max(2);
    }

    // Helper closure to run EM (with optional HeldOut validation) from a set of seed codecs.
    let run_em_attempt = |codecs_in: Vec<CompiledCodec>,
                          attempt_rng: &mut Rng64|
     -> Result<
        Option<(crate::line_tree::em::EmSplitResult, Option<f64>)>,
        CodecError,
    > {
        if codecs_in.len() < 2 {
            return Ok(None);
        }
        match cfg.criterion {
            SplitCriterion::HeldOut {
                val_fraction,
                min_val_bpb_gain,
            } => {
                let val_n = ((working_lines.len() as f64) * val_fraction.clamp(0.05, 0.4)) as usize;
                let train_n = working_lines.len().saturating_sub(val_n);
                if val_n < 8 || train_n < 2 * em_ppm_cfg.min_cluster_records.max(1) {
                    return Ok(None);
                }
                let val_set_idxs = attempt_rng.sample_indices_sorted(working_lines.len(), val_n);
                let mut is_val = vec![false; working_lines.len()];
                for &vi in &val_set_idxs {
                    is_val[vi] = true;
                }
                let mut tr_lines = Vec::with_capacity(train_n);
                let mut va_lines = Vec::with_capacity(val_n);
                let mut va_bytes = 0u64;
                for i in 0..working_lines.len() {
                    if is_val[i] {
                        va_bytes += working_lines[i].len().max(1) as u64;
                        va_lines.push(working_lines[i].clone());
                    } else {
                        tr_lines.push(working_lines[i].clone());
                    }
                }
                let parent_tr_codec =
                    train_ppm_codec(tr_lines.iter().map(|v| v.as_slice()), &em_ppm_cfg)?;
                let Some(tr_em) =
                    refine_from_seed_codecs(&tr_lines, codecs_in.clone(), &em_ppm_cfg)?
                else {
                    return Ok(None);
                };
                let val_parent_bits: f64 =
                    score_single_codec(&va_lines, &parent_tr_codec, cfg.threads)?
                        .into_iter()
                        .sum();
                let mut tr_counts = vec![0usize; tr_em.codecs.len()];
                for &a in &tr_em.assignments {
                    tr_counts[a] += 1;
                }
                let priors: Vec<f64> = tr_counts
                    .iter()
                    .map(|&c| -log2_f64((c.max(1) as f64) / (tr_lines.len() as f64)))
                    .collect();
                let (va_assign, va_bits, _) = score_e_step(
                    &va_lines,
                    &tr_em.codecs,
                    &priors,
                    EmRefinementMode::Hard,
                    cfg.threads,
                )?;
                let mut va_counts = vec![0usize; tr_em.codecs.len()];
                for &a in &va_assign {
                    va_counts[a] += 1;
                }
                let val_child_bits: f64 =
                    va_bits.iter().sum::<f64>() + compute_routing_bits(&va_counts, va_lines.len());
                let val_gain_bpb = (val_parent_bits - val_child_bits) / (va_bytes.max(1) as f64);
                if val_gain_bpb < min_val_bpb_gain {
                    return Ok(None);
                }
                let Some(full_em) =
                    refine_from_seed_codecs(&working_lines, codecs_in, &em_ppm_cfg)?
                else {
                    return Ok(None);
                };
                Ok(Some((full_em, Some(val_gain_bpb))))
            }
            _ => {
                let Some(em) = refine_from_seed_codecs(&working_lines, codecs_in, &em_ppm_cfg)?
                else {
                    return Ok(None);
                };
                Ok(Some((em, None)))
            }
        }
    };

    // Preload full node lines lazily (only if we subsampled and need full-node evaluation).
    let mut cached_all_lines: Option<Vec<Vec<u8>>> = None;

    // Unified attempt loop: attempt 0 uses initial seed_codecs; retries 1..=em_retry_attempts
    // over-cluster into K_over = 3, 4, 5 (diversifying the extractor if needed) and pick a random K subset.
    let total_attempts = 1 + cfg.em_retry_attempts;
    for attempt in 0..total_attempts {
        if should_stop() {
            return Ok(None);
        }
        let cur_seed_codecs = if attempt == 0 {
            seed_codecs.clone()
        } else {
            if cached_seed_lines.is_none() {
                let seed_idxs: Vec<usize> = if n > seed_n {
                    rng.sample_indices_sorted(n, seed_n)
                } else {
                    (0..n).collect()
                };
                let seed_members: Vec<u32> = seed_idxs.iter().map(|&j| parent.members[j]).collect();
                cached_seed_lines = Some(load_lines(
                    source,
                    &seed_members,
                    cfg.seed_max_line_bytes.max(1),
                )?);
            }
            let seed_lines = cached_seed_lines.as_ref().unwrap();
            let k_over = (k + attempt).clamp(3, 5);
            let retry_seed = ppm_cfg
                .seed
                .wrapping_add((attempt as u64).wrapping_mul(0xD6E8_FEB8_6659_FD93));
            let retry_seed_cfg = SeedConfig {
                k: k_over,
                seed: retry_seed,
                ..seed_cfg.clone()
            };
            // Diversify extractor across retries so schema-identical nodes still split on content.
            let retry_ext = match attempt % 3 {
                1 => cfg.extractor.clone(),
                2 => WordExtractor::ascii_default(),
                _ => WordExtractor::shingles(4),
            };
            let mut over_res = seed_cluster_lines(
                seed_lines.len(),
                |i| seed_lines[i].clone(),
                &retry_ext,
                &retry_seed_cfg,
            );
            if over_res.num_clusters < k_over {
                let fallback_ext = if matches!(retry_ext, WordExtractor::AsciiWord { .. }) {
                    WordExtractor::shingles(4)
                } else {
                    WordExtractor::ascii_default()
                };
                let alt = seed_cluster_lines(
                    seed_lines.len(),
                    |i| seed_lines[i].clone(),
                    &fallback_ext,
                    &retry_seed_cfg,
                );
                if alt.num_clusters > over_res.num_clusters {
                    over_res = alt;
                }
            }
            if over_res.num_clusters < k {
                continue;
            }

            let mut sub_counts = vec![0usize; over_res.num_clusters];
            for &a in &over_res.assignments {
                if a < sub_counts.len() {
                    sub_counts[a] += 1;
                }
            }
            let min_sub = (seed_lines.len() / (k_over * 4)).max(4);
            let mut eligible: Vec<usize> = (0..over_res.num_clusters)
                .filter(|&c| sub_counts[c] >= min_sub)
                .collect();
            if eligible.len() < k {
                eligible = (0..over_res.num_clusters)
                    .filter(|&c| sub_counts[c] >= 2)
                    .collect();
            }
            if eligible.len() < k {
                continue;
            }

            let picked_idxs = rng.sample_indices_sorted(eligible.len(), k);
            let picked: Vec<usize> = picked_idxs.into_iter().map(|i| eligible[i]).collect();

            let mut focused_lines = Vec::new();
            let mut focused_assign = Vec::new();
            for (line_idx, &orig_c) in over_res.assignments.iter().enumerate() {
                if let Some(new_c) = picked.iter().position(|&pc| pc == orig_c) {
                    focused_lines.push(seed_lines[line_idx].clone());
                    focused_assign.push(new_c);
                }
            }
            let retry_codecs =
                train_cluster_codecs(&focused_lines, &focused_assign, k, &ppm_cfg, &mut rng)?;
            if retry_codecs.len() < 2 {
                continue;
            }

            #[cfg(feature = "std")]
            if cfg.verbose {
                std::eprintln!(
                    "[line-tree] node {} (n={}): retry #{}/{} with K_over={} ({}, picked {:?} from {} sub-clusters)",
                    parent.node.id,
                    n,
                    attempt,
                    cfg.em_retry_attempts,
                    k_over,
                    retry_ext.label(),
                    picked,
                    over_res.num_clusters
                );
            }
            retry_codecs
        };

        let Some((em_res, heldout_val_gain_bpb)) = run_em_attempt(cur_seed_codecs, &mut rng)?
        else {
            continue;
        };

        let k_out = em_res.codecs.len();
        if k_out < 2 {
            continue;
        }

        // 4. If we subsampled, run full-node E-step over all N lines.
        let mut final_codecs = em_res.codecs;
        let (mut full_assign, mut full_bits, mut full_data_bits, mut full_routing_bits) =
            if working_lines.len() < n {
                if cached_all_lines.is_none() {
                    cached_all_lines =
                        Some(load_lines(source, &parent.members, cfg.max_line_bytes)?);
                }
                let all_lines = cached_all_lines.as_ref().unwrap();
                let mut wc = vec![0usize; k_out];
                for &a in &em_res.assignments {
                    wc[a] += 1;
                }
                let priors: Vec<f64> = wc
                    .iter()
                    .map(|&c| {
                        if cfg.use_cluster_prior && c > 0 {
                            -log2_f64((c as f64) / (working_lines.len() as f64))
                        } else {
                            0.0
                        }
                    })
                    .collect();
                let (fa, fb, _) = score_e_step(
                    all_lines,
                    &final_codecs,
                    &priors,
                    EmRefinementMode::Hard,
                    cfg.threads,
                )?;
                let mut fc = vec![0usize; k_out];
                let mut fdb = 0.0f64;
                for i in 0..n {
                    fc[fa[i]] += 1;
                    fdb += fb[i];
                }
                let frb = compute_routing_bits(&fc, n);

                // If subsample-trained child codecs generalized slightly worse than parent,
                // retrain once on the full-node partition (same max_train_bytes budget as parent)
                // and re-score so the comparison is apples-to-apples.
                if fdb >= parent.node.data_bits && fc.iter().all(|&c| c >= cfg.min_leaf_records) {
                    if let Ok(retrained) =
                        train_cluster_codecs(all_lines, &fa, k_out, &ppm_cfg, &mut rng)
                    {
                        if retrained.len() == k_out {
                            let priors2: Vec<f64> = fc
                                .iter()
                                .map(|&c| {
                                    if cfg.use_cluster_prior && c > 0 {
                                        -log2_f64((c as f64) / (n as f64))
                                    } else {
                                        0.0
                                    }
                                })
                                .collect();
                            if let Ok((fa2, fb2, _)) = score_e_step(
                                all_lines,
                                &retrained,
                                &priors2,
                                EmRefinementMode::Hard,
                                cfg.threads,
                            ) {
                                let mut fc2 = vec![0usize; k_out];
                                let mut fdb2 = 0.0f64;
                                for i in 0..n {
                                    fc2[fa2[i]] += 1;
                                    fdb2 += fb2[i];
                                }
                                if fdb2 < fdb {
                                    final_codecs = retrained;
                                    let frb2 = compute_routing_bits(&fc2, n);
                                    (fa2, fb2, fdb2, frb2)
                                } else {
                                    (fa, fb, fdb, frb)
                                }
                            } else {
                                (fa, fb, fdb, frb)
                            }
                        } else {
                            (fa, fb, fdb, frb)
                        }
                    } else {
                        (fa, fb, fdb, frb)
                    }
                } else {
                    (fa, fb, fdb, frb)
                }
            } else {
                (
                    em_res.assignments,
                    em_res.line_bits,
                    em_res.total_data_bits,
                    em_res.routing_bits,
                )
            };

        // 5. Partition into child buckets & check balance guards.
        let mut child_members: Vec<Vec<u32>> = vec![Vec::new(); k_out];
        let mut child_bits: Vec<Vec<f64>> = vec![Vec::new(); k_out];
        for i in 0..n {
            let c = full_assign[i];
            child_members[c].push(parent.members[i]);
            child_bits[c].push(full_bits[i]);
        }

        let min_allowed = cfg
            .min_leaf_records
            .max(((n as f64) * cfg.min_child_fraction) as usize)
            .max(1);
        if child_members.iter().any(|m| m.len() < min_allowed) {
            #[cfg(feature = "std")]
            if cfg.verbose && attempt + 1 == total_attempts {
                let sizes: Vec<usize> = child_members.iter().map(|m| m.len()).collect();
                std::eprintln!(
                    "[line-tree] node {} (n={}): rejected (balance guard: sizes={:?}, min_allowed={})",
                    parent.node.id, n, sizes, min_allowed
                );
            }
            continue;
        }

        // 6. Optional minimum codec separation (symmetric cross-entropy divergence).
        if cfg.min_jsd_bpb > 0.0 && k_out >= 2 {
            let sep_bpb = estimate_codec_separation_bpb(
                source,
                &child_members,
                &final_codecs,
                cfg.max_line_bytes,
                ppm_cfg.seed,
            )?;
            if sep_bpb < cfg.min_jsd_bpb {
                #[cfg(feature = "std")]
                if cfg.verbose && attempt + 1 == total_attempts {
                    std::eprintln!(
                        "[line-tree] node {} (n={}): rejected (codec separation {:.4} bpb < min_jsd_bpb {:.4})",
                        parent.node.id, n, sep_bpb, cfg.min_jsd_bpb
                    );
                }
                continue;
            }
        }

        // 7. Evaluate Post-Split Acceptance Criterion.
        let d_parent = parent.node.data_bits;
        let d_children = full_data_bits;
        let m_parent_bits = (parent.node.model_bytes * 8) as f64;
        let m_children_bits: f64 = final_codecs
            .iter()
            .map(|c| (c.to_bytes().len() * 8) as f64)
            .sum();
        let data_gain_bits = d_parent - d_children;
        let rel_data_gain = if d_parent > 0.0 {
            data_gain_bits / d_parent
        } else {
            0.0
        };
        let mdl_delta_bits =
            (d_parent + m_parent_bits) - (d_children + full_routing_bits + m_children_bits);

        let accepted = match cfg.criterion {
            SplitCriterion::MdlTwoPart {
                model_weight,
                min_gain_bits,
                min_rel_gain,
            } => {
                let weighted_mdl = (d_parent + model_weight * m_parent_bits)
                    - (d_children + full_routing_bits + model_weight * m_children_bits);
                weighted_mdl > min_gain_bits && rel_data_gain >= min_rel_gain
            }
            SplitCriterion::DataBitsOnly {
                include_routing,
                min_gain_bits,
                min_rel_gain,
                min_bpb_gain,
            } => {
                let eff_gain = data_gain_bits
                    - if include_routing {
                        full_routing_bits
                    } else {
                        0.0
                    };
                let eff_rel = if d_parent > 0.0 {
                    eff_gain / d_parent
                } else {
                    0.0
                };
                let bpb_gain = eff_gain / (parent.node.raw_bytes.max(1) as f64);
                eff_gain >= min_gain_bits && eff_rel >= min_rel_gain && bpb_gain >= min_bpb_gain
            }
            SplitCriterion::HeldOut {
                min_val_bpb_gain, ..
            } => heldout_val_gain_bpb.unwrap_or(0.0) >= min_val_bpb_gain,
        };

        if !accepted {
            #[cfg(feature = "std")]
            if cfg.verbose {
                let sizes: Vec<usize> = child_members.iter().map(|m| m.len()).collect();
                std::eprintln!(
                    "[line-tree] node {} (n={}): attempt {} rejected by criterion (sizes={:?}, rel_gain={:.3}%, parent_bpb={:.3}, children_bpb={:.3})",
                    parent.node.id,
                    n,
                    attempt,
                    sizes,
                    rel_data_gain * 100.0,
                    parent.node.bpb,
                    d_children / (parent.node.raw_bytes.max(1) as f64)
                );
            }
            continue;
        }

        #[cfg(feature = "std")]
        if cfg.verbose {
            let sizes: Vec<usize> = child_members.iter().map(|m| m.len()).collect();
            std::eprintln!(
                "[line-tree] node {} (depth {}, n={}): SPLIT -> sizes={:?}, em_iters={}, bpb {:.3} -> {:.3} (rel_gain={:.2}%, mdl_delta={:.0} bits)",
                parent.node.id,
                parent.node.depth,
                n,
                sizes,
                em_res.iterations,
                parent.node.bpb,
                d_children / (parent.node.raw_bytes.max(1) as f64),
                rel_data_gain * 100.0,
                mdl_delta_bits
            );
        }

        // Prevent unused_mut warnings if not mutated.
        let _ = (
            &mut full_assign,
            &mut full_bits,
            &mut full_data_bits,
            &mut full_routing_bits,
        );

        let telemetry = SplitTelemetry {
            seed_words,
            em_iterations: em_res.iterations,
            em_final_reassigned_frac: em_res.final_reassigned_frac,
            routing_bits: full_routing_bits,
            data_gain_bits,
            mdl_delta_bits,
        };

        let child_specs: Vec<(Vec<u32>, Vec<f64>, CompiledCodec)> = child_members
            .into_iter()
            .zip(child_bits)
            .zip(final_codecs)
            .map(|((m, b), c)| (m, b, c))
            .collect();

        return Ok(Some((telemetry, child_specs)));
    }

    #[cfg(feature = "std")]
    if cfg.verbose {
        std::eprintln!(
            "[line-tree] node {} (n={}): rejected (all {} attempts failed on {} working lines)",
            parent.node.id,
            n,
            total_attempts,
            working_lines.len()
        );
    }
    Ok(None)
}

/// Estimates minimum pairwise symmetric cross-entropy separation (in bpb) among child codecs.
fn estimate_codec_separation_bpb<S: LineSource>(
    source: &S,
    child_members: &[Vec<u32>],
    codecs: &[CompiledCodec],
    max_line_bytes: usize,
    seed: u64,
) -> Result<f64, CodecError> {
    let k = codecs.len();
    let mut rng = Rng64::new(seed ^ 0xA5A5_A5A5);
    let mut samples: Vec<Vec<Vec<u8>>> = Vec::with_capacity(k);
    for m in child_members {
        let take = m.len().min(64);
        let idxs = rng.sample_indices_sorted(m.len(), take);
        let mut s = Vec::with_capacity(take);
        for j in idxs {
            s.push(source.read_line_trimmed(m[j] as usize, max_line_bytes)?);
        }
        samples.push(s);
    }

    let mut min_sep = f64::INFINITY;
    for a in 0..k {
        for b in (a + 1)..k {
            let mut diff_ab = 0.0f64;
            let mut bytes_a = 0u64;
            for line in &samples[a] {
                let own = line_surprisal_bits(&codecs[a], line)?;
                let other = line_surprisal_bits(&codecs[b], line)?;
                diff_ab += other - own;
                bytes_a += line.len().max(1) as u64;
            }
            let mut diff_ba = 0.0f64;
            let mut bytes_b = 0u64;
            for line in &samples[b] {
                let own = line_surprisal_bits(&codecs[b], line)?;
                let other = line_surprisal_bits(&codecs[a], line)?;
                diff_ba += other - own;
                bytes_b += line.len().max(1) as u64;
            }
            let sym_sep =
                0.5 * (diff_ab / (bytes_a.max(1) as f64) + diff_ba / (bytes_b.max(1) as f64));
            if sym_sep < min_sep {
                min_sep = sym_sep;
            }
        }
    }
    Ok(if min_sep.is_finite() { min_sep } else { 0.0 })
}

fn assign_euler_ranges<S: LineSource>(
    node_id: usize,
    work_nodes: &mut [WorkNode],
    source: &S,
    leaf_order: &mut Vec<u32>,
    leaf_bpb: &mut Vec<f32>,
) {
    let start = leaf_order.len();
    work_nodes[node_id].node.member_start = start;

    if work_nodes[node_id].node.is_leaf {
        // Sort leaf members by line_id ascending for clean disk locality & determinism.
        let mut pairs: Vec<(u32, f32)> = work_nodes[node_id]
            .members
            .iter()
            .zip(work_nodes[node_id].member_bits.iter())
            .map(|(&id, &bits)| {
                let len = source.raw_line_len(id as usize).max(1) as f64;
                (id, (bits / len) as f32)
            })
            .collect();
        pairs.sort_unstable_by_key(|&(id, _)| id);
        for (id, bpb) in pairs {
            leaf_order.push(id);
            leaf_bpb.push(bpb);
        }
        work_nodes[node_id].node.record_count = leaf_order.len() - start;
    } else {
        let children = work_nodes[node_id].node.children.clone();
        for cid in children {
            assign_euler_ranges(cid, work_nodes, source, leaf_order, leaf_bpb);
        }
        work_nodes[node_id].node.record_count = leaf_order.len() - start;
    }
}

/// Samples up to `max_samples` trimmed lines from a leaf and returns `(samples, own_bpb)`.
fn sample_leaf_for_merge<S: LineSource>(
    source: &S,
    wn: &WorkNode,
    max_line_bytes: usize,
    seed: u64,
) -> Result<(Vec<Vec<u8>>, f64), CodecError> {
    let take = wn.members.len().min(64);
    if take == 0 {
        return Ok((Vec::new(), 0.0));
    }
    let mut rng = Rng64::new(seed);
    let idxs = rng.sample_indices_sorted(wn.members.len(), take);
    let mut samples = Vec::with_capacity(take);
    let mut bits = 0.0f64;
    let mut bytes = 0u64;
    for j in idxs {
        let line = source.read_line_trimmed(wn.members[j] as usize, max_line_bytes)?;
        bits += line_surprisal_bits(&wn.codec, &line)?;
        bytes += line.len().max(1) as u64;
        samples.push(line);
    }
    Ok((samples, bits / (bytes.max(1) as f64)))
}

/// Computes symmetric cross-entropy divergence (in bpb) between two leaves using their samples.
fn pairwise_leaf_sym_kl(
    samples_a: &[Vec<u8>],
    own_bpb_a: f64,
    codec_a: &CompiledCodec,
    samples_b: &[Vec<u8>],
    own_bpb_b: f64,
    codec_b: &CompiledCodec,
) -> Result<f64, CodecError> {
    if samples_a.is_empty() || samples_b.is_empty() {
        return Ok(f64::INFINITY);
    }
    let mut bits_ab = 0.0f64;
    let mut bytes_a = 0u64;
    for line in samples_a {
        bits_ab += line_surprisal_bits(codec_b, line)?;
        bytes_a += line.len().max(1) as u64;
    }
    let mut bits_ba = 0.0f64;
    let mut bytes_b = 0u64;
    for line in samples_b {
        bits_ba += line_surprisal_bits(codec_a, line)?;
        bytes_b += line.len().max(1) as u64;
    }
    let bpb_ab = bits_ab / (bytes_a.max(1) as f64);
    let bpb_ba = bits_ba / (bytes_b.max(1) as f64);
    Ok(0.5 * ((bpb_ab - own_bpb_a) + (bpb_ba - own_bpb_b)))
}

/// Detaches a merged-away leaf `drop_id` from the tree, collapsing any unary internal ancestors.
fn detach_node_and_collapse(work_nodes: &mut [WorkNode], drop_id: usize) {
    let Some(mut cur_parent) = work_nodes[drop_id].node.parent_id else {
        return;
    };
    work_nodes[drop_id].node.parent_id = None;
    work_nodes[cur_parent]
        .node
        .children
        .retain(|&c| c != drop_id);

    loop {
        let ch_len = work_nodes[cur_parent].node.children.len();
        if ch_len == 0 {
            if let Some(gp) = work_nodes[cur_parent].node.parent_id {
                work_nodes[cur_parent].node.parent_id = None;
                work_nodes[gp].node.children.retain(|&c| c != cur_parent);
                cur_parent = gp;
                continue;
            } else {
                // Root lost all children (should not happen when >= 1 leaf remains).
                break;
            }
        } else if ch_len == 1 {
            let only_child = work_nodes[cur_parent].node.children[0];
            if let Some(gp) = work_nodes[cur_parent].node.parent_id {
                // Splice `only_child` directly into `gp` in place of `cur_parent`.
                for slot in work_nodes[gp].node.children.iter_mut() {
                    if *slot == cur_parent {
                        *slot = only_child;
                    }
                }
                work_nodes[only_child].node.parent_id = Some(gp);
                work_nodes[cur_parent].node.children.clear();
                work_nodes[cur_parent].node.parent_id = None;
            }
            // If `cur_parent == 0` (root has 1 child), we handle root promotion during compaction.
            break;
        } else {
            break;
        }
    }
}

/// Compacts `work_nodes` to only nodes reachable from root, promoting a unary root if needed,
/// remapping IDs densely `0..M`, recomputing depths, and propagating `raw_bytes` bottom-up.
fn compact_work_nodes(work_nodes: &mut Vec<WorkNode>) {
    if work_nodes.is_empty() {
        return;
    }
    // Find effective root (skip unary root wrappers created by merging).
    let mut root_old = 0usize;
    while !work_nodes[root_old].node.is_leaf && work_nodes[root_old].node.children.len() == 1 {
        root_old = work_nodes[root_old].node.children[0];
    }

    // Preorder DFS to collect reachable old IDs.
    let mut order: Vec<usize> = Vec::with_capacity(work_nodes.len());
    let mut stack: Vec<usize> = vec![root_old];
    while let Some(u) = stack.pop() {
        order.push(u);
        let ch = &work_nodes[u].node.children;
        for &c in ch.iter().rev() {
            stack.push(c);
        }
    }

    let mut old_to_new: Vec<Option<usize>> = vec![None; work_nodes.len()];
    for (new_id, &old_id) in order.iter().enumerate() {
        old_to_new[old_id] = Some(new_id);
    }

    let mut old_slots: Vec<Option<WorkNode>> = work_nodes.drain(..).map(Some).collect();
    let mut compacted: Vec<WorkNode> = Vec::with_capacity(order.len());
    for (new_id, &old_id) in order.iter().enumerate() {
        let mut wn = old_slots[old_id].take().unwrap();
        wn.node.id = new_id;
        wn.node.parent_id = if new_id == 0 {
            None
        } else {
            wn.node.parent_id.and_then(|p| old_to_new[p])
        };
        wn.node.children = wn
            .node
            .children
            .iter()
            .filter_map(|&c| old_to_new[c])
            .collect();
        wn.node.is_leaf = wn.node.children.is_empty();
        compacted.push(wn);
    }

    // Recompute depths top-down (order is preorder, so parent always precedes child).
    compacted[0].node.depth = 0;
    for i in 1..compacted.len() {
        if let Some(p) = compacted[i].node.parent_id {
            compacted[i].node.depth = compacted[p].node.depth + 1;
        }
    }

    // Propagate `raw_bytes` and `record_count` bottom-up for internal nodes.
    for i in (0..compacted.len()).rev() {
        if !compacted[i].node.is_leaf {
            let mut sum_bytes = 0u64;
            let mut sum_recs = 0usize;
            for &c in &compacted[i].node.children {
                sum_bytes += compacted[c].node.raw_bytes;
                sum_recs += compacted[c].node.record_count;
            }
            compacted[i].node.raw_bytes = sum_bytes;
            compacted[i].node.record_count = sum_recs;
        }
    }

    *work_nodes = compacted;
}

/// Bottom-up leaf consolidation: computes pairwise symmetric cross-entropy divergence
/// between leaves and greedily merges pairs with `sym_kl < cfg.merge_threshold_bpb`.
fn consolidate_similar_leaves<S: LineSource + Sync>(
    source: &S,
    work_nodes: &mut Vec<WorkNode>,
    cfg: &LineTreeConfig,
) -> Result<usize, CodecError> {
    let active: Vec<usize> = work_nodes
        .iter()
        .enumerate()
        .filter(|(_, wn)| wn.node.is_leaf && !wn.members.is_empty())
        .map(|(id, _)| id)
        .collect();
    if active.len() < 2 {
        return Ok(0);
    }

    let l = active.len();
    let mut samples: Vec<Vec<Vec<u8>>> = Vec::with_capacity(l);
    let mut own_bpb: Vec<f64> = Vec::with_capacity(l);
    for (idx, &nid) in active.iter().enumerate() {
        let seed = cfg
            .seed
            .wrapping_add((nid as u64).wrapping_mul(0x9E37_79B9))
            ^ (idx as u64);
        let (s, b) = sample_leaf_for_merge(source, &work_nodes[nid], cfg.max_line_bytes, seed)?;
        samples.push(s);
        own_bpb.push(b);
    }

    // Symmetric matrix stored flat `l * l` (upper triangle used, mirrored).
    let mut dist = vec![f64::INFINITY; l * l];
    let mut pairs: Vec<(usize, usize)> = Vec::with_capacity(l * (l - 1) / 2);
    for i in 0..l {
        for j in (i + 1)..l {
            pairs.push((i, j));
        }
    }

    let pair_vals: Vec<Result<f64, CodecError>> = {
        #[cfg(feature = "std")]
        {
            if cfg.threads > 1 && pairs.len() >= 16 {
                let workers = cfg.threads.min(pairs.len());
                let chunk = pairs.len().div_ceil(workers);
                let work_ref: &[WorkNode] = work_nodes;
                let samples_ref: &[Vec<Vec<u8>>] = &samples;
                let own_ref: &[f64] = &own_bpb;
                let active_ref: &[usize] = &active;
                std::thread::scope(|s| {
                    let handles: Vec<_> = pairs
                        .chunks(chunk)
                        .map(|slice| {
                            s.spawn(move || {
                                let mut out = Vec::with_capacity(slice.len());
                                for &(i, j) in slice {
                                    out.push(pairwise_leaf_sym_kl(
                                        &samples_ref[i],
                                        own_ref[i],
                                        &work_ref[active_ref[i]].codec,
                                        &samples_ref[j],
                                        own_ref[j],
                                        &work_ref[active_ref[j]].codec,
                                    ));
                                }
                                out
                            })
                        })
                        .collect();
                    let mut all = Vec::with_capacity(pairs.len());
                    for h in handles {
                        all.extend(h.join().unwrap());
                    }
                    all
                })
            } else {
                pairs
                    .iter()
                    .map(|&(i, j)| {
                        pairwise_leaf_sym_kl(
                            &samples[i],
                            own_bpb[i],
                            &work_nodes[active[i]].codec,
                            &samples[j],
                            own_bpb[j],
                            &work_nodes[active[j]].codec,
                        )
                    })
                    .collect()
            }
        }
        #[cfg(not(feature = "std"))]
        {
            pairs
                .iter()
                .map(|&(i, j)| {
                    pairwise_leaf_sym_kl(
                        &samples[i],
                        own_bpb[i],
                        &work_nodes[active[i]].codec,
                        &samples[j],
                        own_bpb[j],
                        &work_nodes[active[j]].codec,
                    )
                })
                .collect()
        }
    };

    for ((i, j), v) in pairs.into_iter().zip(pair_vals) {
        let d = v?;
        dist[i * l + j] = d;
        dist[j * l + i] = d;
    }

    let mut alive = vec![true; l];
    let mut alive_count = l;
    let mut merges = 0usize;

    while alive_count >= 2 {
        let mut best_d = f64::INFINITY;
        let mut best_pair = (0usize, 0usize);
        for i in 0..l {
            if !alive[i] {
                continue;
            }
            for j in (i + 1)..l {
                if !alive[j] {
                    continue;
                }
                let d = dist[i * l + j];
                if d < best_d {
                    best_d = d;
                    best_pair = (i, j);
                }
            }
        }

        if best_d >= cfg.merge_threshold_bpb || !best_d.is_finite() {
            break;
        }

        let (i, j) = best_pair;
        let (keep_slot, drop_slot) =
            if work_nodes[active[i]].members.len() >= work_nodes[active[j]].members.len() {
                (i, j)
            } else {
                (j, i)
            };
        let keep_id = active[keep_slot];
        let drop_id = active[drop_slot];

        #[cfg(feature = "std")]
        if cfg.verbose {
            std::eprintln!(
                "[line-tree] merge leaf {} (n={}) <- leaf {} (n={}), sym_kl={:.4} bpb < {:.4}",
                keep_id,
                work_nodes[keep_id].members.len(),
                drop_id,
                work_nodes[drop_id].members.len(),
                best_d,
                cfg.merge_threshold_bpb
            );
        }

        let mut merged_members = core::mem::take(&mut work_nodes[keep_id].members);
        merged_members.extend(core::mem::take(&mut work_nodes[drop_id].members));
        work_nodes[drop_id].member_bits.clear();

        let keep_parent = work_nodes[keep_id].node.parent_id;
        let keep_depth = work_nodes[keep_id].node.depth;
        let parent_df = keep_parent.map(|p| work_nodes[p].word_df.clone());
        let parent_sample_n = keep_parent
            .map(|p| work_nodes[p].word_sample_n)
            .unwrap_or(0);

        let rebuilt = build_initial_node(
            source,
            keep_id,
            keep_parent,
            keep_depth,
            merged_members,
            parent_df.as_ref(),
            parent_sample_n,
            cfg,
        )?;
        work_nodes[keep_id] = rebuilt;

        detach_node_and_collapse(work_nodes, drop_id);
        alive[drop_slot] = false;
        alive_count -= 1;
        merges += 1;

        // Refresh samples and row/col distances for `keep_slot`.
        let seed = cfg
            .seed
            .wrapping_add((keep_id as u64).wrapping_mul(0x9E37_79B9))
            ^ ((merges as u64) << 16);
        let (s, b) = sample_leaf_for_merge(source, &work_nodes[keep_id], cfg.max_line_bytes, seed)?;
        samples[keep_slot] = s;
        own_bpb[keep_slot] = b;

        for other in 0..l {
            if other == keep_slot || !alive[other] {
                continue;
            }
            let d = pairwise_leaf_sym_kl(
                &samples[keep_slot],
                own_bpb[keep_slot],
                &work_nodes[keep_id].codec,
                &samples[other],
                own_bpb[other],
                &work_nodes[active[other]].codec,
            )?;
            dist[keep_slot * l + other] = d;
            dist[other * l + keep_slot] = d;
        }
    }

    if merges > 0 {
        compact_work_nodes(work_nodes);
    }
    Ok(merges)
}
