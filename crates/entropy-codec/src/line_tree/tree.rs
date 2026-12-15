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
    #[default]
    BestFirst,
    DepthFirst,
    BreadthFirst,
}

/// Complete configuration for building a `LineTree`.
#[derive(Debug, Clone)]
pub struct LineTreeConfig {
    pub branching_factor: usize,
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
    pub threads: usize,
    pub seed: u64,
    /// Print per-node split diagnostics to stderr (when `std` feature is enabled).
    pub verbose: bool,
}

impl Default for LineTreeConfig {
    fn default() -> Self {
        Self {
            branching_factor: 2,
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
            em_reassign_tol: 0.005,
            use_cluster_prior: true,
            criterion: SplitCriterion::default(),
            expansion: ExpansionOrder::BestFirst,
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
    #[cfg(not(unix))]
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
pub fn build_line_tree<S: LineSource>(
    source: &S,
    source_filename: &str,
    index_file: Option<String>,
    cfg: &LineTreeConfig,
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

    while let Some(item) = heap.pop() {
        let node_id = item.node_id;

        // Pre-split structural guards.
        if active_leaves >= cfg.max_leaves {
            break;
        }
        if let Some(max_n) = cfg.max_nodes {
            if work_nodes.len() >= max_n {
                break;
            }
        }
        {
            let wn = &work_nodes[node_id];
            if wn.node.depth >= cfg.max_depth
                || wn.node.record_count < 2 * cfg.min_leaf_records.max(1)
                || wn.node.raw_bytes < 2 * cfg.min_leaf_bytes
                || wn.node.bpb <= cfg.min_parent_bpb
            {
                continue;
            }
        }

        // Attempt to split `node_id`.
        let split_outcome = attempt_split(source, &work_nodes[node_id], cfg)?;
        let Some((telemetry, child_specs)) = split_outcome else {
            continue;
        };

        // Check max_leaves and max_nodes budgets.
        let k_new = child_specs.len();
        if active_leaves + k_new - 1 > cfg.max_leaves {
            continue;
        }
        if let Some(max_n) = cfg.max_nodes {
            if work_nodes.len() + k_new > max_n {
                break;
            }
        }

        let parent_depth = work_nodes[node_id].node.depth;
        let parent_df = work_nodes[node_id].word_df.clone();
        let parent_sample_n = work_nodes[node_id].word_sample_n;

        let mut child_ids = Vec::with_capacity(k_new);
        for (c_members, c_bits, c_codec) in child_specs {
            let cid = work_nodes.len();
            let c_work = finalize_child_node(
                source,
                cid,
                Some(node_id),
                parent_depth + 1,
                c_members,
                c_bits,
                c_codec,
                Some(&parent_df),
                parent_sample_n,
                cfg,
            )?;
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
    })
}

fn expansion_priority(node: &LineTreeNode, order: ExpansionOrder, seq: usize) -> f64 {
    match order {
        ExpansionOrder::BestFirst => node.data_bits,
        ExpansionOrder::DepthFirst => (node.depth as f64) * 1e9 + (seq as f64),
        ExpansionOrder::BreadthFirst => -(node.depth as f64) * 1e9 - (seq as f64),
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
        seed: cfg.seed.wrapping_add((node_id as u64).wrapping_mul(0x9E37_79B9)),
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

fn attempt_split<S: LineSource>(
    source: &S,
    parent: &WorkNode,
    cfg: &LineTreeConfig,
) -> Result<Option<(SplitTelemetry, Vec<(Vec<u32>, Vec<f64>, CompiledCodec)>)>, CodecError> {
    let n = parent.members.len();
    let k = cfg.branching_factor.max(2);
    let ppm_cfg = make_ppm_cfg(cfg, parent.node.id);
    let mut rng = Rng64::new(ppm_cfg.seed ^ 0x517C_C1B7_2722_0A95);

    // 1. Subsample for fast seed clustering (default <= 512 records, capped at <= 1024 bytes/record).
    let seed_n = n.min(cfg.seed_sample_size.max(2));
    let seed_idxs: Vec<usize> = if n > seed_n {
        rng.sample_indices_sorted(n, seed_n)
    } else {
        (0..n).collect()
    };
    let seed_members: Vec<u32> = seed_idxs.iter().map(|&j| parent.members[j]).collect();
    let seed_lines = load_lines(source, &seed_members, cfg.seed_max_line_bytes.max(1))?;

    // 2. Seed clustering: primary extractor -> ByteShingles(4) fallback -> outlier split fallback.
    let seed_cfg = SeedConfig {
        k,
        signature_bits: cfg.signature_bits,
        min_word_entropy: cfg.min_word_entropy,
        min_df_fraction: 0.01,
        dup_hamming_threshold: cfg.dup_hamming_threshold,
        max_kmodes_iters: 20,
        seed: ppm_cfg.seed,
    };
    let mut seed_res = seed_cluster_lines(
        seed_lines.len(),
        |i| seed_lines[i].clone(),
        &cfg.extractor,
        &seed_cfg,
    );
    if seed_res.num_clusters < 2 {
        let shingle_ext = WordExtractor::shingles(4);
        seed_res = seed_cluster_lines(
            seed_lines.len(),
            |i| seed_lines[i].clone(),
            &shingle_ext,
            &seed_cfg,
        );
    }
    let (seed_assign, seed_k, seed_words) = if seed_res.num_clusters >= 2 {
        (
            seed_res.assignments,
            seed_res.num_clusters,
            seed_res.selected_words.into_iter().take(12).collect(),
        )
    } else {
        // Outlier split fallback: split seed sample by median parent surprisal bpb.
        let mut bpbs: Vec<(f64, usize)> = seed_idxs
            .iter()
            .enumerate()
            .map(|(wi, &orig_j)| {
                let len = source.raw_line_len(parent.members[orig_j] as usize).max(1) as f64;
                (parent.member_bits[orig_j] / len, wi)
            })
            .collect();
        bpbs.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(Ordering::Equal));
        let mut a = vec![0usize; seed_lines.len()];
        let mid = bpbs.len() / 2;
        for &(_, wi) in &bpbs[mid..] {
            a[wi] = 1;
        }
        (a, 2, Vec::new())
    };

    // Train K initial seed PPM codecs on the compact seed sample.
    let seed_codecs = train_cluster_codecs(&seed_lines, &seed_assign, seed_k, &ppm_cfg, &mut rng)?;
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
        em_ppm_cfg.min_cluster_records =
            ((cfg.min_leaf_records * working_lines.len()) / n).max(2);
    }

    let (em_res, heldout_val_gain_bpb) = match cfg.criterion {
        SplitCriterion::HeldOut {
            val_fraction,
            min_val_bpb_gain,
        } => {
            let val_n = ((working_lines.len() as f64) * val_fraction.clamp(0.05, 0.4)) as usize;
            let train_n = working_lines.len().saturating_sub(val_n);
            if val_n < 8 || train_n < 2 * em_ppm_cfg.min_cluster_records.max(1) {
                return Ok(None);
            }
            let val_set_idxs = rng.sample_indices_sorted(working_lines.len(), val_n);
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
                refine_from_seed_codecs(&tr_lines, seed_codecs.clone(), &em_ppm_cfg)?
            else {
                return Ok(None);
            };
            // Evaluate parent vs children on held-out validation lines.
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

            // Re-run full working-set EM now that held-out passed.
            let Some(full_em) =
                refine_from_seed_codecs(&working_lines, seed_codecs, &em_ppm_cfg)?
            else {
                return Ok(None);
            };
            (full_em, Some(val_gain_bpb))
        }
        _ => {
            let Some(em) = refine_from_seed_codecs(&working_lines, seed_codecs, &em_ppm_cfg)?
            else {
                #[cfg(feature = "std")]
                if cfg.verbose {
                    std::eprintln!(
                        "[line-tree] node {} (n={}): rejected (EM collapsed/starved on {} working lines)",
                        parent.node.id,
                        n,
                        working_lines.len()
                    );
                }
                return Ok(None);
            };
            (em, None)
        }
    };

    let k_out = em_res.codecs.len();
    if k_out < 2 {
        return Ok(None);
    }

    // 4. If we subsampled, run one final full-node E-step over all N lines.
    let (full_assign, full_bits, full_data_bits, full_routing_bits) = if working_lines.len() < n {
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
        let all_lines = load_lines(source, &parent.members, cfg.max_line_bytes)?;
        let (fa, fb, _) = score_e_step(
            &all_lines,
            &em_res.codecs,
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
        (fa, fb, fdb, frb)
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
        if cfg.verbose {
            let sizes: Vec<usize> = child_members.iter().map(|m| m.len()).collect();
            std::eprintln!(
                "[line-tree] node {} (n={}): rejected (balance guard: sizes={:?}, min_allowed={})",
                parent.node.id, n, sizes, min_allowed
            );
        }
        return Ok(None);
    }

    // 6. Optional minimum codec separation (symmetric cross-entropy divergence).
    if cfg.min_jsd_bpb > 0.0 && k_out >= 2 {
        let sep_bpb = estimate_codec_separation_bpb(
            source,
            &child_members,
            &em_res.codecs,
            cfg.max_line_bytes,
            ppm_cfg.seed,
        )?;
        if sep_bpb < cfg.min_jsd_bpb {
            #[cfg(feature = "std")]
            if cfg.verbose {
                std::eprintln!(
                    "[line-tree] node {} (n={}): rejected (codec separation {:.4} bpb < min_jsd_bpb {:.4})",
                    parent.node.id, n, sep_bpb, cfg.min_jsd_bpb
                );
            }
            return Ok(None);
        }
    }

    // 7. Evaluate Post-Split Acceptance Criterion.
    let d_parent = parent.node.data_bits;
    let d_children = full_data_bits;
    let m_parent_bits = (parent.node.model_bytes * 8) as f64;
    let m_children_bits: f64 = em_res
        .codecs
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
            let eff_gain = data_gain_bits - if include_routing { full_routing_bits } else { 0.0 };
            let eff_rel = if d_parent > 0.0 { eff_gain / d_parent } else { 0.0 };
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
                "[line-tree] node {} (n={}): rejected by criterion (sizes={:?}, rel_gain={:.3}%, data_gain={:.0} bits, mdl_delta={:.0} bits, parent_bpb={:.3}, children_bpb={:.3})",
                parent.node.id,
                n,
                sizes,
                rel_data_gain * 100.0,
                data_gain_bits,
                mdl_delta_bits,
                parent.node.bpb,
                d_children / (parent.node.raw_bytes.max(1) as f64)
            );
        }
        return Ok(None);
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
        .zip(child_bits.into_iter())
        .zip(em_res.codecs.into_iter())
        .map(|((m, b), c)| (m, b, c))
        .collect();

    Ok(Some((telemetry, child_specs)))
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
            let sym_sep = 0.5
                * (diff_ab / (bytes_a.max(1) as f64) + diff_ba / (bytes_b.max(1) as f64));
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
