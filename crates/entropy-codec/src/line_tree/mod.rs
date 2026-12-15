//! Recursive entropy-codec clustering for JSONL and general line-oriented datasets.
//!
//! See `line-tree.md` for the full architectural specification.

pub mod em;
pub mod format;
pub mod index;
pub mod seed;
pub mod tree;
pub mod words;

pub use em::{
    compute_routing_bits, line_surprisal_bits, refine_clusters_em, train_ppm_codec,
    EmRefinementMode, EmSplitResult, PpmEmConfig,
};
pub use format::{
    serialize_tree_json, LineTreeMap, INLINE_ASSIGNMENT_LIMIT, LTMAP_FLAG_HAS_BPB,
    LTMAP_FLAG_U64_IDS, LTMAP_HEADER_LEN, LTMAP_MAGIC, LTMAP_VERSION,
};
pub use index::{
    compute_fingerprint_bytes, compute_fingerprint_parts, compute_multi_fingerprint,
    strip_line_ending, LineIndex, LineIndexHeader, SourceFileEntry, LTIDX_FLAG_HAS_CRLF,
    LTIDX_FLAG_U32_OFFSETS, LTIDX_HEADER_LEN, LTIDX_MAGIC, LTIDX_VERSION,
};
#[cfg(feature = "std")]
pub use index::io::{
    build_index_file, build_multi_index_file, fingerprint_file, load_index_file,
    IndexedFileReader, MultiFileIndexedReader,
};
pub use seed::{
    bernoulli_entropy, seed_cluster_lines, BitSig, Rng64, SeedClusterResult, SeedConfig,
};
#[cfg(feature = "std")]
pub use tree::{FileLineSource, MultiFileLineSource};
pub use tree::{
    build_line_tree, ExpansionOrder, LineBytesStats, LineSource, LineTree, LineTreeConfig,
    LineTreeNode, SliceLineSource, SplitCriterion, SplitTelemetry, WordStat,
};
pub use words::WordExtractor;
