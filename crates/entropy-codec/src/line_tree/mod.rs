//! Recursive entropy-codec clustering for JSONL and general line-oriented datasets.
//!
//! See `line-tree.md` for the full architectural specification.

pub mod em;
pub mod embed;
pub mod format;
pub mod index;
pub mod seed;
pub mod tree;
pub mod words;

pub use em::{
    compute_routing_bits, line_surprisal_bits, refine_clusters_em, train_ppm_codec,
    EmRefinementMode, EmSplitResult, PpmEmConfig,
};
#[cfg(feature = "std")]
pub use embed::write_bpb_embeddings_streaming;
pub use embed::{
    compute_bpb_embeddings, encode_csv_header, encode_ltemb_header, encode_npy_header,
    EmbeddingFormat, EmbeddingMatrix, LTEMB_HEADER_LEN, LTEMB_MAGIC, LTEMB_VERSION,
};
pub use format::{
    serialize_tree_json, LineTreeMap, INLINE_ASSIGNMENT_LIMIT, LTMAP_FLAG_HAS_BPB,
    LTMAP_FLAG_U64_IDS, LTMAP_HEADER_LEN, LTMAP_MAGIC, LTMAP_VERSION,
};
#[cfg(feature = "std")]
pub use index::io::{
    build_index_file, build_multi_index_file, fingerprint_file, load_index_file, IndexedFileReader,
    MultiFileIndexedReader,
};
pub use index::{
    compute_fingerprint_bytes, compute_fingerprint_parts, compute_multi_fingerprint,
    strip_line_ending, LineIndex, LineIndexHeader, SourceFileEntry, LTIDX_FLAG_HAS_CRLF,
    LTIDX_FLAG_U32_OFFSETS, LTIDX_HEADER_LEN, LTIDX_MAGIC, LTIDX_VERSION,
};
pub use seed::{
    bernoulli_entropy, seed_cluster_lines, BitSig, Rng64, SeedClusterResult, SeedConfig,
};
pub use tree::{
    build_line_tree, build_line_tree_interruptible, normalize_digits_in_place,
    DigitNormalizedLineSource, ExpansionOrder, LineBytesStats, LineSource, LineTree,
    LineTreeConfig, LineTreeNode, SeedStrategy, SliceLineSource, SplitCriterion, SplitTelemetry,
    WordStat,
};
#[cfg(feature = "std")]
pub use tree::{FileLineSource, MultiFileLineSource};
pub use words::WordExtractor;
