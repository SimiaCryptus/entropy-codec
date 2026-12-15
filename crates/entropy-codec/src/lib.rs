#![cfg_attr(not(feature = "std"), no_std)]

//! # entropy-codec
//!
//! Compressive mapping between prefix-free codes powered by $n$-gram Markov models.
//!
//! - **`#![no_std]` compatible** (`core` + `alloc`; enable the `std` feature for `std::io` adapters).
//! - **Length-declared default framing** for library callers (zero `EOS` overhead), plus optional
//!   **EOS-delimited framing** for self-delimiting streams and variable-length sort-preserving keys.
//! - **Canonical Huffman** (length-limited via Package-Merge) and **sort-preserving alphabetic**
//!   codes (**Garsia-Wachs** optimal alphabetic trees and **Gilbert-Moore**).
//! - Generalized over **bytes**, **UTF-8**, **LLM token streams** (including a built-in `no_std`
//!   byte-level BPE tokenizer), and arbitrary user-defined **prefix-free codes**.

extern crate alloc;

pub mod adaptive;
pub mod alphabet;
pub mod analysis;
pub mod archive;
pub mod arith;
pub mod bits;
pub mod code;
pub mod codec;
pub mod context_mixer;
pub mod em_train;
pub mod error;
pub mod format;
pub mod histogram;
pub mod interleaved;
pub mod line_tree;
pub mod lz77;
pub mod mixture;
pub mod model;
pub mod multi_analysis;
pub mod multiscale_em;
pub mod neural;
pub mod optimizer;
pub mod restrictions;
pub mod wire;

pub use adaptive::{AdaptiveArithmeticCodec, AdaptiveConfig};
pub use alphabet::{
    is_delim_byte, is_prefix_free_word, is_word_byte, segment_words, AlphabetKind,
    ByteBpeTokenizer, ByteCode, FixedWidthCode, PrefixCode, StaticPrefixCode, Tokenizer, Utf8Code,
    VarIntCode, WordDictionary, WordSlices, MAX_WORD_LEN, OOV_WORD_SYM,
};
pub use analysis::{
    analyze_bytes, analyze_symbols, evaluate_codec_bytes, evaluate_codec_symbols,
    evaluate_codec_words, kl_divergence_bytes, trace_surprisal, trace_word_surprisal, CodecMetrics,
    CorpusStats, SurprisalEntry, SurprisalTrace, WordSurprisalEntry, WordSurprisalTrace,
};
pub use archive::{
    decode_index_block, decode_varint, default_filename_lz77, encode_archive_header,
    encode_archive_header_with_version, encode_archive_record, encode_archive_record_header,
    encode_index_names_payload, encode_varint, index_block_max_payload, list_archive_entries,
    list_archive_index_v2, pack_archive_entries, pack_archive_entries_v1,
    pack_archive_entries_v2_with_codec, pack_index_block_bytes, parse_archive_header,
    read_record_meta, train_filename_codec, train_filename_codec_with_lz77, ArchiveHeader,
    ArchiveRecordMeta, IndexBlockEntry, LocatedIndexBlock, ParsedIndexBlock, ECAR_FLAG_EXECUTABLE,
    ECAR_HEADER_PREFIX_LEN, ECAR_INDEX_BLOCK_HEADER_LEN, ECAR_INDEX_BLOCK_SIZE, ECAR_MAGIC,
    ECAR_VERSION, ECAR_VERSION_V1, ECAR_VERSION_V2,
};
#[cfg(feature = "std")]
pub use archive::{EcarV2StreamWriter, EcarV2WriteStats};
pub use arith::{quantize_weights, DEFAULT_CDF_BITS, MAX_CDF_BITS, MIN_CDF_BITS};
pub use bits::{BitReader, BitWriter, SliceBitWriter};
pub use code::{CodeLeaf, CodeStrategy, Codebook, Codeword, DEFAULT_FUZZY_SEED};
pub use codec::{CodecConfig, CompiledCodec, Framing, GeneratedOutput, Transcoder};
pub use context_mixer::{ContextMixerCodec, ContextMixerConfig};
pub use em_train::{
    train_successor_codecs_bytes, train_successor_codecs_symbols, EmIterationReport, EmMode,
    EmTrainConfig, EmTrainResult,
};
pub use error::CodecError;
pub use histogram::{BitLengthHistogram, HistogramFormat};
pub use interleaved::{
    length_prefix_bits, truncated_binary_bits, InterleaveContextPolicy, InterleaveRoutingMode,
    InterleavedCodec, InterleavedConfig, InterleavedSegment, InterleavedTrace, MuxSelectorCoding,
    MuxTransitionTable, DEFAULT_LENGTH_GOLOMB_K, ECIC_MAGIC, ECIC_VERSION, ECIC_VERSION_V2,
    ECIC_VERSION_V3, MAX_LENGTH_GOLOMB_K,
};
pub use lz77::{
    mine_preset_dictionary, Lz77Config, DEFAULT_LZ77_MAX_CHAIN, DEFAULT_LZ77_MAX_MATCH,
    DEFAULT_LZ77_MIN_MATCH, DEFAULT_LZ77_WINDOW_SIZE, MAX_LZ77_MATCH_LIMIT,
    MAX_LZ77_PRESET_DICT_LEN, MAX_LZ77_WINDOW_SIZE, MIN_LZ77_WINDOW_SIZE,
};
pub use mixture::{
    MixtureCoder, ThermoMixConfig, ThermoMixTrace, ThermoMixedCodec, DEFAULT_DECAY,
    DEFAULT_TEMPERATURE, ECMC_MAGIC, ECMC_VERSION,
};
pub use model::{MarkovConfig, MarkovModel, MarkovTrainer, SmoothingStrategy};
pub use multi_analysis::{
    alphabets_are_compatible, group_compatible_codecs, run_pca_on_costs, CodecBankStats, CodecStat,
    CostTable, PcaConfig, PcaPreprocess, PcaSummary, StreamingCostAccumulator, SymbolDbFormat,
    ECDB_MAGIC, ECDB_VERSION,
};
pub use multiscale_em::{
    train_multiscale_codecs_bytes, BasisAssignment, LanguagePhaseConfig, MultiscaleEmConfig,
    MultiscaleEmResult, MultiscalePhaseReport, MultiscaleTier, MuxPhaseConfig, NeuralPhaseConfig,
    TopicAttributionMode, TopicalPhaseConfig,
};
pub use neural::{NeuralActivation, NeuralConfig, NeuralModel};
pub use optimizer::{InterleavedOptimizer, OptimizationResult, OptimizedScheme, OptimizerConfig};
pub use restrictions::{
    BoundaryFidelity, CodecFamily, CodecRestrictions, InputCoder, Lz77Policy, SpeedProfile,
};
pub use wire::{
    decode_hex, decode_sorted_base64, encode_hex, encode_sorted_base64, OutputFormat,
    SORTED_BASE64_ALPHABET,
};

#[cfg(feature = "std")]
pub mod io {
    //! Convenience `std::io` helpers when the `std` feature is enabled.
    use crate::codec::CompiledCodec;
    use crate::error::CodecError;
    use std::io::{Read, Write};

    /// Encodes all bytes from `reader` into `writer` using EOS-delimited framing.
    pub fn encode_stream_eos<R: Read, W: Write>(
        codec: &CompiledCodec,
        reader: &mut R,
        writer: &mut W,
    ) -> Result<usize, std::io::Error> {
        let mut input = Vec::new();
        reader.read_to_end(&mut input)?;
        let encoded = codec
            .encode_bytes_eos(&input)
            .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;
        writer.write_all(&encoded)?;
        Ok(encoded.len())
    }

    /// Decodes an EOS-delimited stream from `reader` into `writer`.
    pub fn decode_stream_eos<R: Read, W: Write>(
        codec: &CompiledCodec,
        reader: &mut R,
        writer: &mut W,
    ) -> Result<usize, std::io::Error> {
        let mut input = Vec::new();
        reader.read_to_end(&mut input)?;
        let decoded = codec
            .decode_bytes_eos(&input)
            .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;
        writer.write_all(&decoded)?;
        Ok(decoded.len())
    }

    /// Saves a compiled `.ecdc` codec to any `std::io::Write`.
    pub fn save_codec<W: Write>(codec: &CompiledCodec, writer: &mut W) -> std::io::Result<()> {
        let bytes = codec.to_bytes();
        writer.write_all(&bytes)
    }

    /// Loads a compiled `.ecdc` codec from any `std::io::Read`.
    pub fn load_codec<R: Read>(reader: &mut R) -> Result<CompiledCodec, CodecError> {
        let mut buf = Vec::new();
        reader
            .read_to_end(&mut buf)
            .map_err(|_| CodecError::InvalidFormat("I/O error while reading .ecdc"))?;
        CompiledCodec::from_bytes(&buf)
    }
}
