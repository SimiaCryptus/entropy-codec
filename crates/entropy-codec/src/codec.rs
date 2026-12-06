use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;
use crate::alphabet::{
    bits_needed, decode_raw_word_bits, encode_raw_word_bits, raw_word_bit_len, AlphabetKind,
    PrefixCode, WordDictionary, WordSlices,
};
use crate::arith::{
    build_arithmetic_state, choose_cdf_bits, decode_symbol_bit_arith, decode_symbol_range,
    decode_word_bit_arith, decode_word_range, encode_symbol_bit_arith, encode_symbol_range,
    encode_word_bit_arith, encode_word_range, quantize_weights, ArithmeticState, BitArithDecoder,
    BitArithEncoder, RangeDecoder, RangeEncoder, SliceByteSink, DEFAULT_CDF_BITS,
};
use crate::bits::{BitReader, BitWriter, SliceBitWriter};
use crate::code::{mix_fuzzy_seed, CodeLeaf, CodeStrategy, Codebook, Codeword, DEFAULT_FUZZY_SEED};
use crate::error::CodecError;
use crate::histogram::BitLengthHistogram;
use crate::model::MarkovModel;
use crate::neural::{
    decode_symbol_neural, decode_word_neural, encode_eos_neural, encode_symbol_neural,
    encode_word_neural, surprisal_symbol_neural, surprisal_word_neural, train_neural_model,
    NeuralConfig, NeuralModel,
};

/// Framing strategy for encoded bitstreams.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Framing {
    /// Caller declares/stores the symbol count (default for library API; zero EOS overhead).
    LengthDeclared,
    /// Codec reserves an `EOS` sentinel codeword (default for `ecdc` CLI; self-delimiting).
    EosDelimited,
}

impl Default for Framing {
    fn default() -> Self {
        Framing::LengthDeclared
    }
}

/// Configuration for compiling a `MarkovModel` into a `CompiledCodec`.
#[derive(Debug, Clone)]
pub struct CodecConfig {
    pub strategy: CodeStrategy,
    pub framing: Framing,
    /// Maximum prefix codeword length (`8..=24`, default `15`; used by prefix-free strategies).
    pub max_code_len: u8,
    /// Root decode lookup table width in bits (`4..=12`, default `8`; used by prefix-free strategies).
    pub decode_table_bits: u8,
    /// Quantized CDF precision in bits (`10..=15`, default `14`; used by `Arithmetic` and `Range`).
    pub cdf_bits: u8,
    /// PRNG seed for `CodeStrategy::FuzzyHuffman` (randomizes 0/1 branch polarity at each node).
    pub fuzzy_seed: u64,
}

impl Default for CodecConfig {
    fn default() -> Self {
        Self {
            strategy: CodeStrategy::CanonicalHuffman,
            framing: Framing::LengthDeclared,
            max_code_len: 15,
            decode_table_bits: 8,
            cdf_bits: DEFAULT_CDF_BITS,
            fuzzy_seed: DEFAULT_FUZZY_SEED,
        }
    }
}

impl CodecConfig {
    pub fn huffman() -> Self {
        Self::default()
    }

    pub fn fuzzy_huffman() -> Self {
        Self {
            strategy: CodeStrategy::FuzzyHuffman,
            ..Self::default()
        }
    }

    pub fn sort_preserving() -> Self {
        Self {
            strategy: CodeStrategy::GarsiaWachs,
            ..Self::default()
        }
    }

    pub fn arithmetic() -> Self {
        Self {
            strategy: CodeStrategy::Arithmetic,
            ..Self::default()
        }
    }

    pub fn range() -> Self {
        Self {
            strategy: CodeStrategy::Range,
            ..Self::default()
        }
    }

    pub fn with_framing(mut self, framing: Framing) -> Self {
        self.framing = framing;
        self
    }

    pub fn with_strategy(mut self, strategy: CodeStrategy) -> Self {
        self.strategy = strategy;
        self
    }

    pub fn with_max_code_len(mut self, max_code_len: u8) -> Self {
        self.max_code_len = max_code_len;
        self
    }

    pub fn with_cdf_bits(mut self, cdf_bits: u8) -> Self {
        self.cdf_bits = cdf_bits;
        self
    }

    pub fn with_fuzzy_seed(mut self, fuzzy_seed: u64) -> Self {
        self.fuzzy_seed = fuzzy_seed;
        self
    }
}

/// Dense encode table entry (cache-friendly 8-byte layout).
#[derive(Debug, Clone, Copy, Default)]
pub struct EncodeEntry {
    pub bits: u32,
    pub next_state: u32,
    pub len: u8,
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct IntervalEntry {
    pub start: u32,
    pub end: u32,
    pub cw: Codeword,
    pub offset_bits: u8,
}

#[derive(Debug, Clone, Copy)]
pub(crate) enum DecodeAction {
    Symbol { sym: u32, next_state: u32 },
    Eos,
    Escape,
    Interval { start: u32, offset_bits: u8 },
    Subtable { offset: u32, bits: u8 },
    Invalid,
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct DecodeEntry {
    pub len: u8,
    pub action: DecodeAction,
}

impl Default for DecodeEntry {
    fn default() -> Self {
        Self {
            len: 0,
            action: DecodeAction::Invalid,
        }
    }
}

/// Compiled runtime state for one Markov context.
#[derive(Debug, Clone)]
pub(crate) struct CompiledState {
    pub codebook: Codebook,
    /// Present for `AlphabetKind::Bytes` (256 entries, direct O(1) indexing).
    pub dense_encode: Option<Vec<EncodeEntry>>,
    /// Present for sparse alphabets (`Utf8`, `Tokens`), sorted by symbol ID.
    pub sparse_encode: Vec<(u32, EncodeEntry)>,
    pub eos: Option<Codeword>,
    pub escape: Option<Codeword>,
    pub intervals: Vec<IntervalEntry>,
    /// Sorted `(sym, next_state)` for non-zero state transitions.
    pub transitions: Vec<(u32, u32)>,
    pub root_bits: u8,
    pub decode_root: Vec<DecodeEntry>,
    pub decode_sub: Vec<DecodeEntry>,
}

impl CompiledState {
    #[inline]
    pub(crate) fn next_state_for(&self, sym: u32, single_sym_states: &[(u32, u32)]) -> u32 {
        if let Ok(idx) = self.transitions.binary_search_by_key(&sym, |&(s, _)| s) {
            return self.transitions[idx].1;
        }
        if let Ok(idx) = single_sym_states.binary_search_by_key(&sym, |&(s, _)| s) {
            return single_sym_states[idx].1;
        }
        0
    }
}

/// Internal compiled state backend (prefix-free tables, quantized arithmetic CDFs, or neural LM).
#[derive(Debug, Clone)]
pub(crate) enum CodecBackend {
    Prefix(Vec<CompiledState>),
    Arithmetic(Vec<ArithmeticState>),
    Neural(NeuralModel),
}

/// High-performance, bi-directional compiled Markov entropy codec.
#[derive(Debug, Clone)]
pub struct CompiledCodec {
    pub(crate) alphabet: AlphabetKind,
    pub(crate) order: usize,
    pub(crate) strategy: CodeStrategy,
    pub(crate) framing: Framing,
    pub(crate) max_code_len: u8,
    pub(crate) root_bits: u8,
    pub(crate) cdf_bits: u8,
    pub(crate) fuzzy_seed: u64,
    /// Sorted `(sym, state_id)` for 1-symbol contexts `[sym]`, used for fallback transitions.
    pub(crate) single_sym_states: Vec<(u32, u32)>,
    /// Embedded frequent-word dictionary when `alphabet` is `AlphabetKind::Words`.
    pub(crate) word_dict: Option<WordDictionary>,
    pub(crate) backend: CodecBackend,
}

impl CompiledCodec {
    /// Trains a small neural network entropy codec directly on raw bytes.
    pub fn train_neural_bytes(
        corpus: &[u8],
        config: NeuralConfig,
        framing: Framing,
    ) -> Result<Self, CodecError> {
        let syms: Vec<u32> = corpus.iter().map(|&b| b as u32).collect();
        Self::train_neural_symbols(AlphabetKind::Bytes, &syms, config, framing)
    }

    /// Trains a small neural network entropy codec directly on a UTF-8 string.
    pub fn train_neural_str(
        corpus: &str,
        config: NeuralConfig,
        framing: Framing,
    ) -> Result<Self, CodecError> {
        let syms: Vec<u32> = corpus.chars().map(|c| c as u32).collect();
        Self::train_neural_symbols(AlphabetKind::Utf8, &syms, config, framing)
    }

    /// Trains a small neural network entropy codec directly on a symbol sequence.
    pub fn train_neural_symbols(
        alphabet: AlphabetKind,
        symbols: &[u32],
        config: NeuralConfig,
        framing: Framing,
    ) -> Result<Self, CodecError> {
        let include_eos = framing == Framing::EosDelimited;
        let model = train_neural_model(alphabet, include_eos, symbols, &config)?;
        Ok(Self::from_neural_model(alphabet, framing, None, model))
    }

    /// Trains a small neural network entropy codec on a byte stream segmented into prefix-free words.
    pub fn train_neural_words(
        corpus: &[u8],
        dict: WordDictionary,
        config: NeuralConfig,
        framing: Framing,
    ) -> Result<Self, CodecError> {
        let alphabet = AlphabetKind::Words {
            vocab_size: dict.vocab_size(),
        };
        let include_eos = framing == Framing::EosDelimited;
        let syms: Vec<u32> = WordSlices::new(corpus)
            .map(|w| dict.lookup(w).unwrap_or(crate::alphabet::OOV_WORD_SYM))
            .collect();
        // Map OOV_WORD_SYM to Escape during training by passing symbols through a model
        let leaves = crate::neural::build_neural_leaves(alphabet, include_eos, &[]);
        let _ = leaves;
        // Translate OOV_WORD_SYM -> dict.vocab_size() (lookup_symbol maps unknown sym to Escape)
        let model = train_neural_model(alphabet, include_eos, &syms, &config)?;
        Ok(Self::from_neural_model(alphabet, framing, Some(dict), model))
    }

    pub(crate) fn from_neural_model(
        alphabet: AlphabetKind,
        framing: Framing,
        word_dict: Option<WordDictionary>,
        model: NeuralModel,
    ) -> Self {
        let order = model.config.context_len;
        let cdf_bits = model.cdf_bits;
        Self {
            alphabet,
            order,
            strategy: CodeStrategy::Neural,
            framing,
            max_code_len: 0,
            root_bits: 0,
            cdf_bits,
            fuzzy_seed: 0,
            single_sym_states: Vec::new(),
            word_dict,
            backend: CodecBackend::Neural(model),
        }
    }

    /// Returns a reference to the trained `NeuralModel` if this codec uses `CodeStrategy::Neural`.
    #[inline]
    pub fn neural_model(&self) -> Option<&NeuralModel> {
        match &self.backend {
            CodecBackend::Neural(m) => Some(m),
            _ => None,
        }
    }

    /// Compiles a trained word-alphabet `MarkovModel` together with its `WordDictionary`
    /// into a self-contained `CompiledCodec`.
    pub fn compile_words(
        model: &MarkovModel,
        dict: WordDictionary,
        config: CodecConfig,
    ) -> Result<Self, CodecError> {
        match model.config.alphabet {
            AlphabetKind::Words { vocab_size } if vocab_size == dict.vocab_size() => {}
            _ => {
                return Err(CodecError::InvalidConfig(
                    "compile_words requires AlphabetKind::Words matching dict.vocab_size()",
                ));
            }
        }
        let mut codec = Self::compile(model, config)?;
        codec.word_dict = Some(dict);
        Ok(codec)
    }

    /// Compiles a trained `MarkovModel` into a table-driven `CompiledCodec`.
    pub fn compile(model: &MarkovModel, config: CodecConfig) -> Result<Self, CodecError> {
        if model.states.is_empty() {
            return Err(CodecError::EmptyModel);
        }
        if !config.strategy.is_arithmetic()
            && (config.decode_table_bits < 4 || config.decode_table_bits > 12)
        {
            return Err(CodecError::InvalidConfig(
                "decode_table_bits must be in 4..=12",
            ));
        }
        let include_eos = config.framing == Framing::EosDelimited;
        let max_sym = model.config.alphabet.max_symbol();
        let is_dense_bytes = model.config.alphabet == AlphabetKind::Bytes;
        let is_words = matches!(model.config.alphabet, AlphabetKind::Words { .. });

        let mut single_sym_states: Vec<(u32, u32)> = Vec::new();
        for (id, st) in model.states.iter().enumerate() {
            if st.context.len() == 1 {
                single_sym_states.push((st.context[0], id as u32));
            }
        }
        single_sym_states.sort_unstable();

        if config.strategy.is_arithmetic() {
            let mut max_leaves = 0usize;
            let mut raw_states: Vec<(Vec<(CodeLeaf, u64)>, Vec<(u32, u32)>)> =
                Vec::with_capacity(model.states.len());

            for (state_idx, st) in model.states.iter().enumerate() {
                let (eos_w, sym_weights, unseen_w) = model.state_weights(state_idx, include_eos);
                let mut leaves: Vec<(CodeLeaf, u64)> = Vec::new();

                if include_eos {
                    leaves.push((CodeLeaf::Eos, eos_w.max(1)));
                }

                if is_dense_bytes {
                    for (sym, w) in sym_weights {
                        leaves.push((CodeLeaf::Symbol(sym), w.max(1)));
                    }
                } else if is_words {
                    for (sym, w) in sym_weights {
                        leaves.push((CodeLeaf::Symbol(sym), w.max(1)));
                    }
                    leaves.push((CodeLeaf::Escape, unseen_w.max(1)));
                } else {
                    // Always emit ascending symbols + intervals so both Arithmetic and Range are sort-preserving!
                    let mut cursor: u64 = 0;
                    let max_sym_u64 = max_sym as u64;
                    let num_gaps = sym_weights.len() as u64 + 1;
                    let per_gap_w = (unseen_w / num_gaps).max(1);

                    for (sym, w) in sym_weights {
                        let s64 = sym as u64;
                        if cursor < s64 {
                            leaves.push((
                                CodeLeaf::Interval {
                                    start: cursor as u32,
                                    end: (s64 - 1) as u32,
                                },
                                per_gap_w,
                            ));
                        }
                        leaves.push((CodeLeaf::Symbol(sym), w.max(1)));
                        cursor = s64 + 1;
                    }
                    if cursor <= max_sym_u64 {
                        leaves.push((
                            CodeLeaf::Interval {
                                start: cursor as u32,
                                end: max_sym,
                            },
                            per_gap_w,
                        ));
                    }
                }

                if leaves.len() > max_leaves {
                    max_leaves = leaves.len();
                }
                let transitions: Vec<(u32, u32)> =
                    st.transitions.iter().map(|(&s, &t)| (s, t)).collect();
                raw_states.push((leaves, transitions));
            }

            let cdf_bits = choose_cdf_bits(max_leaves, config.cdf_bits)?;
            let mut arith_states = Vec::with_capacity(raw_states.len());
            for (weighted_leaves, transitions) in raw_states {
                let leaves: Vec<CodeLeaf> = weighted_leaves.iter().map(|&(l, _)| l).collect();
                let weights: Vec<u64> = weighted_leaves.iter().map(|&(_, w)| w).collect();
                let freqs = quantize_weights(&weights, cdf_bits)?;
                arith_states.push(build_arithmetic_state(
                    leaves,
                    freqs,
                    cdf_bits,
                    transitions,
                    &single_sym_states,
                    model.config.alphabet,
                )?);
            }

            return Ok(Self {
                alphabet: model.config.alphabet,
                order: model.config.order,
                strategy: config.strategy,
                framing: config.framing,
                max_code_len: config.max_code_len,
                root_bits: config.decode_table_bits,
                cdf_bits,
                fuzzy_seed: 0,
                single_sym_states,
                word_dict: None,
                backend: CodecBackend::Arithmetic(arith_states),
            });
        }

        let mut compiled_states = Vec::with_capacity(model.states.len());
        for (state_idx, st) in model.states.iter().enumerate() {
            let (eos_w, sym_weights, unseen_w) = model.state_weights(state_idx, include_eos);
            let mut leaves: Vec<(CodeLeaf, u64)> = Vec::new();

            if include_eos {
                leaves.push((CodeLeaf::Eos, eos_w.max(1)));
            }

            if is_dense_bytes {
                for (sym, w) in sym_weights {
                    leaves.push((CodeLeaf::Symbol(sym), w.max(1)));
                }
            } else if !is_words && config.strategy.is_sort_preserving() {
                // Interleave frequent symbols and unseen contiguous intervals in exact ascending order!
                let mut cursor: u64 = 0;
                let max_sym_u64 = max_sym as u64;
                let num_gaps = sym_weights.len() as u64 + 1;
                let per_gap_w = (unseen_w / num_gaps).max(1);

                for (sym, w) in sym_weights {
                    let s64 = sym as u64;
                    if cursor < s64 {
                        leaves.push((
                            CodeLeaf::Interval {
                                start: cursor as u32,
                                end: (s64 - 1) as u32,
                            },
                            per_gap_w,
                        ));
                    }
                    leaves.push((CodeLeaf::Symbol(sym), w.max(1)));
                    cursor = s64 + 1;
                }
                if cursor <= max_sym_u64 {
                    leaves.push((
                        CodeLeaf::Interval {
                            start: cursor as u32,
                            end: max_sym,
                        },
                        per_gap_w,
                    ));
                }
            } else {
                for (sym, w) in sym_weights {
                    leaves.push((CodeLeaf::Symbol(sym), w.max(1)));
                }
                leaves.push((CodeLeaf::Escape, unseen_w.max(1)));
            }

            let state_seed = mix_fuzzy_seed(config.fuzzy_seed, state_idx as u64);
            let codebook =
                Codebook::build_with_seed(&leaves, config.strategy, config.max_code_len, state_seed)?;
            let transitions: Vec<(u32, u32)> =
                st.transitions.iter().map(|(&s, &t)| (s, t)).collect();

            let compiled = build_compiled_state(
                codebook,
                transitions,
                &single_sym_states,
                model.config.alphabet,
                config.decode_table_bits,
            )?;
            compiled_states.push(compiled);
        }

        Ok(Self {
            alphabet: model.config.alphabet,
            order: model.config.order,
            strategy: config.strategy,
            framing: config.framing,
            max_code_len: config.max_code_len,
            root_bits: config.decode_table_bits,
            cdf_bits: DEFAULT_CDF_BITS,
            fuzzy_seed: config.fuzzy_seed,
            single_sym_states,
            word_dict: None,
            backend: CodecBackend::Prefix(compiled_states),
        })
    }

    /// Reconstructs a prefix-free `CompiledCodec` from pre-built per-state codebooks and transitions.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn from_parts(
        alphabet: AlphabetKind,
        order: usize,
        strategy: CodeStrategy,
        framing: Framing,
        max_code_len: u8,
        root_bits: u8,
        fuzzy_seed: u64,
        single_sym_states: Vec<(u32, u32)>,
        word_dict: Option<WordDictionary>,
        state_parts: Vec<(Codebook, Vec<(u32, u32)>)>,
    ) -> Result<Self, CodecError> {
        let mut states = Vec::with_capacity(state_parts.len());
        for (codebook, transitions) in state_parts {
            states.push(build_compiled_state(
                codebook,
                transitions,
                &single_sym_states,
                alphabet,
                root_bits,
            )?);
        }
        Ok(Self {
            alphabet,
            order,
            strategy,
            framing,
            max_code_len,
            root_bits,
            cdf_bits: DEFAULT_CDF_BITS,
            fuzzy_seed,
            single_sym_states,
            word_dict,
            backend: CodecBackend::Prefix(states),
        })
    }

    /// Reconstructs an arithmetic/range `CompiledCodec` from quantized per-state CDFs and transitions.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn from_arithmetic_parts(
        alphabet: AlphabetKind,
        order: usize,
        strategy: CodeStrategy,
        framing: Framing,
        max_code_len: u8,
        root_bits: u8,
        cdf_bits: u8,
        single_sym_states: Vec<(u32, u32)>,
        word_dict: Option<WordDictionary>,
        state_parts: Vec<(Vec<CodeLeaf>, Vec<u16>, Vec<(u32, u32)>)>,
    ) -> Result<Self, CodecError> {
        let mut states = Vec::with_capacity(state_parts.len());
        for (leaves, freqs, transitions) in state_parts {
            states.push(build_arithmetic_state(
                leaves,
                freqs,
                cdf_bits,
                transitions,
                &single_sym_states,
                alphabet,
            )?);
        }
        Ok(Self {
            alphabet,
            order,
            strategy,
            framing,
            max_code_len,
            root_bits,
            cdf_bits,
            fuzzy_seed: 0,
            single_sym_states,
            word_dict,
            backend: CodecBackend::Arithmetic(states),
        })
    }

    #[inline]
    pub fn alphabet(&self) -> AlphabetKind {
        self.alphabet
    }

    #[inline]
    pub fn order(&self) -> usize {
        self.order
    }

    #[inline]
    pub fn strategy(&self) -> CodeStrategy {
        self.strategy
    }

    #[inline]
    pub fn framing(&self) -> Framing {
        self.framing
    }

    #[inline]
    pub fn num_states(&self) -> usize {
        match &self.backend {
            CodecBackend::Prefix(states) => states.len(),
            CodecBackend::Arithmetic(states) => states.len(),
            CodecBackend::Neural(model) => model.config.num_layers + model.config.attention_layers,
        }
    }

    #[inline]
    pub fn max_code_len(&self) -> u8 {
        self.max_code_len
    }

    #[inline]
    pub fn cdf_bits(&self) -> u8 {
        self.cdf_bits
    }

    #[inline]
    pub fn fuzzy_seed(&self) -> u64 {
        self.fuzzy_seed
    }

    /// Returns the embedded frequent-word dictionary if this codec uses `AlphabetKind::Words`.
    #[inline]
    pub fn word_dict(&self) -> Option<&WordDictionary> {
        self.word_dict.as_ref()
    }

    /// Returns `true` if this codec preserves exact lexicographical sort order over its domain.
    ///
    /// Note: `AlphabetKind::Words` uses `CodeLeaf::Escape` for out-of-vocabulary words rather than
    /// interleaved lexicographical intervals, so it is not globally sort-preserving.
    #[inline]
    pub fn is_sort_preserving(&self) -> bool {
        self.strategy.is_sort_preserving() && !matches!(self.alphabet, AlphabetKind::Words { .. })
    }

    /// Estimates the in-memory footprint (bytes) of the compiled runtime tables.
    pub fn memory_footprint_bytes(&self) -> usize {
        let mut total = core::mem::size_of::<Self>();
        total += self.single_sym_states.len() * core::mem::size_of::<(u32, u32)>();
        if let Some(ref dict) = self.word_dict {
            total += dict.memory_footprint_bytes();
        }
        match &self.backend {
            CodecBackend::Prefix(states) => {
                for st in states {
                    total += core::mem::size_of::<CompiledState>();
                    if let Some(ref d) = st.dense_encode {
                        total += d.len() * core::mem::size_of::<EncodeEntry>();
                    }
                    total += st.sparse_encode.len() * core::mem::size_of::<(u32, EncodeEntry)>();
                    total += st.intervals.len() * core::mem::size_of::<IntervalEntry>();
                    total += st.transitions.len() * core::mem::size_of::<(u32, u32)>();
                    total += (st.decode_root.len() + st.decode_sub.len())
                        * core::mem::size_of::<DecodeEntry>();
                }
            }
            CodecBackend::Arithmetic(states) => {
                for st in states {
                    total += st.memory_footprint_bytes();
                }
            }
            CodecBackend::Neural(model) => {
                total += model.memory_footprint_bytes();
            }
        }
        total
    }

    #[inline]
    fn raw_symbol_bits(&self, sym: u32) -> Result<u8, CodecError> {
        match self.alphabet {
            AlphabetKind::Bytes => Ok(8),
            AlphabetKind::Utf8 => {
                let ch = char::from_u32(sym).ok_or(CodecError::InvalidUtf8)?;
                Ok((ch.len_utf8() * 8) as u8)
            }
            AlphabetKind::Tokens { vocab_size } | AlphabetKind::Words { vocab_size } => {
                if sym >= vocab_size {
                    return Err(CodecError::InvalidSymbol(sym));
                }
                Ok(bits_needed(vocab_size as u64))
            }
        }
    }

    /// Returns the exact bit cost (integer for prefix-free, fractional `-log2(P)` for arithmetic/range)
    /// to encode a prefix-free word slice `word` in `state`, along with `(next_state, dict_id_if_in_vocab)`.
    pub fn word_surprisal(
        &self,
        state: u32,
        word: &[u8],
    ) -> Result<(f64, u32, Option<u32>), CodecError> {
        let dict = self
            .word_dict
            .as_ref()
            .ok_or(CodecError::InvalidConfig("codec does not have a word dictionary"))?;
        match &self.backend {
            CodecBackend::Prefix(states) => {
                let st = &states[state as usize];
                let dict_id = dict.lookup(word);
                if let Some(sym) = dict_id {
                    if let Ok(idx) = st.sparse_encode.binary_search_by_key(&sym, |&(s, _)| s) {
                        let e = st.sparse_encode[idx].1;
                        return Ok((e.len as f64, e.next_state, Some(sym)));
                    }
                }
                let esc = st.escape.ok_or(CodecError::InvalidCodeword)?;
                let raw_bits = raw_word_bit_len(word);
                let next = dict_id
                    .map(|id| st.next_state_for(id, &self.single_sym_states))
                    .unwrap_or(0);
                Ok(((esc.len as usize + raw_bits) as f64, next, dict_id))
            }
            CodecBackend::Arithmetic(states) => {
                states[state as usize].word_surprisal(word, dict, &self.single_sym_states)
            }
            CodecBackend::Neural(model) => {
                let mut ctx = vec![model.bos_id(); model.config.context_len];
                let mut ws = model.new_workspace();
                let (bits, dict_id) =
                    surprisal_word_neural(model, dict, &mut ctx, &mut ws, word)?;
                Ok((bits, 0, dict_id))
            }
        }
    }

    #[inline]
    fn encode_one_word_prefix(
        &self,
        states: &[CompiledState],
        dict: &WordDictionary,
        state: &mut u32,
        word: &[u8],
        writer: &mut BitWriter,
    ) -> Result<usize, CodecError> {
        let st = &states[*state as usize];
        let dict_id = dict.lookup(word);
        if let Some(sym) = dict_id {
            if let Ok(idx) = st.sparse_encode.binary_search_by_key(&sym, |&(s, _)| s) {
                let e = st.sparse_encode[idx].1;
                writer.write_bits(e.bits, e.len);
                *state = e.next_state;
                return Ok(e.len as usize);
            }
        }
        let esc = st.escape.ok_or(CodecError::InvalidCodeword)?;
        writer.write_bits(esc.bits, esc.len);
        let raw_bits = encode_raw_word_bits(word, writer)?;
        *state = dict_id
            .map(|id| st.next_state_for(id, &self.single_sym_states))
            .unwrap_or(0);
        Ok(esc.len as usize + raw_bits)
    }

    #[inline]
    fn decode_one_word_prefix(
        &self,
        states: &[CompiledState],
        dict: &WordDictionary,
        state: &mut u32,
        reader: &mut BitReader<'_>,
    ) -> Result<Option<Vec<u8>>, CodecError> {
        let st = &states[*state as usize];
        let mut entry = st.decode_root[reader.peek_bits(st.root_bits) as usize];
        loop {
            match entry.action {
                DecodeAction::Subtable { offset, bits } => {
                    reader.consume_bits(entry.len)?;
                    let sub_idx = offset as usize + reader.peek_bits(bits) as usize;
                    entry = st.decode_sub[sub_idx];
                }
                DecodeAction::Symbol { sym, next_state } => {
                    reader.consume_bits(entry.len)?;
                    let word = dict
                        .word_bytes(sym)
                        .ok_or(CodecError::InvalidSymbol(sym))?
                        .to_vec();
                    *state = next_state;
                    return Ok(Some(word));
                }
                DecodeAction::Eos => {
                    reader.consume_bits(entry.len)?;
                    return Ok(None);
                }
                DecodeAction::Escape => {
                    reader.consume_bits(entry.len)?;
                    let word = decode_raw_word_bits(reader)?;
                    *state = dict
                        .lookup(&word)
                        .map(|id| st.next_state_for(id, &self.single_sym_states))
                        .unwrap_or(0);
                    return Ok(Some(word));
                }
                DecodeAction::Interval { .. } | DecodeAction::Invalid => {
                    return Err(CodecError::InvalidCodeword);
                }
            }
        }
    }

    fn encode_words_impl(
        &self,
        input: &[u8],
        with_eos: bool,
        mut hist: Option<&mut BitLengthHistogram>,
    ) -> Result<(Vec<u8>, usize), CodecError> {
        if with_eos && self.framing != Framing::EosDelimited {
            return Err(CodecError::FramingMismatch);
        }
        let dict = self
            .word_dict
            .as_ref()
            .ok_or(CodecError::InvalidConfig("codec does not have a word dictionary"))?;
        let mut state = 0u32;
        let mut word_count = 0usize;

        let encoded = match &self.backend {
            CodecBackend::Prefix(states) => {
                let mut writer =
                    BitWriter::with_capacity(input.len() / 2 + if with_eos { 4 } else { 2 });
                for word in WordSlices::new(input) {
                    let bits =
                        self.encode_one_word_prefix(states, dict, &mut state, word, &mut writer)?;
                    if let Some(ref mut h) = hist {
                        h.record(bits.min(255) as u8);
                    }
                    word_count += 1;
                }
                if with_eos {
                    let eos = states[state as usize]
                        .eos
                        .ok_or(CodecError::FramingMismatch)?;
                    writer.write_bits(eos.bits, eos.len);
                }
                writer.finish()
            }
            CodecBackend::Arithmetic(states) => match self.strategy {
                CodeStrategy::Arithmetic => {
                    let mut writer = BitWriter::with_capacity(input.len() / 2 + 8);
                    let mut enc = BitArithEncoder::new();
                    for word in WordSlices::new(input) {
                        let bits = encode_word_bit_arith(
                            states,
                            &self.single_sym_states,
                            dict,
                            &mut state,
                            word,
                            &mut enc,
                            &mut writer,
                        )?;
                        if let Some(ref mut h) = hist {
                            h.record_fractional(bits);
                        }
                        word_count += 1;
                    }
                    if with_eos {
                        let st = &states[state as usize];
                        let (eos_low, eos_freq) = st.eos.ok_or(CodecError::FramingMismatch)?;
                        enc.encode_pow2(eos_low as u32, eos_freq as u32, st.cdf_bits, &mut writer)?;
                    }
                    enc.finish(&mut writer)?;
                    writer.finish()
                }
                CodeStrategy::Range => {
                    let mut out = Vec::with_capacity(input.len() / 2 + 8);
                    let mut enc = RangeEncoder::new();
                    for word in WordSlices::new(input) {
                        let bits = encode_word_range(
                            states,
                            &self.single_sym_states,
                            dict,
                            &mut state,
                            word,
                            &mut enc,
                            &mut out,
                        )?;
                        if let Some(ref mut h) = hist {
                            h.record_fractional(bits);
                        }
                        word_count += 1;
                    }
                    if with_eos {
                        let st = &states[state as usize];
                        let (eos_low, eos_freq) = st.eos.ok_or(CodecError::FramingMismatch)?;
                        enc.encode_pow2(eos_low as u32, eos_freq as u32, st.cdf_bits, &mut out)?;
                    }
                    enc.finish(&mut out)?;
                    out
                }
                _ => unreachable!(),
            },
            CodecBackend::Neural(model) => {
                let mut writer = BitWriter::with_capacity(input.len() / 2 + 8);
                let mut enc = BitArithEncoder::new();
                let mut ctx = vec![model.bos_id(); model.config.context_len];
                let mut ws = model.new_workspace();
                for word in WordSlices::new(input) {
                    let bits = encode_word_neural(
                        model,
                        dict,
                        &mut ctx,
                        &mut ws,
                        word,
                        &mut enc,
                        &mut writer,
                    )?;
                    if let Some(ref mut h) = hist {
                        h.record_fractional(bits);
                    }
                    word_count += 1;
                }
                if with_eos {
                    encode_eos_neural(model, &ctx, &mut ws, &mut enc, &mut writer)?;
                }
                enc.finish(&mut writer)?;
                writer.finish()
            }
        };
        Ok((encoded, word_count))
    }

    /// Encodes raw bytes using prefix-free word segmentation and frequent-word aliasing (length-declared).
    /// Returns `(encoded_bytes, word_count)`.
    pub fn encode_words(&self, input: &[u8]) -> Result<(Vec<u8>, usize), CodecError> {
        self.encode_words_impl(input, false, None)
    }

    /// Encodes raw bytes using prefix-free word segmentation and appends `EOS`.
    /// Returns `(encoded_bytes, word_count)`.
    pub fn encode_words_eos(&self, input: &[u8]) -> Result<(Vec<u8>, usize), CodecError> {
        self.encode_words_impl(input, true, None)
    }

    /// Decodes exactly `expected_words` prefix-free words back into exact original bytes.
    pub fn decode_words_exact(
        &self,
        input: &[u8],
        expected_words: usize,
    ) -> Result<Vec<u8>, CodecError> {
        let dict = self
            .word_dict
            .as_ref()
            .ok_or(CodecError::InvalidConfig("codec does not have a word dictionary"))?;
        let mut out = Vec::with_capacity(expected_words * 5);
        let mut state = 0u32;
        match &self.backend {
            CodecBackend::Prefix(states) => {
                let mut reader = BitReader::new(input);
                for _ in 0..expected_words {
                    match self.decode_one_word_prefix(states, dict, &mut state, &mut reader)? {
                        Some(word) => out.extend_from_slice(&word),
                        None => return Err(CodecError::UnexpectedEof),
                    }
                }
            }
            CodecBackend::Arithmetic(states) => match self.strategy {
                CodeStrategy::Arithmetic => {
                    let mut dec = BitArithDecoder::new(input);
                    for _ in 0..expected_words {
                        match decode_word_bit_arith(
                            states,
                            &self.single_sym_states,
                            dict,
                            &mut state,
                            &mut dec,
                        )? {
                            Some(word) => out.extend_from_slice(&word),
                            None => return Err(CodecError::UnexpectedEof),
                        }
                    }
                }
                CodeStrategy::Range => {
                    let mut dec = RangeDecoder::new(input);
                    for _ in 0..expected_words {
                        match decode_word_range(
                            states,
                            &self.single_sym_states,
                            dict,
                            &mut state,
                            &mut dec,
                        )? {
                            Some(word) => out.extend_from_slice(&word),
                            None => return Err(CodecError::UnexpectedEof),
                        }
                    }
                }
                _ => unreachable!(),
            },
            CodecBackend::Neural(model) => {
                let mut dec = BitArithDecoder::new(input);
                let mut ctx = vec![model.bos_id(); model.config.context_len];
                let mut ws = model.new_workspace();
                for _ in 0..expected_words {
                    match decode_word_neural(model, dict, &mut ctx, &mut ws, &mut dec)? {
                        Some(word) => out.extend_from_slice(&word),
                        None => return Err(CodecError::UnexpectedEof),
                    }
                }
            }
        }
        Ok(out)
    }

    /// Decodes an EOS-delimited prefix-free word bitstream back into exact original bytes.
    pub fn decode_words_eos(&self, input: &[u8]) -> Result<Vec<u8>, CodecError> {
        if self.framing != Framing::EosDelimited {
            return Err(CodecError::FramingMismatch);
        }
        let dict = self
            .word_dict
            .as_ref()
            .ok_or(CodecError::InvalidConfig("codec does not have a word dictionary"))?;
        let mut out = Vec::with_capacity(input.len() * 2);
        let mut state = 0u32;
        match &self.backend {
            CodecBackend::Prefix(states) => {
                let mut reader = BitReader::new(input);
                while let Some(word) =
                    self.decode_one_word_prefix(states, dict, &mut state, &mut reader)?
                {
                    out.extend_from_slice(&word);
                }
            }
            CodecBackend::Arithmetic(states) => match self.strategy {
                CodeStrategy::Arithmetic => {
                    let mut dec = BitArithDecoder::new(input);
                    while let Some(word) = decode_word_bit_arith(
                        states,
                        &self.single_sym_states,
                        dict,
                        &mut state,
                        &mut dec,
                    )? {
                        out.extend_from_slice(&word);
                    }
                }
                CodeStrategy::Range => {
                    let mut dec = RangeDecoder::new(input);
                    while let Some(word) = decode_word_range(
                        states,
                        &self.single_sym_states,
                        dict,
                        &mut state,
                        &mut dec,
                    )? {
                        out.extend_from_slice(&word);
                    }
                }
                _ => unreachable!(),
            },
            CodecBackend::Neural(model) => {
                let mut dec = BitArithDecoder::new(input);
                let mut ctx = vec![model.bos_id(); model.config.context_len];
                let mut ws = model.new_workspace();
                while let Some(word) =
                    decode_word_neural(model, dict, &mut ctx, &mut ws, &mut dec)?
                {
                    out.extend_from_slice(&word);
                }
            }
        }
        Ok(out)
    }

    /// Computes the encoded word bit-length histogram without allocating a bitstream.
    pub fn encode_words_histogram(&self, input: &[u8]) -> Result<BitLengthHistogram, CodecError> {
        let mut hist = BitLengthHistogram::new();
        if let CodecBackend::Neural(model) = &self.backend {
            let dict = self
                .word_dict
                .as_ref()
                .ok_or(CodecError::InvalidConfig("codec does not have a word dictionary"))?;
            let mut ctx = vec![model.bos_id(); model.config.context_len];
            let mut ws = model.new_workspace();
            for word in WordSlices::new(input) {
                let (bits, _) = surprisal_word_neural(model, dict, &mut ctx, &mut ws, word)?;
                hist.record_fractional(bits);
            }
            return Ok(hist);
        }
        let mut state = 0u32;
        for word in WordSlices::new(input) {
            let (bits, next_state, _) = self.word_surprisal(state, word)?;
            if self.strategy.is_arithmetic() {
                hist.record_fractional(bits);
            } else {
                hist.record((bits as usize).min(255) as u8);
            }
            state = next_state;
        }
        Ok(hist)
    }

    /// Returns the exact bit cost (integer for prefix-free, fractional `-log2(P)` for arithmetic/range)
    /// to encode `sym` in `state`, along with the next Markov state.
    pub fn symbol_surprisal(&self, state: u32, sym: u32) -> Result<(f64, u32), CodecError> {
        match &self.backend {
            CodecBackend::Prefix(states) => {
                let (bits, next) = self.symbol_bit_len_prefix(states, state, sym)?;
                Ok((bits as f64, next))
            }
            CodecBackend::Arithmetic(states) => {
                states[state as usize].symbol_surprisal(sym, self.alphabet, &self.single_sym_states)
            }
            CodecBackend::Neural(model) => {
                let mut ctx = vec![model.bos_id(); model.config.context_len];
                let mut ws = model.new_workspace();
                let bits = surprisal_symbol_neural(model, self.alphabet, &mut ctx, &mut ws, sym)?;
                Ok((bits, 0))
            }
        }
    }

    /// Returns the integer bit length required to encode `sym` in `state` (rounded for arithmetic/range).
    pub fn symbol_bit_len(&self, state: u32, sym: u32) -> Result<(u8, u32), CodecError> {
        match &self.backend {
            CodecBackend::Prefix(states) => self.symbol_bit_len_prefix(states, state, sym),
            CodecBackend::Arithmetic(states) => {
                let (bits, next) = states[state as usize].symbol_surprisal(
                    sym,
                    self.alphabet,
                    &self.single_sym_states,
                )?;
                let rounded = ((bits + 0.5) as usize).min(255) as u8;
                Ok((rounded, next))
            }
            CodecBackend::Neural(model) => {
                let mut ctx = vec![model.bos_id(); model.config.context_len];
                let mut ws = model.new_workspace();
                let bits = surprisal_symbol_neural(model, self.alphabet, &mut ctx, &mut ws, sym)?;
                let rounded = ((bits + 0.5) as usize).min(255) as u8;
                Ok((rounded, 0))
            }
        }
    }

    fn symbol_bit_len_prefix(
        &self,
        states: &[CompiledState],
        state: u32,
        sym: u32,
    ) -> Result<(u8, u32), CodecError> {
        let st = &states[state as usize];
        if let Some(ref dense) = st.dense_encode {
            if sym > 255 {
                return Err(CodecError::InvalidSymbol(sym));
            }
            let e = dense[sym as usize];
            return Ok((e.len, e.next_state));
        }
        if let Ok(idx) = st.sparse_encode.binary_search_by_key(&sym, |&(s, _)| s) {
            let e = st.sparse_encode[idx].1;
            return Ok((e.len, e.next_state));
        }
        if !st.intervals.is_empty() {
            let iv = find_interval(&st.intervals, sym).ok_or(CodecError::InvalidSymbol(sym))?;
            let next = st.next_state_for(sym, &self.single_sym_states);
            return Ok((iv.cw.len + iv.offset_bits, next));
        }
        if let Some(esc) = st.escape {
            let raw_bits = self.raw_symbol_bits(sym)?;
            let next = st.next_state_for(sym, &self.single_sym_states);
            return Ok((esc.len + raw_bits, next));
        }
        Err(CodecError::InvalidSymbol(sym))
    }

    #[inline]
    fn encode_one_prefix_vec(
        &self,
        states: &[CompiledState],
        state: &mut u32,
        sym: u32,
        writer: &mut BitWriter,
    ) -> Result<u8, CodecError> {
        let st = &states[*state as usize];
        if let Some(ref dense) = st.dense_encode {
            if sym > 255 {
                return Err(CodecError::InvalidSymbol(sym));
            }
            let e = dense[sym as usize];
            writer.write_bits(e.bits, e.len);
            *state = e.next_state;
            return Ok(e.len);
        }
        if let Ok(idx) = st.sparse_encode.binary_search_by_key(&sym, |&(s, _)| s) {
            let e = st.sparse_encode[idx].1;
            writer.write_bits(e.bits, e.len);
            *state = e.next_state;
            return Ok(e.len);
        }
        if !st.intervals.is_empty() {
            let iv = find_interval(&st.intervals, sym).ok_or(CodecError::InvalidSymbol(sym))?;
            writer.write_bits(iv.cw.bits, iv.cw.len);
            writer.write_bits(sym - iv.start, iv.offset_bits);
            *state = st.next_state_for(sym, &self.single_sym_states);
            return Ok(iv.cw.len + iv.offset_bits);
        }
        if let Some(esc) = st.escape {
            writer.write_bits(esc.bits, esc.len);
            self.alphabet.encode_raw_symbol(sym, writer)?;
            let raw_bits = self.raw_symbol_bits(sym)?;
            *state = st.next_state_for(sym, &self.single_sym_states);
            return Ok(esc.len + raw_bits);
        }
        Err(CodecError::InvalidSymbol(sym))
    }

    #[inline]
    fn encode_one_prefix_slice(
        &self,
        states: &[CompiledState],
        state: &mut u32,
        sym: u32,
        writer: &mut SliceBitWriter<'_>,
    ) -> Result<(), CodecError> {
        let st = &states[*state as usize];
        if let Some(ref dense) = st.dense_encode {
            if sym > 255 {
                return Err(CodecError::InvalidSymbol(sym));
            }
            let e = dense[sym as usize];
            writer.write_bits(e.bits, e.len)?;
            *state = e.next_state;
            return Ok(());
        }
        if let Ok(idx) = st.sparse_encode.binary_search_by_key(&sym, |&(s, _)| s) {
            let e = st.sparse_encode[idx].1;
            writer.write_bits(e.bits, e.len)?;
            *state = e.next_state;
            return Ok(());
        }
        if !st.intervals.is_empty() {
            let iv = find_interval(&st.intervals, sym).ok_or(CodecError::InvalidSymbol(sym))?;
            writer.write_bits(iv.cw.bits, iv.cw.len)?;
            writer.write_bits(sym - iv.start, iv.offset_bits)?;
            *state = st.next_state_for(sym, &self.single_sym_states);
            return Ok(());
        }
        if let Some(esc) = st.escape {
            writer.write_bits(esc.bits, esc.len)?;
            self.alphabet.encode_raw_symbol_slice(sym, writer)?;
            *state = st.next_state_for(sym, &self.single_sym_states);
            return Ok(());
        }
        Err(CodecError::InvalidSymbol(sym))
    }

    #[inline]
    fn decode_one_prefix(
        &self,
        states: &[CompiledState],
        state: &mut u32,
        reader: &mut BitReader<'_>,
    ) -> Result<Option<u32>, CodecError> {
        let st = &states[*state as usize];
        let mut entry = st.decode_root[reader.peek_bits(st.root_bits) as usize];

        loop {
            match entry.action {
                DecodeAction::Subtable { offset, bits } => {
                    reader.consume_bits(entry.len)?;
                    let sub_idx = offset as usize + reader.peek_bits(bits) as usize;
                    entry = st.decode_sub[sub_idx];
                }
                DecodeAction::Symbol { sym, next_state } => {
                    reader.consume_bits(entry.len)?;
                    *state = next_state;
                    return Ok(Some(sym));
                }
                DecodeAction::Eos => {
                    reader.consume_bits(entry.len)?;
                    return Ok(None);
                }
                DecodeAction::Escape => {
                    reader.consume_bits(entry.len)?;
                    let sym = self.alphabet.decode_raw_symbol(reader)?;
                    *state = st.next_state_for(sym, &self.single_sym_states);
                    return Ok(Some(sym));
                }
                DecodeAction::Interval { start, offset_bits } => {
                    reader.consume_bits(entry.len)?;
                    let offset = reader.read_bits(offset_bits)?;
                    let sym = start.saturating_add(offset);
                    if sym > self.alphabet.max_symbol() {
                        return Err(CodecError::InvalidCodeword);
                    }
                    *state = st.next_state_for(sym, &self.single_sym_states);
                    return Ok(Some(sym));
                }
                DecodeAction::Invalid => {
                    return Err(CodecError::InvalidCodeword);
                }
            }
        }
    }

    fn encode_iter_vec<I: Iterator<Item = u32>>(
        &self,
        iter: I,
        cap_hint: usize,
        with_eos: bool,
        mut hist: Option<&mut BitLengthHistogram>,
    ) -> Result<Vec<u8>, CodecError> {
        if with_eos && self.framing != Framing::EosDelimited {
            return Err(CodecError::FramingMismatch);
        }
        let mut state = 0u32;
        match &self.backend {
            CodecBackend::Prefix(states) => {
                let mut writer = BitWriter::with_capacity(cap_hint + if with_eos { 2 } else { 0 });
                for sym in iter {
                    let bits = self.encode_one_prefix_vec(states, &mut state, sym, &mut writer)?;
                    if let Some(ref mut h) = hist {
                        h.record(bits);
                    }
                }
                if with_eos {
                    let eos = states[state as usize]
                        .eos
                        .ok_or(CodecError::FramingMismatch)?;
                    writer.write_bits(eos.bits, eos.len);
                }
                Ok(writer.finish())
            }
            CodecBackend::Arithmetic(states) => match self.strategy {
                CodeStrategy::Arithmetic => {
                    let mut writer =
                        BitWriter::with_capacity(cap_hint + if with_eos { 4 } else { 4 });
                    let mut enc = BitArithEncoder::new();
                    for sym in iter {
                        let bits = encode_symbol_bit_arith(
                            states,
                            &self.single_sym_states,
                            self.alphabet,
                            &mut state,
                            sym,
                            &mut enc,
                            &mut writer,
                        )?;
                        if let Some(ref mut h) = hist {
                            h.record_fractional(bits);
                        }
                    }
                    if with_eos {
                        let st = &states[state as usize];
                        let (eos_low, eos_freq) = st.eos.ok_or(CodecError::FramingMismatch)?;
                        enc.encode_pow2(eos_low as u32, eos_freq as u32, st.cdf_bits, &mut writer)?;
                    }
                    enc.finish(&mut writer)?;
                    Ok(writer.finish())
                }
                CodeStrategy::Range => {
                    let mut out = Vec::with_capacity(cap_hint + 8);
                    let mut enc = RangeEncoder::new();
                    for sym in iter {
                        let bits = encode_symbol_range(
                            states,
                            &self.single_sym_states,
                            self.alphabet,
                            &mut state,
                            sym,
                            &mut enc,
                            &mut out,
                        )?;
                        if let Some(ref mut h) = hist {
                            h.record_fractional(bits);
                        }
                    }
                    if with_eos {
                        let st = &states[state as usize];
                        let (eos_low, eos_freq) = st.eos.ok_or(CodecError::FramingMismatch)?;
                        enc.encode_pow2(eos_low as u32, eos_freq as u32, st.cdf_bits, &mut out)?;
                    }
                    enc.finish(&mut out)?;
                    Ok(out)
                }
                _ => unreachable!(),
            },
            CodecBackend::Neural(model) => {
                let mut writer = BitWriter::with_capacity(cap_hint + 8);
                let mut enc = BitArithEncoder::new();
                let mut ctx = vec![model.bos_id(); model.config.context_len];
                let mut ws = model.new_workspace();
                for sym in iter {
                    let bits = encode_symbol_neural(
                        model,
                        self.alphabet,
                        &mut ctx,
                        &mut ws,
                        sym,
                        &mut enc,
                        &mut writer,
                    )?;
                    if let Some(ref mut h) = hist {
                        h.record_fractional(bits);
                    }
                }
                if with_eos {
                    encode_eos_neural(model, &ctx, &mut ws, &mut enc, &mut writer)?;
                }
                enc.finish(&mut writer)?;
                Ok(writer.finish())
            }
        }
    }

    fn encode_bytes_slice_impl(
        &self,
        input: &[u8],
        out: &mut [u8],
        with_eos: bool,
    ) -> Result<usize, CodecError> {
        if with_eos && self.framing != Framing::EosDelimited {
            return Err(CodecError::FramingMismatch);
        }
        let mut state = 0u32;
        match &self.backend {
            CodecBackend::Prefix(states) => {
                let mut writer = SliceBitWriter::new(out);
                for &b in input {
                    self.encode_one_prefix_slice(states, &mut state, b as u32, &mut writer)?;
                }
                if with_eos {
                    let eos = states[state as usize]
                        .eos
                        .ok_or(CodecError::FramingMismatch)?;
                    writer.write_bits(eos.bits, eos.len)?;
                }
                writer.finish()
            }
            CodecBackend::Arithmetic(states) => match self.strategy {
                CodeStrategy::Arithmetic => {
                    let mut writer = SliceBitWriter::new(out);
                    let mut enc = BitArithEncoder::new();
                    for &b in input {
                        encode_symbol_bit_arith(
                            states,
                            &self.single_sym_states,
                            self.alphabet,
                            &mut state,
                            b as u32,
                            &mut enc,
                            &mut writer,
                        )?;
                    }
                    if with_eos {
                        let st = &states[state as usize];
                        let (eos_low, eos_freq) = st.eos.ok_or(CodecError::FramingMismatch)?;
                        enc.encode_pow2(eos_low as u32, eos_freq as u32, st.cdf_bits, &mut writer)?;
                    }
                    enc.finish(&mut writer)?;
                    writer.finish()
                }
                CodeStrategy::Range => {
                    let mut sink = SliceByteSink::new(out);
                    let mut enc = RangeEncoder::new();
                    for &b in input {
                        encode_symbol_range(
                            states,
                            &self.single_sym_states,
                            self.alphabet,
                            &mut state,
                            b as u32,
                            &mut enc,
                            &mut sink,
                        )?;
                    }
                    if with_eos {
                        let st = &states[state as usize];
                        let (eos_low, eos_freq) = st.eos.ok_or(CodecError::FramingMismatch)?;
                        enc.encode_pow2(eos_low as u32, eos_freq as u32, st.cdf_bits, &mut sink)?;
                    }
                    enc.finish(&mut sink)?;
                    Ok(sink.written())
                }
                _ => unreachable!(),
            },
            CodecBackend::Neural(model) => {
                let mut writer = SliceBitWriter::new(out);
                let mut enc = BitArithEncoder::new();
                let mut ctx = vec![model.bos_id(); model.config.context_len];
                let mut ws = model.new_workspace();
                for &b in input {
                    encode_symbol_neural(
                        model,
                        self.alphabet,
                        &mut ctx,
                        &mut ws,
                        b as u32,
                        &mut enc,
                        &mut writer,
                    )?;
                }
                if with_eos {
                    encode_eos_neural(model, &ctx, &mut ws, &mut enc, &mut writer)?;
                }
                enc.finish(&mut writer)?;
                writer.finish()
            }
        }
    }

    // ---- Length-declared API (Library primary mode) ----

    /// Encodes a byte slice (length-declared; does not append EOS).
    pub fn encode_bytes(&self, input: &[u8]) -> Result<Vec<u8>, CodecError> {
        self.encode_iter_vec(input.iter().map(|&b| b as u32), input.len(), false, None)
    }

    /// Zero-allocation length-declared encode into a caller-provided slice.
    pub fn encode_bytes_into(&self, input: &[u8], out: &mut [u8]) -> Result<usize, CodecError> {
        self.encode_bytes_slice_impl(input, out, false)
    }

    /// Decodes exactly `expected_len` bytes from a length-declared bitstream.
    pub fn decode_bytes_exact(
        &self,
        input: &[u8],
        expected_len: usize,
    ) -> Result<Vec<u8>, CodecError> {
        let mut out = vec![0u8; expected_len];
        self.decode_bytes_into_exact(input, &mut out)?;
        Ok(out)
    }

    /// Zero-allocation decode of exactly `out.len()` bytes into `out`.
    pub fn decode_bytes_into_exact(
        &self,
        input: &[u8],
        out: &mut [u8],
    ) -> Result<(), CodecError> {
        let mut state = 0u32;
        match &self.backend {
            CodecBackend::Prefix(states) => {
                let mut reader = BitReader::new(input);
                for slot in out.iter_mut() {
                    match self.decode_one_prefix(states, &mut state, &mut reader)? {
                        Some(sym) if sym <= 255 => *slot = sym as u8,
                        Some(sym) => return Err(CodecError::InvalidSymbol(sym)),
                        None => return Err(CodecError::UnexpectedEof),
                    }
                }
            }
            CodecBackend::Arithmetic(states) => match self.strategy {
                CodeStrategy::Arithmetic => {
                    let mut dec = BitArithDecoder::new(input);
                    for slot in out.iter_mut() {
                        match decode_symbol_bit_arith(
                            states,
                            &self.single_sym_states,
                            self.alphabet,
                            &mut state,
                            &mut dec,
                        )? {
                            Some(sym) if sym <= 255 => *slot = sym as u8,
                            Some(sym) => return Err(CodecError::InvalidSymbol(sym)),
                            None => return Err(CodecError::UnexpectedEof),
                        }
                    }
                }
                CodeStrategy::Range => {
                    let mut dec = RangeDecoder::new(input);
                    for slot in out.iter_mut() {
                        match decode_symbol_range(
                            states,
                            &self.single_sym_states,
                            self.alphabet,
                            &mut state,
                            &mut dec,
                        )? {
                            Some(sym) if sym <= 255 => *slot = sym as u8,
                            Some(sym) => return Err(CodecError::InvalidSymbol(sym)),
                            None => return Err(CodecError::UnexpectedEof),
                        }
                    }
                }
                _ => unreachable!(),
            },
            CodecBackend::Neural(model) => {
                let mut dec = BitArithDecoder::new(input);
                let mut ctx = vec![model.bos_id(); model.config.context_len];
                let mut ws = model.new_workspace();
                for slot in out.iter_mut() {
                    match decode_symbol_neural(model, self.alphabet, &mut ctx, &mut ws, &mut dec)? {
                        Some(sym) if sym <= 255 => *slot = sym as u8,
                        Some(sym) => return Err(CodecError::InvalidSymbol(sym)),
                        None => return Err(CodecError::UnexpectedEof),
                    }
                }
            }
        }
        Ok(())
    }

    /// Encodes a symbol slice (length-declared).
    pub fn encode_symbols(&self, symbols: &[u32]) -> Result<Vec<u8>, CodecError> {
        self.encode_iter_vec(symbols.iter().copied(), symbols.len(), false, None)
    }

    /// Decodes exactly `count` symbols from a length-declared bitstream.
    pub fn decode_symbols_exact(
        &self,
        input: &[u8],
        count: usize,
    ) -> Result<Vec<u32>, CodecError> {
        let mut out = Vec::with_capacity(count);
        let mut state = 0u32;
        match &self.backend {
            CodecBackend::Prefix(states) => {
                let mut reader = BitReader::new(input);
                for _ in 0..count {
                    match self.decode_one_prefix(states, &mut state, &mut reader)? {
                        Some(sym) => out.push(sym),
                        None => return Err(CodecError::UnexpectedEof),
                    }
                }
            }
            CodecBackend::Arithmetic(states) => match self.strategy {
                CodeStrategy::Arithmetic => {
                    let mut dec = BitArithDecoder::new(input);
                    for _ in 0..count {
                        match decode_symbol_bit_arith(
                            states,
                            &self.single_sym_states,
                            self.alphabet,
                            &mut state,
                            &mut dec,
                        )? {
                            Some(sym) => out.push(sym),
                            None => return Err(CodecError::UnexpectedEof),
                        }
                    }
                }
                CodeStrategy::Range => {
                    let mut dec = RangeDecoder::new(input);
                    for _ in 0..count {
                        match decode_symbol_range(
                            states,
                            &self.single_sym_states,
                            self.alphabet,
                            &mut state,
                            &mut dec,
                        )? {
                            Some(sym) => out.push(sym),
                            None => return Err(CodecError::UnexpectedEof),
                        }
                    }
                }
                _ => unreachable!(),
            },
            CodecBackend::Neural(model) => {
                let mut dec = BitArithDecoder::new(input);
                let mut ctx = vec![model.bos_id(); model.config.context_len];
                let mut ws = model.new_workspace();
                for _ in 0..count {
                    match decode_symbol_neural(model, self.alphabet, &mut ctx, &mut ws, &mut dec)? {
                        Some(sym) => out.push(sym),
                        None => return Err(CodecError::UnexpectedEof),
                    }
                }
            }
        }
        Ok(out)
    }

    /// Encodes a UTF-8 string as Unicode scalar value symbols (length-declared).
    pub fn encode_str(&self, text: &str) -> Result<Vec<u8>, CodecError> {
        self.encode_iter_vec(text.chars().map(|c| c as u32), text.len(), false, None)
    }

    /// Decodes exactly `char_count` Unicode scalar values into a `String`.
    pub fn decode_str_exact(
        &self,
        input: &[u8],
        char_count: usize,
    ) -> Result<String, CodecError> {
        let syms = self.decode_symbols_exact(input, char_count)?;
        let mut s = String::with_capacity(char_count);
        for cp in syms {
            s.push(char::from_u32(cp).ok_or(CodecError::InvalidUtf8)?);
        }
        Ok(s)
    }

    // ---- EOS-delimited API (CLI default & self-delimiting streams) ----

    /// Encodes bytes and appends the `EOS` sentinel. Requires `Framing::EosDelimited`.
    pub fn encode_bytes_eos(&self, input: &[u8]) -> Result<Vec<u8>, CodecError> {
        self.encode_iter_vec(input.iter().map(|&b| b as u32), input.len(), true, None)
    }

    /// Zero-allocation EOS-delimited byte encode into a caller-provided slice.
    pub fn encode_bytes_into_eos(
        &self,
        input: &[u8],
        out: &mut [u8],
    ) -> Result<usize, CodecError> {
        self.encode_bytes_slice_impl(input, out, true)
    }

    /// Decodes bytes until the `EOS` sentinel is reached.
    pub fn decode_bytes_eos(&self, input: &[u8]) -> Result<Vec<u8>, CodecError> {
        if self.framing != Framing::EosDelimited {
            return Err(CodecError::FramingMismatch);
        }
        let mut out = Vec::with_capacity(input.len());
        let mut state = 0u32;
        match &self.backend {
            CodecBackend::Prefix(states) => {
                let mut reader = BitReader::new(input);
                while let Some(sym) = self.decode_one_prefix(states, &mut state, &mut reader)? {
                    if sym > 255 {
                        return Err(CodecError::InvalidSymbol(sym));
                    }
                    out.push(sym as u8);
                }
            }
            CodecBackend::Arithmetic(states) => match self.strategy {
                CodeStrategy::Arithmetic => {
                    let mut dec = BitArithDecoder::new(input);
                    while let Some(sym) = decode_symbol_bit_arith(
                        states,
                        &self.single_sym_states,
                        self.alphabet,
                        &mut state,
                        &mut dec,
                    )? {
                        if sym > 255 {
                            return Err(CodecError::InvalidSymbol(sym));
                        }
                        out.push(sym as u8);
                    }
                }
                CodeStrategy::Range => {
                    let mut dec = RangeDecoder::new(input);
                    while let Some(sym) = decode_symbol_range(
                        states,
                        &self.single_sym_states,
                        self.alphabet,
                        &mut state,
                        &mut dec,
                    )? {
                        if sym > 255 {
                            return Err(CodecError::InvalidSymbol(sym));
                        }
                        out.push(sym as u8);
                    }
                }
                _ => unreachable!(),
            },
            CodecBackend::Neural(model) => {
                let mut dec = BitArithDecoder::new(input);
                let mut ctx = vec![model.bos_id(); model.config.context_len];
                let mut ws = model.new_workspace();
                while let Some(sym) =
                    decode_symbol_neural(model, self.alphabet, &mut ctx, &mut ws, &mut dec)?
                {
                    if sym > 255 {
                        return Err(CodecError::InvalidSymbol(sym));
                    }
                    out.push(sym as u8);
                }
            }
        }
        Ok(out)
    }

    /// Encodes a symbol slice and appends `EOS`.
    pub fn encode_symbols_eos(&self, symbols: &[u32]) -> Result<Vec<u8>, CodecError> {
        self.encode_iter_vec(symbols.iter().copied(), symbols.len(), true, None)
    }

    /// Decodes symbols until `EOS`.
    pub fn decode_symbols_eos(&self, input: &[u8]) -> Result<Vec<u32>, CodecError> {
        if self.framing != Framing::EosDelimited {
            return Err(CodecError::FramingMismatch);
        }
        let mut out = Vec::new();
        let mut state = 0u32;
        match &self.backend {
            CodecBackend::Prefix(states) => {
                let mut reader = BitReader::new(input);
                while let Some(sym) = self.decode_one_prefix(states, &mut state, &mut reader)? {
                    out.push(sym);
                }
            }
            CodecBackend::Arithmetic(states) => match self.strategy {
                CodeStrategy::Arithmetic => {
                    let mut dec = BitArithDecoder::new(input);
                    while let Some(sym) = decode_symbol_bit_arith(
                        states,
                        &self.single_sym_states,
                        self.alphabet,
                        &mut state,
                        &mut dec,
                    )? {
                        out.push(sym);
                    }
                }
                CodeStrategy::Range => {
                    let mut dec = RangeDecoder::new(input);
                    while let Some(sym) = decode_symbol_range(
                        states,
                        &self.single_sym_states,
                        self.alphabet,
                        &mut state,
                        &mut dec,
                    )? {
                        out.push(sym);
                    }
                }
                _ => unreachable!(),
            },
            CodecBackend::Neural(model) => {
                let mut dec = BitArithDecoder::new(input);
                let mut ctx = vec![model.bos_id(); model.config.context_len];
                let mut ws = model.new_workspace();
                while let Some(sym) =
                    decode_symbol_neural(model, self.alphabet, &mut ctx, &mut ws, &mut dec)?
                {
                    out.push(sym);
                }
            }
        }
        Ok(out)
    }

    /// Encodes a UTF-8 string with `EOS`.
    pub fn encode_str_eos(&self, text: &str) -> Result<Vec<u8>, CodecError> {
        self.encode_iter_vec(text.chars().map(|c| c as u32), text.len(), true, None)
    }

    /// Decodes a UTF-8 string until `EOS`.
    pub fn decode_str_eos(&self, input: &[u8]) -> Result<String, CodecError> {
        let syms = self.decode_symbols_eos(input)?;
        let mut s = String::with_capacity(syms.len());
        for cp in syms {
            s.push(char::from_u32(cp).ok_or(CodecError::InvalidUtf8)?);
        }
        Ok(s)
    }

    // ---- Bit-length histogram encoding API ----

    /// Encodes a byte slice (length-declared) and returns `(encoded_bytes, bit_length_histogram)`.
    pub fn encode_bytes_with_histogram(
        &self,
        input: &[u8],
    ) -> Result<(Vec<u8>, BitLengthHistogram), CodecError> {
        let mut hist = BitLengthHistogram::new();
        let out = self.encode_iter_vec(
            input.iter().map(|&b| b as u32),
            input.len(),
            false,
            Some(&mut hist),
        )?;
        Ok((out, hist))
    }

    /// Encodes a byte slice with `EOS` and returns `(encoded_bytes, bit_length_histogram)`.
    pub fn encode_bytes_eos_with_histogram(
        &self,
        input: &[u8],
    ) -> Result<(Vec<u8>, BitLengthHistogram), CodecError> {
        let mut hist = BitLengthHistogram::new();
        let out = self.encode_iter_vec(
            input.iter().map(|&b| b as u32),
            input.len(),
            true,
            Some(&mut hist),
        )?;
        Ok((out, hist))
    }

    /// Encodes a symbol slice (length-declared) and returns `(encoded_bytes, bit_length_histogram)`.
    pub fn encode_symbols_with_histogram(
        &self,
        symbols: &[u32],
    ) -> Result<(Vec<u8>, BitLengthHistogram), CodecError> {
        let mut hist = BitLengthHistogram::new();
        let out =
            self.encode_iter_vec(symbols.iter().copied(), symbols.len(), false, Some(&mut hist))?;
        Ok((out, hist))
    }

    /// Encodes a symbol slice with `EOS` and returns `(encoded_bytes, bit_length_histogram)`.
    pub fn encode_symbols_eos_with_histogram(
        &self,
        symbols: &[u32],
    ) -> Result<(Vec<u8>, BitLengthHistogram), CodecError> {
        let mut hist = BitLengthHistogram::new();
        let out =
            self.encode_iter_vec(symbols.iter().copied(), symbols.len(), true, Some(&mut hist))?;
        Ok((out, hist))
    }

    /// Encodes a UTF-8 string (length-declared) and returns `(encoded_bytes, bit_length_histogram)`.
    pub fn encode_str_with_histogram(
        &self,
        text: &str,
    ) -> Result<(Vec<u8>, BitLengthHistogram), CodecError> {
        let mut hist = BitLengthHistogram::new();
        let out = self.encode_iter_vec(
            text.chars().map(|c| c as u32),
            text.len(),
            false,
            Some(&mut hist),
        )?;
        Ok((out, hist))
    }

    /// Encodes a UTF-8 string with `EOS` and returns `(encoded_bytes, bit_length_histogram)`.
    pub fn encode_str_eos_with_histogram(
        &self,
        text: &str,
    ) -> Result<(Vec<u8>, BitLengthHistogram), CodecError> {
        let mut hist = BitLengthHistogram::new();
        let out = self.encode_iter_vec(
            text.chars().map(|c| c as u32),
            text.len(),
            true,
            Some(&mut hist),
        )?;
        Ok((out, hist))
    }

    /// Computes the encoded token bit-length histogram for a byte slice without allocating a bitstream.
    pub fn encode_bytes_histogram(&self, input: &[u8]) -> Result<BitLengthHistogram, CodecError> {
        let mut hist = BitLengthHistogram::new();
        if let CodecBackend::Neural(model) = &self.backend {
            let mut ctx = vec![model.bos_id(); model.config.context_len];
            let mut ws = model.new_workspace();
            for &b in input {
                let bits = surprisal_symbol_neural(model, self.alphabet, &mut ctx, &mut ws, b as u32)?;
                hist.record_fractional(bits);
            }
            return Ok(hist);
        }
        let mut state = 0u32;
        if self.strategy.is_arithmetic() {
            for &b in input {
                let (bits, next_state) = self.symbol_surprisal(state, b as u32)?;
                hist.record_fractional(bits);
                state = next_state;
            }
        } else {
            for &b in input {
                let (bits, next_state) = self.symbol_bit_len(state, b as u32)?;
                hist.record(bits);
                state = next_state;
            }
        }
        Ok(hist)
    }

    /// Computes the encoded token bit-length histogram for a symbol slice without allocating a bitstream.
    pub fn encode_symbols_histogram(
        &self,
        symbols: &[u32],
    ) -> Result<BitLengthHistogram, CodecError> {
        let mut hist = BitLengthHistogram::new();
        if let CodecBackend::Neural(model) = &self.backend {
            let mut ctx = vec![model.bos_id(); model.config.context_len];
            let mut ws = model.new_workspace();
            for &sym in symbols {
                let bits = surprisal_symbol_neural(model, self.alphabet, &mut ctx, &mut ws, sym)?;
                hist.record_fractional(bits);
            }
            return Ok(hist);
        }
        let mut state = 0u32;
        if self.strategy.is_arithmetic() {
            for &sym in symbols {
                let (bits, next_state) = self.symbol_surprisal(state, sym)?;
                hist.record_fractional(bits);
                state = next_state;
            }
        } else {
            for &sym in symbols {
                let (bits, next_state) = self.symbol_bit_len(state, sym)?;
                hist.record(bits);
                state = next_state;
            }
        }
        Ok(hist)
    }

    /// Computes the encoded token bit-length histogram for a UTF-8 string without allocating a bitstream.
    pub fn encode_str_histogram(&self, text: &str) -> Result<BitLengthHistogram, CodecError> {
        let mut hist = BitLengthHistogram::new();
        if let CodecBackend::Neural(model) = &self.backend {
            let mut ctx = vec![model.bos_id(); model.config.context_len];
            let mut ws = model.new_workspace();
            for ch in text.chars() {
                let bits = surprisal_symbol_neural(model, self.alphabet, &mut ctx, &mut ws, ch as u32)?;
                hist.record_fractional(bits);
            }
            return Ok(hist);
        }
        let mut state = 0u32;
        if self.strategy.is_arithmetic() {
            for ch in text.chars() {
                let (bits, next_state) = self.symbol_surprisal(state, ch as u32)?;
                hist.record_fractional(bits);
                state = next_state;
            }
        } else {
            for ch in text.chars() {
                let (bits, next_state) = self.symbol_bit_len(state, ch as u32)?;
                hist.record(bits);
                state = next_state;
            }
        }
        Ok(hist)
    }

    /// Transcodes directly from any source `PrefixCode` bitstream into this codec's bitstream.
    pub fn encode_from_prefix_code<P: PrefixCode>(
        &self,
        src_code: &P,
        input: &[u8],
    ) -> Result<(Vec<u8>, usize), CodecError> {
        let mut reader = BitReader::new(input);
        let mut syms = Vec::new();
        while let Some(sym) = src_code.decode_symbol(&mut reader)? {
            syms.push(sym);
        }
        let count = syms.len();
        let encoded = self.encode_iter_vec(
            syms.into_iter(),
            input.len(),
            self.framing == Framing::EosDelimited,
            None,
        )?;
        Ok((encoded, count))
    }

    /// Transcodes from this codec's bitstream directly into any destination `PrefixCode` bitstream.
    pub fn decode_to_prefix_code<P: PrefixCode>(
        &self,
        dst_code: &P,
        input: &[u8],
        expected_count: Option<usize>,
    ) -> Result<Vec<u8>, CodecError> {
        let syms = match expected_count {
            Some(count) => self.decode_symbols_exact(input, count)?,
            None => self.decode_symbols_eos(input)?,
        };
        let mut writer = BitWriter::with_capacity(input.len());
        for sym in syms {
            dst_code.encode_symbol(sym, &mut writer)?;
        }
        Ok(writer.finish())
    }

    // ---- Generative random-bitstream decoding API ----

    /// Decodes a caller-supplied random bitstream through the Markov codec,
    /// sampling from the codec's distribution (`2^-len` for prefix-free, exact quantized `freq / 2^P`
    /// for arithmetic/range).
    ///
    /// - Emits up to `max_symbols` symbols.
    /// - If `stop_on_eos` is `true`, stops early when an `EOS` sentinel is decoded;
    ///   otherwise skips `EOS` and continues sampling.
    /// - Gracefully advances past non-complete tree gaps (e.g., Gilbert-Moore) or
    ///   invalid UTF-16 surrogate intervals so arbitrary random bytes never fail.
    pub fn generate_symbols_from_bytes(
        &self,
        random_bytes: &[u8],
        max_symbols: usize,
        stop_on_eos: bool,
    ) -> Result<GeneratedOutput, CodecError> {
        let total_bits = random_bytes.len() * 8;
        let mut state = 0u32;
        let mut symbols = Vec::with_capacity(max_symbols);
        let mut hit_eos = false;
        let max_steps = (max_symbols.saturating_add(1)).saturating_mul(64);

        let bits_consumed = match &self.backend {
            CodecBackend::Prefix(states) => {
                let mut reader = BitReader::new(random_bytes);
                for _ in 0..max_steps {
                    if symbols.len() >= max_symbols || reader.bits_remaining() == 0 {
                        break;
                    }
                    let before_rem = reader.bits_remaining();
                    match self.decode_one_prefix(states, &mut state, &mut reader) {
                        Ok(Some(sym)) => {
                            if self.alphabet == AlphabetKind::Utf8 && char::from_u32(sym).is_none()
                            {
                                continue;
                            }
                            symbols.push(sym);
                        }
                        Ok(None) => {
                            if stop_on_eos {
                                hit_eos = true;
                                break;
                            }
                        }
                        Err(CodecError::UnexpectedEof) => break,
                        Err(CodecError::InvalidCodeword | CodecError::InvalidSymbol(_)) => {
                            if reader.bits_remaining() == before_rem && reader.bits_remaining() > 0
                            {
                                let _ = reader.consume_bits(1);
                            }
                        }
                        Err(e) => return Err(e),
                    }
                }
                total_bits.saturating_sub(reader.bits_remaining())
            }
            CodecBackend::Arithmetic(states) => match self.strategy {
                CodeStrategy::Arithmetic => {
                    let mut dec = BitArithDecoder::new(random_bytes);
                    for _ in 0..max_steps {
                        if symbols.len() >= max_symbols || dec.bits_remaining() == 0 {
                            break;
                        }
                        match decode_symbol_bit_arith(
                            states,
                            &self.single_sym_states,
                            self.alphabet,
                            &mut state,
                            &mut dec,
                        ) {
                            Ok(Some(sym)) => {
                                if self.alphabet == AlphabetKind::Utf8
                                    && char::from_u32(sym).is_none()
                                {
                                    continue;
                                }
                                symbols.push(sym);
                            }
                            Ok(None) => {
                                if stop_on_eos {
                                    hit_eos = true;
                                    break;
                                }
                            }
                            Err(CodecError::InvalidCodeword | CodecError::InvalidSymbol(_)) => {
                                continue;
                            }
                            Err(CodecError::UnexpectedEof) => break,
                            Err(e) => return Err(e),
                        }
                    }
                    total_bits.saturating_sub(dec.bits_remaining())
                }
                CodeStrategy::Range => {
                    let mut dec = RangeDecoder::new(random_bytes);
                    for _ in 0..max_steps {
                        if symbols.len() >= max_symbols || dec.bits_remaining() == 0 {
                            break;
                        }
                        match decode_symbol_range(
                            states,
                            &self.single_sym_states,
                            self.alphabet,
                            &mut state,
                            &mut dec,
                        ) {
                            Ok(Some(sym)) => {
                                if self.alphabet == AlphabetKind::Utf8
                                    && char::from_u32(sym).is_none()
                                {
                                    continue;
                                }
                                symbols.push(sym);
                            }
                            Ok(None) => {
                                if stop_on_eos {
                                    hit_eos = true;
                                    break;
                                }
                            }
                            Err(CodecError::InvalidCodeword | CodecError::InvalidSymbol(_)) => {
                                continue;
                            }
                            Err(CodecError::UnexpectedEof) => break,
                            Err(e) => return Err(e),
                        }
                    }
                    dec.bytes_consumed() * 8
                }
                _ => unreachable!(),
            },
            CodecBackend::Neural(model) => {
                let mut dec = BitArithDecoder::new(random_bytes);
                let mut ctx = vec![model.bos_id(); model.config.context_len];
                let mut ws = model.new_workspace();
                for _ in 0..max_steps {
                    if symbols.len() >= max_symbols || dec.bits_remaining() == 0 {
                        break;
                    }
                    match decode_symbol_neural(model, self.alphabet, &mut ctx, &mut ws, &mut dec) {
                        Ok(Some(sym)) => {
                            if self.alphabet == AlphabetKind::Utf8
                                && char::from_u32(sym).is_none()
                            {
                                continue;
                            }
                            symbols.push(sym);
                        }
                        Ok(None) => {
                            if stop_on_eos {
                                hit_eos = true;
                                break;
                            }
                        }
                        Err(CodecError::InvalidCodeword | CodecError::InvalidSymbol(_)) => {
                            continue;
                        }
                        Err(CodecError::UnexpectedEof) => break,
                        Err(e) => return Err(e),
                    }
                }
                total_bits.saturating_sub(dec.bits_remaining())
            }
        };

        let used_bytes = (bits_consumed + 7) / 8;
        Ok(GeneratedOutput {
            symbols,
            random_bytes: random_bytes[..used_bytes.min(random_bytes.len())].to_vec(),
            bits_consumed,
            hit_eos,
        })
    }

    /// Generates up to `max_symbols` symbols by feeding a deterministic SplitMix64 random
    /// bitstream (seeded by `seed`) into the Markov prefix-free decoder.
    pub fn generate_symbols(
        &self,
        max_symbols: usize,
        seed: u64,
        stop_on_eos: bool,
    ) -> Result<GeneratedOutput, CodecError> {
        // Allocate generous random bytes (~32 bits/symbol + safety margin for sparse/Gilbert-Moore trees).
        let byte_len = max_symbols.saturating_mul(4).saturating_add(128).max(256);
        let mut rng_state = seed;
        let mut random_bytes = Vec::with_capacity(byte_len);
        while random_bytes.len() < byte_len {
            rng_state = rng_state.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = rng_state;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            let word = z ^ (z >> 31);
            let take = (byte_len - random_bytes.len()).min(8);
            random_bytes.extend_from_slice(&word.to_be_bytes()[..take]);
        }
        self.generate_symbols_from_bytes(&random_bytes, max_symbols, stop_on_eos)
    }

    /// Generates raw bytes (`Bytes` alphabet) or UTF-8 encoded text (`Utf8` alphabet)
    /// by decoding a deterministic random bitstream seeded by `seed`.
    pub fn generate_bytes(
        &self,
        max_symbols: usize,
        seed: u64,
        stop_on_eos: bool,
    ) -> Result<(Vec<u8>, GeneratedOutput), CodecError> {
        let gen = self.generate_symbols(max_symbols, seed, stop_on_eos)?;
        let out = match self.alphabet {
            AlphabetKind::Bytes => gen.symbols.iter().map(|&s| s as u8).collect(),
            AlphabetKind::Utf8 => {
                let mut s = String::with_capacity(gen.symbols.len());
                for &cp in &gen.symbols {
                    if let Some(ch) = char::from_u32(cp) {
                        s.push(ch);
                    }
                }
                s.into_bytes()
            }
            AlphabetKind::Tokens { vocab_size } if vocab_size <= 256 => {
                gen.symbols.iter().map(|&s| s as u8).collect()
            }
            AlphabetKind::Tokens { .. } => {
                return Err(CodecError::InvalidConfig(
                    "generate_bytes requires Bytes, ASCII, Utf8, or Words alphabet",
                ));
            }
            AlphabetKind::Words { .. } => {
                let dict = self.word_dict.as_ref().ok_or(CodecError::InvalidConfig(
                    "Words codec missing embedded dictionary",
                ))?;
                let mut bytes = Vec::with_capacity(gen.symbols.len() * 5);
                for &sym in &gen.symbols {
                    if let Some(w) = dict.word_bytes(sym) {
                        bytes.extend_from_slice(w);
                    }
                }
                bytes
            }
        };
        Ok((out, gen))
    }
}

/// Output of generative decoding from a random bitstream.
#[derive(Debug, Clone)]
pub struct GeneratedOutput {
    /// Decoded symbol sequence sampled from the codec.
    pub symbols: Vec<u32>,
    /// Exact random bytes consumed by the decoder (MSB-first).
    pub random_bytes: Vec<u8>,
    /// Exact number of random bits consumed.
    pub bits_consumed: usize,
    /// `true` if generation stopped early upon decoding `EOS`.
    pub hit_eos: bool,
}

/// Direct transcoder between any two static `PrefixCode` implementations.
pub struct Transcoder<Src: PrefixCode, Dst: PrefixCode> {
    pub src: Src,
    pub dst: Dst,
}

impl<Src: PrefixCode, Dst: PrefixCode> Transcoder<Src, Dst> {
    pub fn new(src: Src, dst: Dst) -> Self {
        Self { src, dst }
    }

    /// Transcodes all symbols from `input` until source exhaustion, returning `(output, symbol_count)`.
    pub fn transcode_all(&self, input: &[u8]) -> Result<(Vec<u8>, usize), CodecError> {
        let mut reader = BitReader::new(input);
        let mut writer = BitWriter::with_capacity(input.len());
        let mut count = 0usize;
        while let Some(sym) = self.src.decode_symbol(&mut reader)? {
            self.dst.encode_symbol(sym, &mut writer)?;
            count += 1;
        }
        Ok((writer.finish(), count))
    }

    /// Transcodes exactly `count` symbols from `input`.
    pub fn transcode_exact(&self, input: &[u8], count: usize) -> Result<Vec<u8>, CodecError> {
        let mut reader = BitReader::new(input);
        let mut writer = BitWriter::with_capacity(input.len());
        for _ in 0..count {
            let sym = self
                .src
                .decode_symbol(&mut reader)?
                .ok_or(CodecError::UnexpectedEof)?;
            self.dst.encode_symbol(sym, &mut writer)?;
        }
        Ok(writer.finish())
    }
}

fn find_interval(intervals: &[IntervalEntry], sym: u32) -> Option<IntervalEntry> {
    let idx = intervals.partition_point(|iv| iv.end < sym);
    if idx < intervals.len() && intervals[idx].start <= sym && sym <= intervals[idx].end {
        Some(intervals[idx])
    } else {
        None
    }
}

fn build_compiled_state(
    codebook: Codebook,
    mut transitions: Vec<(u32, u32)>,
    single_sym_states: &[(u32, u32)],
    alphabet: AlphabetKind,
    root_bits: u8,
) -> Result<CompiledState, CodecError> {
    transitions.sort_unstable();

    let next_for = |sym: u32| -> u32 {
        if let Ok(idx) = transitions.binary_search_by_key(&sym, |&(s, _)| s) {
            return transitions[idx].1;
        }
        if let Ok(idx) = single_sym_states.binary_search_by_key(&sym, |&(s, _)| s) {
            return single_sym_states[idx].1;
        }
        0
    };

    let is_dense_bytes = alphabet == AlphabetKind::Bytes;
    let mut dense_encode = if is_dense_bytes {
        Some(vec![EncodeEntry::default(); 256])
    } else {
        None
    };
    let mut sparse_encode: Vec<(u32, EncodeEntry)> = Vec::new();
    let mut eos = None;
    let mut escape = None;
    let mut intervals: Vec<IntervalEntry> = Vec::new();

    // Build flat (cw, action) list for decode table construction
    let mut decode_items: Vec<(Codeword, DecodeAction)> = Vec::with_capacity(codebook.entries.len());

    for &(leaf, cw) in &codebook.entries {
        match leaf {
            CodeLeaf::Eos => {
                eos = Some(cw);
                decode_items.push((cw, DecodeAction::Eos));
            }
            CodeLeaf::Escape => {
                escape = Some(cw);
                decode_items.push((cw, DecodeAction::Escape));
            }
            CodeLeaf::Symbol(sym) => {
                let next_state = next_for(sym);
                let entry = EncodeEntry {
                    bits: cw.bits,
                    next_state,
                    len: cw.len,
                };
                if let Some(ref mut dense) = dense_encode {
                    if (sym as usize) < 256 {
                        dense[sym as usize] = entry;
                    }
                } else {
                    sparse_encode.push((sym, entry));
                }
                decode_items.push((cw, DecodeAction::Symbol { sym, next_state }));
            }
            CodeLeaf::Interval { start, end } => {
                let span = (end as u64) - (start as u64) + 1;
                let offset_bits = bits_needed(span);
                intervals.push(IntervalEntry {
                    start,
                    end,
                    cw,
                    offset_bits,
                });
                decode_items.push((cw, DecodeAction::Interval { start, offset_bits }));
            }
        }
    }

    sparse_encode.sort_unstable_by_key(|&(s, _)| s);
    intervals.sort_unstable_by_key(|iv| iv.start);

    let mut decode_sub = Vec::new();
    let decode_root = build_decode_level(&decode_items, root_bits, &mut decode_sub);

    Ok(CompiledState {
        codebook,
        dense_encode,
        sparse_encode,
        eos,
        escape,
        intervals,
        transitions,
        root_bits,
        decode_root,
        decode_sub,
    })
}

/// Recursively builds a multi-bit decode lookup table (up to `level_bits` per level).
fn build_decode_level(
    items: &[(Codeword, DecodeAction)],
    level_bits: u8,
    subtables: &mut Vec<DecodeEntry>,
) -> Vec<DecodeEntry> {
    let table_size = 1usize << level_bits;
    let mut table = vec![DecodeEntry::default(); table_size];
    let mut overflow: Vec<(usize, Vec<(Codeword, DecodeAction)>)> = Vec::new();

    for &(cw, action) in items {
        if cw.len <= level_bits {
            let shift = level_bits - cw.len;
            let base = (cw.bits as usize) << shift;
            let count = 1usize << shift;
            let entry = DecodeEntry {
                len: cw.len,
                action,
            };
            for slot in &mut table[base..base + count] {
                *slot = entry;
            }
        } else {
            let rem_len = cw.len - level_bits;
            let prefix = (cw.bits >> rem_len) as usize;
            let suffix_mask = (1u32 << rem_len) - 1;
            let suffix = Codeword {
                bits: cw.bits & suffix_mask,
                len: rem_len,
            };
            if let Some(group) = overflow.iter_mut().find(|(p, _)| *p == prefix) {
                group.1.push((suffix, action));
            } else {
                overflow.push((prefix, vec![(suffix, action)]));
            }
        }
    }

    for (prefix, group) in overflow {
        let max_rem = group.iter().map(|&(cw, _)| cw.len).max().unwrap_or(1);
        let sub_bits = max_rem.min(8);
        let sub_table = build_decode_level(&group, sub_bits, subtables);
        let offset = subtables.len() as u32;
        subtables.extend_from_slice(&sub_table);
        table[prefix] = DecodeEntry {
            len: level_bits,
            action: DecodeAction::Subtable {
                offset,
                bits: sub_bits,
            },
        };
    }

    table
}
