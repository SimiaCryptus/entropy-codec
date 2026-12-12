use crate::bits::{BitReader, BitWriter, SliceBitWriter};
use crate::error::CodecError;
use alloc::collections::BTreeMap;
use alloc::string::String;
use alloc::vec::Vec;

/// Identifies the built-in alphabet/source encoding of a codec.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AlphabetKind {
    /// Raw 8-bit bytes (`0..=255`).
    Bytes,
    /// Unicode scalar values (`0..=0x10FFFF`) encoded as UTF-8.
    Utf8,
    /// Fixed-width unsigned token IDs (`0..vocab_size`, e.g., LLM tokenizers).
    Tokens { vocab_size: u32 },
    /// Prefix-free word tokens (`W^k D | W^L`) over an open-ended sparse dictionary domain.
    ///
    /// Frequent words are aliased to compact dictionary symbol IDs (`0..vocab_size`), while
    /// out-of-vocabulary or pruned words fall back via `CodeLeaf::Escape` + raw prefix-free
    /// word encoding.
    Words { vocab_size: u32 },
}

impl AlphabetKind {
    /// Maximum valid symbol value (inclusive) in this alphabet.
    #[inline]
    pub fn max_symbol(&self) -> u32 {
        match *self {
            AlphabetKind::Bytes => 255,
            AlphabetKind::Utf8 => 0x10_FFFF,
            AlphabetKind::Tokens { vocab_size } | AlphabetKind::Words { vocab_size } => {
                vocab_size.saturating_sub(1)
            }
        }
    }

    /// Number of bits required to represent any raw symbol in big-endian fixed width.
    #[inline]
    pub fn raw_bits(&self) -> u8 {
        bits_needed(self.max_symbol() as u64 + 1)
    }

    /// Encodes a raw fallback symbol into a `BitWriter` (preserving order for `Bytes`, `Utf8`, `Tokens`).
    pub fn encode_raw_symbol(&self, sym: u32, out: &mut BitWriter) -> Result<(), CodecError> {
        match *self {
            AlphabetKind::Bytes => {
                if sym > 255 {
                    return Err(CodecError::InvalidSymbol(sym));
                }
                out.write_byte(sym as u8);
                Ok(())
            }
            AlphabetKind::Utf8 => Utf8Code.encode_symbol(sym, out),
            AlphabetKind::Tokens { vocab_size } | AlphabetKind::Words { vocab_size } => {
                if sym >= vocab_size {
                    return Err(CodecError::InvalidSymbol(sym));
                }
                let bits = bits_needed(vocab_size as u64);
                out.write_bits(sym, bits);
                Ok(())
            }
        }
    }

    /// Encodes a raw fallback symbol into a `SliceBitWriter`.
    pub fn encode_raw_symbol_slice(
        &self,
        sym: u32,
        out: &mut SliceBitWriter<'_>,
    ) -> Result<(), CodecError> {
        match *self {
            AlphabetKind::Bytes => {
                if sym > 255 {
                    return Err(CodecError::InvalidSymbol(sym));
                }
                out.write_byte(sym as u8)
            }
            AlphabetKind::Utf8 => Utf8Code.encode_symbol_slice(sym, out),
            AlphabetKind::Tokens { vocab_size } | AlphabetKind::Words { vocab_size } => {
                if sym >= vocab_size {
                    return Err(CodecError::InvalidSymbol(sym));
                }
                let bits = bits_needed(vocab_size as u64);
                out.write_bits(sym, bits)
            }
        }
    }

    /// Decodes a raw fallback symbol from a `BitReader`.
    pub fn decode_raw_symbol(&self, inp: &mut BitReader<'_>) -> Result<u32, CodecError> {
        match *self {
            AlphabetKind::Bytes => Ok(inp.read_byte()? as u32),
            AlphabetKind::Utf8 => Utf8Code
                .decode_symbol(inp)?
                .ok_or(CodecError::UnexpectedEof),
            AlphabetKind::Tokens { vocab_size } | AlphabetKind::Words { vocab_size } => {
                let bits = bits_needed(vocab_size as u64);
                let sym = inp.read_bits(bits)?;
                if sym >= vocab_size {
                    return Err(CodecError::InvalidSymbol(sym));
                }
                Ok(sym)
            }
        }
    }
}

/// Minimum number of bits needed to represent `count` distinct values (`0..count`).
#[inline]
pub fn bits_needed(count: u64) -> u8 {
    if count <= 1 {
        return 0;
    }
    (64 - (count - 1).leading_zeros()) as u8
}

/// A prefix-free code mapping symbols (`u32`) to and from an MSB-first bitstream.
pub trait PrefixCode {
    /// Maximum symbol ID supported (inclusive).
    fn max_symbol(&self) -> u32;

    /// Encodes one symbol into a `BitWriter`.
    fn encode_symbol(&self, sym: u32, out: &mut BitWriter) -> Result<(), CodecError>;

    /// Encodes one symbol into a zero-allocation `SliceBitWriter`.
    fn encode_symbol_slice(&self, sym: u32, out: &mut SliceBitWriter<'_>)
        -> Result<(), CodecError>;

    /// Decodes the next symbol from `inp`. Returns `Ok(None)` cleanly if `inp` is exhausted at a symbol boundary.
    fn decode_symbol(&self, inp: &mut BitReader<'_>) -> Result<Option<u32>, CodecError>;
}

/// 8-bit fixed-width byte prefix-free code (`0..=255`).
#[derive(Debug, Clone, Copy, Default)]
pub struct ByteCode;

impl PrefixCode for ByteCode {
    #[inline]
    fn max_symbol(&self) -> u32 {
        255
    }

    #[inline]
    fn encode_symbol(&self, sym: u32, out: &mut BitWriter) -> Result<(), CodecError> {
        if sym > 255 {
            return Err(CodecError::InvalidSymbol(sym));
        }
        out.write_byte(sym as u8);
        Ok(())
    }

    #[inline]
    fn encode_symbol_slice(
        &self,
        sym: u32,
        out: &mut SliceBitWriter<'_>,
    ) -> Result<(), CodecError> {
        if sym > 255 {
            return Err(CodecError::InvalidSymbol(sym));
        }
        out.write_byte(sym as u8)
    }

    #[inline]
    fn decode_symbol(&self, inp: &mut BitReader<'_>) -> Result<Option<u32>, CodecError> {
        if inp.bits_remaining() < 8 {
            return Ok(None);
        }
        Ok(Some(inp.read_byte()? as u32))
    }
}

/// Standard UTF-8 prefix-free, sort-preserving code over Unicode scalar values (`char as u32`).
#[derive(Debug, Clone, Copy, Default)]
pub struct Utf8Code;

impl PrefixCode for Utf8Code {
    #[inline]
    fn max_symbol(&self) -> u32 {
        0x10_FFFF
    }

    fn encode_symbol(&self, sym: u32, out: &mut BitWriter) -> Result<(), CodecError> {
        let ch = char::from_u32(sym).ok_or(CodecError::InvalidUtf8)?;
        let mut buf = [0u8; 4];
        for &b in ch.encode_utf8(&mut buf).as_bytes() {
            out.write_byte(b);
        }
        Ok(())
    }

    fn encode_symbol_slice(
        &self,
        sym: u32,
        out: &mut SliceBitWriter<'_>,
    ) -> Result<(), CodecError> {
        let ch = char::from_u32(sym).ok_or(CodecError::InvalidUtf8)?;
        let mut buf = [0u8; 4];
        for &b in ch.encode_utf8(&mut buf).as_bytes() {
            out.write_byte(b)?;
        }
        Ok(())
    }

    fn decode_symbol(&self, inp: &mut BitReader<'_>) -> Result<Option<u32>, CodecError> {
        if inp.bits_remaining() < 8 {
            return Ok(None);
        }
        let b0 = inp.read_byte()?;
        let (expected_len, mut cp) = if b0 < 0x80 {
            return Ok(Some(b0 as u32));
        } else if (b0 & 0xE0) == 0xC0 {
            (2, (b0 & 0x1F) as u32)
        } else if (b0 & 0xF0) == 0xE0 {
            (3, (b0 & 0x0F) as u32)
        } else if (b0 & 0xF8) == 0xF0 {
            (4, (b0 & 0x07) as u32)
        } else {
            return Err(CodecError::InvalidUtf8);
        };

        for _ in 1..expected_len {
            let bx = inp.read_byte()?;
            if (bx & 0xC0) != 0x80 {
                return Err(CodecError::InvalidUtf8);
            }
            cp = (cp << 6) | ((bx & 0x3F) as u32);
        }

        // Reject overlong encodings and surrogates
        let min_cp = match expected_len {
            2 => 0x80,
            3 => 0x800,
            4 => 0x10000,
            _ => unreachable!(),
        };
        if cp < min_cp || char::from_u32(cp).is_none() {
            return Err(CodecError::InvalidUtf8);
        }
        Ok(Some(cp))
    }
}

/// Fixed-width `bits`-wide prefix-free code (e.g., 16-bit or 17-bit LLM token IDs).
#[derive(Debug, Clone, Copy)]
pub struct FixedWidthCode {
    bits: u8,
    vocab_size: u32,
}

impl FixedWidthCode {
    pub fn new(vocab_size: u32) -> Result<Self, CodecError> {
        if vocab_size == 0 {
            return Err(CodecError::InvalidConfig("vocab_size must be > 0"));
        }
        let bits = bits_needed(vocab_size as u64).max(1);
        Ok(Self { bits, vocab_size })
    }

    pub fn with_bits(bits: u8) -> Result<Self, CodecError> {
        if bits == 0 || bits > 31 {
            return Err(CodecError::InvalidConfig("bits must be in 1..=31"));
        }
        Ok(Self {
            bits,
            vocab_size: 1u32 << bits,
        })
    }

    #[inline]
    pub fn bits(&self) -> u8 {
        self.bits
    }
}

impl PrefixCode for FixedWidthCode {
    #[inline]
    fn max_symbol(&self) -> u32 {
        self.vocab_size - 1
    }

    #[inline]
    fn encode_symbol(&self, sym: u32, out: &mut BitWriter) -> Result<(), CodecError> {
        if sym >= self.vocab_size {
            return Err(CodecError::InvalidSymbol(sym));
        }
        out.write_bits(sym, self.bits);
        Ok(())
    }

    #[inline]
    fn encode_symbol_slice(
        &self,
        sym: u32,
        out: &mut SliceBitWriter<'_>,
    ) -> Result<(), CodecError> {
        if sym >= self.vocab_size {
            return Err(CodecError::InvalidSymbol(sym));
        }
        out.write_bits(sym, self.bits)
    }

    #[inline]
    fn decode_symbol(&self, inp: &mut BitReader<'_>) -> Result<Option<u32>, CodecError> {
        if inp.bits_remaining() < self.bits as usize {
            return Ok(None);
        }
        let sym = inp.read_bits(self.bits)?;
        if sym >= self.vocab_size {
            return Err(CodecError::InvalidSymbol(sym));
        }
        Ok(Some(sym))
    }
}

/// LEB128-style 7-bit continuation varint prefix-free code for arbitrary `u32` IDs.
#[derive(Debug, Clone, Copy, Default)]
pub struct VarIntCode;

impl PrefixCode for VarIntCode {
    #[inline]
    fn max_symbol(&self) -> u32 {
        u32::MAX
    }

    fn encode_symbol(&self, mut sym: u32, out: &mut BitWriter) -> Result<(), CodecError> {
        loop {
            let mut byte = (sym & 0x7F) as u8;
            sym >>= 7;
            if sym != 0 {
                byte |= 0x80;
            }
            out.write_byte(byte);
            if sym == 0 {
                break;
            }
        }
        Ok(())
    }

    fn encode_symbol_slice(
        &self,
        mut sym: u32,
        out: &mut SliceBitWriter<'_>,
    ) -> Result<(), CodecError> {
        loop {
            let mut byte = (sym & 0x7F) as u8;
            sym >>= 7;
            if sym != 0 {
                byte |= 0x80;
            }
            out.write_byte(byte)?;
            if sym == 0 {
                break;
            }
        }
        Ok(())
    }

    fn decode_symbol(&self, inp: &mut BitReader<'_>) -> Result<Option<u32>, CodecError> {
        if inp.bits_remaining() < 8 {
            return Ok(None);
        }
        let mut result = 0u32;
        let mut shift = 0u32;
        loop {
            let byte = inp.read_byte()?;
            if shift >= 32 {
                return Err(CodecError::InvalidCodeword);
            }
            result |= ((byte & 0x7F) as u32) << shift;
            if (byte & 0x80) == 0 {
                return Ok(Some(result));
            }
            shift += 7;
        }
    }
}

/// Abstract tokenizer interface for mapping text/bytes to and from LLM token ID streams.
pub trait Tokenizer {
    /// Total vocabulary size (`0..vocab_size()`).
    fn vocab_size(&self) -> u32;
    /// Encodes a UTF-8 string into a sequence of token IDs.
    fn tokenize(&self, text: &str) -> Vec<u32>;
    /// Decodes a sequence of token IDs back into a string.
    fn detokenize(&self, tokens: &[u32]) -> Result<String, CodecError>;
}

/// Lightweight, self-contained Byte-Pair Encoding (BPE) tokenizer usable in `no_std`.
///
/// Base tokens `0..=255` are raw bytes; merged tokens `256..vocab_size` are learned byte pairs.
#[derive(Debug, Clone)]
pub struct ByteBpeTokenizer {
    /// Merge rules: `merges[i]` merges `(left, right)` into token ID `256 + i`.
    merges: Vec<(u32, u32)>,
    /// Expanded byte representation of each token ID.
    vocab: Vec<Vec<u8>>,
}

impl ByteBpeTokenizer {
    /// Trains a byte-level BPE tokenizer on `corpus` up to `target_vocab_size` (>= 256).
    pub fn train(corpus: &[u8], target_vocab_size: u32) -> Self {
        let mut vocab: Vec<Vec<u8>> = (0..=255u8).map(|b| alloc::vec![b]).collect();
        let mut merges = Vec::new();
        let mut seq: Vec<u32> = corpus.iter().map(|&b| b as u32).collect();

        while (vocab.len() as u32) < target_vocab_size && seq.len() >= 2 {
            let mut pair_counts: BTreeMap<(u32, u32), u64> = BTreeMap::new();
            for w in seq.windows(2) {
                *pair_counts.entry((w[0], w[1])).or_insert(0) += 1;
            }
            let best = pair_counts.into_iter().max_by_key(|&(_, count)| count);
            let Some(((a, b), count)) = best else {
                break;
            };
            if count < 2 {
                break;
            }
            let new_id = vocab.len() as u32;
            let mut bytes = vocab[a as usize].clone();
            bytes.extend_from_slice(&vocab[b as usize]);
            vocab.push(bytes);
            merges.push((a, b));

            // Apply merge across sequence
            let mut next_seq = Vec::with_capacity(seq.len());
            let mut i = 0;
            while i < seq.len() {
                if i + 1 < seq.len() && seq[i] == a && seq[i + 1] == b {
                    next_seq.push(new_id);
                    i += 2;
                } else {
                    next_seq.push(seq[i]);
                    i += 1;
                }
            }
            seq = next_seq;
        }

        Self { merges, vocab }
    }

    /// Reconstructs a `ByteBpeTokenizer` from a list of `(left, right)` merge rules.
    pub fn from_merges(merges: &[(u32, u32)]) -> Result<Self, CodecError> {
        let mut vocab: Vec<Vec<u8>> = (0..=255u8).map(|b| alloc::vec![b]).collect();
        for &(a, b) in merges {
            if (a as usize) >= vocab.len() || (b as usize) >= vocab.len() {
                return Err(CodecError::InvalidConfig(
                    "BPE merge references unknown token ID",
                ));
            }
            let mut bytes = vocab[a as usize].clone();
            bytes.extend_from_slice(&vocab[b as usize]);
            vocab.push(bytes);
        }
        Ok(Self {
            merges: merges.to_vec(),
            vocab,
        })
    }

    /// Encodes arbitrary bytes into BPE token IDs.
    pub fn encode_bytes(&self, input: &[u8]) -> Vec<u32> {
        let mut seq: Vec<u32> = input.iter().map(|&b| b as u32).collect();
        for (idx, &(a, b)) in self.merges.iter().enumerate() {
            let new_id = 256 + idx as u32;
            let mut i = 0;
            let mut write = 0;
            while i < seq.len() {
                if i + 1 < seq.len() && seq[i] == a && seq[i + 1] == b {
                    seq[write] = new_id;
                    i += 2;
                } else {
                    seq[write] = seq[i];
                    i += 1;
                }
                write += 1;
            }
            seq.truncate(write);
        }
        seq
    }

    /// Decodes BPE token IDs back into exact original bytes.
    pub fn decode_bytes(&self, tokens: &[u32]) -> Result<Vec<u8>, CodecError> {
        let mut out = Vec::new();
        for &tok in tokens {
            let bytes = self
                .vocab
                .get(tok as usize)
                .ok_or(CodecError::InvalidSymbol(tok))?;
            out.extend_from_slice(bytes);
        }
        Ok(out)
    }

    pub fn merges(&self) -> &[(u32, u32)] {
        &self.merges
    }
}

impl Tokenizer for ByteBpeTokenizer {
    fn vocab_size(&self) -> u32 {
        self.vocab.len() as u32
    }

    fn tokenize(&self, text: &str) -> Vec<u32> {
        self.encode_bytes(text.as_bytes())
    }

    fn detokenize(&self, tokens: &[u32]) -> Result<String, CodecError> {
        let bytes = self.decode_bytes(tokens)?;
        String::from_utf8(bytes).map_err(|_| CodecError::InvalidUtf8)
    }
}

/// Arbitrary user-defined static prefix-free code backed by a binary decode trie.
#[derive(Debug, Clone)]
pub struct StaticPrefixCode {
    encode_map: BTreeMap<u32, (u32, u8)>,
    trie: Vec<TrieNode>,
    max_sym: u32,
}

#[derive(Debug, Clone, Copy, Default)]
struct TrieNode {
    child: [u32; 2],
    symbol: Option<u32>,
}

impl StaticPrefixCode {
    /// Constructs a validated prefix-free code from `(symbol, codeword_bits, bit_len)` tuples.
    pub fn new(entries: &[(u32, u32, u8)]) -> Result<Self, CodecError> {
        if entries.is_empty() {
            return Err(CodecError::EmptyModel);
        }
        let mut encode_map = BTreeMap::new();
        let mut trie = alloc::vec![TrieNode::default()];
        let mut max_sym = 0u32;

        for &(sym, bits, len) in entries {
            if len == 0 || len > 32 {
                return Err(CodecError::InvalidConfig(
                    "codeword length must be in 1..=32",
                ));
            }
            if encode_map.insert(sym, (bits, len)).is_some() {
                return Err(CodecError::InvalidConfig("duplicate symbol in static code"));
            }
            max_sym = max_sym.max(sym);

            let mut node = 0usize;
            for shift in (0..len).rev() {
                if trie[node].symbol.is_some() {
                    return Err(CodecError::InvalidConfig("code is not prefix-free"));
                }
                let bit = ((bits >> shift) & 1) as usize;
                let next = trie[node].child[bit] as usize;
                if next == 0 {
                    let new_idx = trie.len() as u32;
                    trie.push(TrieNode::default());
                    trie[node].child[bit] = new_idx;
                    node = new_idx as usize;
                } else {
                    node = next;
                }
            }
            if trie[node].symbol.is_some() || trie[node].child[0] != 0 || trie[node].child[1] != 0 {
                return Err(CodecError::InvalidConfig("code is not prefix-free"));
            }
            trie[node].symbol = Some(sym);
        }

        Ok(Self {
            encode_map,
            trie,
            max_sym,
        })
    }
}

impl PrefixCode for StaticPrefixCode {
    fn max_symbol(&self) -> u32 {
        self.max_sym
    }

    fn encode_symbol(&self, sym: u32, out: &mut BitWriter) -> Result<(), CodecError> {
        let &(bits, len) = self
            .encode_map
            .get(&sym)
            .ok_or(CodecError::InvalidSymbol(sym))?;
        out.write_bits(bits, len);
        Ok(())
    }

    fn encode_symbol_slice(
        &self,
        sym: u32,
        out: &mut SliceBitWriter<'_>,
    ) -> Result<(), CodecError> {
        let &(bits, len) = self
            .encode_map
            .get(&sym)
            .ok_or(CodecError::InvalidSymbol(sym))?;
        out.write_bits(bits, len)
    }

    fn decode_symbol(&self, inp: &mut BitReader<'_>) -> Result<Option<u32>, CodecError> {
        if inp.bits_remaining() == 0 {
            return Ok(None);
        }
        let mut node = 0usize;
        loop {
            if let Some(sym) = self.trie[node].symbol {
                return Ok(Some(sym));
            }
            let bit = inp.read_bit()? as usize;
            let next = self.trie[node].child[bit] as usize;
            if next == 0 {
                return Err(CodecError::InvalidCodeword);
            }
            node = next;
        }
    }
}

/// Maximum byte length of a single prefix-free word token (`W^k D` for `k < 32`, or `W^32`).
pub const MAX_WORD_LEN: usize = 32;

/// Sentinel symbol ID used during Markov training to track out-of-vocabulary (OOV) word
/// frequencies so `CodeLeaf::Escape` receives its exact empirical probability.
pub const OOV_WORD_SYM: u32 = u32::MAX;

/// Returns `true` if `b` is a word-body byte (`[0-9A-Za-z]` or UTF-8 multibyte `>= 0x80`).
#[inline]
pub const fn is_word_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b >= 0x80
}

/// Returns `true` if `b` is a word-terminating delimiter byte (ASCII whitespace, punctuation, or control).
#[inline]
pub const fn is_delim_byte(b: u8) -> bool {
    !is_word_byte(b)
}

/// Returns `true` if `word` is a complete, self-delimiting codeword in
/// $\mathcal{W} = \{ W^k D \mid 0 \le k < \text{MAX\_WORD\_LEN} \} \cup \{ W^{\text{MAX\_WORD\_LEN}} \}$.
#[inline]
pub fn is_prefix_free_word(word: &[u8]) -> bool {
    !word.is_empty()
        && word.len() <= MAX_WORD_LEN
        && (word.len() == MAX_WORD_LEN || is_delim_byte(word[word.len() - 1]))
}

/// Zero-allocation iterator partitioning an arbitrary byte slice into prefix-free word slices.
///
/// Every emitted slice (except possibly a trailing `W^k` at EOF with `1 <= k < MAX_WORD_LEN`)
/// belongs to the complete prefix-free code $\mathcal{W} = \{ W^k D \mid 0 \le k < 32 \} \cup \{ W^{32} \}$.
/// Concatenating all yielded slices reproduces the original byte slice identically.
#[derive(Debug, Clone)]
pub struct WordSlices<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> WordSlices<'a> {
    #[inline]
    pub fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }
}

impl<'a> Iterator for WordSlices<'a> {
    type Item = &'a [u8];

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        if self.pos >= self.data.len() {
            return None;
        }
        let start = self.pos;
        let limit = (start + MAX_WORD_LEN).min(self.data.len());
        while self.pos < limit {
            let b = self.data[self.pos];
            self.pos += 1;
            if is_delim_byte(b) {
                break;
            }
        }
        Some(&self.data[start..self.pos])
    }
}

/// Segments an arbitrary byte slice into prefix-free word slices (`W^k D | W^32`, plus optional EOF `W^k`).
pub fn segment_words(input: &[u8]) -> Vec<&[u8]> {
    WordSlices::new(input).collect()
}

/// Bit length required to emit a raw escaped word into a bitstream.
#[inline]
pub fn raw_word_bit_len(word: &[u8]) -> usize {
    if is_prefix_free_word(word) {
        1 + word.len() * 8
    } else {
        1 + 5 + word.len() * 8
    }
}

/// Encodes a raw (escaped/OOV) word into a `BitWriter` using prefix-free self-delimiting framing.
///
/// - Bit `0`: self-delimiting word in $\mathcal{W}$ (`W^k D` or `W^32`), written as raw bytes.
/// - Bit `1`: EOF-unterminated word `W^k` (`1 <= k < 32`), written as 5-bit `(k - 1)` + `k` bytes.
pub fn encode_raw_word_bits(word: &[u8], out: &mut BitWriter) -> Result<usize, CodecError> {
    if word.is_empty() || word.len() > MAX_WORD_LEN {
        return Err(CodecError::InvalidConfig("word length must be in 1..=32"));
    }
    if is_prefix_free_word(word) {
        out.write_bit(false);
        for &b in word {
            out.write_byte(b);
        }
        Ok(1 + word.len() * 8)
    } else {
        out.write_bit(true);
        out.write_bits((word.len() - 1) as u32, 5);
        for &b in word {
            out.write_byte(b);
        }
        Ok(1 + 5 + word.len() * 8)
    }
}

/// Encodes a raw (escaped/OOV) word into a zero-allocation `SliceBitWriter`.
pub fn encode_raw_word_slice(word: &[u8], out: &mut SliceBitWriter<'_>) -> Result<(), CodecError> {
    if word.is_empty() || word.len() > MAX_WORD_LEN {
        return Err(CodecError::InvalidConfig("word length must be in 1..=32"));
    }
    if is_prefix_free_word(word) {
        out.write_bits(0, 1)?;
        for &b in word {
            out.write_byte(b)?;
        }
    } else {
        out.write_bits(1, 1)?;
        out.write_bits((word.len() - 1) as u32, 5)?;
        for &b in word {
            out.write_byte(b)?;
        }
    }
    Ok(())
}

/// Decodes a raw (escaped/OOV) word from a `BitReader`.
pub fn decode_raw_word_bits(inp: &mut BitReader<'_>) -> Result<Vec<u8>, CodecError> {
    let is_unterminated = inp.read_bit()?;
    if is_unterminated {
        let len = (inp.read_bits(5)? as usize) + 1;
        if len > MAX_WORD_LEN {
            return Err(CodecError::InvalidCodeword);
        }
        let mut word = Vec::with_capacity(len);
        for _ in 0..len {
            word.push(inp.read_byte()?);
        }
        Ok(word)
    } else {
        let mut word = Vec::with_capacity(8);
        for _ in 0..MAX_WORD_LEN {
            let b = inp.read_byte()?;
            word.push(b);
            if is_delim_byte(b) {
                break;
            }
        }
        Ok(word)
    }
}

/// Frequent-word dictionary mapping common prefix-free words to compact symbol IDs (`0..vocab_size`).
///
/// Embedded directly inside `.ecdc` files when `AlphabetKind::Words` is used, enabling
/// self-contained frequent-word aliasing compression over an open-ended sparse code domain.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WordDictionary {
    /// Dictionary entries indexed by symbol ID `0..entries.len()`.
    entries: Vec<Vec<u8>>,
    /// Exact lookup table `word_bytes -> symbol_id`.
    lookup: BTreeMap<Vec<u8>, u32>,
}

impl WordDictionary {
    /// Trains a frequent-word dictionary from a single corpus byte slice.
    ///
    /// Retains up to `max_vocab` most frequent prefix-free words occurring at least `min_count`
    /// times (falling back to `min_count = 1` if no word meets `min_count`).
    pub fn train(corpus: &[u8], max_vocab: u32, min_count: u64) -> Self {
        Self::train_chunks(&[corpus], max_vocab, min_count)
    }

    /// Trains a frequent-word dictionary across multiple corpus chunks.
    pub fn train_chunks(chunks: &[&[u8]], max_vocab: u32, min_count: u64) -> Self {
        let mut counts: BTreeMap<&[u8], u64> = BTreeMap::new();
        for &chunk in chunks {
            for word in WordSlices::new(chunk) {
                *counts.entry(word).or_insert(0) += 1;
            }
        }

        let cap = max_vocab.max(1) as usize;
        let mut ranked: Vec<(&[u8], u64)> = counts
            .iter()
            .filter(|&(_, &c)| c >= min_count.max(1))
            .map(|(&w, &c)| (w, c))
            .collect();

        // Fallback for tiny corpora where no word repeats >= min_count
        if ranked.is_empty() && !counts.is_empty() {
            ranked = counts.into_iter().collect();
        }

        // Rank by descending frequency, then descending byte length (aliasing longer words saves more bits),
        // then lexicographically for determinism.
        ranked.sort_by(|a, b| {
            b.1.cmp(&a.1)
                .then_with(|| b.0.len().cmp(&a.0.len()))
                .then_with(|| a.0.cmp(b.0))
        });
        ranked.truncate(cap);

        let mut entries = Vec::with_capacity(ranked.len());
        let mut lookup = BTreeMap::new();
        for (idx, (word, _)) in ranked.into_iter().enumerate() {
            let owned = word.to_vec();
            lookup.insert(owned.clone(), idx as u32);
            entries.push(owned);
        }
        Self { entries, lookup }
    }

    /// Reconstructs and validates a `WordDictionary` from an ordered list of word byte strings.
    pub fn from_entries(entries: Vec<Vec<u8>>) -> Result<Self, CodecError> {
        let mut lookup = BTreeMap::new();
        for (idx, word) in entries.iter().enumerate() {
            if word.is_empty() || word.len() > MAX_WORD_LEN {
                return Err(CodecError::InvalidFormat(
                    "invalid word length in dictionary",
                ));
            }
            if lookup.insert(word.clone(), idx as u32).is_some() {
                return Err(CodecError::InvalidFormat(
                    "duplicate word entry in dictionary",
                ));
            }
        }
        Ok(Self { entries, lookup })
    }

    /// Number of frequent words in this dictionary (`0..vocab_size()`).
    #[inline]
    pub fn vocab_size(&self) -> u32 {
        self.entries.len() as u32
    }

    /// Returns all dictionary word entries in ID order.
    #[inline]
    pub fn entries(&self) -> &[Vec<u8>] {
        &self.entries
    }

    /// Returns the raw byte slice for dictionary symbol ID `id`.
    #[inline]
    pub fn word_bytes(&self, id: u32) -> Option<&[u8]> {
        self.entries.get(id as usize).map(|v| v.as_slice())
    }

    /// Looks up a prefix-free word slice in the dictionary.
    #[inline]
    pub fn lookup(&self, word: &[u8]) -> Option<u32> {
        self.lookup.get(word).copied()
    }

    /// Segments `input` into prefix-free words and maps them to symbol IDs
    /// (`0..vocab_size` for dictionary words, `OOV_WORD_SYM` for unseen words).
    pub fn encode_to_symbols(&self, input: &[u8]) -> Vec<u32> {
        WordSlices::new(input)
            .map(|w| self.lookup(w).unwrap_or(OOV_WORD_SYM))
            .collect()
    }

    /// Estimates the in-memory footprint (bytes) of this dictionary.
    pub fn memory_footprint_bytes(&self) -> usize {
        let entries_bytes: usize = self
            .entries
            .iter()
            .map(|w| core::mem::size_of::<Vec<u8>>() + w.len())
            .sum();
        // BTreeMap overhead + duplicated keys
        core::mem::size_of::<Self>() + entries_bytes * 2
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn utf8_prefix_code_roundtrip() {
        let text = "Hello, 世界! 🦀 αβγ";
        let mut w = BitWriter::new();
        for ch in text.chars() {
            Utf8Code.encode_symbol(ch as u32, &mut w).unwrap();
        }
        let bytes = w.finish();
        assert_eq!(bytes.as_slice(), text.as_bytes());

        let mut r = BitReader::new(&bytes);
        let mut decoded = String::new();
        while let Some(cp) = Utf8Code.decode_symbol(&mut r).unwrap() {
            decoded.push(char::from_u32(cp).unwrap());
        }
        assert_eq!(decoded, text);
    }

    #[test]
    fn bpe_tokenizer_roundtrip() {
        let corpus = b"banana bandana banana cabana banana";
        let bpe = ByteBpeTokenizer::train(corpus, 270);
        assert!(bpe.vocab_size() > 256);
        let toks = bpe.encode_bytes(corpus);
        assert!(toks.len() < corpus.len());
        let restored = bpe.decode_bytes(&toks).unwrap();
        assert_eq!(restored, corpus);
    }

    #[test]
    fn static_prefix_code_rejects_non_prefix_free() {
        assert!(StaticPrefixCode::new(&[(0, 0b0, 1), (1, 0b01, 2)]).is_err());
    }

    #[test]
    fn prefix_free_word_segmentation_and_raw_roundtrip() {
        let samples: &[&[u8]] = &[
            b"",
            b"the quick brown fox",
            b"the quick brown fox jumps over the lazy dog.\n",
            b"hello, world!  caf\xc3\xa9\x00binary",
            b"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa", // 40 word bytes (> MAX_WORD_LEN)
            b"   ...,,,!!!",
            b"eofword",
        ];
        for &sample in samples {
            let words = segment_words(sample);
            let rejoined: Vec<u8> = words.iter().flat_map(|w| w.iter().copied()).collect();
            assert_eq!(rejoined.as_slice(), sample);

            // Verify every non-final word is strictly in prefix-free set W^k D | W^32
            for w in words.iter().take(words.len().saturating_sub(1)) {
                assert!(
                    is_prefix_free_word(w),
                    "non-final word {:?} not prefix-free",
                    w
                );
            }

            // Round-trip raw word bit framing
            let mut bw = BitWriter::new();
            for w in &words {
                encode_raw_word_bits(w, &mut bw).unwrap();
            }
            let encoded = bw.finish();
            let mut br = BitReader::new(&encoded);
            let mut decoded = Vec::new();
            for _ in 0..words.len() {
                let dw = decode_raw_word_bits(&mut br).unwrap();
                decoded.extend_from_slice(&dw);
            }
            assert_eq!(decoded.as_slice(), sample);
        }
    }

    #[test]
    fn word_dictionary_trains_and_maps_oov() {
        let corpus = b"the cat sat on the mat and the cat ate the rat ";
        let dict = WordDictionary::train(corpus, 4, 2);
        assert!(dict.vocab_size() <= 4);
        assert!(dict.lookup(b"the ").is_some());
        assert!(dict.lookup(b"cat ").is_some());
        assert_eq!(dict.lookup(b"unicorn "), None);
        let syms = dict.encode_to_symbols(b"the unicorn ");
        assert_eq!(syms.len(), 2);
        assert_ne!(syms[0], OOV_WORD_SYM);
        assert_eq!(syms[1], OOV_WORD_SYM);
    }
}
