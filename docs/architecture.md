# Architecture, Algorithms & `.ecdc` Format

## 1. Generalized Prefix-Free Code Mapping

`entropy-codec` treats both inputs and outputs as **prefix-free codes** over an underlying ordered symbol alphabet $\Sigma \subseteq \mathbb{Z}_{\ge 0}$:

```
Source Bitstream (Code A) ──decode──► Symbol Stream (s₀, s₁, …) ──encode(sᵢ | cᵢ)──► Target Bitstream (Code B)
```

Built-in `PrefixCode` and source alphabet implementations:

- **`ByteCode`** (`AlphabetKind::Bytes`): 8-bit fixed-width bytes (`0..=255`).
- **`Utf8Code`** (`AlphabetKind::Utf8`): Standard UTF-8 (prefix-free and lexicographically order-preserving over Unicode scalar values `0..=0x10FFFF`).
- **`FixedWidthCode`** (`AlphabetKind::Tokens`): $b$-bit big-endian unsigned IDs (e.g., LLM token IDs / `ByteBpeTokenizer`).
- **Prefix-Free Word Code** (`AlphabetKind::Words`): Delimiter-terminated words over bytes:
  $$\mathcal{W} = \{ W^k D \mid 0 \le k < 32 \} \cup \{ W^{32} \}$$
  where $W$ is word-body bytes (`[0-9A-Za-z]` or UTF-8 multibyte $\ge \text{0x80}$) and $D = \Sigma \setminus W$ is ASCII whitespace, punctuation, and control bytes. Because $W \cap D = \emptyset$, no element of $\mathcal{W}$ is a prefix of another. Frequent words are aliased to compact dictionary symbol IDs (`0..vocab_size`) embedded directly in `.ecdc`, while out-of-vocabulary (OOV) or pruned words fall back via `CodeLeaf::Escape` plus a 1-bit self-delimiting/EOF-length raw word frame — turning a shallow ($n=1$ unigram or $n=2$ bigram) dictionary model into a lossless frequent-word aliasing compressor over an open-ended sparse code domain.
- **`VarIntCode`**: 7-bit continuation LEB128 varints.
- **`StaticPrefixCode`**: Arbitrary user-defined prefix-free code validated via a binary decode trie.

---

## 2. $n$-Gram Markov State Machine

A `MarkovTrainer` collects suffix-context frequency tables up to order $k = n - 1$:

- **State 0** is always the root (empty context `[]`).
- Up to `max_states - 1` non-empty contexts meeting `min_context_count` are retained in descending frequency order.
- **Deterministic Transitions**: `next_state(state, sym)` always transitions to the longest surviving suffix of `(context(state) + [sym])` of length $\le k$. Because transitions depend strictly on already-emitted symbols, encoder and decoder stay in exact lockstep with zero side-channel bits.

### Smoothing Strategies

- **`Laplace { alpha }`**: Adds `alpha` pseudo-counts to every symbol (dense bytes) or unseen gap.
- **`WittenBell`**: Interpolates each state's symbol counts with its backoff parent state and root state.
- **`EscapeBackoff`**: Retains observed symbols and allocates explicit escape/interval mass for unseen symbols.

---

## 3. Prefix-Free Code Compilers

### Length-Limited Canonical Huffman (Package-Merge)

Uses the exact **Package-Merge** algorithm (Larmore & Hirschberg) to compute optimal codeword lengths subject to $l_i \le L_{\max}$ (default $L_{\max} = 15$, configurable up to $24$), then assigns canonical MSB-first codewords sorted by `(len, leaf_index)`.

### Sort-Preserving Alphabetic Codes

Two alphabetic code builders are provided, both using pure integer arithmetic (`#![no_std]` safe):

1. **Garsia-Wachs** (`CodeStrategy::GarsiaWachs`): Computes the **optimal** alphabetic binary prefix-free tree in $O(m \log m)$, followed by bottom-up stack reconstruction of exact order-preserving codewords. When max depth exceeds $L_{\max}$, a binary-searched weight floor smoothly bounds depth $\le L_{\max}$ while preserving exact tree realizability.
2. **Gilbert-Moore** (`CodeStrategy::GilbertMoore`): Linear-time alphabetic code using cumulative probability midpoints in `u128` fixed-point arithmetic.

### Why Markov + Alphabetic Preserves Lexicographical Order

Let $x \ne y$ be two symbol sequences sharing a common prefix $p = s_0 \dots s_{j-1}$ and first differing at index $j$ with $x_j < y_j$ (treating `EOS` as strictly smaller than all symbols).

1. Starting from state `0`, both $x$ and $y$ follow the exact same deterministic transitions through prefix $p$ and arrive at the **same Markov state** $c_j$.
2. Both $x_j$ and $y_j$ are encoded using the **same alphabetic prefix-free tree** $T(c_j)$.
3. Because $T(c_j)$ is prefix-free and order-preserving, $\text{code}_{c_j}(x_j) <_{\text{lex}} \text{code}_{c_j}(y_j)$ and neither is a prefix of the other.
4. Thus their MSB-first bitstreams diverge at the first differing bit in the exact same order, unaffected by any subsequent symbols or trailing byte-alignment zero padding.

### Sort-Preserving Sparse Alphabets (UTF-8 & LLM Tokens)

For large alphabets (such as all $1{,}114{,}112$ Unicode scalar values), enumerating every symbol per state is impractical. In sort-preserving mode, `CompiledCodec` partitions `[0, max_symbol]` into frequent symbols interleaved with contiguous **unseen intervals** `[start, end]`:

- Every frequent symbol and every unseen interval becomes a leaf in the alphabetic tree in strictly ascending order.
- An unseen symbol $s \in [\text{start}, \text{end}]$ emits the interval's alphabetic codeword followed by $(s - \text{start})$ encoded in $\lceil \log_2(\text{end} - \text{start} + 1) \rceil$ big-endian bits.
- This preserves exact lexicographical order across the entire domain while keeping codebooks compact.

---

## 4. Integrated LZ77 Sliding-Window Compression

Because `entropy-codec` emits sub-byte bitstreams (prefix-free codewords or fractional arithmetic/range intervals), repeated substrings in the plaintext do not align to byte boundaries and have context-dependent bit encodings — making post-compression with byte-aligned tools like `deflate` ineffective.

To capture long-range repetitions without leaving the sub-byte bitstream, `CodecConfig::with_lz77(Lz77Config)` integrates a sliding-window LZ77 matcher **ahead of the entropy coder**:

- **Inline `CodeLeaf::Match` Sentinel**: Every Markov state allocates a `CodeLeaf::Match` leaf (~3% probability mass, costing < 0.05 bits/symbol on non-repetitive literals).
- **Adaptive Hash-Chain Matcher**: Uses a zero-allocation stack hash table (`256` entries) for small payloads (`<= 256` symbols) and a scaled hash-chain table (up to `32K` buckets, configurable `window_size` `64..=65536`, `max_chain` `1..=512`, and optional lazy matching) for large payloads.
- **Cost-Aware Match Selection**: Before emitting a match `(length, distance)`, the encoder compares `match_leaf_bits + match_params_bits` against the Markov literal cost of the matched slice. Unprofitable short matches (common in small payloads) are skipped automatically in favor of cheaper Markov literals.
- **Prefix-Free Match Parameters**: `length - min_match` uses a tiered unary-prefix + extra-bits code (`3..17` bits up to `4096` symbols); `distance - 1` uses log2-bucket + extra bits (`distance_bucket_bits + floor(log2(d))`). Both share the `LzBitSink`/`LzBitSource` abstraction across Huffman, Fuzzy Huffman, Garsia-Wachs, Gilbert-Moore, Arithmetic, and Range backends, and across Bytes, UTF-8, BPE Tokens, and Words.
- **Markov State Lockstep**: After emitting or decoding a match of length $L$, both encoder and decoder advance the Markov state over the matched symbols so subsequent literals retain full $n$-gram context.
- **Sort-Preservation Trade-Off**: Because backreferences depend on prior stream history, enabling LZ77 sets `is_sort_preserving() == false`.

---

## 5. High-Performance Runtime Tables

- **Encoding**:
  - Dense byte alphabets use a flat 256-entry `Vec<EncodeEntry>` per state (`bits: u32`, `next_state: u32`, `len: u8`) for $O(1)$ indexing.
  - Sparse alphabets use sorted `(symbol, EncodeEntry)` slices with binary search plus interval/escape fallback.
- **Decoding**:
  - Each state builds a multi-bit root lookup table of size $2^R$ (default $R = 8$, i.e., 256 entries).
  - Codewords with $\text{len} \le R$ decode in **one table lookup + one bit shift**.
  - Longer codewords dispatch to compact secondary subtables (recursively up to 8 bits per level), handling any $L_{\max} \le 24$ with bounded memory.
- **Zero-Allocation Hot Path**: `encode_bytes_into` and `decode_bytes_into_exact` operate directly on caller-provided `&mut [u8]` slices with zero heap allocations.

---

## 6. `.ecdc` Binary Format Specification (v1–v3)

All multi-byte integers are little-endian.

| Offset | Size     | Field                   | Description                                                                                                                                                                                    |
| ------ | -------- | ----------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 0      | 4        | `magic`                 | ASCII `"ECDC"`                                                                                                                                                                                 |
| 4      | 1        | `version`               | Format version (`1` prefix-free, `2` arithmetic/range/fuzzy, `3` neural)                                                                                                                       |
| 5      | 1        | `flags`                 | Bit 0: `EOS_DELIMITED`; Bits 1..2: Strategy (`0`=Huffman, `1`=GilbertMoore, `2`=GarsiaWachs); Bits 3..4: Alphabet (`0`=Bytes, `1`=Utf8, `2`=Tokens, `3`=Words); Bit 5 (`0x20`): `LZ77_ENABLED` |
| 6      | 1        | `order`                 | Markov order $k$                                                                                                                                                                               |
| 7      | 1        | `max_code_len`          | Max codeword length (`1..=24`)                                                                                                                                                                 |
| 8      | 1        | `root_bits`             | Root decode table width (`4..=12`)                                                                                                                                                             |
| 9      | 3        | `reserved`              | Zero bytes (v1); `[strategy_id, cdf_bits, 0]` (v2/v3)                                                                                                                                          |
| 12     | 4        | `vocab_size`            | Token or Word dictionary size (`0` for Bytes/Utf8)                                                                                                                                             |
| 16     | 4        | `num_states`            | Total Markov states ($\ge 1$)                                                                                                                                                                  |
| 20     | 4        | `single_sym_count`      | Number of 1-symbol fallback context mappings                                                                                                                                                   |
| 24     | 0 or 11  | `lz77_config`           | Present only when `flags & 0x20 != 0`: `(window_size: u32, min_match: u16, max_match: u16, max_chain: u16, lz_flags: u8)`                                                                      |
| …      | variable | `single_sym_states`     | `single_sym_count` pairs of `(sym: u32, state_id: u32)`                                                                                                                                        |
| …      | variable | `word_dictionary`       | Present only when Alphabet=`3` (`Words`): `vocab_size` entries of `(len: u8, bytes[len])`                                                                                                      |
| …      | variable | `states[0..num_states]` | Per-state leaf list (leaf tags: `0`=Eos, `1`=Symbol, `2`=Interval, `3`=Escape, `4`=Match) + transition list                                                                                    |
| EOF-4  | 4        | `crc32`                 | IEEE 802.3 CRC-32 checksum over all preceding bytes                                                                                                                                            |
