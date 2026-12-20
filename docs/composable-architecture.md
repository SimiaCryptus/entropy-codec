# Composable Strategy Architecture & Research Reference

`entropy-codec` (`ecdc`) is designed as an **orthogonal, zero-dependency, `#![no_std]`-core compression and information-theory framework**. Rather than coupling a single probability estimator to a single bit coder and container format, the system decomposes lossless coding into **eight composable strategy slots**.

Each slot defines a clean mathematical contract—mapping between bitstreams, symbol streams, probability distributions, and wire representations—so that researchers and systems engineers can mix and match strategies across the **compression ratio × throughput × model footprint × sort-preservation** Pareto frontier.

---

## 1. Overarching Pipeline & Strategy Decomposition

At its core, `entropy-codec` generalizes compression as a **context-conditioned mapping between prefix-free codes** over an ordered symbol alphabet $\Sigma \subseteq \mathbb{Z}_{\ge 0}$:

```mermaid
flowchart LR
    Raw["Raw Input<br/>(bytes / text / tokens)"] --> S1["1. Alphabet &amp; Tokenization<br/>AlphabetKind / PrefixCode"]
    S1 --> S3["3. Redundancy Transform<br/>Optional LZ77 Matcher"]
    S3 --> S2["2. Context &amp; Probability Model<br/>Markov / Neural / Adaptive"]
    S2 --> S4["4. Entropy Coding Engine<br/>CodeStrategy (7 backends)"]
    S4 --> S5["5. Stream Framing<br/>LengthDeclared / EosDelimited"]
    S5 --> S6["6. Meta-Codec Composition<br/>InterleavedCodec / MDL Bank"]
    S6 --> S7["7. Wire Presentation<br/>Binary / Hex / SortedBase64"]
    S7 --> S8["8. Container &amp; Runtime<br/>.ecdc / .ecic / .ecar / .sfx"]
```

### Design Invariants

1. **Deterministic Lockstep Synchronization**: Every stateful mechanism—Markov context transitions, neural context windows, adaptive Fenwick trees, LZ77 sliding-window history, and interleaved `Lockstep` context tracking—depends _strictly_ on already-emitted symbols. Encoder and decoder remain bit-synchronized with zero side-channel state bits.
2. **Cross-Platform Bit-Determinism**: All integer arithmetic (`u32`/`u64`/`u128`), PRNGs (`SplitMix64`), and even the neural backend's floating-point math (`exp_f32`, `sqrt_f32`, `tanh_f32`) are implemented in pure `#![no_std]` Rust (`core` + `alloc`). A model trained on native x86\_64 produces bit-identical quantized CDFs and lossless round-trips in browser WebAssembly (`ecdc.wasm`).
3. **Compile-Time Specialization**: Training (`MarkovTrainer`, `train_neural_model`, `WordDictionary::train`) is separated from runtime execution (`CompiledCodec`), which compiles models into cache-friendly flat lookup tables (8-byte `EncodeEntry` / `ArithEncodeEntry` structs and multi-bit root+subtable decode tables) with zero-allocation hot paths (`encode_bytes_into`, `decode_bytes_into_exact`).

---

## 2. Strategy Slot Compatibility & Orthogonality Matrix

Most slots compose freely, while a few have strict mathematical or structural invariants:

| Composition Pair                                                              | Compatibility                                        | Governing Invariant / Trade-off                                                                                    |
| ----------------------------------------------------------------------------- | ---------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------ |
| **Sort-Preserving `CodeStrategy`** + **`Lz77Config`**                         | Mutually exclusive for sort order                    | LZ77 backreferences depend on prior stream history, so enabling LZ77 sets `is_sort_preserving() == false`.         |
| **Sort-Preserving `CodeStrategy`** + **`Framing::EosDelimited`**              | Fully compatible (required for variable-length keys) | `CodeLeaf::Eos` is strictly smaller than all symbols (`Ord`), guaranteeing `prefix < prefix + suffix`.             |
| **Sort-Preserving `CodeStrategy`** + **`OutputFormat::SortedBase64` / `Hex`** | Order-isomorphic end-to-end                          | Both `Hex` and unpadded `SortedBase64` preserve unsigned lexicographical byte order.                               |
| **`AlphabetKind::Words`** + **Sort-Preserving `CodeStrategy`**                | Compiles, but non-order-preserving across OOV        | Frequent words map to dense IDs (`0..vocab_size`) while OOV words emit `CodeLeaf::Escape` + raw word framing.      |
| **`NeuralModel`** + **`Lz77Config`**                                          | Not combined                                         | Neural codecs emit v3 `.ecdc` models directly over symbol streams without an LZ77 pass.                            |
| **`InterleavedCodec`** + **Constituent `CompiledCodec`s**                     | Requires identical `AlphabetKind`                    | All $K$ codecs must share the same symbol alignment; `WireMode` auto-selects continuous vs. byte-framed switching. |
| **`AdaptiveArithmeticCodec`** + **`.ecdc` serialization**                     | Standalone (model-free)                              | Starts from uniform Fenwick-tree priors on both ends; requires no pre-trained model file.                          |

---

## 3. Detailed Breakdown of Strategy Slots & Implementations

### Slot 1: Source Alphabet & Tokenization (`alphabet.rs`)

Defines how raw input data is partitioned into an ordered sequence of `u32` symbols and how out-of-vocabulary (OOV) or fallback symbols are serialized.

| Implementation                                | Symbol Domain $\Sigma$           | Order-Preserving | Fallback / OOV Mechanism                                                         | Typical Role                                                                                          |
| --------------------------------------------- | -------------------------------- | ---------------- | -------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------- |
| **`ByteCode`** (`AlphabetKind::Bytes`)        | `0..=255` (dense)                | Yes              | None needed (all 256 symbols covered in dense table)                             | General binary, ASCII/Latin text, JSON, code, logs, sort-preserving keys.                             |
| **`Utf8Code`** (`AlphabetKind::Utf8`)         | `0..=0x10FFFF` (sparse)          | Yes              | Contiguous unseen `[start, end]` intervals (sort-preserving) or `Escape` + UTF-8 | Multilingual / non-Latin text (CJK, Cyrillic, Arabic, emoji) without splitting multi-byte codepoints. |
| **`FixedWidthCode`** (`AlphabetKind::Tokens`) | `0..vocab_size` (sparse/dense)   | Yes              | Unseen intervals or `Escape` + $\lceil \log_2 V \rceil$-bit big-endian ID        | Pre-tokenized LLM token streams and built-in `ByteBpeTokenizer` (`no_std` byte-level BPE).            |
| **Prefix-Free Words** (`AlphabetKind::Words`) | `0..vocab_size` + `OOV_WORD_SYM` | No (aliased)     | `CodeLeaf::Escape` + 1-bit self-delimiting/EOF-length raw word frame             | Shallow ($n=1, 2$) frequent-word aliasing over an open-ended byte vocabulary.                         |
| **`VarIntCode`**                              | Unsigned `u32` (LEB128)          | No               | Self-contained 7-bit continuation bytes                                          | Direct `PrefixCode` transcoding (`Transcoder<Src, Dst>`).                                             |
| **`StaticPrefixCode`**                        | Arbitrary user-defined           | User-defined     | Validated binary decode trie                                                     | Custom static prefix-free codes and transcoding pipelines.                                            |

#### Research Note: Prefix-Free Word Segmentation

`AlphabetKind::Words` defines a formal prefix-free language over raw bytes:
$$\mathcal{W} = \{ W^k D \mid 0 \le k < 32 \} \cup \{ W^{32} \}$$
where $W$ is word-body bytes (`[0-9A-Za-z]` and UTF-8 bytes $\ge \text{0x80}$) and $D = \Sigma \setminus W$ is ASCII whitespace, punctuation, and control bytes. Because $W \cap D = \emptyset$, no word token is a prefix of another, enabling unambiguous single-pass streaming segmentation (`segment_words`) and lossless round-tripping of arbitrary binary or UTF-8 inputs without an external tokenizer file (the `WordDictionary` is embedded directly inside `.ecdc`).

---

### Slot 2: Probability & Context Modeling (`model.rs`, `neural.rs`, `adaptive.rs`)

Estimates the conditional next-symbol probability distribution $P(s_i \mid s_{<i})$ at each position $i$.

#### A. Pruned $n$-Gram Markov State Machine (`MarkovTrainer` / `MarkovModel`)

Collects suffix-context counts up to order $k = n - 1$:

- **State `0`** is always the root (empty context `[]`).
- Up to `max_states - 1` non-empty contexts meeting `min_context_count` are retained in descending frequency order.
- **Deterministic Transitions**: `next_state(state, sym)` always jumps to the longest surviving suffix of `context(state) + [sym]` of length $\le k$.

**Smoothing Sub-Strategies (`SmoothingStrategy`)**:

| Strategy                     | Mechanism                                                                                                          | Trade-off                                                                                          |
| ---------------------------- | ------------------------------------------------------------------------------------------------------------------ | -------------------------------------------------------------------------------------------------- |
| **`WittenBell`** _(default)_ | Interpolates each state's empirical counts with its shorter-suffix backoff parent and root state.                  | Strong zero-frequency generalization across sparse and high-order contexts without manual tuning.  |
| **`Laplace { alpha }`**      | Adds a uniform pseudo-count `alpha` to every unseen symbol (dense) or unseen interval/escape.                      | Simple, predictable floor probability; can over-allocate mass on large alphabets or rare contexts. |
| **`EscapeBackoff`**          | Retains observed symbol counts and allocates explicit escape/interval mass proportional to novel symbol diversity. | Tighter probability concentration on observed symbols in highly skewed or sparse domains.          |

#### B. Deterministic Neural Autoregressive Model (`NeuralModel` / `NeuralConfig`)

A compact, pure-`#![no_std]` neural language model trained directly on the corpus with Adam + L2 weight decay:

- **Architecture**: Token embeddings (`embed_dim` `4..=64`) over a sliding context window (`context_len` `1..=16`), optional **multi-head self-attention** (`attention_layers` `0..=1`, `num_heads` `1..=8`), followed by `1..=3` MLP hidden layers (`hidden_dim` `8..=256`).
- **Activation Sub-Strategies (`NeuralActivation`)**:
  - `Gelu` _(default)_: fast sigmoid approximation $x \cdot \sigma(1.702x)$
  - `Relu`: $\max(0, x)$
  - `Tanh`: $\tanh(x)$
  - `Silu` (Swish): $x \cdot \sigma(x)$
- **Determinism Guarantee**: Uses custom `no_std` IEEE-754 Newton-Raphson `sqrt_f32` and degree-6 range-reduced Taylor `exp_f32` (never libm), ensuring identical logits and quantized CDFs across architectures and WASM.
- **Trade-off**: Captures longer-range and smooth semantic/syntactic patterns in a much smaller model footprint than high-order Markov tables, at the cost of significantly slower per-symbol inference (matrix-vector products vs. $O(1)$ table lookups).

#### C. Model-Free Streaming Adaptive Model (`AdaptiveArithmeticCodec` / `AdaptiveConfig`)

- Maintains order-0 (1 context) or order-1 (256 byte contexts) frequency tables dynamically using **Fenwick trees (Binary Indexed Trees)** for $O(\log N)$ prefix-sum queries, binary-lifted symbol search, and frequency updates.
- Periodic halving when `total >= max_total` (default `16384`) provides recency bias so the model adapts to non-stationary streams.
- **Trade-off**: Zero pre-trained model storage overhead, but suffers cold-start inefficiency on short payloads compared to pre-trained `.ecdc` codecs.

---

### Slot 3: Redundancy & Pre-Coding Transform (`lz77.rs`)

#### Why Sub-Byte Bitstreams Require Integrated LZ77

A fundamental information-theoretic property of entropy coders is that they destroy byte alignment and contextual invariance: two identical substrings at different positions in the plaintext are encoded into different bit-aligned, context-conditioned codewords. Consequently, running a byte-oriented compressor (`deflate`, `zstd`) _after_ `entropy-codec` yields virtually no gain.

#### Integrated Cost-Aware Hash-Chain LZ77 (`Lz77Config`)

When enabled via `CodecConfig::with_lz77`, LZ77 operates **upstream of the entropy coder** inside the symbol stream:

- **Inline `CodeLeaf::Match` Sentinel**: Every Markov state allocates a small probability mass (~3%, costing $< 0.05$ bits/symbol on non-repetitive inputs) to `CodeLeaf::Match`.
- **Dual-Scale Hash Matcher**: Uses a zero-allocation 256-entry stack hash table for small payloads ($\le 256$ symbols) and a scaled hash-chain table (up to 32K buckets, configurable `window_size` `64..=65536`, `min_match` `2..=16`, `max_match` up to `4096`, `max_chain` `1..=512`, and optional `lazy_match`) for larger payloads.
- **Cost-Aware Gating**: Before emitting a match, the encoder compares `match_leaf_bits + match_params_bits` against the exact Markov literal bit cost of the matched slice. Unprofitable short matches are automatically rejected, preserving near-optimal compression on tiny payloads.
- **Backend-Agnostic Bit Coding**: Match lengths (`tiered unary + extra bits`) and distances (`log2-bucket + extra bits`) emit through the internal `LzBitSink` / `LzBitSource` traits, composing seamlessly with Huffman, Fuzzy Huffman, Garsia-Wachs, Gilbert-Moore, Arithmetic, and Range backends across `Bytes`, `Utf8`, `Tokens`, and `Words`.
- **Lockstep Markov Context**: After emitting/decoding a match of length $L$, both encoder and decoder advance the Markov state across the $L$ copied symbols so the next literal retains full $n$-gram context.

---

### Slot 4: Entropy Coding Engine (`code.rs`, `arith.rs`)

Maps each state's probability distribution into concrete bitstream operations. All seven strategies share a unified `CompiledCodec` runtime interface.

| `CodeStrategy`         | Algorithmic Family                                                                           | Bits / Symbol Bound                      | Sort-Preserving | Runtime Table / Engine                    | `.ecdc` Version | Best Fit                                                                            |
| ---------------------- | -------------------------------------------------------------------------------------------- | ---------------------------------------- | --------------- | ----------------------------------------- | --------------- | ----------------------------------------------------------------------------------- |
| **`CanonicalHuffman`** | Package-Merge length-limited Huffman ($L_{\max} \le 24$)                                     | $\le H + 1$ (integer bits)               | No              | Flat encode + $2^R$ root/subtable LUT     | v1              | Highest decode speed when sort order is not needed.                                 |
| **`FuzzyHuffman`**     | Package-Merge lengths + SplitMix64 randomized 0/1 internal branch polarity                   | Identical to `CanonicalHuffman`          | No              | Flat encode + $2^R$ root/subtable LUT     | v2              | Optimal prefix-free compression while eliminating canonical bit-bias.               |
| **`GarsiaWachs`**      | Optimal alphabetic binary tree ($O(m \log m)$) + binary-searched weight floor for $L_{\max}$ | Optimal alphabetic ($\le H + 2$)         | **Yes**         | Flat encode + $2^R$ root/subtable LUT     | v1              | Fast, table-driven sort-preserving keys and indexes.                                |
| **`GilbertMoore`**     | Linear-time `u128` fixed-point cumulative midpoint alphabetic code                           | $\le H + 2$                              | **Yes**         | Flat encode + $2^R$ root/subtable LUT     | v1              | Ultra-fast codec compilation when sort-preservation is required.                    |
| **`Arithmetic`**       | 32-bit Moffat-Neal-Witten bit-renormalizing power-of-2 CDF coder (`cdf_bits` `10..=15`)      | $\approx H$ (fractional bits)            | **Yes**         | Quantized CDF + 256-entry decode hint LUT | v2              | Tightest compression ratio on skewed distributions and short blobs.                 |
| **`Range`**            | 32-bit byte-renormalizing carry-propagating range coder (`cdf_bits` `10..=15`)               | $\approx H$ (fractional bits)            | **Yes**         | Quantized CDF + 256-entry decode hint LUT | v2              | Near-Shannon fractional compression at higher throughput than bit-level arithmetic. |
| **`Neural`**           | Autoregressive MLP / Self-Attention softmax $\to$ quantized CDF $\to$ `BitArithEncoder`      | $\approx H_{\text{neural}}$ (fractional) | **Yes**         | Pure `no_std` `f32` forward pass + CDF    | v3              | Compact model footprint and deep context modeling beyond fixed $n$-grams.           |

#### Mathematical Proof Sketch: Why Markov + Alphabetic / Arithmetic Preserves Order

Let $x \ne y$ share a common prefix $p = s_0 \dots s_{j-1}$ and first differ at index $j$ with $x_j < y_j$ (defining `EOS` $< s$ for all $s \in \Sigma$).

1. Both $x$ and $y$ follow identical deterministic transitions through $p$ and arrive at the **same state** $c_j$.
2. Both $x_j$ and $y_j$ are encoded under the **same** order-preserving codebook or cumulative interval partition at $c_j$:
   - For **Garsia-Wachs / Gilbert-Moore**: the alphabetic tree assigns prefix-free codewords strictly monotonic in leaf order, so $\text{code}_{c_j}(x_j) <_{\text{lex}} \text{code}_{c_j}(y_j)$ and neither is a prefix of the other.
   - For **Arithmetic / Range / Neural**: leaves are partitioned into contiguous, strictly ordered sub-intervals $[\text{cdf}[i], \text{cdf}[i+1])$, so the active interval for $x$ lies strictly below that of $y$ at step $j$ and remains disjoint thereafter.
3. Because bits are emitted MSB-first, the first differing bit fixes the lexicographical ordering permanently, invariant to all subsequent symbols and trailing zero-padding.

---

### Slot 5: Stream Framing (`codec.rs` — `Framing`)

Controls how the decoder knows where a compressed symbol stream terminates:

| Implementation                                    | Mechanism                                                                                       | Overhead                              | Best Fit                                                                                         |
| ------------------------------------------------- | ----------------------------------------------------------------------------------------------- | ------------------------------------- | ------------------------------------------------------------------------------------------------ |
| **`Framing::LengthDeclared`** _(library default)_ | Caller stores/passes exact symbol count $N$ (`decode_bytes_exact`). No `EOS` leaf is allocated. | **0 bits** in codebook                | Packed blob stores, database columns, fixed-schema records, archives with external lengths.      |
| **`Framing::EosDelimited`** _(CLI default)_       | Reserves `CodeLeaf::Eos` (ordered strictly before all data symbols) in every state.             | Tiny `EOS` probability mass per state | Self-delimiting files, Unix pipes, `.sfx` executables, and variable-length sort-preserving keys. |

---

### Slot 6: Meta-Codec Composition (`interleaved.rs` & MDL Codec Banks)

Single-model codecs dilute their probability estimates when a document or corpus mixes distinct statistical regimes (e.g., English prose + MediaWiki markup + source code). `entropy-codec` addresses this at two granularities:

#### A. Intra-Stream Composition: `InterleavedCodec` (`.ecic` v1)

Composes $K \ge 2$ compatible `CompiledCodec`s sharing an `AlphabetKind` into a single cyclic stream ($C_0 \to C_1 \to \dots \to C_{K-1} \to C_0 \to \dots$):

- **Zero Codec-ID Overhead ($K = 2$)**: Strict alternation requires **0 selector bits** per switch. For $K > 2$, skipping an unused codec emits a 1-bit zero-length segment (`0`).
- **Exp-Golomb Length Prefixes**: Segment lengths use `1-bit skip + Exp-Golomb(k)` (default $k = 4$, tunable `0..=16`).
- **Segmentation Sub-Strategies (`lookahead_window`)**:
  - **Offline Viterbi DP (`None`, default)**: $O(N \cdot K)$ exact dynamic program over per-symbol bit costs with a post-pass exact merge refinement and a **single-codec dominance guarantee** (never worse than the best constituent codec plus one length prefix).
  - **Streaming Hysteresis (`Some(W)`)**: Bounded-memory $O(W)$ Kadane-style running-advantage lookahead that commits a switch only when net bit savings provably exceed switching overhead.
- **Context-Handoff Sub-Strategies (`InterleaveContextPolicy`)**:
  - `Lockstep` _(default)_: Advances all $K$ Markov states on every symbol so handoffs start warm.
  - `ResumeOwn`: Freezes inactive codecs and resumes from their own prior state.
  - `ResetPerSegment`: Resets to root state `0` on every segment (zero inactive work; supports segment-level random access).
- **Automatic Wire Modes**: Automatically selects `PrefixContinuous`, `RangeContinuous`, or `ArithContinuous` (zero flush penalty) when constituent backends are homogeneous and non-LZ77, or `MixedFramed` for heterogeneous/LZ77/Neural combinations.

#### B. Corpus-Level Composition: MDL Codec Banks

For collections of independent blobs (such as Wikipedia articles), a shared bank $\mathcal{C} = \{c_1, \dots, c_M\} \cup \{\text{raw}\}$ is trained via **Cross-Entropy Expectation-Maximization (EM)**:

- **E-Step**: Assign each blob $x_i$ to $\arg\min_{c \in \mathcal{C}} \operatorname{encoded\_bytes}(x_i; c)$.
- **M-Step**: Retrain each codec $c_k$ strictly on its assigned cluster.
- **MDL Control**: Split high-redundancy clusters and prune codecs whose net corpus savings fail to amortize their `.ecdc` footprint; include `raw` fallback for strict non-expansion.

---

### Slot 7: Wire / Transport Presentation (`wire.rs` — `OutputFormat`)

Transforms raw compressed bytes into transport-safe representations without breaking sort-preservation:

| Implementation                         | Alphabet                                          | Expansion            | Sort-Preserving             | Use Case                                                                    |
| -------------------------------------- | ------------------------------------------------- | -------------------- | --------------------------- | --------------------------------------------------------------------------- |
| **`OutputFormat::Binary`** _(default)_ | Raw `0x00..=0xFF`                                 | $1.00\times$         | **Yes**                     | Binary files, blob stores, byte-keyed LSM/B-trees.                          |
| **`OutputFormat::SortedBase64`**       | Unpadded `-0-9A-Z_a-z` (strictly ASCII-ascending) | $1.33\times$ ($4/3$) | **Yes** (exact isomorphism) | URLs, JSON keys, SQL `VARCHAR`/UTF-8 indexes, filenames, HTTP query params. |
| **`OutputFormat::Hex`**                | Lowercase `0-9a-f`                                | $2.00\times$         | **Yes**                     | Debugging, logs, human-inspectable binary traces.                           |

---

### Slot 8: Packaging, Containerization & Execution Targets

#### Binary Formats

- **`.ecdc` (v1 / v2 / v3)** (`format.rs`): Self-contained compiled codec with IEEE 802.3 CRC-32 integrity check.
  - `v1`: Prefix-free Markov codecs (`CanonicalHuffman`, `GarsiaWachs`, `GilbertMoore`).
  - `v2`: Quantized-CDF Markov codecs (`Arithmetic`, `Range`) and `FuzzyHuffman`.
  - `v3`: Neural autoregressive codecs (`Neural`).
  - Optionally embeds `Lz77Config` (11 bytes) and `WordDictionary` (`Words` alphabet).
- **`.ecic` (v1)** (`interleaved.rs`): Interleaved multi-codec bundle (`ECIC` magic, header, $K$ embedded `.ecdc` blobs, CRC-32).
- **`.ecar` (v1)** (`archive.rs`): Entropy-Coded Archive (`ECAR` magic) that eliminates POSIX `tar`'s 512-byte headers and block padding by embedding a trained `CompiledCodec` for filenames and framing records with unsigned LEB128 varints (see [docs/ecar-format.md](ecar-format.md)).
- **`.sfx`** (`crates/entropy-codec-cli`): Self-extracting executable blobs using a `#!` shebang header pointing to `ecdc` (or a compact alias wrapper) followed directly by the EOS-delimited payload.

#### Multi-Target Deployment

- **`entropy-codec`** (`crates/entropy-codec`): Pure `#![no_std]` Rust library (`core` + `alloc`; optional `std` feature for `std::io` adapters).
- **`entropy-codec-cli`** (`crates/entropy-codec-cli`): Native `ecdc` and `ecar` binaries plus an embedded zero-dependency HTTP server (`ecdc ui`).
- **`entropy-codec-ffi`** (`crates/entropy-codec-ffi`): C-ABI `cdylib` + `staticlib` with auto-generated `entropy_codec.h` (usable from C, C++, Python `ctypes`, Go, etc.).
- **`entropy-codec-wasm`** (`crates/entropy-codec-wasm`) + `web/`: Zero-dependency WebAssembly module (`ecdc.wasm`) powering the static Studio UI and offline Wiki Reader with automatic native/WASM backend detection.

---

## 4. Research Insights & Open Directions

1. **Compression–Classification–Generation Duality**: Because a `CompiledCodec` encodes an explicit conditional distribution $P(s_i \mid c_i)$, the exact same compiled artifact simultaneously acts as:
   - a **lossless compressor** ($\text{encode}(x)$),
   - a **cross-entropy classifier / anomaly detector** ($-\log_2 P(x)$ via `evaluate_codec_bytes` and `trace_surprisal`), and
   - an **exact generative sampler** (feeding uniform random bits into `decode` via `generate_bytes` / `generate_symbols`).
2. **Small-Payload Regime Dominance**: Pre-trained external models shift the model description cost _out of_ the per-record bitstream. On 56-byte keys and 256-byte JSON documents, this eliminates the 100–300% header/cold-start tax of block compressors (`deflate`, `bzip2`).
3. **Sub-Byte LZ77 vs. Byte-Aligned Matchers**: Integrating cost-aware LZ77 ahead of the entropy coder allows a single codec to transition smoothly from pure Markov coding on short blobs (skipping unprofitable matches) to competitive sliding-window compression on 64 KiB–512 KiB documents.
4. **Cross-Platform Deterministic Neural Coding**: Replacing host `libm` transcendental calls with pure software IEEE-754 approximations removes the primary barrier to deploying neural arithmetic codecs across heterogeneous native and browser runtimes.

---

## Related Documentation

- [Low-Level Math, Tables & `.ecdc` Wire Spec](architecture.md)
- [Binary & $K$-Way Cyclic Interleaved Codecs Design](binary-interleaved-codecs.md)
- [`.ecar` Archive Format Specification](ecar-format.md)
- [Optimal Per-Article Wikipedia Encoder Blueprint](wikipedia-encoder.md)
- [Use Cases & Applied Research Guide](use-cases.md)
