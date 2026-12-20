# Entropy Codec — Architecture & Implementation Plan

## 1. Vision & Problem Statement

**Entropy Codec** is a Rust library, linkable C-ABI library, and CLI tool for **compressive mappings between prefix-free codes**.

Most digital encodings—fixed-width bytes, UTF-8, variable-length integers, and LLM token ID streams—are themselves prefix-free codes over an underlying symbol alphabet. Given a sample corpus, this system:

1. Learns an **$n$-gram Markov model** over a configurable symbol alphabet (bytes, Unicode/UTF-8, LLM tokens, or a custom prefix-free code).
2. Compiles the model's context-conditioned probability distributions into a **state machine of prefix-free code trees** (Canonical Huffman or **sort-preserving** alphabetic prefix codes).
3. Lowers that state machine into a **high-performance, bi-directional codec** supporting fast table-driven encoding, decoding, and direct code-to-code transcoding.
4. Exposes **information-theoretic analysis tools** (entropy, cross-entropy, coding overhead, per-symbol surprisal) alongside compression.

---

## 2. Core Mathematical & Design Concepts

### 2.1 Generalized Prefix-Free Code Mapping

A codec is modeled as a bi-directional mapping between two prefix-free representations over a shared symbol space $\Sigma$ (with an optional explicit `EOS` symbol):

```
Input Bitstream (Source Prefix Code A)
        │  decode_src
        ▼
  Symbol Stream (s₀, s₁, …, sₘ) ──► Markov Context State cᵢ = f(sᵢ₋ₖ…sᵢ₋₁)
        │  encode_dst(sᵢ | cᵢ)
        ▼
Output Bitstream (Target Prefix Code B)
```

- **Standard compression**: Source code $A$ is fixed-width bytes, UTF-8, or token IDs; Target code $B$ is a compiled Markov prefix-free code.
- **Direct transcoding**: Both $A$ and $B$ are prefix-free codes (e.g., UTF-8 $\leftrightarrow$ Markov-Huffman, or BPE token stream $\leftrightarrow$ sort-preserving Markov code). For small alphabets, adjacent decode/encode steps can be fused into direct lookup tables.

### 2.2 $n$-Gram Markov State Machine

- **Order-0 ($n = 1$)**: A single static prefix-free code tree.
- **Order-$k$ ($n = k + 1$)**: A finite automaton of context states (trie of suffix contexts up to length $k$), where each state owns a prefix-free code tree over $\Sigma$ and transitions to the next context state on each symbol.
- **State Pruning & Smoothing**:
  - Prune low-frequency contexts to fit a configurable memory budget (e.g., L1/L2 cache targets) using frequency thresholds or KL-divergence/MDL pruning.
  - Handle unseen symbols/contexts via:
    1. **Escape-to-backoff** (compact for large/sparse alphabets like UTF-8 or LLM vocabularies: emit an `ESC` codeword and fall back to a lower-order context or raw source code).
    2. **Smoothed full distributions** (Laplace / Witten-Bell / interpolated Kneser-Ney): required when strict **sort-preservation** is enabled without interval-splitting escapes.

### 2.3 Sort-Preserving Prefix Codes

When sort-preservation is enabled, the codec guarantees:

$$x <_{\text{lex}} y \iff \text{encode}(x) <_{\text{lex}} \text{encode}(y)$$

This holds across **both order-0 and order-$k$ Markov models**:

- Suppose $x$ and $y$ share a common prefix $p$ and first differ at index $j$ with $x_j < y_j$ (treating `EOS` as strictly less than all symbols).
- Because $x$ and $y$ share prefix $p$, they arrive at the **exact same Markov state** $c_j$.
- If every state's code tree $T(c_j)$ is an **alphabetic (order-preserving) prefix-free code**, then $\text{code}_{c_j}(x_j) <_{\text{lex}} \text{code}_{c_j}(y_j)$ and neither is a prefix of the other.
- Therefore, the encoded bitstreams diverge at the first differing bit in the exact same order.

**Algorithms to implement**:

- **Gilbert-Moore** ($O(|\Sigma|)$): simple, near-optimal (within 2 bits of entropy), useful as a baseline and for fast compilation.
- **Garsia-Wachs / Hu-Tucker** ($O(|\Sigma| \log |\Sigma|)$): optimal alphabetic binary prefix-free tree.
- **Length-limited alphabetic codes**: cap maximum codeword length $L_{\max}$ (e.g., 16 bits) to guarantee fast table-driven decoding and bounded bit-buffer operations.
- **Large-alphabet sort-preserving fallback**: partition unseen symbols into contiguous ordered intervals (each interval gets a leaf in the alphabetic tree, followed by the raw order-preserving encoding of the symbol within that interval—e.g., UTF-8 bytes or big-endian fixed-width ID). This preserves exact lexicographical order even with sparse alphabets.

---

## 3. Workspace Layout

```
entropy-codec/
├── Cargo.toml                      # Workspace manifest
├── crates/
│   ├── entropy-codec/              # Core Rust library crate (#![no_std] + alloc; optional `std` feature)
│   │   └── src/
│   │       ├── lib.rs
│   │       ├── bits/               # Fast 64-bit buffered BitReader / BitWriter
│   │       ├── alphabet/           # Alphabet & PrefixCode traits; Bytes, Utf8, Tokens, Custom
│   │       ├── model/              # N-gram counter, context trie, pruning, smoothing
│   │       ├── code/               # Canonical Huffman, Package-Merge, Gilbert-Moore, Garsia-Wachs
│   │       ├── codec/              # Compiled bi-directional codec, lookup tables, transcoder
│   │       ├── format/             # Versioned binary serialization (.ecdc) & zero-copy layout
│   │       └── analysis/           # Entropy, cross-entropy, KL-div, per-symbol surprisal
│   ├── entropy-codec-cli/          # CLI binary (`ecdc`, uses EOS-delimited streaming by default)
│   │   └── src/main.rs
│   └── entropy-codec-ffi/          # C-ABI linkable library (`cdylib` + `staticlib`) + cbindgen header
│       ├── cbindgen.toml
│       └── src/lib.rs
├── benches/                        # Criterion throughput & latency benchmarks
└── tests/                          # Integration, round-trip, and sort-preservation property tests
```

---

## 4. Module Design

### 4.1 Bitstream I/O & `no_std` Compatibility (`bits`)

- The core `entropy-codec` crate is `#![no_std]` (using `core` + `alloc` for model training/compilation, with zero-allocation hot-path encode/decode over borrowed slices).
- Optional `std` feature enables `std::io::Read`/`Write` streaming adapters, `std::error::Error`, and `std`-dependent tokenizer backends.
- `BitWriter`: 64-bit shift accumulator (`buf: u64`, `bits: u32`), MSB-first (critical for lexicographical bit-order preservation in sort-preserving mode), flushing aligned 32/64-bit words to `&mut [u8]` or `alloc::vec::Vec<u8>`.
- `BitReader`: 64-bit lookahead refill buffer supporting branchless `peek_bits(n)` and `consume_bits(n)` for single-lookup table decoding.

### 4.2 Alphabets & Source Codes (`alphabet`)

Core trait decoupling tokenization/symbolization from modeling and coding:

```rust
pub trait PrefixCode {
    type Symbol: Copy + Eq + Ord + Hash;

    fn alphabet_size(&self) -> Option<usize>;
    fn encode_symbol(&self, sym: Self::Symbol, out: &mut BitWriter) -> Result<(), CodecError>;
    fn decode_symbol(&self, inp: &mut BitReader) -> Result<Option<Self::Symbol>, CodecError>;
}
```

Built-in implementations:

- `ByteCode`: 8-bit fixed-width bytes (`0..=255` + optional `EOS`).
- `Utf8Code`: Unicode scalar values encoded as standard UTF-8 (naturally prefix-free and sort-preserving).
- `VarIntCode` / `FixedWidthCode<const BITS: u8>`: for integer streams and LLM token IDs.
- `TokenCode` (feature-gated `tokenizers`): bridges HuggingFace `tokenizers` / BPE vocabularies into symbol streams.
- `StaticPrefixCode`: arbitrary user-supplied prefix-free codebook.

### 4.3 $n$-Gram Markov Model (`model`)

- `MarkovTrainer`: streaming ingestion of corpora (`&[u8]`, `&str`, or `Iterator<Item = Symbol>`).
- Compact context trie storing `(context -> sparse/dense symbol counts)`.
- Configurable parameters:
  - `order: usize` ($k = 0, 1, 2, \dots$)
  - `max_states: usize` (memory budget / pruning)
  - `min_context_count: u64`
  - `smoothing: SmoothingStrategy` (EscapeBackoff, Laplace, WittenBell, InterpolatedKneserNey)
- Produces an immutable `MarkovModel` that can be inspected, analyzed, or compiled into a `Codec`.

### 4.4 Prefix-Free Code Compilers (`code`)

- **Canonical Huffman**: standard Huffman + **Package-Merge** length-limiting ($L_{\max} \le 15$ or $16$) for deterministic, compact serialization (store only bit-lengths) and bounded decode tables.
- **Sort-Preserving (Alphabetic) Codes**:
  - `GilbertMooreBuilder`: linear-time baseline.
  - `GarsiaWachsBuilder`: optimal alphabetic tree + length-limiting pass.
  - Interval-leaf support for unseen symbols in sparse/large alphabets.
- Common intermediate representation (`Codebook`): maps each symbol (or unseen interval) to `(codeword: u32, bit_len: u8)`.

### 4.5 Compiled Bi-Directional Codec (`codec`)

Optimized for high-throughput encoding and decoding:

- **Encoder representation**:
  - Dense fast path (e.g., byte alphabet): flat `Vec<EncodeEntry>` indexed by `state * alphabet_size + sym`, where `EncodeEntry { bits: u32, len: u8, next_state: u32 }` (8 bytes, cache-friendly).
  - Sparse / large-alphabet path (UTF-8, LLM tokens): sorted/perfect-hash table per state + escape/interval fallback.
- **Decoder representation**:
  - Multi-bit lookup tables per state: root table of $2^R$ entries (e.g., $R = 8..10$ bits) storing `{ symbol, bit_len, next_state, is_subtable }`.
  - Codewords longer than $R$ bits dispatch to a compact secondary subtable. Most symbols decode in **one table lookup + one bit shift**.
- **APIs & Framing**:
  - **Length-declared (library default)**: Zero `EOS` symbol overhead in codebooks; caller passes or stores the symbol/byte count (`encode_into(&self, src, dst)` / `decode_exact(&self, src, symbol_count, dst)`), plus optional length-prefixed frame helpers.
  - **EOS-delimited (optional in library, default in `ecdc` CLI)**: Reserves an `EOS` sentinel (ordered strictly below all symbols in sort-preserving mode) for self-delimiting streams (`stdin`/`stdout`, variable-length sort-preserving keys without external length prefixes).
  - Zero-allocation slice-to-slice hot paths in `no_std`; optional `std::io::Write` / `std::io::Read` adapters behind the `std` feature.
  - `Transcoder<SrcCode, DstCode>` for direct prefix-code-to-prefix-code mapping.

### 4.6 Binary Codec Format (`.ecdc`) (`format`)

- Versioned header: magic (`ECDC`), format version, flags (`SORT_PRESERVING`, `HAS_EOS`, alphabet kind), order $k$, max code length, checksum (CRC32/BLAKE3).
- Compact payload: state transition table + canonical code lengths (for Huffman) or compact tree/interval lengths (for alphabetic codes).
- Optional pre-compiled table dump mode for instant `mmap` startup without decode-table reconstruction.

### 4.7 Analysis Engine (`analysis`)

- `CorpusStats`: empirical $H_0 \dots H_n$ entropy, symbol frequency distribution, vocabulary coverage.
- `CodecMetrics`:
  - Achieved bits/symbol and bits/byte vs. Shannon entropy (coding redundancy/overhead).
  - Cross-entropy & KL-divergence of an evaluation corpus under a trained codec.
  - Sort-preservation overhead (comparing Huffman vs. alphabetic code on the same model).
- `SurprisalTrace`: per-symbol/per-token bit cost and $-\log_2 P(s \mid c)$ for identifying high-entropy/anomalous spans in text or token streams.

### 4.8 CLI (`entropy-codec-cli` / `ecdc`)

Binary name: `ecdc`. Uses **EOS-delimited framing** by default so pipes, `stdin`/`stdout`, and files are self-delimiting without needing up-front input length.
Subcommands:

- `ecdc train <corpus>... -o model.ecdc --order 2 --alphabet bytes|utf8|tokens [--sort-preserving] [--max-states 4096] [--max-code-len 15]`
- `ecdc encode --codec model.ecdc [input] [-o output]`
- `ecdc decode --codec model.ecdc [input] [-o output]`
- `ecdc transcode --from <spec> --to <spec> [input] [-o output]`
- `ecdc analyze --codec model.ecdc <input> [--format table|json] [--surprisal]`
- `ecdc inspect model.ecdc` (prints header metadata, state count, memory footprint, average code length)

### 4.9 Linkable C-ABI Library (`entropy-codec-ffi`)

- Builds as both `cdylib` (`libentropy_codec.so` / `.dylib` / `.dll`) and `staticlib` (`libentropy_codec.a`).
- Opaque handle API (`ecdc_codec_t*`, `ecdc_trainer_t*`) with explicit error codes and caller-owned output buffers (no cross-FFI allocator hazards):
  - `ecdc_codec_load_bytes(...)` / `ecdc_codec_free(...)`
  - `ecdc_encode(codec, in_ptr, in_len, out_ptr, out_cap, &out_len)`
  - `ecdc_decode(codec, in_ptr, in_len, out_ptr, out_cap, &out_len)`
  - `ecdc_analyze_bytes(...)`
- Automated `entropy_codec.h` generation via `cbindgen`.

---

## 5. Phased Implementation Roadmap

### Phase 1: Workspace & Core Primitives

- Initialize Cargo workspace (`entropy-codec`, `entropy-codec-cli`, `entropy-codec-ffi`).
- Implement MSB-first `BitReader` / `BitWriter` with unit and edge-case tests (unaligned writes, EOF padding, 64-bit boundary crossings).
- Define `PrefixCode` / `Alphabet` traits and implement `ByteCode`.
- Implement Canonical Huffman + Package-Merge length-limiting.
- Implement order-0 static encode/decode and verify lossless round-trips.

### Phase 2: $n$-Gram Markov Model & High-Performance Codec

- Implement streaming `MarkovTrainer` and context trie for arbitrary order $k$.
- Implement state pruning (`max_states`, `min_context_count`) and smoothing/escape-backoff.
- Build the table-driven bi-directional `Codec` (flat encode tables + multi-bit decode lookup tables).
- Add Criterion benchmarks targeting high MB/s throughput on order-0, order-1, and order-2 byte models.

### Phase 3: Sort-Preserving Prefix Codes

- Implement `GilbertMooreBuilder` and `GarsiaWachsBuilder` (optimal alphabetic trees) with length-limiting.
- Implement interval-based unseen-symbol encoding for sparse alphabets.
- Wire sort-preserving compilation into the Markov state machine.
- Add `proptest` property tests asserting:
  1. `decode(encode(x)) == x` for all inputs.
  2. `cmp(x, y) == cmp(encode(x), encode(y))` for all pairs `(x, y)` including shared prefixes and empty strings.

### Phase 4: Modern Charsets, Transcoding & LLM Tokenizers

- Implement `Utf8Code` (sparse Unicode alphabet + escape/interval fallback).
- Implement `Transcoder` for direct prefix-code-to-prefix-code mapping.
- Add feature-gated `tokenizers` integration (`TokenCode`) for BPE/Unigram LLM token streams.

### Phase 5: Serialization & Analysis Engine

- Implement `.ecdc` binary format (save/load, validation, checksums).
- Implement `analysis` module: entropy, cross-entropy, KL-divergence, redundancy, and per-symbol surprisal traces.

### Phase 6: CLI, FFI & Hardening

- Build `ecdc` CLI with `clap` covering `train`, `encode`, `decode`, `transcode`, `analyze`, `inspect`.
- Implement `entropy-codec-ffi` with C header generation and a small C smoke test verifying linking and round-trip encode/decode.
- Fuzz testing (`cargo-fuzz` or extended `proptest`) against malformed bitstreams and corrupted `.ecdc` files to ensure memory safety and no panics on untrusted input.

---

## 6. Verification & Quality Targets

- **Correctness**: Exhaustive unit tests + `proptest` round-trip and lexicographical-order invariants across all orders ($k \in \{0, 1, 2, 3\}$), alphabets, and code types.
- **Safety**: Zero `unsafe` in modeling/compilation; any `unsafe` in hot-path lookup tables strictly audited and behind bounds-checked invariants (or avoided altogether if LLVM elides bounds checks cleanly).
- **Performance**: Benchmark suite tracking encode/decode throughput (MB/s), compression ratio (bits/byte), and codec memory footprint across standard corpora (English text, source code, JSON, UTF-8 multilingual text, LLM token streams).
- **FFI**: Automated C compilation & execution test against the generated `entropy_codec.h` and static/shared library.

---

## 7. Confirmed Decisions & Remaining Choices

- **Framing**: Library defaults to **length-declared** encoding/decoding (no `EOS` codebook overhead); **`ecdc` CLI** uses **EOS-delimited** framing for self-delimiting streams.
- **Compatibility**: Core `entropy-codec` crate is **`#![no_std]`** (`core` + `alloc`), with an optional `std` feature for I/O traits and `std`-dependent tokenizer backends.
- **CLI Name**: `ecdc`.
- **LLM Tokenizer Backends (open)**: Start with a `no_std` abstract token-ID stream trait in core, and gate concrete tokenizer adapters (`tokenizers` / `tiktoken-rs`) behind optional `std` feature flags unless a specific backend is needed first.
