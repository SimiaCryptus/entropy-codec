# entropy-codec (`ecdc`)

[![CI](https://github.com/acharneski/entropy-codec/actions/workflows/ci.yml/badge.svg)](https://github.com/acharneski/entropy-codec/actions/workflows/ci.yml)
[![License: MIT OR Apache-2.0](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue.svg)](LICENSE)
[![Live Studio](https://img.shields.io/badge/live-ecdc.cognotik.com-38bdf8.svg)](https://ecdc.cognotik.com/)

**Compressive mapping between prefix-free codes** powered by $n$-gram Markov models — written in pure, zero-dependency Rust with a `#![no_std]` core library, C-ABI linkable library, `ecdc` CLI, and an offline-capable HTML + ES6 Studio PWA (native server or static WebAssembly).

> **Getting started on your own dataset (Humans & AI Agents):** See **[Onboarding & Agent Kit](docs/onboarding.md)** ([Live Docs Reader](https://ecdc.cognotik.com/docs.html) · [Raw `onboarding.md`](https://ecdc.cognotik.com/onboarding.md)), or explore the Wikipedia reference demo at [ecdc.cognotik.com](https://ecdc.cognotik.com/).

## Highlights

- **Zero External Dependencies**: Core library, CLI, C-ABI FFI, WASM crate, embedded HTTP server, and ES6 frontend all build with zero third-party crates or JS bundlers.
- **`#![no_std]` Core (`core` + `alloc`)**: Maximum portability across servers, embedded targets, and WebAssembly (`default-features = false`).
- **Context-Conditioned Prefix-Free Codes**: Trains pruned $n$-gram Markov state machines (order $k = 0, 1, 2, \dots$) with Laplace, Witten-Bell, or Escape-Backoff smoothing.
- **Integrated LZ77 Sliding-Window Compression**: Because sub-byte entropy bitstreams cannot be effectively post-compressed with byte-aligned tools like `deflate`, `entropy-codec` optionally integrates a cost-aware hash-chain LZ77 matcher (`Lz77Config`, CLI `--lz77`) directly into the symbol stream ahead of the entropy coder — emitting `(Match, length, distance)` backreferences inline alongside Markov-coded literals across Bytes, UTF-8, BPE tokens, and Words.
- **Sort-Preserving Compression**: Supports **Garsia-Wachs** (optimal alphabetic binary trees) and **Gilbert-Moore** codes alongside length-limited **Canonical Huffman** (Package-Merge). Preserves exact lexicographical order (when LZ77 is disabled):
  $$x <_{\text{lex}} y \iff \text{encode}(x) <_{\text{lex}} \text{encode}(y)$$
- **Generalized Alphabets & Transcoding**: Works over raw bytes (`0..=255`), Unicode/UTF-8 scalar values, LLM token IDs (with a built-in `no_std` byte-level BPE tokenizer), **prefix-free word dictionaries** (`--alphabet words`, acting as a self-contained frequent-word aliasing compressor over a sparse code domain with lossless OOV escape fallback), and arbitrary user-defined prefix-free codes.
- **High-Performance Table-Driven Codec**: 64-bit MSB-first buffered bit I/O, flat encode lookup tables, and multi-bit root+subtable decode lookup tables.
- **Dual Framing**:
  - **Library default**: **Length-declared** (zero `EOS` symbol overhead in codebooks).
  - **`ecdc` CLI default**: **EOS-delimited** (self-delimiting streams for pipes, files, and variable-length sort-preserving keys).
- **Information-Theoretic Analysis**: Empirical $H_0 \dots H_k$ entropy, cross-entropy, coding redundancy, KL-divergence, and per-symbol surprisal traces.
- **Dual-Backend Studio UI**: Run `ecdc ui` for a single-binary native accelerated web studio, or host `web/` statically with `ecdc.wasm`.

---

## Workspace Layout

```
entropy-codec/
├── crates/
│   ├── entropy-codec/          # Core #![no_std] Rust library
│   ├── entropy-codec-cli/      # `ecdc` CLI + embedded native UI server
│   ├── entropy-codec-ffi/      # C-ABI linkable library (cdylib + staticlib + entropy_codec.h)
│   └── entropy-codec-wasm/     # Zero-dep WebAssembly module for static web hosting
├── web/                        # HTML + ES6 Studio UI (auto-detects native server or WASM)
├── docs/
│   ├── model.md                # Mathematical model, Markov state machine & coding algorithms
│   ├── format.md               # Binary & wire format index (.ecdc, .ecar, .ecic, .sfx, SortedBase64)
│   ├── embedding.md            # Host integration guide (WASM, C-ABI FFI, Rust #![no_std])
│   ├── composable-architecture.md # Composable strategy slots, implementations & research notes
│   ├── use-cases.md            # Practical & research use cases with empirical results
│   ├── architecture.md         # Math, algorithms, LZ77, decode tables & .ecdc format spec
│   ├── binary-interleaved-codecs.md # Binary & K-way cyclic interleaved codec design (.ecic)
│   ├── multi-codec-optimization.md  # Joint codec/interval optimizer, PCA, orthogonal LZ77 & masked EM
│   ├── archive-optimization.md # End-to-end `.ecar` EM optimization, PCA discovery & Global MDL pruning
│   ├── hutter-benchmark.md     # `enwik9.ecar` vs. Hutter Prize & LTCB leaderboard benchmark & methodology
│   ├── hutter-inspired-roadmap.md # Central phase-by-phase refactor roadmap inspired by Hutter Prize winners
│   ├── research-methodology.md # Controlled ablation protocol, Tier-1/2 benchmark gates & agent note workflow
│   ├── ecar-format.md          # Entropy-Coded Archive (.ecar) spec & enwik9 prep guide
│   ├── line-tree.md            # Recursive line-tree clustering & block-level explorer guide
│   ├── cli.md                  # `ecdc` CLI reference, LZ77, self-extracting (#!) & executable inputs
│   ├── api.md                  # Rust library API, embedded HTTP server API & static WASM ABI
│   ├── ffi.md                  # C-ABI reference & linking guide
│   └── wikipedia-encoder.md    # Blueprint for an optimal per-article Wikipedia blob encoder
```

---

## Composable Strategy Architecture

`entropy-codec` decomposes lossless coding into **eight orthogonal strategy slots**, allowing you to navigate the **compression ratio × throughput × model size × sort-preservation** Pareto frontier without rewriting the pipeline:

| Strategy Slot                      | Built-in Implementations                                                                                                                                                                                               |
| ---------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **1. Alphabet & Tokenization**     | `Bytes`, `Utf8`, `Tokens` (+ `no_std` `ByteBpeTokenizer`), `Words` (prefix-free dictionary + OOV escape), `VarIntCode`, `StaticPrefixCode`                                                                             |
| **2. Context & Probability Model** | Pruned $n$-gram `MarkovModel` (`WittenBell`, `Laplace`, `EscapeBackoff`), deterministic `no_std` `NeuralModel` (MLP + self-attention, `Gelu`/`Relu`/`Tanh`/`Silu`), streaming `AdaptiveArithmeticCodec` (Fenwick tree) |
| **3. Redundancy Transform**        | Optional cost-aware hash-chain `Lz77Config` (inline `CodeLeaf::Match`, lazy matching, lockstep Markov state)                                                                                                           |
| **4. Entropy Coding Engine**       | `CanonicalHuffman`, `FuzzyHuffman`, `GarsiaWachs`, `GilbertMoore`, `Arithmetic`, `Range`, `Neural`                                                                                                                     |
| **5. Stream Framing**              | `LengthDeclared` (zero EOS overhead) and `EosDelimited` (self-delimiting, variable-length sort-preserving keys)                                                                                                        |
| **6. Meta-Codec Composition**      | `InterleavedCodec` (`.ecic` binary/$K$-way cyclic interleaving via Viterbi DP or streaming hysteresis) & EM-trained MDL codec banks                                                                                    |
| **7. Wire Presentation**           | `Binary`, `SortedBase64` (unpadded URL-safe order-isomorphism), `Hex`                                                                                                                                                  |
| **8. Container & Runtime**         | `.ecdc` (v1–v3), `.ecic`, `.ecar` (zero-padding archive with entropy-coded filenames), `.sfx` executables; native CLI, C-ABI FFI, and `ecdc.wasm`                                                                      |

See **[Composable Strategy Architecture & Research Reference](docs/composable-architecture.md)** for the full pipeline diagram, compatibility matrix, mathematical invariants, and deep dive into every strategy slot.

---

## Key Use Cases

- **Sort-Preserving Database Keys & Indexes**: Compress variable-length keys (`4.4×` on 56B keys where `deflate` expands to `0.87×`) while preserving exact lexicographical order in `Binary` or URL-safe `SortedBase64`.
- **Micro-Payload & High-Fanout Record Compression**: Share a pre-trained `.ecdc` model across millions of small JSON, telemetry, or stub blobs (`9.37×` on 256B JSON vs. `1.83×` for `deflate`).
- **Random-Access Per-Document Archives (`.ecar` + `.sfx`)**: Achieve `3.14×` across held-out Wikipedia articles with $O(1)$ per-article access (native or browser `File.slice()` + WASM) and zero POSIX `tar` 512-byte block bloat.
- **Zero-Training Classification & Language Detection**: Minimum-bit cross-entropy classification (`100%` accuracy on 6 European languages at order 2) and interactive EM corpus clustering.
- **Surprisal Profiling & Anomaly Detection**: Pinpoint per-symbol self-information spikes, schema drift, or code-switching with `trace_surprisal` and `BitLengthHistogram`.
- **Multi-Regime Streams, Generative Sampling & Rate–Distortion Research**: Interleave specialized codecs with zero selector bits ($K=2$), sample synthetic data by decoding random bits, obfuscate bit-bias with `FuzzyHuffman`, and explore 184 pre-trained codecs on the Pareto frontier.

See **[Use Cases & Applied Research Guide](docs/use-cases.md)** for detailed strategy recipes, empirical benchmarks, and runnable examples.

---

## Installation

### Prebuilt Release (Linux, macOS, Windows / Git Bash)

```bash
curl -fsSL https://raw.githubusercontent.com/acharneski/entropy-codec/main/install.sh | sh
# or from the hosted Studio site:
curl -fsSL https://ecdc.cognotik.com/install.sh | sh
```

The installer detects your OS and CPU architecture, downloads the latest GitHub release, verifies its SHA-256 checksum, and installs `ecdc` into `~/.local/bin` (override with `ENTROPY_CODEC_INSTALL_DIR` or `--install-dir`, pin a release with `ENTROPY_CODEC_VERSION=v0.1.0` or `--version`, and control shell profile updates with `ENTROPY_CODEC_MODIFY_PATH=1|0` or `--modify-path`/`--no-modify-path`).

It is also safe to source directly in `bash` or `zsh` so `~/.local/bin` is added to your current shell's `PATH` immediately:

```bash
source <(curl -fsSL https://raw.githubusercontent.com/acharneski/entropy-codec/main/install.sh)
```

### From Source (Cargo)

```bash
cargo install --path crates/entropy-codec-cli
```

---

## Quickstart

### Build & Test

```bash
cargo test --workspace
cargo check -p entropy-codec --no-default-features   # Verify #![no_std]
cargo build --release --workspace
```

### CLI (`ecdc`)

The CLI uses **EOS-delimited framing** by default so streams and files are self-delimiting:

```bash
# Train an order-2 sort-preserving Markov codec
./target/release/ecdc train corpus.txt -o model.ecdc --order 2 --sort-preserving

# Train an order-2 Markov + LZ77 sliding-window codec (32 KiB window, lazy matching)
./target/release/ecdc train corpus.txt -o model-lz77.ecdc --order 2 --lz77 --lz77-window 32768 --lz77-min-match 4

# Train a self-contained prefix-free words codec (n=1 frequent-word aliasing, 2048-word dictionary)
./target/release/ecdc train corpus.txt -o words-n1.ecdc --alphabet words --order 0 --word-vocab 2048

# Inspect codec metadata and memory footprint
./target/release/ecdc inspect model.ecdc

# Encode and decode (file or stdin/stdout; supports --format binary|hex|sorted-base64)
./target/release/ecdc encode --codec model.ecdc corpus.txt -o corpus.enc
./target/release/ecdc decode --codec model.ecdc corpus.enc -o corpus.dec
printf 'hello world' | ./target/release/ecdc encode --codec model.ecdc -f sorted-base64 | ./target/release/ecdc decode --codec model.ecdc -f sorted-base64

# Create an executable self-extracting file (decompresses directly to stdout when run)
./target/release/ecdc sfx --codec model-lz77.ecdc corpus.txt -o corpus.sfx
./corpus.sfx > corpus.restored

# Analyze entropy, compression ratio, and high-surprisal positions
./target/release/ecdc analyze --codec model.ecdc corpus.txt --surprisal

# Benchmark native encode/decode throughput
./target/release/ecdc bench --codec model.ecdc corpus.txt --iters 500
```

### Analyze Any Dataset (Zero-Dependency Node.js Agent Kit)

```bash
# 1. Install ecdc + ecar
curl -fsSL https://ecdc.cognotik.com/install.sh | sh

# 2. Fetch the single-file Node.js kit (Node 18+, zero npm install)
curl -fsSL https://ecdc.cognotik.com/ecdc-analyze.mjs -o ecdc-analyze.mjs

# 3. Build an entropy tree, per-cluster .ecdc codecs & 3D embeddings, and launch Studio UI
node ecdc-analyze.mjs ./events.jsonl -o ./analysis
# Headless AI agent mode:
node ecdc-analyze.mjs ./events.jsonl -o ./analysis --no-serve --json
```

### Studio UI (Native Server or Static WASM)

**Option A — Embedded Native Server** (full native speed, single binary):

```bash
./target/release/ecdc ui --host 127.0.0.1 --port 7878
# Mount a built dataset directory (tree + models + embeddings + source):
./target/release/ecdc ui --dataset ./analysis --port 7878
# Optional: preload an existing .ecdc model
./target/release/ecdc ui --codec model.ecdc
```

**Option B — Static Website + WebAssembly**:

```bash
rustup target add wasm32-unknown-unknown
./web/build-wasm.sh
python3 -m http.server 8080 --directory web
```

The ES6 frontend automatically probes `/api/health` for the native server and falls back to `./ecdc.wasm` on any static host.

---

## Rust Library Usage

Add `entropy-codec` to your `Cargo.toml` (disable default features for `#![no_std]`):

```toml
[dependencies]
entropy-codec = { path = "crates/entropy-codec" }
# For #![no_std] + alloc:
# entropy-codec = { path = "crates/entropy-codec", default-features = false }
```

### 1. Length-Declared Compression (Library Default)

```rust
use entropy_codec::{CodecConfig, CompiledCodec, MarkovConfig, MarkovTrainer};

let corpus = b"The quick brown fox jumps over the lazy dog. ".repeat(16);

let mut trainer = MarkovTrainer::new(MarkovConfig::bytes(2)).unwrap();
trainer.feed_bytes(&corpus);
let model = trainer.build().unwrap();

let codec = CompiledCodec::compile(&model, CodecConfig::huffman()).unwrap();

let input = b"The quick brown fox";
let encoded = codec.encode_bytes(input).unwrap();
let decoded = codec.decode_bytes_exact(&encoded, input.len()).unwrap();
assert_eq!(decoded, input);
```

### 2. Sort-Preserving Variable-Length Keys (EOS-Delimited)

```rust
use entropy_codec::{CodecConfig, CompiledCodec, Framing, MarkovConfig, MarkovTrainer};

let mut trainer = MarkovTrainer::new(MarkovConfig::bytes(1)).unwrap();
trainer.feed_bytes(b"alpha beta gamma delta the quick brown fox");
let model = trainer.build().unwrap();

let codec = CompiledCodec::compile(
    &model,
    CodecConfig::sort_preserving().with_framing(Framing::EosDelimited),
).unwrap();

let a = codec.encode_bytes_eos(b"the").unwrap();
let b = codec.encode_bytes_eos(b"the quick").unwrap();
assert!(a < b); // Exact lexicographical order preserved!
```

### 3. Integrated LZ77 Sliding-Window + Markov Compression

```rust
use entropy_codec::{CodecConfig, CompiledCodec, Lz77Config, MarkovConfig, MarkovTrainer};

let corpus = b"{\"service\":\"edge\",\"region\":\"us-east-1\",\"status\":200}\n".repeat(64);
let mut trainer = MarkovTrainer::new(MarkovConfig::bytes(2)).unwrap();
trainer.feed_bytes(&corpus);
let model = trainer.build().unwrap();

let lz = Lz77Config::default()
    .with_window_size(32_768)
    .with_min_match(4)
    .with_lazy_match(true);
let codec = CompiledCodec::compile(&model, CodecConfig::huffman().with_lz77(lz)).unwrap();

let encoded = codec.encode_bytes(&corpus).unwrap();
let decoded = codec.decode_bytes_exact(&encoded, corpus.len()).unwrap();
assert_eq!(decoded, corpus);
```

### 4. Direct Prefix-Code Transcoding & BPE Token Streams

```rust
use entropy_codec::{
    ByteBpeTokenizer, ByteCode, CodecConfig, CompiledCodec, MarkovConfig, MarkovTrainer,
    Tokenizer, Transcoder, VarIntCode,
};

// Direct transcoding between static prefix-free codes
let (varint, count) = Transcoder::new(ByteCode, VarIntCode)
    .transcode_all(b"hello")
    .unwrap();
let bytes = Transcoder::new(VarIntCode, ByteCode)
    .transcode_exact(&varint, count)
    .unwrap();
assert_eq!(bytes, b"hello");

// BPE tokenization + Markov token-stream codec
let bpe = ByteBpeTokenizer::train(b"banana bandana banana cabana", 270);
let tokens = bpe.tokenize("banana bandana");
let mut trainer = MarkovTrainer::new(MarkovConfig::tokens(bpe.vocab_size(), 1)).unwrap();
trainer.feed_symbols(&tokens);
let codec = CompiledCodec::compile(&trainer.build().unwrap(), CodecConfig::huffman()).unwrap();
let enc = codec.encode_symbols(&tokens).unwrap();
let dec = codec.decode_symbols_exact(&enc, tokens.len()).unwrap();
assert_eq!(bpe.detokenize(&dec).unwrap(), "banana bandana");
```

---

## C-ABI FFI Usage

Build `libentropy_codec.a` and `libentropy_codec.so`:

```bash
cargo build --release -p entropy-codec-ffi
```

Link against the generated header [`crates/entropy-codec-ffi/include/entropy_codec.h`](crates/entropy-codec-ffi/include/entropy_codec.h):

```bash
gcc -O2 -I crates/entropy-codec-ffi/include \
    crates/entropy-codec-ffi/tests/c_smoke.c \
    target/release/libentropy_codec.a \
    -lpthread -ldl -lm -o c_smoke
./c_smoke
```

See [docs/ffi.md](docs/ffi.md) for the full C API reference.

---

## Benchmarks (Small & Large Payloads)

Run the reproducible benchmark suite (comparing pure Markov, **LZ77 + Markov**, `deflate` via `zlib`, and `bzip2`) and generate the interactive HTML + JSON report at `target/perf-report/index.html` and `target/perf-report/results.json`:

```bash
cargo bench --bench perf_suite
```

Selected results (`--release`, Linux x86\_64):

| Payload                         | Pure Markov (`k=2` Huff) | **Markov + LZ77 (`k=2` Huff)** | **Markov + LZ77 (`k=2` Range)** | Deflate-L6 (`zlib`) | Bzip2-L9 |
| ------------------------------- | ------------------------ | ------------------------------ | ------------------------------- | ------------------- | -------- |
| **Short Keys (56B × 512)**      | `4.43×`                  | **`4.41×`** (minimal overhead) | —                               | `0.87×`             | `0.59×`  |
| **Small JSON (256B × 256)**     | `5.82×`                  | **`6.79×`**                    | **`9.37×`**                     | `1.83×`             | `1.34×`  |
| **Rust Source (64 KiB)**        | `3.74×`                  | **`7.33×`** (107 MB/s dec)     | **`7.65×`**                     | `6.91×`             | `7.44×`  |
| **JSON Logs (64 KiB)**          | `5.12×`                  | **`8.29×`** (119 MB/s dec)     | **`9.41×`**                     | `10.00×`            | `15.53×` |
| **English Prose (64 KiB)**      | `4.63×`                  | **`54.16×`** (121 MB/s dec)    | **`53.15×`**                    | `81.61×`            | `59.63×` |
| **UTF-8 Multi (32 KiB, `k=1`)** | `6.16×`                  | **`87.12×`**                   | **`83.79×`**                    | `89.25×`            | `64.91×` |
| **Large JSON (512 KiB)**        | `5.17×`                  | **`9.66×`** (108 MB/s dec)     | **`10.41×`**                    | `12.77×`            | `22.07×` |

---

## Documentation

- [Model & Algorithm Specification](docs/model.md) — Formal mathematical model, Markov transitions, Huffman/Garsia-Wachs/Gilbert-Moore/Arithmetic/Range algorithms, and sort-preservation proof
- [Data & File Format Specification](docs/format.md) — `.ecdc` (v1–v3), `.ecar`, `.ecic`, `.sfx`, and `SortedBase64` wire formats
- [Embedding & Host Integration Guide](docs/embedding.md) — WebAssembly (`ecdc.wasm` + `wasm-bridge.js`), C-ABI FFI, and Rust `#![no_std]` integration
- [End-User Portal Overview](COGNOTIK.md) — Non-developer walkthrough of the Studio, Wiki Explorer, and Codec Library
- [Composable Strategy Architecture & Research Reference](docs/composable-architecture.md)
- [Use Cases & Applied Research Guide](docs/use-cases.md)
- [Low-Level Architecture, Algorithms & `.ecdc` Wire Format](docs/architecture.md)
- [Binary & $K$-Way Cyclic Interleaved Codecs (`.ecic`)](docs/binary-interleaved-codecs.md)
- [`.ecar` Archive Format Specification & `enwik9.ecar` Guide](docs/ecar-format.md)
- [CLI Reference (`ecdc`, LZ77, Self-Extracting & Executable Inputs)](docs/cli.md)
- [API Reference (Rust Library, Embedded HTTP Server & WebAssembly)](docs/api.md)
- [C-ABI FFI Reference](docs/ffi.md)
- [Optimal Per-Article Wikipedia Encoder Blueprint](docs/wikipedia-encoder.md)

## License

Dual-licensed under MIT or Apache-2.0.
