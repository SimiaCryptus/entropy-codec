# entropy-codec (`ecdc`)

**Compressive mapping between prefix-free codes** powered by $n$-gram Markov models — written in pure, zero-dependency Rust with a `#![no_std]` core library, C-ABI linkable library, `ecdc` CLI, and an HTML + ES6 Studio UI (native server or static WebAssembly).

## Highlights

- **Zero External Dependencies**: Core library, CLI, C-ABI FFI, WASM crate, embedded HTTP server, and ES6 frontend all build with zero third-party crates or JS bundlers.
- **`#![no_std]` Core (`core` + `alloc`)**: Maximum portability across servers, embedded targets, and WebAssembly (`default-features = false`).
- **Context-Conditioned Prefix-Free Codes**: Trains pruned $n$-gram Markov state machines (order $k = 0, 1, 2, \dots$) with Laplace, Witten-Bell, or Escape-Backoff smoothing.
- **Sort-Preserving Compression**: Supports **Garsia-Wachs** (optimal alphabetic binary trees) and **Gilbert-Moore** codes alongside length-limited **Canonical Huffman** (Package-Merge). Preserves exact lexicographical order:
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
└── docs/
    ├── architecture.md         # Math, algorithms, decode tables & .ecdc format spec
    ├── cli-and-ui.md           # CLI reference, HTTP API & static WASM deployment
    └── ffi.md                  # C-ABI reference & linking guide
```

---

## Installation

### Prebuilt Release (Linux, macOS, Windows / Git Bash)

```bash
curl -fsSL https://raw.githubusercontent.com/acharneski/entropy-codec/main/install.sh | sh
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

# Train a self-contained prefix-free words codec (n=1 frequent-word aliasing, 2048-word dictionary)
./target/release/ecdc train corpus.txt -o words-n1.ecdc --alphabet words --order 0 --word-vocab 2048

# Inspect codec metadata and memory footprint
./target/release/ecdc inspect model.ecdc

# Encode and decode (file or stdin/stdout; supports --format binary|hex|sorted-base64)
./target/release/ecdc encode --codec model.ecdc corpus.txt -o corpus.enc
./target/release/ecdc decode --codec model.ecdc corpus.enc -o corpus.dec
printf 'hello world' | ./target/release/ecdc encode --codec model.ecdc -f sorted-base64 | ./target/release/ecdc decode --codec model.ecdc -f sorted-base64

# Analyze entropy, compression ratio, and high-surprisal positions
./target/release/ecdc analyze --codec model.ecdc corpus.txt --surprisal

# Benchmark native encode/decode throughput
./target/release/ecdc bench --codec model.ecdc corpus.txt --iters 500
```

### Studio UI (Native Server or Static WASM)

**Option A — Embedded Native Server** (full native speed, single binary):

```bash
./target/release/ecdc ui --host 127.0.0.1 --port 7878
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

### 3. Direct Prefix-Code Transcoding & BPE Token Streams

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

## Documentation

- [Architecture, Algorithms & `.ecdc` Wire Format](docs/architecture.md)
- [CLI, Embedded UI Server & Static WASM Guide](docs/cli-and-ui.md)
- [C-ABI FFI Reference](docs/ffi.md)

## License

Dual-licensed under MIT or Apache-2.0.
