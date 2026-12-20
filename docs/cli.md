# `ecdc` CLI Reference & How-To Guide

The `ecdc` command-line interface defaults to **EOS-delimited framing** so files, Unix pipes (`stdin`/`stdout`), and self-extracting (`#!`) files are self-delimiting without an external length header.

---

## 1. Training Codecs (`ecdc train`)

Trains an $n$-gram Markov model (or small neural network) from one or more corpus files and writes a compiled `.ecdc` codec:

```bash
ecdc train <corpus>... -o <model.ecdc> [OPTIONS]
```

### Core Options

- `--order <N>`: Markov context order $k$ (default: `1`; use `0` for unigram or `1` for bigram with `--alphabet words`).
- `--alphabet <bytes|ascii|utf8|tokens|words>`: Symbol alphabet (default: `bytes`).
  - `bytes`: Raw bytes `0..=255`.
  - `ascii`: 7-bit ASCII (`0..=127`).
  - `utf8`: Unicode scalar values (`0..=0x10FFFF`).
  - `tokens`: Byte-level BPE tokens; also writes a `.bpe.txt` merge table (`--bpe-out`).
  - `words`: Prefix-free delimiter-terminated words; embeds the top `--word-vocab` frequent words directly in `.ecdc` with lossless OOV escape fallback.
- `--bpe-vocab <N>`: Target vocabulary size for `--alphabet tokens` (default: `512`).
- `--bpe-out <path>`: Output path for BPE merge table (default: `<model>.bpe.txt`).
- `--word-vocab <N>`: Maximum frequent-word dictionary size for `--alphabet words` (default: `2048`).
- `--max-states <N>`: Maximum Markov states to retain (default: `256`, `512` for UTF-8).
- `--min-count <N>`: Minimum observations for non-root contexts (default: `4`).
- `--max-code-len <N>`: Maximum prefix codeword length in bits (default: `15`).
- `--length-declared`: Compile without an `EOS` sentinel (smaller codebooks; requires `--length` on decode).

### Coding Strategies

- _(default)_: Length-limited **Canonical Huffman** (Package-Merge).
- `--fuzzy-huffman` / `--fuzzy-seed <u64>`: Length-limited **Fuzzy Huffman** with randomized 0/1 branch polarity at every internal tree node.
- `--sort-preserving`: **Garsia-Wachs** optimal alphabetic prefix-free codes (preserves exact lexicographical order).
- `--gilbert-moore`: **Gilbert-Moore** linear-time alphabetic codes (sort-preserving).
- `--arithmetic`: Bit-renormalizing power-of-2 arithmetic coder (fractional bits, sort-preserving).
- `--range`: Byte-renormalizing carry-propagating range coder (high throughput, sort-preserving).
- `--cdf-bits <10..=15>`: Quantized CDF precision bits for `--arithmetic` / `--range` / `--neural` (default: `14`).
- `--neural` / `--nn-preset <tiny-mlp|fast-mlp|small-attention|deep-attention>`: Small 1–3 layer neural network (0–1 self-attention layers) + arithmetic coder. Configurable via `--nn-layers`, `--nn-attention`, `--nn-heads`, `--nn-context`, `--nn-embed`, `--nn-hidden`, `--nn-activation`, `--nn-lr`, `--nn-epochs`, `--nn-batch`, `--nn-weight-decay`, `--nn-seed`.

### Integrated LZ77 Sliding-Window Compression

Because sub-byte entropy bitstreams cannot be effectively post-compressed with byte-aligned tools like `deflate`, `ecdc` supports an integrated cost-aware LZ77 matcher ahead of the entropy coder:

- `--lz77`: Enable integrated LZ77 sliding-window compression (disables sort-preservation).
- `--lz77-window <N>`: Sliding window size in symbols (`64..=65536`, default: `32768`; implies `--lz77`).
- `--lz77-min-match <N>`: Minimum match length in symbols (`2..=16`, default: `4`; implies `--lz77`).
- `--lz77-max-match <N>`: Maximum match length in symbols (`min_match..=4096`, default: `258`; implies `--lz77`).
- `--lz77-max-chain <N>`: Maximum hash-chain probe depth (`1..=512`, default: `32`; implies `--lz77`).
- `--lz77-no-lazy`: Disable lazy matching for faster greedy encoding (implies `--lz77`).

```bash
# Order-2 Markov + 32 KiB LZ77 sliding window (lazy matching)
ecdc train corpus.json -o json-lz77.ecdc --order 2 --lz77 --lz77-window 32768

# Fast greedy LZ77 + Range coder
ecdc train corpus.rs -o rust-range-lz77.ecdc --order 2 --range --lz77 --lz77-max-chain 8 --lz77-no-lazy
```

---

## 2. Encoding & Decoding (`ecdc encode` / `ecdc decode`)

```bash
# File I/O (default: raw binary)
ecdc encode --codec model.ecdc input.txt -o input.enc
ecdc decode --codec model.ecdc input.enc -o output.txt

# Stdin / Stdout pipes
cat input.txt | ecdc encode --codec model.ecdc | ecdc decode --codec model.ecdc

# Printable, byte-efficient, sort-preserving text output (-f / --format)
printf 'hello world' | ecdc encode --codec model.ecdc -f sorted-base64
printf 'hello world' | ecdc encode --codec model.ecdc -f sorted-base64 | ecdc decode --codec model.ecdc -f sorted-base64
printf 'hello world' | ecdc encode --codec model.ecdc -f hex | ecdc decode --codec model.ecdc -f hex

# Length-declared codec decode
ecdc decode --codec len_model.ecdc input.enc --length 1024 -o output.txt

# Encoded token bit-length distribution histogram (json, txt, or svg)
ecdc encode --codec model.ecdc input.txt --histogram json
ecdc encode --codec model.ecdc input.txt --histogram txt
ecdc encode --codec model.ecdc input.txt --histogram svg -o hist.svg
```

Options:

- `-f, --format <binary|hex|sorted-base64>`: Wire encoding for `encode` output and `decode` input (default: `binary`; aliases: `bin`, `raw`, `sbase64`, `s64`).
- `--skip-shebang`: Force `decode` to skip a leading `#!...` line (automatically enabled when the `#!` header invokes `ecdc`).

---

## 3. Self-Extracting Files (`ecdc sfx`) & Executable Inputs

### Creating & Running Self-Extracting Files

`ecdc sfx` (or `ecdc encode --sfx`) prepends a `#!` shebang header directly ahead of the compressed bitstream and marks the output executable (`chmod +x` on Unix). Because `entropy-codec` intentionally has no archive/file metadata format, executing a self-extracting file simply decompresses its payload to `stdout`:

```bash
# Create an executable self-extracting file (works with EOS-delimited, length-declared, and --lz77 codecs)
ecdc sfx --codec model-lz77.ecdc corpus.txt -o corpus.sfx

# Run directly via kernel #! execution (decompresses to stdout)
./corpus.sfx > corpus.restored

# Or invoke via ecdc directly
ecdc ./corpus.sfx > corpus.restored
ecdc decode --codec model-lz77.ecdc corpus.sfx -o corpus.restored

# Portable PATH-based shebang + printable Sorted-Base64 payload
ecdc sfx --codec model.ecdc --env -f sorted-base64 corpus.txt -o corpus.s64.sfx
```

Options:

- `--sfx`, `--self-extract`: Enable self-extracting output on `ecdc encode`.
- `--interpreter <path>`: Override the `#!` interpreter path (default: canonical path to the current `ecdc` binary).
- `--env`: Emit `#!/usr/bin/env -S ecdc` for `PATH`-portable shebangs.
- Length-declared codecs automatically record `--length <N>` in the `#!` line; BPE codecs record `--bpe <abs_path>`.

### Using Executable / SFX Files as Inputs to `train`, `encode`, and `sfx`

Both `ecdc train` and `ecdc encode` / `ecdc sfx` accept self-extracting and executable inputs for efficient re-encoding or retraining without writing uncompressed temporary files to disk:

- **Default (`ecdc` SFX auto-decode)**: Any input file starting with an `ecdc` `#!` header (`#!...ecdc decode ...`) is **automatically decoded in-process** (zero subprocess overhead).
- **`-x` / `--exec` / `--exec-inputs`**: In addition to in-process `ecdc` SFX decoding, executes any other executable (`+x`) input file (such as a shell script, `zcat` wrapper, or data generator) and reads its `stdout`. Non-executable files in the same command are still read normally.
- **`--raw` / `--no-exec`**: Forces reading literal file bytes without decoding `#!` SFX headers or executing files.

```bash
# Retrain a new LZ77 codec directly from previously compressed .sfx corpora
ecdc train part1.sfx part2.sfx extra.txt -o v2-lz77.ecdc --order 2 --lz77

# Re-encode an existing .sfx archive with a newer codec (in-process decode -> encode)
ecdc sfx --codec v2-lz77.ecdc old_payload.sfx -o new_payload.sfx

# Train or encode directly from an executable generator / wrapper script
ecdc train -x ./decompress-logs.sh -o logs.ecdc --order 2 --lz77
ecdc encode -x --codec logs.ecdc ./decompress-logs.sh -o logs.enc

# Compress the literal bytes of a .sfx file instead of decompressing it
ecdc encode --raw --codec model.ecdc payload.sfx -o literal.enc
```

---

## 4. Transcoding, Analysis, Inspection, Benchmarking & Generation

### `ecdc transcode`

Directly transcodes between built-in prefix-free codes (`bytes`, `utf8`, `varint`):

```bash
ecdc transcode --from utf8 --to varint input.txt -o out.varint
ecdc transcode --from varint --to utf8 out.varint -o restored.txt
ecdc transcode --from utf8 --to varint input.txt -f sorted-base64
```

### `ecdc analyze`

Computes empirical entropy ($H_0 \dots H_k$), achieved bits/symbol, coding redundancy, compression ratio, and optional top-surprisal positions:

```bash
ecdc analyze --codec model.ecdc input.txt --surprisal
ecdc analyze --codec model.ecdc input.txt --json
ecdc analyze input.txt   # raw corpus H_0, H_1, H_2 without a codec
```

### `ecdc inspect`, `ecdc bench` & `ecdc generate`

```bash
ecdc inspect model.ecdc
ecdc bench --codec model.ecdc input.txt --iters 500
ecdc generate --codec model.ecdc --symbols 256 --seed 42
```

### `ecdc ui`

Launches the embedded native Studio UI HTTP server (see [docs/api.md](api.md) for the HTTP API and static WASM deployment):

```bash
ecdc ui --host 127.0.0.1 --port 7878 [--codec model.ecdc]
```

---

## 5. Wire Output Formats & Sorted-Base64 Specification

When emitting encoded bitstreams to text-oriented channels (CLI `stdout`, JSON, URLs, logs, or string-keyed databases), `ecdc` supports three wire formats via `-f` / `--format`:

| Format            | CLI Values                        | Expansion          | Printable / URL-Safe | Preserves Sort Order        |
| ----------------- | --------------------------------- | ------------------ | -------------------- | --------------------------- |
| **Binary**        | `binary` (default), `bin`, `raw`  | `1.00×`            | No                   | Yes (unsigned byte order)   |
| **Hex**           | `hex`, `hexadecimal`              | `2.00×`            | Yes (`0-9a-f`)       | Yes (ASCII order)           |
| **Sorted-Base64** | `sorted-base64`, `sbase64`, `s64` | `1.33×` (`⌈4n/3⌉`) | Yes (`-0-9A-Z_a-z`)  | **Yes (exact ASCII order)** |

### Sorted-Base64 Alphabet & Framing

Sorted-Base64 maps 6-bit values `0..=63` MSB-first to a strictly ASCII-ascending, URL-safe alphabet with **no `'='` padding**:

```text
-0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ_abcdefghijklmnopqrstuvwxyz
```

Omitting `'='` padding guarantees a strict order-isomorphism across arbitrary-length byte slices:
$$\forall\, a, b \in \{0..255\}^*:\quad a < b \iff \operatorname{sbase64}(a) < \operatorname{sbase64}(b)$$

Decoding ignores ASCII whitespace and rejects invalid lengths (`len % 4 == 1`), out-of-alphabet characters, or non-zero trailing pad bits.

---

## Multi-Codec Optimization, PCA, EM Training & `ecar em-refine`

See **[Multi-Codec Optimization, Cross-Codec PCA, Orthogonal LZ77 & Symbol-Level EM](multi-codec-optimization.md)** for full algorithmic details.

```bash
# Analyze a codec bank (summary stats + cross-codec PCA by default; opt-in .ecdb/CSV/JSONL DB)
ecdc bank-analyze --codec-dir library/ input.txt --pca-window 16 \
  --export-stats stats.json --export-pca pca.json --export-db symbols.ecdb

# Auto-select optimal single (.ecdc) or interleaved + orthogonal LZ77 (.ecic) SFX with dedup sidecars
ecdc sfx --codec-dir library/ --sidecar-dir ./sidecars --max-k 4 --lz77 input.txt -o out.sfx
./out.sfx > restored.txt

# Build / encode / decode interleaved bundles with orthogonal LZ77 (.ecic v2)
ecdc interleave-build --codecs prose.ecdc,markup.ecdc --lz77 -o combo.ecic
ecdc interleave-encode --codec combo.ecic input.txt -o out.bin
ecdc interleave-decode --codec combo.ecic --skip-shebang out.bin -o restored.txt

# Symbol-level masked EM successor codec training (Hard EM default, or --mode soft)
ecdc interleave-train --codecs a.ecdc,b.ecdc --train train.txt --val val.txt \
  --mode hard --iters 6 --order 2 --max-states 512 --strategy range --lz77 \
  --out-dir ./successors -o evolved.ecic

# In-place monotonic-shrink EM optimization + final compaction of an existing .ecar archive
# Seeds 10 new codecs from largest least-compressed outliers and reinforces over 8 expanding
# random-sample EM generations (2k -> 50k articles), then applies in-place & compacts.
# (Omit -o to atomically replace archive.ecar in place.)
ecar optimize archive.ecar [-o archive-refined.ecar] \
  --num-seeds 10 --generations 8 --sample-start 2000 --sample-end 50000 \
  --order 6 --max-states 2048 --strategy range --lz77 --interleave --verify
```
