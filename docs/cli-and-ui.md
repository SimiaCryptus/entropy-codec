# CLI (`ecdc`) & Dual-Backend Web UI Guide

## 1. `ecdc` CLI Reference

The CLI defaults to **EOS-delimited framing** so files and Unix pipes (`stdin`/`stdout`) are self-delimiting without an external length header.

### `ecdc train`
Trains an $n$-gram Markov model from one or more corpus files and saves a compiled `.ecdc` codec.

```bash
ecdc train <corpus>... -o <model.ecdc> [OPTIONS]
```

Options:
- `--order <N>`: Markov context order (default: `1`; use `0` for `n=1` unigram or `1` for `n=2` bigram with `--alphabet words`).
- `--alphabet <bytes|ascii|utf8|tokens|words>`: Symbol alphabet (default: `bytes`). `words` segments input into prefix-free delimiter-terminated words, embeds the top `--word-vocab` frequent words directly in `.ecdc`, and losslessly escapes unseen words.
- `--word-vocab <N>`: Maximum frequent-word dictionary size for `--alphabet words` (default: `2048`).
- `--bpe-vocab <N>`: Target vocab size for `--alphabet tokens` (default: `512`).
- `--fuzzy-huffman`: Compile with **Fuzzy Huffman** (length-limited Package-Merge with randomized 0/1 branch polarity at every internal node).
- `--fuzzy-seed <u64>`: Deterministic PRNG seed for `--fuzzy-huffman` (default: random OS entropy).
- `--sort-preserving`: Compile with **Garsia-Wachs** optimal alphabetic codes.
- `--gilbert-moore`: Compile with **Gilbert-Moore** alphabetic codes.
- `--arithmetic`: Compile with bit-renormalizing arithmetic coder.
- `--range`: Compile with byte-renormalizing range coder.
- `--max-states <N>`: Maximum Markov states to retain (default: `256`, `512` for UTF-8).
- `--min-count <N>`: Minimum observations for non-root contexts (default: `4`).
- `--max-code-len <N>`: Maximum prefix codeword length in bits (default: `15`).
- `--length-declared`: Compile without an `EOS` sentinel (smaller codebooks, requires `--length` on decode).
- `--lz77`: Enable integrated LZ77 sliding-window backreference compression (disables sort-preservation).
- `--lz77-window <N>`: LZ77 sliding window size in symbols (`64..=65536`, default: `32768`; implies `--lz77`).
- `--lz77-min-match <N>`: Minimum LZ77 match length in symbols (`2..=16`, default: `4`; implies `--lz77`).
- `--lz77-max-match <N>`: Maximum LZ77 match length in symbols (`min_match..=4096`, default: `258`; implies `--lz77`).
- `--lz77-max-chain <N>`: Maximum hash-chain probe depth (`1..=512`, default: `32`; implies `--lz77`).
- `--lz77-no-lazy`: Disable lazy matching for faster greedy encoding (implies `--lz77`).

### `ecdc encode` / `ecdc decode`

```bash
# File I/O (default: raw binary)
ecdc encode --codec model.ecdc input.txt -o input.enc
ecdc decode --codec model.ecdc input.enc -o output.txt

# Stdin / Stdout pipes
cat input.txt | ecdc encode --codec model.ecdc | ecdc decode --codec model.ecdc

# Printable, byte-efficient, sort-preserving text output (--format / -f)
printf 'hello world' | ecdc encode --codec model.ecdc --format sorted-base64
printf 'hello world' | ecdc encode --codec model.ecdc -f sorted-base64 | ecdc decode --codec model.ecdc -f sorted-base64
printf 'hello world' | ecdc encode --codec model.ecdc -f hex | ecdc decode --codec model.ecdc -f hex

# Length-declared codec decode
ecdc decode --codec len_model.ecdc input.enc --length 1024 -o output.txt

# Output encoded token bit-length distribution histogram (json, txt, or svg)
ecdc encode --codec model.ecdc input.txt --histogram json
ecdc encode --codec model.ecdc input.txt --histogram txt
ecdc encode --codec model.ecdc input.txt --histogram svg -o hist.svg
```

Options:
- `-f, --format <binary|hex|sorted-base64>`: Wire encoding for `encode` output and `decode` input (default: `binary`; aliases: `bin`, `raw`, `sbase64`, `s64`).
- `--skip-shebang`: Force `decode` to skip a leading `#!...` line (automatically enabled when a `#!` header mentions `ecdc`).

### `ecdc sfx` (Self-Extracting Files)
Creates a self-extracting file with a `#!` shebang header and executable permissions (`chmod +x` on Unix). Because `entropy-codec` intentionally has no file/archive metadata format, executing the file directly simply decompresses its payload to `stdout`:

```bash
# Create an executable self-extracting file (EOS-delimited or length-declared, with or without --lz77)
ecdc sfx --codec model.ecdc input.txt -o payload.sfx

# Execute directly to decompress to stdout (kernel invokes #! header)
./payload.sfx > restored.txt

# Or pass the self-extracting file directly to `ecdc` (or `ecdc decode`)
ecdc ./payload.sfx > restored.txt
ecdc decode --codec model.ecdc payload.sfx -o restored.txt

# Portable PATH-based shebang + printable Sorted-Base64 body
ecdc sfx --codec model.ecdc --env -f sorted-base64 input.txt -o payload.s64.sfx
```

Options:
- `--sfx` / `--self-extract`: Also available as a flag on `ecdc encode`.
- `--interpreter <path>`: Override the `#!` interpreter path (default: canonical path to the current `ecdc` binary).
- `--env`: Use `#!/usr/bin/env -S ecdc` for `PATH`-portable shebangs.
- Supports all `--format` options (`binary`, `hex`, `sorted-base64`), `--bpe`, and length-declared codecs (automatically records `--length <N>` in the `#!` line).

### `ecdc transcode`
Directly transcodes between built-in prefix-free codes (`bytes`, `utf8`, `varint`), with optional `--format <binary|hex|sorted-base64>`:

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
# Without --codec, reports raw corpus H_0, H_1, H_2:
ecdc analyze input.txt
```

### `ecdc inspect` & `ecdc bench`

```bash
ecdc inspect model.ecdc
ecdc bench --codec model.ecdc input.txt --iters 500
```

---

## 2. Launching the Studio UI

### Mode A: Embedded Native Server (`ecdc ui`)
All HTML, CSS, and ES6 files are compiled directly into the `ecdc` binary via `include_str!`. Running `ecdc ui` starts a multi-threaded native HTTP/1.1 server:

```bash
ecdc ui --host 127.0.0.1 --port 7878 [--codec model.ecdc]
```

Open `http://127.0.0.1:7878` in a browser. The header badge will show **`⚡ Native Server`**.

### Mode B: Static Website + WebAssembly (`ecdc.wasm`)
To deploy `web/` on any static host (GitHub Pages, S3, Cloudflare Pages, nginx, or local `python3 -m http.server`):

```bash
rustup target add wasm32-unknown-unknown
./web/build-wasm.sh
python3 -m http.server 8080 --directory web
```

When opened on a static host, `web/backend.js` detects that `/api/health` is absent and loads `./ecdc.wasm` via `WebAssembly.instantiateStreaming` (with automatic `ArrayBuffer` fallback). The header badge will show **`🕸️ WebAssembly`**.

You can also force WASM mode even when testing locally by appending `?backend=wasm` to the URL.

---

## 3. Native Server HTTP API

The embedded `ecdc ui` server exposes the following endpoints (matched 1:1 by `web/wasm-bridge.js`):

| Method & Path | Query Params / Body | Response |
|---------------|---------------------|----------|
| `GET /api/health` | — | JSON `{ mode: "native", version, threads, preloaded_codec }` |
| `POST /api/train` | `?order&max_states&alphabet&strategy&framing&word_vocab&lz77&lz77_window&lz77_min_match&lz77_max_match&lz77_max_chain&lz77_lazy`; body = raw corpus | JSON codec inspect metadata (`handle`, `num_states`, `word_vocab`, `lz77`, …) |
| `POST /api/load` | body = raw `.ecdc` bytes | JSON codec inspect metadata |
| `GET /api/save` | `?handle=H` | `application/octet-stream` `.ecdc` bytes |
| `GET /api/inspect` | `?handle=H` | JSON codec metadata |
| `POST /api/encode` | `?handle=H&eos=0\|1`; body = raw bytes | `application/octet-stream` encoded bytes + `X-Elapsed-Us` header |
| `POST /api/histogram` | `?handle=H&format=json\|txt\|svg`; body = raw bytes | Encoded token bit-length histogram (`application/json`, `text/plain`, or `image/svg+xml`) + `X-Elapsed-Us` header |
| `POST /api/decode` | `?handle=H&eos=0\|1&len=N`; body = encoded bytes | `application/octet-stream` decoded bytes + `X-Elapsed-Us` header |
| `POST /api/analyze` | `?handle=H`; body = raw bytes | JSON `{ symbol_count, bits_per_symbol, empirical_h0, empirical_h_order, redundancy_bits, compression_ratio, surprisal: [...] }` |
| `POST /api/sort-check` | `?handle=H`; body = newline-separated UTF-8 keys | JSON `{ preserved, items: [{ key, hex, sorted_base64, bytes, orig_rank, enc_rank }] }` |
| `POST /api/bench` | `?handle=H&iters=N&eos=0\|1`; body = raw bytes | JSON `{ raw_bytes, encoded_bytes, ratio, encode_mb_s, decode_mb_s, iters }` |

---

## 4. Wire Output Formats & Sorted-Base64 Specification

When emitting encoded bitstreams to text-oriented channels (CLI `stdout`, JSON, URLs, logs, or string-keyed databases), `ecdc` supports three wire formats via `-f` / `--format` (and `entropy_codec::OutputFormat` in Rust):

| Format | CLI Values | Expansion | Printable / URL-Safe | Preserves Sort Order |
|--------|------------|-----------|----------------------|----------------------|
| **Binary** | `binary` (default), `bin`, `raw` | `1.00×` | No | Yes (unsigned byte order) |
| **Hex** | `hex`, `hexadecimal` | `2.00×` | Yes (`0-9a-f`) | Yes (ASCII order) |
| **Sorted-Base64** | `sorted-base64`, `sbase64`, `s64` | `1.33×` (`⌈4n/3⌉`) | Yes (`-0-9A-Z_a-z`) | **Yes (exact ASCII order)** |

### Why Standard Base64 Breaks Sort Order
RFC 4648 Base64 maps values `0..63` to `A-Z` (ASCII 65–90), `a-z` (97–122), `0-9` (48–57), `+` (43), `/` (47), and pads with `=` (61). Because digits and `+`/`/` have lower ASCII codes than letters, sorting Base64 strings does **not** match unsigned byte order.

### Sorted-Base64 Alphabet
Sorted-Base64 maps the 64 six-bit values `0..=63` to a strictly ASCII-ascending, URL- and filename-safe alphabet:

```text
Index :  0   1..10       11..36                      37   38..63
Char  :  -   0123456789  ABCDEFGHIJKLMNOPQRSTUVWXYZ  _    abcdefghijklmnopqrstuvwxyz
ASCII :  45  48..57      65..90                      95   97..122
```

Full 64-character table:
```text
-0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ_abcdefghijklmnopqrstuvwxyz
```

### Bit Packing & Unpadded Framing
- Input bytes are grouped MSB-first (big-endian) into 6-bit chunks:
  - **3 bytes** `(b0, b1, b2)` → **4 chars**: `b0 >> 2`, `((b0 & 3) << 4) | (b1 >> 4)`, `((b1 & 15) << 2) | (b2 >> 6)`, `b2 & 63`.
  - **2 trailing bytes** `(b0, b1)` → **3 chars** (last char has 2 trailing zero bits): `b0 >> 2`, `((b0 & 3) << 4) | (b1 >> 4)`, `(b1 & 15) << 2`.
  - **1 trailing byte** `(b0)` → **2 chars** (last char has 4 trailing zero bits): `b0 >> 2`, `(b0 & 3) << 4`.
  - **0 bytes** → empty string `""`.
- **No `'='` padding**: Trailing `'='` (ASCII 61 > `'-'` ASCII 45) would invert prefix comparisons such as `[0x00]` (`"--=="`) vs `[0x00, 0x00]` (`"---="`). Omitting padding guarantees a **strict order-isomorphism** across all byte slices of arbitrary length:
  $$\forall\, a, b \in \{0..255\}^*:\quad a < b \iff \operatorname{sbase64}(a) < \operatorname{sbase64}(b)$$
- **Decoding rules**: ASCII whitespace is ignored (so newline-terminated CLI outputs decode cleanly). Lengths with `len % 4 == 1`, characters outside the 64-char alphabet, and non-zero trailing pad bits are rejected with `CodecError::InvalidFormat`.
