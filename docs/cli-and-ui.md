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
- `--sort-preserving`: Compile with **Garsia-Wachs** optimal alphabetic codes.
- `--gilbert-moore`: Compile with **Gilbert-Moore** alphabetic codes.
- `--arithmetic`: Compile with bit-renormalizing arithmetic coder.
- `--range`: Compile with byte-renormalizing range coder.
- `--max-states <N>`: Maximum Markov states to retain (default: `256`, `512` for UTF-8).
- `--min-count <N>`: Minimum observations for non-root contexts (default: `4`).
- `--max-code-len <N>`: Maximum prefix codeword length in bits (default: `15`).
- `--length-declared`: Compile without an `EOS` sentinel (smaller codebooks, requires `--length` on decode).

### `ecdc encode` / `ecdc decode`

```bash
# File I/O
ecdc encode --codec model.ecdc input.txt -o input.enc
ecdc decode --codec model.ecdc input.enc -o output.txt

# Stdin / Stdout pipes
cat input.txt | ecdc encode --codec model.ecdc | ecdc decode --codec model.ecdc

# Length-declared codec decode
ecdc decode --codec len_model.ecdc input.enc --length 1024 -o output.txt

# Output encoded token bit-length distribution histogram (json, txt, or svg)
ecdc encode --codec model.ecdc input.txt --histogram json
ecdc encode --codec model.ecdc input.txt --histogram txt
ecdc encode --codec model.ecdc input.txt --histogram svg -o hist.svg
```

### `ecdc transcode`
Directly transcodes between built-in prefix-free codes (`bytes`, `utf8`, `varint`):

```bash
ecdc transcode --from utf8 --to varint input.txt -o out.varint
ecdc transcode --from varint --to utf8 out.varint -o restored.txt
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
| `POST /api/train` | `?order&max_states&alphabet&strategy&framing&word_vocab`; body = raw corpus | JSON codec inspect metadata (`handle`, `num_states`, `word_vocab`, …) |
| `POST /api/load` | body = raw `.ecdc` bytes | JSON codec inspect metadata |
| `GET /api/save` | `?handle=H` | `application/octet-stream` `.ecdc` bytes |
| `GET /api/inspect` | `?handle=H` | JSON codec metadata |
| `POST /api/encode` | `?handle=H&eos=0\|1`; body = raw bytes | `application/octet-stream` encoded bytes + `X-Elapsed-Us` header |
| `POST /api/histogram` | `?handle=H&format=json\|txt\|svg`; body = raw bytes | Encoded token bit-length histogram (`application/json`, `text/plain`, or `image/svg+xml`) + `X-Elapsed-Us` header |
| `POST /api/decode` | `?handle=H&eos=0\|1&len=N`; body = encoded bytes | `application/octet-stream` decoded bytes + `X-Elapsed-Us` header |
| `POST /api/analyze` | `?handle=H`; body = raw bytes | JSON `{ symbol_count, bits_per_symbol, empirical_h0, empirical_h_order, redundancy_bits, compression_ratio, surprisal: [...] }` |
| `POST /api/sort-check` | `?handle=H`; body = newline-separated UTF-8 keys | JSON `{ preserved, items: [{ key, hex, bytes, orig_rank, enc_rank }] }` |
| `POST /api/bench` | `?handle=H&iters=N&eos=0\|1`; body = raw bytes | JSON `{ raw_bytes, encoded_bytes, ratio, encode_mb_s, decode_mb_s, iters }` |
