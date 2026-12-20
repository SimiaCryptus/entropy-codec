# API Reference (Rust, Embedded HTTP Server & WebAssembly)

`entropy-codec` exposes four programmatic surfaces built on the same zero-dependency `#![no_std]` core:

1. **Rust Library (`entropy-codec`)** — `#![no_std]` + `alloc` (optional `std` feature for `std::io` helpers).
2. **Embedded Studio HTTP API (`ecdc ui`)** — Multi-threaded native HTTP/1.1 API.
3. **Static WebAssembly ABI (`ecdc.wasm`)** — Zero-glue `wasm32-unknown-unknown` module with ES6 `WasmBackend`.
4. **C-ABI FFI (`entropy-codec-ffi`)** — See [docs/ffi.md](ffi.md).

---

## 1. Rust Library API (`entropy-codec`)

Add `entropy-codec` to `Cargo.toml`:

```toml
[dependencies]
entropy-codec = { path = "crates/entropy-codec" }
# For #![no_std] + alloc:
# entropy-codec = { path = "crates/entropy-codec", default-features = false }
```

### Training & Compilation

- **`MarkovTrainer::new(MarkovConfig)`**:
  - Presets: `MarkovConfig::bytes(order)`, `MarkovConfig::utf8(order)`, `MarkovConfig::tokens(vocab_size, order)`, `MarkovConfig::words(vocab_size, order)`.
  - Feeding: `feed_bytes(&[u8])`, `feed_str(&str)`, `feed_symbols(&[u32])`, `feed_words(&[u8], &WordDictionary)`.
  - `trainer.build() -> Result<MarkovModel, CodecError>`.
- **`CodecConfig`** (defaults to `CanonicalHuffman` + `Framing::LengthDeclared`, `lz77: None`):
  - Builders: `CodecConfig::huffman()`, `fuzzy_huffman()`, `sort_preserving()` (Garsia-Wachs), `arithmetic()`, `range()`.
  - Modifiers: `.with_strategy(...)`, `.with_framing(Framing::EosDelimited)`, `.with_max_code_len(u8)`, `.with_cdf_bits(u8)`, `.with_fuzzy_seed(u64)`, `.with_lz77(Lz77Config)`.
- **`Lz77Config`**:
  - `Lz77Config::default()` (`window_size: 32768`, `min_match: 4`, `max_match: 258`, `max_chain: 32`, `lazy_match: true`).
  - `Lz77Config::fast()` (`window_size: 16384`, `max_chain: 8`, `lazy_match: false`).
  - `Lz77Config::small_window(window_size)` + `.with_window_size`, `.with_min_match`, `.with_max_match`, `.with_max_chain`, `.with_lazy_match`.
- **`CompiledCodec::compile(&model, config)`** / **`CompiledCodec::compile_words(&model, dict, config)`** / **`CompiledCodec::train_neural_{bytes,str,symbols,words}`**.
- Serialization: `codec.to_bytes() -> Vec<u8>` and `CompiledCodec::from_bytes(&[u8]) -> Result<CompiledCodec, CodecError>`.

### Encoding & Decoding

- **Length-Declared (library default, zero EOS overhead)**:
  - Bytes: `encode_bytes(&[u8])`, `encode_bytes_into(&[u8], &mut [u8])`, `decode_bytes_exact(&[u8], usize)`, `decode_bytes_into_exact(&[u8], &mut [u8])`.
  - UTF-8: `encode_str(&str)`, `decode_str_exact(&[u8], usize)`.
  - Symbols (BPE / ASCII / custom): `encode_symbols(&[u32])`, `decode_symbols_exact(&[u8], usize)`.
  - Words: `encode_words(&[u8]) -> (Vec<u8>, usize)`, `decode_words_exact(&[u8], usize)`.
- **EOS-Delimited (self-framing)**:
  - `encode_bytes_eos`, `encode_bytes_into_eos`, `decode_bytes_eos`, `encode_str_eos`, `decode_str_eos`, `encode_symbols_eos`, `decode_symbols_eos`, `encode_words_eos`, `decode_words_eos`.
- **Wire Formats (`OutputFormat`)**:
  - `OutputFormat::Binary`, `OutputFormat::Hex`, `OutputFormat::SortedBase64` (`encode_hex`, `decode_hex`, `encode_sorted_base64`, `decode_sorted_base64`).
- **Analysis, Histograms & Generation**:
  - `analyze_bytes`, `analyze_symbols`, `evaluate_codec_bytes`, `evaluate_codec_symbols`, `evaluate_codec_words`, `trace_surprisal`, `trace_word_surprisal`, `kl_divergence_bytes`.
  - `encode_{bytes,str,symbols,words}_histogram` and `BitLengthHistogram::render(HistogramFormat::{Json, Txt, Svg})`.
  - `generate_symbols`, `generate_bytes`, `generate_symbols_from_bytes`.
- **Direct Transcoding**: `Transcoder::new(src_code, dst_code)` over `ByteCode`, `Utf8Code`, `VarIntCode`, `FixedWidthCode`, `StaticPrefixCode`.

---

## 2. Embedded Studio HTTP API (`ecdc ui`)

Start the single-binary native server (all Studio HTML/CSS/ES6 assets are embedded via `include_str!`):

```bash
ecdc ui --host 127.0.0.1 --port 7878 [--codec model.ecdc]
```

| Method & Path          | Query Params / Body                                                                                                                                                           | Response                                                                                                                                    |
| ---------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------- |
| `GET /api/health`      | —                                                                                                                                                                             | JSON `{ mode: "native", version, threads, preloaded_codec }`                                                                                |
| `POST /api/train`      | `?order&max_states&alphabet&strategy&framing&bpe_vocab&word_vocab&fuzzy_seed&lz77&lz77_window&lz77_min_match&lz77_max_match&lz77_max_chain&lz77_lazy&nn_*`; body = raw corpus | JSON codec inspect metadata (`handle`, `num_states`, `word_vocab`, `bpe_vocab`, `neural`, `lz77`, `sort_preserving`, …)                     |
| `POST /api/load`       | body = raw `.ecdc` bytes                                                                                                                                                      | JSON codec inspect metadata                                                                                                                 |
| `POST /api/attach-bpe` | `?handle=H`; body = `.bpe.txt` bytes                                                                                                                                          | Updated JSON codec inspect metadata                                                                                                         |
| `GET /api/save`        | `?handle=H`                                                                                                                                                                   | `application/octet-stream` `.ecdc` bytes                                                                                                    |
| `GET /api/save-bpe`    | `?handle=H`                                                                                                                                                                   | `text/plain` `.bpe.txt` merge table                                                                                                         |
| `GET /api/inspect`     | `?handle=H`                                                                                                                                                                   | JSON codec metadata                                                                                                                         |
| `POST /api/encode`     | `?handle=H&eos=0\|1`; body = raw bytes                                                                                                                                        | `application/octet-stream` encoded bytes + `X-Elapsed-Us`, `X-Symbol-Count` headers                                                         |
| `POST /api/decode`     | `?handle=H&eos=0\|1&len=N`; body = encoded bytes                                                                                                                              | `application/octet-stream` decoded bytes + `X-Elapsed-Us` header                                                                            |
| `POST /api/histogram`  | `?handle=H&format=json\|txt\|svg`; body = raw bytes                                                                                                                           | Bit-length histogram (`application/json`, `text/plain`, or `image/svg+xml`) + `X-Elapsed-Us` header                                         |
| `POST /api/analyze`    | `?handle=H`; body = raw bytes                                                                                                                                                 | JSON `{ symbol_count, total_bits, bits_per_symbol, empirical_h0, empirical_h_order, redundancy_bits, compression_ratio, surprisal: [...] }` |
| `POST /api/sort-check` | `?handle=H`; body = newline-separated UTF-8 keys                                                                                                                              | JSON `{ preserved, items: [{ key, hex, sorted_base64, bytes, orig_rank, enc_rank }] }`                                                      |
| `POST /api/bench`      | `?handle=H&iters=N&eos=0\|1`; body = raw bytes                                                                                                                                | JSON `{ raw_bytes, encoded_bytes, ratio, encode_mb_s, decode_mb_s, iters }`                                                                 |
| `POST /api/generate`   | `?handle=H&symbols=N&seed=U64&stop_on_eos=0\|1`; optional body = raw random bytes                                                                                             | JSON `{ text, hex_bits, symbols, bytes, bits_consumed, seed, hit_eos, elapsed_us }`                                                         |

---

## 3. Static WebAssembly (`ecdc.wasm`) & Dual-Backend Studio UI

Build the zero-dependency `ecdc.wasm` binary and serve `web/` from any static host:

```bash
rustup target add wasm32-unknown-unknown
./web/build-wasm.sh
python3 -m http.server 8080 --directory web
```

`web/backend.js` automatically probes `GET /api/health` and uses `NativeBackend` when served by `ecdc ui`, falling back seamlessly to `WasmBackend` (`web/wasm-bridge.js`) on static hosts. Append `?backend=wasm` to force WebAssembly mode locally.

### Key WASM Exports (`crates/entropy-codec-wasm`)

- Memory & result buffers: `ecdc_wasm_alloc`, `ecdc_wasm_dealloc`, `ecdc_wasm_result_ptr`, `ecdc_wasm_result_len`, `ecdc_wasm_error_ptr`, `ecdc_wasm_error_len`, `ecdc_wasm_last_symbol_count`.
- Training & lifecycle:
  - `ecdc_wasm_train(corpus_ptr, corpus_len, order, max_states, alphabet_id, strategy_id, framing_id) -> handle`
  - `ecdc_wasm_train_lz77(..., window_size, min_match, max_match, max_chain, lazy_match) -> handle`
  - `ecdc_wasm_train_neural(...) -> handle`
  - `ecdc_wasm_load`, `ecdc_wasm_attach_bpe`, `ecdc_wasm_save`, `ecdc_wasm_save_bpe`, `ecdc_wasm_inspect`, `ecdc_wasm_free_codec`.
- Operations: `ecdc_wasm_encode`, `ecdc_wasm_decode`, `ecdc_wasm_encode_histogram`, `ecdc_wasm_analyze`, `ecdc_wasm_sort_check`, `ecdc_wasm_bench`, `ecdc_wasm_generate`.
