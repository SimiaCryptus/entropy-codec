# Embedding & Host Integration Guide

**Entropy Codec** is built with zero external dependencies across three embeddable targets so you can integrate `.ecdc` training, encoding, decoding, surprisal analysis, and `.ecar` archive reading into web apps, native binaries, or `#![no_std]` firmware:

1. **WebAssembly (`ecdc.wasm` + `web/wasm-bridge.js`)** — Zero-dependency ES6 module for browsers, Web Workers, and Node.js.
2. **C-ABI FFI (`libentropy_codec.a` / `.so` / `.dylib` / `.dll` + `entropy_codec.h`)** — Caller-owned buffer C99 interface usable from C, C++, Python (`ctypes`), Go (`cgo`), Zig, and Swift.
3. **Rust `#![no_std]` Core Crate (`entropy-codec`)** — Pure `core + alloc` library with zero-allocation hot paths (`encode_bytes_into` / `decode_bytes_into_exact`).

---

## 1. Browser & ES Module Embedding (WebAssembly)

### 1.1 Quick Start (Zero Bundler)

Copy `web/wasm-bridge.js` and `web/ecdc.wasm` (built via `./web/build-wasm.sh`) into your static assets directory and import `WasmBackend` directly:

```html
<script type="module">
  import { WasmBackend } from './wasm-bridge.js';

  // Instantiate an isolated WASM instance (safe to create multiple instances)
  const wasm = await WasmBackend.init('./ecdc.wasm');

  const enc = new TextEncoder();
  const dec = new TextDecoder();

  // Train a sort-preserving order-2 Markov codec in-browser
  const corpus = enc.encode('The quick brown fox jumps over the lazy dog. '.repeat(16));
  const { handle, info } = await wasm.train(corpus, {
    alphabet: 'bytes',
    order: 2,
    max_states: 256,
    strategy: 'garsia_wachs',
    framing: 'eos_delimited',
  });

  // Encode & decode round-trip
  const sample = enc.encode('The quick brown fox');
  const encoded = await wasm.encode(handle, sample);
  const decoded = await wasm.decode(handle, encoded, sample.length);
  console.assert(dec.decode(decoded) === 'The quick brown fox');

  // Export portable .ecdc bytes and free handle when done
  const ecdcBytes = await wasm.saveCodec(handle);
  wasm.freeCodec?.(handle);
</script>
```

### 1.2 Loading a Pre-Trained `.ecdc` Model

```js
import { WasmBackend } from './wasm-bridge.js';

const wasm = await WasmBackend.init('/assets/ecdc.wasm');
const ecdcBuf = new Uint8Array(await (await fetch('/models/english.ecdc')).arrayBuffer());
const { handle, info } = await wasm.loadCodec(ecdcBuf);

const compressed = await wasm.encode(handle, new TextEncoder().encode('hello world'));
const restored = await wasm.decode(handle, compressed);
```

### 1.3 `WasmBackend` API & Options Reference

| Method                                  | Signature                                                                                 | Description                                                                                                                                                                                                                                                                                                               |
| :-------------------------------------- | :---------------------------------------------------------------------------------------- | :------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `WasmBackend.init`                      | `(wasmUrl = './ecdc.wasm') => Promise<WasmBackend>`                                       | Fetches and instantiates `ecdc.wasm` (uses `instantiateStreaming` with `ArrayBuffer` fallback for servers without `application/wasm`).                                                                                                                                                                                    |
| `train`                                 | `(corpusBytes: Uint8Array, opts) => Promise<{ handle, info }>`                            | Trains a codec (`alphabet`: `'bytes' \| 'utf8' \| 'tokens' \| 'words'`; `order`: `0..8`; `max_states`: `1..8192`; `strategy`: `'huffman' \| 'garsia_wachs' \| 'gilbert_moore' \| 'fuzzy_huffman' \| 'arithmetic' \| 'range' \| 'neural'`; `framing`: `'eos_delimited' \| 'length_declared'`; optional `lz77` / `neural`). |
| `loadCodec`                             | `(ecdcBytes: Uint8Array) => Promise<{ handle, info }>`                                    | Parses and CRC-verifies a `.ecdc` or `.ecic` binary artifact.                                                                                                                                                                                                                                                             |
| `saveCodec`                             | `(handle: number) => Promise<Uint8Array>`                                                 | Serializes an active codec handle back to canonical `.ecdc` bytes.                                                                                                                                                                                                                                                        |
| `encode`                                | `(handle: number, inputBytes: Uint8Array) => Promise<Uint8Array>`                         | Encodes plaintext bytes into a compressed bitstream.                                                                                                                                                                                                                                                                      |
| `decode`                                | `(handle: number, encodedBytes: Uint8Array, expectedLen?: number) => Promise<Uint8Array>` | Decodes a compressed bitstream (`expectedLen` required for `length_declared` framing).                                                                                                                                                                                                                                    |
| `analyze`                               | `(handle: number, inputBytes: Uint8Array) => Promise<object>`                             | Computes empirical entropy, bits/symbol, redundancy, and per-symbol surprisal trace.                                                                                                                                                                                                                                      |
| `ecarPack` / `ecarList` / `ecarExtract` | Archive helpers                                                                           | Packs, inspects, and extracts `.ecar` archives in-browser.                                                                                                                                                                                                                                                                |

### 1.4 Multi-Instance Safety, Lifecycle & Bundle Footprint

- **Zero Global Pollution**: `wasm-bridge.js` exports a pure ES class with no `window.*` globals. Calling `WasmBackend.init()` multiple times creates independent WASM linear memories with zero shared mutable state.
- **Asset Size**: `web/ecdc.wasm` is ~1.1 MB uncompressed (~350–400 KB Brotli/Gzipped); `web/wasm-bridge.js` is ~18 KB with zero dependencies.
- **CSP Compatibility**: Requires `'wasm-unsafe-eval'` (standard for WebAssembly in browsers) and `connect-src 'self'` (for fetching `ecdc.wasm` and any `.ecdc` model files). Makes zero external network requests and never calls `eval` or `new Function`.

---

## 2. C-ABI FFI Embedding (`entropy-codec-ffi`)

Build the static and shared libraries:

```bash
cargo build --release -p entropy-codec-ffi
```

Include [`crates/entropy-codec-ffi/include/entropy_codec.h`](../crates/entropy-codec-ffi/include/entropy_codec.h):

```c
#include <stdio.h>
#include <string.h>
#include "entropy_codec.h"

int main(void) {
    const char *corpus = "The quick brown fox jumps over the lazy dog. ";
    EcdcCodec *codec = NULL;

    // Strategy 2 = Garsia-Wachs (sort-preserving), Framing 1 = EOS-delimited
    if (ecdc_train_bytes((const uint8_t *)corpus, strlen(corpus),
                         2, 256, 2, 1, &codec) != ECDC_OK) {
        return 1;
    }

    const char *msg = "The quick brown fox";
    uint8_t enc[256], dec[256];
    size_t enc_len = sizeof(enc), dec_len = sizeof(dec);

    ecdc_encode_eos(codec, (const uint8_t *)msg, strlen(msg), enc, sizeof(enc), &enc_len);
    ecdc_decode_eos(codec, enc, enc_len, dec, sizeof(dec), &dec_len);

    printf("Compressed %zu B -> %zu B (decoded %zu B)\n", strlen(msg), enc_len, dec_len);
    ecdc_codec_free(codec);
    return 0;
}
```

### Memory & Threading Contract

- **Caller-Owned Buffers**: All output buffers are allocated and owned by the caller; pass `out_ptr = NULL` to query required capacity (`ECDC_BUFFER_TOO_SMALL` sets `*out_len`).
- **Thread Safety**: A compiled `EcdcCodec *` is immutable after creation and safe to read concurrently across threads. Free once with `ecdc_codec_free`.
- Full C API reference: [`docs/ffi.md`](./ffi.md).

---

## 3. Rust `#![no_std]` Crate Embedding (`entropy-codec`)

Add the core crate with `default-features = false` for embedded, kernel, or custom WASM targets (`core + alloc`, zero external crates):

```toml
[dependencies]
entropy-codec = { path = "crates/entropy-codec", default-features = false }
```

### Zero-Allocation Hot Path

```rust
use entropy_codec::{CodecConfig, CompiledCodec, MarkovConfig, MarkovTrainer};

let mut trainer = MarkovTrainer::new(MarkovConfig::bytes(2)).unwrap();
trainer.feed_bytes(b"{\"ok\":true,\"id\":1}\n{\"ok\":true,\"id\":2}\n");
let codec = CompiledCodec::compile(&trainer.build().unwrap(), CodecConfig::huffman()).unwrap();

let input = b"{\"ok\":true,\"id\":3}\n";
let mut enc_buf = [0u8; 128];
let mut dec_buf = [0u8; 128];

let enc_len = codec.encode_bytes_into(input, &mut enc_buf).unwrap();
let dec_len = codec.decode_bytes_into_exact(&enc_buf[..enc_len], input.len(), &mut dec_buf).unwrap();
assert_eq!(&dec_buf[..dec_len], input);
```

Full Rust and HTTP API reference: [`docs/api.md`](./api.md).
