# C-ABI FFI Reference (`entropy-codec-ffi`)

`entropy-codec-ffi` builds both a shared library (`libentropy_codec.so` / `.dylib` / `.dll`) and a static library (`libentropy_codec.a`), paired with the C99 header [`crates/entropy-codec-ffi/include/entropy_codec.h`](../crates/entropy-codec-ffi/include/entropy_codec.h).

## Building & Linking

```bash
cargo build --release -p entropy-codec-ffi
```

Artifacts are emitted to `target/release/`:

- `target/release/libentropy_codec.a` (static)
- `target/release/libentropy_codec.so` (shared on Linux)

### Static Linking (Linux)

```bash
gcc -O2 -I crates/entropy-codec-ffi/include your_app.c \
    target/release/libentropy_codec.a -lpthread -ldl -lm -o your_app
```

### Dynamic Linking (Linux)

```bash
gcc -O2 -I crates/entropy-codec-ffi/include your_app.c \
    -L target/release -lentropy_codec -Wl,-rpath,'$ORIGIN/target/release' -o your_app
```

---

## Memory Ownership Model

- **Codec handles (`EcdcCodec *`)** are heap-allocated by `ecdc_train_bytes` or `ecdc_codec_load` and must be freed with `ecdc_codec_free`.
- **All output buffers** (`ecdc_encode`, `ecdc_decode_exact`, `ecdc_encode_eos`, `ecdc_decode_eos`, `ecdc_codec_save`, `ecdc_encode_histogram`) are **caller-owned**. No cross-FFI `free()` is required for data buffers.
- For variable-size outputs (`ecdc_codec_save`, `ecdc_decode_eos`, `ecdc_encode_histogram`), passing `out_ptr = NULL` or an undersized `out_cap` returns `ECDC_BUFFER_TOO_SMALL` and writes the exact required byte length into `*out_len`.

---

## Status Codes (`EcdcStatus`)

| Code | Name                    | Meaning                                                              |
| ---- | ----------------------- | -------------------------------------------------------------------- |
| `0`  | `ECDC_OK`               | Success                                                              |
| `-1` | `ECDC_NULL_POINTER`     | Required pointer argument was `NULL`                                 |
| `-2` | `ECDC_BUFFER_TOO_SMALL` | Caller output buffer too small (`*out_len` updated where applicable) |
| `-3` | `ECDC_UNEXPECTED_EOF`   | Bitstream ended before decoding completed                            |
| `-4` | `ECDC_INVALID_CODEWORD` | Corrupted or unmapped codeword in bitstream                          |
| `-5` | `ECDC_INVALID_SYMBOL`   | Symbol out of alphabet bounds                                        |
| `-6` | `ECDC_INVALID_CONFIG`   | Invalid training/compilation parameter                               |
| `-7` | `ECDC_INVALID_FORMAT`   | Truncated, corrupted, or bad-CRC `.ecdc` file                        |
| `-8` | `ECDC_FRAMING_MISMATCH` | Called EOS API on a length-declared codec (or vice versa)            |
| `-9` | `ECDC_EMPTY_MODEL`      | Attempted to train on an empty corpus                                |

---

## Functions

### Training, Loading & Saving

- `ecdc_train_bytes(corpus_ptr, corpus_len, order, max_states, strategy, framing, &out_codec)`
- `ecdc_train_bytes_lz77(corpus_ptr, corpus_len, order, max_states, strategy, framing, lz77_cfg_or_null, &out_codec)` — trains a byte-alphabet Markov codec with optional integrated LZ77 sliding-window compression (`EcdcLz77Config`; zero fields use defaults).
- `ecdc_codec_load(data_ptr, data_len, &out_codec)`
- `ecdc_codec_save(codec, out_ptr, out_cap, &out_len)`
- `ecdc_codec_free(codec)`

### Length-Declared Coding (Primary)

- `ecdc_encode(codec, in_ptr, in_len, out_ptr, out_cap, &out_len)`
- `ecdc_decode_exact(codec, in_ptr, in_len, out_ptr, expected_len)`

### EOS-Delimited Coding

- `ecdc_encode_eos(codec, in_ptr, in_len, out_ptr, out_cap, &out_len)`
- `ecdc_decode_eos(codec, in_ptr, in_len, out_ptr, out_cap, &out_len)`

### Analysis & Bit-Length Histograms

- `ecdc_analyze_bytes(codec, data_ptr, data_len, &out_metrics)`
- `ecdc_encode_histogram(codec, in_ptr, in_len, format, out_ptr, out_cap, &out_len)` — encodes `in_ptr[..in_len]` and writes the distribution of encoded token bit lengths in `ECDC_HISTOGRAM_JSON` (`0`), `ECDC_HISTOGRAM_TXT` (`1`), or `ECDC_HISTOGRAM_SVG` (`2`) format.

See [`crates/entropy-codec-ffi/tests/c_smoke.c`](../crates/entropy-codec-ffi/tests/c_smoke.c) for a complete, runnable end-to-end C example.
