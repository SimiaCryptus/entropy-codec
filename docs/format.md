# Data & File Format Specification

This document specifies the binary and wire formats read and written by **Entropy Codec**:

1. **`.ecdc`** — Compiled Entropy Codec model format (v1–v3)
2. **`.ecar`** — Entropy-Coded Archive container format (full byte-level spec in [`docs/ecar-format.md`](./ecar-format.md))
3. **`.ecic`** — Binary / $K$-way Cyclic Interleaved Codec bundle (design details in [`docs/binary-interleaved-codecs.md`](./binary-interleaved-codecs.md))
4. **`.sfx`** — Self-extracting executable payload format
5. **`SortedBase64`** — Order-preserving ASCII wire encoding

---

## 1. Format Identity

| Artifact               | Extension | MIME Type                                 | Magic Bytes                        | Endianness          | Current Version |
| :--------------------- | :-------- | :---------------------------------------- | :--------------------------------- | :------------------ | :-------------- |
| Compiled Codec         | `.ecdc`   | `application/octet-stream`                | `45 43 44 43` (`"ECDC"`)           | Little-endian       | v1, v2, v3      |
| Entropy-Coded Archive  | `.ecar`   | `application/octet-stream`                | `45 43 41 52` (`"ECAR"`)           | Little-endian       | v1              |
| Interleaved Codec      | `.ecic`   | `application/octet-stream`                | `45 43 49 43` (`"ECIC"`)           | Little-endian       | v1              |
| Self-Extracting File   | `.sfx`    | `application/octet-stream`                | `23 21` (`"#!"` shebang)           | N/A                 | v1              |
| Encoded Payload (Wire) | —         | `application/octet-stream` / `text/plain` | Raw bitstream / Hex / SortedBase64 | MSB-first bit order | —               |

---

## 2. `.ecdc` Binary Format Layout (v1–v3)

All multi-byte integers are unsigned **little-endian**. Encoded bitstreams produced by a codec are **MSB-first** (big-endian bit order within each byte, zero-padded in the final byte).

### 2.1 Header & Body Table

| Offset    | Size (bytes)           | Field                   | Type               | Description                                                                                                                                                                                                                        |
| :-------- | :--------------------- | :---------------------- | :----------------- | :--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `0`       | `4`                    | `magic`                 | `[u8; 4]`          | ASCII `"ECDC"` (`0x45 0x43 0x44 0x43`)                                                                                                                                                                                             |
| `4`       | `1`                    | `version`               | `u8`               | `1` = prefix-free (Huffman / Garsia-Wachs / Gilbert-Moore); `2` = Arithmetic / Range / Fuzzy Huffman; `3` = Neural autoregressive + Arithmetic                                                                                     |
| `5`       | `1`                    | `flags`                 | `u8`               | Bit 0 (`0x01`): `EOS_DELIMITED`<br>Bits 1..2 (`0x06`): v1 strategy (`0`=Huffman, `1`=GilbertMoore, `2`=GarsiaWachs)<br>Bits 3..4 (`0x18`): Alphabet (`0`=Bytes, `1`=Utf8, `2`=Tokens, `3`=Words)<br>Bit 5 (`0x20`): `LZ77_ENABLED` |
| `6`       | `1`                    | `order`                 | `u8`               | Markov context order $k$ (`0..=8`)                                                                                                                                                                                                 |
| `7`       | `1`                    | `max_code_len`          | `u8`               | Maximum codeword length (`1..=24`)                                                                                                                                                                                                 |
| `8`       | `1`                    | `root_bits`             | `u8`               | Root decode lookup table width (`4..=12`)                                                                                                                                                                                          |
| `9`       | `3`                    | `reserved`              | `[u8; 3]`          | v1: `[0, 0, 0]`<br>v2/v3: `[strategy_id, cdf_bits, extra]`                                                                                                                                                                         |
| `12`      | `4`                    | `vocab_size`            | `u32`              | Token or Word dictionary size (`0` for Bytes/Utf8)                                                                                                                                                                                 |
| `16`      | `4`                    | `num_states`            | `u32`              | Total Markov states ($\ge 1$; state `0` is always root)                                                                                                                                                                            |
| `20`      | `4`                    | `single_sym_count`      | `u32`              | Number of 1-symbol fallback context mappings                                                                                                                                                                                       |
| `24`      | `0` or `11`            | `lz77_config`           | struct             | Present iff `flags & 0x20 != 0`: `window_size: u32`, `min_match: u16`, `max_match: u16`, `max_chain: u16`, `lz_flags: u8`                                                                                                          |
| `…`       | `8 * single_sym_count` | `single_sym_states`     | `[(u32, u32)]`     | Pairs of `(sym, state_id)`                                                                                                                                                                                                         |
| `…`       | variable               | `word_dictionary`       | `[len: u8, bytes]` | Present iff Alphabet = `3` (`Words`): `vocab_size` entries                                                                                                                                                                         |
| `…`       | variable               | `states[0..num_states]` | state table        | Per-state leaf table (tags: `0`=Eos, `1`=Symbol, `2`=Interval, `3`=Escape, `4`=Match) + transition table (or quantized CDF / neural weights for v2/v3)                                                                             |
| `EOF - 4` | `4`                    | `crc32`                 | `u32`              | IEEE 802.3 CRC-32 checksum over bytes `0 .. EOF - 4`                                                                                                                                                                               |

### 2.2 Semantics & Validation Rules

A compliant parser **MUST** verify all of the following before executing any encode/decode operation:

1. **Magic & Checksum**: Verify `magic == b"ECDC"` and recomputed IEEE 802.3 CRC-32 equals the trailing 4-byte `crc32`. Any mismatch returns a structured corruption/invalid-format error.
2. **Version Check**: Reject unknown `version` values outside `{1, 2, 3}`.
3. **Bounds & Invariants**:
   - `num_states >= 1`
   - `1 <= max_code_len <= 24`
   - `4 <= root_bits <= 12`
   - Every `state_id` in `single_sym_states` and per-state transition tables satisfies `state_id < num_states`.
   - For prefix-free v1 states, codeword lengths satisfy the Kraft inequality $\sum_i 2^{-\ell_i} \le 1$ and rebuild an unambiguous decode table.
   - For `Words` alphabet, `vocab_size` matches the exact number of dictionary entries parsed.
   - For `LZ77_ENABLED`, `64 <= window_size <= 65536` and `2 <= min_match <= max_match <= 4096`.

---

## 3. `.ecar` Archive Format Summary

The **Entropy-Coded Archive (`.ecar`)** container eliminates POSIX `tar` 512-byte block padding and compresses all entry paths using an embedded `.ecdc` filename codec:

- **Magic**: `"ECAR"` (`0x45 0x43 0x41 0x52`), version `1`.
- **Header**: Magic + version + embedded `.ecdc` filename codec blob (length-prefixed).
- **Records**: Contiguous sequence of length-delimited entries (`flags`, `mode`, `encoded_name_len`, `encoded_name`, `payload_len`, `payload`), terminated by a sentinel record.
- **Random Access**: Supports $O(1)$ per-article decoding via `File.slice()` in WebAssembly without decompressing unrelated entries.

See the complete byte-level specification, security rules, and `enwik9.ecar` build guide in **[`docs/ecar-format.md`](./ecar-format.md)**.

---

## 4. `.ecic` Interleaved Codec & `.sfx` Formats

- **`.ecic` (Interleaved Codec)**: Bundles $K \ge 2$ constituent `.ecdc` codecs sharing the same `AlphabetKind` together with cyclic switching parameters and optional orthogonal LZ77 layer. See [`docs/binary-interleaved-codecs.md`](./binary-interleaved-codecs.md).
- **`.sfx` (Self-Extracting Payload)**: Begins with a POSIX shebang line (`#!/usr/bin/env -S ecdc decode --codec ...` or a relative archive wrapper path such as `#!../../0\n`), immediately followed by the raw encoded payload bytes. Executing the file directly decompresses to `stdout`.

---

## 5. `SortedBase64` Wire Presentation

When sort-preserving compressed keys must be stored in UTF-8 / ASCII text fields (URLs, JSON strings, SQL `TEXT` columns), Entropy Codec provides **unpadded `SortedBase64`**:

- **Alphabet (64 ASCII chars in strict ascending code-point order)**:
  ```text
  -0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ_abcdefghijklmnopqrstuvwxyz
  ```
  ASCII codes: `'-'` (45), `'0'..'9'` (48–57), `'A'..'Z'` (65–90), `'_'` (95), `'a'..'z'` (97–122).
- **Order-Isomorphism**: Because the 64-character alphabet is strictly monotonic in ASCII and 6-bit groups are packed MSB-first with zero padding and no trailing `'='`, for any two byte slices $a, b$:
  $$a <_{\text{lex}} b \iff \text{SortedBase64}(a) <_{\text{ASCII}} \text{SortedBase64}(b)$$

---

## 6. Versioning & Compatibility

- **Minor Extensions**: Reserved header bits and trailing metadata sections are checked strictly; unknown versions or unsupported flag combinations fail loudly with an explicit error rather than silently mis-decoding.
- **Backward Compatibility**: Decoders in `entropy-codec` v0.1+ read all `.ecdc` versions v1, v2, and v3 identically across native Rust, C-ABI FFI, and `ecdc.wasm`.
- **Determinism**: Serialization is canonical; re-loading and re-saving a `.ecdc` file produces a bit-identical payload and CRC-32.

---

## 7. Security & Limits

- **No Code Execution on Parse**: Parsing `.ecdc`, `.ecar`, and `.ecic` files performs pure bounds-checked byte slicing — zero `eval`, zero dynamic code loading, and zero external network fetches.
- **Integrity Verification**: Every `.ecdc` file is protected by an IEEE 802.3 CRC-32 checksum verified before table allocation.
- **Path Traversal Prevention (`.ecar`)**: Archive unpackers reject absolute paths, `..` parent traversal segments, and NUL bytes in decoded filenames (see [`docs/ecar-format.md`](./ecar-format.md)).
- **Memory & Allocation Caps**: Codeword lengths are capped at `24` bits, root tables at `12` bits (`4096` entries), and LZ77 windows at `65536` symbols, preventing unbounded allocation bombs from malformed headers.

---

## 8. Annotated Examples

### 8.1 Minimal Valid `.ecdc` Header (Order-0 Bytes, Garsia–Wachs, EOS-Delimited, No LZ77)

```text
Offset  Bytes (Hex)     Field             Decoded Value
0x00    45 43 44 43     magic             "ECDC"
0x04    01              version           1 (prefix-free)
0x05    05              flags             0x01 (EOS) | 0x04 (GarsiaWachs) | 0x00 (Bytes)
0x06    00              order             0 (unigram)
0x07    0f              max_code_len      15 bits
0x08    08              root_bits         8 (256-entry root table)
0x09    00 00 00        reserved          [0, 0, 0]
0x0c    00 00 00 00     vocab_size        0 (Bytes)
0x10    01 00 00 00     num_states        1 (root state only)
0x14    00 00 00 00     single_sym_count  0
0x18    ...             states[0]         257 leaves (EOS + bytes 0..=255), 0 transitions
EOF-4   XX XX XX XX     crc32             IEEE 802.3 CRC-32 of preceding bytes
```

### 8.2 Order-2 Bytes + LZ77 + Range Coder (v2)

```text
Offset  Bytes (Hex)     Field             Decoded Value
0x00    45 43 44 43     magic             "ECDC"
0x04    02              version           2 (arithmetic/range)
0x05    21              flags             0x01 (EOS) | 0x20 (LZ77_ENABLED) | 0x00 (Bytes)
0x06    02              order             2 (trigram Markov context)
0x07    0f              max_code_len      15
0x08    08              root_bits         8
0x09    04 0e 00        reserved          strategy=4 (Range), cdf_bits=14
0x0c    00 00 00 00     vocab_size        0 (Bytes)
0x10    00 01 00 00     num_states        256 states
0x14    5f 00 00 00     single_sym_count  95 single-byte fallback states
0x18    00 80 00 00     lz77.window_size  32768 symbols
0x1c    04 00           lz77.min_match    4
0x1e    02 01           lz77.max_match    258
0x20    20 00           lz77.max_chain    32
0x22    01              lz77.lz_flags     1 (lazy matching enabled)
0x23    ...             single_sym_states + states[0..256] + trailing CRC-32
```
