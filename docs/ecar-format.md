# Preparing `enwik9.ecar` & The `.ecar` Archive Format Specification

This document has two parts:

1. **Preparing `enwik9.ecar`** — a step-by-step operational guide to building the `enwik9.ecar` archive from the Hutter Prize `enwik9.zip` Wikipedia dump, verifying it, browsing it locally in the WebAssembly Wiki Reader, and deploying it.
2. **The `.ecar` File Format Specification** — a complete, byte-level specification of the **Entropy-Coded Archive (`.ecar`)** container format, its filename codec, record framing, streaming/random-access properties, security rules, and empirical overhead comparison against POSIX `tar`.

---

## Part 1: Preparing `enwik9.ecar`

### 1.1 Prerequisites

- **Rust toolchain** (1.80+) with `wasm32-unknown-unknown` target (if building the WebAssembly UI)
- **Python 3.10+** (standard library only; no third-party pip packages required)
- **`enwik9.zip`** — the 322.6 MB Hutter Prize archive containing the 1,000,000,000-byte MediaWiki XML export-0.3 file `enwik9` (e.g. from `https://mattmahoney.net/dc/enwik9.zip`)

### 1.2 Build the Native Binaries & Shared Library

From the repository root:

```bash
# Build the ecdc CLI, the ecar archiver CLI, and the C-ABI shared library
# used by the multi-core Python streaming rewriter.
cargo build --release -p entropy-codec-cli -p entropy-codec-ffi
```

This produces:

- `target/release/ecdc` — self-extracting (`.sfx`) runtime & codec trainer
- `target/release/ecar` — `.ecar` archive packer, unpacker, lister, and `.tar` converter
- `target/release/libentropy_codec.so` — native shared library loaded via `ctypes` by `rewrite_archive.py`

### 1.3 Stream-Encode `enwik9.zip` Directly to `enwik9.ecar`

Run `experiments/wikipedia-encoder/rewrite_archive.py` on `enwik9.zip`. In a single streaming pass, the rewriter:

1. Auto-detects MediaWiki XML export-0.3 inside `.zip` (filtering non-main namespace title prefixes such as `Talk:`, `Template:`, `Category:`, etc. since export-0.3 omits `<ns>` tags).
2. Samples articles to cluster and retrain archive-specific Markov+LZ77 codecs.
3. Trains an embedded filename codec on the sampled article/codec paths and writes `enwik9.ecar` directly—with zero intermediate `.tar` file and zero 512-byte block padding.

```bash
# Balanced configuration (Markov order 3, up to 4096 states per cluster codec)
python3 experiments/wikipedia-encoder/rewrite_archive.py \
  /path/to/enwik9.zip \
  -o enwik9.ecar \
  --workers $(nproc) \
  --sample-size 4000 \
  --retrain-order 3 \
  --retrain-max-states 4096 \
  --progress-every 2000
```

> **Tip:** `enwik9` starts with a dense block of redirects, so `--sample-size 4000` ensures the bootstrap sample captures enough full prose and infobox/table articles to retrain strong specialized codecs. Add `--all-namespaces` if you also want `Talk:`, `Template:`, `Category:`, etc. included. For maximum payload ratio (at the cost of a larger codec bank and slower encoding), use `--retrain-order 4 --retrain-max-states 8192`.

Inside `enwik9.ecar`, the logical archive layout is:

```text
codecs/archive-general-o3-range-lz77.ecdc          # Retrained archive-specific .ecdc codecs
codecs/archive-interleaved-em-k3-o3-lz77.ecic      # Symbol-level EM interleaved + orthogonal LZ77 bundle
codecs/archive-markov-o2-range-lz77-o3.ecdc
...
0, 1, 2, ...                                       # Compact executable shell wrappers (decode / interleave-decode)
articles/<aa>/<Title>__<page_id>.sfx               # Self-extracting article files (#!../../<alias>)
redirects.json                                     # Optional Wikipedia redirect map (if redirects were stripped)
```

> **Interleaved EM options in `rewrite_archive.py`:** By default, `rewrite_archive.py` also trains a symbol-level Hard EM interleaved + orthogonal LZ77 `.ecic` bundle alongside the single-codec cluster bank (and computes cross-codec PCA `effective_dim_95`). Control this with `--interleave-max-k <K>`, `--interleave-em-iters <N>`, `--interleave-no-lz77`, or disable with `--no-interleave`.

### 1.4 Packing an Exploded Directory (or Converting a Legacy `.tar`)

If you already have an exploded directory (e.g. `enwik9_dir/`), pack it directly with `ecar pack`:

```bash
./target/release/ecar pack -C enwik9_dir . \
  -o enwik9.ecar \
  --order 2 \
  --max-states 256 \
  --strategy range
```

If you have an older `.ecdc.tar` archive, you can convert it to `.ecar` in two streaming passes without extracting to disk:

```bash
./target/release/ecar convert-tar enwik9.ecdc.tar \
  -o enwik9.ecar \
  --order 2 \
  --max-states 256 \
  --strategy range
```

### 1.5 Inspect, Verify, and Unpack `enwik9.ecar`

```bash
# View archive size, filename compression ratio, and per-file overhead
./target/release/ecar list enwik9.ecar --stats

# List entries (seeks past payloads without reading them)
./target/release/ecar list enwik9.ecar | head -n 20

# Unpack to a directory (restores +x on .sfx and alias wrappers)
./target/release/ecar unpack enwik9.ecar -C ./enwik9_unpacked

# Execute any unpacked .sfx article directly (requires `ecdc` on PATH)
cd ./enwik9_unpacked/articles/al && ./AlgeriA__5.sfx | head -c 300
```

### 1.6 In-Place EM-Training Refinement (`ecar em-refine`)

Any existing `.ecar` archive of `.sfx` files can be iteratively refined using **copy-once, in-place monotonic-shrink overwrites + final compaction**:

```bash
./target/release/ecar em-refine enwik9.ecar -o enwik9-refined.ecar \
  --iters 3 \
  --order 3 \
  --max-states 2048 \
  --strategy range \
  --lz77 \
  --interleave \
  --verify
```

How `ecar em-refine` avoids rewriting the entire archive on every iteration:

1. **Copy once:** Copies `<input.ecar>` to a single working scratch file `<output>.em-work` (automatically removed on exit).
2. **Seek-scan index:** Indexes every `.sfx` entry's `(data_offset, current_len, allocated_capacity)` without buffering payloads in RAM.
3. **In-place monotonic-shrink overwrite:** Each EM iteration decodes `.sfx` entries to cluster plaintext, retrains per-cluster successor `.ecdc` codecs plus an optional symbol-level Hard EM interleaved `.ecic` bundle (with orthogonal LZ77), and—whenever `new_sfx.len() < current_len` (mathematically guaranteed `<= allocated_capacity`)—seeks directly to `data_offset` and overwrites that slot in-place.
4. **Final compaction:** Prunes unreferenced codecs/aliases, strips any legacy UI-only `index.json`/`manifest.json` entries, and stream-copies each entry's exact `[data_offset .. data_offset + current_len]` bytes into `<output.ecar>` with zero slack bytes.

### 1.7 Browse Locally in the WebAssembly UI or Deploy to Static Hosting

- **Local offline browsing (`.ecar` or `.ecdc.tar`)**: Open `web/wiki/` (or `https://ecdc.cognotik.com/wiki/`) and drag-and-drop `enwik9.ecar` onto the page. The browser uses `EcarBlobSource` over buffered 4 MiB `File.slice()` pages—it reads the embedded filename codec and pages through the compact record headers to build the in-memory file/article index directly (no `index.json` or `manifest.json` needed), then decodes both `.ecdc` and `.ecic` (v1/v2 with orthogonal LZ77) articles on demand in `ecdc.wasm`.
- **Packing/unpacking arbitrary `.ecar` archives in the browser**: Open the Studio UI (`web/index.html`) and switch to **Tab 8: Archive (.ecar)** (or **Tab 9: Multi-Codec Lab** for interactive PCA, joint optimization, and masked EM).
- **Static website deployment**: `./deploy.sh` builds `web/ecdc.wasm`, uploads `web/` + `library/` (both `.ecdc` and `.ecic`), unpacks `./enwik9.ecar`, and syncs exploded articles to S3 under `wiki/data/`. Pass `./deploy.sh --rebuild-wiki` (with `WIKI_SOURCE=./enwik9.zip`) to rebuild `enwik9.ecar` via `rewrite_archive.py` before deploying.

---

## Part 2: The `.ecar` File Format Specification (Version 2 & Legacy Version 1)

### 2.1 Design Goals & Motivation

Standard archive formats like POSIX `tar` (USTAR/PAX) were designed around 512-byte tape blocks:

- Every file pays a fixed **512-byte header** (plus extra 512-byte PAX/GNU LongName blocks for paths > 100 bytes).
- Every file payload is zero-padded up to the next **512-byte boundary** (~256 bytes wasted on average).
- Filenames are stored uncompressed in raw ASCII/UTF-8, repeating directory prefixes (`articles/am/`), naming conventions (`__12345`), and extensions (`.sfx`) hundreds of thousands of times.

When archiving hundreds of thousands of already-compressed `.sfx` blobs (each averaging ~1.1 KB), `tar` adds **~768–835 bytes of overhead per file**, bloating the archive by **~50%**.

The **`.ecar`** format eliminates both sources of waste:

1. **Zero block padding**: Records are tightly packed byte-to-byte using unsigned LEB128 varint lengths.
2. **Entropy-coded filenames**: A small `entropy-codec` Markov model (`CompiledCodec`) is trained specifically on the archive's path corpus and embedded once in the archive header. Every record stores its path encoded with that codec using self-delimiting EOS framing.
3. **Minimal metadata**: Only the executable bit (`0o755` vs `0o644`) is stored per record (1 byte `flags`), avoiding unused UID/GID/mtime/devmajor/devminor fields.
4. **Streaming & random-access friendly**: Both packing and unpacking run in O(1) payload memory, and indexers can skip payloads in O(1) via `seek(data_len)` or browser `File.slice()`.

---

### 2.2 Binary Wire Layout

All multi-byte fixed-width integers are **little-endian**. All variable-length integers use **unsigned LEB128**.

#### Archive Header (v1 & v2)

```text
+----------------------------------------------------------------------+
|                           ARCHIVE HEADER                             |
+----------------------------------------------------------------------+
| Offset | Size            | Field          | Value / Description      |
+--------+-----------------+----------------+--------------------------+
| 0      | 4 bytes         | magic          | 0x45 0x43 0x41 0x52      |
|        |                 |                | ASCII "ECAR"             |
| 4      | 1 byte          | version        | 0x02 (v2) or 0x01 (v1)   |
| 5      | 1 byte          | flags          | 0x00 (reserved; must be 0)|
| 6      | 4 bytes (u32LE) | name_codec_len | Byte length of codec     |
| 10     | name_codec_len  | name_codec     | Serialized .ecdc codec   |
+----------------------------------------------------------------------+
```

#### Version 2 (Default): Incremental 1 KiB Filename Index Blocks + Aligned Data Blocks

In **ECAR v2**, filename metadata is separated from payload data into **incremental 1 KiB (1024-byte) reserved index blocks** allocated automatically on the stream whenever the previous index block fills up:

```text
+----------------------------------------------------------------------+
|              INDEX BLOCK b (fixed 1024 bytes = 1 KiB)                |
+----------------------------------------------------------------------+
| +0     | 8 bytes (u64LE) | next_block_offset | Byte offset of Index  |
|        |                 |                   | Block b+1, or 0 if    |
|        |                 |                   | this is the last block|
| +8     | 2 bytes (u16LE) | entry_count       | Number of entries N   |
|        |                 |                   | in this block         |
| +10    | 2 bytes (u16LE) | payload_len       | Byte length of        |
|        |                 |                   | enc_names payload     |
| +12    | ceil(N/8) bytes | exec_bitset       | Bit i (LSB-first) = 1 |
|        |                 |                   | if entry i is +x      |
| +12+F  | payload_len     | enc_names         | name_codec.encode_    |
|        |                 |                   | bytes_eos(n0\0n1\0...) |
| +...   | remaining bytes | padding           | Zero bytes to 1024 B  |
+----------------------------------------------------------------------+
|   DATA BLOCKS FOR INDEX BLOCK b (N length-delimited items, aligned)  |
+----------------------------------------------------------------------+
| For i in 0..entry_count:                                             |
|   data_len : u64 LEB128 varint                                       |
|   data     : [u8; data_len]  (raw payload bytes, zero padding)       |
+----------------------------------------------------------------------+
```

Why ECAR v2 is much more efficient over block access and compression:

1. **Block-reading of file indexes**: Index readers (e.g., browser `EcarBlobSource.open()` or `ecar list --names-only`) jump directly from `Index Block 0` → `next_block_offset` → `Index Block 1` → ... in 1 KiB reads without touching a single payload byte.
2. **Effective LZ77 filename compression**: Compressing ~70–150 NUL-delimited filenames together per 1 KiB block gives LZ77 (`window_size = 4096, min_match = 3`) rich cross-filename backreferences across shared directory prefixes and extensions, while eliminating per-filename EOS flush overhead.
3. **Zero-copy streaming writes**: Writers reserve a 1 KiB slot on the stream, stream aligned `[varint(data_len)][data]` blocks in O(1) memory, and back-patch the 1 KiB index block with `next_block_offset` whenever the batch fills 1 KiB.
4. **Compact executable flags**: 1 bit per file (`exec_bitset`) instead of 1 byte per file.

#### Version 1 (Legacy — Supported for Reading)

```text
+----------------------------------------------------------------------+
|                    RECORDS (0 or more, until EOF)                    |
+----------------------------------------------------------------------+
| +0     | 1 byte          | rec_flags      | Bit 0: executable (0x01) |
|        |                 |                | Bits 1..7: reserved (0)  |
| +1     | 1..10 bytes     | enc_name_len   | u64 LEB128 varint        |
|        | enc_name_len    | enc_name       | Filename encoded with    |
|        |                 |                | name_codec (EOS-framed)  |
|        | 1..10 bytes     | data_len       | u64 LEB128 varint        |
|        | data_len        | data           | Raw payload bytes        |
+----------------------------------------------------------------------+
```

#### Header Fields

| Field            | Type                   | Description                                                                                                             |
| :--------------- | :--------------------- | :---------------------------------------------------------------------------------------------------------------------- |
| `magic`          | `[u8; 4]`              | Must equal `b"ECAR"` (`45 43 41 52`).                                                                                   |
| `version`        | `u8`                   | Must equal `1` (`ECAR_VERSION`). Readers MUST reject unknown versions.                                                  |
| `flags`          | `u8`                   | Archive-level feature flags. Reserved (`0x00`) in v1.                                                                   |
| `name_codec_len` | `u32 LE`               | Exact byte length of `name_codec`. Records begin at byte offset `10 + name_codec_len`.                                  |
| `name_codec`     | `[u8; name_codec_len]` | Standard serialized `.ecdc` `CompiledCodec` (`ECDC` magic). Must use `AlphabetKind::Bytes` and `Framing::EosDelimited`. |

#### Record Fields

Records immediately follow the header at offset `10 + name_codec_len` and repeat back-to-back with no inter-record padding or end-of-archive sentinel until exact EOF:

| Field          | Type                 | Description                                                                                                                                  |
| :------------- | :------------------- | :------------------------------------------------------------------------------------------------------------------------------------------- |
| `rec_flags`    | `u8`                 | Bit `0` (`0x01`, `ECAR_FLAG_EXECUTABLE`): if set, restore mode `0o755` on Unix; otherwise `0o644`. Bits `1..7` are reserved and must be `0`. |
| `enc_name_len` | `varint`             | Byte length of `enc_name`. Allows readers to read or skip the encoded filename without probing.                                              |
| `enc_name`     | `[u8; enc_name_len]` | Output of `name_codec.encode_bytes_eos(utf8_name.as_bytes())`. Decoded via `name_codec.decode_bytes_eos(&enc_name)` and validated as UTF-8.  |
| `data_len`     | `varint`             | Exact byte length of the raw file payload `data`.                                                                                            |
| `data`         | `[u8; data_len]`     | Unmodified file contents (e.g., already-compressed `.sfx` or `.ecdc` bytes). Zero padding.                                                   |

---

### 2.3 Unsigned LEB128 Varint Encoding

Both `enc_name_len` and `data_len` use standard unsigned LEB128:

- Values are split into 7-bit groups, least-significant group first.
- Bit 7 (`0x80`) is `1` on every byte except the final byte, where it is `0`.
- Encodings up to 10 bytes are valid (`u64`); decoders MUST reject varints exceeding 10 bytes (`InvalidFormat`) or hitting EOF mid-varint (`UnexpectedEof`).

Examples:

- `0..127` → **1 byte** (covers virtually all `enc_name_len` values)
- `128..16,383` → **2 bytes** (covers most Wikipedia article `.sfx` payloads)
- `16,384..2,097,151` → **3 bytes**

---

### 2.4 Filename Codec Training & Framing

When packing an archive, the encoder collects all normalized archive paths (forward-slash separated, no leading `./` or `/`) and trains a single `CompiledCodec` using `train_filename_codec`:

1. **Per-filename sequence feeding**: Each filename is fed individually via `MarkovTrainer::feed_bytes(name.as_bytes())`. Feeding each name as its own sequence teaches the Markov model both:
   - Start-of-path structure (`articles/`, `codecs/`, etc.)
   - End-of-path `EOS` transitions (e.g. `.sfx → EOS`, `.ecdc → EOS`, `.json → EOS`)
2. **Model configuration**:
   - Alphabet: `AlphabetKind::Bytes`
   - Smoothing: `SmoothingStrategy::WittenBell`
   - Default order: `order = 2`, `max_states = 256`, `min_context_count = 2`
   - Framing: `Framing::EosDelimited`
   - Strategy: `CodeStrategy::CanonicalHuffman` (default in `ecar pack` for maximum decode speed) or `CodeStrategy::Range` (recommended for large archives like `enwik9` for ~10–15% smaller filenames)
   - LZ77: `None` (filenames are short; pure Markov entropy coding avoids LZ77 framing overhead)
3. **Why EOS-delimited framing?**
   - Because the filename decoder stops automatically at `EOS`, records do **not** need a separate `raw_name_len` varint—saving 1 byte per record.
   - `enc_name_len` is still stored so streaming readers and `File.slice()` scanners know the exact byte span of `enc_name` before invoking the decoder.

---

### 2.5 Path Normalization & Extraction Security

- **Canonical separator**: Archive entry names MUST use `/` as the directory separator and MUST be valid UTF-8.
- **No leading `./` or `/`**: Writers strip leading `./` components and reject absolute paths or `..` parent components.
- **Unpack path-traversal guard**: Readers MUST reject any decoded filename containing `..` (`Component::ParentDir`), a root prefix (`/` or Windows drive prefix), or an empty path before creating directories or files on disk.

---

### 2.6 Streaming & Random-Access Architecture

#### Native Streaming (`ecar` CLI)

- **Packing**: Collects file metadata (paths, sizes, exec bits) in pass 1, trains the filename codec, writes the header, and then streams each file's payload through a 256 KiB copy buffer. Peak payload memory is O(1).
- **Listing**: Reads the header, then loops: reads `rec_flags` + `enc_name_len` + `enc_name` + `data_len`, decodes the filename, and calls `SeekFrom::Current(data_len)` to jump directly over the payload. Scanning 227,961 entries in `enwik9.ecar` takes **~2 seconds**.
- **Unpacking**: Single sequential pass through a 256 KiB `BufReader`, streaming each payload directly to disk and restoring `0o755` when `ECAR_FLAG_EXECUTABLE` is set.

#### Browser Zero-Copy Random Access (`EcarBlobSource` + `ecdc.wasm`)

In `web/wiki/tar-reader.js`, local multi-gigabyte `.ecar` files are opened via the browser `File.slice()` API without reading payloads into memory:

1. Read bytes `[0..10)` via `file.slice(0, 10)` to verify `"ECAR"` and read `name_codec_len`.
2. Read bytes `[0..10 + name_codec_len)` and call `wasm.ecarParseHeader(...)`, which loads the embedded filename codec into `ecdc.wasm` and returns `{ codec_handle, records_offset }`.
3. Starting at `offset = records_offset`, peek up to 2 KiB per record via `file.slice(offset, offset + 2048)`, parse `rec_flags`, `enc_name_len`, decode `enc_name` via `wasm.ecarDecodeName(codec_handle, ...)`, parse `data_len`, record `{ offset: dataOffset, size: dataLen }`, and advance `offset = dataOffset + dataLen`.
4. Free `codec_handle` once indexing finishes.
5. On article navigation, fetch only that article's exact byte slice via `file.slice(entry.offset, entry.offset + entry.size)` and decode it in `ecdc.wasm`.

---

### 2.7 Empirical Comparison on `enwik9` (227,961 Files)

Measured on the full `enwik9` archive (227,945 `.sfx` articles + 7 `.ecdc` codecs + 7 alias wrappers + `index.json` + `manifest.json`, totaling **375.83 MB** of raw payloads):

| Metric                       | POSIX `tar` (`enwik9.ecdc.tar`) | `.ecar` (`enwik9.ecar`, order 2, Range) |             Improvement |
| :--------------------------- | ------------------------------: | --------------------------------------: | ----------------------: |
| **Total archive size**       |                   **566.09 MB** |                           **381.09 MB** | **−184.99 MB (−32.7%)** |
| Raw payload bytes            |                       375.83 MB |                               375.83 MB |                       — |
| Raw filename bytes           |                         9.17 MB |                                 9.17 MB |                       — |
| Encoded filename bytes       |          9.17 MB (uncompressed) |                             **3.84 MB** |       **2.39× smaller** |
| Embedded filename codec      |                             0 B |                                591.1 KB |                       — |
| **Total container overhead** |                   **190.26 MB** |                             **5.27 MB** |       **36.1× smaller** |
| **Overhead per file**        |                **834.6 B/file** |                         **23.1 B/file** |       **36.1× smaller** |

---

### 2.8 Implementation Reference

| Component                 | Location                                                                                                                                                                                                       | Key APIs / Exports                                                                                                                                                                                   |
| :------------------------ | :------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | :--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `#![no_std]` Core Library | [crates/entropy-codec/src/archive.rs](file:///home/andrew/code/cognotik-sites/Tools/tools/entropy-codec/crates/entropy-codec/src/archive.rs)                                                                   | `train_filename_codec`, `encode_archive_header`, `encode_archive_record`, `encode_archive_record_header`, `parse_archive_header`, `read_record_meta`, `list_archive_entries`, `pack_archive_entries` |
| Standalone CLI            | [crates/entropy-codec-cli/src/bin/ecar.rs](file:///home/andrew/code/cognotik-sites/Tools/tools/entropy-codec/crates/entropy-codec-cli/src/bin/ecar.rs)                                                         | `ecar pack`, `ecar unpack`, `ecar list`, `ecar convert-tar`                                                                                                                                          |
| WebAssembly ABI           | [crates/entropy-codec-wasm/src/lib.rs](file:///home/andrew/code/cognotik-sites/Tools/tools/entropy-codec/crates/entropy-codec-wasm/src/lib.rs)                                                                 | `ecdc_wasm_ecar_parse_header`, `ecdc_wasm_ecar_decode_name`, `ecdc_wasm_ecar_pack`, `ecdc_wasm_ecar_list`                                                                                            |
| JS WASM Bridge            | [web/wasm-bridge.js](file:///home/andrew/code/cognotik-sites/Tools/tools/entropy-codec/web/wasm-bridge.js)                                                                                                     | `ecarParseHeader`, `ecarDecodeName`, `ecarFreeCodec`, `ecarPack`, `ecarList`                                                                                                                         |
| Browser Readers & UI      | [web/wiki/tar-reader.js](file:///home/andrew/code/cognotik-sites/Tools/tools/entropy-codec/web/wiki/tar-reader.js), [web/app.js](file:///home/andrew/code/cognotik-sites/Tools/tools/entropy-codec/web/app.js) | `EcarBlobSource`, `createLocalArchiveSource`, Studio Tab **8. Archive (.ecar)**                                                                                                                      |
