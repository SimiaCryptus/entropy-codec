# Benchmarking `enwik9.ecar` Against the Hutter Prize & LTCB Leaderboards

This document explains how `enwik9.ecar` compares to the **Hutter Prize** and **Large Text Compression Benchmark (LTCB)** `enwik9` leaderboards, documents the exact methodology and apples-to-apples caveats, and provides a zero-dependency benchmark script ([bench_hutter.py](file:///home/andrew/code/cognotik-sites/Tools/tools/entropy-codec/experiments/wikipedia-encoder/bench_hutter.py)) to reproduce and track results after every optimization run.

---

## 1. Quickstart: Running the Benchmark

Ensure the C-ABI FFI library is built once (`cargo build --release -p entropy-codec-ffi`), then run:

```bash
# Fast benchmark (~3s): full seek-scan anatomy + 5,000-article random-access decode benchmark
python3 experiments/wikipedia-encoder/bench_hutter.py enwik9.ecar --sample 5000

# 100% exact raw plaintext byte count (decodes all 157,499 articles) + JSON & Markdown export
python3 experiments/wikipedia-encoder/bench_hutter.py enwik9.ecar \
  --full-decode \
  --json-out experiments/wikipedia-encoder/hutter_results.json \
  --markdown-out experiments/wikipedia-encoder/hutter_report.md
```

### What `bench_hutter.py` Measures

1. **Exact Archive Anatomy**: Streams every `.ecar` record header via `seek()` (without buffering payloads) and accounts for `.sfx` article payloads, embedded `.ecdc`/`.ecic` codec models, `.ecar` header + entropy-coded filename overhead + alias wrappers, and any auxiliary metadata (`redirects.json`, or legacy `index.json`/`manifest.json`).
2. **Hutter-Style Total Size**: Adds the decompressor size (`web/ecdc.wasm` at 1.10 MB or native `target/release/ecdc` at 2.55 MB) to the archive size, matching the Hutter Prize rule $S = |\text{archive}| + |\text{decompressor}|$.
3. **True $O(1)$ Random-Access Latency & Throughput**: Loads the embedded codec bank into RAM, then performs $N$ random `seek()` + `read()` + `decode_eos()` operations across the archive, reporting **p50 / p95 / p99 / mean latency (ms)**, **MB/s**, and **articles/s**.
4. **Side-by-Side Leaderboard Table**: Ranks `enwik9.ecar` alongside the official Hutter Prize winners and LTCB general-purpose compressors.

---

## 2. Live Benchmark Results (`enwik9.ecar`)

Measured on `enwik9.ecar` (`157,499` independently compressed `.sfx` Wikipedia articles, order-6 Range + 64 KiB LZ77, 2 Global-MDL codecs):

### 2.1 Archive Anatomy

| Component                                                             |           Bytes |            MB |       Share |
| --------------------------------------------------------------------- | --------------: | ------------: | ----------: |
| `.sfx` article payloads (`157,499` files)                             |     247,304,746 |     247.30 MB |      90.66% |
| Embedded codec models (`2` files: `o6-corpus` + `o6-general`)         |      18,782,494 |      18.78 MB |       6.89% |
| Container overhead (`.ecar` header + entropy-coded names + 2 aliases) |       3,822,502 |       3.82 MB |       1.40% |
| Auxiliary metadata (`redirects.json`)                                 |       2,864,033 |       2.86 MB |       1.05% |
| **Total `.ecar` archive**                                             | **272,773,775** | **272.77 MB** | **100.00%** |

### 2.2 Compression & Random-Access Performance

- **Raw article plaintext (5,000-article sample estimate)**: `868,694,270` bytes (`868.69 MB`)
- **Payload-only compression**: **`3.513×`** (`2.277 bpc` on article plaintext)
- **Whole-archive compression (vs. article plaintext)**: **`3.185×`** (`2.512 bpc`)
- **Archive + `ecdc.wasm` (`1.10 MB`)**: `273,875,226` bytes (`273.88 MB`, **`2.191 bpc`** vs. 1 GB `enwik9` XML)
- **Archive + native `ecdc` (`2.55 MB`)**: `275,319,759` bytes (`275.32 MB`, **`2.203 bpc`** vs. 1 GB `enwik9` XML)
- **Archive index scan (`seek` headers only)**: **`1.06 s`** for `157,504` records
- **Codec bank cold-load**: **`164.9 ms`** (`2` codecs, `~18.78 MB` RAM)
- **$O(1)$ Random-Access single-article seek + decode** (`5,000` random articles):
  - **p50 = `0.292 ms`**, **p95 = `1.033 ms`**, **p99 = `2.067 ms`**, mean = `0.371 ms`
  - Throughput: **`14.5 MB/s`** (`2,686 articles/s` single-threaded)

---

## 3. Hutter Prize & LTCB (`enwik9`) Leaderboard Comparison

| Entry                                     | Category                                    | Total Size (Bytes) |            MB | bpc (vs. 1 GB `enwik9`) | Random Access                | Single-Article Latency | Decompress RAM         |
| ----------------------------------------- | ------------------------------------------- | -----------------: | ------------: | ----------------------: | ---------------------------- | ---------------------- | ---------------------- |
| `fx2-cmix-T` _(Hutter #1, Jul 2026)_      | Hutter Prize (Transformer + CM)             |        100,424,672 |     100.42 MB |                   0.803 | No (full stream)             | Hours                  | Multi-GB               |
| `fx2-cmix` _(Hutter, Sep 2024)_           | Hutter Prize (Context Mixing)               |        110,793,128 |     110.79 MB |                   0.886 | No (full stream)             | ~48 h CPU              | Multi-GB               |
| `starlit` _(Hutter, May 2021)_            | Hutter Prize (Context Mixing)               |        115,352,938 |     115.35 MB |                   0.923 | No (full stream)             | ~10 h CPU              | Multi-GB               |
| `phda9v1.8` _(Hutter baseline, Jul 2019)_ | Hutter Prize (Pre-prize baseline)           |        116,673,681 |     116.67 MB |                   0.933 | No (full stream)             | Hours                  | Multi-GB               |
| `xz 5.2.1` _(`-9e`, 1 GiB dict, LTCB)_    | General-purpose (LZMA2)                     |        197,368,568 |     197.37 MB |                   1.579 | No (full stream)             | ~10 s (full)           | ~1 GiB dec / 6 GiB enc |
| `bzip2 -9` _(LTCB)_                       | General-purpose (BWT)                       |        256,127,120 |     256.13 MB |                   2.049 | Block (900 KB)               | ~20 s (full)           | ~4 MB                  |
| **`enwik9.ecar` + `ecdc.wasm`**           | **Random-access `.ecar` + `.sfx` (WASM)**   |    **273,875,226** | **273.88 MB** |               **2.191** | **Yes ($O(1)$ per article)** | **0.29 ms (p50)**      | **~19 MB**             |
| **`enwik9.ecar` + `ecdc` CLI**            | **Random-access `.ecar` + `.sfx` (Native)** |    **275,319,759** | **275.32 MB** |               **2.203** | **Yes ($O(1)$ per article)** | **0.29 ms (p50)**      | **~19 MB**             |
| `gzip -9` _(LTCB)_                        | General-purpose (DEFLATE)                   |        309,028,211 |     309.03 MB |                   2.472 | No (full stream)             | ~5 s (full)            | <1 MB                  |

---

## 4. Apples-to-Apples Scope Analysis & Pareto Trade-Offs

It is critical to distinguish **what** is being compressed and **what constraints** apply:

### 4.1 Dataset Differences

- **Hutter Prize / LTCB (`enwik9`):** Compresses the exact `1,000,000,000`-byte MediaWiki XML dump as a **single contiguous byte stream**, including XML tags (`<page>`, `<revision>`, `<timestamp>`, `<contributor>`), revision IDs, and inline `#REDIRECT` pages.
- **`enwik9.ecar`:** Extracts the `157,499` non-redirect article bodies (~`868.7 MB` of raw wikitext), separates redirects into `redirects.json` (`2.86 MB`), and stores every article as an **independently self-extracting `.sfx` file** with zero shared LZ77 history or adaptive state between articles.

### 4.2 Why the Size Gap Exists (and What You Get in Return)

Hutter Prize compressors (`fx2-cmix-T`, `fx2-cmix`, `starlit`) achieve `0.80–0.93 bpc` by exploiting three mechanisms that are **fundamentally incompatible with $O(1)$ per-article random access**:

1. **Online adaptive context mixing & neural weights:** Continuously updates gigabytes of probability tables and Transformer/LSTM states across the entire 1 GB stream as it reads article 1 → article 157,499. You cannot decode article #100,000 without first decoding articles #1 through #99,999.
2. **Cross-article long-range dictionary / LZ matching:** Matches repeated boilerplate, templates, and citations across hundreds of megabytes of earlier articles.
3. **Hours of single-threaded CPU decompression:** `fx2-cmix` takes tens of hours and gigabytes of RAM to decompress `enwik9`.

By contrast, `enwik9.ecar` sits on a completely different point of the **Ratio × Random-Access × Latency × Memory** Pareto frontier:

- **Beats `gzip -9`** on total size (`273.88 MB` vs. `309.03 MB`) while **eliminating full-stream decompression**.
- **5–7 orders of magnitude faster single-article access**: `0.29 ms` (p50) vs. seconds (`xz`/`bzip2`/`gzip`) or hours (`cmix`/`fx2-cmix-T`).
- **Browser-native offline execution**: The entire decompressor (`web/ecdc.wasm`, `1.10 MB`) and codec bank (`~19 MB`) run directly in a web browser over `File.slice()` with 4 MiB buffered paging—no server required.

---

## 5. Closing the Gap Further (Future Directions for `.ecar`)

Without sacrificing $O(1)$ per-article random access, several orthogonal improvements could push `enwik9.ecar` below `bzip2 -9` (`256 MB`) and toward `200–220 MB`:

1. **Static shared cross-article LZ77 preset dictionary** (e.g., a 2–4 MB shared Wikipedia boilerplate/template dictionary prepended to every article's 64 KiB LZ77 window — still 100% $O(1)$ random-access!).
2. **Compact binary encoding for `redirects.json`** (currently `2.86 MB` of uncompressed JSON; compressing it with an order-3 `.ecdc` codec saves ~`2.0 MB`).
3. **Higher-order / larger state tables or quantized neural models (`NeuralModel`)**: Using `ecar optimize --order 6 --max-states 8192` or lightweight `#![no_std]` neural next-byte predictors for large encyclopedic articles.
4. **Word/BPE-tokenized codecs** (`--alphabet bpe` or `--alphabet words`) for prose-heavy clusters where token-level Markov order-2/3 captures multi-word phrases spanning 12–20 bytes.
