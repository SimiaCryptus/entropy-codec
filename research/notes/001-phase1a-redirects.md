# Note 001: `phase1a — Compressed redirects.json.sfx`

- **Date:** 2026-12-08
- **Phase:** `phase1a`
- **Status:** `PROMOTED`
- **Baseline:** `research/baselines/baseline-v0.json`
- **Run Artifact(s):** [2026-12-08_231829_phase1a_compressed-redirects.json](../runs/2026-12-08_231829_phase1a_compressed-redirects.json)

---

## 1. Hypothesis & Theoretical Motivation

In `baseline-v0`, `redirects.json` occupies **`2,864,033` bytes (`2.86 MB`, `1.05%` of `enwik9.ecar`)** as raw uncompressed UTF-8 JSON.  
Because `enwik9.ecar` already embeds high-order LZ77 codecs (`opt-r1-o6-corpus.ecdc`, `opt-r1-o6-general.ecdc`), compressing `redirects.json` into a standard self-extracting **`redirects.json.sfx`** using the best surviving codec in the archive incurs **0 bytes of additional model overhead** while exploiting both order-6 English title statistics and 64 KiB LZ77 repetition across redirect pairs.

- **Expected gain:** `3.0×–4.5×` on `redirects.json` → **~`0.65–0.95 MB`** compressed (**−1.9 to −2.2 MB net archive reduction**).
- **Expected latency impact:** Zero impact on article random-access latency (`p50` unchanged); one-time ~5–15 ms decode on browser mount.

## 2. Design & Binary Format Impact

- **Strategy Slot(s) Modified:** Slot 8 (`.ecar` archive auxiliary metadata)
- **Format Versioning / Compatibility:** Zero binary format change! `redirects.json.sfx` is a standard `.sfx` entry.
  - `ecar optimize` compaction automatically converts passthrough `redirects.json` → `redirects.json.sfx` using the smallest surviving codec (with mandatory lossless round-trip verification).
  - On subsequent `ecar optimize` runs, `redirects.json.sfx` participates as a normal `.sfx` entry so Global MDL pruning automatically migrates it if its codec is ever pruned.
  - `web/wiki/tar-reader.js` (`EcarBlobSource` / `TarBlobSource`) excludes `redirects.json.sfx` from `this.articles` and decodes it via `WasmSfxDecoder` in `wiki.js` on mount (while preserving fallback support for uncompressed `redirects.json`).
  - `experiments/wikipedia-encoder/rewrite_archive.py` emits `redirects.json.sfx` directly when building `.ecar` archives.
  - `experiments/wikipedia-encoder/bench_hutter.py` classifies `redirects.json.sfx` under auxiliary metadata (not article payloads).
- **WASM / FFI Parity:** No WASM or FFI ABI changes needed; uses existing `WasmSfxDecoder` / `ecdc_decode_eos`.

## 3. Controlled Ablation Results (vs. Baseline)

| Metric                               | Baseline v0 | Phase 1A (`redirects.json.sfx`) |        Delta |
| ------------------------------------ | ----------: | ------------------------------: | -----------: |
| Total `.ecar` size                   |   272.77 MB |                   **270.85 MB** | **−1.92 MB** |
| `.sfx` payload                       |   247.30 MB |                       247.30 MB |      0.00 MB |
| Embedded models                      |    18.78 MB |                        18.78 MB |      0.00 MB |
| Auxiliary metadata (`redirects`)     |     2.86 MB |           **0.94 MB** (`3.03×`) | **−1.92 MB** |
| Archive + `ecdc.wasm` (bpc vs. 1 GB) |       2.191 |                       **2.176** |   **−0.015** |
| Random-access p50 latency (ms)       |       0.332 |                           0.299 |    −0.033 ms |
| Throughput (MB/s)                    |        12.0 |                            14.1 |    +2.1 MB/s |

## 4. Invariant Checklist

- [x] `cargo test --workspace` passes (81/81)
- [x] `cargo check -p entropy-codec --no-default-features` passes
- [x] `ecar optimize --verify` passes with 0 lossless mismatches (mandatory round-trip check on `redirects.json.sfx`)
- [x] Backward compatibility verified (legacy `redirects.json` still supported in UI)
- [x] `web/wiki/` syntax & decode path verified
- [x] Strict Global MDL win (`−1.92 MB`, `0` extra model bytes) within latency budget

## 5. Decision & Next Steps

**Decision:** `PROMOTED` to `enwik9.ecar`. Proceeding to **Phase 1B: Static Shared Preset LZ77 Dictionary**.
