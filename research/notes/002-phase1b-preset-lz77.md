# Note 002: `phase1b — Static Shared Preset LZ77 Dictionary`

- **Date:** 2026-12-08
- **Phase:** `phase1b`
- **Status:** `PROMOTED`
- **Baseline:** `research/baselines/baseline-v0.json` (272.77 MB; Phase 1A promoted at 270.85 MB)
- **Run Artifact(s):** [2026-12-08_233747_phase1b_preset-lz77-dict.json](../runs/2026-12-08_233747_phase1b_preset-lz77-dict.json)

---

## 1. Hypothesis & Theoretical Motivation

In `enwik9.ecar`, every `.sfx` article starts with an **empty** LZ77 sliding window. Across 157,499 Wikipedia articles (especially the `36,482` short articles in `o6-general` averaging `499 B`), recurring cross-article boilerplate (`[[Category:`, `{{cite web|`, `== External links ==`, `== References ==`, infobox fields, common English multi-word phrases) cannot be matched by LZ77 on first occurrence.

By pre-seeding every codec's LZ77 window with a **static shared preset dictionary** (e.g., `64–128 KiB` mined from high-document-frequency substrings across the cluster, ordered with the hottest phrases at the **tail** of the dictionary to minimize LZ77 distance bits), we unlock cross-article LZ77 matching while preserving **100% $O(1)$ per-article random access** and **zero decode hashing overhead**.

- **Model overhead:** Only `~64–128 KB` (`0.06–0.13 MB`) per codec — tiny relative to the 5–13 MB Markov table.
- **Distance-bit math:** Raising `MAX_LZ77_WINDOW_SIZE` from `64 KiB` to `256 KiB` keeps `distance_bucket_bits() == 5` (19 buckets ≤ 32), adding **0 extra bits** to all short local matches!
- **Expected gain:** **−10 to −30 MB** on `enwik9.ecar` `.sfx` payloads at `<= 0.45 ms` p50 decode latency.

## 2. Design & Binary Format Impact

- **Strategy Slot(s) Modified:** Slot 3 (`Lz77Config`, `ByteLz77Matcher`, `PresetLz77Index`, `mine_preset_dictionary`) + `CompiledCodec` + `.ecdc` binary format.
- **Format Versioning / Compatibility:**
  - Uses free header flag bit 6: `FLAG_LZ77_PRESET_DICT = 1 << 6` in [format.rs](file:///home/andrew/code/cognotik-sites/Tools/tools/entropy-codec/crates/entropy-codec/src/format.rs).
  - When `lz77_preset_dict` is empty, `FLAG_LZ77_PRESET_DICT` is `0` and output is bit-for-bit identical to existing v1/v2/v3 `.ecdc` files.
  - When set, `u32 dict_len` + `[u8; dict_len]` immediately follow the 11-byte LZ77 header block (protected by the trailing CRC-32).
  - `PresetLz77Index` precomputes the dictionary hash chains **once** on codec build/load; decode never touches any hash table (zero-alloc direct index into `&self.lz77_preset_dict`).
- **WASM / FFI Parity:** Rebuild `libentropy_codec.so` and `web/ecdc.wasm` (if `wasm32` target available) so native CLI, FFI, and browser WASM decode preset-dict `.ecdc` files seamlessly.

## 3. Controlled Ablation Results (vs. Baseline)

| Metric                               | Baseline v0 |  Phase 1A | Phase 1B (Preset LZ77 Dict) | Δ vs. Baseline |     Δ vs. 1A |
| ------------------------------------ | ----------: | --------: | --------------------------: | -------------: | -----------: |
| Total `.ecar` size                   |   272.77 MB | 270.85 MB |               **270.36 MB** |   **−2.41 MB** | **−0.49 MB** |
| `.sfx` payload                       |   247.30 MB | 247.30 MB |               **246.70 MB** |   **−0.60 MB** | **−0.60 MB** |
| Embedded models                      |    18.78 MB |  18.78 MB |                    18.91 MB |       +0.13 MB |     +0.13 MB |
| Auxiliary metadata                   |     2.86 MB |   0.94 MB |                 **0.93 MB** |   **−1.94 MB** |     −0.01 MB |
| Archive + `ecdc.wasm` (bpc vs. 1 GB) |       2.191 |     2.176 |                   **2.172** |     **−0.019** |   **−0.004** |
| Random-access p50 latency (ms)       |       0.332 |     0.299 |                   **0.298** |      −0.034 ms |    −0.001 ms |
| Throughput (MB/s)                    |        12.0 |      14.1 |                    **14.1** |      +2.2 MB/s |     0.0 MB/s |

## 4. Invariant Checklist

- [x] `cargo test --workspace` passes (83/83, including 256 KiB window + preset dict round-trip/compression-gain/edge-case tests)
- [x] `cargo check -p entropy-codec --no-default-features` passes (`#![no_std]`, zero deps)
- [x] `ecar optimize --verify` passes with 0 lossless mismatches across 111,902 overwrites
- [x] Backward compatibility verified on existing `.ecdc`/`.ecic`/`.ecar` files (`FLAG_LZ77_PRESET_DICT` bit 6)
- [x] `libentropy_codec.so` + `web/ecdc.wasm` rebuilt and verified
- [x] Strict Global MDL win (`−0.49 MB` net over 1A, `−2.41 MB` over baseline-v0, ~4.7× ROI on 128 KiB dict) with zero decode latency overhead (`0.298 ms` p50)

## 5. Key Research Finding (Why Gain Was −0.60 MB vs. −15 MB Hypothesis)

With an **order-6, 4,096-state Range Markov model**, frequent 8–12 byte Wikipedia boilerplate is _already_ predicted at ~1.8–2.2 bits/byte (~16–22 bits). Meanwhile, a preset-dict LZ77 match at distance `50,000–131,000` costs ~22–26 bits (`Match` token + length + 5-bit bucket + 15–16 extra bits). Thus our cost-aware LZ77 gate only beats order-6 literals on **longer (14–48 byte) or high-entropy recurring phrases**, whereas our initial miner extracted 24-byte fixed-window snippets. Future dictionary mining (e.g., variable-length suffix-array / zstd-style COVER mining up to 64–128 byte phrases) can unlock additional savings without changing the `.ecdc` format.

## 6. Decision & Next Steps

**Decision:** `PROMOTED` to `enwik9.ecar`. Proceeding to **Phase 1C: Per-Article Resettable Adaptive Overlay**.
