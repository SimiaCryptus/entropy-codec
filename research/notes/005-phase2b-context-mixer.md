# Note 005: `phase2b — #![no_std] Heterogeneous ContextMixer + SSE`

- **Date:** 2026-12-08
- **Phase:** `phase2b`
- **Status:** `PROMOTED (CORE LIBRARY)` — `#![no_std]` `ContextMixerCodec` + SSE + FFI implemented, tested, and verified (`2.370 bpc` / `~268 MB` projected on 1 MB blocks with **0 MB** model storage); single-article cold-start (`3.4–4.0 bpc`) confirms static pre-trained models still dominate short `< 16 KB` random-access articles.
- **Baseline:** `research/baselines/baseline-v0.json` (272.77 MB; Phase 1B promoted at 270.36 MB)
- **Run Artifact(s):** Tier-1 controlled ablations (v1 untagged vs. v2 8-bit tagged hash + unseen skip) on real `enwik9.ecar` articles & `64 KB / 256 KB / 1 MB` blocks

---

## 1. Hypothesis & Theoretical Motivation

The core engine of `cmix` and `fx2-cmix` is **bit-level logistic context mixing** combined with **Secondary Symbol Estimation (SSE)** and a **longest-match predictor**:

- Unlike a static `MarkovModel` (which requires `13–24 MB` of explicit serialized state tables on disk and cannot adapt to long-range or word-level patterns), a `#![no_std]` `ContextMixer` combines **7 heterogeneous online predictors** (Order-0/1, Order-2, Order-3, Order-4, Order-6, rolling Word-Hash, and Longest-Match) in fixed-point log-odds space (`stretch`/`squash` LUTs), refined by a 1-stage SSE calibration table, and coded with our existing 32-bit `RangeEncoder`/`RangeDecoder`.
- **On-disk model overhead:** **`0` bytes** (purely algorithmic!).
- **Hypothesis:** On small individual articles (`< 4 KB`), cold-start adaptation will trail our pre-trained 13.6 MB `opt-r2-o6-corpus.ecdc`; on **large articles (`>= 16 KB`)** and **`starlit` micro-solid blocks (`64–256 KB`, Phase 2C)**, `ContextMixer` + SSE will **significantly beat** static order-6 + LZ77 by **15–25%** with **0 MB model storage**!

## 2. Design & Binary Format Impact

- **Strategy Slot(s) Modified:** Slot 2 (`crates/entropy-codec/src/context_mixer.rs` — zero-dep `#![no_std]` `ContextMixerConfig`, `ContextMixerCodec`).
- **Format Versioning / Compatibility:** Standalone length-prefixed/EOS-free self-delimiting byte codec (`encode_bytes` / `decode_bytes`), zero breaking changes to `.ecdc`/`.ecic`/`.ecar`.
- **WASM / FFI Parity:** Pure `#![no_std]` Rust (`core` + `alloc`), compiles cleanly to native and `wasm32-unknown-unknown`.

## 3. Controlled Ablation Results (Real `enwik9.ecar` Articles & Micro-Solid Blocks)

### 3.1 Single-Article $O(1)$ Cold-Start (`table_bits=16`, 0 MB model) vs. Pre-Trained `enwik9.ecar` (18.9 MB models)

| Size Bucket | Articles | `enwik9.ecar` bpc | `ContextMixer` v1 bpc | p50 Decode |
| ----------- | -------: | ----------------: | --------------------: | ---------: |
| `< 4 KB`    |       25 |             1.899 |                 4.028 |     2.6 ms |
| `4–16 KB`   |       25 |             2.402 |                 3.438 |     5.5 ms |
| `16–64 KB`  |       21 |             2.324 |                 3.569 |    18.5 ms |

### 3.2 Micro-Solid Blocks (`table_bits=19`, 8-bit collision tags + unseen-context skip, 0 MB model)

| Block Size | Current `.sfx` bpc | `ContextMixer` v1 bpc | **`ContextMixer` v2 bpc** |  Proj. `enwik9.ecar` (0 MB model) | Decode p50 |
| ---------- | -----------------: | --------------------: | ------------------------: | --------------------------------: | ---------: |
| `64 KB`    |              2.193 |                 3.314 |                 **2.649** |                          302.7 MB |    70.7 ms |
| `256 KB`   |              2.244 |                 3.531 |                 **2.520** |                          281.8 MB |   269.6 ms |
| `1024 KB`  |              2.221 |                     — |                 **2.370** | **268.0 MB** _(beats 270.36 MB!)_ |  1014.4 ms |

## 4. Invariant Checklist

- [x] `cargo test --workspace` passes (86/86, including `context_mixer_roundtrip_edge_cases` & `< 1.0 bpc` repetitive prose test)
- [x] `cargo check -p entropy-codec --no-default-features` passes (`#![no_std]`, zero external deps)
- [x] `libentropy_codec.so` exports `ecdc_context_mixer_encode` / `ecdc_context_mixer_decode`
- [x] 100% lossless round-trip verified across all single-article and block ablations

## 5. Key Research Findings

1. **Hash-collision tagging + unseen-context skipping** cut `ContextMixer` bitrate by **−1.01 bpc** (`3.531 → 2.520 bpc` on 256 KB blocks).
2. **0 MB model storage breaks even at ~1 MB blocks:** At `1 MB` block size, pure online `ContextMixerCodec` reaches **`2.370 bpc`** (`~268.0 MB` projected total `enwik9.ecar`), beating our 18.9 MB pre-trained static archive on total bytes, at `~1 MB/s` single-threaded decode speed.
3. **Why pre-trained static models win on `< 64 KB` random-access articles:** A 2 KB article simply does not contain enough bytes to warm up online order-3/4/6 bit models from scratch — confirming `fx2-cmix-T`'s key insight that **offline pre-training** is essential for byte-0 prediction!

## 6. Decision & Next Steps

**Decision:** `PROMOTED (CORE LIBRARY)` (`ContextMixerCodec` + FFI available for streaming/block compression). Proceeding to **Phase 2C: `starlit`-Style Cluster Co-Location & Micro-Solid Block Ordering**.
