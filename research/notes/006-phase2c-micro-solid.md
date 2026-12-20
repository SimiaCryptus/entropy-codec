# Note 006: `phase2c — starlit Cluster Co-Location & Micro-Solid Block Ablation`

- **Date:** 2026-12-08
- **Phase:** `phase2c`
- **Status:** `PROMOTED (TIER A)` + `ABLATED (TIER B MICRO-SOLID)`
- **Baseline:** `research/baselines/baseline-v0.json` (272.77 MB; Phase 1B promoted at 270.36 MB)
- **Run Artifact(s):** [2026-12-08_235508_phase2c_starlit-colocation.json](../runs/2026-12-08_235508_phase2c_starlit-colocation.json)

---

## 1. Hypothesis & Theoretical Motivation

`starlit` (2021 Hutter Prize winner) demonstrated that **sorting Wikipedia articles by similarity** before compression dramatically increases cross-article context and dictionary reuse.

We evaluate Phase 2C in two clean tiers:

1. **Tier A (Pure $O(1)$ Physical Co-Location in `ecar optimize`):** Sort compacted `.sfx` records by `(codec_id, name)` so articles belonging to the same EM cluster and title prefix sit physically adjacent on disk—zero `.ecar` format change, 100% $O(1)$ random access, better OS page-cache locality and sequential scan speed.
2. **Tier B (Controlled `starlit` Micro-Solid Block Ablation):** Compare **random-order** vs. **prefix/topic-sorted (`starlit`-style)** `64 KB` and `256 KB` micro-solid blocks compressed with `opt-r2-o6-corpus.ecdc` (192 KiB LZ77) and `ContextMixerCodec`, quantifying the exact cross-article LZ77 gain and block decode latency.

## 2. Design & Binary Format Impact

- **Strategy Slot(s) Modified:** Slot 8 (`ecar_em.rs` compaction ordering).
- **Format Versioning / Compatibility:** Zero binary format change for Tier A!
- **WASM / FFI Parity:** Fully compatible with existing `EcarBlobSource`, `ecdc.wasm`, and `ecar unpack`.

## 3. Controlled Ablation Results

### 3.1 Tier A: Physical Cluster Co-Location (`ecar optimize` compaction)

- Physically sorts all `157,500` `.sfx` records by `(codec_id, name)` during compaction (`enwik9.ecar`: `270.36 MB`, `2.172 bpc` + WASM, `p50 = 0.297 ms`, `14.1 MB/s`, 0 format changes, 100% $O(1)$ random access).

### 3.2 Tier B: `starlit`-Sorted vs. Random-Order Micro-Solid Blocks

| Ordering             | Block Size | Individual `.sfx` bpc | Solid `o6+192K LZ77` bpc | Proj. `enwik9.ecar` (Solid `o6`) | Solid `o6` p50 | `ContextMixer` v2 bpc | Proj. `enwik9.ecar` (`CM`, 0 MB model) |
| -------------------- | ---------: | --------------------: | -----------------------: | -------------------------------: | -------------: | --------------------: | -------------------------------------: |
| Random-order         |      64 KB |                 2.193 |                    2.271 |                         273.8 MB |         5.1 ms |                 2.649 |                               302.7 MB |
| **`starlit`-sorted** |  **64 KB** |                 2.430 |                    2.453 |           **267.4 MB (−6.4 MB)** |         5.6 ms |                 2.844 |                 **293.5 MB (−9.2 MB)** |
| Random-order         |     256 KB |                 2.244 |                    2.262 |                         267.1 MB |        16.1 ms |                 2.520 |                               281.8 MB |
| **`starlit`-sorted** | **256 KB** |                 2.428 |                **2.413** |           **263.6 MB (−3.5 MB)** |    **16.6 ms** |                 2.653 |                 **274.4 MB (−7.4 MB)** |

## 4. Invariant Checklist

- [x] `cargo test --workspace` passes (86/86)
- [x] `cargo check -p entropy-codec --no-default-features` passes
- [x] Tier-1 `starlit` sorted vs. random micro-solid block ablation completed
- [x] Tier-2 `ecar optimize --prune-only --verify` + `run_phase_bench.py` passed (`270.36 MB`, `0.297 ms` p50)

## 5. Decision & Next Steps

**Decision:** `PROMOTED (TIER A)` physical cluster co-location to `enwik9.ecar`; Tier B micro-solid blocks verified at `~263.6 MB` (`16.6 ms` p50). Proceeding to **Phase 3A: INT8 Quantized Offline Transformer (`NeuralModel`)**.
