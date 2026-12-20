# Note 003: `phase1c — Per-Article Resettable Adaptive Overlay`

- **Date:** 2026-12-08
- **Phase:** `phase1c`
- **Status:** `OPT-IN / DEFERRED` (implemented & verified in core library; not enabled by default on LZ77 `enwik9.ecar` because LZ77 already captures repeated 4+ byte entities)
- **Baseline:** `research/baselines/baseline-v0.json` (272.77 MB; Phase 1B promoted at 270.36 MB)
- **Run Artifact(s):** Tier-1 controlled 2,000-article ablation on `opt-r2-o6-corpus.ecdc`

---

## 1. Hypothesis & Theoretical Motivation

Every Wikipedia article repeats its own subject-specific proper nouns, dates, foreign names, acronyms, and markup keys (`Ophrys`, `Colditz`, `Alcubierre`, `Targaryen`). Under a purely static corpus `MarkovModel`, non-LZ77 occurrences of those surprising transitions (`P_static(sym | ctx) < 0.25`) pay 4–12 bits every time.

We introduce a **Per-Article Resettable Adaptive Overlay** (`LocalAdaptiveOverlay`) on top of `CodeStrategy::Range` (with or without LZ77):

- A tiny **4,096-slot** direct-mapped context cache (`16 KiB` L1-resident, zeroed at byte 0 of every article — **0 cross-article state, 100% $O(1)$ random access**).
- Keyed by a rolling 3-byte context hash `(b[t-3], b[t-2], b[t-1])` (updated across both literals and decoded LZ77 matches).
- **Surprise-gated activation:** Only activates its binary cache-hit gate when `slot.hits >= 1` **and** `P_static(slot.pred_sym | state) < 0.25` (so common English transitions like `"th" -> 'e'` never pay cache-miss overhead!).
- On a cache hit, encodes the byte in **1 single `encode_pow2(hit, p_hit, 8)` call** (`~0.1–0.6 bits` instead of `4–12 bits`), skipping the Markov table lookup completely!
- **Model overhead:** **0 bytes** (1 header flag bit: `FLAG_LOCAL_OVERLAY = 1 << 7`).

- **Expected gain:** **−3 to −15 MB** on `enwik9.ecar` with `0` extra model bytes and `<= 0.60 ms` p50 decode latency.

## 2. Design & Binary Format Impact

- **Strategy Slot(s) Modified:** Slot 2 (`LocalAdaptiveOverlay` in `arith.rs` + `CompiledCodec::with_local_overlay(bool)` in `codec.rs`).
- **Format Versioning / Compatibility:**
  - Uses free header flag bit 7: `FLAG_LOCAL_OVERLAY = 1 << 7` in [format.rs](file:///home/andrew/code/cognotik-sites/Tools/tools/entropy-codec/crates/entropy-codec/src/format.rs).
  - Default `false` → bit-for-bit identical to existing `.ecdc` files.
  - Only supported on `CodeStrategy::Range` + `AlphabetKind::Bytes`.
- **WASM / FFI Parity:** Rebuild `libentropy_codec.so` and `web/ecdc.wasm`.

## 3. Controlled Ablation Results (2,000 Real `enwik9.ecar` Articles, Exact Same `opt-r2-o6-corpus.ecdc`)

| Variant                                             | Compressed Bytes (2,000 arts) |       Ratio |             Δ vs. Base | Wins / 2,000 | Decode p50 |
| --------------------------------------------------- | ----------------------------: | ----------: | ---------------------: | -----------: | ---------: |
| Base (`local_overlay = false`)                      |                     3,126,866 |     3.3108× |                      — |            — |   0.237 ms |
| Ablation v1 (3B ctx, `hits>=1`, `P_static < 25%`)   |                     3,228,027 |     3.2070× |   +101,161 B (+3.235%) |           32 |   0.323 ms |
| Ablation v2 (4B ctx, `hits>=4`, `P_static < 6.25%`) |                 **3,125,856** | **3.3118×** | **−1,010 B (−0.032%)** |      **415** |   0.299 ms |

## 4. Invariant Checklist

- [x] `cargo test --workspace` passes (84/84, including `local_adaptive_overlay_roundtrip_and_entity_gain`)
- [x] `cargo check -p entropy-codec --no-default-features` passes (`#![no_std]`, zero deps)
- [x] 100% lossless round-trip verified across all 2,000 real `enwik9.ecar` articles
- [x] Backward compatibility verified (`FLAG_LOCAL_OVERLAY = 1 << 7` defaults to `false`)
- [x] `libentropy_codec.so` rebuilt and verified
- [ ] Global MDL ROI vs. latency: only ~`−0.08 MB` projected across `enwik9.ecar` vs. `+0.06 ms` p50 latency

## 5. Key Research Finding (Why Binary Cache Overlay Is Subsumed by LZ77)

Because our codecs already run a 192 KiB LZ77 matcher (`min_match = 4`), almost every repeated proper noun or entity (`Colditz`, `Ophrys`, `Alcubierre`) is **already emitted as a single LZ77 `Match` token**. A binary 1-symbol cache gate can only help on repeated 1-byte surprising transitions that do _not_ trigger a 4-byte LZ77 match—and whenever LZ77 emits a `Match`, an active binary gate pays a miss penalty. True per-article adaptation on top of LZ77 requires **log-odds probability mixing** (Phase 2B `ContextMixerModel`) rather than a binary cache gate.

## 6. Decision & Next Steps

**Decision:** Keep `CompiledCodec::with_local_overlay(bool)` as a clean, tested opt-in feature for non-LZ77 streams, do **not** enable by default on LZ77 `enwik9.ecar`, and proceed immediately to **Phase 2A: Case-Folded & Clustered Word/BPE Tokenization**.
