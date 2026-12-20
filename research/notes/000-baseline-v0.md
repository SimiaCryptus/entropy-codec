# Note 000: `baseline-v0 — Order-6 EM + Global MDL + JSON-Stripped enwik9.ecar`

- **Date:** 2026-12-08
- **Phase:** `phase0` (Baseline)
- **Status:** `PROMOTED` (Pinned Baseline v0)
- **Baseline Artifact:** [research/baselines/baseline-v0.json](../baselines/baseline-v0.json)

---

## 1. Summary of Starting State

`baseline-v0` establishes the verified pre-refactor reference point on `enwik9.ecar` (`157,499` independently random-access `.sfx` Wikipedia articles, order-6 Range + 64 KiB LZ77, 2 Global-MDL codecs, legacy `index.json`/`manifest.json` stripped):

| Component                                                             |           Bytes |            MB |       Share |
| --------------------------------------------------------------------- | --------------: | ------------: | ----------: |
| `.sfx` article payloads (`157,499` files)                             |     247,304,746 |     247.30 MB |      90.66% |
| Embedded codec models (`opt-r1-o6-corpus` + `opt-r1-o6-general`)      |      18,782,494 |      18.78 MB |       6.89% |
| Container overhead (`.ecar` header + entropy-coded names + 2 aliases) |       3,822,502 |       3.82 MB |       1.40% |
| Auxiliary metadata (`redirects.json`)                                 |       2,864,033 |       2.86 MB |       1.05% |
| **Total `.ecar` archive**                                             | **272,773,775** | **272.77 MB** | **100.00%** |

- **Raw article plaintext (5,000-article sample):** `868,694,270` B (`868.69 MB`)
- **Compression ratios:** `3.513×` payload-only (`2.277 bpc`), `3.185×` whole-archive (`2.512 bpc`)
- **Hutter-style total (+ `ecdc.wasm` 1.10 MB):** `273,875,226` B (`273.88 MB`, **`2.191 bpc`** vs. 1 GB `enwik9` XML)
- **Random-access seek+decode:** **p50 = `0.292 ms`**, **p95 = `1.033 ms`**, **p99 = `2.067 ms`**, **`14.5 MB/s`** (`2,686 articles/s`)

## 2. Where the Remaining Redundancy Lives (Headroom Analysis)

1. **Empty per-article LZ77 window (`~25–45 MB` headroom):** Every `.sfx` article starts with an empty 64 KiB LZ77 window. Short/medium articles (`36,482` articles averaging `499 B` in `o6-general`) cannot match Wikipedia boilerplate (`[[Category:`, `{{cite web|`, infobox templates, common phrases) across articles. → **Target: Phase 1B (Static Shared Preset LZ77 Dictionary).**
2. **Static-only per-article probability model (`~10–20 MB` headroom):** Proper nouns and article-specific terms repeat 10–100× within an article, yet static Markov states treat every non-LZ77 occurrence as equally surprising. → **Target: Phase 1C (Per-Article Resettable Adaptive Overlay).**
3. **Uncompressed `redirects.json` (`~2.0 MB` immediate headroom):** Stored as `2.86 MB` of raw JSON. → **Target: Phase 1A.**
4. **6-byte context horizon (`~45–75 MB` headroom):** Byte order-6 cannot capture multi-word grammar, long-range topic syntax, or sparse/gapped contexts. → **Target: Phase 2 (Case-Folded Word/BPE + `ContextMixerModel` + SSE + Micro-Solid Blocks) & Phase 3 (Quantized Offline Transformer `NeuralModel`).**
