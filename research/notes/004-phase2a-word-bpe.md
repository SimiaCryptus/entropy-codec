# Note 004: `phase2a — Word-Level (AlphabetKind::Words) + LZ77 Candidate Codec`

- **Date:** 2026-12-08
- **Phase:** `phase2a`
- **Status:** `ABLATED / DEFERRED` (FFI + `ecar_em` Words dispatch added; ByteBPE `v512 o3 s4096` won **76% of articles / −6.27 MB payload**, but dense `.ecdc` table serialization costs `23.95 MB` vs. `13.66 MB` byte model → needs compact `.ecdc` model encoding to clear Global MDL)
- **Baseline:** `research/baselines/baseline-v0.json` (272.77 MB; Phase 1B promoted at 270.36 MB)
- **Run Artifact(s):** Tier-1 controlled ablations on 2,000 (`Words`) and 200 (`ByteBPE`) held-out `enwik9.ecar` articles

---

## 1. Hypothesis & Theoretical Motivation

Byte-level order-6 Markov models (`opt-r2-o6-corpus.ecdc`, 4,096 states, `13.66 MB`) only see 6 bytes of context (~1 English word). By contrast, `entropy-codec` already implements a `#![no_std]` prefix-free **`WordDictionary` (`AlphabetKind::Words`)** with embedded dictionary serialization, OOV escape fallback, Range coding, and word-level LZ77 — already supported in `ecdc` CLI and `web/ecdc.wasm`, yet **never dispatched in FFI or `ecar optimize`**.

With a `4,096–16,384` word dictionary (avg ~5.5 bytes/token):

- An **order-1 or order-2 word Markov model** spans **~10–18 bytes of linguistic context**,
- A word-level LZ77 match (`min_match = 2` words) captures multi-word phrases with tiny symbol distances,
- Even if a word codec only wins on long prose articles (while byte order-6 + LZ77 wins on markup/tables/stubs), `ecar optimize`'s **Global MDL gate** will keep the word codec if and only if its payload savings strictly exceed its model size!

## 2. Design & Binary Format Impact

- **Strategy Slot(s) Modified:** Slot 1 (`AlphabetKind::Words` dispatch in FFI + `ecar optimize` candidate compilation).
- **Format Versioning / Compatibility:** Zero binary format change! Uses existing `.ecdc` `AlphabetKind::Words` format already supported by `ecdc` CLI and `web/ecdc.wasm`.
- **WASM / FFI Parity:** Add `AlphabetKind::Words` dispatch to `ecdc_encode_eos` / `ecdc_decode_eos` in `crates/entropy-codec-ffi/src/lib.rs`.

## 3. Controlled Ablation Results (Disjoint Train vs. Held-Out `enwik9.ecar` Articles)

| Variant                            | Train Time |   Model Size | Eval Ratio | Baseline Ratio |                Wins | Proj. Standalone Payload Δ | Proj. Hybrid Payload Saved |
| ---------------------------------- | ---------: | -----------: | ---------: | -------------: | ------------------: | -------------------------: | -------------------------: |
| `words-v16k-o1-s256` + LZ77        |      1.6 s |      1.69 MB |     ~1.55× |          3.55× |           0 / 2,000 |                    +296 MB |                    0.00 MB |
| `words-v8k-o1-s512` + LZ77         |      1.6 s |      4.06 MB |     ~1.55× |          3.55× |           0 / 2,000 |                    +294 MB |                    0.00 MB |
| `bpe-v1024-o2-s2048` + 32K LZ77    |      4.4 s |     19.61 MB |     3.382× |         3.438× |      38 / 200 (19%) |                   +4.80 MB |                    1.66 MB |
| `bpe-v512-o3-s2048` + 64K LZ77     |      5.1 s |     11.62 MB |     3.364× |         3.438× |      32 / 200 (16%) |                   +6.36 MB |                    1.13 MB |
| **`bpe-v512-o3-s4096` + 64K LZ77** |  **5.5 s** | **23.95 MB** | **3.513×** |     **3.438×** | **152 / 200 (76%)** |               **−6.27 MB** |                **7.15 MB** |

## 4. Invariant Checklist

- [x] `AlphabetKind::Words` dispatch wired into `entropy-codec-ffi` and `ecar_em.rs`
- [x] `cargo test --workspace` & `--no-default-features` pass
- [x] 100% lossless round-trip verified on all `Words` and `ByteBPE` eval runs
- [ ] Global MDL win: `bpe-v512-o3-s4096` saves **−6.27 MB** payload (replacing `13.66 MB` byte model), but costs `23.95 MB` (`+10.29 MB` model delta → `+4.02 MB` net MDL) due to uncompressed 7-byte-per-leaf dense `.ecdc` state tables.

## 5. Key Research Findings

1. **Why `AlphabetKind::Words` lost badly:** Escaping OOV tokens (proper nouns, numbers, wikilinks) as raw 8-bit ASCII costs `8.0 bpb` on ~45% of Wikipedia text. Word codecs require subword fallback or byte-model OOV coding.
2. **Why `ByteBPE` (`vocab=512, order=3, states=4096`) crushed byte order-6 on payloads:** Zero OOV escapes + 9–14 byte effective context horizon beat our 8 MB-trained byte order-6 + 192K LZ77 codec on **76% of articles** (`3.513×` vs. `3.438×`, **−6.27 MB** standalone) in just **5.5 s** of training!
3. **The exact bottleneck for Global MDL:** `.ecdc` currently serializes `4,096 × 512` state tables uncompressed (~24 MB). Compressing `.ecdc` tables (or self-embedding the 5.9 KB BPE merge table with sparse/varint state encoding) would cut the BPE model from 24 MB → ~6 MB, turning Phase 2A into an immediate **~−12 to −15 MB** Global MDL win.

## 6. Decision & Next Steps

**Decision:** Keep `AlphabetKind::Words` FFI/CLI dispatch; defer full `ByteBPE` archive promotion until `.ecdc` table compression / embedded BPE merges are added, and proceed immediately to **Phase 2B: `#![no_std]` `ContextMixerModel` + SSE** (which needs **near-zero model bytes on disk**!).
