# Hutter Prize Insights: Central Refactor & Strategy Roadmap

This is the **central refactor document** guiding the phase-by-phase evolution of `entropy-codec` (`ecdc` / `ecar`) using insights from the **Hutter Prize** and **Large Text Compression Benchmark (LTCB)** leaderboard winners (`fx2-cmix-T`, `fx2-cmix`, `starlit`, `cmix`, `xz`).

### Companion Methodology, Scripts & Research Hub

- **Research Methodology & Invariant Gates:** [docs/research-methodology.md](research-methodology.md) — scientific ablation rules, 2-tier benchmark gates, `#![no_std]` / WASM / lossless invariants, and phase lifecycle state machine.
- **Agent Research Notes & Experiment Ledger:** [research/README.md](../research/README.md) · [research/LEDGER.md](../research/LEDGER.md) · [research/notes/000-baseline-v0.md](../research/notes/000-baseline-v0.md)
- **Standard Benchmark Harness:** [experiments/run_phase_bench.py](../experiments/run_phase_bench.py) (automated cargo gates + delta scorecard vs. `research/baselines/baseline-v0.json` + JSON run logs + ledger recording)
- **Hutter Leaderboard Benchmark & Docs:** [experiments/wikipedia-encoder/bench_hutter.py](../experiments/wikipedia-encoder/bench_hutter.py) · [docs/hutter-benchmark.md](hutter-benchmark.md)
- **Archival Optimization Architecture:** [docs/archive-optimization.md](archive-optimization.md)

---

## 0. Phase-by-Phase Execution Tracker & Gate Criteria

Every phase progresses strictly through `PROPOSED → HYPOTHESIS → PROTOTYPE → ABLATION (Tier 1) → FULL BENCH (Tier 2) → PROMOTED` (see [research-methodology.md](research-methodology.md)).

| Phase  | Sub-Phase / Strategy                                                                                             | Target Slot   | Status                     |                                         Target Archive Size |         Latency Budget (p50) | Research Note                                                                                  |
| ------ | ---------------------------------------------------------------------------------------------------------------- | ------------- | -------------------------- | ----------------------------------------------------------: | ---------------------------: | ---------------------------------------------------------------------------------------------- |
| **0**  | **Pinned Baseline (`baseline-v0`)** — Order-6 EM + Global MDL + JSON strip                                       | Slots 2, 3, 8 | **`PROMOTED`**             |                                    **272.77 MB** _(actual)_ |      **0.292 ms** _(actual)_ | [000-baseline-v0.md](../research/notes/000-baseline-v0.md)                                     |
| **1A** | **Compressed `redirects` Table** — Entropy-coded `redirects.json.sfx` replacing raw 2.86 MB JSON                 | Slot 8        | **`PROMOTED`**             |                                  **270.85 MB** _(−1.92 MB)_ |      **0.299 ms** _(actual)_ | [001-phase1a-redirects.md](../research/notes/001-phase1a-redirects.md)                         |
| **1B** | **Static Shared Preset LZ77 Dictionary** — 64–128 KiB cross-article preset window (`FLAG_LZ77_PRESET_DICT`)      | Slot 3        | **`PROMOTED`**             |                                  **270.36 MB** _(−2.41 MB)_ |      **0.298 ms** _(actual)_ | [002-phase1b-preset-lz77.md](../research/notes/002-phase1b-preset-lz77.md)                     |
| **1C** | **Per-Article Resettable Adaptive Overlay** — 16 KiB surprise-gated local cache (`FLAG_LOCAL_OVERLAY`)           | Slot 2        | `OPT-IN`                   |                −0.032% _(subsumed by LZ77; deferred to 2B)_ |                     0.299 ms | [003-phase1c-local-overlay.md](../research/notes/003-phase1c-local-overlay.md)                 |
| **2A** | **Word/BPE Tokenization** — `Words` FFI dispatch + `ByteBPE v512 o3 s4096` ablation                              | Slot 1        | `ABLATED`                  | −6.27 MB payload _(76% wins; needs compact `.ecdc` tables)_ |            0.15 ms _(Words)_ | [004-phase2a-word-bpe.md](../research/notes/004-phase2a-word-bpe.md)                           |
| **2B** | **`#![no_std]` `ContextMixerCodec` + SSE** — 7-model tagged log-odds mixer + SSE + FFI                           | Slot 2        | **`PROMOTED (LIB)`**       |  **2.370 bpc** on 1 MB blocks _(0 MB model; ~268 MB proj.)_ |              70–270 ms / blk | [005-phase2b-context-mixer.md](../research/notes/005-phase2b-context-mixer.md)                 |
| **2C** | **`starlit` Cluster Co-Location & Micro-Solid Ablation** — `(codec_id, name)` compaction + 64–256 KB block study | Slot 8        | **`PROMOTED (TIER A)`**    |              **270.36 MB** $O(1)$ _(~263.6 MB micro-solid)_ | **0.297 ms** _(16.6 ms blk)_ | [006-phase2c-micro-solid.md](../research/notes/006-phase2c-micro-solid.md)                     |
| **3A** | **INT8 Quantized `NeuralModel` (`.ecdc` v3)** — Per-tensor INT8 (`reserved[2]=1`, ~4× model shrink)              | Slot 2        | **`PROMOTED (CORE+WASM)`** |       ~4× smaller neural `.ecdc` _(ready for GPU exporter)_ |   Deterministic `#![no_std]` | [007-phase3a-quantized-transformer.md](../research/notes/007-phase3a-quantized-transformer.md) |

---

## 1. The Core Design Principle: Extracting Hutter Gains Without Losing $O(1)$ Random Access

On `enwik9`, the top Hutter Prize entry (`fx2-cmix-T`, July 2026) reaches **`100.42 MB` (`0.803 bpc`)**, while our current `enwik9.ecar` reaches **`272.77 MB` (`2.191 bpc` with `ecdc.wasm`)** — already beating `gzip -9` (`309.03 MB`) while delivering **`0.29 ms` p50 $O(1)$ per-article random access** in `~19 MB` RAM (natively or in-browser via WebAssembly).

We do **not** want to turn `entropy-codec` into a 50-hour, 10 GB-RAM sequential compressor. Instead, we can decompose _why_ Hutter winners compress 2.5× tighter and map each mechanism onto our **8 composable strategy slots** ([composable-architecture.md](file:///home/andrew/code/cognotik-sites/Tools/tools/entropy-codec/docs/composable-architecture.md)), preserving:

- **Zero external dependencies & `#![no_std]` core** (`core` + `alloc`),
- **$O(1)$ per-article (or micro-block) random access** in `.ecar` + `.sfx`, and
- **Fast native & WebAssembly execution**.

### Summary Matrix: Leaderboard Lessons → `entropy-codec` Strategies

| #     | Leaderboard Source         | Technique                                                     | Target Strategy Slot              | Random Access              | Est. `enwik9.ecar` Gain | Effort  |
| ----- | -------------------------- | ------------------------------------------------------------- | --------------------------------- | -------------------------- | ----------------------: | ------- |
| **1** | `xz` / `cmix` match models | **Static Shared Preset LZ77 Dictionary**                      | Slot 3 (Redundancy Transform)     | **100% $O(1)$**            |       **−25 to −45 MB** | Low     |
| **2** | `fx2-cmix` / `starlit`     | **Case-Folded & Clustered Word/BPE Transform**                | Slot 1 (Alphabet & Tokenization)  | **100% $O(1)$**            |       **−20 to −35 MB** | Medium  |
| **3** | `cmix` / `fx2-cmix`        | **Heterogeneous Context Mixer + SSE**                         | Slot 2 (Context & Probability)    | **100% $O(1)$**            |       **−25 to −40 MB** | Medium  |
| **4** | `fx2-cmix-T` (2026 #1)     | **Offline Pre-Trained Quantized Transformer (`INT4`/`INT8`)** | Slot 2 (`NeuralModel`)            | **100% $O(1)$**            |       **−50 to −90 MB** | High    |
| **5** | `starlit` (2021)           | **Semantic Article Clustering + Micro-Solid Blocks**          | Slot 8 (Container & `.ecar`)      | $O(1)$ per 64–256 KB block |       **−20 to −40 MB** | Medium  |
| **6** | `cmix` / `paq`             | **Per-Article Resettable Adaptive Overlay**                   | Slot 2 (Hybrid Static + Adaptive) | **100% $O(1)$**            |       **−10 to −20 MB** | Low–Med |
| **7** | `fx2` / `starlit`          | **Composable Reversible Pre-Filters**                         | Slot 1 (Pre-Filter Pipeline)      | **100% $O(1)$**            |        **−8 to −15 MB** | Low–Med |
| **8** | Archive hygiene            | **Compressed `redirects` Table**                              | Slot 8 (`.ecar` auxiliary)        | **100% $O(1)$**            |             **−2.0 MB** | Trivial |

---

## 2. Deep Dive: 8 Concrete Strategy & Feature Proposals

### Proposal 1: Static Shared Preset LZ77 Dictionary _(Slot 3: Redundancy Transform)_

- **What leaderboard winners do:** `xz` (1 GiB dictionary) and `cmix` match models capture massive repetition across articles—Wikipedia boilerplate (`[[Category:`, `{{cite web|`, `== External links ==`, infobox fields, common phrases, and HTML/wiki markup). In `enwik9.ecar`, each `.sfx` article starts with an **empty** 64 KiB LZ77 window, so short articles (avg 499 B in our `o6-general` cluster!) barely benefit from LZ77 at all.
- **How to build it in `entropy-codec`:**
  - Extend `Lz77Config` with an optional `preset_dict: Option<Vec<u8>>` (or shared `.ecdc` dictionary section, e.g., **64 KiB – 4 MiB** mined from the highest-savings cross-article substrings during `ecar optimize` or `ecdc train`).
  - Pre-seed the LZ77 sliding window and hash chains with `preset_dict` at the start of every `encode` / `decode` call (zero extra bytes in `.sfx` payloads; dictionary is stored once in the `.ecdc` model).
  - Because `preset_dict` is static and immutable, **every article remains 100% $O(1)$ independently decodable** with virtually zero added decode latency!
- **Expected impact:** **−25 to −45 MB** on `enwik9.ecar` (immediately pushing `enwik9.ecar` below `bzip2 -9`'s `256.13 MB` while keeping sub-millisecond random access).

---

### Proposal 2: Case-Folded, Morphologically-Clustered Word/BPE Tokenization _(Slot 1: Alphabet & Tokenization)_

- **What leaderboard winners do:** Both `starlit` and `fx2-cmix` preprocess English text using a dictionary that replaces frequent words with compact token IDs while emitting explicit case markers (`Capitalized`, `ALLCAPS`) and **sorting dictionary IDs by semantic/morphological similarity** so related words share high-order context hashes. `fx2-cmix` further splits words into linguistic classes (function words, content words, stems).
- **How to build it in `entropy-codec`:**
  - Upgrade our existing `WordDictionary` (`--alphabet words`) and `ByteBpeTokenizer` (`--alphabet bpe`) with:
    1. **Reversible case-folding:** Fold `TitleCase` and `UPPERCASE` tokens to lowercase prefixed by a 1-symbol case modifier, collapsing vocabulary fragmentation (`The`/`the`, `United`/`united`).
    2. **Implicit space elision:** Emit a compact `Space+Word` token for the 90%+ case where words are separated by a single ASCII space.
    3. **Distributional ID ordering:** Order word/BPE IDs by left/right context similarity (using our existing `#![no_std]` PCA/SVD machinery!) so Markov backoff and neural embeddings converge faster.
  - At order 2–3 over words/BPE tokens, a `4,096`-state Markov model effectively spans **15–25 bytes of context** (far beyond byte order-6!).
- **Expected impact:** **−20 to −35 MB** on prose-heavy Wikipedia clusters; directly composable with `ecar optimize` (the Global MDL gate can automatically keep a Word/BPE codec for long prose articles alongside a byte+LZ77 codec for tables/markup!).

---

### Proposal 3: Lightweight `#![no_std]` Heterogeneous Context Mixer + SSE _(Slot 2: Context & Probability Model)_

- **What leaderboard winners do:** The heart of `cmix` and `fx2-cmix` is **logistic context mixing**—combining probability estimates $p_1, \dots, p_M$ from _structurally different_ models (byte $n$-grams, sparse/gapped contexts like `(b[t-1], b[t-3])`, whole-word hash contexts, match-length models, indirect contexts) in log-odds space:
  $$\operatorname{logit}(p_{\text{mix}}) = \sum_{m=1}^{M} w_m \cdot \operatorname{logit}(p_m), \qquad \operatorname{logit}(p) = \ln\frac{p}{1-p}$$
  followed by **Secondary Symbol Estimation (SSE / APM)**: a small quantized calibration table mapping `(quantized_logit, low_order_context) -> calibrated_probability` to correct systematic mixer bias before arithmetic/range coding.
- **How to build it in `entropy-codec`:**
  - Implement a new `ContextMixerModel` in `crates/entropy-codec` (`#![no_std]`, zero dependencies) combining **4–6 lightweight orthogonal sub-models**:
    1. Contiguous byte Markov (`order 6`),
    2. Sparse / gapped byte context (`(b[t-1], b[t-3])` and `(b[t-2], b[t-4])`),
    3. Current-word & previous-word FNV-1a rolling hash context,
    4. Longest-match predictor (predicting the byte immediately following the longest match in the sliding window + preset dict).
  - Mix in fixed-point log-odds space (precomputed 256-entry `logit`/`sigmoid` LUTs — zero `f64` transcendental calls in the inner loop!) + a 2 KiB SSE calibration table, feeding directly into our existing `Range` / `Arithmetic` coder.
  - Weights $w_m$ can be learned offline during `train` (pure static mixer = $O(1)$ random access) or updated per-byte with a tiny learning rate during each article.
- **Expected impact:** **−25 to −40 MB** on `enwik9.ecar` while staying within ~1–5 ms per article.

---

### Proposal 4: Offline Pre-Trained, Quantized Tiny Transformer (`INT4`/`INT8`) _(Slot 2: `NeuralModel` — the `fx2-cmix-T` Breakthrough)_

- **What leaderboard winners do:** `fx2-cmix-T` (Vladimir Ivanov, July 2026, **#1 at `100.42 MB` / `0.803 bpc`**) demonstrated the biggest paradigm shift in Hutter Prize history: replacing slow online-trained LSTMs with an **offline GPU-trained, 6M-parameter Transformer** whose weights are aggressively quantized and packed directly into the binary. Because the model is pre-trained offline, it knows English grammar, world knowledge, and Wikipedia structure from **byte 0**—no warm-up required!
- **Why this fits `entropy-codec` uniquely well:**
  - Unlike online adaptive models, an **offline pre-trained Transformer is 100% compatible with $O(1)$ per-article random access!** Every article starts with a clean KV-cache and immediately gets world-knowledge-level next-token probabilities on byte 0.
  - `entropy-codec` **already has** a deterministic `#![no_std]` `NeuralModel` (MLP + self-attention) wired into the `Range`/`Arithmetic` coder and `.ecdc` format!
- **How to upgrade `NeuralModel` into a `fx2-cmix-T`-class engine:**
  1. **INT4 / INT8 Group-Quantized Weights:** Pack a 2M–6M parameter byte/BPE Transformer into **1.5–4.0 MB** inside an `.ecdc` file (smaller than our current 13.5 MB Markov table, so it easily clears Global MDL!).
  2. **Incremental KV-Cache Inference:** Maintain a ring-buffer KV-cache of length 128–512 tokens so each byte/token is $O(L \cdot d)$ instead of $O(L^2 \cdot d)$.
  3. **Hybrid Markov + Transformer Logit Mixing:** Blend the Transformer's next-token distribution with our fast `order=6` Markov + LZ77 match predictor (so exact local repetitions use LZ77/Markov while novel prose uses the Transformer).
  4. **Offline Training Exporter:** Provide a companion Python/PyTorch training script under `experiments/` that trains a tiny BPE/byte Transformer on the corpus sample, quantizes to INT4/INT8, and exports a standard `.ecdc` file loadable by native `ecdc`, C-ABI FFI, and `ecdc.wasm` (with optional WASM SIMD128 acceleration).
- **Expected impact:** **−50 to −90 MB** on `enwik9.ecar` — potentially bringing random-access `.ecar` into the **`150–190 MB`** range (rivaling `xz -9e`'s 1 GiB sequential LZMA2 while preserving $O(1)$ per-article access!).

---

### Proposal 5: `starlit`-Style Semantic Ordering & Opt-In Micro-Solid Blocks _(Slot 8: `.ecar` Container)_

- **What leaderboard winners do:** `starlit` (2021) pioneered **SorTing ARticLes by sImilariTy**—clustering and reordering Wikipedia articles so topically adjacent articles sit next to each other in the stream, maximizing cross-article context and dictionary reuse.
- **How to build it in `entropy-codec` (two tiers):**
  1. **Tier A — Pure $O(1)$ Physical Co-Location:** During `ecar optimize` compaction, emit `.sfx` records grouped by their winning EM cluster (and ordered by surprisal/PCA projection within each cluster). Zero format change, 100% $O(1)$ random access, and dramatically better OS page-cache locality + per-cluster preset LZ77 dictionaries.
  2. **Tier B — Opt-In Micro-Solid Blocks (`ecar pack --solid-block 64K`):** Bundle 8–32 semantically adjacent articles (sorted by `ecar optimize` cluster + PCA embedding) into a single `64–256 KiB` compressed block with a tiny per-block article offset table.
     - Unlocks cross-article LZ77 matches and short-range online adaptation across sibling articles (e.g., 20 consecutive _Star Trek_ episode articles or 30 consecutive _US City_ articles!).
     - Single-article random access still decodes only **one 64 KiB block (<2 ms)** instead of the whole 1 GB archive!
- **Expected impact:** **−20 to −40 MB** in micro-solid mode at <2 ms random-access latency.

---

### Proposal 6: Per-Article Resettable Adaptive Overlay _(Slot 2: Hybrid Static + Fast-Adaptive)_

- **What leaderboard winners do:** Every Wikipedia article repeats its own proper nouns, acronyms, dates, and subject-specific terms (`Continuation War`, `Colditz`, `Alcubierre`, `Targaryen`) 10–100 times. A purely static corpus model is surprised by those tokens on _every_ occurrence (outside the LZ77 window or for short 2–3 byte fragments).
- **How to build it in `entropy-codec`:**
  - Combine our static pre-trained `MarkovModel` with a tiny **per-article resettable adaptive cache** (e.g., a 4–8 KiB local count table or Fenwick-tree overlay reset to zero at the start of every article).
  - At each symbol, blend `P(sym | ctx) = (1 - α) · P_static(sym | ctx) + α · P_local(sym | ctx)` where `α = n_local / (n_local + τ)`.
  - Zero cross-article state (**100% $O(1)$ random access**), zero extra model bytes on disk, and instant adaptation to each article's unique vocabulary!
- **Expected impact:** **−10 to −20 MB** on `enwik9.ecar` with negligible memory and latency overhead.

---

### Proposal 7: Composable Reversible Pre-Filters _(Slot 1: Pre-Filter Pipeline)_

- **What leaderboard winners do:** `fx2` and `starlit` apply domain-aware reversible transforms before entropy coding (normalizing `[[wikilinks]]`, `{{templates}}`, XML/JSON delimiters, HTML entities, and numeric deltas).
- **How to build it in `entropy-codec`:**
  - Add an optional `PreFilter` bitmask / pipeline in `.ecdc` v4 headers (implemented in `#![no_std]` Rust so native CLI, FFI, and `ecdc.wasm` all decode transparently):
    - `CaseFoldFilter`: reversible capitalization escape coding,
    - `WikiMarkupFilter`: compact single-byte escape codes for high-frequency MediaWiki delimiters (`[[`, `]]`, `{{`, `}}`, `==`, `'''`, `<ref>`, `</ref>`),
    - `DeltaFilter`: byte/integer delta encoding for numeric/time-series payloads.
  - Because `ecar optimize` evaluates candidates under Global MDL, domain filters are only kept if they strictly shrink total archive bytes.
- **Expected impact:** **−8 to −15 MB** on wikitext/structured corpora.

---

### Proposal 8: Compressed Auxiliary Metadata (`redirects.ecdc`) _(Slot 8: `.ecar` Hygiene)_

- **Quick win:** In `enwik9.ecar`, `redirects.json` is currently **`2.86 MB`** of uncompressed UTF-8 JSON (`1.05%` of the entire archive).
- **How to build it:** Store redirects as a sorted, front-coded (or TSV) stream compressed with a tiny `order=2` `.ecdc` codec (`redirects.sfx` or `redirects.ecdc`), decoded lazily on mount in `ecdc.wasm` in ~5 ms.
- **Expected impact:** **−2.0 MB** immediately with trivial effort.

---

## 3. Prioritized Implementation Roadmap & Projected `enwik9.ecar` Trajectory

```mermaid
flowchart LR
    Now["Current enwik9.ecar\n272.77 MB (2.19 bpc)\n0.29 ms p50 | O(1)"]
    P1["Phase 1: Quick Wins\nPreset LZ77 Dict + Local Overlay\n+ Compressed Redirects\n~225–238 MB (~1.85 bpc)\n<0.5 ms p50 | O(1)"]
    P2["Phase 2: Linguistic & Mixer\nCase-Folded Word/BPE\n+ ContextMixer + SSE\n+ Micro-Solid Option\n~185–205 MB (~1.55 bpc)\n~1–3 ms p50 | O(1)"]
    P3["Phase 3: Frontier Neural\nINT4/INT8 Offline Transformer\n+ Hybrid Logit Mixer\n~140–175 MB (~1.25 bpc)\n~10–30 ms p50 | O(1)"]

    Now --> P1 --> P2 --> P3
```

### Phase 1 — High-ROI, Low-Complexity Wins _(Target: **~225–238 MB**, beats `bzip2 -9`!)_

1. **Static Shared Preset LZ77 Dictionary** (`Lz77Config::preset_dict`, mined automatically during `ecar optimize`).
2. **Per-Article Resettable Adaptive Overlay** (4–8 KiB local count blend on top of static `MarkovModel`).
3. **Compressed `redirects` table** (replace raw 2.86 MB `redirects.json`).

### Phase 2 — Linguistic Tokenization & Context Mixing _(Target: **~185–205 MB**, rivals `xz -9e`!)_

1. **Case-Folded & Distributional Word/BPE Tokenizer** integrated into `ecar optimize` candidate discovery.
2. **`#![no_std]` `ContextMixerModel` + SSE** (byte order-6 + sparse bigrams + word hash + match model mixed in fixed-point log-odds space).
3. **`starlit`-Style Cluster Co-Location & Opt-In 64 KiB Micro-Solid Blocks** (`ecar pack --solid-block 64K`).

### Phase 3 — `fx2-cmix-T`-Class Quantized Neural Codec _(Target: **~140–175 MB**, $O(1)$ random access!)_

1. **INT4/INT8 Group-Quantized Transformer** in `NeuralModel` with ring-buffer KV-cache and SIMD/WASM-SIMD matmul kernels.
2. **Offline GPU Training → `.ecdc` Quantized Exporter** (`experiments/train_transformer_codec.py`).
3. **Hybrid `Markov + LZ77 + Quantized Transformer` Logit Mixer**, gated automatically by `ecar optimize`'s Global MDL backward-elimination so neural models are only retained on clusters where their payload savings strictly exceed their 1–4 MB quantized weight footprint.
