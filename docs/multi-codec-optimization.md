# Multi-Codec Optimization, Cross-Codec PCA, Orthogonal LZ77 & Symbol-Level EM

> **Status:** Implemented (`entropy-codec` `#![no_std]` core + `ecdc` CLI)  
> **Builds on:** [`InterleavedCodec` (`.ecic`)](binary-interleaved-codecs.md), `ThermoMixedCodec` (`.ecmc`), `ecdc sfx`, and [`.ecar` codec banks](ecar-format.md)

---

## 1. Overview

Real-world files rarely come from a single stationary statistical source. A single Wikipedia article mixes natural-language prose, infobox markup, templates, and URLs; technical documentation alternates between Markdown prose, JSON payloads, and source code.

Previously, `InterleavedCodec` required the caller to **manually choose and order** $K$ codecs up front, while multi-codec bank selection existed only at the whole-document level in `.ecar` archive pipelines.

This feature unifies and expands `entropy-codec`'s multi-codec stack into an end-to-end pipeline for **single files, self-extracting (`.sfx`) executables, bank diagnostics, and successor codec training**:

```mermaid
flowchart LR
    Bank["Candidate Codec Bank<br/>(M .ecdc models)"] --> Group["Input-Coder Grouping<br/>(AlphabetKind)"]
    Group --> Cost["Per-Symbol Cost Table W<br/>(N × M Lockstep costs)"]
    Cost --> Stats["Per-Codec Statistics<br/>(Summary Default)"]
    Cost --> PCA["Streaming PCA<br/>(O(M²) Jacobi)"]
    Cost --> DB["Opt-In Symbol DB<br/>(.ecdb / CSV / JSONL)"]
    Stats --> Opt["4-Stage Joint Optimizer<br/>(Subset + Cycle + Viterbi + Golomb-k)"]
    PCA --> Opt
    Opt -->|"K = 1"| Single["Single .ecdc + SFX"]
    Opt -->|"K ≥ 2"| LZ["Orthogonal LZ77 Layer<br/>(Shared Window)"]
    LZ -->|"Literal Fallthrough"| IC["Scheduled-Interleave<br/>(.ecic v1/v2)"]
    IC --> SFX["Auto-Addressed SFX<br/>(Dedup Sidecar .ecic)"]
    IC --> EM["Symbol-Level Masked EM<br/>(Hard & Soft Successors)"]
```

Key capabilities:

- **Single-File & SFX Auto-Selection:** Point `ecdc sfx` or `ecdc encode` at an entire `--codec-dir` (e.g., `library/`) and let the optimizer pick the globally best single codec ($K = 1$) or interleaved schedule ($K \ge 2$), emitting deduplicated sidecar `.ecic` bundles when needed.
- **Per-Codec Statistics & Cross-Codec PCA:** Summarize codec specialization, redundancy, and effective regime dimensionality in $O(M^2)$ memory with zero external dependencies (`#![no_std]` Jacobi eigensolver).
- **Orthogonal LZ77 Layer:** Decouple LZ77 sliding-window matching onto an orthogonal front-end layer ahead of the scheduled-interleave encoder so backreferences span across regimes and only literal fallthroughs invoke the interleaved coder.
- **Symbol-Level Successor Codec Training (Hard & Soft EM):** Retrain successor codecs strictly on the symbols each codec is selected to encode—while keeping `Lockstep` $n$-gram contexts warm across regime boundaries.

---

## 2. Per-Symbol Cost Table, Statistics & Opt-In Database

### 2.1 Cost Table Accumulation (`CostTable` & `StreamingCostAccumulator`)

Given $M$ compatible codecs sharing the same `AlphabetKind` and tokenizer (partitioned automatically via `group_compatible_codecs`), `CostTable` evaluates each codec in `Lockstep` over the $N$-symbol stream to produce $W \in \mathbb{R}^{N \times M}$, where $W_{i,m}$ is the exact bit cost (surprisal) of symbol $s_i$ under codec $C_m$.

For very large streams where materializing $N \times M$ costs is undesirable, `StreamingCostAccumulator` computes running per-codec statistics and the $M \times M$ PCA covariance matrix in a single pass using $O(M^2)$ RAM.

### 2.2 Per-Codec Statistics (`CodecBankStats`) — _Default Summary_

By default, analysis and auto-selection commands always emit **compact summaries** rather than dumping massive per-symbol tables:

- **Global compression:** total bits, bits/symbol, bits/byte (`bpb`), compression ratio.
- **Surprisal distribution:** mean, standard deviation, and quantiles ($p_{50}, p_{90}, p_{99}$).
- **Oracle competition:**
  - `oracle_wins` & `oracle_share`: fraction of symbols where $C_m$ achieves $\min_{m'} W_{i,m'}$.
  - `unique_win_bits`: total bits saved by $C_m$ over the _second-best_ codec on symbols where $C_m$ wins (isolates irreplaceable domain specialists).
  - `mean_regret_vs_oracle`: average excess bit cost above the per-symbol oracle.
- **Interleaved attribution (post-optimization):** assigned symbol count, segment count, mean segment length, and pairwise Pearson correlation matrix across codecs.

### 2.3 Per-Symbol Encoding Database — _Opt-In on Request_

When full per-symbol inspection is explicitly requested (`--export-db <path>`), `CostTable` exports per-symbol records in three formats (`SymbolDbFormat`):

| Format      | Flag                | Description                                                                                                                     |
| ----------- | ------------------- | ------------------------------------------------------------------------------------------------------------------------------- |
| **`.ecdb`** | `--db-format ecdb`  | Compact binary columnar format (magic `"ECDB"`, version `1`, typed `u64`/`u32`/`u16`/`f32` fields, trailing IEEE 802.3 CRC-32). |
| **CSV**     | `--db-format csv`   | Standard headered CSV; supports `--db-window <B>` block averaging for compact inspection on large files.                        |
| **JSONL**   | `--db-format jsonl` | Line-delimited JSON objects; also supports `--db-window <B>` and `--all-codecs` vs. selected-subset columns.                    |

Each record includes `symbol_idx`, `byte_offset`, `byte_len`, `symbol_id`, `oracle_codec`, `oracle_bits`, `margin_bits`, `assigned_codec`, `segment_id`, `regret_bits`, and per-codec `costs`.

---

## 3. Cross-Codec Streaming PCA

Because raw bit costs $W_{i,m}$ are dominated by _intrinsic symbol difficulty_ (common symbols are cheap for every codec; rare symbols are expensive for every codec), `PcaConfig` supports three preprocessing modes (`PcaPreprocess`):

| Mode                          | Transform                                         | What Principal Components Capture                                                           |
| ----------------------------- | ------------------------------------------------- | ------------------------------------------------------------------------------------------- |
| **`RowCentered`** _(default)_ | $R_{i,m} = (W_{i,m} - \bar{w}_{i,\cdot}) - \mu_m$ | Strips intrinsic symbol entropy; every PC isolates **inter-codec regime divergence**.       |
| **`ExcessOverOracle`**        | $\Delta_{i,m} = W_{i,m} - \min_{m'} W_{i,m'}$     | Non-negative specialization penalties; codecs failing on the same regimes cluster together. |
| **`ColumnCentered`**          | $\tilde{W}_{i,m} = W_{i,m} - \bar{w}_{\cdot, m}$  | PC1 captures baseline symbol difficulty; PC2+ capture cross-codec divergence.               |

Optional block smoothing (`window_size > 1`, e.g., `--pca-window 16`) averages consecutive symbol rows before PCA to suppress single-byte noise and highlight macroscopic regimes.

**Zero-dependency `#![no_std]` computation:**

1. Accumulates the symmetric $M \times M$ covariance matrix $C = \frac{1}{N'-1}\tilde{W}^\top\tilde{W}$ in $O(M^2)$ memory (for $M = 200$, $C$ is only 320 KB).
2. Computes exact eigenpairs via a deterministic cyclic **Jacobi symmetric eigensolver** with canonical sign convention (largest-magnitude entry positive).
3. Outputs `eigenvalues`, `explained_variance_ratio`, `cumulative_variance`, `effective_dimensions(0.95)`, `codec_loadings` ($M \times r$), and opt-in `symbol_scores` ($Z = \tilde{W}V$, disabled by default).

> **Interpreting `effective_dim_95`:** Under `RowCentered` preprocessing, $R$ distinct statistical regimes span at most $R - 1$ dimensions of inter-codec contrast. A 3-regime document (e.g., prose + markup + code) typically exhibits `effective_dim_95 = 2` with PC1 + PC2 explaining $\approx 100\%$ of inter-codec variance.

---

## 4. Joint Codec Selection, Cyclic Ordering & Interval Optimization

`InterleavedOptimizer` jointly chooses the **codec subset $S$**, **cyclic order $\pi$**, **segment boundaries**, and **Exp-Golomb parameter $g$** in four stages:

1. **Stage 1 — Candidate Pre-Filtering ($M \to P$):** Builds a high-value shortlist $P$ (default `20`) combining top generalists (lowest total bits), top specialists (highest `unique_win_bits` / `oracle_wins`), and **PCA loading extremal codecs** ($\arg\min/\arg\max$ along top PCs) to guarantee orthogonal regime coverage while dropping duplicates.
2. **Stage 2 — Subset Selection ($1 \le K \le K\_{\max}$):**
   - $K = 1$: exact bit-length baseline across all $M$ codecs.
   - $K = 2$: exact pairwise Viterbi evaluation across all $\binom{P}{2}$ pairs (zero cyclic skip bits).
   - $K \ge 3$: forward beam search (default width `4`) using an $O(N)$ lower-bound marginal-gain filter before invoking Viterbi DP, followed by 1-swap local search refinement and early stopping when gain $< \text{min\_gain\_bits}$.
   - Optional `evaluate_mixture`: compares `ThermoMixedCodec` (`.ecmc`) when all selected codecs use Range or Arithmetic coding.
3. **Stage 3 — Cyclic Ordering Optimization ($\pi$ over $S$):** Builds the $K \times K$ segment transition count matrix $T_{u,v}$ and minimizes total cyclic skip bits:
   $$\min_\pi \;\; \pi(k_0) + \sum_{u \ne v} T_{u,v} \cdot \big((\pi(v) - \pi(u) - 1) \bmod K\big)$$
   using exact search over all $(K-1)!$ cycles (Heap's algorithm, fixing slot `0` to the starting codec) for $K \le 8$, and greedy + 2-opt for $K > 8$.
4. **Stage 4 — Exact Refinement & Single-Codec Dominance:** Re-runs Viterbi DP with exact directed skip costs, sweeps `length_golomb_k` $\in \{0, \dots, 16\}$, and compares exact encoded bytes (plus `multi_codec_meta_overhead_bits`, e.g., SFX shebang delta) against the best $K = 1$ codec. The optimizer **never** degrades relative to the best individual codec.

---

## 5. Orthogonal LZ77 Layer

Rather than embedding separate LZ77 matchers inside individual constituent codecs (which forces byte-flushed `MixedFramed` segments and couples match boundaries to codec switches), `InterleavedConfig::lz77` places **LZ77 on an orthogonal front-end layer**:

```text
Input Symbols ──► Cost-Aware Shared LZ77 Sliding Window
                     ├── Match (len, dist) ──► Compact Bit-Packed Control Stream
                     │                         (advances all codecs' Lockstep Markov state)
                     └── Literal Fallthrough ─► Continuous Scheduled-Interleave Coder (C₀..Cₖ₋₁)
```

- **Cross-regime backreferences:** A single shared sliding window matches repeated substrings even when they appear across different regimes.
- **Cost-aware acceptance:** Matches are accepted only when `match_params_bit_len(len, dist) + 6 < sum(oracle_literal_bits)` (with optional lazy matching).
- **Warm `Lockstep` context:** Both encoder and decoder advance all $K$ codecs' Markov states across every copied match span in exact synchronization, so literal probabilities immediately following a match remain sharp.
- **Zero-flush wire format & `.ecic` v2:** Encoded payloads frame `[ctrl_len (varint)] [ctrl_bytes] [interleaved_literal_stream]` with no per-literal flag bits and no segment byte-flushing. Bundles without orthogonal LZ77 serialize as `.ecic` **v1** (100% backward-compatible); bundles with `lz77: Some(...)` serialize as `.ecic` **v2** (`ECIC_VERSION_V2 = 2`).

---

## 6. Single-File & SFX Auto-Addressing with Deduplicated Sidecars

When running `ecdc sfx` or `ecdc encode` with `--codec-dir <dir>` or `--codecs <list>`:

- **If $K = 1$ wins:** Emits a standard self-extracting shebang pointing directly to the winning `.ecdc` file (no sidecar created):
  ```sh
  #!/usr/bin/env -S ecdc decode --skip-shebang --codec /path/to/winner.ecdc
  ```
- **If $K \ge 2$ wins:** Writes (or reuses) a **content-addressed sidecar `.ecic` bundle** in `--sidecar-dir` (default: output directory) and emits:
  ```sh
  #!/usr/bin/env -S ecdc interleave-decode --skip-shebang --codec /path/to/sidecars/ecic-<hash>.ecic
  ```
- **Exact sidecar deduplication:** Sidecar filenames are keyed by a deterministic 128-bit content hash of the serialized `.ecic` bytes. Before writing, `ecdc` checks for an existing file and verifies byte-for-byte equality—so compressing hundreds of files that converge on the same interleaved scheme shares a single `.ecic` sidecar.

---

## 7. Symbol-Level Successor Codec Training (Hard & Soft EM)

Whole-document EM assigns an entire mixed file to one codec, diluting every codec's training distribution. Symbol-level EM retrains each successor codec $C_k^{(t+1)}$ **strictly on the symbols attributed to $C_k^{(t)}$**:

- **Phase 5a — Hard EM (`EmMode::Hard`, default):**
  - **E-step:** Runs Viterbi segmentation (`InterleavedCodec::trace_symbols`, handling orthogonal LZ77 literal mapping automatically) to obtain per-position boolean masks `mask[k][i]`.
  - **M-step (context-policy aligned):**
    - **`Lockstep` (default):** Calls `MarkovTrainer::feed_symbols_masked(doc, &mask[k])`, sliding the $n$-gram context window across the **entire** stream (including other codecs' symbols and matched LZ77 spans) while incrementing emission counts **only** where `mask[k][i]` is `true`. This learns exact cross-boundary transition contexts without polluting emission distributions.
    - **`ResumeOwn`:** Feeds the concatenated subsequence `{doc[i] : mask[k][i]}`.
    - **`ResetPerSegment`:** Feeds each contiguous `true` run as an independent sequence.
- **Phase 5b — Soft EM (`EmMode::Soft { temperature, decay }`):**
  - **E-step:** Computes online Boltzmann/Gibbs fractional responsibilities $r_{i,k} \in [0, 1]$ from exponentially discounted local surprisal energies.
  - **M-step:** Calls `MarkovTrainer::feed_symbols_weighted(doc, &weights[k])` (deterministic fixed-point scale `256` with `Lockstep` context sliding).
- **Validation & Starvation Handling:** Each iteration evaluates held-out validation bytes, retains the best validated checkpoint, prunes starved codecs below `min_symbol_share` (when $K > 2$), and stops when validation improvement falls below `min_improvement_bytes`.

---

## 8. CLI Reference

```bash
# 1. Analyze a codec bank against a file (compact summary + PCA by default)
ecdc bank-analyze --codec-dir library/ article.txt --pca-window 16

#    Export JSON summaries and opt-in per-symbol database (.ecdb / csv / jsonl)
ecdc bank-analyze --codec-dir library/ article.txt \
  --export-stats stats.json \
  --export-pca pca.json \
  --export-db symbols.ecdb --db-format ecdb

# 2. Auto-select optimal single or interleaved (+ orthogonal LZ77) SFX with dedup sidecars
ecdc sfx --codec-dir library/ --sidecar-dir ./sidecars --max-k 4 --lz77 article.txt -o article.sfx
./article.sfx > article.restored

# 3. Build / encode / decode an interleaved bundle with orthogonal LZ77
ecdc interleave-build --codecs prose.ecdc,markup.ecdc --lz77 -o combo.ecic
ecdc interleave-encode --codec combo.ecic article.txt -o article.bin
ecdc interleave-decode --codec combo.ecic article.bin -o article.restored

# 4. Symbol-level EM successor codec training (Hard EM default, or --mode soft)
ecdc interleave-train \
  --codecs seed0.ecdc,seed1.ecdc,seed2.ecdc \
  --train train_mixed.txt \
  --val val_mixed.txt \
  --mode hard --iters 6 --order 2 --max-states 512 --strategy range \
  --out-dir ./successors -o evolved.ecic
```

---

## 9. Rust Library API Examples

### Joint Optimization + Cross-Codec PCA

```rust
use entropy_codec::{
    InterleavedOptimizer, Lz77Config, OptimizedScheme, OptimizerConfig, PcaConfig, PcaPreprocess,
};

let cfg = OptimizerConfig {
    max_k: 4,
    lz77: Some(Lz77Config::default()),
    evaluate_mixture: true,
    pca_config: PcaConfig {
        preprocess: PcaPreprocess::RowCentered,
        window_size: 16,
        max_components: 8,
        compute_scores: false, // summary-only by default
    },
    ..OptimizerConfig::default()
};

let res = InterleavedOptimizer::optimize_bytes(&candidate_codecs, &input, &cfg)?;
println!(
    "Best single: {} B | Chosen: {} B (saved {} B) | PCA eff_dim_95={}",
    res.best_single_bytes,
    res.encoded_bytes,
    res.net_savings_bytes,
    res.pca.effective_dimensions(0.95),
);

match res.scheme {
    OptimizedScheme::Single { codec, .. } => {
        let encoded = codec.encode_bytes(&input)?;
        let decoded = codec.decode_bytes_exact(&encoded, input.len())?;
        assert_eq!(decoded, input);
    }
    OptimizedScheme::Interleaved { codec, .. } => {
        let encoded = codec.encode_bytes(&input)?;
        let decoded = codec.decode_bytes_exact(&encoded, input.len())?;
        assert_eq!(decoded, input);
    }
}
```

### Symbol-Level Masked EM Successor Training

```rust
use entropy_codec::{
    train_successor_codecs_bytes, CodecConfig, EmMode, EmTrainConfig, MarkovConfig,
};

let em_cfg = EmTrainConfig {
    mode: EmMode::Hard, // or EmMode::Soft { temperature: 1.0, decay: 0.96 }
    max_iterations: 6,
    markov_config: MarkovConfig::bytes(2),
    codec_config: CodecConfig::range(),
    ..EmTrainConfig::default()
};

let res = train_successor_codecs_bytes(&seed_codecs, &[&train_doc], &[&val_doc], &em_cfg)?;
println!("Validation: {} B -> {} B", res.initial_val_bytes, res.best_val_bytes);
```

---

## 10. Empirical Benchmark Summary

Measured by `crates/entropy-codec/tests/multi_codec_pipeline.rs` on a 2,400-byte mixed 3-regime document (natural-language prose + MediaWiki infobox markup + Rust source code) using a 5-codec candidate bank (3 domain codecs + 1 duplicate + 1 noise codec):

| Encoding Scheme                             |        Encoded Size | Compression Ratio | Notes                                                              |
| ------------------------------------------- | ------------------: | ----------------: | ------------------------------------------------------------------ |
| Best Single Codec ($K = 1$)                 |             1,997 B |             1.20× | Any single domain codec pays high surprisal on the other 2 regimes |
| Thermodynamic Mixture (`.ecmc`)             |               338 B |             7.10× | Continuous Boltzmann blending, zero switch framing                 |
| **Jointly Optimized Interleaved ($K = 3$)** |           **136 B** |        **17.65×** | Stage 1–4 optimizer picks optimal 3-cycle + `length_golomb_k`      |
| **Interleaved + Orthogonal LZ77**           |            **71 B** |        **33.80×** | Shared sliding window + continuous interleaved literal fallthrough |
| Symbol-Level Hard EM (from polluted seeds)  | 1,269 B → **151 B** |            15.89× | Masked `Lockstep` EM eliminates cross-regime seed dilution         |

- **PCA Diagnostic (`RowCentered`, `window = 16`):** `effective_dim_95 = 2` (exact intrinsic contrast dimensionality $R - 1 = 2$ for 3 regimes), with duplicate codecs clustering identically in loading space.
- **SFX Sidecar Deduplication:** Encoding two distinct mixed-regime documents into the same `--sidecar-dir` produced two independent executable `.sfx` files sharing **1 deduplicated `.ecic` sidecar** (`reused/dedup`), both round-tripping bit-identically.

---

## 11. Archive EM Refinement (`ecar em-refine`), FFI, WASM & Studio UI

### 11.1 Copy-Once In-Place `.ecar` EM Refinement (`ecar em-refine`)

To iteratively refine a large `.ecar` archive of `.sfx` files without rewriting the archive on every EM iteration:

```bash
ecar em-refine enwik9.ecar -o enwik9-refined.ecar \
  --iters 3 --order 3 --max-states 2048 --strategy range --lz77 --interleave --verify
```

1. **Copy once:** Copies `<input.ecar>` to a single working scratch file `<output>.em-work` (cleaned up automatically via RAII guard).
2. **In-place monotonic-shrink overwrite:** Indexes each `.sfx` slot's `(data_offset, current_len, allocated_capacity)` via seek-scan; on each EM iteration, retrains per-cluster successor `.ecdc` codecs + an optional symbol-level Hard EM `.ecic` bundle, and overwrites any slot in-place whenever `new_sfx.len() < current_len` (guaranteed `<= allocated_capacity`).
3. **Final compaction:** Prunes unreferenced codecs/aliases, strips any legacy UI-only `index.json`/`manifest.json` entries, and stream-copies `[data_offset .. data_offset + current_len]` directly into the compacted output `.ecar` with zero slack bytes.

### 11.2 C-ABI FFI, WebAssembly, Wiki Reader & Studio UI

- **C-ABI FFI (`entropy-codec-ffi`):** Exports `ecdc_interleaved_load`, `ecdc_interleaved_free`, `ecdc_interleaved_encode_eos`, and `ecdc_interleaved_decode_eos`, used by `experiments/wikipedia-encoder/rewrite_archive.py` for multi-core native `.ecic` encoding and verification.
- **WebAssembly (`web/ecdc.wasm`):** Auto-detects `ECIC` magic in `ecdc_wasm_load_codec_with_bpe` (transparently decoding `.ecic` v1/v2 articles in `web/wiki/sfx-decoder.js`) and exports `ecdc_wasm_bank_analyze`, `ecdc_wasm_interleave_optimize`, and `ecdc_wasm_em_train`.
- **Studio UI (`web/index.html` — Tab 9: Multi-Codec Lab):** Interactive in-browser workbench for loading/training a candidate bank, inspecting cross-codec PCA variance bars, running the joint optimizer (+ orthogonal LZ77), running Hard/Soft EM successor training, and downloading `.ecic` bundles.
- **Deployment (`deploy.sh`):** Syncs both `*.ecdc` and `*.ecic` files with `application/octet-stream` and supports `./deploy.sh --rebuild-wiki` to rebuild `enwik9.ecar` with the interleaved + orthogonal LZ77 + EM pipeline before deploying.
