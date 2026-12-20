# Archival Optimization (`ecar optimize`)

This document describes the design, mathematics, algorithms, performance engineering, and empirical behavior of the **`.ecar` archival optimization pipeline** implemented in `ecar optimize` (aliases: `opt`, `em-refine`, `refine`) in [ecar_em.rs](file:///home/andrew/code/cognotik-sites/Tools/tools/entropy-codec/crates/entropy-codec-cli/src/bin/ecar_em.rs).

---

## 1. Problem Statement & Global MDL Objective

An `.ecar` archive of self-extracting (`.sfx`) documents contains four storage components:

$$\text{Size}(\mathcal{A}) = \underbrace{H_{\text{ecar}}}_{\text{header + filename codec}} + \underbrace{\sum_{e \in \mathcal{A}} \text{Hdr}(e)}_{\text{entropy-coded names + varints}} + \underbrace{\sum_{c \in \mathcal{C}} |c|}_{\text{embedded } \texttt{.ecdc}/\texttt{.ecic} \text{ models}} + \underbrace{\sum_{f \in \mathcal{F}} |E_{c(f)}(f)|}_{\text{compressed } \texttt{.sfx} \text{ payloads}}$$

where:

- $\mathcal{F}$ is the set of `.sfx` document entries in the archive,
- $\mathcal{C}$ is the set of embedded codecs (`.ecdc` single-model codecs and `.ecic` multi-way interleaved bundles),
- $|c|$ is the serialized byte size of codec $c$ (plus its compact alias wrapper if present), and
- $c(f) \in \mathcal{C}$ is the codec selected for document $f$, producing compressed `.sfx` length $|E_{c(f)}(f)|$.

### Why Per-File Optimization Alone Fails

A naive multi-codec optimizer that simply adds specialized codecs and assigns each file $f$ to $\arg\min_{c \in \mathcal{C}} |E_c(f)|$ can **increase** total archive size:

- A specialized 4,096-state Range + LZ77 Markov codec occupies **~13 MB** on disk.
- If it wins 2,000 articles by an average of 400 bytes each, payload drops by **0.80 MB**, while total archive size **grows by +12.20 MB**.

Therefore, archival optimization is a **Global Minimum Description Length (MDL)** problem: we jointly optimize both the **codec bank $\mathcal{C}$** and the **file-to-codec assignment $c(\cdot)$** to minimize total on-disk archive size:

$$\min_{\mathcal{C},\; c:\mathcal{F}\to\mathcal{C}} \left( \sum_{c \in \mathcal{C}} |c| + \sum_{f \in \mathcal{F}} |E_{c(f)}(f)| \right)$$

---

## 2. End-to-End Pipeline Architecture

`ecar optimize` uses a **copy-once, in-place monotonic-shrink + Global MDL compaction** architecture. Large archives (hundreds of MB to multi-GB) are copied only once to a working scratch file, refined across multiple EM generations without rewriting the full archive per iteration, pruned via exact backward-elimination MDL, and stream-compacted atomically into the final output.

```mermaid
flowchart TD
    A["Input .ecar Archive"] --> B["Stage 0: Copy-Once Scratch & Seek-Scan\nIndex (offset, len, capacity) + Initial Bank Table"]
    B --> C{"--prune-only?"}
    C -- Yes --> H
    C -- No --> D["Stage 1: Equal-Scale Outlier Seeding\nLightweight scorer -> 1 typical + N worst-compressed seeds"]
    D --> E["Stage 2: Expanding-Sample EM (Gen 1..G)\n2k -> 50k articles | Fast surprisal E-step | PCA dedup"]
    E --> F["Stage 3 & 4: Mature Parallel Compilation & PCA Discovery\nMDL-adaptive order-6 64K-LZ77 clusters + full-corpus + .ecic"]
    F --> G["Stage 5: Full-Archive Apply\nTop-2 surprisal pre-screen -> in-place monotonic-shrink overwrite"]
    G --> H["Stage 6: Global MDL Backward-Elimination Pruning\nPrune any codec where ModelBytes > MigrationPayloadDelta"]
    H --> I["Stage 7: Zero-Slack Compaction & Atomic Replace\nRetrain filename codec, strip legacy JSON, stream-copy -> Output .ecar"]
```

---

## 3. Detailed Stage-by-Stage Breakdown

### Stage 0: Copy-Once Scratch File & Fast Seek-Scan (`[init]` / `[scan]`)

1. **Working scratch copy:** Copies `<input.ecar>` once to `<output>.em-work` guarded by an RAII `TempFileGuard` that removes the scratch file automatically on normal exit or error.
2. **Seek-scan indexing:** Parses the `.ecar` header and embedded filename codec, then scans all record headers sequentially.
   - For `codecs/*.{ecdc,ecic}` entries: loads the codec into memory (`CodecSlot::Single` or `CodecSlot::Interleaved`).
   - For compact executable alias wrappers (`0`, `1`, `2`, ...): parses `--codec <path>` to populate bidirectional `alias_to_codec` and `codec_to_alias` maps.
   - For `.sfx` entries: probes **only the first 256 bytes** to parse the `#!` shebang header and records `(data_offset, current_len, allocated_capacity, codec_id)` without buffering payloads in RAM.
   - For non-`.sfx` passthrough entries (e.g., `redirects.json`): records `(data_offset, data_len, executable)`.
3. **Unique run-prefix allocation:** Allocates a unique codec ID prefix `opt-r{run}-...` that does not collide with any existing codec ID in the archive, ensuring `ecar optimize` can be safely run multiple times on the same archive without clobbering existing codecs.
4. **Initial Codec Bank Analysis Table:** Prints per-codec model MB, file count, share %, payload MB, average bytes/file, and utilization flags (`[MODEL > PAYLOAD]`, `[LOW UTIL]`).

---

### Stage 1: Equal-Scale Worst-Compressed Outlier Seeding (`[seed]`)

To discover latent domain structure in a heterogeneous corpus (e.g., Wikipedia articles spanning prose biographies, city tables, episode lists, military history, programming languages, and stub redirects), `ecar optimize` seeds $1 + N$ clusters (default $N = 10$ via `--num-seeds`):

1. **Random seed pool:** Draws `--seed-pool` (default `2000`) articles using a deterministic zero-dependency `xorshift64*` PRNG (`Rng64`) and Floyd's $O(k)$ sorted reservoir sampling, then decodes them in sequential file-offset order.
2. **Lightweight outlier scorer:** Trains a fast temporary scorer (`order <= 4`, `512` states, `1 MB` cap, no LZ77) **strictly for ranking**—it is _not_ entered into Gen-1 competition.
3. **Equal-scale `general` seed (Seed 0):** Ranks pool articles by bits-per-byte under the scorer and selects a balanced ~64 KiB slice of typical (middle-tertile) articles to train the initial `general` seed at `--order` (default `6`) and `512` states.
4. **Sequential worst-compressed outlier selection (Seeds $1 \dots N$):** Iteratively selects the remaining article $f$ maximizing the **compression-deficit score**:

$$\text{score}(f) = B(f) \cdot \frac{B(f)}{8 \cdot |f|}$$

where $B(f)$ is the article's current best surprisal in bits and $|f|$ is its raw byte length. This prioritizes articles that are both **large** (high total byte impact) and **poorly compressed** (high bits-per-byte).

- For each picked outlier, trains a lightweight `order = 6`, `512`-state seed model on that single article.
- Immediately re-scores the entire pool in parallel and updates $B(f) \leftarrow \min(B(f), B_{\text{seed}}(f))$ so the next outlier seed is forced to target a **genuinely different** poorly-compressed regime rather than picking duplicates from the same topic.

> **Why Equal-Scale Seeding Matters (Solving Cold-Start Starvation):**  
> If a 1-article (~60 KB) outlier seed competes directly in Gen 1 against an 8 MB `general` model (or a pre-existing 4,096-state archive codec), finite-sample $n$-gram sparsity imposes a ~0.5–1.0 bpb penalty on the 1-article seed—causing the general model to win >99% of articles and starve 9–10 of the 10 seeds before they can ever gather domain neighbors. Starting all $1 + N$ seeds at the **same ~60 KB data scale** eliminates this asymmetry.

---

### Stage 2: Surprisal-Clustered Expanding-Sample EM with Cross-Codec PCA (`[gen 1..G]`)

Over $G$ generations (`--generations`, default `8`), the random sample size expands geometrically from $N_{\text{start}}$ (`--sample-start`, default `2000`) to $N_{\text{end}}$ (`--sample-end`, default `50000`):

$$N_g = \operatorname{round}\!\left(N_{\text{start}} \cdot \left(\frac{N_{\text{end}}}{N_{\text{start}}}\right)^{\frac{g-1}{G-1}}\right)$$

With defaults (`2000 -> 50000` over 8 generations), the sample schedule is:
`2,000 → 3,168 → 5,017 → 7,946 → 12,585 → 19,932 → 31,569 → 50,000`.

Each generation executes four steps:

1. **Fast Surprisal E-Step (Parallel, No LZ77):**
   - Evaluates every sampled article against every active EM cluster model using `MarkovModel::symbol_surprisal` (`fast_surprisal_bits`) — roughly **10× faster** than full LZ77 encoding.
   - **Gen 1 (Mean-Centered Warm-Start):** Computes the full bits-per-byte matrix $b_{d,k}$ and assigns each document $d$ to:
     $$k^*(d) = \arg\min_{k} \left(b_{d,k} - \mu_k\right), \quad \mu_k = \frac{1}{|D|} \sum_{d \in D} b_{d,k}$$
     Mean-centering guarantees every equal-scale seed captures its genuine nearest-neighbor domain cluster (~50–400 articles) in Gen 1.
   - **Gen 2..G (Exact Likelihood Assignment):** Once every cluster holds hundreds of domain articles (balanced training volume), switches to exact minimum raw surprisal:
     $$k^*(d) = \arg\min_{k} B_k(d)$$
2. **Dynamic Starvation Pruning:** Drops any non-general cluster whose assigned count falls below $\min(\texttt{min\_cluster\_files},\; \max(5, N_g / 100))$.
3. **Fast-Budget Parallel M-Step:** Retrains each surviving cluster in parallel across `--workers` threads at full `--order` (default `6`) using a fast EM clustering budget (`em_states = min(max_states, 1024)`, `em_train_cap = min(max_train_bytes, 1.5 MB)`). Decoupling the EM routing budget from the final compilation budget cuts EM wall time by ~10× while producing virtually identical cluster boundaries.
4. **Cross-Codec PCA Redundancy Check:** Evaluates a 64 KiB cross-section of the sample through `CostTable::from_bytes` and `run_pca` (`PcaPreprocess::RowCentered`, `window_size = 16`, cyclic Jacobi eigensolver):
   - Logs effective dimensionality `PCA dim95` (number of principal components explaining 95% of cross-codec variance) alongside `PC1%` and `PC2%`.
   - From Gen 2 onward, computes cosine similarity between every pair of cluster loading vectors $(\mathbf{l}_a, \mathbf{l}_b)$ and deduplicates redundant clusters with $\cos(\mathbf{l}_a, \mathbf{l}_b) > 0.985$.

---

### Stage 3: MDL-Adaptive Mature Compilation (`[compile]`)

After Gen $G$ converges on the final 50,000-article sample, `ecar optimize` compiles the final candidate bank **once in parallel** at full `--order` (default `6`), full `--max-train-bytes` (default `8 MiB`), and full **high-ratio LZ77** (`64 KiB` sliding window, `512`-byte max match, `3`-byte min match, lazy matching, `hash_chain_limit = 64`):

1. **MDL-Adaptive State Budgets for Domain Clusters:** Rather than giving every small specialist a 13 MB 4,096-state table that cannot clear Global MDL, state budgets scale with each cluster's empirical share $p_k = |D_k| / |D|$:
   - $p_k \ge 25\%$: full `max_states` (default `4096`, ~13 MB)
   - $10\% \le p_k < 25\%$: `max(max_states / 2, 512)` (default `2048`, ~5–6 MB)
   - $p_k < 10\%$: `max(max_states / 4, 512)` (default `1024`, ~2.6–3.1 MB)
2. **Full-Corpus Higher-Order Replacement Codec (`opt-r{N}-o6-corpus`):** Also compiles one full-capacity (`max_states = 4096`) `order = 6` codec trained across the entire final sample. If the input archive previously used a lower-order codec (e.g., `order = 3`), this codec can cleanly replace it at **zero net model overhead** once Global MDL prunes the legacy codec.

---

### Stage 4: PCA-Guided Multi-Way Interleaved Discovery (`[pca-discover]`)

When `--interleave` is enabled (default) and at least 2 continuous EM cluster models survive, `ecar optimize` invokes `InterleavedOptimizer::optimize_bytes` over the non-LZ77 continuous cluster bank on a 128 KiB mixed-regime sample:

- Uses `PcaPreprocess::RowCentered` to pre-filter orthogonal codecs,
- Searches up to `--max-k` (default `4`) cyclic codecs, optimal $(K-1)!$ cyclic orderings, and optimal Golomb-$k$ run-length coding,
- Wraps the winning bundle in **orthogonal 64 KiB LZ77** (`InterleaveContextPolicy::Lockstep`, `.ecic` v2 format) where backreferences span regime boundaries in a shared sliding window while all $K$ Markov contexts advance in lockstep.

---

### Stage 5: Fast Pre-Screened Full-Archive Apply (`[apply]`)

Iterates over every `.sfx` entry in the archive in sequential file-offset batches of `1024` entries, processed in parallel across `--workers` threads:

1. **Top-2 Surprisal Pre-Screening:** Scores each decoded article against all newly compiled cluster codecs using `fast_surprisal_bits` and selects only the **top-2** lowest-surprisal candidates for full LZ77 Range/Huffman encoding.
2. **Small-File `.ecic` Fast-Path:** Evaluates PCA multi-way `.ecic` bundles only on articles with `plain.len() >= 2048` bytes (where regime-switching overhead can pay off), avoiding wasted 4-way interleaved LZ77 encodes on short stubs and redirects.
3. **Optional Lossless Verification (`--verify`):** Immediately decodes every winning candidate payload and asserts byte-for-byte equality with `plain`.
4. **Monotonic-Shrink In-Place Overwrite:** Whenever `new_sfx.len() < slot.current_len` (which is mathematically guaranteed $\le \texttt{slot.allocated\_capacity}$), seeks directly to `slot.data_offset` in the working scratch file and overwrites the slot in-place—zero archive shifting or temporary copies.

---

### Stage 6: Global MDL Backward-Elimination Pruning (`[mdl-prune]`)

Unless `--no-mdl-gate` is passed, `ecar optimize` runs **exact Global MDL backward-elimination** across **all** active codecs (both newly discovered and pre-existing):

1. Print the **Pre-Pruning Codec Bank Analysis Table**.
2. While at least 2 active codecs remain and untested candidates exist:
   - Pick the untested active codec $c$ with the **smallest total owned payload bytes** (most likely to be underutilized).
   - Identify all `.sfx` files currently owned by $c$.
   - Re-encode those owned files in parallel against the top-6 largest remaining active codecs $\mathcal{C} \setminus \{c\}$, recording each file's best replacement codec and exact byte delta $\Delta_f = |E_{\text{alt}}(f)| - |E_c(f)|$.
   - Compute the **exact net archive savings** of deleting $c$:
     $$\text{NetSavings}(c) = |c| - \sum_{f : c(f) = c} \Delta_f$$
   - **If $\text{NetSavings}(c) > 0$:** **PRUNE** $c$. Migrate all owned files to their best surviving codec (writing in-place if `new_len <= allocated_capacity`, or buffering in `slot.migrated_bytes` for compaction if a migrated file grew slightly beyond its original slot), remove $c$ from the active set, and log `PRUNED`.
   - **If $\text{NetSavings}(c) \le 0$:** **KEEP** $c$ (marking it tested) and log `KEPT (worth X.XX MB net)`.
3. Print the **Final Codec Bank Analysis Table (Post-Pruning)**.

Because every surviving codec is proven to satisfy $\sum_{f : c(f)=c} \Delta_f \ge |c|$, Global MDL guarantees that the resulting archive is strictly smaller than any subset obtained by dropping an individual codec—and automatically retires obsolete codecs from earlier runs.

---

### Stage 7: Zero-Slack Compaction, Legacy JSON Stripping & Atomic Replace (`[compact]`)

1. **Retrain filename codec:** Collects the exact list of surviving entry names (`codecs/*`, surviving alias wrappers, `.sfx` entries, and passthrough files) and trains a fresh `order = 2`, `256`-state Range filename codec for the `.ecar` header.
2. **Stream-compact with zero slack:**
   - Writes surviving `codecs/*.{ecdc,ecic}` and compact alias wrappers (`0`, `1`, ...).
   - Stream-copies every `.sfx` slot's exact `[data_offset .. data_offset + current_len]` bytes (or `migrated_bytes` if spilled during MDL migration), reclaiming all slack bytes left behind by monotonic-shrink overwrites.
   - **Strips legacy UI-only JSON manifests (`index.json`, `manifest.json`)** from passthrough entries—`.ecar` readers (both CLI and the browser's 4 MiB paged `EcarBlobSource`) index directly from the entropy-coded record headers.
3. **Atomic replacement:** When `-o` is omitted, writes to `<input>.ecar.opt-tmp` and atomically `fs::rename`s over `<input.ecar>` only after flushing succeeds.

---

## 4. Performance Engineering Highlights

| Optimization                                              | Location                                                                                                                    | Impact                                                                                                                                                                        |
| --------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Zero-allocation `MarkovTrainer::record_symbol`**        | [model.rs](file:///home/andrew/code/cognotik-sites/Tools/tools/entropy-codec/crates/entropy-codec/src/model.rs#L148-L276)   | Uses `BTreeMap::get_mut(ctx: &[u32])` before allocating `ctx.to_vec()`, eliminating ~50M+ heap allocations per 8 MB `order=6` train (`[seed]` dropped from **35.0s → 4.1s**). |
| **Fast surprisal E-step (no LZ77)**                       | [ecar_em.rs](file:///home/andrew/code/cognotik-sites/Tools/tools/entropy-codec/crates/entropy-codec-cli/src/bin/ecar_em.rs) | Evaluates 11 clusters across 50,000 articles in ~32s instead of ~5+ minutes.                                                                                                  |
| **Decoupled EM vs. Compile budgets**                      | [ecar_em.rs](file:///home/andrew/code/cognotik-sites/Tools/tools/entropy-codec/crates/entropy-codec-cli/src/bin/ecar_em.rs) | `1024` states / `1.5 MB` during Gen 1–8; full `4096` states / `8 MB` / 64K LZ77 compiled once in parallel across 16 cores (**47.6s** for 12 codecs).                          |
| **Top-2 surprisal pre-screen + `>= 2 KB` `.ecic` filter** | [ecar_em.rs](file:///home/andrew/code/cognotik-sites/Tools/tools/entropy-codec/crates/entropy-codec-cli/src/bin/ecar_em.rs) | Avoids running 13 full LZ77 encodes per article across 157k entries.                                                                                                          |
| **4 MiB buffered browser paging**                         | [tar-reader.js](file:///home/andrew/code/cognotik-sites/Tools/tools/entropy-codec/web/wiki/tar-reader.js#L415-L510)         | Replaces 157,500 per-record `File.slice()` IPC calls with ~73 sequential 4 MiB page reads, removing the need for a 17 MB `index.json`.                                        |

---

## 5. Empirical Case Study: `enwik9.ecar` (157,499 Wikipedia Articles)

Measured on a 16-core Linux workstation against the full `enwik9` Wikipedia `.ecar` archive (`157,499` `.sfx` articles, verified lossless with `--verify`):

### Archive Size Progression

| Stage / State                                     | Total Archive Size |   SFX Payload |               Surviving Codecs | Notes                                                                                          |
| ------------------------------------------------- | -----------------: | ------------: | -----------------------------: | ---------------------------------------------------------------------------------------------- |
| Unpruned multi-codec bank (before MDL)            |      **425.28 MB** |     265.73 MB |                             19 | Bloated by 18 underutilized models                                                             |
| After `ecar optimize --prune-only`                |      **303.29 MB** |     265.95 MB |             1 (`o3`, 13.59 MB) | **−121.98 MB** in 13s via Global MDL                                                           |
| After `ecar optimize --verify` (order-6 EM + MDL) |      **289.84 MB** | **247.30 MB** | 2 (`o6-corpus` + `o6-general`) | **−13.45 MB net** (−18.65 MB payload across 136,147 articles; old `o3` auto-pruned)            |
| + Legacy `index.json` / `manifest.json` stripping |      **272.77 MB** | **247.30 MB** | 2 (`o6-corpus` + `o6-general`) | **−17.06 MB** additional savings (`272,773,775 B`; total **−30.51 MB** vs. 303.29 MB baseline) |

### Surviving Global MDL Codec Bank (`enwik9.ecar`)

```text
=== Final Codec Bank Analysis (Post-Pruning) (2 active codecs | models=18.78 MB + payload=247.30 MB = 266.09 MB) ===
  Codec                      ModelMB    Files  Share%  PayloadMB     AvgB
  opt-r1-o6-corpus.ecdc        13.53   121017  76.84%     229.07     1892  (worth +72.28 MB net)
  opt-r1-o6-general.ecdc        5.26    36482  23.16%      18.24      499  (worth +11.17 MB net)
```

- **`opt-r1-o6-corpus.ecdc`** (4,096 states, order 6, 64 KiB LZ77): Captures the 121,017 full-length encyclopedic articles (avg 1,892 B compressed).
- **`opt-r1-o6-general.ecdc`** (2,048 states, order 6, 64 KiB LZ77): Captures the 36,482 short/stub/structured Wikipedia entries (avg 499 B compressed); dropping it would inflate payload by **+16.43 MB** to save only **5.26 MB** of model storage.
- **Old `archive-markov-o2-range-lz77-o3.ecdc`** (13.59 MB): Migrating its remaining 25,035 files cost only **+0.32 MB** of payload, saving **+13.27 MB net** when pruned.

---

## 6. CLI Reference & Recipes

### `ecar optimize` Options

| Flag                                     | Default                        | Description                                                                                                                                                     |
| ---------------------------------------- | ------------------------------ | --------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `-o, --output <path>`                    | _(in-place)_                   | Output `.ecar` path; omit to atomically replace input                                                                                                           |
| `--num-seeds <N>`                        | `10`                           | Outlier cluster codecs seeded from worst-compressed files                                                                                                       |
| `--seed-pool <N>`                        | `2000`                         | Random pool size scanned during outlier seeding                                                                                                                 |
| `--seed-library <path\|url>`             | _(none)_                       | Codec library `manifest.json`, `catalog.json`, directory, or `http(s)://` URL for read-only initialization oracles                                              |
| `--library-cache <dir>`                  | `$XDG_CACHE_HOME/ecar/library` | Local cache directory when `--seed-library` is an `http(s)://` URL                                                                                              |
| `--max-library-seeds <N>`                | `--num-seeds`                  | Cap on library-oracle-derived seeds (remaining slots are filled by residual archive outliers)                                                                   |
| `--generations, --iters <G>`             | `8`                            | Expanding-sample EM generations                                                                                                                                 |
| `--sample-start <N>`                     | `2000`                         | Sample size in generation 1                                                                                                                                     |
| `--sample-end <N>`                       | `50000`                        | Sample size in final generation $G$                                                                                                                             |
| `--order <k>`                            | `6`                            | Markov context length for seed and compiled codecs                                                                                                              |
| `--max-states <n>`                       | `4096`                         | Max Markov states for full-capacity compiled codecs                                                                                                             |
| `--max-k <K>`                            | `4`                            | Max cyclic codecs $K$ for PCA-guided `.ecic` discovery                                                                                                          |
| `--strategy <name>`                      | `range`                        | Force entropy coder: `range`, `huffman`, `fuzzy-huffman`, `arith`, `garsia-wachs` (`gw`), `gilbert-moore` (`gm`)                                                |
| `--lz77`, `--force-lz77` / `--no-lz77`   | auto (`--lz77` for new)        | Force LZ77 enabled or disabled across all codecs (retrains non-matching existing codecs)                                                                        |
| `--interleave` / `--no-interleave`       | `--interleave`                 | Enable/disable PCA-guided multi-way `.ecic` bundle                                                                                                              |
| `--sortable`, `--sort-preserving`        | `false`                        | Require strict lexicographical sort invariance (disables LZ77, interleaving, and `words`; retrains non-sortable codecs)                                         |
| `--boundary <any\|bit\|byte>`            | `any`                          | Restrict boundary fidelity (`--bit-boundary` / `--prefix-free` for integer-bit prefix codes; `--byte-boundary` / `--byte-aligned` for byte-renormalizing Range) |
| `--profile <fast\|balanced\|ratio>`      | _(none)_                       | Speed vs. compression ratio profile (`--fast` / `--max-ratio` shorthands)                                                                                       |
| `--ban <family[,...]>`                   | _(none)_                       | Ban strategy families: `mlp`, `neural`, `arith`, `range`, `prefix`, `interleave` (`--no-mlp` / `--no-neural` shorthand)                                         |
| `--input-coder <name>`                   | `auto`                         | Force input coder: `bytes`, `utf8`, `llm-bpe` (`llm-byte-pairs`), `words` (`--bytes`, `--utf8`, `--llm-bpe`, `--words` shorthands)                              |
| `--bpe <merges.txt>` / `--bpe-vocab <N>` | _(trained, 512)_               | Pre-trained BPE merges or target vocabulary size for `--llm-bpe` (embedded as `codecs/<id>.bpe.txt`)                                                            |
| `--word-vocab <N>`                       | `2048`                         | Target dictionary size when training `--words` codecs                                                                                                           |
| `--max-train-bytes <N>`                  | `8388608`                      | Max plaintext training bytes per cluster during final compile                                                                                                   |
| `--min-cluster-files <N>`                | `25`                           | Minimum winning files to retain a grown cluster                                                                                                                 |
| `--workers, -j <N>`                      | `min(CPUs, 16)`                | Parallel worker thread count                                                                                                                                    |
| `--seed <U64>`                           | `42`                           | Deterministic PRNG seed                                                                                                                                         |
| `--verify`                               | `false`                        | Verify exact lossless round-trip on every overwrite/migration                                                                                                   |
| `--prune-only`                           | `false`                        | Skip EM seeding/training; still retrains non-compliant codecs under active restrictions, then runs Global MDL pruning                                           |
| `--no-mdl-gate`                          | `false`                        | Keep all codecs even if `model_bytes > payload_savings`                                                                                                         |
| `-q, --quiet`                            | `false`                        | Suppress progress output                                                                                                                                        |

### Codec-Library Initialization Oracles (`--seed-library` & `library/manifest.json`)

To accelerate domain discovery on heterogeneous archives without sacrificing `.ecar` self-containment, `ecar optimize` accepts `--seed-library <path|url>` (alias `--oracle-manifest`):

- **Deployable oracle manifest (`library/manifest.json`):** Generated automatically alongside `library/catalog.json` by `library/build-library.sh` and synced by `deploy.sh` to `https://<bucket>/library/manifest.json`. Each entry selects one fast, compact Markov oracle per `(domain, encoding)` (~14 byte-level domains: English, French, German, Spanish, HTML, JavaScript, Rust, JSON, CSV, Markdown, DNA, Email, Postal, URLs). `--seed-library` also accepts `catalog.json`, a directory of `.ecdc` files, or a remote `http(s)://` manifest URL (cached locally via `curl`).
- **100% Archive Independence:** External library models are **read-only initialization oracles** — they are **never embedded** into the `.ecar` archive and **never referenced** by `.sfx` headers. During Stage 1 (`[seed]`), the oracles partition the random seed pool by lowest surprisal; for each active domain, `ecar` trains a fresh, archive-native, restriction-compliant equal-scale (~64 KiB) seed strictly on that partition's archive documents, then drops all external oracles before Stage 2 EM begins.
- **Hybrid Residual Outliers:** Any remaining seed slots (`--num-seeds` minus active library seeds, or controlled via `--max-library-seeds`) are filled using standard residual worst-compressed outlier seeding so archive-specific regimes not in the library are still captured.

### Capability Restrictions & Automatic Retraining

When any restriction flag is passed (`--sortable`, `--boundary`, `--profile`/`--fast`, `--ban`, `--lz77`/`--no-lz77`, `--input-coder`/`--llm-bpe`, or `--strategy`), `ecar optimize` audits every active codec in the archive against `CodecRestrictions`:

- **Retrain instead of discard:** Any existing codec that violates the active restrictions is **retrained on its own owned `.sfx` files** using the downgraded compliant strategy, LZ77 policy, and input coder—preserving its learned domain specialization rather than throwing it out.
- **Full migration & zero-OOM spill:** Entries owned by non-compliant codecs are unconditionally migrated to their best compliant replacement; if a downgraded payload grows beyond its original slot capacity, it is appended to the working scratch file before final compaction.
- **Self-contained BPE sidecars:** When `--llm-bpe` is active, each surviving BPE codec embeds its companion `codecs/<id>.bpe.txt` inside the `.ecar` archive and updates `#!` shebangs / alias wrappers with `--bpe` so unpacked `.sfx` entries remain directly executable via `ecdc`.

### Common Recipes

```bash
# 1. Full in-place optimization (order-6 EM + PCA .ecic + Global MDL + legacy JSON strip)
ecar optimize enwik9.ecar

# 2. Non-destructive optimization with lossless verification on every overwritten entry
ecar optimize enwik9.ecar -o enwik9-opt.ecar --verify

# 3. Downgrade/retrain existing codecs to sort-preserving, non-LZ77, LLM-BPE
ecar optimize --sortable --no-lz77 --llm-bpe enwik9.ecar -o enwik9-sortable-bpe.ecar --verify

# 4. Downgrade to fast bit-boundary prefix-free sort-preserving codecs (Garsia-Wachs)
ecar optimize --sortable --bit-boundary --prune-only enwik9.ecar -o enwik9-gw.ecar --verify

# 5. Ban slow neural/MLP codecs and target fast LUT decoding
ecar optimize --ban mlp --fast enwik9.ecar -o enwik9-fast.ecar --verify

# 6. Fast Global MDL pruning & legacy JSON stripping only (~4–15s on 157k entries)
ecar optimize --prune-only enwik9.ecar

# 7. Warm-start EM seeding using local or deployed codec-library initialization oracles
ecar optimize --seed-library ./library/manifest.json enwik9.ecar --verify
```
