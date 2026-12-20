# Line-Tree: Recursive Entropy-Codec Clustering for JSONL & Line-Oriented Data

> **Status:** Design Specification (Ready for Implementation)  
> **Target Workspace:** `entropy-codec` (`#![no_std]` zero-dependency Rust core + `ecdc` CLI + zero-build ES-module Web Viewer in `web/line-tree/`)  
> **Builds on:** `MarkovTrainer` / `CompiledCodec` (`.ecdc`), `SmoothingStrategy::{WittenBell, EscapeBackoff}`, `CompiledCodec::symbol_surprisal`, and the `web/wiki/` zero-copy `File.slice()` architecture.

---

## 1. Overview & Goals

Large line-oriented datasets—JSONL event logs, LLM fine-tuning corpora, telemetry dumps, CSV/TSV exports, and raw system logs—typically mix many distinct latent schemas, templates, and statistical regimes in a single file. Flat clustering forces an upfront choice of $K$ and hides hierarchical structure (e.g., _HTTP logs → 5xx errors → upstream timeout template_).

**Line-Tree** treats every line as an independent record and recursively partitions the dataset into a tree of homogeneous clusters using `entropy-codec` PPM-style variable-order Markov codecs:

1. **Pre-index once (`.ltidx`):** Build a compact fixed-stride binary line-position index in a single sequential pass so both the Rust clusterer and the browser viewer can access any line in $O(1)$ without loading multi-gigabyte files into RAM.
2. **Fast binary-code seed clustering:** At each node, extract a set of words per line, select the highest-entropy binary word features (discarding ~0% and ~100% frequency words), pack each line into a compact $B$-bit signature, and partition the signatures into $K$ seed clusters (default $K = 2$).
3. **PPM codec training & EM refinement:** Train an `ecdc` variable-order Markov/PPM codec on each seed cluster and iteratively refine cluster assignments and codecs via Expectation-Maximization using exact per-byte surprisal (`symbol_surprisal`).
4. **Principled recursive termination:** Decide whether to accept a split using configurable criteria—supporting strict two-part Minimum Description Length (MDL, incorporating exact `.ecdc` dictionary/model size), data-only bit gain, held-out cross-entropy, and structural/balance guards.
5. **Interactive block-level viewer (`web/line-tree/`):** Emit a tree definition file (`.ltree.json`, with optional binary `.ltmap` for million-line files) containing tree topology, record assignments, and rich statistics, browsable in an interactive web app that reads the source file at the block level via the browser File System Access API (`FileSystemFileHandle` / `File.slice()`), Node.js `fs/promises`, or HTTP `Range` requests.

```mermaid
flowchart LR
    Raw["Source File<br/>(.jsonl / .log / .txt)"] --> IdxBuild["1. Index Builder"]
    IdxBuild --> Ltidx["Line Index<br/>(.ltidx)"]
    Raw --> Cluster["2. Recursive Line-Tree Builder"]
    Ltidx --> Cluster
    subgraph NodeStep["Per-Node Split Pipeline"]
        direction TB
        W["Word-Set Extraction<br/>&amp; H_b(p) Feature Selection"] --> B["B-Bit Signature<br/>Hamming k-Modes (K seeds)"]
        B --> PPM["Train K ecdc PPM Codecs<br/>(MarkovTrainer + Range)"]
        PPM --> EM["EM Refinement<br/>(symbol_surprisal E-step / Retrain M-step)"]
        EM --> Term["Termination &amp; MDL Check<br/>(with or without model size)"]
    end
    Cluster --> NodeStep
    NodeStep --> TreeOut["Tree Definition (.ltree.json)<br/>+ Optional .ltmap &amp; .ecdc models"]
    Raw --> Viewer["3. Interactive Viewer<br/>(web/line-tree/)"]
    Ltidx --> Viewer
    TreeOut --> Viewer
```

---

## 2. Data Model & Record Semantics

- **Independent records:** Every line $i \in \{0, \dots, N-1\}$ is treated as an independent byte sequence $s_i$. Markov context resets to root state `0` at the start of every line; line order in the source file has no effect on clustering or model training.
- **Line delimiters:** Lines are delimited by `\n` (`0x0A`). When slicing a line for word extraction or PPM modeling, a single trailing `\n` (and preceding `\r` if present) is stripped so mixed CRLF/LF files do not create artificial clusters. The `.ltidx` offset table preserves exact raw byte boundaries so the viewer can reconstruct the exact original bytes.
- **Byte-level safety:** All indexing, word extraction (default ASCII mode), and PPM modeling (`AlphabetKind::Bytes`) operate on raw `&[u8]`. Non-UTF-8 bytes never cause failures; the JS viewer decodes display text with `TextDecoder('utf-8', { fatal: false })`.
- **Long-line cap:** To bound memory and CPU on adversarial datasets (e.g., a single 20 MB minified JSON line), training and word extraction optionally cap each line at `max_line_bytes` (default `65536` bytes). `.ltidx` always indexes the true full byte length, and the viewer displays a truncated preview with an on-demand "Load full line" action.
- **Determinism:** All subsampling and clustering use a seeded zero-dependency `xorshift64*` PRNG (`Rng64`, matching `ecar_em.rs`). All tie-breaks (feature entropy, cluster distance, codec surprisal) are deterministic.

---

## 3. Line-Position Index Format (`.ltidx`)

Prebuilding `.ltidx` decouples line scanning from clustering and enables $O(1)$ random access to any line in multi-gigabyte files from both Rust and JavaScript.

### 3.1 Binary Layout

All multi-byte integers are **little-endian**.

| Offset |     Size | Type         | Field                | Description                                                                                      |
| -----: | -------: | ------------ | -------------------- | ------------------------------------------------------------------------------------------------ |
|    `0` |        4 | `[u8; 4]`    | `magic`              | ASCII `b"LTIX"`                                                                                  |
|    `4` |        2 | `u16`        | `version`            | Format version (`1`)                                                                             |
|    `6` |        2 | `u16`        | `flags`              | Bit 0: `0` = `u64` offsets, `1` = `u32` offsets (files $< 4$ GiB); Bit 1: `1` if `\r\n` observed |
|    `8` |        8 | `u64`        | `line_count`         | Total number of lines $N$                                                                        |
|   `16` |        8 | `u64`        | `source_file_size`   | Exact byte length of the indexed source file                                                     |
|   `24` |        8 | `u64`        | `source_fingerprint` | 64-bit FNV-1a hash of `source_file_size` + first 64 KiB + last 64 KiB of source file             |
|   `32` |        1 | `u8`         | `delimiter`          | Line delimiter byte (default `0x0A`)                                                             |
|   `33` |       27 | `[u8; 27]`   | `reserved`           | Zero-filled                                                                                      |
|   `60` |        4 | `u32`        | `header_crc32`       | IEEE 802.3 CRC-32 over bytes `0..60`                                                             |
|   `64` | $8(N+1)$ | `[u64; N+1]` | `offsets`            | Byte start offset of line $0, 1, \dots, N-1$, plus sentinel `offsets[N] = source_file_size`      |

_(When `flags & 1 != 0`, `offsets` is `[u32; N+1]`, halving index size to $4(N+1)$ bytes for files under 4 GiB.)_

### 3.2 Random-Access Properties

- **Single-line lookup:** Line $i$ occupies raw byte range `[offsets[i], offsets[i + 1])`. Fetching both bounds requires a single contiguous **16-byte** (or 8-byte for `u32`) read at byte offset `64 + i * stride` in `.ltidx`.
- **Staleness validation:** Before opening a source file alongside `.ltidx` and `.ltree.json`, both CLI and viewer verify `file.size === source_file_size` and recompute `source_fingerprint` (requiring only two 64 KiB reads).
- **Construction speed:** Built in one sequential pass with a 1 MiB buffered reader scanning for `0x0A` (using SWAR 8-byte-at-a-time zero-byte detection in pure zero-dep Rust), saturating disk bandwidth (~2–4 GB/s).

---

## 4. Seed Clustering Pipeline

At each node with record set $S$ ($|S| = N$), seed clustering partitions $S$ into $K$ initial clusters (default $K = 2$, configurable $K \ge 2$) in milliseconds, before any PPM codec is trained.

### 4.1 Sampling for Large Nodes

If $N > N_{\text{seed\_sample}}$ (default `50_000`), draw a deterministic uniform sample $S_{\text{sub}} \subset S$ of size $N_{\text{seed\_sample}}$ for vocabulary entropy estimation and $k$-modes clustering. Once the $K$ seed PPM codecs are trained on the partitioned sample, EM refinement assigns records across the working/full set.

### 4.2 Word Extraction (`WordExtractor`)

Each line $s_i$ is transformed into a **set** of distinct tokens $W_i \subseteq V$ (presence/absence only; within-line frequencies are ignored).

> **Note on the draft regex `(?<[!\w])(\w+)`:** The character class `[!\w]` matches literal `'!'` or a word character; the intended pattern is `(?<!\w)(\w+)` (negative lookbehind for `\w`, i.e., maximal contiguous word-character runs, equivalent to `\b\w+\b`). In zero-dependency Rust, scanning maximal runs directly via a linear state machine is both exact and orders of magnitude faster than a backtracking regex engine.

The extractor is pluggable via a `WordExtractor` enum / trait:

| Strategy                       | CLI Value       | Behavior                                                                                                                                                                                                                                              | Best For                                      |
| ------------------------------ | --------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------- |
| **ASCII Word** _(default)_     | `ascii-word`    | Maximal runs of `[A-Za-z0-9_]+` (equivalent to `(?<!\w)(\w+)`). Optional `--lowercase`, `--min-word-len` (default `2`), `--max-word-len` (default `64`), `--drop-numeric` (default `true` to ignore pure numbers/timestamps).                         | General logs, JSONL, prose, code              |
| **Unicode Word**               | `unicode-word`  | Maximal runs where `char::is_alphanumeric() \|\| c == '_'`.                                                                                                                                                                                           | Multilingual text                             |
| **JSONL Structural**           | `jsonl`         | Lightweight zero-dep JSON scanner emitting structural tokens: `k:<key>` for keys, `t:<key>:<type>` for value types, and `v:<key>=<val>` for short scalar strings/booleans/small ints (length $\le 32$). Falls back to `ascii-word` on non-JSON lines. | Heterogeneous JSONL API/event logs            |
| **Delimiter Split**            | `delim:<chars>` | Splits on any byte in `<chars>` (e.g., `,`, `\t`, whitespace).                                                                                                                                                                                        | CSV/TSV, structured records                   |
| **Byte Shingles** _(fallback)_ | `shingle:<n>`   | Overlapping $n$-byte shingles (default $n = 4$). Automatically used as fallback if word extraction yields zero high-entropy features.                                                                                                                 | Binary-ish / fixed-punctuation / numeric data |

To bound memory during vocabulary counting on high-cardinality inputs (e.g., millions of unique UUIDs), words are hashed to 64-bit IDs (`u64`) during the document-frequency pass, with an optional Space-Saving / heavy-hitter cap (`max_vocab_tracked`, default `200_000`) so rare one-off tokens are evicted early.

### 4.3 High-Entropy Word Filtering

For each candidate word $w$ observed in $df(w)$ lines out of $N_{\text{sub}}$ sampled lines, let $p_w = df(w) / N_{\text{sub}}$.

Compute the **binary (Bernoulli) Shannon entropy** of word $w$:
$$H_b(p_w) = -p_w \log_2 p_w - (1 - p_w) \log_2 (1 - p_w) \in [0, 1] \text{ bits}$$

- Words with $p_w \approx 0$ (unique IDs, timestamps, rare typos) have $H_b(p_w) \to 0$ and are discarded.
- Words with $p_w \approx 1$ (ubiquitous boilerplate / universal JSON keys) have $H_b(p_w) \to 0$ and are discarded.
- Words with $p_w \approx 0.5$ achieve the maximum $H_b(0.5) = 1.0$ bit, maximizing split informativeness.

_(Total information across the node is $N\_{\text{sub}} \cdot H_b(p_w)$, completing the one-sided $n \log p(n)$ intuition symmetrically for both $p \to 0$ and $p \to 1$.)_

**Feature selection algorithm (choosing $B$ bits, default $B = 64$, configurable `64 | 128 | 256`):**

1. Filter candidates to $p_w \in [p_{\min}, 1 - p_{\min}]$ (default $p_{\min} = 0.01$, and $df(w) \ge \max(2, \text{min\_leaf\_records} / 4)$) and $H_b(p_w) \ge H_{\min}$ (default `0.15` bits).
2. Sort candidates by $H_b(p_w)$ descending (ties broken lexicographically by word string).
3. **Redundancy suppression (critical for JSONL):** In JSONL, a schema with 20 co-occurring fields produces 20 words with _identical_ presence bitvectors. Filling all $B$ bits with duplicates of one split starves multi-way ($K > 2$) or secondary splits.
   - Maintain a probe bitvector of length $M_{\text{probe}} = \min(N_{\text{sub}}, 1024)$ lines for each selected feature.
   - Greedily accept the next highest-entropy word $w$ only if its normalized Hamming distance $d_H(v_w, v_j) / M_{\text{probe}}$ to every already-selected feature $j$ satisfies $\delta_{\text{dup}} \le d \le 1 - \delta_{\text{dup}}$ (default $\delta_{\text{dup}} = 0.05$, rejecting both near-identical and near-complement duplicates).
   - Stop once $B$ features are selected (or candidates are exhausted, leaving remaining bits `0`).

### 4.4 Binary Signature Construction & Hamming $k$-Modes Clustering

Each record $i \in S_{\text{sub}}$ is encoded into a fixed-width bitvector $b_i \in \{0, 1\}^B$ stored as `[u64; W]` where $W = \lceil B / 64 \rceil$ (`1` word for $B = 64$, `2` for $B = 128$, `4` for $B = 256$):
$$\text{bit}_j(b_i) = \begin{cases} 1 & \text{if } w_j \in W_i \\ 0 & \text{otherwise} \end{cases}$$

**Clustering into $K$ seed partitions:**

1. **Signature deduplication:** Group identical signatures into a weighted multiset $\{(u_m, c_m)\}_{m=0}^{U-1}$ where $c_m$ is the count of lines with bitvector $u_m$. On structured logs and JSONL, $U \ll N_{\text{sub}}$ (typically hundreds to a few thousand unique codes), making clustering nearly instantaneous.
2. **Deterministic $k$-modes++ initialization:**
   - Choose first centroid $c_0$: the unique signature $u_m$ maximizing $c_m \cdot d_H(u_m, \bar{u})$ where $\bar{u}$ is the global majority bitvector (or the highest-count signature if all distances are equal).
   - For $k = 1, \dots, K-1$: compute $D(u_m) = \min_{j < k} d_H(u_m, c_j)$ using hardware `popcnt` (`(a ^ b).count_ones()`), and sample $c_k$ with probability proportional to $c_m \cdot D(u_m)^2$ using `Rng64` (or deterministic argmax when `--deterministic-furthest` is set).
3. **Weighted Lloyd / $k$-modes iterations (up to 20 iterations):**
   - **Assign:** Each unique signature $u_m$ joins $k^* = \arg\min_k d_H(u_m, c_k)$ (ties broken by lowest $k$).
   - **Update:** For each cluster $k$ and each bit position $j \in \{0, \dots, B-1\}$, accumulate `ones[j] = sum(c_m for u_m in cluster k with bit_j == 1)`. Set centroid bit `j = 1` iff `2 * ones[j] > total_count[k]`.
   - Stop when assignments do not change.
4. **Degenerate fallback:** If fewer than 2 non-empty clusters are formed (e.g., all lines have identical word sets), fall back once to `WordExtractor::ByteShingles(4)`. If still degenerate, fall back to **worst-compressed outlier seeding** (train a single parent codec, take the top-surprisal outlier slice as seed cluster 1 and the lowest-surprisal slice as seed cluster 0, mirroring `ecar_em.rs`).

---

## 5. PPM Codec Training & EM Refinement

### 5.1 Mapping to `entropy-codec` PPM Codecs

`entropy-codec` natively implements variable-order PPM-style Markov models via `MarkovTrainer`, `MarkovModel`, and `CompiledCodec`:

```rust
let markov_cfg = MarkovConfig {
    alphabet: AlphabetKind::Bytes,
    order: cfg.ppm_order,                  // default: 3 (tunable 1..=6)
    max_states: cfg.ppm_max_states,        // default: 1024 (tunable 128..=8192)
    min_context_count: cfg.min_ctx_count,  // default: 4
    max_symbols_per_state: 256,
    smoothing: cfg.smoothing,              // default: SmoothingStrategy::WittenBell (or EscapeBackoff)
};
let codec_cfg = CodecConfig::range()
    .with_framing(Framing::EosDelimited)   // models line length via EOS symbol
    .with_cdf_bits(cfg.cdf_bits);          // default: 14
```

- **Why `Framing::EosDelimited` + `CodeStrategy::Range`:**
  - `Range` coding provides fractional-bit surprisal ($-\log_2 P$) without Huffman's 1-bit quantization floor.
  - `EosDelimited` includes the end-of-line `EOS` probability in every line's score, naturally separating short lines from long lines even when byte n-grams overlap.
  - `SmoothingStrategy::WittenBell` (or `EscapeBackoff`) interpolates suffix backoff contexts directly, matching PPM behavior.
  - Exact serialized dictionary size is obtained directly via `codec.to_bytes().len()`.

### 5.2 Fast Surprisal Scoring (E-Step)

We do **not** run full range encoding during EM. Instead, we compute exact fractional coding length in bits using `CompiledCodec::symbol_surprisal`:

```rust
fn line_surprisal_bits(codec: &CompiledCodec, line: &[u8]) -> Result<f64, CodecError> {
    let mut state = 0u32;
    let mut bits = 0.0f64;
    for &b in line {
        let (s_bits, next_state) = codec.symbol_surprisal(state, b as u32)?;
        bits += s_bits;
        state = next_state;
    }
    if codec.framing() == Framing::EosDelimited {
        let eos_sym = codec.alphabet().eos_symbol();
        let (eos_bits, _) = codec.symbol_surprisal(state, eos_sym)?;
        bits += eos_bits;
    }
    Ok(bits)
}
```

- **Complexity:** $O(|s_i|)$ array lookups per codec, zero heap allocations, trivially parallelized across line chunks using `std::thread::scope`.

### 5.3 EM Refinement Algorithm

Starting from the $K$ seed clusters $S_0^{(0)}, \dots, S_{K-1}^{(0)}$:

1. **Initial M-step ($t = 0$):** Train $C_k^{(0)}$ on $S_k^{(0)}$ (in parallel across $k = 0 \dots K-1$). If $|S_k| > N_{\text{train\_cap}}$ (default `20_000` lines per cluster), train on a deterministic uniform subsample of $S_k$.
2. **Iterate $t = 1 \dots T\_{\max}$ (default `max_em_iters = 8`):**
   - **E-step (Assignment):**
     - Compute cluster priors $\pi_k = |S_k^{(t-1)}| / N$.
     - For each line $i$ in the active working set, assign:
       $$z_i^{(t)} = \arg\min_{k} \Big( L(s_i \mid C_k^{(t-1)}) - \alpha_{\text{prior}} \log_2 \pi_k \Big)$$
       where $\alpha_{\text{prior}} = 1.0$ by default (incorporating the exact selector/routing code length; set `--no-prior` for $\alpha_{\text{prior}} = 0.0$).
   - **Starvation pruning:** Drop any cluster $k$ with $|S_k^{(t)}| < \text{min\_leaf\_records}$. If fewer than 2 clusters remain, abort the split and mark the node a leaf.
   - **Convergence check:** Compute reassignment fraction $\Delta_{\text{assign}} = \frac{1}{N} \sum_i \mathbb{I}[z_i^{(t)} \ne z_i^{(t-1)}]$ and total objective $J^{(t)}$.
     - Track the best checkpoint $(z^_, \{C_k^_\}, J^*)$.
     - Stop early if $\Delta_{\text{assign}} < \epsilon_{\text{assign}}$ (default `0.005`) or relative improvement $(J^{(t-1)} - J^{(t)}) / J^{(t-1)} < 10^{-4}$ for 2 consecutive iterations.
   - **M-step (Retrain):** Retrain $C_k^{(t)}$ on $S_k^{(t)}$ (in parallel).
3. **Expanding-sample schedule (for large nodes):** If $N > N_{\text{em\_sample}}$ (default `100_000`), run EM iterations $1 \dots T_{\max}-1$ on a geometrically expanding sample (e.g., `25_000 -> 50_000 -> 100_000`), then run one final full-node E-step over all $N$ lines using the converged codecs $\{C_k^*\}$.
4. **Optional Soft EM (`--em-mode soft --temperature T`):** Computes Boltzmann responsibilities $r_{i,k} \propto \pi_k \exp\big(-L(s_i \mid C_k) / T\big)$ and retrains via `MarkovTrainer::feed_bytes_weighted`, hardening to $\arg\max_k r_{i,k}$ on the final pass.

---

## 6. Recursive Partitioning & Termination Criteria

### 6.1 Tree Expansion Order

Two expansion strategies are supported (`--expansion`):

- **`best-first` _(default)_:** Maintains a max-heap of candidate leaf nodes prioritized by `data_bits` (or `raw_bytes`). When `--max-leaves L` is set, best-first always splits the highest-entropy / largest-volume nodes first, producing a balanced, budget-optimal $L$-leaf tree.
- **`dfs` / `bfs`:** Standard depth-first or breadth-first recursion (useful when streaming diagnostics by depth).

### 6.2 Pre-Split Structural Guards

A node is immediately finalized as a leaf (without running seed clustering or EM) if any of the following hold:

| Guard                | Flag                 | Default | Condition                                            |
| -------------------- | -------------------- | ------- | ---------------------------------------------------- |
| Max depth            | `--max-depth`        | `8`     | `node.depth >= max_depth`                            |
| Max leaves           | `--max-leaves`       | `256`   | `current_leaf_count >= max_leaves`                   |
| Min records to split | `--min-leaf-records` | `64`    | `node.record_count < 2 * min_leaf_records`           |
| Min bytes to split   | `--min-leaf-bytes`   | `8192`  | `node.raw_bytes < 2 * min_leaf_bytes`                |
| Target homogeneity   | `--min-parent-bpb`   | `0.25`  | `node.bpb <= min_parent_bpb` (already near-constant) |

### 6.3 Post-Split Acceptance Criteria

After EM converges to $K' \ge 2$ candidate child clusters $\{S_k, C_k\}_{k=1}^{K'}$, let:

- $D_{\text{parent}} = \sum_{i \in S} L(s_i \mid C_0)$ (parent codec data bits)
- $D_{\text{children}} = \sum_{k=1}^{K'} \sum_{i \in S_k} L(s_i \mid C_k)$ (child codecs data bits)
- $R_{\text{routing}} = \sum_{k=1}^{K'} |S_k| \cdot \big(-\log_2 \frac{|S_k|}{N}\big)$ (routing entropy bits to assign each record to its child)
- $M_{\text{parent}} = 8 \cdot |\text{to\_bytes}(C_0)|$ and $M_{\text{children}} = \sum_{k=1}^{K'} 8 \cdot |\text{to\_bytes}(C_k)|$ (exact serialized `.ecdc` model/dictionary bits)

The caller selects one `SplitCriterion` (`--criterion`):

1. **`mdl` _(default — includes dictionary size)_:**
   $$\Delta_{\text{MDL}} = \big(D_{\text{parent}} + \lambda_M M_{\text{parent}}\big) - \big(D_{\text{children}} + R_{\text{routing}} + \lambda_M M_{\text{children}}\big)$$
   Accept iff $\Delta_{\text{MDL}} > \tau_{\text{bits}}$ (default `0.0`) AND relative data gain $(D_{\text{parent}} - D_{\text{children}}) / D_{\text{parent}} \ge \tau_{\text{rel}}$ (default `0.02`).
   - $\lambda_M$ (`--model-weight`, default `1.0`) scales the dictionary-size penalty: `1.0` = strict two-part MDL, `0.25` = softer penalty for finer exploratory trees, `0.0` = ignores dictionary size.

2. **`data-bits` _(excludes dictionary size)_:**
   $$\Delta_D = D_{\text{parent}} - \big(D_{\text{children}} + \alpha_{\text{route}} R_{\text{routing}}\big)$$
   Accept iff $\Delta_D \ge \tau_{\text{bits}}$ (default `4096.0`), $\Delta_D / D_{\text{parent}} \ge \tau_{\text{rel}}$ (default `0.05`), and average bits-per-byte gain $\Delta\text{bpb} \ge \tau_{\text{bpb}}$ (default `0.10` bpb).

3. **`heldout` _(validation-based, dictionary-size agnostic)_:**
   Reserve a deterministic validation fraction (default `15%`, `--val-fraction 0.15`) inside the node; train $C_0$ and $\{C_k\}$ on the remaining 85% and evaluate $D_{\text{parent}}^{\text{val}}$ vs $D_{\text{children}}^{\text{val}} + R_{\text{routing}}^{\text{val}}$ on the held-out 15%. Accept iff held-out bpb improves by at least `--min-val-bpb-gain` (default `0.05`). This prevents overfitting _without_ needing to price dictionary size.

4. **Additional Universal Guards:**
   - **Minimum child share:** Reject (or prune tiny children if $K' > 2$) if any child has $|S_k| < \max(\text{min\_leaf\_records}, \text{min\_child\_fraction} \cdot N)$ (default `min_child_fraction = 0.01`).
   - **Minimum codec divergence:** Optionally reject if the symmetric cross-entropy divergence (Jensen-Shannon-like separation) between child codecs on each other's records is below `--min-jsd-bpb` (default `0.05` bpb).

### 6.4 Per-Node Interpretability & Summary Statistics

Whenever a node is finalized (either as an internal split or a leaf), compute compact statistics stored in `.ltree.json`:

- **Size & length distribution:** `record_count`, `raw_bytes`, `min_line_bytes`, `max_line_bytes`, `mean_line_bytes`, `p50_line_bytes`, `p95_line_bytes`.
- **Compression & split metrics:** `data_bits`, `bpb`, `compression_ratio`, `codec_model_bytes`, `parent_bpb`, `split_gain_bits`, `mdl_delta_bits`, `routing_bits`, `em_iterations`, `em_final_reassigned_frac`.
- **Discriminative words (`top_words`):** Top 10–16 words in this node ranked by **lift / log-odds ratio** relative to the parent node:
  $$\text{score}(w) = p(w \mid \text{node}) \cdot \log_2 \frac{p(w \mid \text{node}) + \epsilon}{p(w \mid \text{parent}) + \epsilon}$$
  (For the root node, top words by $H_b(p_w)$.) These give instant human-readable labels to every cluster in the viewer!
- **Seed split words (`seed_words`):** For internal nodes, the top words whose binary entropy seeded the split.
- **Exemplars & Outliers:**
  - `exemplar_line_ids`: 5 line IDs with lowest bits-per-byte under this node's codec (most prototypical members).
  - `outlier_line_ids`: 5 line IDs with highest bits-per-byte under this node's codec (anomalies / edge cases).

---

## 7. Tree Definition & Assignment Formats (`.ltree.json` + `.ltmap`)

### 7.1 The Euler-Tour Contiguous-Range Trick

A naive tree file stores a `line_ids` array on every node, duplicating every record $O(\text{depth})$ times. Instead, after tree construction completes:

1. Walk the tree in DFS order and concatenate each leaf's line IDs (sorted by `line_id` or by `surprisal_bpb` ascending) into a single flat permutation array `leaf_order` of length $N$.
2. Record `member_start` and `record_count` on **every** node (both leaves and internal nodes).
3. Because every internal node's descendants occupy a single contiguous interval `[member_start, member_start + record_count)` in `leaf_order`:
   - Every line ID is stored **exactly once** ($O(N)$ total space).
   - Browsing page $p$ of **any leaf OR any internal subtree** is a single $O(1)$ slice `leaf_order[member_start + p*pageSize ..]`!

### 7.2 `.ltree.json` Schema

```json
{
  "format": "ecdc-line-tree",
  "version": 1,
  "created_at": "2026-12-15T20:00:00Z",
  "source": {
    "filename": "events.jsonl",
    "file_size": 524288000,
    "fingerprint": "a1b2c3d4e5f60718",
    "line_count": 1000000,
    "index_file": "events.ltidx"
  },
  "config": {
    "branching_factor": 2,
    "extractor": "ascii-word",
    "signature_bits": 64,
    "ppm_order": 3,
    "ppm_max_states": 1024,
    "smoothing": "witten-bell",
    "criterion": "mdl",
    "model_weight": 1.0,
    "max_depth": 8,
    "max_leaves": 256,
    "min_leaf_records": 64,
    "seed": 42
  },
  "summary": {
    "node_count": 31,
    "leaf_count": 16,
    "max_depth_reached": 5,
    "root_bpb": 2.41,
    "tree_leaf_bpb": 1.18,
    "total_model_bytes": 194560,
    "total_mdl_savings_bits": 498210400.0
  },
  "assignments": {
    "storage": "external-ltmap",
    "file": "events.ltmap",
    "entry_type": "u32",
    "has_surprisal": true,
    "inline_leaf_order": null
  },
  "nodes": [
    {
      "id": 0,
      "parent_id": null,
      "depth": 0,
      "is_leaf": false,
      "children": [1, 2],
      "member_start": 0,
      "record_count": 1000000,
      "raw_bytes": 524288000,
      "line_bytes": { "min": 42, "p50": 488, "mean": 524.3, "p95": 1420, "max": 18432 },
      "codec": {
        "model_bytes": 14320,
        "data_bits": 1011000000.0,
        "bpb": 2.41,
        "compression_ratio": 3.32,
        "model_file": "models/node-0.ecdc"
      },
      "split": {
        "seed_words": ["http_status", "grpc_code", "latency_ms", "stack_trace"],
        "em_iterations": 4,
        "em_final_reassigned_frac": 0.0021,
        "routing_bits": 982100.0,
        "data_gain_bits": 215400000.0,
        "mdl_delta_bits": 214280000.0
      },
      "top_words": [{ "word": "http_status", "freq": 0.54, "lift": 1.0 }],
      "exemplar_line_ids": [1042, 88219, 203411, 519002, 771023],
      "outlier_line_ids": [99412, 412008, 603199, 811204, 950112]
    }
  ]
}
```

- **Inline vs External assignments:**
  - For small/medium datasets ($N \le 250{,}000$), `assignments.storage = "inline"` stores `inline_leaf_order: [u32...]` directly inside `.ltree.json` so only two files (source + `.ltree.json`, plus `.ltidx`) are needed.
  - For large datasets ($N > 250{,}000$), `assignments.storage = "external-ltmap"` keeps `.ltree.json` tiny (~50 KB–1 MB) and writes the flat permutation to `.ltmap`.

### 7.3 Companion `.ltmap` Binary Layout (Large Datasets)

|          Offset |              Size | Type       | Field                | Description                                                                                                                 |
| --------------: | ----------------: | ---------- | -------------------- | --------------------------------------------------------------------------------------------------------------------------- |
|             `0` |                 4 | `[u8; 4]`  | `magic`              | ASCII `b"LTMP"`                                                                                                             |
|             `4` |                 2 | `u16`      | `version`            | `1`                                                                                                                         |
|             `6` |                 2 | `u16`      | `flags`              | Bit 0: `0` = `u32` line IDs ($N < 2^{32}$), `1` = `u64` line IDs; Bit 1: `1` = includes trailing `f32` per-line `bpb` array |
|             `8` |                 8 | `u64`      | `line_count`         | $N$                                                                                                                         |
|            `16` |                 8 | `u64`      | `source_fingerprint` | Matches `.ltidx` and `.ltree.json`                                                                                          |
|            `24` |                 8 | `u64`      | `reserved`           | Zero-filled                                                                                                                 |
|            `32` |    $4N$ (or $8N$) | `[u32; N]` | `leaf_order`         | Euler-tour line IDs                                                                                                         |
| `32 + stride*N` | $4N$ _(optional)_ | `[f32; N]` | `leaf_bpb`           | Exact bits-per-byte of each record under its leaf codec                                                                     |

---

## 8. Interactive Viewer Application (`web/line-tree/`)

Following the existing `web/wiki/` architecture, the viewer is a **zero-build ES-module web application** (HTML + CSS + vanilla JS + optional `../ecdc.wasm`) that runs completely locally in the browser without uploading data anywhere.

### 8.1 Block-Level File Access Abstraction (`BlockFileReader`)

> **Clarification on JS File-System APIs:** Browser JavaScript does not expose a native `FSNode` class; instead, Chromium-based browsers expose the **File System Access API** (`window.showDirectoryPicker()` / `window.showOpenFilePicker()` → `FileSystemFileHandle` → `File.slice(start, end).arrayBuffer()`), while Node.js/Electron expose `node:fs/promises` (`FileHandle.read()`), and static/local HTTP servers expose `Range: bytes=start-end`. All three provide true block-level random access without loading the file into RAM.

The viewer defines a single 3-method interface:

```js
// web/line-tree/block-reader.js
export class BlockFileReader {
  /** @returns {number} */
  get size() {
    /* ... */
  }
  /** @returns {string} */
  get name() {
    /* ... */
  }
  /**
   * Read an exact byte range [offset, offset + length).
   * @param {number} offset
   * @param {number} length
   * @returns {Promise<Uint8Array>}
   */
  async readRange(offset, length) {
    /* ... */
  }
}
```

Three concrete implementations:

1. **`BrowserFileReader`** _(primary)_: Wraps a `File` obtained from `FileSystemFileHandle.getFile()` (`showDirectoryPicker` / `showOpenFilePicker`) or `<input type="file">` / drag-and-drop. Calls `this.file.slice(offset, offset + length).arrayBuffer()`.
   - **One-click folder open:** Clicking **"Open Dataset Folder"** invokes `window.showDirectoryPicker()` and auto-discovers `<stem>.ltree.json`, `<stem>.ltidx`, `<stem>.ltmap`, `<stem>.jsonl`/source file, and optional `models/*.ecdc` in one gesture.
   - **Multi-file fallback:** For Firefox/Safari where `showDirectoryPicker` is unavailable, users can drop or select the `.ltree.json`, `.ltidx`, and source files together.
2. **`NodeFsReader`** _(optional desktop/Node host)_: Wraps `fs.promises.open(path, 'r')` and `fh.read(buf, 0, length, offset)`.
3. **`HttpRangeReader`** _(for `ecdc line-tree serve` / static hosting)_: Issues `fetch(url, { headers: { Range: 'bytes=...' } })`, mirroring `web/wiki/tar-reader.js`.

### 8.2 Paged Index Cache & Coalesced Block Reader

To keep scrolling smooth at 60 fps even on 10 GB / 50M-line files:

1. **`IndexPageCache` (`.ltidx` reader):**
   - Reads `.ltidx` in aligned **64 KiB pages** (8,192 `u64` offsets per page) with a 64-page LRU cache (max 4 MiB RAM).
   - `getLineSpan(lineId)` returns `{ offset, length }` in $\le 1$ cached page lookup (at most 2 if `lineId` sits on a page boundary).
2. **`MapPageCache` (`.ltmap` reader):**
   - Reads `.ltmap` in aligned **64 KiB pages** (16,384 `u32` line IDs per page) with a 32-page LRU cache (2 MiB RAM).
   - `getMembers(memberStart, count)` returns `{ lineIds: Uint32Array, bpbs?: Float32Array }` for the visible viewport.
3. **`DataBlockReader` (coalesced source-file reader):**
   - Given a visible page of $P$ line IDs (e.g., 50 lines):
     1. Resolve `(offset, length)` for all $P$ lines via `IndexPageCache`.
     2. Sort spans by `offset` ascending and **coalesce** spans separated by $\le 32$ KiB (up to a 256 KiB max read window) into a small list of contiguous block reads.
     3. Execute the coalesced `readRange()` calls in parallel (`Promise.all`), slice out each line's bytes, cap display preview at 16 KiB (with a "Load full line" button for huge lines), and re-order into the requested display order.

### 8.3 Viewer UI Layout & Capabilities

```text
┌──────────────────────────────────────────────────────────────────────────────┐
│ Top Bar: [Open Folder / Files]  Dataset: events.jsonl (1.0M lines, 500 MB)   │
│          Root 2.41 bpb -> Leaves 1.18 bpb (2.04x)   [View: Tree | Treemap]   │
├───────────────────────────┬──────────────────────────────────────────────────┤
│ Tree / Hierarchy Pane     │ Node #7 — depth 3 — 84,210 lines (8.4%, 41.2 MB) │
│                           │ bpb: 0.94 (parent 1.82, -0.88 bpb) | 11.4 KB mdl │
│ ▾ [0] Root (1.0M · 2.41)  │ Top words: [timeout] [504] [upstream] [gateway]  │
│   ▾ [1] http_status (540k)│ [Exemplars (5)] [Outliers (5)] [All Members]     │
│     ▸ [3] 200 OK (410k)   │ Search page: [________]  Sort: [Order ▾] [Export]│
│     ▾ [4] 5xx err (130k)  ├──────────────────────────────────────────────────┤
│       • [7] timeout (84k) │ #1042   0.78 bpb  412 B  [JSON ▾] [Surprisal]    │
│       • [8] db_err (46k)  │ {"ts":"2026-12-15T12:01:02Z","status":504, ...}  │
│   ▸ [2] grpc_code (460k)  │                                                  │
│                           │ #1089   0.81 bpb  398 B  [JSON ▾] [Surprisal]    │
│                           │ {"ts":"2026-12-15T12:01:04Z","status":504, ...}  │
│                           │ ... (virtualized scroll, block-fetched on demand)│
└───────────────────────────┴──────────────────────────────────────────────────┘
```

Key interactive features:

- **Tree & Visual Hierarchy:** Collapsible tree list + toggleable **Icicle / Treemap** view sized by `record_count` or `raw_bytes` and color-mapped by `bpb` (green = highly compressible/homogeneous, red = high entropy).
- **Subtree & Leaf Browsing:** Clicking _any_ internal node or leaf immediately browses `[member_start, member_start + record_count)` via `MapPageCache` + `DataBlockReader`.
- **Node Diagnostics Drawer:** Length distribution (`min`/`p50`/`mean`/`p95`/`max`), split telemetry (`seed_words`, EM convergence, MDL delta), and clickable `top_words` chips that highlight matching tokens in the member list.
- **Record Inspection Modes:**
  - **Raw Line** (monospace with word-highlight)
  - **JSON Pretty View** (auto-detected per line; collapsible key/value tree for JSONL)
  - **WASM Surprisal Heatmap** _(optional, when `models/node-<id>.ecdc` is present)_: loads the node's `.ecdc` codec into `../ecdc.wasm` and colors each byte by its exact bit surprisal, immediately revealing fixed template boilerplate vs variable payload fields!
- **Subtree Export:** Stream-exports all lines in the selected leaf or subtree to a new `.jsonl`/`.txt` file using `window.showSaveFilePicker()` (streaming block-by-block through `DataBlockReader`, never buffering the whole cluster in RAM).

---

## 9. Rust Crate Layout, Core APIs & CLI Specification

Honoring the workspace's **zero-external-dependency** convention (`crates/entropy-codec` is `#![no_std]` with `alloc` + optional `std`; `crates/entropy-codec-cli` depends only on `entropy-codec` + `std`):

### 9.1 Module Layout

```text
crates/entropy-codec/src/
  line_tree/
    mod.rs              # Public exports, LineTreeConfig, SplitCriterion, LineTreeResult
    index.rs            # .ltidx binary format header, writer, random-access reader (std)
    words.rs            # WordExtractor (AsciiWord, UnicodeWord, Jsonl, Delim, Shingles)
    seed.rs             # Bernoulli entropy H_b(p), redundancy filter, B-bit packing, Hamming k-modes
    em.rs               # PPM training, fast symbol_surprisal E-step, hard/soft EM, expanding-sample
    tree.rs             # Recursive best-first/DFS builder, termination criteria, Euler-tour & stats
    format.rs           # .ltree.json writer (zero-dep JSON serializer) & .ltmap binary writer/reader

crates/entropy-codec-cli/src/
  line_tree_cli.rs      # `ecdc line-tree <index|build|inspect|extract|serve>` subcommands

web/line-tree/
  index.html            # Viewer shell
  styles.css            # Dark theme matching web/styles.css & web/wiki/wiki.css
  block-reader.js       # BlockFileReader (File.slice, NodeFs, HttpRange) + Index/Map/Data caches
  tree-viz.js           # Collapsible tree + Canvas/SVG Icicle/Treemap renderer
  viewer.js             # Virtualized member list, JSON inspector, WASM surprisal heatmap, export
```

### 9.2 Key Rust Types (`entropy_codec::line_tree`)

```rust
pub enum WordExtractor {
    AsciiWord { lowercase: bool, min_len: usize, max_len: usize, drop_numeric: bool },
    UnicodeWord { lowercase: bool, min_len: usize, max_len: usize, drop_numeric: bool },
    Jsonl { max_scalar_len: usize },
    Delimiter { delims: Vec<u8> },
    ByteShingles { n: usize },
}

pub enum SplitCriterion {
    MdlTwoPart { model_weight: f64, min_gain_bits: f64, min_rel_gain: f64 },
    DataBitsOnly { include_routing: bool, min_gain_bits: f64, min_rel_gain: f64, min_bpb_gain: f64 },
    HeldOut { val_fraction: f64, min_val_bpb_gain: f64 },
}

pub enum ExpansionOrder { BestFirst, DepthFirst, BreadthFirst }

pub struct LineTreeConfig {
    pub branching_factor: usize,       // default: 2
    pub extractor: WordExtractor,      // default: AsciiWord
    pub signature_bits: usize,         // 64 | 128 | 256 (default: 64)
    pub min_word_entropy: f64,         // default: 0.15
    pub dup_hamming_threshold: f64,    // default: 0.05
    pub ppm_order: usize,              // default: 3
    pub ppm_max_states: usize,         // default: 1024
    pub smoothing: SmoothingStrategy,  // default: WittenBell
    pub max_em_iters: usize,           // default: 8
    pub em_reassign_tol: f64,          // default: 0.005
    pub use_cluster_prior: bool,       // default: true
    pub criterion: SplitCriterion,     // default: MdlTwoPart { 1.0, 0.0, 0.02 }
    pub expansion: ExpansionOrder,     // default: BestFirst
    pub max_depth: usize,              // default: 8
    pub max_leaves: usize,             // default: 256
    pub min_leaf_records: usize,       // default: 64
    pub min_leaf_bytes: u64,           // default: 8192
    pub min_child_fraction: f64,       // default: 0.01
    pub max_line_bytes: usize,         // default: 65536
    pub seed_sample_size: usize,       // default: 50_000
    pub train_sample_cap: usize,       // default: 20_000
    pub threads: usize,                // default: available_parallelism()
    pub seed: u64,                     // default: 42
    pub save_models_dir: Option<PathBuf>,
}
```

### 9.3 CLI Subcommands (`ecdc line-tree`)

```bash
# 1. Prebuild the line-position index (.ltidx)
ecdc line-tree index events.jsonl -o events.ltidx [--u32-offsets]

# 2. Build the recursive line-tree (auto-builds .ltidx if missing)
ecdc line-tree build events.jsonl \
  --index events.ltidx \
  -o events.ltree.json \
  --map-out events.ltmap \
  --models-dir ./models \
  --branching 2 \
  --extractor ascii-word \
  --sig-bits 64 \
  --order 3 --max-states 1024 --smoothing witten-bell \
  --em-iters 8 \
  --criterion mdl --model-weight 1.0 \
  --max-depth 8 --max-leaves 256 --min-leaf-records 64 \
  --threads 8 --seed 42

# 3. Print a compact ASCII tree summary & cluster statistics
ecdc line-tree inspect events.ltree.json [--depth 4]

# 4. Stream-extract all lines belonging to a node/subtree (using .ltidx + .ltmap)
ecdc line-tree extract events.jsonl --index events.ltidx --tree events.ltree.json \
  --node 7 -o cluster_7.jsonl

# 5. Launch local HTTP Range-capable viewer server (alternative to opening static web/line-tree/)
ecdc line-tree serve --dir ./dataset_dir --port 7879
```

---

## 10. Performance, Memory Budget & Implementation Roadmap

### 10.1 Scaling & Memory Budget

| Dataset Scale           | Source Size |  `.ltidx` Size |         `.ltmap` Size | Peak Rust Builder RAM | Viewer Browser RAM |
| ----------------------- | ----------: | -------------: | --------------------: | --------------------: | -----------------: |
| 100k lines (500 B/line) |       50 MB | 0.8 MB (`u64`) |        Inline in JSON |                ~25 MB |             ~10 MB |
| 1M lines (500 B/line)   |      500 MB |   8 MB (`u64`) |  8 MB (`u32` + `bpb`) |                ~80 MB |     ~15 MB (paged) |
| 10M lines (500 B/line)  |        5 GB |  80 MB (`u64`) | 80 MB (`u32` + `bpb`) |               ~220 MB |     ~15 MB (paged) |

_Peak Rust Builder RAM holds only active `Vec<u32>` line-ID slices, the $50\text{k} \times 8\text{ B}$ signature table, and $K$ active `CompiledCodec` models—never the raw file._

### 10.2 Verification Plan

1. **Unit tests (`crates/entropy-codec`):**
   - `.ltidx` round-trip on LF, CRLF, empty lines, no trailing newline, and non-UTF-8 bytes; fingerprint mismatch detection.
   - `WordExtractor` (`AsciiWord`, `Jsonl`, `ByteShingles`) edge cases and `H_b(p)` filtering + redundancy suppression on synthetic correlated JSONL schemas.
   - Hamming $k$-modes convergence and determinism on planted $K = 2, 3, 4$ binary clusters.
   - EM refinement recovery of planted 3-regime synthetic JSONL (e.g., HTTP access logs + Python stack traces + metrics JSON) verifying `tree_leaf_bpb < root_bpb` and high Adjusted Rand Index (> 0.95).
   - Termination criteria tests: `MdlTwoPart` refuses to split pure i.i.d. noise; `DataBitsOnly` respects `min_bpb_gain`; `HeldOut` prevents overfitting small noisy leaves.
2. **CLI integration tests (`crates/entropy-codec-cli`):**
   - End-to-end `index -> build -> inspect -> extract` verifying that the disjoint union of all leaf extractions equals the exact original file line-for-line.
3. **Browser viewer tests (`e2e/`):**
   - Playwright test opening a generated fixture (`.jsonl` + `.ltidx` + `.ltree.json` + `.ltmap`), verifying tree navigation, subtree vs leaf member counts, virtualized scrolling, JSON pretty-view, and block-level `File.slice()` read coalescing.

### 10.3 Phased Implementation Roadmap

1. **Phase 1 — Indexing & Core Seed Clustering:** Implement `line_tree/index.rs`, `words.rs`, and `seed.rs` + `ecdc line-tree index`.
2. **Phase 2 — PPM EM & Recursive Builder:** Implement `em.rs`, `tree.rs`, and `format.rs` (`.ltree.json` + `.ltmap`) + `ecdc line-tree build|inspect|extract`.
3. **Phase 3 — Interactive Viewer (`web/line-tree/`):** Implement `block-reader.js` (`BrowserFileReader`, `IndexPageCache`, `MapPageCache`, `DataBlockReader`), `tree-viz.js`, `viewer.js`, and optional WASM surprisal heatmap + `ecdc line-tree serve`.
4. **Phase 4 — Refinements:** Add `Jsonl` structural extractor, soft EM mode, and link `web/line-tree/` from the main Studio landing page (`web/index.html`).
