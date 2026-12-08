# Multi-Codec Interleaving, Analysis & Successor Training Plan

> **Scope:** Algorithmic design and phased task plan for expanding `entropy-codec`'s multi-codec capabilities (no implementation yet).
>
> **Builds on:** Existing `InterleavedCodec` (`.ecic`), `ThermoMixedCodec` (`.ecmc`), `CompiledCodec` (`.ecdc`), `ecdc sfx`, and `.ecar` multi-codec bank workflows.

---

## 1. Motivation & Goals

Today, `.ecar` archive pipelines already evaluate a bank of many candidate codecs to choose the best codec per document and emit self-extracting (`.sfx`) files that auto-address the winning codec. Meanwhile, `InterleavedCodec` can interleave a **pre-selected, pre-ordered** set of $K$ codecs on a single stream via Viterbi DP.

The goal is to unify and generalize these capabilities into a single, principled pipeline for **single files, `.sfx` executables, and corpora**:

1. **Single-File & SFX Multi-Codec Auto-Selection**: Evaluate a pool of $M$ candidate codecs against a single file, pick the optimal scheme ($K = 1$ single codec or $K \ge 2$ interleaved codecs), and emit a self-extracting `.sfx` file whose `#!` shebang automatically addresses the exact codec(s) needed.
2. **Accumulated Per-Symbol Cost Table**: For all candidate codecs sharing the same input coder (`AlphabetKind` + tokenizer), record per-symbol encoding bit costs into a unified matrix $W \in \mathbb{R}^{N \times M}$.
3. **Joint Codec & Interval Optimization**: Use $W$ to jointly optimize **which** subset of codecs to use, **what cyclic order** to arrange them in, and **how to partition** the symbol stream into intervals—rather than only optimizing intervals for a fixed codec list.
4. **Exportable Diagnostics**: Output both the **per-symbol encoding database** and **per-codec encoding statistics** for offline analysis, visualization, and debugging.
5. **PCA Cross-Codec Summary**: Run streaming Principal Component Analysis over the per-symbol × per-codec cost matrix to summarize regime structure, quantify codec redundancy/complementarity, and guide candidate pruning.
6. **Symbol-Level Successor Codec Training**: Upgrade codec retraining from whole-document attribution to **symbol-level attribution**—retraining each successor codec on *only* the symbols it was selected to encode, yielding sharper regime specialization and higher training resolution.

---

## 2. Problem Formulation & Invariants

### 2.1 Shared Input Coder Precondition

Given a bank of candidate codecs $\mathcal{B} = \{C_0, \dots, C_{M-1}\}$, codecs can only be interleaved if they share the same input symbolization (`AlphabetKind` and tokenizer):

- `Bytes` and `Utf8` codecs are mutually compatible within their kind.
- `Tokens` codecs must share the same `vocab_size` and BPE merge table.
- `Words` codecs must share the same word segmentation.

When given a heterogeneous codec directory (e.g., `library/`), the optimizer first partitions $\mathcal{B}$ into compatibility groups by input coder, optimizes within each group independently, and picks the globally best result across groups.

### 2.2 Per-Symbol Bit-Cost Matrix & Context Policy

For a compatibility group of $M$ codecs and an input stream of $N$ symbols $s_0, \dots, s_{N-1}$, define the cost matrix:

$$W \in \mathbb{R}^{N \times M}, \qquad W_{i,m} = w_m(i) = \text{exact bit cost of } s_i \text{ under } C_m$$

**Context-policy coupling (`Lockstep` default):**
- **`Lockstep` (default everywhere):** Every codec advances its Markov state on every symbol regardless of which codec is active. Therefore, $W_{i,m}$ is **independent of segmentation** and exact in a single pass per codec.
- **`ResumeOwn` / `ResetPerSegment` (optional via flag):** $w_m(i)$ depends on where segments start/end. For these policies, $W$ is accumulated under a fast proxy (e.g., `Lockstep` or sliding-window resets) for candidate screening and PCA, followed by exact segment-aware re-evaluation on the shortlisted candidates.

### 2.3 Orthogonal LZ77 Layer (Fallthrough Interleaving)

Rather than embedding separate LZ77 matchers inside individual constituent codecs (which would force `MixedFramed` byte-flushed segments and couple match boundaries to codec switches), **LZ77 sits on an orthogonal layer ahead of the scheduled-interleave encoder**:

```text
Input Symbols ──► Shared LZ77 Sliding Window
                     ├── Match (len, dist) ──► Emit LZ77 backreference
                     │                         (advance all codecs' Lockstep context over matched symbols)
                     └── Literal fallthrough ──► Scheduled-Interleave Encoder (C₀..Cₖ₋₁)
```

- **Shared window across regimes:** Backreferences can freely span across regime boundaries (e.g., a repeated identifier appearing in both prose and code).
- **Exact separation of concerns:** The per-symbol cost table $W$, PCA, Viterbi interval optimizer, and cyclic length prefixes operate cleanly over the **literal fallthrough stream** (while `Lockstep` context tracking still advances over matched symbols so every codec stays warm after a match).
- **Continuous wire encoding:** Because LZ77 is hoisted out of the constituent codecs, the interleaved literal layer stays in continuous bit/range/arithmetic coding mode with zero per-segment byte-flush penalty.

### 2.4 Unified Objective Function

For a chosen subset $S = (c_0, \dots, c_{K-1})$ in cyclic order $\pi$, a segmentation $\mathcal{I} = \{(k_j, L_j)\}_{j=0}^{J-1}$ with $\sum_j L_j = N$, and Exp-Golomb length parameter $g$:

$$\text{TotalBits}(S, \pi, \mathcal{I}, g) = \underbrace{\sum_{j=0}^{J-1} \sum_{i \in \text{seg}_j} W_{i, k_j}}_{\text{payload bits}} + \underbrace{\sum_{j=0}^{J-1} \Big( d_\pi(k_{j-1} \to k_j) \cdot b_{\text{skip}} + b_{\text{len}}(L_j; g) + b_{\text{flush}}(k_j) \Big)}_{\text{framing \& switching overhead}} + \underbrace{b_{\text{meta}}(S)}_{\text{optional SFX / header cost}}$$

where:
- $d_\pi(u \to v) = (\pi(v) - \pi(u) - 1) \bmod K$ for $j \ge 1$, and $d_\pi(\text{start} \to k_0) = \pi(k_0)$ for $j = 0$.
- $b_{\text{meta}}(S)$ accounts for fixed overhead when relevant (e.g., shebang length in `--sfx` mode, or `.ecic` bundle framing), ensuring we never switch to $K \ge 2$ on tiny files if the extra shebang/header bytes outweigh the payload savings.
- **Single-Codec Dominance Invariant:** The optimizer always evaluates $K = 1$ (every single codec alone) as a baseline, guaranteeing the chosen scheme is never worse than the best individual codec.

---

## 3. Core Algorithms

### 3.1 Per-Symbol Table Accumulation & Per-Codec Statistics

**Accumulation modes** (handling both medium and very large inputs):
- **In-memory mode** ($N \cdot M$ fits within memory budget, e.g., `f32` matrix): evaluate each codec $m \in \{0, \dots, M-1\}$ in parallel across worker threads, filling column $m$ of $W$.
- **Tiled / streaming mode** (when $N$ is very large, e.g., $10^7\text{–}10^9$ symbols): process input in chunks of $B$ symbols (maintaining lockstep codec state across chunk boundaries), streaming rows to disk (if database export is enabled) and updating running statistics and the $M \times M$ PCA scatter matrix incrementally in $O(M^2)$ RAM.

**Per-codec statistics derived from $W$:**
- **Global compression metrics:** total bits $\sum_i W_{i,m}$, bits/symbol, bits/byte, compression ratio.
- **Distribution metrics:** mean, variance, min/max, and quantiles ($p_{50}, p_{90}, p_{99}$) of per-symbol surprisal $W_{\cdot, m}$.
- **Oracle competition metrics:** let $m^*(i) = \arg\min_m W_{i,m}$ and $w^*(i) = W_{i, m^*(i)}$:
  - Oracle win count & symbol share: $|\{i : m^*(i) = m\}| / N$.
  - Mean excess regret over oracle: $\frac{1}{N} \sum_i (W_{i,m} - w^*(i))$.
  - Unique-win bits: total bits saved by $C_m$ over the *second-best* codec on symbols where $C_m$ wins (identifies irreplaceable specialist codecs!).
- **Post-optimization metrics** (after Viterbi segmentation): assigned symbol count, segment count, mean/median segment length, net bit savings over best single codec, and pairwise codec correlation matrix.

---

### 3.2 PCA Analysis Across Codecs

PCA summarizes the $N \times M$ per-symbol cost table into a compact low-dimensional representation of **cross-codec divergence** and **document regime structure**.

#### Preprocessing (Crucial for Meaningful Components)
Raw bit costs $W_{i,m}$ are heavily dominated by *intrinsic symbol difficulty* (common symbols like `' '` are cheap for all codecs; rare symbols are expensive for all codecs). Support selectable normalization modes:

1. **Row-centered / Double-centered (recommended default for regime analysis):**
   $$R_{i,m} = (W_{i,m} - \bar{w}_{i,\cdot}) - \mu_m$$
   Removes intrinsic symbol entropy so every principal component captures **inter-codec specialization** (where codecs disagree).
2. **Excess-over-oracle (regret matrix):**
   $$\Delta_{i,m} = W_{i,m} - \min_{m'} W_{i,m'}$$
   Highlights non-negative specialization penalties; codecs that fail on the same regimes correlate strongly.
3. **Column-centered raw costs:**
   $$\tilde{W}_{i,m} = W_{i,m} - \bar{w}_{\cdot, m}$$
   Captures intrinsic symbol difficulty in PC1 and cross-codec divergence in PC2+.
4. **Optional window smoothing:** Applying a moving average or non-overlapping block mean (window $b$, e.g., $b = 16$ or $64$ symbols) before PCA filters single-symbol noise and isolates macroscopic regimes (prose vs. markup vs. code vs. tables).

#### Zero-Dependency Streaming Computation
Because $M \ll N$ (typically $M \in [4, 200]$ while $N \in [10^3, 10^9]$), we never form an $N \times N$ matrix:

1. **Streaming Scatter / Covariance Accumulation** ($O(N \cdot M^2)$ time, $O(M^2)$ memory):
   - Accumulate column sums and the symmetric upper triangle of $G = \tilde{W}^\top \tilde{W}$ in a single pass (using Welford/Chan batched parallel update for numerical stability).
   - For $M = 200$, $C = \frac{1}{N-1} G$ occupies only $200 \times 200 \times 8\text{ B} = 320\text{ KB}$.
2. **Pure-Rust Symmetric Eigendecomposition**:
   - For $M \le 256$: cyclic **Jacobi eigenvalue algorithm** (exact, simple, deterministic, zero external dependencies, converges in $<10\text{ ms}$).
   - For $M > 256$: **Block Power Iteration / Lanczos** to extract the top-$r$ eigenpairs $(\lambda_1, v_1), \dots, (\lambda_r, v_r)$.

#### Outputs & Downstream Uses
- **Explained variance spectrum** ($\lambda_j / \sum \lambda$): measures the *effective regime dimensionality* of the file. If top $r$ PCs explain $>95\%$ of inter-codec variance, $K \approx r + 1$ codecs will capture nearly all achievable interleaving gains.
- **Codec loadings** ($V \in \mathbb{R}^{M \times r}$): embeds all $M$ codecs in $r$-D space. Redundant codecs cluster together; complementary codecs sit at opposite poles / extremal vertices.
- **Symbol PC scores / trajectories** ($Z = \tilde{W} V \in \mathbb{R}^{N \times r}$): compact $r$-D time series over the file for regime visualization, change-point detection, and compact summary storage.

---

### 3.3 Joint Codec Selection, Cyclic Ordering & Interval Optimization

Exhaustively running Viterbi DP over all $\binom{M}{K} \cdot (K-1)!$ ordered subsets is intractable for large $M$ (e.g., $M = 184$ in `library/`). We decompose the joint optimization into four tractable stages:

#### Stage 1: Candidate Pre-Filtering ($M \to P$)
Reduce $M$ candidates to a high-value shortlist $P$ (e.g., $P \le 24$) using three complementary signals from $W$ and PCA:
- Top-$p_1$ codecs by **single-codec total bits** (strong generalists).
- Top-$p_2$ codecs by **unique-win bits** and **oracle symbol share** (strong specialists).
- **PCA extremal / diversity picks**: codecs with maximal projection onto $\pm v_1, \dots, \pm v_r$ (or greedy farthest-point sampling in loading space $V$), guaranteeing coverage of orthogonal regimes while dropping near-duplicate codecs.

#### Stage 2: Codec Subset Selection ($S \subseteq P,\; 1 \le |S| \le K_{\max}$)
Default $K_{\max} \in [2, 6]$ (the cyclic-interleaving sweet spot before skip overhead rivals explicit tags):
- **$K = 1$ (Baseline):** Exact minimum over all $M$ codecs.
- **$K = 2$ (Exact Pairwise Search):** Evaluate all $\binom{P}{2}$ pairs using Viterbi DP (with $d_{\text{skip}} = 0$ always). For $P = 20$, this is only 190 fast $K=2$ Viterbi passes.
- **$K \ge 3$ (Forward Greedy / Beam Search + Local Swap):**
  1. Maintain a beam of top-$B$ subsets of size $k$ (starting from top-$B$ pairs at $k=2$, or best single codec at $k=1$).
  2. Expand each subset $S$ by candidate $c \in P \setminus S$ (prioritized by **lower-bound marginal gain** $\sum_i \max(0, \min_{s \in S} W_{i,s} - W_{i,c})$—an $O(N)$ filter that skips hopeless candidates before invoking Viterbi).
  3. Score promising expansions with Viterbi DP (including approximate cyclic skip penalty) and retain top-$B$ subsets of size $k + 1$.
  4. **1-Swap Refinement:** For the winning subset $S$, test replacing each member $s \in S$ with $c \in P \setminus S$ if it strictly reduces total bits.
  5. **Early Stopping:** Stop increasing $K$ when the best $(k+1)$-subset fails to beat the best $k$-subset by at least $\epsilon$ bits (accounting for $b_{\text{meta}}$).
- **Optional Mixture Comparison:** If all codecs in $S$ use `Range` or `Arithmetic` coding, also evaluate `ThermoMixedCodec` (`.ecmc`) on $S$ and report whether continuous Boltzmann mixing beats discrete cyclic interleaving.

#### Stage 3: Cyclic Ordering Optimization ($\pi$ over $S$, for $K \ge 3$)
Given a selected subset $S$ of size $K$ and an initial segmentation $\mathcal{I}$:
1. Build the $K \times K$ **segment transition count matrix** $T_{u,v}$ (number of transitions from codec $u$ to codec $v$, plus start indicator for $k_0$).
2. Find the cyclic permutation $\pi$ minimizing total skip bits:
   $$\min_\pi \;\; \pi(k_0) \cdot b_{\text{skip}} + \sum_{u \ne v} T_{u,v} \cdot \big((\pi(v) - \pi(u) - 1) \bmod K\big) \cdot b_{\text{skip}}$$
   - For $K \le 8$: exact search over all $(K-1)!$ distinct cyclic orders ($K=3 \Rightarrow 2$, $K=4 \Rightarrow 6$, $K=5 \Rightarrow 24$, $K=6 \Rightarrow 120$, $K=7 \Rightarrow 720$, $K=8 \Rightarrow 5040$—microseconds).
   - For $K > 8$: greedy cycle construction + 2-opt swap refinement.

#### Stage 4: Exact Interval Refinement & Hyperparameter Sweep
1. Re-run Viterbi DP using the exact directed skip costs $d_\pi(u \to v) \cdot b_{\text{skip}}$ for the chosen cyclic order $\pi$. (If transition counts shift significantly, optionally repeat Stage 3 once.)
2. Run the existing **exact greedy merge pass** over adjacent segments (accounting for exact `BitWriter` / `RangeEncoder` / `BitArithEncoder` costs and length prefixes).
3. Sweep `length_golomb_k` $\in \{0, \dots, 16\}$ directly on the segment length histogram (exact, $O(J)$ per $k$) to pick the optimal Golomb order.
4. Enforce the **Single-Codec Dominance Invariant**: compare final bit-exact encoded size (+ $b_{\text{meta}}$) against the best $K=1$ codec.

---

### 3.4 Single-File & SFX Auto-Addressing (with Deduplicated Sidecar Bundles)

Extend `ecdc encode` and `ecdc sfx` (or a unified auto-select mode) to accept a bank of codecs (`--codec-dir <dir>` and/or `--codecs <list>`):

1. Discover all `.ecdc` files in the candidate pool, load metadata, and group by compatible input coder (`AlphabetKind` + tokenizer).
2. Run the joint optimizer (Section 3.3) with $b_{\text{meta}}(S)$ set to the exact byte length of the generated shebang line (for `--sfx`) plus any amortized bundle overhead if configured.
3. **Auto-addressed SFX emission & sidecar deduplication:**
   - If **$K = 1$ wins**: emit the standard single-codec shebang directly referencing the existing `.ecdc` file (no sidecar created):
     `#!/usr/bin/env -S ecdc decode --skip-shebang --codec <winner.ecdc>`
   - If **$K \ge 2$ wins**: emit (or reuse) a **deduplicated sidecar `.ecic` bundle** and address it in the shebang:
     `#!/usr/bin/env -S ecdc interleave-decode --skip-shebang --codec <sidecar.ecic>`
     (Requires adding `--skip-shebang` and `--sfx` support to `interleave-decode` / `interleave-encode`, mirroring `decode` / `encode`.)
   - **Content-addressed sidecar deduplication:** Compute a deterministic canonical digest (e.g., SHA-256 / content hash) over `(ordered constituent codec hashes, InterleavedConfig: framing, context_policy, length_golomb_k, orthogonal LZ77 config)`. Store sidecar bundles under a deterministic path (e.g., `<sidecar-dir>/<short-hash>.ecic`) and check for an existing byte-identical bundle before writing, so encoding many `.sfx` files that converge on the same interleaved scheme shares a single `.ecic` sidecar.
4. Mark output executable (`chmod +x`) so `./file.sfx` decompresses directly to stdout with zero manual codec specification.

---

### 3.5 Symbol-Level Successor Codec Training (Masked EM)

Whole-document EM (as in `rewrite_archive.py`) assigns an entire file to one codec, so mixed-regime files dilute every codec's training distribution. **Symbol-level EM** retrains successor codecs strictly on the symbols each codec is chosen to encode.

#### Iterative EM Loop

Given an initial codec bank $\mathcal{C}^{(0)} = \{C_0^{(0)}, \dots, C_{K-1}^{(0)}\}$ (from Stage 3.3 or seeded via PCA clustering) and a training corpus (single large file or multi-file set, with a held-out validation split):

1. **E-Step (Symbol Attribution):**
   - **Hard EM (Phase 5a default, matches `.ecic` decoding):** Run Viterbi segmentation under $\mathcal{C}^{(t)}$ to obtain hard assignments $k^*(i) \in \{0, \dots, K-1\}$ for every literal symbol $i$ (when orthogonal LZ77 is enabled, only literal fallthrough positions are attributed).
   - **Soft EM (Phase 5b optional, for `.ecmc` mixtures or smooth early iterations):** Compute fractional responsibilities $r_{i,k} \in [0, 1]$ ($\sum_k r_{i,k} = 1$) from forward-backward posteriors or `ThermoMixedCodec` Boltzmann weights.

2. **M-Step (Context-Policy-Aligned Masked Retraining):**
   Train each successor codec $C_k^{(t+1)}$ using **only** symbols attributed to $k$, with context handling strictly matched to the target `InterleaveContextPolicy`:

   | Context Policy | How `MarkovTrainer` Consumes Training Stream for Codec $k$ | Why |
   |---|---|---|
   | **`Lockstep`** | Slide the $n$-gram context window over the **entire** symbol stream $s_0 \dots s_{N-1}$, but **only increment emission counts** $N_k(\text{ctx}, s_i)$ when $k^*(i) = k$ (or add weight $r_{i,k}$). | At decode time, $C_k$'s Markov state reflects the actual preceding symbols—even those encoded by other codecs. Masked emission counting learns sharp transition contexts across regime boundaries (e.g., entering markup/code from prose) without polluting emissions! |
   | **`ResumeOwn`** | Extract the subsequence $\{s_i : k^*(i) = k\}$ in order and feed it sequentially to `MarkovTrainer`. | Matches $C_k$ freezing its state while inactive and resuming from its own last symbol. |
   | **`ResetPerSegment`** | Feed each maximal contiguous segment $[a, b)$ where $k^*(i) = k$ as an independent sequence (resetting Markov context to root state `0` at every segment start). | Matches cold-start context resets at each segment boundary. |

   *(Note: `MarkovTrainer` currently updates context and emission counts together; `Lockstep` masked training requires a small, clean extension—e.g., `feed_symbols_masked(symbols, mask)` or `feed_symbols_weighted(symbols, weights)`—that advances the rolling context window on every symbol while only recording emissions where `mask[i]` is true / `weight[i] > 0`.)*

3. **Re-Compile, Re-Order & Validate:**
   - Recompile $\mathcal{C}^{(t+1)}$ (preserving smoothing strategy—Witten-Bell / Laplace / Escape-Backoff—so unseen symbols always retain non-zero probability mass).
   - Re-optimize cyclic order $\pi$ and `length_golomb_k` on the updated transition counts.
   - Evaluate **held-out validation bits** (payload + switching overhead, or MDL including model size).

4. **Collapse / Starvation Handling & Stopping Criterion:**
   - **Starvation check:** If codec $k$ is assigned fewer than $N_{\min}$ symbols (or $< \tau\%$ share), either **prune** it ($K \leftarrow K - 1$) or **re-seed** it by splitting the highest-surprisal / highest-residual-PC-variance codec into two sub-regimes.
   - **Convergence:** Stop when validation bit reduction $\Delta B_{\text{val}} < \epsilon$, validation bits worsen (revert to $\mathcal{C}^{(t)}$), or $t = T_{\max}$.

---

## 4. Data Output Formats & Schemas

**Default behavior:** Always emit compact **summaries** (per-codec encoding statistics, PCA summary, and selected scheme summary). Full per-symbol encoding databases and full PC trajectories are **opt-in on request** via explicit flags to avoid unintended multi-gigabyte dumps on large files.

### 4.1 Per-Codec Encoding Statistics *(Default Summary)*
JSON report (+ formatted CLI summary table) containing:
- Input metadata (`total_bytes`, `total_symbols`, `lz77_literals`, `lz77_matches`, `alphabet`, `context_policy`, `candidate_count`).
- Per-codec array: `id`, `path`, `strategy`, `order`, `states`, `total_bits`, `bpb`, `ratio`, `mean_surprisal`, `std_surprisal`, `p50/p90/p99`, `oracle_wins`, `oracle_share`, `unique_win_bits`, `mean_regret_vs_oracle`, `assigned_symbols`, `assigned_segments`, `mean_segment_len`.
- Pairwise complementarity / correlation matrix (for top-$P$ or all $M$ codecs).
- Selected scheme summary: chosen $K$, ordered codec list, `length_golomb_k`, payload bits, framing overhead bits, total bytes, sidecar bundle path/hash (if emitted), and net savings vs. best single codec.

### 4.2 PCA Summary Output *(Default Summary)*
JSON report (+ optional opt-in trajectory file):
- Preprocessing mode (`row-centered`, `excess-over-oracle`, `column-centered`), smoothing window $b$, retained rank $r$.
- `eigenvalues[0..M]`, `explained_variance_ratio[0..M]`, `cumulative_variance[0..M]`.
- `codec_loadings[0..M][0..r]` (coordinates of every codec in PC space).
- `symbol_scores` *(opt-in only)*: per-symbol or windowed $r$-D trajectory $Z$ for plotting regime transitions.

### 4.3 Per-Symbol Encoding Database *(Opt-In on Request)*
Exported only when explicitly requested (e.g., `--export-db <path>`), with optional `--window <B>` block aggregation or `--all-codecs` column selection:
- **Columns per symbol $i$:**
  - `symbol_idx` (`u64`), `byte_offset` (`u64`), `byte_len` (`u16`), `symbol_id` (`u32`)
  - `costs[0..M]` (`f32` bit costs per codec — selected subset by default, or all $M$ with `--all-codecs`)
  - `oracle_codec` (`u16`), `oracle_bits` (`f32`), `margin_bits` (`f32`, second-best minus best)
  - `assigned_codec` (`u16`, from Viterbi), `segment_id` (`u32`), `regret_bits` (`f32`, assigned minus oracle)
- **Formats:**
  - **Compact binary columnar** (`.ecdb` header + typed column buffers) for fast, low-footprint storage on large files.
  - **CSV / TSV / JSONL** for ad-hoc inspection and external tooling.

---

## 5. Phased Task Plan

### Phase 1: Per-Symbol Cost Table & Per-Codec Statistics Engine
- **Core library (`entropy-codec`):**
  - Design `CostTable` / `StreamingCostAccumulator` to evaluate $M$ compatible `CompiledCodec`s over a shared input symbol stream and collect $W_{i,m}$ (both in-memory and chunked/streaming modes).
  - Compute exact `CodecBankStats` (global bits, surprisal quantiles, oracle win share, unique-win bits, regret vs. oracle, pairwise correlations).
  - Define serialization for the per-symbol database (compact binary + CSV/JSONL) and per-codec statistics JSON.
- **Deliverable:** Deterministic cost table + statistics generation verified on synthetic mixed-regime inputs.

### Phase 2: Pure-Rust Streaming PCA Engine
- **Core library (`entropy-codec`):**
  - Implement preprocessing transforms (row-centered, excess-over-oracle, column-centered, optional window smoothing).
  - Implement single-pass streaming covariance accumulation $C = \frac{1}{N-1}\tilde{W}^\top \tilde{W}$ in $O(M^2)$ memory.
  - Implement `#![no_std]` symmetric Jacobi eigensolver (plus power iteration / Lanczos fallback for large $M$).
  - Produce `PcaSummary` (eigenvalues, explained variance, codec loadings, optional symbol PC trajectories).
- **CLI (`ecdc`):**
  - Add analysis subcommand/flags to export per-symbol DB, per-codec stats, and PCA summary.
- **Deliverable:** PCA correctly separates synthetic 2-regime and 3-regime streams (e.g., English + Rust + JSON) with PC1/PC2 capturing $>90\%$ of inter-codec variance.

### Phase 3: Joint Codec Selection, Cyclic Ordering, Orthogonal LZ77 & Interval Optimizer
- **Core library (`entropy-codec`):**
  - Decouple LZ77 onto an orthogonal front-end layer so matches use a single shared sliding window and only literal fallthroughs invoke the scheduled-interleave encoder (advancing `Lockstep` Markov contexts over matched symbols).
  - Implement Stage 1 candidate pre-filtering (generalists + unique-win specialists + PCA loading diversity).
  - Implement Stage 2 subset search ($K=1$ baseline, exact $K=2$ pairwise, forward greedy/beam search + 1-swap for $K \ge 3$, optional `.ecmc` comparison).
  - Implement Stage 3 cyclic permutation optimizer over the transition count matrix $T_{u,v}$ (exact for $K \le 8$, 2-opt for $K > 8$).
  - Implement Stage 4 exact Viterbi re-pass, merge refinement, `length_golomb_k` sweep, and single-codec dominance guarantee.
- **Deliverable:** `InterleavedOptimizer` API that takes a codec bank + input (with optional orthogonal LZ77) and returns the optimal `InterleavedCodec` (or single `CompiledCodec`) + full optimization summary.

### Phase 4: Single-File & SFX Auto-Addressing with Deduplicated Sidecars
- **CLI (`ecdc`):**
  - Add `--skip-shebang` and `--sfx` support to `interleave-decode` / `interleave-encode` (and optionally `mix-decode` / `mix-encode`).
  - Implement content-addressed sidecar `.ecic` emission and deduplication so repeated multi-codec schemes share one sidecar bundle.
  - Add multi-codec auto-selection flags (`--codec-dir`, `--codecs`, `--max-k`, `--sidecar-dir`, `--context`, and opt-in `--export-db` / `--export-pca-scores`) to single-file `encode` and `sfx` workflows, defaulting to summary output.
  - Account for shebang/header byte length in the selection objective so small files cleanly stay on $K=1$.
- **Deliverable:** End-to-end `ecdc sfx --codec-dir library/ <file> -o out.sfx && ./out.sfx` round-trips bit-identically, auto-selects optimal $K=1$ or $K \ge 2$, and deduplicates emitted `.ecic` sidecars.

### Phase 5: Symbol-Level Successor Codec Training (Masked EM)
- **Phase 5a — Hard EM (Core):**
  - Extend `MarkovTrainer` with context-preserving masked emission ingestion (`Lockstep` default: rolling context across full stream + matched LZ77 spans, masked emission counts on assigned literals; `ResumeOwn` and `ResetPerSegment` via flag).
  - Implement the iterative Hard EM driver (Viterbi attribution $\to$ masked retraining $\to$ cyclic order & Golomb-$k$ update $\to$ held-out validation MDL check & starvation handling).
  - Add CLI successor training workflow (e.g., `ecdc interleave-train` / `ecdc evolve`) accepting seed codecs and a training/validation corpus, outputting retrained successor `.ecdc` codecs and/or a deduplicated `.ecic` bundle.
- **Phase 5b — Soft EM (Follow-up):**
  - Extend `MarkovTrainer` to fractional weights `feed_symbols_weighted` driven by Boltzmann (`ThermoMixedCodec`) or forward-backward posteriors.
- **Deliverable:** Retrained successor codecs strictly reduce held-out bits/byte on mixed-regime benchmarks compared to both the seed bank and document-level EM retraining.

### Phase 6: Benchmarking, Evaluation & UI Integration
- **Benchmarks:** Evaluate across diverse mixed-regime workloads (Wikipedia `enwik9` articles with prose+infobox+markup, Markdown+code docs, multilingual text, structured logs+JSON):
  - Compare: Best Single Codec ($K=1$) vs. Fixed Interleaved vs. Jointly Optimized Interleaved vs. Thermodynamic Mixture (`.ecmc`) vs. Symbol-Level EM Successor Codecs.
  - Track: payload bits/byte, total SFX bytes, switching overhead, encode/decode throughput, and PCA regime dimensionality.
- **Optional Studio UI follow-up:** Visualize codec PCA scatter plot and symbol PC trajectories / segment overlays in `web/`.

---

## 6. Resolved Design Decisions

1. **SFX Multi-Codec Reference Strategy:** Emit **content-addressed, deduplicated sidecar `.ecic` bundles** whenever $K \ge 2$ wins (checking for an existing identical bundle before writing); keep $K = 1$ referencing the winning `.ecdc` directly.
2. **Default Context Policy:** **`Lockstep`** is the default across cost accumulation, optimization, SFX emission, and EM training, with `ResumeOwn` and `ResetPerSegment` available via flag.
3. **Database Export Granularity:** **Summary-only by default** (per-codec stats + PCA summary + selected scheme); full per-symbol encoding databases (`.ecdb` / CSV / JSONL) and full PC trajectories are **opt-in on request**.
4. **Hard vs. Soft EM:** Start Phase 5a with **Hard EM** (Viterbi attribution matching `.ecic` decoding); add **Soft EM** (Boltzmann / forward-backward fractional weights) as Phase 5b.
5. **LZ77 Layering:** Arrange **LZ77 on an orthogonal front-end layer**—only when LZ77 falls through to a literal does it invoke the scheduled-interleave encoder (while `Lockstep` Markov contexts still advance across matched symbols).

