# Model & Algorithm Specification

This document specifies the mathematical model, information-theoretic invariants, and core algorithms of **Entropy Codec** independently of implementation language or user interface.

---

## 1. Domain Model & Entities

### 1.1 Generalized Prefix-Free Code Mapping

Entropy Codec models lossless compression as a **stateful compressive mapping between prefix-free codes** over an ordered symbol alphabet $\Sigma \subseteq \mathbb{Z}_{\ge 0}$:

```mermaid
flowchart LR
    Src["Source Bitstream (Code A)"] -->|Decode| Sym["Symbol Stream (s0, s1, ..., sn-1)"]
    Sym -->|Context Transition| State["Markov State c_i"]
    State -->|Probability Model| Coder["Entropy Coder (Code B)"]
    Sym -->|Symbol s_i| Coder
    Coder -->|Emit Bits| Dst["Target Bitstream (Code B)"]
```

A **prefix-free code** over $\Sigma$ is an injective map $C : \Sigma \to \{0, 1\}^+$ such that for all distinct $a, b \in \Sigma$, $C(a)$ is not a prefix of $C(b)$. Every finite valid code satisfies the **Kraft–McMillan inequality**:

$$\sum_{s \in \Sigma} 2^{-|C(s)|} \le 1$$

Supported source alphabets:

- **Bytes**: $\Sigma = \{0, 1, \dots, 255\}$, fixed 8-bit codewords.
- **Unicode Scalar Values (UTF-8)**: $\Sigma = [0, \text{0x10FFFF}] \setminus [\text{0xD800}, \text{0xDFFF}]$, variable 1–4 byte prefix-free, order-preserving codewords.
- **Token IDs**: $\Sigma = \{0, 1, \dots, V - 1\}$ (e.g., byte-level BPE vocabularies), fixed-width $\lceil \log_2 V \rceil$-bit big-endian codewords.
- **Prefix-Free Words**: $\mathcal{W} = \{ W^k D \mid 0 \le k < 32 \} \cup \{ W^{32} \}$ where $W$ is word-body bytes and $D = \{0..255\} \setminus W$ is delimiters. Because $W \cap D = \emptyset$, $\mathcal{W}$ is prefix-free. Frequent words are mapped to dictionary IDs $0 \dots V-1$; out-of-vocabulary words fall back to an explicit `Escape` leaf plus a self-delimiting raw word frame.

### 1.2 Stream Framing Modes

Two mutually exclusive framing invariants govern stream termination:

1. **Length-Declared**: The decoder receives the exact symbol count $N$ out-of-band. No end-of-stream (`EOS`) symbol is allocated in any codebook, eliminating per-symbol probability dilution.
2. **EOS-Delimited**: A distinguished sentinel $\bot = \text{EOS}$ is added to every state's alphabet with strict ordering $\bot < s$ for all $s \in \Sigma$. Streams are self-delimiting and support variable-length sort-preserving keys.

---

## 2. $n$-Gram Markov State Machine

### 2.1 State Graph & Pruning

An order-$k$ Markov model ($n = k + 1$, $k \ge 0$) maintains a finite set of suffix contexts $\mathcal{S} \subseteq \Sigma^{\le k}$:

- **Root state** $c_0 = \varepsilon$ (empty context) is always present in $\mathcal{S}$.
- Up to $M - 1$ non-empty contexts observed at least $\tau_{\min}$ times in the training corpus are retained in descending frequency order, yielding $|\mathcal{S}| \le M$.

### 2.2 Deterministic Lockstep Transitions

Given current state $c \in \mathcal{S}$ and emitted symbol $s \in \Sigma$, the transition function $\delta : \mathcal{S} \times \Sigma \to \mathcal{S}$ selects the **longest suffix** of $c \cdot s$ (length $\le k$) that exists in $\mathcal{S}$:

$$\delta(c, s) = \arg\max_{\substack{u \in \mathcal{S} \\ u \text{ is a suffix of } c \cdot s}} |u|$$

```mermaid
stateDiagram-v2
    [*] --> Root: start (c0 = empty)
    Root --> C1: emit s0 (if [s0] in S)
    Root --> Root: emit s0 (otherwise)
    C1 --> C2: emit s1 (if [s0,s1] in S)
    C1 --> C1b: emit s1 (longest suffix in S)
    C2 --> Root: emit s_i (no suffix in S)
```

**Lockstep Invariant**: Because $\delta(c_i, s_i)$ depends strictly on symbols already emitted before index $i + 1$, encoder and decoder compute identical state sequences $(c_0, c_1, \dots, c_n)$ with zero side-channel state bits.

### 2.3 Probability Estimation & Smoothing

Each state $c \in \mathcal{S}$ defines a strictly positive probability distribution $q(\cdot \mid c)$ over $\Sigma$ (plus $\bot$ when EOS-delimited, and `Match` when LZ77 is enabled) so that every valid input symbol is encodable:

- **Laplace ($\alpha$-smoothing)**: Adds pseudo-count $\alpha > 0$ to every symbol (or unseen interval gap):
  $$q(s \mid c) = \frac{\text{count}(c, s) + \alpha}{\sum_{s'} (\text{count}(c, s') + \alpha)}$$
- **Witten–Bell Interpolation**: Allocates escape weight proportional to the number of distinct symbols $u(c)$ observed in state $c$, recursively interpolating with the longest proper suffix backoff state $b(c) \in \mathcal{S}$ down to root $c_0$:
  $$\lambda(c) = \frac{N(c)}{N(c) + u(c)}, \qquad q(s \mid c) = \lambda(c)\,\hat{p}(s \mid c) + (1 - \lambda(c))\,q(s \mid b(c))$$
- **Escape-Backoff**: Retains observed symbol counts and allocates explicit probability mass to an `Escape` or unseen-interval leaf for unobserved symbols.

---

## 3. Entropy Coding Algorithms

Given a state's discrete weight vector $w = (w_0, w_1, \dots, w_{m-1})$ with $w_i > 0$ over ordered leaves $L_0 < L_1 < \dots < L_{m-1}$, Entropy Codec compiles one of the following coding strategies:

### 3.1 Length-Limited Canonical Huffman (Package-Merge)

- **Objective**: Minimize expected codeword length $\sum_{i=0}^{m-1} w_i \ell_i$ subject to $\sum_i 2^{-\ell_i} \le 1$ and $\ell_i \le L_{\max}$ (default $L_{\max} = 15$, up to $24$).
- **Algorithm**: Exact Larmore–Hirschberg **Package-Merge** constructs $L_{\max}$ sorted lists of items/packages, pairs adjacent items at each level, and counts symbol occurrences in the lowest $2m - 2$ items of the top list to obtain optimal lengths $\ell_i$.
- **Canonical Assignment**: Leaves are sorted by $(\ell_i, i)$ and assigned contiguous MSB-first binary codewords.
- **Complexity**: $O(m L_{\max})$ time and space.
- **Order Preservation**: No (sorting by length permutes leaf order).

### 3.2 Garsia–Wachs Optimal Alphabetic Binary Tree

- **Objective**: Minimize $\sum_{i=0}^{m-1} w_i \ell_i$ over all **order-preserving** (alphabetic) binary prefix-free trees where the left-to-right leaf order equals $L_0 < L_1 < \dots < L_{m-1}$.
- **Algorithm**:
  1. **Combination Phase**: Repeatedly locate the leftmost triple $(w_{k-1}, w_k, w_{k+1})$ with $w_{k-1} \le w_{k+1}$, merge $(w_{k-1}, w_k)$ into a combined node of weight $W = w_{k-1} + w_k$, and re-insert $W$ immediately to the right of the nearest preceding element $\ge W$ (or at index 0).
  2. **Depth Extraction**: Read leaf depths $\ell_0, \dots, \ell_{m-1}$ from the resulting tree.
  3. **Alphabetic Reconstruction**: Assign exact MSB-first alphabetic codewords from $(\ell_0, \dots, \ell_{m-1})$ via a linear stack pass — preserving both optimality and leaf order.
- **Depth Limiting**: If $\max_i \ell_i > L_{\max}$, a deterministic binary search over a minimum weight floor $w_{\min}$ raises tail weights until $\max_i \ell_i \le L_{\max}$ while maintaining tree realizability.
- **Complexity**: $O(m \log m)$ time, $O(m)$ space.
- **Redundancy**: Strictly optimal among alphabetic trees; within at most $1$ bit of unrestricted Huffman and $< 2$ bits of Shannon entropy $H(w)$.

### 3.3 Gilbert–Moore Alphabetic Code

- **Algorithm**: Using exact integer fixed-point cumulative probabilities $F_i = \sum_{j < i} p_j$ and midpoint $m_i = F_i + p_i / 2$, assign codeword length:
  $$\ell_i = \left\lceil -\log_2 \frac{p_i}{2} \right\rceil = \lceil -\log_2 p_i \rceil + 1$$
  and take the top $\ell_i$ binary fraction bits of $m_i$.
- **Complexity**: $O(m)$ time and space (single linear pass, pure integer `u128` arithmetic).
- **Redundancy**: Expected length $< H(w) + 2$ bits/symbol.

### 3.4 Fuzzy Huffman

- **Algorithm**: Computes optimal length-limited Huffman lengths $\ell_i$, then assigns left/right branch polarities using a seeded deterministic PRNG per internal node.
- **Properties**: Preserves exact optimal codeword lengths and prefix-freeness while removing deterministic canonical bit-bias patterns.

### 3.5 Arithmetic & Range Coding

- **Model**: Maps the entire symbol sequence to a single sub-interval $[L, H) \subseteq [0, 1)$ by recursively subdividing the current range proportionally to quantized cumulative distribution function (CDF) intervals $[C(s_i \mid c_i), C(s_i + 1 \mid c_i))$ in fixed-point integer precision ($2^{B}$ total frequency, $B \in [12, 16]$).
- **Bit Cost**: Approaches the exact cross-entropy $\sum_i -\log_2 q(s_i \mid c_i)$ without the per-symbol integer bit rounding penalty of Huffman/alphabetic trees.
- **Range Variant**: Renormalizes byte-at-a-time instead of bit-at-a-time for significantly higher throughput at a negligible fraction of a bit overhead.
- **Order Preservation**: Because leaves are ordered monotonically in the CDF and interval subdivision is monotonic, both Arithmetic and Range coding are **sort-preserving** when LZ77 is disabled.

### 3.6 Deterministic Autoregressive Neural Predictor

- **Model**: A small fixed-architecture neural network (1–3 residual MLP layers with optional causal multi-head self-attention over a bounded context window) outputs logits over the symbol vocabulary, converted to a quantized CDF and coded via the arithmetic coder.
- **Determinism**: Uses fixed-seed initialization and deterministic floating-point / quantized evaluation so encoder and decoder produce identical CDFs bit-for-bit across platforms.

---

## 4. Lexicographical Sort-Preservation Theorem

**Theorem**: Let $\mathcal{M}$ be a deterministic Markov model over ordered alphabet $\Sigma$ with `EOS` sentinel $\bot < s\ \forall s \in \Sigma$, using an order-preserving leaf coder (Garsia–Wachs, Gilbert–Moore, Arithmetic, or Range) with LZ77 disabled. Then for all finite sequences $x, y \in \Sigma^*$:

$$x <_{\text{lex}} y \iff \text{encode}_{\text{EOS}}(x) <_{\text{lex}} \text{encode}_{\text{EOS}}(y)$$

**Proof**:

1. Since $x \ne y$, let $p = s_0 \dots s_{j-1}$ be their longest common prefix, and let $x_j, y_j \in \Sigma \cup \{\bot\}$ be the first position where they differ (treating the end of a shorter prefix string as $\bot$). By definition of lexicographical order, $x_j < y_j$.
2. Starting at root state $c_0$, both $x$ and $y$ emit identical symbols $s_0, \dots, s_{j-1}$, produce identical output bit prefixes, and arrive at the **exact same Markov state** $c_j$.
3. At state $c_j$, both $x_j$ and $y_j$ are encoded under the same order-preserving code $C_{c_j}$. Because $x_j < y_j$, $C_{c_j}(x_j) <_{\text{lex}} C_{c_j}(y_j)$ and neither is a prefix of the other (or their arithmetic sub-intervals are strictly disjoint with $H(x_j) \le L(y_j)$).
4. Consequently, the MSB-first output bitstreams diverge at the first differing bit with $0 < 1$, unaffected by any subsequent symbols or trailing zero-padding bits required for byte alignment. $\square$

### Sparse Alphabet Extension (UTF-8 & Large Vocabularies)

For large alphabets (such as $1{,}114{,}112$ Unicode scalar values), the domain $[0, S_{\max}]$ is partitioned into frequent symbols interleaved with maximal contiguous **unseen intervals** $[a_r, b_r]$ in strictly ascending order:

- Each frequent symbol and each unseen interval becomes a leaf in the alphabetic tree.
- An unseen symbol $s \in [a_r, b_r]$ emits the interval's alphabetic codeword followed by $(s - a_r)$ in $\lceil \log_2(b_r - a_r + 1) \rceil$ big-endian bits.
- Because both the interval prefix and the fixed-width big-endian offset are monotonic in $s$, exact lexicographical order is preserved across the entire domain with compact per-state codebooks.

---

## 5. Integrated LZ77 Sliding-Window Transform

Sub-byte entropy bitstreams break byte alignment and make identical plaintext substrings encode differently under different contexts, rendering post-hoc byte-level LZ77 (`deflate`) ineffective. Entropy Codec optionally integrates LZ77 **ahead of the entropy coder**:

1. **Inline Sentinel**: Each Markov state reserves a `Match` leaf (~3% probability mass, costing $< 0.05$ bits/symbol on non-repetitive data).
2. **Cost-Aware Decision**: At position $i$, a candidate backreference $(\text{len}, \text{dist})$ is emitted if and only if:
   $$\text{bits}(\text{Match} \mid c_i) + \text{bits}(\text{len}) + \text{bits}(\text{dist}) < \sum_{t=0}^{\text{len}-1} \text{bits}(s_{i+t} \mid c_{i+t})$$
   ensuring short payloads never suffer net expansion from unprofitable matches.
3. **State Lockstep**: After encoding or decoding a match of length $L$, both encoder and decoder advance the Markov state over all $L$ matched symbols so subsequent literals retain full context.
4. **Trade-Off**: Backreferences depend on prior stream positions, so enabling LZ77 disables lexicographical sort preservation.

---

## 6. Information-Theoretic Metrics

For a sequence $x = (s_0, \dots, s_{n-1})$ evaluated under a compiled codec with state sequence $(c_0, \dots, c_{n-1})$:

- **Per-Symbol Surprisal**: $I(s_i \mid c_i) = -\log_2 q(s_i \mid c_i)$ (or actual emitted codeword length $\ell(s_i \mid c_i)$ in prefix-free modes).
- **Mean Cross-Entropy (Bits per Symbol)**:
  $$H(P, Q) = \frac{1}{n} \sum_{i=0}^{n-1} \ell(s_i \mid c_i)$$
- **Empirical $k$-th Order Entropy**: $H_k(x)$ computed directly from the sequence's own $n$-gram counts.
- **Coding Redundancy**: $R = H(P, Q) - H_k(x) \ge 0$ (for in-domain data), quantifying the combined cost of model mismatch and integer codeword quantization.
- **Minimum Cross-Entropy Classification**: Given a bank of codecs $\{Q_1, \dots, Q_M\}$ trained on distinct corpora (e.g., languages), the predicted class is $\arg\min_m \sum_i \ell_{Q_m}(s_i \mid c_i)$.

---

## 7. Trade-Offs & Non-Goals

| Dimension                      | Design Choice                                                                                               | Trade-Off / Non-Goal                                                                                                                                           |
| :----------------------------- | :---------------------------------------------------------------------------------------------------------- | :------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Static Pre-Trained Models**  | Train once on representative corpora; share compact `.ecdc` across millions of tiny records.                | Unlike streaming adaptive compressors (`zstd`/`gzip`), out-of-distribution inputs incur higher cross-entropy until a matching codec is trained or interleaved. |
| **Sort Preservation**          | Alphabetic trees + deterministic Markov transitions + `EOS` framing.                                        | Incompatible with LZ77 backreferences and length-limited Canonical Huffman.                                                                                    |
| **Determinism & `#![no_std]`** | Pure integer arithmetic for all prefix-free, arithmetic, and range coders; deterministic neural evaluation. | Avoids platform-dependent floating-point drift at the cost of explicit fixed-point scaling.                                                                    |
| **Zero-Dependency Core**       | No external runtime libraries or SIMD intrinsics required.                                                  | Maximizes portability (WASM, embedded, C FFI) while achieving >100 MB/s decode via multi-bit root+subtable lookup tables.                                      |
