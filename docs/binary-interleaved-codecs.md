# Feature Design: Binary Interleaved Codecs

> **Status:** Proposal / Feature Idea  
> **Scope:** Core library (`entropy-codec`), CLI (`ecdc`), and analysis/visualization tooling

---

## 1. Overview & Motivation

Real-world documents are rarely statistically homogeneous. A single file or stream frequently alternates between distinct regimes:

- **Wikipedia articles**: natural-language prose interleaved with MediaWiki markup, infobox tables, templates, citations, and URLs.
- **Technical documentation**: Markdown prose interleaved with fenced source-code blocks (Rust, JavaScript, JSON, shell).
- **Multilingual / code-switched text**: passages alternating between two or more languages.
- **Domain-specific payloads**: specialized content (e.g., DNA, logs, postal addresses, structured records) embedded inside general prose.

Today, `entropy-codec` selects a single `CompiledCodec` per document or archive entry. When a document mixes regimes, a single codec must either dilute its probability distributions across all regimes (raising cross-entropy) or allocate a much larger Markov state space.

**Binary Interleaved Codecs** solve this by composing **two codecs** $(C_0, C_1)$ that share the **same input tokenizer / symbol alphabet** into a single composite codec. Rather than tagging every block with an explicit codec ID, the encoder uses a **length-prefixed cyclic encoding scheme** ($C_0 \to C_1 \to C_0 \to C_1 \to \dots$) and emits a switch **only when the competing codec is strictly more efficient** after accounting for framing overhead.

The same mechanism generalizes naturally to $K > 2$ codecs arranged in a **fixed cyclic progression** ($C_0 \to C_1 \to \dots \to C_{K-1} \to C_0 \to \dots$), using zero-length segments to skip non-winning codecs in the cycle.

---

## 2. Core Design

### 2.1 Shared Input Tokenizer Requirement

All constituent codecs $C_0, C_1, \dots, C_{K-1}$ must operate over the **same input tokenizer and symbol alphabet** (`AlphabetKind`):

| `AlphabetKind`          | Shared Tokenization Requirement                                                                                                                          |
| ----------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `Bytes`                 | Automatically compatible (raw byte stream `0..=255`).                                                                                                    |
| `Utf8`                  | Automatically compatible (Unicode scalar value stream `0..=0x10FFFF`).                                                                                   |
| `Tokens { vocab_size }` | Must share the same `vocab_size` and `Tokenizer` (e.g., identical `ByteBpeTokenizer` merge table).                                                       |
| `Words { vocab_size }`  | Must share the same word segmentation (`segment_words`); if word dictionaries differ, segment lengths still count raw prefix-free word tokens uniformly. |

Sharing the input tokenizer guarantees three properties:

1. **1-to-1 symbol alignment**: Every input position $i \in [0, N)$ corresponds to the exact same symbol $s_i$ in every codec, enabling direct per-symbol bit-cost comparison.
2. **Unambiguous segment boundaries**: Segment lengths $L_j$ are measured in **symbol count**, so the decoder knows the exact symbol at which control transfers from $C_{j \bmod K}$ to $C_{(j+1) \bmod K}$.
3. **Optional lockstep context tracking**: Because all codecs observe the same symbol stream, inactive codecs can optionally advance their Markov state (and LZ77 window) over decoded symbols with zero side-channel bits (see [Section 5](#5-context--state-management-across-switches)).

---

### 2.2 Length-Prefixed Cyclic Framing

The encoded stream is a sequence of segments $j = 0, 1, 2, \dots$, where segment $j$ is implicitly assigned to codec:

$$k(j) = j \bmod K$$

Each segment consists of a **prefix-free length prefix** $L_j \in \mathbb{Z}_{\ge 0}$ followed by the encoded payload of $L_j$ symbols produced by $C_{k(j)}$:

```text
┌──────────┬─────────────────────┬──────────┬─────────────────────┬──────────┬─────
│  len L₀  │  L₀ symbols via C₀  │  len L₁  │  L₁ symbols via C₁  │  len L₂  │ ...
└──────────┴─────────────────────┴──────────┴─────────────────────┴──────────┴─────
```

#### Binary Case ($K = 2$)

In the binary case, codecs strictly alternate $C_0 \to C_1 \to C_0 \to C_1 \to \dots$:

- **Zero codec-ID bits**: Switching from $C_0$ to $C_1$ (or $C_1$ to $C_0$) requires **no explicit selector bit**. The alternation is implicit in the segment index.
- **Starting on $C_1$**: If $C_1$ is more efficient at the start of the stream, segment $j = 0$ simply emits $L_0 = 0$ (zero symbols for $C_0$), immediately handing control to $C_1$ for segment $j = 1$.
- **Non-zero subsequent segments**: For $j \ge 1$ in `Framing::LengthDeclared` mode, $L_j$ is always $\ge 1$ (emitting $L_j = 0$ would return to the same codec, which is strictly worse than extending the previous segment). Thus, segments $j \ge 1$ can encode $(L_j - 1)$ to save code space, or reserve $L_j = 0$ as an explicit **End-Of-Stream** marker in `Framing::EosDelimited` mode.

```mermaid
stateDiagram-v2
    [*] --> C0 : j = 0
    C0 --> C1 : emit (L₀ ≥ 0, payload₀)
    C1 --> C0 : emit (L₁ ≥ 1, payload₁)
    C0 --> [*] : LengthDeclared (ΣL = N) or EosDelimited (Lⱼ = 0)
    C1 --> [*] : LengthDeclared (ΣL = N) or EosDelimited (Lⱼ = 0)
```

#### Generalized $K$-Way Cyclic Progression ($K > 2$)

With $K$ codecs in a fixed cyclic order $[C_0, C_1, \dots, C_{K-1}]$:

- After segment $j$ (codec $C_k$), the next segment belongs to $C_{(k+1) \bmod K}$.
- To jump from codec $C_k$ to any other target codec $C_{k'}$ ($k' \ne k$), the encoder emits $d$ consecutive **zero-length segments** (`len = 0`) for the skipped codecs, where:
  $$d = (k' - k - 1) \bmod K \in \{0, 1, \dots, K - 2\}$$
- **Termination**:
  - In `Framing::LengthDeclared` mode (total symbol count $N$ known externally), decoding stops as soon as $\sum_j L_j = N$.
  - In `Framing::EosDelimited` mode, emitting $K$ consecutive zero-length segments (a full empty cycle, which can never occur in valid non-empty data) unambiguously signals **End-Of-Stream** without requiring an inner `EOS` codeword inside every segment.

---

### 2.3 Length-Prefix Coding

Because `entropy-codec` operates at the bit level, the length prefix $L_j$ should itself be a compact **bit-level prefix-free integer code** rather than a byte-aligned integer:

| Scheme                            | Cost of $L = 0$ (skip)         | Cost of $L \ge 1$                               | Notes                                                                                                                                     |
| --------------------------------- | ------------------------------ | ----------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------- |
| **1-bit skip + Exp-Golomb ($k$)** | **1 bit** (`0`)                | `1` + Exp-Golomb$_k(L - 1)$                     | Optimal when $K > 2$ skips occur; tuning $k$ (e.g. $k = 3$ or $k = 4$) matches typical segment lengths ($16\text{–}256$ symbols) tightly. |
| **Elias Gamma / Delta**           | 1 bit (with leading zero flag) | $2\lfloor\log_2 L\rfloor + 2$ bits              | Parameter-free, good across wide length ranges.                                                                                           |
| **Tiered Unary + Extra Bits**     | 1 bit                          | Matches `lz77.rs` length coding (`3..17` bits)  | Reuses existing bit-level prefix-free integer machinery in `entropy-codec`.                                                               |
| **LEB128 (`VarIntCode`)**         | 8 bits                         | $8 \cdot \lceil \text{bits}(L) / 7 \rceil$ bits | Simpler for byte-aligned framing, but higher switching threshold.                                                                         |

With **1-bit skip + Exp-Golomb ($k = 4$)**, a typical segment of $L = 32$ symbols costs only $1 + 7 = 8$ bits of framing overhead, and skipping a codec in a $K > 2$ cycle costs just **1 bit**.

---

## 3. Encoder Decision Algorithm ("Emit Only When the Winner Pays Off")

Switching codecs naively whenever $C_1$ beats $C_0$ on a single symbol would waste bits on length-prefix overhead. The encoder must emit a switch **only when the winning codec's cumulative bit savings exceed the switching cost**.

Let $w_k(i)$ be the exact bit cost of encoding symbol $s_i$ under codec $C_k$, and let $\text{cost}_{\text{switch}}(k \to k', L)$ be the framing overhead of starting a segment of length $L$ on codec $C_{k'}$ after codec $C_k$:

$$\text{cost}_{\text{switch}}(k \to k', L) = \underbrace{\big((k' - k - 1) \bmod K\big) \cdot b_{\text{skip}}}_{\text{cyclic skip bits (0 when } K=2\text{)}} + \underbrace{b_{\text{len}}(L)}_{\text{length-prefix bits}} + \underbrace{b_{\text{flush}}(k)}_{\text{coder flush (0 for prefix-free)}}$$

Two complementary encoding strategies fit different latency/memory budgets:

### 3.1 Exact / Near-Optimal Offline Segmentation (Viterbi DP)

For batch encoding (e.g., archiving Wikipedia articles or compressing files), dynamic programming finds the globally optimal codec assignment in $O(N \cdot K)$ time:

1. **Surprisal / Bit-Cost Pass**: Compute $w_k(i)$ for each symbol $i \in [0, N)$ and each codec $k \in \{0, \dots, K-1\}$.
2. **Viterbi Recurrence**: Using a representative switch penalty $\lambda$ (e.g., $b_{\text{len}}(\bar{L}) + b_{\text{flush}}$):
   $$\text{dp}[i][k] = w_k(i) + \min_{p \in \{0, \dots, K-1\}} \Big(\text{dp}[i-1][p] + \mathbb{1}[p \ne k] \cdot \big(\lambda + d(p \to k) \cdot b_{\text{skip}}\big)\Big)$$
   where $d(p \to k) = (k - p - 1) \bmod K$.
3. **Backtrack & Coalesce**: Recover the optimal codec sequence $(k_0, k_1, \dots, k_{N-1})$ and group maximal contiguous runs into segments $(k_j, L_j)$.
4. **Exact Cost Verification Pass** _(optional)_: Because $b_{\text{len}}(L)$ varies slightly with $L$, perform a single greedy merge pass over adjacent segments—if merging a short segment into its neighbor reduces the _exact_ bit count (including actual `BitWriter` output and skip bits), merge them.
5. **Single-Codec Guarantee**: Compare the final interleaved bit length against encoding the entire stream as a single segment on the best single codec ($\min_k \big(k \cdot b_{\text{skip}} + b_{\text{len}}(N) + \sum_i w_k(i)\big)$). The interleaved encoder can never lose to its best constituent codec by more than the single-segment length prefix.

### 3.2 Streaming / Bounded-Lookahead Hysteresis Encoder

For streaming or memory-bounded encoding, a single-pass lookahead encoder runs in $O(N \cdot K)$ time and $O(W)$ memory (for lookahead window $W$):

1. Maintain the currently active codec $a$ and a lookahead buffer of pending symbols $B$.
2. For each incoming symbol $s_i$, compute $w_k(i)$ across all $K$ codecs and accumulate the **net advantage** of each candidate codec $b \ne a$ over $a$:
   $$\Delta_{a \to b}(t) = \sum_{r = t_{\text{split}}}^{t} \big(w_a(r) - w_b(r)\big)$$
   Resetting $t_{\text{split}}$ whenever $\Delta_{a \to b} \le 0$ (standard Kadane-style running maximum).
3. **Commit Trigger**: If any candidate $b$ reaches:
   $$\Delta_{a \to b}(t) > \text{cost}_{\text{switch}}(a \to b, \text{len})$$
   then $b$ has provably beaten $a$ by more than the switching overhead:
   - Emit symbols in $B$ before $t_{\text{split}}$ using codec $a$.
   - Advance the cyclic progression from $a$ to $b$ (emitting $d(a \to b)$ zero-length skips if $K > 2$).
   - Set $a \leftarrow b$ and continue from $t_{\text{split}}$.
4. When the buffer reaches capacity $W$ without a trigger, flush the oldest prefix of $B$ using the active codec $a$.

This guarantees that the encoder **only switches when the winning codec demonstrably wins**, preventing oscillation on noisy or ambiguous boundaries.

---

## 4. Scaling Beyond $K = 2$: Cyclic Progression Trade-Offs

The fixed cyclic progression is what eliminates per-segment codec-ID tags. Analyzing its overhead as $K$ grows shows where it excels and where it hits diminishing returns:

| Codec Count ($K$) | Skip Bits per Switch (1-bit zero) | Expected Skip Bits (uniform transitions) | Explicit Fixed Tag Cost ($\lceil \log_2 K \rceil$) | Advantage of Cyclic                     |
| ----------------- | --------------------------------- | ---------------------------------------- | -------------------------------------------------- | --------------------------------------- |
| **$K = 2$**       | **0 bits** (always)               | **0.0 bits**                             | 1 bit                                              | **Strictly better** (-1 bit/switch)     |
| **$K = 3$**       | 0 or 1 bit                        | **0.5 bits**                             | 2 bits                                             | **Strictly better** (-1.5 bits/switch)  |
| **$K = 4$**       | 0, 1, or 2 bits                   | **1.0 bit**                              | 2 bits                                             | **Better** (-1.0 bit/switch)            |
| **$K = 5$**       | 0–3 bits                          | **1.5 bits**                             | 3 bits                                             | **Better** (-1.5 bits/switch)           |
| **$K = 8$**       | 0–6 bits                          | **3.0 bits**                             | 3 bits                                             | Roughly break-even (depends on order)   |
| **$K > 8$**       | 0–$(K-2)$ bits                    | $(K-2)/2$ bits                           | $\lceil \log_2 K \rceil$ bits                      | Explicit or Huffman-coded codec IDs win |

### Ordering the Cycle for $K > 2$

When $K \ge 3$, the fixed cyclic order matters. If the stream frequently transitions from $C_A \to C_B$ (e.g., `Prose → Markup → Code → Prose`), placing $C_B$ immediately after $C_A$ in the cycle makes that transition cost **0 skip bits**.

- **Recommended sweet spot**: $K = 2$ (binary interleaving, zero skip overhead) through $K \approx 4\text{–}6$ with a transition-ordered cycle.
- **Large codec banks** ($K > 8$): Keep per-document selection (as in `.ecar`) or use an explicit entropy-coded codec selector rather than linear zero-length skipping.

---

## 5. Context & State Management Across Switches

When control switches from $C_a$ to $C_b$ at symbol index $i$, how should $C_b$'s internal Markov (or neural / LZ77) state be initialized? Three policies are possible, trading off compression ratio against decode speed:

| Policy                                    | Behavior on Inactive Codecs                                                                                   | Compression                                                                                       | Decode Cost                                                           | Compatibility                               |
| ----------------------------------------- | ------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------- | ------------------------------------------- |
| **`Lockstep`** _(recommended for Markov)_ | Every decoded symbol $s_i$ advances `next_state(state_k, s_i)` for **all** $K$ codecs, even inactive ones.    | **Best**: when $C_b$ takes over, it already has warm $n$-gram context from the preceding symbols. | Tiny overhead: $K - 1$ integer table lookups per symbol.              | Any Markov codecs (and shared LZ77 window). |
| **`ResumeOwn`**                           | Each codec freezes its state while inactive and resumes from its own last state when it becomes active again. | Good when regimes are self-contained (e.g., resuming a JSON block after an English interruption). | Zero work on inactive codecs.                                         | All codec types (Markov, Neural, Adaptive). |
| **`ResetPerSegment`**                     | Each segment starts from root state `0`.                                                                      | Slightly worse on short segments (cold start per switch).                                         | Zero work on inactive codecs; enables random-access segment decoding. | All codec types.                            |

> **Note on Lockstep & Determinism:** Because `CompiledCodec`'s Markov transitions (`next_state(state, sym)`) depend strictly on already-decoded symbols, `Lockstep` mode keeps encoder and decoder in exact synchronization with **zero side-channel bits**.

---

## 6. Interaction with `entropy-codec` Backends & Features

### 6.1 Prefix-Free Backends (`CanonicalHuffman`, `FuzzyHuffman`, `GarsiaWachs`, `GilbertMoore`)

Prefix-free codecs compose **seamlessly** in a single continuous `BitWriter` / `BitReader`:

- Length prefixes and symbol codewords are packed back-to-back at the bit level with **zero byte-alignment padding** and **zero coder flush overhead** ($b_{\text{flush}} = 0$).
- Both codecs can even use **different prefix-free strategies** (e.g., `CanonicalHuffman` for prose + `GarsiaWachs` or different Markov order for markup) as long as they share the same `AlphabetKind`.

### 6.2 Arithmetic, Range, and Neural Backends

Arithmetic/Range coders maintain fractional interval state (`low`, `high`/`range`):

- **Option A — Shared Range/Arithmetic Engine _(zero flush cost)_**: Because all $K$ codecs use the same underlying range/arithmetic coder, the interleaved codec can own a single `RangeEncoder` / `BitArithEncoder` and swap which codec's quantized CDF table is queried at each segment boundary! Length prefixes can also be coded via the same engine (using a fixed geometric/Exp-Golomb bit probability model). This eliminates flush overhead completely ($b_{\text{flush}} = 0$).
- **Option B — Independent Segment Flush**: Each segment flushes its range/arithmetic coder to a byte boundary before the next length prefix. Simpler to implement and allows mixing a prefix-free codec with a range/neural codec, at the cost of $b_{\text{flush}} \approx 16\text{–}32$ bits per switch (which the DP/hysteresis encoder automatically accounts for).

### 6.3 Integrated LZ77 Sliding Window

If one or both codecs enable `Lz77Config`, a shared decoded-symbol history buffer allows backreferences to cross segment boundaries cleanly (e.g., a repeated identifier appearing in both prose and code). Alternatively, each codec maintains its own LZ77 configuration while referencing the single decoded output buffer.

### 6.4 Sort Preservation

Because segment boundaries and length prefixes depend on downstream symbol costs, interleaved encoding is **not lexicographically sort-preserving** (`is_sort_preserving() == false`), even if all constituent codecs use `GarsiaWachs` or `GilbertMoore`.

---

## 7. Proposed API, CLI & Serialization

### 7.1 Rust Library API (`entropy-codec`)

```rust
/// Context-tracking policy across interleaved codec switches.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InterleaveContextPolicy {
    /// Advance all codecs' Markov states on every symbol (warm handoffs).
    Lockstep,
    /// Freeze inactive codecs' states until their next turn.
    ResumeOwn,
    /// Reset the active codec to state 0 at each segment boundary.
    ResetPerSegment,
}

/// Configuration for an interleaved composite codec.
#[derive(Debug, Clone)]
pub struct InterleavedConfig {
    pub framing: Framing,
    pub context_policy: InterleaveContextPolicy,
    /// Exp-Golomb order k for segment length prefixes (default: 4).
    pub length_golomb_k: u8,
    /// Lookahead window for streaming encoder (`None` = full-buffer Viterbi DP).
    pub lookahead_window: Option<usize>,
}

/// A composite codec cycling through K >= 2 compatible codecs.
pub struct InterleavedCodec {
    codecs: Vec<CompiledCodec>,
    config: InterleavedConfig,
}

impl InterleavedCodec {
    /// Validates that `codecs.len() >= 2` and all share the same `AlphabetKind`
    /// (and compatible tokenization).
    pub fn new(
        codecs: Vec<CompiledCodec>,
        config: InterleavedConfig,
    ) -> Result<Self, CodecError>;

    pub fn encode_bytes(&self, input: &[u8]) -> Result<Vec<u8>, CodecError>;
    pub fn decode_bytes(&self, encoded: &[u8], expected_len: usize) -> Result<Vec<u8>, CodecError>;
    pub fn encode_bytes_eos(&self, input: &[u8]) -> Result<Vec<u8>, CodecError>;
    pub fn decode_bytes_eos(&self, encoded: &[u8]) -> Result<Vec<u8>, CodecError>;

    /// Returns per-segment attribution (codec_index, symbol_start, symbol_len, bits)
    /// for analysis and UI visualization.
    pub fn trace_segments(&self, input: &[u8]) -> Result<Vec<InterleavedSegment>, CodecError>;
}
```

### 7.2 Serialization Format

Two lightweight options for persisting an `InterleavedCodec`:

1. **Composite `.ecdc` wrapper (or `.ecic` magic `"ECIC"`)**:
   - Header: `magic` (`"ECIC"`), `version` (`u8`), `flags` (framing + context policy), `length_golomb_k` (`u8`), `num_codecs` (`u8`, $K \ge 2$).
   - Body: $K$ length-prefixed `.ecdc` blobs in cyclic order $C_0 \dots C_{K-1}$.
   - Trailer: IEEE 802.3 `crc32` over all preceding bytes.
2. **External references**: CLI commands can also accept multiple `.ecdc` paths directly without pre-bundling them.

### 7.3 CLI Surface (`ecdc`)

```bash
# Bundle two (or more) compatible codecs into a cyclic interleaved codec
ecdc interleave-build \
  --codecs library/markov-english-o6-range/markov-english-o6-range.ecdc \
           library/markov-rust-words-arith/markov-rust-words-arith.ecdc \
  --context lockstep \
  -o english-rust.ecic

# Encode / decode directly with two codecs on the fly
ecdc encode --interleave prose.ecdc,markup.ecdc input.txt -o output.bin
ecdc decode --interleave prose.ecdc,markup.ecdc output.bin -o restored.txt

# Inspect which codec won each span of a document
ecdc trace --interleave prose.ecdc,markup.ecdc article.wiki
```

---

## 8. Analysis & Visualization Opportunities

Beyond raw compression gains, `trace_segments()` produces an exact **regime segmentation** of any input document:

- **Inline color-coded spans** in the web UI (e.g., highlighting Wikipedia prose in blue and infobox/template markup in amber, or Markdown prose vs. code blocks).
- **Per-codec share & savings metrics**: percentage of symbols owned by each codec, total switches, framing overhead in bits, and net bits saved over the best single codec.
- **Pareto front integration**: plotting interleaved pairs alongside standalone codecs to measure whether two small specialized codecs (e.g., $2 \times 256$ states) outperform a single large monolithic codec ($4096$ states) at a smaller combined model footprint.

---

## 9. Open Questions & Future Work

1. **Joint / EM Training of Interleaved Pairs**: Given an unlabeled mixed corpus, start with two seed codecs (or random partitions), run Viterbi segmentation to assign each span to the winning codec, retrain $C_0$ and $C_1$ on their respective winning spans, and iterate (Expectation-Maximization) until convergence.
2. **Mixed-Backend Interleaving**: Whether to prioritize prefix-free-only continuous bitstreams first (Phase 1), then add shared-engine Range/Arithmetic interleaving (Phase 2) so range codecs also enjoy zero-flush switching.
3. **Adaptive Length-Prefix Tuning**: Choosing `length_golomb_k` automatically per stream (e.g., stored in a 3-bit stream header) vs. fixing it in `InterleavedConfig`.
4. **Word-Alphabet Dictionary Alignment**: When interleaving two `AlphabetKind::Words` codecs with different vocabularies, both still segment raw bytes identically via `segment_words`, so segment lengths remain well-defined; `Lockstep` mode simply looks up each decoded word slice in the inactive codec's own `WordDictionary` (falling back to `OOV_WORD_SYM`).
