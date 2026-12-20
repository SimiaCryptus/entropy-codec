# Use Cases & Applied Research Guide

Because `entropy-codec` (`ecdc`) separates **symbolization**, **probability modeling**, **redundancy matching**, **entropy coding**, **framing**, and **wire presentation** into composable strategy slots, it unlocks workflows that conventional block compressors (`gzip`, `zstd`, `bzip2`) cannot easily express.

This guide highlights the most interesting and practical use cases—each mapped to its underlying strategy composition, empirical results from this repository, and runnable commands.

---

## 1. Sort-Preserving Compressed Database Keys & Secondary Indexes

**Why it's useful**: Standard compression destroys lexicographical ordering, forcing databases and key-value stores (B-trees, LSM-trees, RocksDB, SQLite, S3 prefix listings) to store keys uncompressed or decompress every key during range scans. `entropy-codec` compresses variable-length keys while preserving **exact** unsigned lexicographical order:
$$x <_{\text{lex}} y \iff \text{encode}(x) <_{\text{lex}} \text{encode}(y)$$

- **Strategy Composition**:
  - `AlphabetKind::Bytes` or `AlphabetKind::Utf8`
  - `MarkovModel` (order `1..=2`)
  - `CodeStrategy::GarsiaWachs` (fastest table-driven decode), `GilbertMoore`, `Range`, or `Arithmetic` (tightest ratio) — **with LZ77 disabled**
  - `Framing::EosDelimited` (ensures `prefix < prefix + suffix` for variable-length keys)
  - `OutputFormat::Binary` (for byte-keyed stores) or `OutputFormat::SortedBase64` (for URL-safe / SQL `VARCHAR` / JSON string keys)
- **Empirical Evidence**: On 56-byte structured keys (`benches/perf_suite.rs`), a trained Markov codec achieves **4.43× compression** while `deflate-L6` _expands_ the keys to **0.87×** and `bzip2-L9` expands them to **0.59×**.
- **Try It**:
  ```bash
  ecdc train keys.txt -o keys.ecdc --order 2 --sort-preserving
  printf 'user:alice' | ecdc encode --codec keys.ecdc -f sorted-base64
  printf 'user:bob'   | ecdc encode --codec keys.ecdc -f sorted-base64
  ```
  Also interactively demonstrable in **Studio UI → Tab 4: Sort-Preservation**.

---

## 2. Micro-Payload & High-Fanout Record Compression

**Why it's useful**: General-purpose stream compressors pay a heavy per-message cold-start tax (stream headers, Huffman/FSE tables, empty sliding windows). On 50 B–1 KiB payloads—such as telemetry events, JSON API responses, log lines, URLs, postal addresses, or Wikipedia stubs—block compressors either expand the data or achieve poor ratios.

By training a domain `.ecdc` codec once and sharing it across millions of records, per-record model overhead drops to **zero bytes** (in `LengthDeclared` framing).

- **Strategy Composition**:
  - `AlphabetKind::Bytes` (or `Words` for word-heavy prose/JSON)
  - `MarkovModel` (order `2..=4`)
  - `CodeStrategy::Range` or `CanonicalHuffman`
  - Optional `Lz77Config` (cost-aware gating automatically skips unprofitable matches on tiny payloads while capturing repeats on larger ones)
  - `Framing::LengthDeclared` (when the container stores record length) or `Framing::EosDelimited`
- **Empirical Evidence**:
  - **256-byte JSON records**: `9.37×` (Markov `k=2` Range + LZ77) vs. `1.83×` (`deflate-L6`) and `1.34×` (`bzip2-L9`).
  - **Wikipedia `< 256 B` redirects/micro-stubs**: `4.00×` (specialized `cluster-redirects-range`) vs. `1.01×` (`deflate-L6`) and `0.76×` (`bzip2-L9`).

---

## 3. Random-Access Per-Document Archives (`.ecar` + `.sfx` + MDL Codec Banks)

**Why it's interesting**: Archiving hundreds of thousands of small documents (like an entire Wikipedia dump) forces a painful trade-off in traditional tools:

- **Solid archives** (`.tar.bz2`, `.tar.zst`) compress well across files, but destroy $O(1)$ random access.
- **Per-file compression inside POSIX `tar`** preserves random access, but `tar`'s 512-byte headers + 512-byte block padding add **~768–835 bytes of overhead per file** (~50% bloat on 1.1 KB compressed blobs).

`entropy-codec` solves both halves simultaneously:

1. **MDL Codec Bank**: Trains a small shared bank of specialized `.ecdc` codecs via Cross-Entropy EM (redirects, stubs, prose, tables, non-Latin) plus a raw fallback, picking the minimum-size codec per article.
2. **Self-Extracting `.sfx` Blobs**: Each article can be emitted as an executable `#!` file that decompresses itself to `stdout` when run—and `ecdc train` natively decodes `.sfx` files in-process for iterative retraining without uncompressed staging space.
3. **`.ecar` Container**: Replaces `tar` with zero-padding LEB128 record framing and an **embedded filename `.ecdc` codec** trained on the archive's path corpus.

- **Empirical Evidence** (`experiments/wikipedia-encoder/README.md`, 300 held-out articles, 8.78 MB):
  - **Optimal 12-codec `ecdc` bank**: **3.14×** (2.551 bits/byte) with 100% lossless round-trip verification—beating per-article `deflate-L6` (`2.81×`) across _every_ size bucket from `< 256 B` to `> 64 KiB` and beating `bzip2-L9` on every bucket under 64 KiB.
- **Browser Random Access**: Dragging `enwik9.ecar` onto `web/wiki/` reads only the embedded filename codec and record headers via zero-copy `File.slice()` and decompresses articles on demand in `ecdc.wasm`.

---

## 4. Zero-Training Classification, Language Identification & Corpus Clustering

**Why it's interesting**: By Shannon's source coding theorem, the bit length assigned to a document $x$ by a codec trained on domain $c$ is its empirical cross-entropy $H(x, P_c) \approx -\log_2 P_c(x)$. Therefore, **minimum-bit compression is equivalent to Maximum Likelihood / Minimum Description Length classification**—with zero gradient descent, zero feature engineering, and transparent per-byte attribution:
$$\hat{c}(x) = \arg\min_{c \in \mathcal{C}} \operatorname{bits}(x; c)$$

- **Strategy Composition**:
  - A bank of domain- or language-specific `.ecdc` codecs (Markov `k=1..2`, `Arithmetic` / `Range` / `CanonicalHuffman`)
  - `evaluate_codec_bytes` / `kl_divergence_bytes` (or the Cross-Entropy Matrix in `library/cross-entropy.html`)
- **Empirical Evidence** (`experiments/language-detection/results.json`, 6 European languages: EN, ES, FR, DE, IT, PT):
  - Order-0 Huffman: `80.0%` accuracy (`0.057` bits/byte margin, `1.5 KB` model)
  - Order-0 Arithmetic: `93.3%` accuracy (`0.083` bits/byte margin, `1.8 KB` model)
  - Order-1 Huffman/Arithmetic: `96.7%` accuracy (`0.146–0.150` bits/byte margin)
  - **Order-2 Huffman & Arithmetic**: **100.0% accuracy** (`30/30`, `0.214–0.221` bits/byte margin)
- **Interactive Discovery Workflow**: In the Wiki Reader's **Custom Codec Workshop**, users can curate a "shopping list" of articles, train a prototype `.ecdc` codec in-browser, stream-scan the archive to discover other articles with low cross-entropy under that codec, and iteratively retrain—turning compression into an interactive corpus-clustering engine.

---

## 5. Anomaly Detection, Forensics & Per-Symbol Surprisal Profiling

**Why it's useful**: Aggregate compression ratio hides _where_ a document deviates from an expected distribution. `entropy-codec` exposes exact per-symbol self-information $-\log_2 P(s_i \mid c_i)$ (`trace_surprisal`, `trace_word_surprisal`) and `BitLengthHistogram` distributions (exportable as JSON, ASCII text, or SVG).

- **Applications**:
  - **Data quality & schema drift**: Highlighting malformed JSON fields, encoding corruption, or unexpected delimiters in log pipelines.
  - **Code-switching & injection detection**: Spotting foreign-language passages, obfuscated payloads, or embedded base64/binary blobs inside prose or source code.
  - **Model diagnostics**: Comparing `BitLengthHistogram` shapes across codecs to see whether poor compression stems from a long tail of high-surprisal OOV symbols or diffuse mid-entropy distributions.
- **Try It**:
  ```bash
  ecdc analyze --codec model.ecdc sample.txt --surprisal
  ```
  Also visualized as an interactive token-by-token heatmap in **Studio UI → Tab 3: Entropy & Surprisal**.

---

## 6. Heterogeneous Multi-Regime Streams via Cyclic Interleaved Codecs (`.ecic`)

**Why it's interesting**: Real-world files frequently alternate between distinct statistical regimes—Markdown prose with fenced Rust/JSON code blocks, Wikipedia articles with MediaWiki infoboxes and citations, or bilingual transcripts. A single codec must dilute its distributions across regimes.

`InterleavedCodec` composes $K \ge 2$ compatible codecs into a single cyclic stream ($C_0 \to C_1 \to \dots \to C_{K-1} \to C_0 \dots$):

- For $K = 2$, switching costs **zero codec-ID bits**.
- An offline **Viterbi DP** (or bounded-lookahead streaming hysteresis encoder) switches _only_ when the competing codec's cumulative bit savings exceed the framing overhead, guaranteeing it **never loses** to its best single constituent codec by more than one length prefix.
- `InterleaveContextPolicy::Lockstep` keeps inactive Markov models warm across switches with zero side-channel bits.

- **Try It**:
  ```bash
  ecdc interleave-build prose.ecdc code.ecdc -o hybrid.ecic
  ecdc interleave-trace --codec hybrid.ecic mixed_doc.md
  ecdc interleave-encode --codec hybrid.ecic mixed_doc.md -o mixed_doc.enc
  ecdc interleave-decode --codec hybrid.ecic mixed_doc.enc -o mixed_doc.dec
  ```

---

## 7. Compression–Generation Duality: Exact Sampling from Codecs

**Why it's interesting**: Lossless entropy coding is a bijection between typical symbol sequences and nearly uniform random bitstreams. Running an entropy **decoder** in reverse—feeding it uniform random bits—samples **exact synthetic sequences** from the codec's learned conditional distribution $P(s_i \mid c_i)$:

- Useful for **qualitative model inspection**: Immediately see what an order-1 vs. order-4 Markov model, a `Words` dictionary model, or a `Neural` self-attention model actually captured (and where it overfits or forgets).
- Useful for **synthetic test data & fuzzing**: Generate realistic domain-shaped payloads (JSON, URLs, DNA, emails, prose) directly from a compact `.ecdc` file with exact tracking of `bits_consumed` and `hit_eos`.
- **Try It**:
  ```bash
  ecdc generate --codec model.ecdc --symbols 256 --seed 42
  ```
  Also available interactively in **Studio UI → Tab 6: Generate**.

---

## 8. LLM Token-Stream Compression & Prefix-Code Transcoding

**Why it's useful**: Modern AI pipelines store and transmit large sequences of discrete token IDs (prompt caches, evaluation traces, synthetic datasets, tokenized corpora). Detokenizing to UTF-8 and running `gzip` wastes compute and loses token-boundary statistics.

- **Strategy Composition**:
  - `AlphabetKind::Tokens { vocab_size }` with built-in `no_std` `ByteBpeTokenizer` (or any external tokenizer IDs)
  - `MarkovModel` or `NeuralModel` over token IDs + `Range` / `Arithmetic` / `CanonicalHuffman`
  - Direct static prefix-code transcoding via `Transcoder<Src, Dst>` (`ByteCode`, `Utf8Code`, `FixedWidthCode`, `VarIntCode`, `StaticPrefixCode`) without intermediate allocations.

---

## 9. Bit-Bias Obfuscation & Uniform-Bitstream Experiments (`FuzzyHuffman`)

**Why it's interesting**: Standard Canonical Huffman assigns all-zero or low-weight prefixes to the shortest (most frequent) codewords, creating a strong statistical bias in the `0`/`1` bit distribution and predictable codeword structure.

`CodeStrategy::FuzzyHuffman` preserves exact Package-Merge optimal codeword lengths while using a deterministic `SplitMix64` PRNG (`fuzzy_seed`) to randomize `0`/`1` branch polarity at every internal tree node:

- **Zero compression-ratio penalty** compared to `CanonicalHuffman`.
- **Same $O(1)$ table-driven decode speed**.
- Useful for studying bitstream uniformity, traffic-analysis resistance, or keyed/seeded prefix-code obfuscation experiments.

---

## 10. Reproducible Rate–Distortion–Speed Research Laboratory

**Why it's useful**: Most compression research tools require heavy C++/Python toolchains, GPU dependencies, or non-portable `libm` calls. `entropy-codec` ships a self-contained, deterministic research bench:

- **184 pre-trained codecs** in `library/` spanning 10+ domains (English, French, German, Spanish, Rust, JavaScript, JSON, CSV, HTML, Markdown, DNA, URLs, Email, Postal, UTF-8), 4 alphabets, 7 coding strategies, and both Markov and Neural architectures.
- **Interactive Pareto Front Explorer** (`library/pareto.html`) and **Cross-Entropy Matrix** (`library/cross-entropy.html`) for comparing compression ratio, model size, and throughput across the entire strategy space.
- **Portable Execution**: Every experiment runs identically via `ecdc bench` / `cargo bench --bench perf_suite`, C-ABI FFI (`libentropy_codec.so`), and browser WebAssembly (`ecdc.wasm`).

---

## Related Documentation

- [Composable Strategy Architecture & Research Reference](composable-architecture.md)
- [Low-Level Math, Tables & `.ecdc` Wire Spec](architecture.md)
- [CLI Reference (`ecdc`)](cli.md)
- [Rust, HTTP Server & WebAssembly API Reference](api.md)
- [Optimal Per-Article Wikipedia Encoder Blueprint](wikipedia-encoder.md)
