# Designing a Robust, Optimal Per-Article Wikipedia Encoder with `entropy-codec`

This guide describes how to architect and implement a production-grade **Wikipedia article-blob encoder** that seeks the **minimum-size lossless encoding for every individual article** while preserving fast $O(1)$ per-article random access.

---

## 1. Why Wikipedia Article Blobs Are Hard (and Why `entropy-codec` Fits)

A full Wikipedia dump (e.g., `enwiki-latest-pages-articles-multistream.xml.bz2`, ~7M articles, ~90+ GiB uncompressed wikitext) has two properties that break conventional compressors:

1. **Extreme size skew**:
   - Millions of **redirects and stubs** are 60–600 bytes. General-purpose block compressors (`deflate`, `bzip2`, `zstd` without a trained dictionary) emit per-stream headers and cold-start tables that often _expand_ small blobs (e.g., `0.87×` on 56B keys).
   - Featured articles, discographies, and election tables reach **50 KiB – 1 MiB+** with heavy long-range repetition (`{{cite web|...}}`, table rows, repeated links). Pure Markov models without a sliding window miss these long-range repeats.
2. **Extreme domain heterogeneity**:
   - Plain English prose, infobox key-value markup, citation templates, `<math>` LaTeX, chemical/taxonomic tables, source code, URLs, and non-Latin scripts (CJK, Cyrillic, Arabic, Greek, IPA) have wildly different symbol and $n$-gram distributions.

**Core idea**: Instead of compressing every article with one generic algorithm or sacrificing random access by concatenating articles into solid blocks, maintain a **shared bank of specialized `.ecdc` codecs** $\mathcal{C} = \{c_1, \dots, c_M\}$ — spanning pure Markov, integrated **LZ77 + Markov**, **Words**, **BPE**, and **Range/Huffman** — and select the **globally optimal codec per article blob** under a Minimum Description Length (MDL) objective.

---

## 2. Objective Function (Minimum Description Length)

For a corpus of $N$ article blobs $X = \{x_1, \dots, x_N\}$ and a shared codec bank $\mathcal{C} = \{c_1, \dots, c_M\}$:

$$\mathcal{L}(X, \mathcal{C}) = \underbrace{\sum_{c \in \mathcal{C}} \operatorname{size}_{\text{ecdc}}(c)}_{\text{Shared codec bank}} \;+\; \sum_{i=1}^{N} \min_{c \in \mathcal{C} \cup \{\text{raw}\}} \Big( \operatorname{overhead}(c) + \operatorname{encoded\_bytes}(x_i; c) \Big)$$

- Across $N \approx 7 \times 10^6$ articles, even a 64-codec bank totaling 25 MiB amortizes to **< 4 bytes per article** — while saving tens to hundreds of bytes on small stubs and tens of kilobytes on large articles.
- Including an explicit **`raw` (identity)** fallback in the candidate set guarantees **strict non-expansion**: no adversarial or incompressible article ever grows by more than its 1–2 byte selector header.

---

## 3. System Architecture

```text
Wikipedia XML Dump (.xml.bz2)
        │
        ▼
┌─────────────────────────────────┐
│ 1. Streaming XML Article Parser │  (yields (page_id, title, wikitext_bytes))
└────────────────┬────────────────┘
                 │
        ┌────────┴───────────────────────────────┐
        ▼ (Offline / Periodic)                   ▼ (Parallel Workers, Arc<CodecBank>)
┌─────────────────────────────────┐    ┌──────────────────────────────────────────┐
│ 2. EM Codec Bank Trainer        │    │ 3. Two-Stage Per-Article Optimizer       │
│  • Stratified sample (1–5%)     │    │  • Stage A: Size/script gate + fast      │
│  • E-step: assign by min bits   │───▶│    prefix surprisal probe (top-K)        │
│  • M-step: retrain .ecdc per    │    │  • Stage B: Exact encode competition     │
│    cluster (re-reads .sfx!)     │    │    across top-K + raw fallback           │
│  • Split high-redundancy /      │    │  • Mandatory round-trip / hash verify    │
│    prune low-ROI codecs         │    └──────────────────┬───────────────────────┘
└─────────────────────────────────┘                       │
                                           ┌──────────────┴──────────────┐
                                           ▼                             ▼
                               ┌──────────────────────┐     ┌─────────────────────────┐
                               │ Layout A: .sfx Tree  │     │ Layout B: Packed Store  │
                               │ (Zero-metadata #!    │     │ (Length-declared blobs  │
                               │  files -> stdout)    │     │  + sort-preserving      │
                               │                      │     │  compressed title index)│
                               └──────────────────────┘     └─────────────────────────┘
```

---

## 4. Designing the Candidate Codec Bank ($\mathcal{C}$)

A strong initial codec bank covers the **size × domain × strategy** Pareto frontier:

| Tier / Cluster                  | Typical Blob Size | Recommended `entropy-codec` Configuration                                                           | Why It Wins                                                                                         |
| ------------------------------- | ----------------- | --------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------- |
| **Redirects & Micro-Stubs**     | `30 B – 512 B`    | `Bytes`, `order=2..3`, `Range` or `CanonicalHuffman`, **no LZ77**                                   | Zero LZ77 match-leaf overhead; pre-trained `#REDIRECT [[...]]` and stub templates compress `4–10×`. |
| **Short Articles & Disambig**   | `512 B – 4 KiB`   | `Bytes`, `order=2`, `Range` + `Lz77Config::small_window(4096)` (plus non-LZ77 `Range`)              | Cost-aware LZ77 skips unprofitable matches while catching repeated `[[...]]` links.                 |
| **Standard Prose Articles**     | `4 KiB – 64 KiB`  | `Bytes`, `order=2`, `Range+LZ77` and `Huffman+LZ77` (`window=32768`, `min_match=4`, `lazy=true`)    | Combines 32 KiB sliding-window backreferences with conditional Markov literal coding.               |
| **Large / Citation-Heavy**      | `> 64 KiB`        | `Bytes`, `order=2`, `Range+LZ77` (`window=65536`, `max_match=512`, `max_chain=64`)                  | Captures long-range repeated `{{cite web}}`, `<ref>`, and table templates across 64 KiB.            |
| **Word-Rich Prose**             | `2 KiB – 64 KiB`  | `Words` (`--alphabet words --word-vocab 4096 --order 1 --lz77`)                                     | Frequent English/wikicode words become single symbols; LZ77 catches repeated phrases.               |
| **Infoboxes, Tables & Lists**   | Any               | `Bytes`, `order=2..3`, `Huffman+LZ77` / `Range+LZ77` trained specifically on table/infobox articles | Exploits rigid `\| field =` and `\|-` column syntax.                                                |
| **Multilingual / Non-Latin**    | Any               | `Utf8`, `order=1..2`, `Range+LZ77` (`min_match=3`)                                                  | Operates on Unicode scalar values instead of fragmented UTF-8 continuation bytes.                   |
| **Math, Code & Chemistry**      | Any               | `Bytes`, `order=2`, `Range+LZ77` trained on `<math>`, `<syntaxhighlight>`, and formula articles     | Specialized transition tables for LaTeX/code tokens.                                                |
| **Sort-Preserving Title Index** | `10 B – 120 B`    | `Bytes` or `Utf8`, `order=2`, `GarsiaWachs` + `EosDelimited`, **no LZ77**                           | Preserves exact lexicographical order for binary search / B-tree lookups on compressed titles.      |
| **Raw Fallback**                | Any               | Uncompressed identity (`codec_id = 0`)                                                              | Hard upper bound on worst-case size.                                                                |

> **Tip on Framing**:
>
> - Use `Framing::LengthDeclared` in a packed blob store (where `raw_len` is stored in the index) to eliminate EOS codeword overhead on every article.
> - Use `Framing::EosDelimited` for standalone self-extracting `.sfx` files so each file is completely self-delimiting.

---

## 5. Iterative Codec Specialization (Cross-Entropy EM / K-Means)

Rather than hand-tuning clusters once, refine the codec bank iteratively on a stratified sample (e.g., 100k–250k articles):

1. **Initialize** $M$ seed codecs (e.g., 8–16 domain/size presets).
2. **E-Step (Minimum-Bit Assignment)**:
   - For each sampled article $x_i$, evaluate every codec $c \in \mathcal{C}$ and assign $x_i$ to:
     $$z_i = \arg\min_{c \in \mathcal{C}} \operatorname{encoded\_bytes}(x_i; c)$$
   - Because `entropy-codec` bit lengths equal cross-entropy $H(x_i, P_c)$, this partitions Wikipedia into **information-theoretically coherent clusters** automatically (separating redirects, disambiguation pages, taxonomy stubs, biographies, sports tables, math articles, and foreign-language excerpts without manual regex rules).
3. **M-Step (Retrain Codecs per Cluster)**:
   - Retrain each codec $c_k$ strictly on its assigned cluster $\{x_i : z_i = k\}$ using `MarkovTrainer` + `CompiledCodec::compile`.
   - When operating on an existing `.sfx` directory tree, `ecdc train` natively decodes `.sfx` inputs **in-process**, so retraining requires zero uncompressed staging disk space:
     ```bash
     ecdc train cluster_07/*.sfx -o codecs/c07_v2.ecdc --order 2 --range --lz77 --lz77-window 32768
     ```
4. **Split & Prune (MDL Control)**:
   - **Split**: Find the cluster with the highest mean `redundancy_bits` (from `evaluate_codec_bytes`) or bimodal article lengths; split it into two child clusters (e.g., by median length or top-surprisal half) and train two new codecs.
   - **Prune**: For each codec $c_k$, compute its **net MDL contribution** — the extra bytes that would be spent if all its assigned articles fell back to their second-best codec minus `size_ecdc(c_k)`. Drop any codec with negative net savings.
5. **Converge**: Repeat for 3–5 rounds until total corpus MDL decreases by `< 0.1%`.

---

## 6. Fast, Robust Per-Article Optimal Encoding

Testing 32–64 codecs with full LZ77 lazy encoding on every article would be slow. A **two-stage pruned search** achieves **99.9%+ of brute-force optimality at 5–10× higher throughput**:

### Stage A: Cheap Filtering & Surprisal Probing

1. **Deterministic structural gate**:
   - If `blob.len() < 128`: restrict candidates to non-LZ77 codecs + `raw`.
   - If non-ASCII byte ratio `> 15%`: prioritize `Utf8` codecs alongside byte codecs.
   - Always include at least one `Huffman+LZ77` and one `Range+LZ77` codec for `blob.len() >= 256`.
2. **Fast prefix probe (optional for large banks $M > 12$)**:
   - Score each candidate on a deterministic slice (e.g., first 512 bytes + middle 512 bytes for articles `> 2 KiB`) using `evaluate_codec_bytes` (or fast greedy encoding) to rank candidates and keep the **top-$K$** (e.g., $K = 4$).

### Stage B: Exact Competition & Verification

For each of the top-$K$ candidates, run the actual encoder into a reusable thread-local scratch buffer (`encode_bytes_into` for zero heap allocations on the hot path!) and keep the winner with minimum `encoded.len()`:

```rust
use std::sync::Arc;
use entropy_codec::{CompiledCodec, CodecError};

pub struct CodecBank {
    pub codecs: Vec<(u16, String, Arc<CompiledCodec>)>,
}

pub struct BestEncoding {
    pub codec_id: u16, // 0 = raw uncompressed fallback
    pub bytes: Vec<u8>,
}

pub fn encode_optimal_blob(
    bank: &CodecBank,
    article: &[u8],
    scratch: &mut Vec<u8>,
    verify_buf: &mut Vec<u8>,
) -> Result<BestEncoding, CodecError> {
    // Baseline: raw uncompressed payload (guarantees non-expansion)
    let mut best_id: u16 = 0;
    let mut best_bytes: Vec<u8> = article.to_vec();

    // Ensure scratch buffer can hold worst-case encoded output
    let needed = article.len().saturating_mul(2).saturating_add(128);
    if scratch.len() < needed {
        scratch.resize(needed, 0);
    }

    for &(id, _, ref codec) in &bank.codecs {
        // Gate: skip LZ77 codecs on tiny stubs where backreferences cannot pay off
        if article.len() < 128 && codec.lz77().is_some() {
            continue;
        }
        if let Ok(n) = codec.encode_bytes_into(article, scratch) {
            if n < best_bytes.len() {
                best_id = id;
                best_bytes.clear();
                best_bytes.extend_from_slice(&scratch[..n]);
            }
        }
    }

    // Mandatory lossless verification before committing
    if best_id != 0 {
        let (_, _, ref winner) = bank.codecs.iter().find(|c| c.0 == best_id).unwrap();
        verify_buf.resize(article.len(), 0);
        winner.decode_bytes_into_exact(&best_bytes, verify_buf)?;
        assert_eq!(verify_buf.as_slice(), article, "lossless round-trip check failed");
    }

    Ok(BestEncoding {
        codec_id: best_id,
        bytes: best_bytes,
    })
}
```

> **Concurrency**: `CompiledCodec` is immutable after compilation and safe to share across threads via `Arc<CompiledCodec>`. Pair a bounded producer channel (XML dump reader) with `rayon` or a fixed worker thread pool where each worker owns its own `scratch` and `verify_buf` vectors.

---

## 7. Storage Layouts

### Layout A: Zero-Metadata Self-Extracting `.sfx` Directory Tree

Ideal for Git-like content stores, static object storage, or Unix toolchains where every article blob is directly inspectable and executable:

```bash
# Encode an article with its winning codec into an executable .sfx file
ecdc sfx --codec /opt/wiki-codecs/c07-prose-lz77.ecdc --env article.wiki -o articles/Al/Albert_Einstein.sfx

# Any user or script can read the article without knowing which codec won:
./articles/Al/Albert_Einstein.sfx | head -n 20

# Re-optimize later when a better codec bank is trained (in-process decode -> encode):
ecdc sfx --codec /opt/wiki-codecs/c14-v2.ecdc --env articles/Al/Albert_Einstein.sfx -o articles/Al/Albert_Einstein.sfx.tmp \
  && mv articles/Al/Albert_Einstein.sfx.tmp articles/Al/Albert_Einstein.sfx
```

- **Overhead**: ~65 bytes for the `#!` header line (negligible for medium/large articles; use Layout B if maximizing density on millions of 80-byte redirects).

### Layout B: Packed Random-Access Blob Store + Sort-Preserving Title Index

Ideal for maximum overall density (e.g., offline Wikipedia reader / ZIM alternative):

- **Data file (`articles.pack`)**: Concatenation of `(codec_id: u16, raw_len: u32, encoded_payload[enc_len])` using `Framing::LengthDeclared` (zero EOS overhead).
- **Index file (`titles.idx`)**:
  - Encode every article title with a **sort-preserving `GarsiaWachs` + `EosDelimited` codec** (no LZ77).
  - Because `title_a < title_b ⇔ encode(title_a) < encode(title_b)`, you can binary-search or prefix-scan (`"Albert_"`) directly on the compressed title keys to find `(pack_offset, enc_len)` in $O(\log N)$ without decompressing non-matching titles!
- **Codec bundle (`codecs/`)**: Store all `.ecdc` files (each protected by its built-in IEEE CRC-32 checksum) alongside a `manifest.json` mapping `codec_id -> filename + SHA-256`.

---

## 8. Robustness, Edge Cases & Production Safeguards

1. **Non-UTF-8 / Mixed Byte Safety**:
   - Before invoking a `Utf8`-alphabet codec, validate `std::str::from_utf8(article)`. If invalid, automatically skip `Utf8` candidates and fall back to `Bytes` codecs or `raw`.
2. **Oversized Articles (> 1 MiB)**:
   - Cap `scratch` growth or fall back to heap-backed `encode_bytes` for rare multi-megabyte list articles so worker threads don't permanently retain huge scratch allocations.
   - For articles `> 256 KiB`, `Huffman+LZ77` (fast greedy or default lazy) offers ~100+ MB/s decode while still achieving strong ratios.
3. **Atomic Writes & Resumable Checkpointing**:
   - Write each shard or `.sfx` file to `<path>.tmp` and `rename()` atomically.
   - Record completed `page_id` ranges in a checkpoint log so multi-hour full-dump runs resume cleanly after interruption.
4. **Integrity & Determinism**:
   - Every `.ecdc` file verifies its CRC-32 on `CompiledCodec::from_bytes`.
   - Pin seeds (`--fuzzy-seed`, `--nn-seed`) and sort training inputs deterministically so codec banks are reproducible bit-for-bit.
   - Verify a streaming SHA-256 over `(page_id, decoded_bytes)` against the source XML stream on a periodic audit pass.

---

## 9. Benchmarking & Evaluation Checklist

Track these metrics across every codec-bank iteration (using `ecdc analyze`, `ecdc bench`, and `cargo bench --bench perf_suite`):

- **True MDL Ratio**: `(total raw wikitext bytes) / (sum of encoded articles + index + all .ecdc files)`.
- **Per-Size-Bucket Ratio**: Separate ratios for `< 256 B`, `256 B – 2 KiB`, `2 KiB – 16 KiB`, `16 KiB – 64 KiB`, and `> 64 KiB` vs. per-article `deflate`, `zstd`, and `bzip2`.
- **Codec Utilization Histogram**: Win count and bytes saved per codec (guides EM splitting and pruning).
- **Random-Access Latency**: Median and p95 single-article lookup + decode latency (target `< 50 µs` for medium articles, `< 5 µs` for stubs).
- **Ingest Throughput**: End-to-end articles/sec and uncompressed MiB/s across all CPU cores.
