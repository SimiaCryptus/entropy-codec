# Entropy Codec

> **Turn the hidden statistical patterns in your text into a custom shorthand — one that compresses data, highlights surprises, and can even keep sorted lists in exact alphabetical order.**

Most compression tools are black boxes: you feed in a file, get back a smaller scrambled blob, and cannot inspect or sort it until you unpack the whole thing. **Entropy Codec** takes a different approach. It learns the statistical rhythm of a body of text — which characters, words, or tokens tend to follow which — and compiles that knowledge into a compact, reversible, and inspectable codec you can run directly in your web browser at [ecdc.cognotik.com](https://ecdc.cognotik.com/) with no account and no installation.

---

## The Big Idea

Language and structured data are full of predictable patterns. In English, the letter `q` is almost always followed by `u`, and `th` is usually followed by `e` or `a`. In JSON logs, field names and punctuation repeat in tight, regular sequences.

Entropy Codec uses those patterns in two ways at once:

1. **As a custom compressor.** Expected symbols get very short bit patterns (sometimes just a bit or two, or fractional bits with arithmetic and range coding), while rare or unexpected symbols get longer ones. Because prefix-free codes ensure no short code is ever the beginning of a longer one, the decoder reads them back unambiguously without separators.
2. **As an information-theoretic microscope.** Every symbol's compressed bit length is a direct measure of how surprising it was to the model. Familiar phrases shrink down to a few bits; typos, foreign words, schema drift, or sudden bursts of noise stand out immediately.

### Context Matters (Markov Models)

A simple frequency table only knows that `e` is common and `z` is rare. Entropy Codec goes further by training an **$n$-gram Markov model** — a compact state machine that looks at the last one, two, or more symbols before deciding which probability table to use next. Because both the encoder and decoder track the exact same recent history, they stay in lockstep automatically with zero extra overhead.

### Compression That Preserves Alphabetical Order

Ordinarily, compressing a list of names, URLs, or database keys destroys their sort order: `"apple"` and `"apricot"` might end up nowhere near each other once compressed.

Entropy Codec supports **sort-preserving alphabetic codes** (using the **Garsia-Wachs** and **Gilbert-Moore** algorithms alongside **Canonical Huffman**, **Arithmetic**, and **Range** coding). With sort-preservation enabled, if one piece of text comes before another alphabetically, its compressed bitstream comes before the other's compressed bitstream as well:

- You can sort, binary-search, or range-scan compressed keys directly without decompressing them first.
- Because the Markov context is shared along any common prefix, order preservation holds even with multi-symbol context models and variable-length keys.

---

## What You See: The Entropy Codec Studio

Opening [Entropy Codec Studio](https://ecdc.cognotik.com/) gives you three integrated workspaces running entirely in your browser via WebAssembly (with an optional local native server for maximum speed):

- **Codec Library** — Browse prebuilt Markov and neural `.ecdc` models across languages, code, and structured data, explore interactive Pareto frontiers and cross-entropy matrices, and load any model straight into the workbench.
- **Wiki Explorer** — Open compressed Wikipedia `.ecar` or `.ecdc.tar` archives directly in the browser via zero-copy `File.slice()` random access, compare codecs per article with Pareto plots and bit-length histograms, and train custom contrastive codecs.
- **Utility Workbench** — A nine-tab interactive lab for training and inspecting custom codecs:
  1. **Train & Inspect** — Start with a built-in preset (**English**, **JSON**, or **Multilingual UTF-8**), paste your own sample, or load a file from disk. Pick the Markov order, alphabet (Bytes, UTF-8, Byte-BPE tokens, or Words), coding strategy (Garsia-Wachs, Canonical Huffman, Fuzzy Huffman, Gilbert-Moore, Arithmetic, Range, or Neural), optional LZ77 sliding window, and framing mode.
  2. **Encode / Decode** — Compress plaintext into Hex or order-preserving Sorted Base64, verify exact lossless round-trips, and inspect an **Encoded Token Bit-Length Histogram** (exportable as SVG, TXT, or JSON).
  3. **Entropy & Surprisal** — Measure empirical entropy, bits per symbol, coding redundancy, and compression ratio alongside a color-coded **Per-Symbol Surprisal Heatmap** where unexpected characters glow brighter.
  4. **Sort-Preservation** — Enter a list of keys and verify side by side that the encoded bytes preserve the exact original alphabetical rank — or switch to Huffman to see how standard optimal codes scramble the order.
  5. **Benchmark** — Run repeated encode and decode passes on your corpus to measure live throughput.
  6. **Generate** — Feed a uniform random bitstream into any trained decoder to sample synthetic text from the model's learned distribution.
  7. **Language Lab** — Train six compact European language codecs and classify arbitrary text by minimum cross-entropy bit cost, comparing winner vs. runner-up histograms.
  8. **Archive (`.ecar`)** — Pack files or folders into compact `.ecar` archives with entropy-coded filenames and zero 512-byte tar padding, or inspect and extract entries in-browser.
  9. **Multi-Codec Lab** — Load a bank of `.ecdc` models to run cross-codec PCA, optimize multi-regime interleaved codecs (`.ecic`) with orthogonal LZ77, and evolve specialist codecs via masked EM.

Any codec you train can be exported as a compact, portable **`.ecdc`** file and imported again later — or shared between the web Studio and the command-line tool.

---

## Brief Background

In 1952, David Huffman showed how to build optimal prefix-free codes from symbol frequencies. A few years later, Gilbert and Moore — and later Garsia and Wachs — solved a harder puzzle: how to build near-optimal and optimal prefix-free codes that also keep the alphabet in order. Meanwhile, Claude Shannon's work on Markov models of language showed how much predictability lives in just one or two characters of context.

Modern general-purpose compressors (like ZIP, Gzip, or Zstd) are built to shrink large files all at once using sliding windows. That works great for big archives, but it is a poor fit when you want to compress thousands of short, independent strings (like database keys or log lines), keep them sortable, or inspect exactly why each character cost the bits it did.

Entropy Codec brings those classical ideas together into a single, self-contained, zero-dependency engine — fast enough for real workloads, yet transparent enough to explore visually in a browser tab.

---

## Why It Is Interesting

- **Order-preserving compression is rare and surprisingly useful.** Watching `"the"`, `"the quick"`, and `"the quick brown"` shrink to compact hex bytes while keeping their exact alphabetical rank makes an abstract theorem immediately tangible.
- **Compression doubles as a detector.** Because a codec trained on English encodes English cheaply and German or French expensively, comparing encoded bit-length histograms across language codecs turns out to be a remarkably accurate, zero-neural-network language detector.
- **Surprisal becomes visible.** The heatmap lets you literally _see_ where a model is comfortable and where it gets caught off guard — whether that is a typo, a switch in language, or an anomalous burst in structured logs.
- **Train once, carry anywhere.** A compiled `.ecdc` model is a tiny, self-contained binary artifact that behaves identically in the browser, on the command line, and in native applications.

---

## Who Might Find It Useful

- **Students, educators, and curious readers** who want an interactive, hands-on way to understand Shannon entropy, Markov chains, Huffman coding, arithmetic coding, and order-preserving trees.
- **Database and storage engineers** exploring sort-preserving key compression for B-trees, LSM trees, search indexes, and compact prefix keys.
- **Analysts and researchers** who want to measure text predictability, surface unusual spans with surprisal heatmaps, or experiment with compression-based classification such as language detection.
- **Systems and embedded builders** looking for a compact, deterministic, zero-dependency codec that can train offline and run in constrained environments.

---

## Privacy & Offline Capability

- **100% Local-First**: Everything in the web Studio and Wiki Explorer runs locally inside your browser using WebAssembly (`ecdc.wasm`). Your text, corpora, and archives are never uploaded to a server.
- **Installable PWA**: Both the Entropy Codec Studio and the Wiki Explorer support Progressive Web App installation and offline caching, so you can train codecs, analyze text, and browse local `.ecar` archives completely offline.

---

## Explore & Go Deeper

- **Launch App**: [ecdc.cognotik.com](https://ecdc.cognotik.com/)
- **Narrated Demo Video Series**: [Guided Walkthroughs](https://tools.cognotik.com/tools/entropy-codec/demo/series/) — Six guided episodes covering training, round-trip encoding, surprisal heatmaps, sort-preserving keys, benchmarking, and language detection.
- **Source Code & Developer Docs**: [GitHub Repository](https://github.com/acharneski/entropy-codec) — Rust `#![no_std]` crate, CLI, C-ABI FFI, WASM bridge, [Model & Algorithm Spec](docs/model.md), [File Format Spec](docs/format.md), and [Embedding Guide](docs/embedding.md).
