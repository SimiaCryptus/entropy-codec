# Entropy Codec — Consolidated Wikipedia-Centered Studio Plan

> **Goal:** Unify the four currently separate web experiences (**Utility Workbench**, **Wiki Explorer + Custom Codec Workshop**, **Line-Tree Explorer**, and **Codec Library**) into a single, cohesive, end-to-end story built around the **Wikipedia (`enwik9.ecar`)** dataset.

---

## 1. Vision & End-to-End Story

Today, `entropy-codec` has all the technical building blocks—a `#![no_std]` Markov/LZ77/Neural codec engine (`ecdc.wasm`), a 157,499-article compressed Wikipedia archive (`enwik9.ecar`), recursive MDL/PPM tree clustering with 3D BPB embeddings (`ecdc line-tree`), a contrastive Custom Codec Workshop (`web/wiki/`), and a 9-tab Utility Workbench (`web/index.html`)—but they live in disconnected pages with duplicated plumbing and synthetic demo datasets.

By consolidating around **one rich, real-world corpus (Wikipedia)**, the application tells a single continuous story:

1. **Discover structure without labels:** Open Wikipedia organized into an unsupervised **Entropy Tree** (Tree + Icicle hierarchy) where every branch and leaf is defined by a learned PPM Markov codec, with **3D PCA / t-SNE BPB embeddings** showing how articles separate in compression-rate space.
2. **Read & inspect under an information-theoretic microscope:** Click any cluster, exemplar, outlier, or 3D embedding point to read the decoded Wikipedia article in-browser via `ecdc.wasm`, inspect its **Pareto frontier**, **token bit-length histogram**, and **per-symbol surprisal heatmap**.
3. **Train your own specialist codec:** Seed Positive and Negative baskets from individual articles, search results, 3D embedding selections, or entire tree nodes; train a custom codec in `ecdc.wasm` (Markov, LZ77, sort-preserving alphabetic, or neural); stream-scan the archive to discover matching articles and iteratively refine it.
4. **Test & experiment in an integrated Codec Bench:** Take the **active custom codec** (or any tree-node / library codec) directly into a full workbench—round-trip **Encode/Decode** (Hex & Sorted Base64), **Surprisal Heatmaps**, **Sort-Preservation** on real Wikipedia titles, **Throughput Benchmarks**, **Generative Sampling** (hallucinating synthetic Wikipedia prose from random bits), **Topic/Language Classification**, **Multi-Codec Interleaving (`.ecic`)**, and **Archive Packing (`.ecar`)**.

```mermaid
flowchart LR
    Data["enwik9.ecar<br/>(157,499 Wikipedia articles)"] --> Offline["Offline Pipeline<br/>ecdc line-tree build + embed"]
    Offline --> Static["Static S3 / Local Bundle<br/>wiki/data/ + tree/ (.ltree, .ltmap, .ltemb, models/)"]
    Static --> Shell["Unified Entropy Codec Studio"]

    subgraph Shell["Unified Entropy Codec Studio (ecdc.wasm)"]
        direction TB
        Nav["Left Sidebar: Tree / Icicle + Search"]
        Nav --> Cluster["1. Cluster & 3D Embeddings<br/>(Articles, Exemplars, Outliers, PCA/t-SNE)"]
        Nav --> Reader["2. Article Reader<br/>(Rendered, Raw, Surprisal, Pareto, Histogram)"]
        Cluster <--> Lab["3. Custom Codec Lab<br/>(Pos/Neg Baskets, Train, Benefit Scanner)"]
        Reader <--> Lab
        Lab --> Bench["4. Codec Test Bench<br/>(Encode/Decode, Surprisal, Sort, Bench,<br/>Generate, Classify, Multi-Codec, .ecar)"]
    end
```

---

## 2. Dataset & Offline Data Pipeline (Wikipedia + Line-Tree)

### 2.1 Canonical Dataset: `enwik9.ecar`

We standardize on the existing `enwik9.ecar` archive already built and deployed by `deploy.sh`:
- **Archive size:** ~261 MiB (`enwik9.ecar`), containing **157,499** `.sfx` compressed Wikipedia articles under `articles/<prefix>/<Title>__<id>.sfx`, `redirects.json.sfx`, and 2 archive codecs (`codecs/opt-r1-t2-topic-0.ecdc`, `codecs/opt-r2-o6-s5.ecdc`).
- **Static hosting layout:** Already exploded to `s3://ecdc.cognotik.com/wiki/data/` with a gzipped `index.json` mapping row index `0 .. 157,498` to `[title, relPath, rawBytes, sfxBytes, codecId]`.

### 2.2 Zero-Duplication Alignment Between `line-tree` and `wiki/data/`

Standard `ecdc line-tree export` copies raw lines into `leaves/node-<id>.jsonl`. For 157,499 Wikipedia articles (~1 GiB uncompressed), duplicating raw wikitext into leaf JSONL files would bloat S3 storage and break the per-article `.sfx` decoding flow.

Instead, we align `line_id` **1-to-1 with the `index.json` article index (`0 .. N-1`)**:

1. **Deterministic single-line projection (offline only):**
   - A new script `scripts/build-wiki-tree.sh` unpacks `enwik9.ecar` (or reads an already-unpacked directory), iterates articles in the **exact sorted `index.json` order**, decodes each `.sfx` article with `ecdc`, and writes a temporary single-line-per-article file (`wiki-lines.txt`, one article per `\n`-delimited line: `<Title>\t<single-line-sanitized-wikitext>`, capped at e.g. 16–32 KiB per article during clustering/embedding so very long articles don't dominate memory).
   - Because line `i` in `wiki-lines.txt` corresponds to `index.json[i]`, every `line_id` in `tree.ltree.json`, `tree.ltmap`, and `embeddings/*.ltemb` is directly an **article ID**.
2. **Tree building & embedding generation:**
   - Run `ecdc line-tree index` on `wiki-lines.txt`.
   - Run `ecdc line-tree build` with:
     - `--extractor ascii-word` (or `unicode-word`)
     - `--order 3 --max-states 512` (keeps per-node `.ecdc` models compact, ~25–60 KiB each, so they load instantaneously in the browser)
     - `--target-nodes 128` (yields ~64 leaves—rich topic granularity while keeping `.ltemb` compact)
     - `--min-leaf-records 200 --merge-threshold 0.03`
     - `--map-out tree.ltmap` (external binary Euler-tour assignments + per-article BPB)
     - `--models-dir models/` and `--collections-dir collections/`
     - `--embeddings-out embeddings/leaves.ltemb --embed-max-line-bytes 4096`
   - Run `ecdc line-tree embed` against `collections/above-leaf-1` (and optionally `collections/depth-2`) to produce a coarser basis (`embeddings/above-leaf-1.ltemb`).
   - Run `ecdc line-tree probe` to record 5-fold CV split-predictability metrics in the build log / manifest.
3. **Wiki-Tree overlay output (`wiki/data/tree/`):**
   - No `leaves/*.jsonl` files are emitted. Instead, `wiki/data/tree/` contains only:

| Artifact | Est. Size (157k articles, ~64 leaves) | Browser Fetch Pattern |
|---|---:|---|
| `tree/manifest.json` | ~2 KiB | Fetched once on load |
| `tree/tree.ltree.json` | ~80–150 KiB (gzip ~25 KiB) | Fetched once on load (topology, node stats, `top_words`, exemplars, outliers) |
| `tree/tree.ltmap` | ~1.26 MiB (gzip ~600 KiB) | Fetched once or paged via HTTP `Range` (`u32` article IDs + `f32` BPB) |
| `tree/embeddings/leaves.ltemb` | ~40 MiB (at $K = 64$) | **HTTP `Range` (`206`) only** — browser fetches ~150–400 KiB per 3D view |
| `tree/embeddings/above-leaf-1.ltemb` | ~15–20 MiB (at $K \approx 24$) | **HTTP `Range` (`206`) only** — fast coarse basis |
| `tree/models/node-<id>.ecdc` | ~2–4 MiB total (~64–127 models) | **Lazy on-demand** — fetched only when inspecting a node's surprisal, loading its codec, or running tree classification |

4. **Local archive compatibility:**
   - When a user opens a local `enwik9.ecar` file via `File.slice()`, the UI can also optionally load a matching local `tree/` folder (or fall back gracefully to search/random/workshop-only mode if no tree overlay is attached).

---

## 3. Unified Information Architecture & UI Design

### 3.1 Top-Level Application Shell

The root Studio (`web/index.html`) becomes the unified **Entropy Codec Studio** directly (replacing the 4-card landing page launcher with immediate entry into the Wikipedia Studio, while keeping a compact **Source / Mode switcher** and links to Docs / Demo Series / Codec Library):

- **Top Bar:**
  - Brand + WASM/Native backend badge + Dataset badge (`157,499 articles · 64 clusters`)
  - **Global Article Search** (`/` shortcut): instant fuzzy/prefix search over `index.json` + redirects; each result displays its title, size, and **leaf cluster pill** (clicking the title opens the article; clicking the cluster pill selects that node in the tree).
  - **Primary Workspace Switcher (4 views):**
    1. **Explorer** (Tree Node Articles + 3D Embeddings)
    2. **Article** (Reader + Surprisal + Pareto + Histogram)
    3. **Codec Lab** (Custom Contrastive Codec Workshop + Scanner)
    4. **Test Bench** (Workbench tools operating on the Active Codec)
  - **Active Codec Pill** (always visible in the top bar): shows the currently active codec name, source (`Custom v2`, `Tree Leaf #42`, `Library: english-o3`, or `Imported`), strategy, and quick actions (**Import `.ecdc`**, **Export `.ecdc`**, **Library…**).

### 3.2 Persistent Left Sidebar: Wiki Entropy Tree

Always accessible (collapsible on narrow screens, resizable on desktop):
- **Tree / Icicle toggle** (reusing `web/line-tree/tree-viz.js`):
  - **Tree view:** Collapsible hierarchy showing node ID, auto-label from top discriminative words (e.g. `#42 · football, season, league, club`), article count, and BPB color badge.
  - **Icicle view:** Partition chart sized by **Articles** or **Bytes**, colored green→red by BPB.
- **Filter box:** Filter clusters by discriminative word or `#node_id`.
- **Sync with Article Reader:** Opening any article highlights its containing leaf in the tree (and scrolls/expands the path on click of the article's cluster breadcrumb).

### 3.3 Workspace 1: Explorer (Cluster Browser & 3D Article Embeddings)

When a node (root, internal branch, or leaf) is selected in the sidebar:
- **Node Header:**
  - Node title / breadcrumb path, article count, byte share, mean BPB, split gain, and clickable **discriminative word chips**.
  - **Quick Actions:**
    - **Seed Pos Basket** (adds top $N$ exemplars or sampled articles from this node to the Custom Codec Lab's positive basket)
    - **Seed Neg Basket** (adds exemplars from this node—or its sibling—to the negative basket)
    - **Load Node Codec** (fetches `tree/models/node-<id>.ecdc` into the Active Codec slot and optionally jumps to Test Bench or Article Surprisal)
    - **Export Subtree as `.ecar`** (packs selected/sampled articles from this node into a downloadable `.ecar` archive)
- **Sub-tabs:**
  1. **Articles (All Members):** Paginated list of articles in the leaf or entire subtree via Euler-tour `tree.ltmap` range. Each row shows Title, Raw/SFX Size, BPB, Archive Codec, and quick actions (`Open`, `+ Pos`, `− Neg`). Zero extra HTTP fetches to list pages because titles come from `index.json`.
  2. **Exemplars & Outliers:** Lowest-BPB prototypical articles vs. highest-BPB anomalous articles for the selected node (directly from `tree.ltree.json`).
  3. **3D Embeddings (PCA / t-SNE):** Reuses `web/line-tree/embeddings-view.js` (Three.js + Jacobi 3D PCA + streaming 3D t-SNE + live 5-fold CV split-predictability probe):
     - Reads sampled rows from `leaves.ltemb` / `above-leaf-1.ltemb` via HTTP `Range`.
     - **Wiki-aware point inspection:** Hovering any 3D point immediately displays the **Wikipedia article title**, leaf cluster, and BPB from `index.json`. Clicking a point opens a compact inspector card with **Open Article**, **+ Pos Basket**, **− Neg Basket**, and **Nearest Neighbors** in BPB space.
     - **Color modes:** Child Splits, Leaf Cluster, BPB Entropy, and (when a custom codec has scanned articles) **Custom Codec Gain**.

### 3.4 Workspace 2: Article Reader

Builds directly on `web/wiki/` (`wiki.js`, `wikitext.js`, `article-pareto.js`, `article-histogram.js`) with tighter tree and codec integration:
- **Article Header:**
  - Title, telemetry (raw bytes, `.sfx` bytes, ratio, archive codec, decode ms), and **Tree Breadcrumb** (`Root › #4 › #19 › #42 [football, league]`) linking back to the Explorer.
  - Basket buttons (`+ Pos`, `− Neg`) and **`Test in Bench`** button (sends the current article's plaintext into the Test Bench inputs).
- **Article View Tabs:**
  1. **Rendered** (wikitext → Markdown/HTML, infobox, categories, clickable wikilinks, redirect banner).
  2. **Raw Source** (raw wikitext).
  3. **Surprisal Heatmap (NEW in Wiki Reader):** Runs `wasm.analyze()` on the article (with a configurable byte cap / window for very long articles) using the user's choice of:
     - **Active Codec** (e.g., your Custom Codec),
     - **Article's Leaf Node Codec** (`node-<id>.ecdc`), or
     - **Archive Codec**.
     Displays empirical $H_0 \dots H_k$, bits/symbol, redundancy, and interactive per-symbol surprisal shading so you can *see* which wikitext phrases, templates, or proper nouns surprise the model.
  4. **Pareto Plot** (existing `article-pareto.js`, extended to also plot the **Active Custom Codec** and **Article's Leaf Node Codec** alongside Library & Archive codecs).
  5. **Token Histogram** (existing `article-histogram.js`, likewise including Active Custom Codec and Leaf Node Codec).

### 3.5 Workspace 3: Custom Codec Lab (Upgraded Workshop)

Evolves `web/wiki/custom-codec.js` into the centerpiece codec creation & discovery workflow:
- **Sample Curation (Positive & Negative Baskets):**
  - Add/remove articles from Search, Article Reader, Tree Node lists, 3D Embedding clicks, or Scanner results.
  - **One-click Tree Seeding:** "Import Exemplars from Current Node → Pos" and "Import Sibling Node → Neg".
  - **Optional Custom Corpus Fallback:** Paste arbitrary text or upload a local file to train a codec even without Wikipedia basket items (preserving Workbench Tab 1's free-form training).
- **Full Trainer Parity with Utility Workbench:**
  - **Strategies:** `Range`, `Arithmetic`, `Garsia-Wachs`, `Gilbert-Moore`, `Canonical Huffman`, `Fuzzy Huffman`, and **`Neural` (1–3 MLP layers, 0–1 Self-Attention, GELU/ReLU/Tanh/SiLU, epochs/LR/batch/seed)**.
  - **Alphabets:** `Bytes`, `UTF-8`, `Words`, `BPE-512 Tokens`.
  - **Framing:** `EOS-Delimited` vs. `Length-Declared`.
  - **LZ77 Sliding Window:** Toggle + full config panel (window, min/max match, hash chain depth, lazy/greedy, presets).
  - **Codec I/O:** Download `.ecdc`, Import `.ecdc`, Export `.bpe` (when using BPE tokens), Load from **Codec Library**, or Load from **Current Tree Node**.
  - **Compiled Codec Inspection KPI strip:** states, alphabet, framing, serialized `.ecdc` size, memory footprint, and direct **"Open in Test Bench →"** button.
- **Streaming Article Benefit Scanner:**
  - Keeps all existing features (title filter, scan limit, match rules `beats-archive` / `beats-negative` / `beats-both` / ratio thresholds / top-half, combine modes `standalone` / `interleave` / `thermo`, hover/popup previews, iterative re-train).
  - **New Tree Scope Option:** Scan **Whole Archive**, **Current Tree Subtree**, or **3D Embedding Neighborhood** (nearest articles in `.ltemb` space to the positive basket centroid!).

### 3.6 Workspace 4: Codec Test Bench (Consolidated Utility Workbench)

Every feature from the 9-tab Utility Workbench is preserved here, **bound to the shared Active Codec** (your Custom Codec, a Tree Node Codec, a Library Codec, or an Imported `.ecdc`) and pre-seeded with live Wikipedia data (while remaining 100% editable for arbitrary user text):

| Bench Sub-Tab | Source Workbench Tab | How It Connects to the Active Codec & Wiki Story |
|---|---|---|
| **1. Encode / Decode** | Tab 2: Encode / Decode | Pre-fills from the current article excerpt (or custom text). Encodes to **Hex** or **Sorted Base64**, verifies lossless round-trip, and renders exportable **Token Bit-Length Histograms** (SVG / TXT / JSON). |
| **2. Entropy & Surprisal** | Tab 3: Entropy & Surprisal | Evaluates arbitrary pasted text (or current article) under the Active Codec, showing $H_0 \dots H_k$, bits/symbol, coding redundancy, ratio, and an interactive **Per-Symbol Surprisal Heatmap**. |
| **3. Sort-Preservation** | Tab 4: Sort-Preservation | Pre-fills with sorted **Wikipedia article titles** from the active tree node (editable!). Verifies $x <_{\text{lex}} y \iff \text{encode}(x) <_{\text{lex}} \text{encode}(y)$ with Encoded Hex, Sorted Base64, byte lengths, and rank comparison (highlighting why `Garsia-Wachs` / `Gilbert-Moore` / `Range` / `Arithmetic` preserve order while `Huffman` scrambles it). |
| **4. Benchmark** | Tab 5: Benchmark | Runs repeated encode/decode iterations in WASM (or native server) on the active article or basket corpus, reporting MB/s and ratio (with optional side-by-side comparison against the article's archive/node codec). |
| **5. Generate** | Tab 6: Generate | Feeds uniform random bits (SplitMix64 seed or Browser CSPRNG) into the Active Codec's decoder to sample synthetic text—e.g. watching a custom codec trained on Roman History or Chemistry articles generate synthetic Wikipedia prose! |
| **6. Classify (Tree & Lang)** | Tab 7: Language Lab | Minimum cross-entropy bit-cost classification for arbitrary pasted text across selectable **Codec Banks**: (a) **Wiki Tree Leaves** (routes pasted text to its closest Wikipedia topic cluster + top-5 ranking + winner vs. runner-up histograms), (b) **Custom Pos vs. Neg**, or (c) **6-Language Preset** (EN/ES/FR/DE/IT/PT). |
| **7. Multi-Codec (`.ecic`)** | Tab 9: Multi-Codec Lab | Loads a bank of `.ecdc` models—with one-click **"Add Active Custom + Neg + Archive + Node Codecs"** or local `.ecdc` import / 3-regime demo—to run cross-codec streaming PCA, optimize cyclic interleaving (`.ecic`) with orthogonal LZ77, run masked EM successor training, and download `.ecic`. |
| **8. Archive (`.ecar`)** | Tab 8: Archive (`.ecar`) | Pack local files/folders **or the current Wiki Basket / Tree Subtree** into a compact `.ecar` archive with Markov filename coding, plus inspect and extract any local `.ecar` archive in-browser. |

---

## 4. Feature Consolidation & Zero-Regression Matrix

To ensure nothing valuable is lost during consolidation:

| Legacy Surface | Features | Destination in Consolidated App |
|---|---|---|
| **Utility Workbench (`web/index.html`)** | Tabs 1–9, Prebuilt Library dropdown, `.ecdc`/`.bpe` import & export, About/Diagnostics modal, PWA install, Native `ecdc ui` backend auto-detect | Tab 1 merged into **Codec Lab** (with free-form corpus option); Tabs 2–9 become **Test Bench** sub-tabs; Top bar keeps `.ecdc` I/O, Library picker, About/Diagnostics, and dual Native/WASM backend support. |
| **Wiki Explorer (`web/wiki/`)** | Exploded URL + local `.ecar`/`.tar` `File.slice()` reader, search + redirects, Rendered/Raw/Pareto/Histogram tabs, Custom Codec Workshop + Benefit Scanner | Becomes the core **Article Reader** + **Codec Lab** workspaces; `web/wiki/` redirects or aliases cleanly to the unified app. |
| **Line-Tree Explorer (`web/line-tree/`)** | Tree & Icicle viz, Euler-tour `.ltmap` paging, Exemplars/Outliers, 3D PCA/t-SNE `.ltemb` viewer + 5-fold CV probe, JSONL Field Profiler, local folder & static dataset switcher | Tree/Icicle sidebar + **Explorer** workspace + **3D Embeddings** integrated directly over Wikipedia; `web/line-tree/` can remain accessible as a standalone generic dataset viewer (e.g. for local JSONL logs) linked from a secondary menu if needed. |
| **Codec Library (`library/`)** | 184 prebuilt `.ecdc` models, catalog, Pareto & cross-entropy reports | Remains hosted at `/library/` and directly loadable via the unified top-bar **Library Picker** into the Active Codec slot, Pareto Plot, Histogram, and Multi-Codec Lab. |

---

## 5. Technical Architecture & Shared State

### 5.1 Zero-Bundler ES6 Module Layout

Maintain the repository's zero-dependency, zero-bundler ES6 architecture under `web/`:

```text
web/
├── index.html                  # Unified Studio shell (Sidebar + 4 Workspaces)
├── styles.css                  # Unified dark theme (merging web/, wiki/, line-tree/ tokens)
├── studio.js                   # Top-level coordinator, URL hash router, workspace switcher
├── active-codec-store.js       # NEW: Single source of truth for the Active Codec (Custom / Node / Library / Imported)
├── backend.js                  # Existing dual Native HTTP + WasmBackend auto-detector
├── wasm-bridge.js              # Existing ecdc.wasm bridge (verify all exports needed by all 4 workspaces)
├── logger.js                   # Existing diagnostics logger
├── tree/
│   ├── wiki-tree-store.js      # NEW: Adapts StaticBundleStore + tree.ltmap + index.json (line_id <-> article_id)
│   ├── tree-viz.js             # Reused from web/line-tree/tree-viz.js
│   └── embeddings-view.js      # Reused & extended for Wiki article tooltips, click-to-open, basket actions
├── wiki/
│   ├── tar-reader.js           # Reused (ExplodedUrlSource + TarBlobSource + EcarBlobSource)
│   ├── sfx-decoder.js          # Reused (WasmSfxDecoder with codec caching)
│   ├── wikitext.js             # Reused (wikitext -> Markdown, infobox, categories, redirects)
│   ├── codec-library.js        # Reused (library/catalog.json loader & formatting helpers)
│   ├── article-pareto.js       # Reused + Active/Node codec overlay
│   ├── article-histogram.js    # Reused + Active/Node codec overlay
│   ├── article-surprisal.js    # NEW: Article-level WASM surprisal heatmap panel
│   └── custom-codec.js         # Upgraded: full Workbench trainer parity + tree/embedding seeding
└── bench/
    ├── bench-controller.js     # NEW: Modularized Workbench Tabs 2–9 bound to ActiveCodecStore
    ├── classify-panel.js       # NEW: Generalized Classifier (Wiki Tree Leaves / Pos-vs-Neg / 6-Lang)
    └── multicodec-panel.js     # Extracted from web/app.js Tab 9 + Wiki codec bank helpers
```

### 5.2 `ActiveCodecStore` Contract

A lightweight evented store (`active-codec-store.js`) eliminates the split between `app.js`'s single codec handle and `custom-codec.js`'s `customCodec` / `negativeCodec` handles:
- Tracks:
  - `active`: `{ handle, id, name, source: 'custom' | 'tree-node' | 'library' | 'imported' | 'archive', meta, ecdcBytes?, generation? }`
  - `negative`: optional contrastive negative codec handle (used by Scanner & Classifier)
  - `nodeCodecCache`: LRU cache of loaded `tree/models/node-<id>.ecdc` handles (capped, e.g. 16 handles, calling `ecarFreeCodec` on eviction to prevent WASM handle leaks)
- Emits `'change'` events so the top-bar **Active Codec Pill**, **Article Surprisal/Pareto/Histogram**, **Custom Codec Lab**, and **Test Bench** stay automatically synchronized.

### 5.3 URL Deep-Linking & Navigation State

Unified hash schema so any state is bookmarkable and browser Back/Forward works cleanly:
- `#view=explorer&node=42&sub=articles&page=0`
- `#view=explorer&node=42&sub=embeddings&embSrc=leaves.ltemb&embMethod=pca`
- `#view=article&title=Quantum_mechanics&tab=surprisal`
- `#view=lab`
- `#view=bench&tab=sort`

Legacy links (`./wiki/#Article_Title`, `./#workbench`) are detected on startup and seamlessly mapped to the new hash format.

### 5.4 `ecdc.wasm` & Native Server (`ecdc ui`) Compatibility

- Check `crates/entropy-codec-wasm` exports: all required primitives (`train`, `train_lz77`, `train_neural`, `load_codec`, `save_codec`, `save_bpe`, `inspect`, `encode`, `encode_histogram`, `decode`, `analyze`, `sort_check`, `generate`, `ecar_*`, `interleave_trace`, `thermo_mix_trace`, `multi_codec_*`) are already exported in `web/wasm-bridge.js`.
- Verify `crates/entropy-codec-cli` (`ecdc ui`) embedded static assets and `deploy.sh` S3 sync rules so both local `ecdc ui` and hosted `https://ecdc.cognotik.com/` serve the unified UI cleanly.

---

## 6. Phased Implementation Plan

### Phase 1: Offline Wikipedia Line-Tree & Embedding Pipeline
- [ ] Add `scripts/build-wiki-tree.sh` (and a small helper in `scripts/` or `ecdc` subcommand) to:
  - Stream articles from `enwik9.ecar` (or unpacked `wiki/data/`) in exact `index.json` order into a temporary single-line corpus.
  - Run `ecdc line-tree index`, `build` (`--target-nodes 128`, `--order 3`, `--max-states 512`, `--map-out`, `--models-dir`, `--collections-dir`, `--embeddings-out`), `embed` (`above-leaf-1`), and `probe`.
  - Write `wiki/data/tree/{manifest.json, tree.ltree.json, tree.ltmap, embeddings/*.ltemb, models/node-*.ecdc}` without duplicating article text.
- [ ] Update `deploy.sh` with `--build-wiki-tree` and S3 sync for `wiki/data/tree/` (correct `application/octet-stream` for `.ltmap`, `.ltemb`, `.ecdc` and `public, max-age=86400` caching; `gzip` for `tree.ltree.json`).
- [ ] **Verification:** Run `ecdc line-tree inspect` and `ecdc line-tree probe` on the generated Wikipedia tree; confirm `index.json.length === tree.line_count`, verify HTTP `Range` reads against `leaves.ltemb`, and confirm total `wiki/data/tree/` footprint is within budget.

### Phase 2: Unified Shell, `ActiveCodecStore`, and Wiki-Tree Explorer + 3D Embeddings
- [ ] Create `web/active-codec-store.js` and `web/tree/wiki-tree-store.js` (binding `tree.ltree.json` + `tree.ltmap` + `index.json` + `LtembReader`).
- [ ] Build the unified `web/index.html`, `web/styles.css`, and `web/studio.js` with the collapsible Tree/Icicle sidebar, global search bar (with cluster pills), top-bar Active Codec Pill, and 4-workspace switcher.
- [ ] Wire **Workspace 1 (Explorer)**: paginated node article lists, Exemplars/Outliers tabs, node actions (`Seed Pos`, `Seed Neg`, `Load Node Codec`, `Export .ecar`), and the **3D Embeddings** tab (`embeddings-view.js`) with Wikipedia article titles on hover, click-to-open-article, and basket actions.
- [ ] **Verification:** Load the unified app against local/exploded `wiki/data/`; verify tree/icicle navigation, instant subtree paging, 3D PCA & t-SNE projection via `Range` reads, and zero-error URL hash navigation.

### Phase 3: Integrated Article Reader + Surprisal Heatmap
- [ ] Wire **Workspace 2 (Article Reader)** reusing `tar-reader.js`, `sfx-decoder.js`, `wikitext.js`, `article-pareto.js`, and `article-histogram.js`.
- [ ] Add **Tree Breadcrumb** to the article header (clicking any ancestor jumps to that node in the Explorer; opening an article highlights its leaf in the sidebar).
- [ ] Implement `web/wiki/article-surprisal.js` to render per-symbol WASM surprisal heatmaps over the open article using Active Custom Codec, Leaf Node Codec, or Archive Codec.
- [ ] Extend `article-pareto.js` and `article-histogram.js` to include the Active Custom Codec and Leaf Node Codec in comparisons.
- [ ] **Verification:** Open articles via Search, Tree list, Exemplars, and 3D Embedding clicks; confirm rendered/raw/surprisal/Pareto/histogram tabs all work and clean up WASM handles properly.

### Phase 4: Upgraded Custom Codec Lab (Full Trainer Parity + Tree Synergy)
- [ ] Upgrade `web/wiki/custom-codec.js` to bind to `ActiveCodecStore`.
- [ ] Add full Utility Workbench Tab 1 controls: `Gilbert-Moore` and `Neural` (with MLP/Attention config panel), **LZ77 Sliding Window** config panel, **Framing** selector, **Import `.ecdc`**, **Export `.bpe`**, **Load from Library / Tree Node**, and **Custom Text / File Corpus** mode.
- [ ] Add tree/embedding scanner integration: one-click **Seed Pos/Neg from Tree Node**, **Scope Scan to Current Subtree**, and **3D Embedding Neighborhood** candidate sourcing.
- [ ] **Verification:** Train Markov, LZ77, Garsia-Wachs, and Neural codecs in-browser from a tree node's articles; verify benefit scanner, contrastive negative filtering, and `.ecdc` round-trip export/import.

### Phase 5: Integrated Codec Test Bench (Workbench Tabs 2–9)
- [ ] Extract and modularize Utility Workbench Tabs 2–9 from `web/app.js` into `web/bench/` bound to `ActiveCodecStore`:
  - **Encode / Decode** (Hex & Sorted Base64 + SVG/TXT/JSON bit-length histogram)
  - **Entropy & Surprisal** (free-form text + active article)
  - **Sort-Preservation** (pre-populated with active tree node's Wikipedia titles)
  - **Benchmark** (encode/decode MB/s comparing active vs. node/archive codec)
  - **Generate** (random-bitstream synthetic text sampling from active custom/node codec)
  - **Classify** (Wiki Tree Leaf classifier + Pos-vs-Neg + classic 6-Language preset)
  - **Multi-Codec (`.ecic`)** (cross-codec PCA, cyclic interleaving + orthogonal LZ77, masked EM, `.ecic` download)
  - **Archive (`.ecar`)** (pack current Wiki Basket / Subtree or local files into `.ecar`, plus local `.ecar` inspector)
- [ ] **Verification:** Verify every Bench tab works with (a) a freshly trained Custom Codec, (b) a loaded Tree-Node Codec, (c) a Library Codec, and (d) an imported `.ecdc`.

### Phase 6: Polish, Legacy Compatibility, E2E Tests & Deployment
- [ ] Add compatibility redirects/shims for `/wiki/` (mapping `#Article` hashes) and keep `/line-tree/` available for standalone generic datasets if desired.
- [ ] Update `web/sw.js` and `web/manifest.webmanifest` for offline PWA support of the unified shell.
- [ ] Update `README.md`, `COGNOTIK.md`, and Playwright E2E tests (`e2e/`) to cover the consolidated flow (tree browse → 3D embedding click → article surprisal → custom codec train → test bench sort/generate/classify).
- [ ] Run `cargo test --workspace`, `cargo check -p entropy-codec --no-default-features`, `./web/build-wasm.sh`, and deploy via `./deploy.sh`.

---

## 7. Key Risks & Mitigations

| Risk | Impact | Mitigation |
|---|---|---|
| **Multi-line wikitext & long articles in `line-tree`** | Raw Wikipedia articles contain newlines and can exceed 100 KiB, skewing line-oriented clustering and slowing embedding generation. | Normalize each article to a single line (`Title\t<cleaned text>`) and cap per-article bytes during clustering (`--max-line-bytes 16384`) and embedding (`--embed-max-line-bytes 4096`), while keeping the untouched `.sfx` files as the source of truth for reading and coding. |
| **WASM linear memory & codec handle exhaustion** | Loading many tree-node `.ecdc` models (e.g., during Tree Classification or browsing) could leak WASM handles or blow browser memory. | Enforce an LRU cap in `ActiveCodecStore` (e.g. max 16 live handles with automatic `ecarFreeCodec`), and for Tree Classification score codecs in streaming batches (load → score → free) or against top-$K$ candidate leaves selected via the `.ltemb` / coarse level. |
| **S3 / CloudFront `Range` & CORS behavior for `.ltemb`** | `LtembReader` relies on HTTP `206 Partial Content` to avoid downloading the full ~40 MiB `leaves.ltemb`. | Ensure `deploy.sh` uploads `.ltemb` uncompressed (`application/octet-stream`, no `Content-Encoding: gzip`, which disables byte-range slicing on CloudFront) and verify CloudFront forwards `Range` headers. |
| **Initial load latency on `index.json` + `tree.ltmap`** | 157k article titles + Euler-tour map must load fast before the UI feels interactive. | Keep `index.json` gzipped on S3 (already ~2–3 MiB transferred), gzip `tree.ltree.json` (~25 KiB) and `tree.ltmap` (~600 KiB), and render the Tree sidebar as soon as `tree.ltree.json` arrives while `index.json` + `tree.ltmap` finish streaming in parallel. |
| **Long articles freezing the UI during Surprisal Heatmap** | Rendering 50,000 colored `<span>` elements in the DOM stalls the browser. | Default Article Surprisal to a configurable window (e.g. first 4 KiB or user-selected section/page with prev/next chunk controls) and yield between WASM calls. |

---

## 8. Finalized Design Decisions

1. **Archive scope:** Target **all articles** (all 157,499 articles in `enwik9.ecar`, with a streaming pipeline designed to scale up to the modern Wikipedia dump).
2. **Legacy cleanup:** Retire and remove legacy standalone UIs (`web/line-tree/`, old landing page, and duplicate `web/wiki/` entrypoint), consolidating cleanly into the unified Wikipedia Studio at `web/` (with lightweight hash/redirect compatibility for `/wiki/`).
3. **Tree Classification mode in Test Bench:** Support **both** hierarchical top-down routing (~12 codecs scored) and flat leaf ranking (~64 leaves scored) with a mode toggle.
