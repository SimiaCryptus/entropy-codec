# entropy-codec (`ecdc`) — Onboarding & Agent Kit Guide

_For humans and AI coding agents._
Everything you need to install `ecdc`, analyze any dataset (JSONL streams, logs, CSV/TSV, or directories of documents) into an unsupervised entropy tree + per-cluster `.ecdc` codec bank + 3D BPB embeddings, inspect results headlessly from the command line, and hand off an interactive local Studio UI.

- **Live Studio & Wikipedia Reference Demo:** `https://ecdc.cognotik.com/`
- **CLI Installer (`ecdc` + `ecar`, Linux / macOS / Windows):** `https://ecdc.cognotik.com/install.sh`
- **Standalone Analysis Kit (Node.js 18+, zero deps):** `https://ecdc.cognotik.com/ecdc-analyze.mjs`
- **Documentation Reader (HTML):** `https://ecdc.cognotik.com/docs.html`
- **This Page (Raw Markdown for Agents):** `https://ecdc.cognotik.com/onboarding.md`

---

## Documentation Map

- **[Onboarding & Agent Kit (`onboarding.md`)](./onboarding.md)** — Quick start, input presets, dataset manifest schema, AI agent verification loop, and Studio UI walkthrough.
- **[Line-Tree Spec (`docs/line-tree.md`)](./docs/line-tree.md)** — Recursive PPM clustering, `.ltidx` / `.ltmap` / `.ltemb` binary formats, and CLI flags.
- **[CLI Reference (`docs/cli.md`)](./docs/cli.md)** — `train`, `encode`, `decode`, `sfx`, `analyze`, `bank-analyze`, `interleave-*`, `mix-*`, `ui`, and `line-tree`.
- **[Model & Algorithms (`docs/model.md`)](./docs/model.md)** — Pruned $n$-gram Markov models, Canonical Huffman, Garsia-Wachs, Gilbert-Moore, Arithmetic/Range, LZ77, and Neural codecs.
- **[Composable Architecture (`docs/composable-architecture.md`)](./docs/composable-architecture.md)** — The 8 orthogonal strategy slots and Pareto frontier tradeoffs.

---

## 1. 60-Second Quick Start

### 1.1 Install the `ecdc` CLI

```bash
curl -fsSL https://ecdc.cognotik.com/install.sh | sh
```

This downloads the prebuilt release for your OS/architecture, verifies its SHA-256 checksum, and installs `ecdc` (and `ecar`) into `~/.local/bin`.

### 1.2 Download the zero-dependency Node.js kit

No `npm install`, `package.json`, or repository clone required (Node.js 18+):

```bash
curl -fsSL https://ecdc.cognotik.com/ecdc-analyze.mjs -o ecdc-analyze.mjs
```

### 1.3 Analyze your dataset & launch the Studio UI

```bash
node ecdc-analyze.mjs ./events.jsonl -o ./analysis
```

This indexes `events.jsonl`, builds the entropy tree + per-cluster `.ecdc` codecs + `.ltemb` BPB embedding matrices, writes `manifest.json` + `summary.json`, and starts the interactive Studio UI at `http://127.0.0.1:7878`.

> **Tip for AI Agents:** Add `--no-serve --json` to run headlessly and receive the full structured summary on stdout, or run `node ecdc-analyze.mjs prompt` to print a compact cheatsheet.

---

## 2. Input Formats & Presets

`ecdc-analyze.mjs` auto-detects common formats, or you can pick an explicit `--preset` and `--mode`:

| Dataset Type                      | Example Command                                              | What It Does                                                                                      |
| --------------------------------- | ------------------------------------------------------------ | ------------------------------------------------------------------------------------------------- |
| **JSONL / NDJSON events**         | `node ecdc-analyze.mjs events.jsonl -o ./out --preset jsonl` | Uses `--extractor jsonl` to cluster by JSON keys & structural tokens.                             |
| **Server / system logs**          | `node ecdc-analyze.mjs app.log -o ./out --preset logs`       | Uses `--extractor ascii-word --normalize-digits` so timestamps/IDs fold cleanly.                  |
| **Directory of line files**       | `node ecdc-analyze.mjs ./dump-dir --ext jsonl -o ./out`      | Indexes all matching `.jsonl` shards into one unified `.ltidx` without copying.                   |
| **Directory of documents / code** | `node ecdc-analyze.mjs ./docs --mode docs --ext md -o ./out` | Packs each file into 1 line (`corpus.lines` + `records.meta.json`) and clusters files by content. |
| **Fast exploratory pass**         | `node ecdc-analyze.mjs data.txt -o ./out --preset fast`      | Lower node budget (`--target-nodes 64`, `--order 3`) for rapid iteration.                         |

Common tuning flags (all forwarded to `ecdc line-tree build`):

- `--target-nodes <M>`: target total tree nodes (e.g., `64`, `128`, `512`).
- `--order <k>`: PPM Markov order per node codec (`3`–`6`; default `4`).
- `--max-states <S>`: max Markov context states per node codec (default `512`).
- `--min-leaf-records <N>`: minimum records per leaf cluster (default `32`; `8` for `--mode docs`).
- `--merge-threshold <bpb>`: bottom-up consolidation of similar leaves (e.g., `0.03`).
- `--no-embed`: skip `.ltemb` matrix scoring when you only need the tree and codecs.
- `--export-static <dir>`: also export a self-contained static Studio bundle (`ecdc line-tree export --copy-ui`) ready for S3 / GitHub Pages.

---

## 3. Output Artifacts & Dataset Schema

Running `ecdc-analyze.mjs <input> -o ./analysis` produces:

```text
analysis/
├── manifest.json             # Unified `ecdc-dataset` v1 manifest for Studio UI
├── summary.json              # Compact human/agent summary (counts, bpb, top clusters, probe)
├── corpus.ltidx              # O(1) random-access line-position index
├── tree.ltree.json           # Full hierarchy, per-node stats, top words, exemplars, outliers
├── tree.ltmap                # Binary Euler-tour assignment map (record -> leaf + bpb)
├── models/
│   └── node-<id>.ecdc        # Pre-trained PPM Markov codec for every tree node
├── embeddings/
│   ├── leaves.ltemb          # N x L bits-per-byte embedding matrix (leaf codec basis)
│   └── above-leaf-1.ltemb    # Optional coarse basis embedding matrix
└── collections/              # Symlinked codec subsets by tree depth
```

When `--mode docs` is used, `analysis/` also contains `corpus.lines` and `records.meta.json` (`[{ title, path, rawBytes }]`).

### Using the Generated Codecs Directly

Every `models/node-<id>.ecdc` is a standard compiled `entropy-codec` model usable from the CLI, Rust library, C-ABI FFI, or WebAssembly:

```bash
# Score a new sample against a specific cluster codec (with per-byte surprisal)
ecdc analyze --codec ./analysis/models/node-12.ecdc sample.json --json --surprisal

# Score a sample against ALL cluster codecs at once (zero-training classification)
ecdc bank-analyze --codec-dir ./analysis/models sample.json --json

# Compress & decompress with a cluster codec
ecdc encode --codec ./analysis/models/node-12.ecdc sample.json -o sample.enc
ecdc decode --codec ./analysis/models/node-12.ecdc sample.enc -o sample.restored
```

---

## 4. Recommended AI Agent Workflow

1. **Ensure `ecdc` is available** (or pass `--auto-install` to `ecdc-analyze.mjs`):
   ```bash
   command -v ecdc || curl -fsSL https://ecdc.cognotik.com/install.sh | sh
   ```
2. **Build the tree & codec bank headlessly and capture JSON**:
   ```bash
   node ecdc-analyze.mjs ./data.jsonl -o ./analysis --no-serve --json > result.json
   ```
3. **Inspect structure & quality**:
   - Check `root_bpb` vs. `weighted_leaf_bpb` in `summary.json` (larger drop = stronger structural separation).
   - Review `top_clusters` (`id`, `records`, `bpb`, `words`) and `probe.accuracy` (how cleanly the `.ltemb` basis predicts tree splits).
   - Print the ASCII hierarchy if needed: `ecdc line-tree inspect ./analysis/tree.ltree.json --depth 4`.
4. **Extract or specialize**:
   - Extract any leaf or internal subtree into a standalone file:
     ```bash
     ecdc line-tree extract ./data.jsonl \
       --index ./analysis/corpus.ltidx \
       --tree ./analysis/tree.ltree.json \
       --node 12 \
       -o ./cluster-12.jsonl
     ```
   - Train a dedicated high-order or LZ77 codec on an extracted cluster:
     ```bash
     ecdc train ./cluster-12.jsonl -o ./cluster-12-lz77.ecdc --order 4 --lz77
     ```
5. **Hand off the interactive Studio UI to a human**:
   ```bash
   node ecdc-analyze.mjs serve ./analysis --port 7878
   # or directly:
   ecdc ui --dataset ./analysis --port 7878
   ```
   Open `http://127.0.0.1:7878` — the mounted dataset loads automatically with full native speed and HTTP `Range` block reads.

---

## 5. Interactive Studio UI Guide

The Studio UI (hosted at `https://ecdc.cognotik.com/` with the Wikipedia `enwik9` reference demo, or served locally by `ecdc ui --dataset <dir>`) has four workspaces:

- **Explorer**: Browse the unsupervised entropy hierarchy as a **Tree** or **Icicle** chart; inspect each cluster's **Records**, **Exemplars** (lowest-bpb prototypes), **Outliers** (highest-bpb anomalies), and **3D Embeddings (PCA / t-SNE)** over `.ltemb` matrices. Load any node's precompiled `.ecdc` codec in one click.
- **Record / Article Reader**: View individual records (pretty JSONL + field table, Markdown, Wikitext, or raw text), inspect per-byte **Surprisal** heatmaps, compare codecs on the **Pareto Plot**, and inspect code-length **Histograms**.
- **Codec Lab**: Seed Positive (`+`) and Negative (`-`) baskets from any cluster or individual records to train custom contrastive Markov / LZ77 / Word / BPE / Neural codecs in real time and export `.ecdc` files.
- **Test Bench**: Encode, decode, benchmark throughput, verify sort-preservation (`SortedBase64` / binary), generate synthetic samples by decoding random bits, and classify arbitrary pasted text against the tree or codec library.

You can also open any local analysis folder directly in the hosted browser Studio via **Source… → Open Local Dataset Folder…** (100% client-side via `File.slice()` + WebAssembly, zero upload).

---

## 6. Troubleshooting & Performance Tips

- **Large multi-GB files**: `ecdc line-tree` streams via `.ltidx` and never loads the full file into RAM. Use `--embed-max-line-bytes 2048` (or `--no-embed`) and `--min-leaf-records 200` to keep build time fast.
- **Noisy numeric IDs / timestamps**: Pass `--normalize-digits` (or `--preset logs`) so `ecdc` groups structural templates instead of splitting on random numbers.
- **Serving from a different machine or static host**: Run `node ecdc-analyze.mjs ./data.jsonl -o ./out --export-static ./site --no-serve` and upload `./site/` to any static host that supports HTTP `Range` requests.
- **Rebuilding from source**: If your platform lacks a prebuilt binary, run `cargo install --git https://github.com/acharneski/entropy-codec entropy-codec-cli`.
