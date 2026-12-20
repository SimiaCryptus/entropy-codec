# Line-Tree Clustering & Block-Level Explorer (`ecdc line-tree`)

> **Status:** Implemented (`entropy-codec` `#![no_std]` core, `ecdc line-tree` CLI, and `web/line-tree/` Explorer)  
> **Design Specification:** `line-tree.md`

---

## 1. Overview

**Line-Tree** recursively clusters large line-oriented files—JSONL event streams, telemetry logs, LLM training corpora, CSV/TSV exports, and raw system logs—into a hierarchy of statistically homogeneous groups using `entropy-codec` PPM-style variable-order Markov codecs.

Every line is treated as an independent record. At each node of the tree, `ecdc line-tree`:

1. Extracts a set of words from each line, keeps the highest-entropy binary word features (discarding rare ~0% and ubiquitous ~100% words), and clusters the resulting $B$-bit signatures into $K$ seed partitions via Hamming $k$-modes.
2. Trains a byte-level PPM codec (`MarkovTrainer` + `Range` coder) on each seed cluster and refines assignments with Expectation-Maximization (`symbol_surprisal`).
3. Decides whether to accept the split using your chosen termination criterion (strict two-part MDL including `.ecdc` dictionary size, data-bits-only gain, or held-out cross-entropy).
4. Outputs a **tree definition file (`.ltree.json`)** plus a **fixed-stride line-position index (`.ltidx`)** and optional **binary assignment map (`.ltmap`)** so you can browse multi-gigabyte datasets at the block level in the **Line-Tree Explorer** web app without loading the file into RAM.

```mermaid
flowchart LR
    Src["Source File<br/>(events.jsonl)"] --> Index["ecdc line-tree index<br/>→ events.ltidx"]
    Src --> Build["ecdc line-tree build<br/>→ events.ltree.json<br/>(+ events.ltmap, models/*.ecdc)"]
    Index --> Build
    Build --> Inspect["ecdc line-tree inspect<br/>(CLI ASCII tree)"]
    Build --> Extract["ecdc line-tree extract<br/>(stream node/subtree)"]
    Build --> Viewer["Line-Tree Explorer<br/>(web/line-tree/ or serve)"]
    Index --> Viewer
    Src --> Viewer
```

---

## 2. Quickstart

### Step 1: Build the `ecdc` CLI (if not already installed)

```bash
cargo build --release -p entropy-codec-cli
# Binary is at ./target/release/ecdc
```

### Step 2: Cluster a JSONL or Log File

`ecdc line-tree build` automatically builds the `.ltidx` line-position index if it does not already exist:

```bash
ecdc line-tree build events.jsonl \
  -o events.ltree.json \
  --extractor jsonl \
  --models-dir ./models
```

This produces:

- `events.jsonl.ltidx` — fixed-stride binary line-position index ($O(1)$ random access to any line).
- `events.ltree.json` — tree hierarchy, per-node statistics, discriminative vocabulary, exemplars, outliers, and record assignments (inline for $\le 250{,}000$ lines, or external `.ltmap` for larger files).
- `models/node-<id>.ecdc` — optional per-node compiled PPM codecs (enables live WASM surprisal heatmaps in the viewer).

### Step 3: Inspect the Tree in Your Terminal

```bash
ecdc line-tree inspect events.ltree.json
```

Example output:

```text
Line-Tree: events.ltree.json (100000 lines, 7 nodes, 4 leaves)
node[0] 100000 lines (100.0%) | 48210400 B | 2.38 bpb | mdl 18420 B | words: [http_status, metric, ERROR, latency_ms]
├── node[1] 62400 lines (62.4%) | 31020100 B | 1.42 bpb | mdl 14210 B | words: [http_status, method, path, latency_ms]
│   ├── leaf[3] 54100 lines (54.1%) | 26500000 B | 0.96 bpb | mdl 11040 B | words: [200, GET, /api/v1/items]
│   └── leaf[4] 8300 lines (8.3%) | 4520100 B | 1.18 bpb | mdl 10820 B | words: [504, timeout, upstream, gateway]
└── node[2] 37600 lines (37.6%) | 17190300 B | 1.29 bpb | mdl 13890 B | words: [metric, cpu_pct, mem_mb, host]
```

### Step 4: Browse Interactively in the Web Viewer

Launch the local HTTP `Range`-capable viewer server:

```bash
ecdc line-tree serve --dir . --port 7879
```

Open `http://127.0.0.1:7879` in your browser—the dataset loads automatically via HTTP `Range` block reads. Alternatively, open `web/line-tree/index.html` directly (or from the Entropy Codec Studio landing page) and click **Open Folder** to read files locally via the browser File System Access API (`File.slice()`).

### Step 5: Extract Any Leaf or Subtree

Stream all lines belonging to node `4` (leaf or internal subtree) into a standalone file:

```bash
ecdc line-tree extract events.jsonl \
  --index events.jsonl.ltidx \
  --tree events.ltree.json \
  --node 4 \
  -o timeouts.jsonl
```

---

## 3. CLI Reference

### 3.1 `ecdc line-tree index`

Prebuilds the `.ltidx` binary line-position index in a single sequential scan.

```bash
ecdc line-tree index <input> [-o <out.ltidx>] [--u32-offsets]
```

| Flag               | Default         | Description                                                                             |
| ------------------ | --------------- | --------------------------------------------------------------------------------------- |
| `-o, --out <path>` | `<input>.ltidx` | Output index file path.                                                                 |
| `--u32-offsets`    | `false` (`u64`) | Store 4-byte offsets instead of 8-byte offsets (halves index size for files $< 4$ GiB). |

---

### 3.2 `ecdc line-tree build`

Recursively clusters `<input>` into a line-tree.

```bash
ecdc line-tree build <input> [OPTIONS]
```

#### Input & Output Options

| Flag                   | Default                   | Description                                                                                              |
| ---------------------- | ------------------------- | -------------------------------------------------------------------------------------------------------- |
| `--index <path>`       | `<input>.ltidx`           | Path to `.ltidx` index (auto-built if missing).                                                          |
| `-o, --out <path>`     | `<input>.ltree.json`      | Output tree definition JSON.                                                                             |
| `--map-out <path>`     | auto if $N > 250\text{k}$ | Write Euler-tour assignments and per-line `bpb` to an external binary `.ltmap` file.                     |
| `--inline-assignments` | `false`                   | Force embedding `leaf_order` / `leaf_bpb` directly inside `.ltree.json`.                                 |
| `--models-dir <dir>`   | _(off)_                   | Save compiled `node-<id>.ecdc` codecs into `<dir>` for WASM surprisal inspection or downstream encoding. |

#### Seed Clustering Options

| Flag                        | Default            | Description                                                                                                                                                                  |
| --------------------------- | ------------------ | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `--branching <K>`           | `2`                | Number of seed/child partitions per split ($K \ge 2$).                                                                                                                       |
| `--seed-strategy <mode>`    | `exemplar-outlier` | Initial seed grouping: `exemplar-outlier` (bottom 10% exemplars vs top 10% outliers by total data bytes ranked by parent `bpb`) or `words` (word-entropy Hamming $k$-modes). |
| `--seed-tail-fraction <F>`  | `0.10`             | Byte-volume tail fraction for `exemplar-outlier` seeding (default `0.10`).                                                                                                   |
| `--extractor <spec>`        | `ascii-word`       | Word extraction strategy for `words` seeding, retries, and node `top_words`: `ascii-word`, `unicode-word`, `jsonl`, `delim:<chars>`, or `shingle:<n>`.                       |
| `--sig-bits <N>`            | `64`               | Bit-width of per-line binary signatures (`64`, `128`, or `256`).                                                                                                             |
| `--seed-sample-size <N>`    | `512`              | Maximum randomly sampled lines used for seed clustering and discriminative word stats per node.                                                                              |
| `--seed-max-line-bytes <B>` | `1024`             | Maximum bytes read per line during seed clustering and word extraction.                                                                                                      |
| `--em-sample-size <N>`      | `4096`             | Maximum randomly sampled lines used during EM iterations (final assignment still scores all node lines in parallel).                                                         |

#### PPM Codec & EM Refinement Options

| Flag                 | Default       | Description                                                                                                                                                                           |
| -------------------- | ------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `--order <k>`        | `3`           | Markov context order ($k = 1 \dots 6$).                                                                                                                                               |
| `--max-states <S>`   | `1024`        | Maximum Markov states per node codec.                                                                                                                                                 |
| `--smoothing <mode>` | `witten-bell` | Backoff smoothing: `witten-bell`, `escape-backoff`, or `laplace`.                                                                                                                     |
| `--em-mode <mode>`   | `hard`        | `hard` (winner-take-all) or `soft` (Boltzmann weighted responsibilities).                                                                                                             |
| `--temperature <T>`  | `1.0`         | Softmax temperature when `--em-mode soft`.                                                                                                                                            |
| `--em-iters <N>`     | `8`           | Maximum EM iterations per node split.                                                                                                                                                 |
| `--em-retries <N>`   | `3`           | Retry attempts when EM collapses/starves: over-clusters the seed sample into $K_{\text{over}} \in \{3, 4, 5\}$ and picks a random $K$ sub-clusters to seed sharper specialist codecs. |
| `--no-prior`         | `false`       | Omit the $-\log_2 \pi_k$ cluster prior in the E-step.                                                                                                                                 |

#### Termination & Tree Budget Options

| Flag                       | Default                                   | Description                                                                                                                                                                                                                                                                 |
| -------------------------- | ----------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `--criterion <mode>`       | `mdl`                                     | Post-split acceptance rule: `mdl`, `data-bits`, or `heldout`.                                                                                                                                                                                                               |
| `--model-weight <W>`       | `1.0`                                     | Weight $\lambda_M$ on serialized `.ecdc` dictionary size in `mdl` mode (`1.0` = strict MDL; `0.1–0.25` = finer exploratory splits; `0.0` = ignore model size).                                                                                                              |
| `--min-gain-bits <B>`      | `0` (`mdl`) / `4096` (`data-bits`)        | Minimum absolute bit gain required to accept a split.                                                                                                                                                                                                                       |
| `--min-rel-gain <R>`       | `0.02` (`mdl`) / `0.05` (`data-bits`)     | Minimum relative data-bit reduction required to accept a split.                                                                                                                                                                                                             |
| `--min-bpb-gain <G>`       | `0.10` (`data-bits`) / `0.05` (`heldout`) | Minimum bits-per-byte improvement required to accept a split.                                                                                                                                                                                                               |
| `--val-fraction <F>`       | `0.15`                                    | Held-out validation fraction when `--criterion heldout`.                                                                                                                                                                                                                    |
| `--expansion <mode>`       | `bfs`                                     | Tree expansion order: `bfs` (level-by-level breadth-first, largest nodes first per level), `best-first`, or `dfs`. Press `Ctrl+C` once during `build` to stop gracefully and save the valid partial tree, leaf models, and embeddings (press `Ctrl+C` twice to force exit). |
| `--max-depth <D>`          | `8` (`16` with `--target-nodes`)          | Maximum tree depth.                                                                                                                                                                                                                                                         |
| `--max-leaves <L>`         | `256`                                     | Maximum total leaf count.                                                                                                                                                                                                                                                   |
| `--target-nodes <M>`       | _(off; `128` in `analyze-line-tree.sh`)_  | Easy budget knob: grows the tree best-first using positive data+routing bit gain up to $M$ total nodes (internal + leaves).                                                                                                                                                 |
| `--min-leaf-records <M>`   | `64`                                      | Minimum lines required in each leaf.                                                                                                                                                                                                                                        |
| `--min-leaf-bytes <B>`     | `8192`                                    | Minimum raw bytes required in each leaf.                                                                                                                                                                                                                                    |
| `--min-parent-bpb <G>`     | `0.25`                                    | Stop splitting nodes already below this bits-per-byte threshold.                                                                                                                                                                                                            |
| `--min-child-fraction <F>` | `0.01`                                    | Minimum fraction of parent lines required per child.                                                                                                                                                                                                                        |
| `--min-jsd-bpb <G>`        | `0.05`                                    | Minimum symmetric cross-entropy separation between child codecs (in bpb).                                                                                                                                                                                                   |
| `--max-line-bytes <B>`     | `65536`                                   | Cap bytes read per line during word extraction and training.                                                                                                                                                                                                                |
| `--threads <T>`            | CPU cores                                 | Worker threads for parallel E-step and M-step execution.                                                                                                                                                                                                                    |
| `--seed <U64>`             | `42`                                      | Deterministic PRNG seed.                                                                                                                                                                                                                                                    |

---

### 3.3 `ecdc line-tree inspect`

Prints an ASCII summary of the tree hierarchy, record counts, byte shares, compression rates (`bpb`), model sizes, and top discriminative words.

```bash
ecdc line-tree inspect events.ltree.json [--depth 4]
```

---

### 3.4 `ecdc line-tree extract`

Streams all lines belonging to a leaf **or internal subtree** using `.ltidx` and `.ltmap` (or inline assignments).

```bash
ecdc line-tree extract <input> \
  --index <in.ltidx> \
  --tree <tree.ltree.json> \
  [--map <in.ltmap>] \
  --node <id> \
  [-o <output>]
```

Omit `-o` to stream directly to `stdout` (composable with `jq`, `rg`, `wc -l`, etc.).

---

### 3.5 `ecdc line-tree slice` & `ecdc line-tree embed` (Symlinked Basis Collections & BPB Embeddings)

Save all compiled node codecs once into `--models-dir ./models`, and pass `--collections-dir ./collections` (or run `ecdc line-tree slice` afterward) to generate zero-duplication symlinked codec collections with `codecs.json` manifests:

- `collections/leaves/` — all leaf nodes (`height == 0`)
- `collections/above-leaf-<h>/` — all nodes `h` levels above their deepest descendant leaf (`height == h`)
- `collections/depth-<d>/` — all nodes at exact depth `d`
- `collections/frontier-depth-<d>/` — complete partition cut at depth $\le d$ (depth `d` nodes + shallower leaves)

Then compute an $N \times K$ row-major `float32` BPB embedding matrix for **any** collection directory (e.g., to test whether the `above-leaf-1` or `depth-2` embedding geometry predicts the next level of splits):

```bash
# 1. Build all node models + symlinked collections + leaf embeddings in one command
ecdc line-tree build events.jsonl \
  -o events.ltree.json \
  --models-dir ./models \
  --collections-dir ./collections \
  --embeddings-out events.ltemb

# 2. Or slice an existing tree + models directory into symlinked collections
ecdc line-tree slice --tree events.ltree.json --models-dir ./models --out-dir ./collections

# 3. Compute BPB embeddings (.ltemb, .npy, or .csv) against any basis collection folder
ecdc line-tree embed events.jsonl --index events.jsonl.ltidx --codec-dir ./collections/depth-2 -o emb_depth2.ltemb
ecdc line-tree embed events.jsonl --index events.jsonl.ltidx --codec-dir ./collections/above-leaf-1 -o emb_above1.ltemb
ecdc line-tree embed events.jsonl --index events.jsonl.ltidx --codec-dir ./collections/leaves -o emb_leaves.ltemb

# 4. Probe how accurately any .ltemb basis predicts next-level splits across the tree (5-fold CV)
ecdc line-tree probe --tree events.ltree.json --embeddings emb_above1.ltemb --preprocess row-centered -v
```

`ecdc line-tree probe` evaluates 5-fold cross-validated **Nearest-Centroid** and **One-vs-Rest Ridge Linear** accuracy (plus macro-F1 and lift over majority baseline) at every internal node, reporting both per-depth and overall predictability. The interactive **3D Embeddings** tab in `web/line-tree/` computes the same live 5-fold CV readout whenever you select an internal node.

### 3.6 Digit Normalization & Bottom-Up Leaf Consolidation

- **`--normalize-digits`** (available on `build`, `embed`, and `analyze-line-tree.sh`): folds ASCII digits `'0'..'9' -> '0'` in-memory during word extraction, PPM training, E-step scoring, and embedding computation so variable timestamps, IDs, and byte counts do not fragment Markov contexts. Raw `.ltidx` offsets, `extract` output, and Explorer line views remain untouched.
- **`--merge-threshold <bpb>`** (available on `build` and `analyze-line-tree.sh`): after top-down expansion finishes, computes pairwise symmetric cross-entropy divergence (`sym_kl` in bpb) between all leaves and greedily consolidates leaf pairs below `<bpb>`, retraining the merged leaf codec and compacting the tree before Euler-tour assignment.

Loading in Python / NumPy:

```python
import struct, numpy as np

# Option 1: Direct .npy export
E = np.load("events.npy")  # shape (N, L), dtype float32

# Option 2: Zero-copy memmap of .ltemb (also carries leaf_node_ids)
with open("events.ltemb", "rb") as f:
    magic, ver, flags, n_lines, n_codecs, _, fp = struct.unpack("<4sHHQIIQ", f.read(32))
    leaf_node_ids = np.frombuffer(f.read(4 * n_codecs), dtype="<u4")
E = np.memmap("events.ltemb", dtype="<f4", mode="r", offset=32 + 4 * n_codecs, shape=(n_lines, n_codecs))
```

---

### 3.7 `ecdc line-tree export` & Static Site Hosting (AWS S3 / CloudFront / GitHub Pages)

To publish one or more line-tree datasets as a pure static website (no backend, no `.ltidx` or raw source file needed), export each leaf as its own `leaves/node-<id>.jsonl` file plus a `manifest.json`:

```bash
# Single self-contained dataset site (ready for `aws s3 sync`)
ecdc line-tree export data/ \
  --ext jsonl \
  --index data.ltidx \
  --tree data.ltree.json \
  -o ./site \
  --name "Email Headers" \
  --description "33,831 email headers clustered by PPM entropy codecs" \
  --copy-ui

aws s3 sync ./site s3://my-bucket/line-tree-demo/
```

Exported folder layout:

```text
site/
├── index.html, styles.css, viewer.js, static-reader.js, ...   (with --copy-ui)
├── manifest.json          # Entrypoint manifest: tree, map, leaves/, embeddings/
├── tree.ltree.json
├── tree.ltmap             # Copied when assignments are external
├── leaves/
│   ├── node-3.jsonl
│   ├── node-5.jsonl
│   └── ...
└── embeddings/
    └── dump.ltemb         # Auto-discovered *.ltemb (or pass --embeddings)
```

For a **multi-dataset showcase** on AWS S3, host `web/line-tree/*` at the root alongside a `datasets.json` catalog:

```json
{
  "datasets": [
    { "id": "emails", "name": "Email Headers", "manifest": "./datasets/emails/manifest.json" },
    { "id": "logs", "name": "Server Logs", "manifest": "./datasets/logs/manifest.json" }
  ]
}
```

The viewer automatically shows a dataset switcher in the top bar and supports deep-linking via `?dataset=emails#node=4&tab=embeddings` or `?manifest=./datasets/emails/manifest.json`. You can also preview any exported folder locally with:

```bash
ecdc line-tree serve --dir ./site --host 127.0.0.1 --port 7879
```

---

### 3.8 `ecdc line-tree serve`

Serves the `web/line-tree/` Explorer UI alongside a dataset directory with full HTTP `Range` (`206 Partial Content`) support so the browser fetches only visible lines.

```bash
ecdc line-tree serve --dir ./dataset_dir [--host 127.0.0.1] [--port 7879]
```

---

## 4. Recipes & Tuning Guide

### Recipe A: Heterogeneous JSONL Event Logs (Recommended Default)

Uses the JSONL structural extractor (`k:<key>`, `t:<key>:<type>`, `v:<key>=<val>`) to cleanly separate distinct schemas and status classes:

```bash
ecdc line-tree build events.jsonl \
  -o events.ltree.json \
  --extractor jsonl \
  --order 3 --max-states 1024 \
  --criterion mdl --model-weight 1.0 \
  --models-dir ./models
```

### Recipe B: Small Files (< 5 MB) or Exploratory Deep Clustering

On small files, a single 1024-state byte Range codec can be ~50–100 KB, so strict `--criterion mdl --model-weight 1.0` may conservatively keep the tree at 1 leaf. For small files or finer exploratory trees, use either **held-out validation** or a smaller `--max-states` / `--model-weight`:

```bash
# Option 1: Dictionary-size agnostic held-out validation (prevents overfitting without pricing model size)
ecdc line-tree build small_sample.jsonl \
  -o small.ltree.json \
  --extractor jsonl \
  --order 2 --max-states 256 \
  --criterion heldout --val-fraction 0.15 --min-bpb-gain 0.05 \
  --min-leaf-records 25

# Option 2: Softened MDL model weight
ecdc line-tree build small_sample.jsonl \
  -o small.ltree.json \
  --order 2 --max-states 128 \
  --criterion mdl --model-weight 0.1 \
  --min-leaf-records 25
```

### Recipe C: Multi-Gigabyte Raw Server / Application Logs

Prebuild the index once, use external `.ltmap` assignments, and cap `--max-leaves` with `best-first` expansion to focus splits on the highest-entropy log families:

```bash
ecdc line-tree index prod.log -o prod.ltidx
ecdc line-tree build prod.log \
  --index prod.ltidx \
  -o prod.ltree.json \
  --map-out prod.ltmap \
  --extractor ascii-word \
  --order 3 --max-states 2048 \
  --expansion best-first --max-leaves 64 --max-depth 8 \
  --threads $(nproc)
```

### Recipe D: CSV / TSV or Custom-Delimited Records

```bash
ecdc line-tree build records.tsv \
  -o records.ltree.json \
  --extractor 'delim:	' \
  --criterion data-bits --min-bpb-gain 0.10
```

### Recipe E: Fuzzy Cluster Boundaries (Soft EM)

When regimes overlap heavily and hard winner-take-all EM oscillates, enable annealed/soft Boltzmann responsibilities:

```bash
ecdc line-tree build mixed.jsonl \
  -o mixed.ltree.json \
  --em-mode soft --temperature 1.5 --em-iters 10
```

### Recipe F: Sharded Directories & Multi-File Dumps (`analyze-line-tree.sh`)

`ecdc line-tree` natively accepts a **directory** or a **list of shard files** (e.g. `message_headers.part-00000.jsonl` … `part-00021.jsonl`) as a single virtual concatenated dataset—no `cat` step required:

```bash
# Direct CLI: index + build + serve keeping raw dump directory clean
ecdc line-tree build /path/to/dump \
  --ext jsonl \
  --index /tmp/dump-out/dump.ltidx \
  -o /tmp/dump-out/dump.ltree.json \
  --models-dir /tmp/dump-out/models \
  --extractor jsonl

ecdc line-tree serve --dir /tmp/dump-out --source-dir /path/to/dump --port 7879

# Or one-command wrapper script (builds release ecdc if needed, indexes, clusters, inspects, and serves):
./scripts/analyze-line-tree.sh /path/to/dump --serve

# Or pass an explicit file list:
./scripts/analyze-line-tree.sh /path/to/dump/message_headers.part-*.jsonl --out-dir /tmp/dump-out --serve
```

In multi-file mode, `.ltree.json` records each shard's `filename`, `file_size`, `offset_start`, `line_start`, `line_count`, and `fingerprint` under `source.files`, and the web viewer displays `<shard_filename>:<local_line>` next to every record while performing block-level `File.slice()` / HTTP `Range` reads across shards.

---

## 5. Using the Interactive Line-Tree Explorer (`web/line-tree/`)

The web viewer accesses multi-gigabyte datasets at the block level—never loading the whole file into browser memory.

### Opening a Dataset

1. **Local Server Mode (Zero-Click):** Run `ecdc line-tree serve --dir <folder> --port 7879` and open `http://127.0.0.1:7879`. The viewer queries `/api/manifest` and opens the dataset automatically using HTTP `Range` requests.
2. **Direct Local Folder (Chromium File System Access API):** Open `web/line-tree/index.html` (or click **Line-Tree Explorer** in Entropy Codec Studio), click **Open Folder**, and pick the directory containing your source file, `.ltidx`, `.ltree.json`, optional `.ltmap`, and optional `models/*.ecdc`. Reads execute directly via zero-copy `File.slice()`.
3. **Multi-File / Drag-and-Drop (All Browsers):** Click **Open Files…** or drag-and-drop the `.ltree.json`, `.ltidx`, source file (and `.ltmap` if external) onto the page.

### Browsing & Inspection Features

- **Tree & Icicle Views:** Toggle between the collapsible **Tree** list and an interactive **Icicle** partition chart (sized by line count or byte volume, colored from green = low `bpb` to red = high `bpb`). Filter clusters by word or `#node_id`.
- **Leaf & Subtree Browsing:** Clicking any internal node browses the union of all descendant leaves in $O(1)$ thanks to the Euler-tour `member_start..member_start + record_count` layout.
- **Discriminative Word Chips:** Click any word chip in the node header to highlight occurrences across the current page of lines.
- **Exemplars vs. Outliers:** Switch tabs between **All Members**, **Exemplars** (lowest `bpb` prototypical lines), and **Outliers** (highest `bpb` anomalies).
- **Display Modes:** Switch between **Auto (JSON / Raw)**, **Raw Line**, **Pretty JSON**, and **Surprisal Heatmap (WASM)** (when `--models-dir` was used during `build`, each byte is shaded by its exact bit surprisal under that node's `.ecdc` codec).
- **Streaming Subtree Export:** Click **Export Subtree…** to stream every line in the selected leaf or subtree directly to disk via `showSaveFilePicker()` (or browser download).

---

## 6. Output Files & On-Disk Layout

| File                    | Required                               | Purpose                                                                                                                                                                                     |
| ----------------------- | -------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `<input>`               | Yes                                    | Original unmodified source file (read at the block level via byte offsets).                                                                                                                 |
| `<input>.ltidx`         | Yes                                    | Binary fixed-stride line-position index (`LTIX` v1, 64-byte CRC-checked header + $N+1$ offsets).                                                                                            |
| `<out>.ltree.json`      | Yes                                    | Tree topology, config, summary metrics, per-node stats, `top_words`, exemplars/outliers, and Euler-tour ranges (`member_start`, `record_count`). Inline assignments when $N \le 250{,}000$. |
| `<out>.ltmap`           | For $N > 250\text{k}$ (or `--map-out`) | Binary Euler-tour `leaf_order` (`u32` line IDs) + per-line `leaf_bpb` (`f32`) paged in 64 KiB blocks by the viewer.                                                                         |
| `models/node-<id>.ecdc` | Optional (`--models-dir`)              | Standard `.ecdc` codecs for each node—usable with `ecdc encode`/`analyze` or the viewer's WASM surprisal heatmap.                                                                           |

---

## 7. Rust Library API

Add `entropy-codec` (zero external dependencies; `#![no_std]`-compatible for in-memory slices, or `std` feature for indexed disk files):

### In-Memory Clustering (`SliceLineSource`)

```rust
use entropy_codec::line_tree::{
    build_line_tree, serialize_tree_json, LineTreeConfig, SliceLineSource, SplitCriterion,
    WordExtractor,
};

let data: &[u8] = b"{\"kind\":\"http\",\"status\":200}\n...\n";
let source = SliceLineSource::new(data);

let cfg = LineTreeConfig {
    extractor: WordExtractor::jsonl_default(),
    ppm_order: 3,
    ppm_max_states: 512,
    criterion: SplitCriterion::MdlTwoPart {
        model_weight: 1.0,
        min_gain_bits: 0.0,
        min_rel_gain: 0.02,
    },
    ..LineTreeConfig::default()
};

let tree = build_line_tree(&source, "events.jsonl", None, &cfg)?;
println!(
    "Built {} leaves: {:.2} bpb -> {:.2} bpb",
    tree.leaf_count(),
    tree.root_bpb(),
    tree.tree_leaf_bpb()
);

let json = serialize_tree_json(&tree, None);
```

### Indexed Disk File Clustering (`FileLineSource`, requires `std` feature)

```rust
use std::path::{Path, PathBuf};
use entropy_codec::line_tree::{
    build_index_file, build_line_tree, load_index_file, FileLineSource, LineTreeConfig,
};

let src = Path::new("events.jsonl");
let idx_path = Path::new("events.ltidx");
build_index_file(src, idx_path, b'\n', false)?;
let index = load_index_file(idx_path)?;

let source = FileLineSource::new(PathBuf::from(src), index);
let tree = build_line_tree(&source, "events.jsonl", Some("events.ltidx".into()), &LineTreeConfig::default())?;
```

---

## 8. Troubleshooting

- **Tree stopped at 1 leaf (root only):**
  - Check `record_count` vs `2 * --min-leaf-records` (default `128`) and `raw_bytes` vs `2 * --min-leaf-bytes` (default `16384`).
  - On small files (< 5 MB), strict `--criterion mdl --model-weight 1.0` charges the full serialized `.ecdc` dictionary size (~15–80 KB per child). Lower `--max-states`, reduce `--model-weight` (e.g. `0.1`), or switch to `--criterion heldout`.
- **Fingerprint mismatch warning in viewer:**
  - `.ltidx` records the source file's exact size and a 64-bit FNV-1a hash of the first and last 64 KiB. If the source file was modified after indexing, re-run `ecdc line-tree index` and `ecdc line-tree build`.
- **Surprisal Heatmap shows plain text in viewer:**
  - Pass `--models-dir ./models` when running `ecdc line-tree build` and ensure the `models/` directory is present in the folder you open or serve, alongside `ecdc.wasm`.
