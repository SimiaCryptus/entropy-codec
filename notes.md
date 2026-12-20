# Plan: Packaging `entropy-codec` as a General-Purpose Dataset Analysis & Codec Studio

## 1. Vision & Goals

`entropy-codec` (`ecdc`) has evolved beyond a compression research demo into a component-based tool for **unsupervised dataset analysis, hierarchical clustering, codec synthesis, and interactive visual exploration**. The core pieces—`ecdc line-tree`, per-node Markov/PPM codecs, `.ltemb` BPB embeddings, the contrastive Codec Lab, the Codec Test Bench, `install.sh`, and the GitHub release pipeline—already exist.

What remains is packaging these pieces into a cohesive, repeatable experience for **any dataset**, with **Wikipedia (`enwik9`)** positioned clearly as the built-in **reference dataset & live demo**:

1. **Generalize the Studio UI** so it natively loads any `ecdc` dataset bundle (JSONL, logs, CSV/TSV, document directories, or `.ecar` archives) with adaptive record rendering, while keeping Wikipedia as the default hosted showcase.
2. **Unify & complete the embedded local UI server** (`ecdc ui --dataset <dir>`) so a single installed binary serves the full Studio UI + HTTP `Range` dataset endpoints without needing a repo checkout.
3. **Ship an Agent & Human Kit**: leverage `install.sh` + GitHub Releases to install `ecdc`/`ecar`, paired with a zero-dependency Node.js reference script (`ecdc-analyze.mjs`) that ingests input data, builds the tree + codecs + embeddings + manifest, prints an agent-readable summary, and launches the UI.
4. **Integrate discoverable onboarding docs** (`onboarding.md` + `docs.html`) for both humans and AI coding agents directly into the Studio UI, hosted site (`ecdc.cognotik.com`), and release artifacts.

---

## 2. Current-State Audit (Gaps to Close)

| Area                                                                            | Current State                                                                                                                                                                                                                                                   | Gap                                                                                                                                                                                                 |
| ------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Studio Frontend (`web/`)**                                                    | `web/index.html` and `web/app.js` hard-code Wikipedia terminology (`All Wikipedia (#0)`, `Search 157k Wikipedia articles`, `DEFAULT_WIKI_URL = './wiki/data'`) and assume `ExplodedUrlSource`/`TarBlobSource` with `index.json` + `.sfx` wikitext.              | Cannot open generic `ecdc line-tree` outputs directly in the unified Studio; two incompatible manifest schemas exist (`wiki-tree-overlay` vs. `ecdc-line-tree-export`).                             |
| **Native UI Server (`crates/entropy-codec-cli/src/server.rs`)**                 | `ecdc ui` embeds only 5 legacy files (`index.html`, `styles.css`, `app.js`, `backend.js`, `wasm-bridge.js`). It does not embed `active-codec-store.js`, `logger.js`, `tree/*`, `wiki/*`, or `bench/*`, and has no `--dataset` mount or HTTP `Range` support.    | Running `ecdc ui` from an installed binary serves a broken Studio UI and cannot mount a local dataset.                                                                                              |
| **Line-Tree Server & Export (`crates/entropy-codec-cli/src/line_tree_cli.rs`)** | `ecdc line-tree serve` and `export --copy-ui` look for `web/line-tree/index.html` on disk, which no longer exists after the Studio unification.                                                                                                                 | Broken when run from an installed binary (and even inside the repo).                                                                                                                                |
| **Release Pipeline (`.github/workflows/release.yml` & `install.sh`)**           | `install.sh` already installs `ecdc` + optional `ecar` with SHA-256 verification and is hosted at `https://ecdc.cognotik.com/install.sh`. However, `release.yml` only builds `--bin ecdc` (omitting `ecar`) and does not attach kit scripts or onboarding docs. | Release archives omit `ecar` and agent-kit assets; no smoke test for `ecdc ui --dataset` or `line-tree`.                                                                                            |
| **Analysis Wrapper Scripts (`scripts/`)**                                       | `scripts/analyze-line-tree.sh` (Bash, assumes repo checkout) and `scripts/build-wiki-tree.sh` + `extract-wiki-lines.py` (Python + repo checkout).                                                                                                               | No portable, cross-platform, zero-dependency Node.js entrypoint that works outside the repo using an installed `ecdc` binary.                                                                       |
| **Onboarding & Discoverability**                                                | Technical docs exist in `docs/` (`line-tree.md`, `cli.md`, `model.md`), linked externally to GitHub inside `More ▾`.                                                                                                                                            | No unified human + agent `onboarding.md`, no in-app Docs/Onboarding reader, no `<link rel="alternate" type="text/markdown">`, and no "Analyze Your Own Data" affordance on the live Wikipedia demo. |

---

## 3. Target Architecture

### 3.1 Unified Dataset Contract (`manifest.json`)

Standardize on a single manifest format (`format: "ecdc-dataset"`, `version: 1`) while retaining backward-compatible readers for legacy `wiki-tree-overlay` and `ecdc-line-tree-export` manifests:

```json
{
  "format": "ecdc-dataset",
  "version": 1,
  "name": "Production API Logs",
  "description": "120,000 JSONL events clustered by PPM Markov entropy codecs",
  "record_format": "jsonl",
  "record_count": 120000,
  "tree": "tree.ltree.json",
  "map": "tree.ltmap",
  "source": {
    "kind": "indexed-lines",
    "index": "corpus.ltidx",
    "files": ["corpus.jsonl"],
    "meta": "records.meta.json"
  },
  "leaves_dir": "leaves",
  "embeddings": [
    { "name": "Leaf Codecs (64d)", "file": "embeddings/leaves.ltemb", "num_codecs": 64 },
    { "name": "Coarse Basis (16d)", "file": "embeddings/above-leaf-1.ltemb", "num_codecs": 16 }
  ],
  "models": {
    "0": "models/node-0.ecdc",
    "1": "models/node-1.ecdc"
  },
  "summary": "summary.json"
}
```

Supported `source.kind` backends behind a single JS interface (`CorpusSource`):

- **`indexed-lines`**: Random-access `O(1)` line reads via `.ltidx` + HTTP `Range` (`206 Partial Content`) or `File.slice()` — handles multi-GB datasets with zero duplication.
- **`exported-leaves`**: Static per-leaf files (`leaves/leaf-<id>.jsonl`) from `ecdc line-tree export` — ideal for static S3/GitHub Pages hosting.
- **`wiki-archive`**: Existing `ExplodedUrlSource` / `TarBlobSource` (`.ecar` / `.ecdc.tar` + `index.json` + `.sfx` decoding) used for the Wikipedia reference demo.

Supported `record_format` values: `jsonl` | `text` | `markdown` | `wikitext` | `csv`.

### 3.2 End-to-End User & Agent Flow

```mermaid
flowchart LR
    Install["curl -fsSL https://ecdc.cognotik.com/install.sh | sh<br/>(installs ecdc + ecar)"] --> Script["curl -fsSL https://ecdc.cognotik.com/ecdc-analyze.mjs -o ecdc-analyze.mjs"]
    Input["User Dataset<br/>(JSONL / logs / CSV / dir of docs)"] --> Run["node ecdc-analyze.mjs &lt;input&gt; -o ./analysis"]
    Script --> Run
    Run --> Build["ecdc line-tree index + build + embed + probe"]
    Build --> Out["./analysis/<br/>manifest.json · tree.ltree.json · tree.ltmap<br/>embeddings/*.ltemb · models/*.ecdc · summary.json"]
    Out --> Agent["Agent reads summary.json / --json stdout"]
    Out --> UI["ecdc ui --dataset ./analysis<br/>→ http://127.0.0.1:7878"]
```

---

## 4. Phased Implementation Plan

### Phase 1: Unify & Embed the Studio Server in `ecdc`

**Goal:** Running `ecdc ui --dataset <dir>` from any installed binary launches the complete, working Studio UI backed by the local dataset (with zero external files or repo checkout required).

1. **Embed all `web/` Studio assets into `ecdc`**:
   - Add a `crates/entropy-codec-cli/build.rs` (or asset table in `server.rs`) that embeds all runtime files under `web/` (`index.html`, `styles.css`, `app.js`, `backend.js`, `wasm-bridge.js`, `active-codec-store.js`, `logger.js`, `docs.html`, `onboarding.md`, `tree/*`, `wiki/*`, `bench/*`, icons, manifest) with proper MIME types.
   - Support `--web-dir <path>` to override embedded assets during frontend development.
2. **Add dataset mounting & HTTP `Range` serving to `ecdc ui`**:
   - Extend `ecdc ui` CLI flags in `crates/entropy-codec-cli/src/main.rs` and `server.rs`:
     - `--dataset <dir>` (mount a dataset directory containing `manifest.json`, `tree.ltree.json`, `.ltmap`, `.ltidx`, `embeddings/`, `models/`, `leaves/`)
     - `--source-dir <dir>` (optional fallback directory for raw source files referenced by `.ltidx`)
     - `--codec <model.ecdc>` (existing preloaded codec flag)
     - `--host <addr>` (default `127.0.0.1`), `--port <port>` (default `7878`), `--open` (optional browser launch)
   - Add endpoints to `server.rs`:
     - `GET /api/dataset` — returns `{ mounted: true, baseUrl: "/dataset", manifest: ... }` when `--dataset` is set (or `{ mounted: false }` otherwise).
     - `GET /dataset/*` (with full `Range: bytes=start-end` → `206 Partial Content`, `HEAD`, `Accept-Ranges: bytes`, path-traversal sanitization) — reuse the Range-serving logic from `line_tree_cli.rs`.
3. **Unify `ecdc line-tree serve` and fix `ecdc line-tree export --copy-ui`**:
   - Route `ecdc line-tree serve --dir <dir> [--source-dir <dir>] [--host ...] [--port ...]` directly into the unified `server::run_ui_server(...)` so there is only one HTTP server implementation.
   - Update `ecdc line-tree export --copy-ui` to write the embedded Studio assets (plus `ecdc.wasm` if available) into the export directory, and emit the unified `manifest.json` fields (`models`, `embeddings`, `tree`, `map`, `leaves_dir`, `record_format`).
4. **Tests**:
   - Add an integration test in `crates/entropy-codec-cli/tests/` that runs `ecdc line-tree build` on a small fixture JSONL file, starts `ecdc ui --dataset <tmp> --port 0`, and asserts `200 OK` on `/`, `/app.js`, `/tree/tree-viz.js`, `/api/health`, `/api/dataset`, and `206 Partial Content` on `/dataset/tree.ltmap`.

---

### Phase 2: Decouple the Studio UI from Wikipedia (General Dataset + Reference Demo)

**Goal:** The Studio UI treats any dataset as a first-class citizen, with Wikipedia (`enwik9`) cleanly packaged as the built-in reference demo.

1. **Introduce `CorpusSource` & `DatasetStore` abstractions (`web/data/`)**:
   - Create `web/data/corpus-source.js` defining a common interface:
     - `label`, `recordCount`, `recordFormat`, `capabilities` (`{ search, random, redirects, wikitext }`)
     - `getRecordMeta(index)` → `{ index, title, subtitle, byteLength, codecId? }`
     - `readRecordBytes(index)` → `Promise<Uint8Array>`
     - `search(query, limit)` → `Array<{ index, title, subtitle }>`
   - Implement three adapters:
     - `IndexedLineSource`: reads `.ltidx` header/offsets via `Range`/`File.slice()` and fetches individual lines on demand; extracts display titles from JSONL fields (e.g. `title`/`id`/`event`/`type`/`path`), optional `records.meta.json`, or first-line preview.
     - `ExportedLeafSource`: reads `leaves/leaf-<id>.jsonl` from `ecdc line-tree export` bundles.
     - `WikiArchiveSource`: wraps existing `ExplodedUrlSource` / `TarBlobSource` + `WasmSfxDecoder`.
   - Generalize `web/tree/wiki-tree-store.js` → `web/tree/dataset-tree-store.js` (keeping a re-export shim if needed) to accept `ecdc-dataset`, `ecdc-line-tree-export`, and `wiki-tree-overlay` manifests seamlessly.
2. **Boot-time source resolution in `web/app.js`**:
   - Priority order on startup:
     1. Query param `?dataset=<url>` (load remote/relative `ecdc-dataset` bundle).
     2. Native server auto-mount: probe `/api/dataset`; if `mounted: true`, load `/dataset` automatically.
     3. Fallback: load the hosted Wikipedia reference demo (`./wiki/data`), and show a dismissible pill/banner: _"Reference Demo: Wikipedia (enwik9) — [Analyze Your Own Data →]"_.
3. **Generalize UI copy & adaptive Record Reader (`web/index.html`, `web/app.js`)**:
   - Update page title and generic labels:
     - `<title>ecdc — Entropy Codec Studio</title>`
     - Workspace nav: `Explorer`, `Record` (switches to `Article` when `recordFormat === 'wikitext'`), `Codec Lab`, `Test Bench`.
     - Search placeholder: `Search <N> records (press /)…` (or `articles` for Wikipedia).
     - Root node title: `<manifest.name> (#0)` instead of `All Wikipedia (#0)`; Embeddings scope: `Whole Dataset` instead of `Whole Wikipedia`.
   - Adaptive **Rendered** tab in the Record workspace:
     - `wikitext` → existing `wikitextToMarkdown` + infobox + categories + internal link navigation.
     - `jsonl` → syntax-highlighted formatted JSON + key-value summary header.
     - `markdown` → `marked.parse(...)`.
     - `text` / `csv` → clean monospace/table preview.
   - Ensure **Surprisal**, **Pareto Plot**, **Histogram**, **+Pos / -Neg Contrastive Codec Lab**, and **Test Bench** all operate on `readRecordBytes(index)` with zero Wikipedia-specific assumptions.
4. **Update Source Switcher Modal (`#source-dialog`)**:
   - Offer clear, dataset-first options:
     - **Open Local Dataset Folder…** (picks a directory containing `manifest.json` + `tree.ltree.json` + `.ltmap` + `.ltemb` + `models/` + `.ltidx`/source or `leaves/`).
     - **Load Dataset from URL…** (any static-hosted `ecdc-dataset` folder).
     - **Open Local `.ecar` / `.tar` Archive…**
     - **Load Wikipedia Reference Demo** (one-click return to `./wiki/data`).

---

### Phase 3: Downloadable Agent Kit & Node.js Reference Script (`ecdc-analyze.mjs`)

**Goal:** A human or AI coding agent can go from zero to a built entropy tree + codec set + embeddings + running Studio UI in two commands, using only `curl`/`sh` + Node.js (v18+, zero `npm install`).

1. **Author `scripts/ecdc-analyze.mjs`** (single-file, zero-dependency ES module, `#!/usr/bin/env node`):
   - **Tool bootstrap**:
     - Locates `ecdc` via `--ecdc <path>`, `ECDC_BIN`, `PATH`, or `~/.local/bin/ecdc`.
     - If missing and `--auto-install` is passed (or interactive prompt), downloads and executes `https://ecdc.cognotik.com/install.sh`; otherwise prints the exact one-line install command and exits non-zero.
   - **Flexible input ingestion** (no Python required):
     - Single file (`.jsonl`, `.ndjson`, `.log`, `.txt`, `.csv`, `.tsv`) → indexed directly in place (zero copy).
     - Multiple files or directory of line files (`--ext jsonl`) → passed directly to `ecdc line-tree`.
     - Directory of multi-line documents (`--mode docs`, e.g. `.md`, `.txt`, `.rs`, `.js`, `.py`) → packs each file into a single normalized line in `<out>/corpus.lines` + `<out>/records.meta.json` (`[{ title, path, rawBytes }]`) so any codebase or document folder can be analyzed as a tree.
   - **Presets (`--preset`)**:
     - `jsonl` (default for `.jsonl`): `--extractor jsonl --order 4 --max-states 512 --target-nodes 128`
     - `logs`: `--extractor ascii-word --normalize-digits --order 4 --max-states 512 --target-nodes 128`
     - `docs` / `text`: `--extractor unicode-word --order 4 --max-states 512 --target-nodes 128`
     - `fast`: smaller sample/target sizes (`--target-nodes 64 --order 3 --max-states 256`) for quick iteration
     - All underlying `ecdc line-tree build` flags (`--target-nodes`, `--order`, `--max-states`, `--min-leaf-records`, `--merge-threshold`, `--embed-max-line-bytes`, `--threads`, `--normalize-digits`) remain overridable.
   - **Pipeline steps executed automatically**:
     1. `ecdc line-tree index` → `<out>/corpus.ltidx`
     2. `ecdc line-tree build` → `<out>/tree.ltree.json`, `<out>/tree.ltmap`, `<out>/models/node-*.ecdc`, `<out>/embeddings/leaves.ltemb`, `<out>/collections/`
     3. Optional coarse basis embedding (`above-leaf-1.ltemb`) via `ecdc line-tree embed` when `collections/above-leaf-1` exists
     4. `ecdc line-tree probe` + `ecdc line-tree inspect --depth 3`
     5. Emit unified `<out>/manifest.json` (`format: "ecdc-dataset"`, `version: 1`) and `<out>/summary.json` (total records, bytes, root/leaf bpb, leaf count, probe accuracy, top clusters with discriminative words & sample titles, artifact paths)
     6. Optional `--export-static <dir>` to produce a static-hostable bundle (`ecdc line-tree export --copy-ui`)
     7. Launch UI via `ecdc ui --dataset <out> --source-dir <src> --port <port>` (default on unless `--no-serve` is passed for headless/agent runs).
   - **Agent-friendly CLI ergonomics**:
     - `--json`: prints `summary.json` to stdout for deterministic parsing by AI agents.
     - `--no-serve`: build-only mode (exits `0` after writing artifacts & summary).
     - `node ecdc-analyze.mjs prompt`: prints a compact, self-contained system prompt / cheatsheet for AI agents covering `ecdc-analyze.mjs` and key `ecdc` subcommands.
     - `node ecdc-analyze.mjs serve <out-dir> [--port 7878]`: re-opens the Studio UI on a previously built analysis directory.
2. **Keep `scripts/build-wiki-tree.sh` as the reference demo pipeline**:
   - Align its emitted `manifest.json` with the unified schema (preserving `wiki-tree-overlay` compatibility) and document it as the reference example for large `.ecar` archive ingestion.

---

### Phase 4: Release & Deployment Pipeline Updates

**Goal:** `install.sh`, GitHub Releases, and `https://ecdc.cognotik.com/` distribute the exact same up-to-date binaries, agent kit script, and onboarding docs.

1. **Update `.github/workflows/release.yml`**:
   - Build both `--bin ecdc` and `--bin ecar` for every target in the matrix (ensuring `web/` assets are embedded in `ecdc`).
   - Package `ecdc`, `ecar`, `README.md`, `docs/onboarding.md`, and `scripts/ecdc-analyze.mjs` into each release archive.
   - Also publish standalone `ecdc-analyze.mjs` and `onboarding.md` directly on the GitHub Release alongside `install.sh` and `SHA256SUMS.txt`.
   - Expand the native smoke test to verify:
     - `ecdc train` + `ecdc sfx` round-trip (existing)
     - `ecdc line-tree build` on `README.md`
     - `ecdc ui --dataset ...` serves `/` and `/api/dataset`
2. **Update `install.sh`**:
   - Keep default behavior clean (installs `ecdc` and `ecar` to `~/.local/bin`).
   - Add an optional `--with-kit` flag (or `ENTROPY_CODEC_WITH_KIT=1`) that also installs `ecdc-analyze.mjs` alongside `ecdc` (or into `~/.local/share/entropy-codec/`), while keeping single-file `curl -fsSL https://ecdc.cognotik.com/ecdc-analyze.mjs` working independently.
3. **Update `deploy.sh`**:
   - Upload `scripts/ecdc-analyze.mjs` → `s3://${BUCKET}/ecdc-analyze.mjs` (`application/javascript; charset=utf-8`, `no-cache`).
   - Upload `docs/onboarding.md` → `s3://${BUCKET}/onboarding.md` (`text/markdown; charset=utf-8`, `no-cache`).
   - Upload `web/docs.html` (and any supporting `docs/*.md` files linked from the reader) → `s3://${BUCKET}/docs.html` and `s3://${BUCKET}/docs/`.
   - Add `ecdc-analyze.mjs`, `onboarding.md`, and `docs.html` to the `--exclude` list of the `web/` sync if sourced outside `web/` so `--delete` never removes them.

---

### Phase 5: Human & Agent Onboarding Documentation + UI Discoverability

**Goal:** Both humans and AI coding agents immediately discover how to analyze their own data, install the kit, run the pipeline, and inspect results—directly from the Studio UI and via raw Markdown URLs.

1. **Author `docs/onboarding.md`** (following the Cognotik Tools onboarding convention):
   - **Quick Links header**:
     - Live Studio & Reference Demo: `https://ecdc.cognotik.com/`
     - Binary Installer (`ecdc` + `ecar`): `https://ecdc.cognotik.com/install.sh`
     - Zero-Dep Node.js Kit (`ecdc-analyze.mjs`): `https://ecdc.cognotik.com/ecdc-analyze.mjs`
     - Docs Reader (HTML): `https://ecdc.cognotik.com/docs.html`
     - Raw Onboarding Markdown (for agents): `https://ecdc.cognotik.com/onboarding.md`
   - **Section 1 — 60-Second Quick Start**: two copy-pasteable commands (`install.sh` + `curl ... ecdc-analyze.mjs` + `node ecdc-analyze.mjs <data>`).
   - **Section 2 — Input Formats & Presets**: JSONL, logs, CSV/TSV, document directories (`--mode docs`), and how to tune `--extractor`, `--normalize-digits`, `--target-nodes`, `--order`, `--max-states`.
   - **Section 3 — Output Artifacts & `manifest.json` Schema**: what each generated file (`tree.ltree.json`, `.ltmap`, `.ltidx`, `embeddings/*.ltemb`, `models/node-*.ecdc`, `summary.json`) contains and how to use the resulting codecs directly with `ecdc encode` / `decode` / `analyze` / `bank-analyze`.
   - **Section 4 — AI Agent Workflow & Verification Loop**:
     1. Run `node ecdc-analyze.mjs <input> -o ./out --no-serve --json`
     2. Read `summary.json` / stdout JSON to inspect cluster hierarchy, BPB gains, discriminative vocabulary, and split-predictability probe accuracy
     3. Extract target clusters (`ecdc line-tree extract`), train contrastive/specialized codecs (`ecdc train`), or score new records (`ecdc analyze` / `ecdc bank-analyze`)
     4. Hand off interactive inspection to a human with `node ecdc-analyze.mjs serve ./out` (or `ecdc ui --dataset ./out`)
   - **Section 5 — Studio UI Walkthrough**: Explorer (Tree/Icicle + Exemplars/Outliers + 3D PCA/t-SNE Embeddings), Record Reader (Rendered/Raw/Surprisal/Pareto/Histogram), Contrastive Codec Lab, and Codec Test Bench.
   - **Section 6 — Troubleshooting & Large-Dataset Tips**.
2. **Create `web/docs.html` (In-App Documentation & Onboarding Reader)**:
   - Renders `onboarding.md` (default) and key `docs/*.md` guides (`line-tree.md`, `cli.md`, `model.md`, `composable-architecture.md`) using the existing `marked` setup and Studio dark theme.
   - Includes a **"Copy Quickstart"** button, **"Copy Raw Markdown"** button, **"Raw `.md`" link**, and `<link rel="alternate" type="text/markdown" href="./onboarding.md" />`.
   - Works identically on `https://ecdc.cognotik.com/docs.html` and offline inside `ecdc ui` (`http://127.0.0.1:7878/docs.html`).
3. **Make Onboarding Discoverable in the Studio UI (`web/index.html`, `web/app.js`)**:
   - Add `<link rel="alternate" type="text/markdown" href="./onboarding.md" title="Agent & Human Onboarding Guide" />` in `web/index.html` `<head>`.
   - Promote **"Docs / Kit"** to a top-level button in `.codec-pill-bar` (next to `Source…`), opening a compact **"Use on Your Own Data"** quick-start dialog with:
     - One-click copyable `install.sh` + `ecdc-analyze.mjs` commands
     - Button to **Open Local Dataset Folder…**
     - Links to **Full Onboarding Guide (`docs.html`)** and **Raw `onboarding.md` (for Agents)**
   - Add `Agent Onboarding (onboarding.md)` and `Docs Reader` to the `More ▾` dropdown and the `About` modal.
   - Show a subtle context badge when the Wikipedia reference demo is active (`Demo: Wikipedia · Analyze your own data →`) that opens the quick-start dialog.
   - Update `README.md` top section to link prominently to `docs/onboarding.md`, `ecdc-analyze.mjs`, and `https://ecdc.cognotik.com/docs.html`.

---

## 5. Verification & Acceptance Criteria

1. **Unit & CLI Integration Tests**:
   - `cargo test --workspace` and `cargo check -p entropy-codec --no-default-features` pass.
   - Integration test confirms `ecdc ui --dataset <dir>` serves all Studio JS/CSS/HTML modules, `/docs.html`, `/onboarding.md`, `/api/dataset`, and HTTP `206` Range reads on `.ltidx`/`.ltmap`/`.ltemb`.
2. **End-to-End Agent Kit Smoke Test**:
   - In a clean temp directory _outside_ the repo, run:
     - `node scripts/ecdc-analyze.mjs <sample.jsonl> -o /tmp/test-out --no-serve --json` → valid JSON summary, `manifest.json`, `tree.ltree.json`, `tree.ltmap`, `embeddings/leaves.ltemb`, `models/node-*.ecdc`.
     - `node scripts/ecdc-analyze.mjs <docs-dir> --mode docs -o /tmp/test-docs --no-serve --json` → packs files, builds tree, writes `records.meta.json` + `manifest.json`.
     - `node scripts/ecdc-analyze.mjs serve /tmp/test-out --port 7888` → Studio opens in browser showing the custom dataset (tree, 3D embeddings, formatted JSONL/doc records, surprisal heatmap, node codecs, contrastive lab) with zero console errors.
3. **Reference Demo Regression Check**:
   - Static `web/` + `./wiki/data` continues to boot into the Wikipedia reference demo with all 4 workspaces (`Explorer`, `Article`, `Codec Lab`, `Test Bench`), 3D embeddings, and existing Playwright E2E tests (`e2e/`) passing.
4. **Discoverability Check**:
   - On both `ecdc.cognotik.com` and local `ecdc ui`, `Docs / Kit` is visible in the topbar, `docs.html` renders `onboarding.md`, and `curl -fsSL https://ecdc.cognotik.com/onboarding.md` and `curl -fsSL https://ecdc.cognotik.com/ecdc-analyze.mjs` return `200 OK`.

---

## 6. Recommended Execution Order

1. **Phase 1** (Embed full `web/` in `ecdc` + unify `ecdc ui --dataset` & `line-tree serve`) — unlocks local serving for every subsequent phase.
2. **Phase 2** (`CorpusSource` + unified `manifest.json` + generic Studio UI + Wikipedia as reference demo) — makes the UI truly dataset-agnostic.
3. **Phase 3** (`scripts/ecdc-analyze.mjs` zero-dep Node.js kit) — turns the pipeline into a two-command workflow for humans and agents.
4. **Phase 5** (`docs/onboarding.md`, `web/docs.html`, topbar quickstart/discoverability) — documents the finalized commands, schema, and UI.
5. **Phase 4** (`.github/workflows/release.yml`, `install.sh`, `deploy.sh`) — ships the complete binaries, kit script, and onboarding docs to GitHub Releases and `ecdc.cognotik.com`.
