# Research & Refactoring Methodology

This document defines the **standard scientific and engineering methodology** governing all phase-by-phase compression research and refactoring tracked in the central roadmap: **[Hutter-Inspired Strategy & Refactor Roadmap](hutter-inspired-roadmap.md)**.

Every human contributor and autonomous coding agent working on a phase **must** follow this protocol so that every claim is backed by reproducible measurements, lossless proofs, and net Global MDL gains.

---

## 1. Core Principles

1. **Single-Variable Controlled Ablations:** Change one strategy slot or hyperparameter per experiment run. Never bundle two unrelated algorithmic changes into a single benchmark row before measuring their individual contributions.
2. **Global MDL as Ground Truth:** Compression ratio on payloads alone is not enough. Every candidate strategy is judged on **net total archive bytes**:
   $$\Delta_{\text{net}} = \left(\text{ArchiveBytes}_{\text{new}} + \text{DecompressorBytes}_{\text{new}}\right) - \left(\text{ArchiveBytes}_{\text{base}} + \text{DecompressorBytes}_{\text{base}}\right)$$
   A strategy that saves 5 MB of `.sfx` payload while adding a 7 MB model is a **net regression (+2 MB)** and must be rejected or compressed further.
3. **Preserve $O(1)$ Random Access by Default:** Unless a phase explicitly targets an opt-in block/solid mode (e.g., Phase 2C micro-solid blocks), every `.sfx` article must remain independently decodable in $O(1)$ seek + decode time with bounded RAM.
4. **Immutable Baselines & Run Ledgers:** Every run produces a timestamped JSON artifact in `research/runs/` stamped with the exact git commit SHA, dirty status, and CLI arguments, diffed automatically against `research/baselines/baseline-v0.json`.
5. **Write Down Negative Results:** Failed hypotheses, surprising bottlenecks, and rejected ideas are **first-class research outputs** and must be logged in `research/notes/` so future agents do not repeat dead ends.

---

## 2. Phase Lifecycle State Machine

Every sub-phase in [hutter-inspired-roadmap.md](hutter-inspired-roadmap.md) progresses through six explicit states:

```mermaid
flowchart LR
    P["1. PROPOSED\nIn central roadmap"] --> S["2. HYPOTHESIS & SPIKE\nCreate research/notes/NNN-*.md\nBack-of-envelope math"]
    S --> I["3. PROTOTYPE\nZero-dep #![no_std] impl\n+ unit & round-trip tests"]
    I --> T1["4. TIER-1 ABLATION\nFast dev gate (<15s)\n2,000-article slice"]
    T1 -- "Fails bound / regresses" --> R["REJECTED / ITERATE\nDocument post-mortem\nin research/notes/"]
    T1 -- "Clears Tier-1 gate" --> T2["5. TIER-2 FULL BENCH\nFull enwik9.ecar --verify\n+ run_phase_bench.py"]
    T2 -- "Net MDL <= 0 or breaks latency/WASM" --> R
    T2 -- "All invariants + net MDL win" --> M["6. PROMOTED\nUpdate LEDGER.md, docs,\nWASM & new baseline"]
```

---

## 3. Two-Tier Benchmarking Protocol

### Tier 1 — Fast Development Gate (`< 15 s`)

Used during active prototyping and hyperparameter sweeps to get rapid signal without waiting 7 minutes for a full `enwik9.ecar` rewrite:

- **Command:**
  ```bash
  python3 experiments/run_phase_bench.py enwik9.ecar --phase <phase-id> --tier 1
  ```
- **What it runs:**
  - `cargo test --workspace --quiet`
  - `cargo check -p entropy-codec --no-default-features --quiet`
  - `bench_hutter.py --sample 2000 --seed 42`
  - Automatic delta scorecard against `research/baselines/baseline-v0.json`.

### Tier 2 — Full Archive Promotion Gate (`~5–8 min`)

Required before marking any sub-phase `PROMOTED` in [hutter-inspired-roadmap.md](hutter-inspired-roadmap.md):

- **Command:**
  ```bash
  # 1. Produce candidate archive non-destructively with full lossless verification
  ecar optimize enwik9.ecar -o /tmp/enwik9-<phase-id>.ecar --verify

  # 2. Run Tier-2 promotion gate and record in LEDGER.md
  python3 experiments/run_phase_bench.py /tmp/enwik9-<phase-id>.ecar \
    --phase <phase-id> --tier 2 --record-ledger
  ```
- **What it runs:**
  - Full workspace test suite + `#![no_std]` check + WASM build/check (`cargo check -p entropy-codec-wasm` when target is installed).
  - `bench_hutter.py --sample 5000 --seed 42` (or `--full-decode` for milestone releases) with exact archive anatomy, Hutter-style total size (`+ ecdc.wasm` and `+ ecdc`), and p50/p95/p99 random-access latency.
  - Automatic delta scorecard + immutable JSON log in `research/runs/` + row appended to `research/LEDGER.md`.

---

## 4. Non-Negotiable Engineering Invariants

No phase may be promoted unless **all six** invariants pass:

| #     | Invariant                                           | Verification Command / Check                                                             |
| ----- | --------------------------------------------------- | ---------------------------------------------------------------------------------------- |
| **1** | **Zero external dependencies & `#![no_std]` core**  | `cargo check -p entropy-codec --no-default-features`                                     |
| **2** | **100% test pass + new edge-case tests**            | `cargo test --workspace` (empty input, 1-byte, all 256 byte values, >1 MB)               |
| **3** | **Exact lossless round-trip verification**          | `ecar optimize ... --verify` (0 mismatches across all overwritten entries)               |
| **4** | **Backward-compatible binary formats**              | Existing `.ecdc` (v1–v3), `.ecic` (v1–v2), and `.ecar` (v1) files still decode cleanly   |
| **5** | **WASM / Browser & FFI parity**                     | `libentropy_codec.so` and `web/ecdc.wasm` decode any new format version                  |
| **6** | **Strict Global MDL win within latency/RAM budget** | `run_phase_bench.py` confirms `archive_delta_bytes < 0` and latency within phase ceiling |

---

## 5. Agent Research Notes Workflow

All research notes, baselines, and experiment artifacts live under `research/`:

```text
research/
├── README.md                  # Directory guide & quick commands for agents
├── TEMPLATE_NOTE.md           # Required structure for every research note
├── LEDGER.md                  # Chronological benchmark ledger vs. baseline-v0
├── baselines/
│   └── baseline-v0.json       # Pinned Tier-2 baseline (272.77 MB enwik9.ecar)
├── notes/
│   ├── 000-baseline-v0.md     # Baseline anatomy & headroom analysis
│   ├── 001-phase1a-redirects.md
│   └── ...                    # One numbered note per phase / spike / ablation
└── runs/
    └── YYYY-MM-DD_<phase>_<slug>.json  # Immutable JSON output from run_phase_bench.py
```

### Rules for Agents Working on a Phase

1. **Before writing code:** Read `research/LEDGER.md`, the relevant section of [hutter-inspired-roadmap.md](hutter-inspired-roadmap.md), and any prior notes in `research/notes/` for that phase.
2. **Create a numbered note** in `research/notes/NNN-<phase>-<slug>.md` from `research/TEMPLATE_NOTE.md` stating your **hypothesis**, **expected byte/latency impact**, and **design choices**.
3. **Never overwrite `enwik9.ecar` during prototyping** — always write candidate archives to `/tmp/enwik9-<phase>.ecar` until the Tier-2 gate passes and the user approves promotion.
4. **Update the note & ledger** after running `experiments/run_phase_bench.py`, recording both wins and dead ends, and update the phase status in [hutter-inspired-roadmap.md](hutter-inspired-roadmap.md).
