# Experiment & Benchmark Ledger

Chronological log of verified benchmark runs recorded by `experiments/run_phase_bench.py --record-ledger`.  
All deltas are measured against **`research/baselines/baseline-v0.json`** (`272,773,775` B, `2.191 bpc` with `ecdc.wasm`, `0.292 ms` p50).

| Date | Phase / Slug | Tier | Git SHA | Archive MB | Δ Archive MB | SFX Payload MB | Models MB | bpc (+WASM) | p50 (ms) | Throughput | Status | Run JSON |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| 2026-12-08 | `baseline-v0` (order-6 EM + Global MDL + JSON strip) | 2 | *(pinned)* | 272.77 | 0.00 | 247.30 | 18.78 | 2.191 | 0.292 | 14.5 MB/s | **BASELINE** | [baseline-v0.json](baselines/baseline-v0.json) |
| 2026-12-08 | `phase1a` (compressed-redirects) | 2 | `unknown` | 270.85 | -1.92 | 247.30 | 18.78 | 2.176 | 0.299 | 14.1 MB/s | PASS | [2026-12-08_231829_phase1a_compressed-redirects.json](runs/2026-12-08_231829_phase1a_compressed-redirects.json) |
| 2026-12-08 | `phase1b` (preset-lz77-dict) | 2 | `unknown` | 270.36 | -2.41 | 246.70 | 18.91 | 2.172 | 0.298 | 14.1 MB/s | PASS | [2026-12-08_233747_phase1b_preset-lz77-dict.json](runs/2026-12-08_233747_phase1b_preset-lz77-dict.json) |
| 2026-12-08 | `phase2c` (starlit-colocation) | 2 | `unknown` | 270.36 | -2.41 | 246.70 | 18.91 | 2.172 | 0.297 | 14.1 MB/s | PASS | [2026-12-08_235508_phase2c_starlit-colocation.json](runs/2026-12-08_235508_phase2c_starlit-colocation.json) |
| 2026-12-08 | `final-marathon` (phases-1a-to-3a) | 2 | `unknown` | 270.36 | -2.41 | 246.70 | 18.91 | 2.172 | 0.307 | 13.4 MB/s | PASS | [2026-12-08_235917_final-marathon_phases-1a-to-3a.json](runs/2026-12-08_235917_final-marathon_phases-1a-to-3a.json) |
