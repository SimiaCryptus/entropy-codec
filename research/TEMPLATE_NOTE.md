# Note NNN: `<Phase ID> — <Short Title>`

- **Date:** YYYY-MM-DD
- **Phase:** `phase1a` / `phase1b` / `phase2a` / ...
- **Status:** `HYPOTHESIS` | `PROTOTYPE` | `ABLATION` | `PROMOTED` | `REJECTED`
- **Baseline:** `research/baselines/baseline-v0.json`
- **Run Artifact(s):** `research/runs/...`

---

## 1. Hypothesis & Theoretical Motivation

What specific redundancy or bottleneck are we targeting? What is the back-of-the-envelope theoretical bound on bytes saved vs. model/compute overhead?

## 2. Design & Binary Format Impact

- **Strategy Slot(s) Modified:** (e.g., Slot 3: `Lz77Config`, Slot 2: `ContextMixerModel`)
- **Format Versioning / Compatibility:** Does `.ecdc` / `.ecic` / `.ecar` version or flag mask change? How are legacy files decoded?
- **WASM / FFI Parity:** Any C-ABI or `web/ecdc.wasm` changes required?

## 3. Controlled Ablation Results (vs. Baseline)

| Metric                               | Baseline v0 | Candidate | Delta |
| ------------------------------------ | ----------: | --------: | ----: |
| Total `.ecar` size (bytes)           | 272,773,775 |           |       |
| `.sfx` payload (bytes)               | 247,304,746 |           |       |
| Embedded models (bytes)              |  18,782,494 |           |       |
| Archive + `ecdc.wasm` (bpc vs. 1 GB) |       2.191 |           |       |
| Random-access p50 latency (ms)       |       0.292 |           |       |
| Random-access p95 latency (ms)       |       1.033 |           |       |
| Throughput (MB/s)                    |        14.5 |           |       |

## 4. Invariant Checklist

- [ ] `cargo test --workspace` passes (including new edge-case tests)
- [ ] `cargo check -p entropy-codec --no-default-features` passes (`#![no_std]`, zero deps)
- [ ] `ecar optimize --verify` passes with 0 lossless mismatches
- [ ] Backward compatibility verified on existing `.ecdc`/`.ecic`/`.ecar` files
- [ ] `libentropy_codec.so` + `web/ecdc.wasm` updated & verified
- [ ] Strict Global MDL win (`archive_delta_bytes < 0`) within latency/RAM budget

## 5. Findings, Bottlenecks & Dead Ends

Document anything unexpected (e.g., hyperparameter sensitivity, memory spikes, why an alternative design was rejected).

## 6. Decision & Next Steps

**Decision:** `PROMOTE` / `ITERATE` / `REJECT`  
**Follow-up actions:**
