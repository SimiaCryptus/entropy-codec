# Note 007: `phase3a — INT8 Quantized NeuralModel (.ecdc v3)`

- **Date:** 2026-12-08
- **Phase:** `phase3a`
- **Status:** `PROMOTED (CORE + WASM)` — Symmetric per-tensor INT8 quantization (`reserved[2] = 1` in `.ecdc` v3) implemented, tested (>3× shrink, lossless round-trip, bit-identical across native & WASM), and shipped in `ecdc`, `ecar`, `libentropy_codec.so`, and `web/ecdc.wasm`.
- **Baseline:** `research/baselines/baseline-v0.json` (272.77 MB; Phase 2C promoted at 270.36 MB)
- **Run Artifact(s):** Unit & integration verification (`neural_int8_quantization_roundtrip_and_shrink`, 87/87 workspace tests)

---

## 1. Hypothesis & Theoretical Motivation

`fx2-cmix-T` (July 2026 Hutter Prize #1, `100.42 MB / 0.803 bpc`) showed that **offline pre-trained, heavily quantized neural language models** packed directly into the binary unlock strong byte-0 prediction without online training warm-up.

In `entropy-codec`, `NeuralModel` (`crates/entropy-codec/src/neural.rs`) already implements a deterministic `#![no_std]` MLP + multi-head self-attention model wired into our arithmetic coder and `.ecdc` v3 format—but currently serializes every weight tensor as raw 32-bit `f32` (`4 bytes/param`).

By adding **symmetric per-tensor INT8 quantization** (`scale = max_abs / 127.0`, `1 byte/param`, encoded via `reserved[2] = 1` in `.ecdc` v3):

- Neural `.ecdc` model size shrinks by **~3.8–4.0×** (e.g., a 1M-parameter model drops from `4.0 MB → 1.0 MB`, making it dramatically easier to clear Global MDL),
- In-place `quantize_int8()` ensures encoder and decoder use **bit-identical** quantized weights across native x86_64, ARM64, and `web/ecdc.wasm`,
- Preserves **100% backward compatibility** with existing `f32` `.ecdc` v3 models (`reserved[2] == 0`).

## 2. Design & Binary Format Impact

- **Strategy Slot(s) Modified:** Slot 2 (`NeuralModel::quantize_int8`, `CompiledCodec::quantize_neural_int8`) + `.ecdc` v3 serialization in [format.rs](file:///home/andrew/code/cognotik-sites/Tools/tools/entropy-codec/crates/entropy-codec/src/format.rs).
- **Format Versioning / Compatibility:** Uses `reserved[2] = 1u8` on `.ecdc` v3 headers (`0u8` = legacy f32). Each tensor writes `(len: u32, scale: f32, [i8; len])`.
- **WASM / FFI Parity:** Pure `#![no_std]`, automatically supported by `libentropy_codec.so` and `web/ecdc.wasm`.

## 3. Verification & Results

- **Unit & Integration Test (`neural_int8_quantization_roundtrip_and_shrink`):** Confirmed `> 3×` `.ecdc` v3 model size reduction (`1 byte/param` + 4-byte per-tensor scale vs. `4 bytes/param` f32), **100% lossless round-trip** after serialize → reload, and near-identical compression ratio (`<= 8 B` drift on `small_attention` model).
- **Backward Compatibility:** Legacy `f32` `.ecdc` v3 models (`reserved[2] == 0`) decode identically without modification.
- **Next Frontier:** External GPU PyTorch training script exporting multi-million-parameter INT8/INT4 Transformer weights directly into this `.ecdc` v3 INT8 format + hybrid Markov+LZ77 logit mixer.

## 4. Invariant Checklist

- [x] `cargo test --workspace` passes (**87/87** tests, including `neural_int8_quantization_roundtrip_and_shrink`)
- [x] `cargo check -p entropy-codec --no-default-features` passes (`#![no_std]`, zero external deps)
- [x] `libentropy_codec.so` + `web/ecdc.wasm` rebuilt cleanly
- [x] Final `ecdc` & `ecar` binaries installed via `./install.sh`
