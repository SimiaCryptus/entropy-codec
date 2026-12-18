# Contributing to Entropy Codec

## Prerequisites

- **Rust (stable)** with `rustfmt`, `clippy`, and the `wasm32-unknown-unknown` target
- **Node.js `>= 22.0.0`** (for `scripts/check.mjs` and ThemeCAD verification)
- Optional: `gcc` for C-ABI FFI smoke tests (`crates/entropy-codec-ffi/tests/c_smoke.c`)

## Local Workflow

```bash
cargo fmt --all                                              # Format all Rust crates
cargo clippy --workspace --all-targets --locked -- -D warnings
cargo check -p entropy-codec --no-default-features --locked  # Verify #![no_std] core
cargo test --workspace --locked                              # Run full workspace test suite
./web/build-wasm.sh                                          # Rebuild web/ecdc.wasm
node scripts/check.mjs                                       # Run fail-at-end quality gate
```

## Quality Gates

Every pull request must pass `node scripts/check.mjs` and `.github/workflows/ci.yml` with zero warnings:

- **Formatting**: `cargo fmt --all -- --check`
- **Linting**: `cargo clippy --workspace --all-targets --locked -- -D warnings`
- **Testing**: `cargo test --workspace --locked` and `#![no_std]` core check
- **WASM & C-ABI FFI**: `wasm32-unknown-unknown` build and C smoke test
- **ThemeCAD**: `theme.themecad.js` solved with `--strict --json` (`web/themes.css`, `web/theme-manifest.js`)

## Conventions

- Keep `crates/entropy-codec` `#![no_std]` + `alloc` compatible (no `std` dependencies behind default-off features).
- Keep CLI stream separation strict: machine-readable output on `stdout`, diagnostics/status on `stderr`.
- In `web/`, use the structured logger (`web/logger.js`) instead of ad-hoc `console.log` calls.
- Dual-licensed under `MIT OR Apache-2.0`; all contributions are submitted under the same dual license.
