#!/usr/bin/env bash
set -euo pipefail

# Builds the zero-dependency WebAssembly module for static site hosting.
# Requires: rustup target add wasm32-unknown-unknown

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

cargo build --release --target wasm32-unknown-unknown -p entropy-codec-wasm
cp target/wasm32-unknown-unknown/release/ecdc_wasm.wasm web/ecdc.wasm

echo "Built web/ecdc.wasm ($(wc -c < web/ecdc.wasm) bytes)"
echo "You can now serve web/ from any static HTTP server, e.g.:"
echo "  python3 -m http.server 8080 --directory web"
