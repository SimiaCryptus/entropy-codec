#!/usr/bin/env bash
# Build the zero-duplication Wikipedia Line-Tree & BPB Embedding overlay
# directly aligned 1-to-1 with `index.json` article indices.
#
# Usage:
#   ./scripts/build-wiki-tree.sh [OPTIONS]
#
# Options:
#   --archive <path>            Source .ecar archive (default: ./enwik9.ecar)
#   --unpacked-dir <dir>        Use an already-unpacked archive dir (skips ecar unpack)
#   -o, --out-dir <dir>         Output tree overlay dir (default: ./wiki-tree-out)
#   --target-nodes <M>          Target total tree nodes (default: 128 -> ~64 leaves)
#   --order <k>                 PPM Markov order for tree codecs (default: 3)
#   --max-states <S>            Max Markov states per node codec (default: 512)
#   --min-leaf-records <N>      Minimum articles per leaf (default: 200)
#   --merge-threshold <bpb>     Bottom-up leaf merge threshold (default: 0.03)
#   --max-article-bytes <B>     Max bytes per article for tree build (default: 16384)
#   --embed-max-line-bytes <B>  Max bytes per article for embeddings (default: 4096)
#   --threads <T>               Worker threads (default: CPU count)
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

WIKI_ARCHIVE="${WIKI_ARCHIVE:-$REPO_ROOT/enwik9.ecar}"
UNPACKED_DIR=""
OUT_DIR="$REPO_ROOT/wiki-tree-out"
TARGET_NODES=512
ORDER=6
MAX_STATES=512
MIN_LEAF_RECORDS=200
MERGE_THRESHOLD="0.03"
MAX_ARTICLE_BYTES=16384
EMBED_MAX_LINE_BYTES=4096
THREADS="$(nproc 2>/dev/null || sysctl -n hw.ncpu 2>/dev/null || echo 4)"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --archive) WIKI_ARCHIVE="$2"; shift 2 ;;
    --unpacked-dir) UNPACKED_DIR="$2"; shift 2 ;;
    -o|--out-dir) OUT_DIR="$2"; shift 2 ;;
    --target-nodes) TARGET_NODES="$2"; shift 2 ;;
    --order) ORDER="$2"; shift 2 ;;
    --max-states) MAX_STATES="$2"; shift 2 ;;
    --min-leaf-records) MIN_LEAF_RECORDS="$2"; shift 2 ;;
    --merge-threshold) MERGE_THRESHOLD="$2"; shift 2 ;;
    --max-article-bytes) MAX_ARTICLE_BYTES="$2"; shift 2 ;;
    --embed-max-line-bytes) EMBED_MAX_LINE_BYTES="$2"; shift 2 ;;
    --threads) THREADS="$2"; shift 2 ;;
    -h|--help) sed -n '2,/^set -/{/^set -/!p;}' "$0"; exit 0 ;;
    *) echo "Unknown argument: $1" >&2; exit 2 ;;
  esac
done

ECDC_BIN="${ECDC_BIN:-$REPO_ROOT/target/release/ecdc}"
ECAR_BIN="${ECAR_BIN:-$REPO_ROOT/target/release/ecar}"

if [[ ! -x "$ECDC_BIN" || ! -x "$ECAR_BIN" ]]; then
  echo "==> Building release ecdc & ecar CLIs..." >&2
  cargo build --release --manifest-path "$REPO_ROOT/Cargo.toml" -p entropy-codec-cli --bin ecdc --bin ecar
fi

if [[ ! -f "$REPO_ROOT/target/release/libentropy_codec.so" && ! -f "$REPO_ROOT/target/release/libentropy_codec.dylib" ]]; then
  echo "==> Building release entropy-codec-ffi..." >&2
  cargo build --release --manifest-path "$REPO_ROOT/Cargo.toml" -p entropy-codec-ffi
fi

WORK_DIR="$(mktemp -d /tmp/ecdc-wiki-tree.XXXXXX)"
cleanup() { rm -rf "$WORK_DIR"; }
trap cleanup EXIT

if [[ -z "$UNPACKED_DIR" ]]; then
  [[ -f "$WIKI_ARCHIVE" ]] || { echo "ERROR: archive not found: $WIKI_ARCHIVE" >&2; exit 1; }
  UNPACKED_DIR="$WORK_DIR/unpacked"
  mkdir -p "$UNPACKED_DIR"
  echo "==> [1/5] Unpacking $WIKI_ARCHIVE -> $UNPACKED_DIR"
  "$ECAR_BIN" unpack "$WIKI_ARCHIVE" -C "$UNPACKED_DIR"
else
  echo "==> [1/5] Using unpacked archive dir: $UNPACKED_DIR"
fi

LINES_FILE="$WORK_DIR/wiki-lines.txt"
IDX_FILE="$WORK_DIR/wiki-lines.ltidx"
COLL_DIR="$WORK_DIR/collections"

echo "==> [2/5] Extracting single-line corpus in index.json order"
python3 "$SCRIPT_DIR/extract-wiki-lines.py" \
  "$UNPACKED_DIR" \
  -o "$LINES_FILE" \
  --max-article-bytes "$MAX_ARTICLE_BYTES" \
  --workers "$THREADS" \
  --update-raw-sizes

mkdir -p "$OUT_DIR/embeddings" "$OUT_DIR/models"

echo "==> [3/5] Indexing & building Wikipedia entropy line-tree (target_nodes=$TARGET_NODES, order=$ORDER, max_states=$MAX_STATES)"
"$ECDC_BIN" line-tree index "$LINES_FILE" -o "$IDX_FILE"

"$ECDC_BIN" line-tree build "$LINES_FILE" \
  --index "$IDX_FILE" \
  -o "$OUT_DIR/tree.ltree.json" \
  --map-out "$OUT_DIR/tree.ltmap" \
  --models-dir "$OUT_DIR/models" \
  --collections-dir "$COLL_DIR" \
  --embeddings-out "$OUT_DIR/embeddings/leaves.ltemb" \
  --embed-max-line-bytes "$EMBED_MAX_LINE_BYTES" \
  --extractor unicode-word \
  --order "$ORDER" \
  --max-states "$MAX_STATES" \
  --min-leaf-records "$MIN_LEAF_RECORDS" \
  --target-nodes "$TARGET_NODES" \
  --merge-threshold "$MERGE_THRESHOLD" \
  --threads "$THREADS"

EMB_LIST=("embeddings/leaves.ltemb")

echo "==> [4/5] Computing coarse basis embeddings & split-predictability probe"
if [[ -d "$COLL_DIR/above-leaf-1" ]]; then
  "$ECDC_BIN" line-tree embed "$LINES_FILE" \
    --index "$IDX_FILE" \
    --codec-dir "$COLL_DIR/above-leaf-1" \
    -o "$OUT_DIR/embeddings/above-leaf-1.ltemb" \
    --embed-max-line-bytes "$EMBED_MAX_LINE_BYTES" \
    --threads "$THREADS"
  EMB_LIST+=("embeddings/above-leaf-1.ltemb")
fi

"$ECDC_BIN" line-tree inspect "$OUT_DIR/tree.ltree.json" --depth 3 || true
PROBE_SUMMARY="$("$ECDC_BIN" line-tree probe --tree "$OUT_DIR/tree.ltree.json" --map "$OUT_DIR/tree.ltmap" --embeddings "$OUT_DIR/embeddings/leaves.ltemb" | tail -n 5 || true)"
echo "$PROBE_SUMMARY"

echo "==> [5/5] Writing zero-duplication tree manifest: $OUT_DIR/manifest.json"
python3 - "$OUT_DIR" "$UNPACKED_DIR/index.json" "${EMB_LIST[@]}" <<'PY'
import json, sys
from pathlib import Path

out_dir = Path(sys.argv[1])
index_path = Path(sys.argv[2])
emb_files = sys.argv[3:]

tree = json.loads((out_dir / "tree.ltree.json").read_text(encoding="utf-8"))
index_rows = json.loads(index_path.read_text(encoding="utf-8"))
n_tree = int(tree.get("source", {}).get("line_count", 0))
n_idx = len(index_rows)
if n_tree != n_idx:
    raise SystemExit(f"Alignment mismatch: tree.line_count={n_tree} != index.json={n_idx}")

models = {}
models_dir = out_dir / "models"
if models_dir.is_dir():
    for p in sorted(models_dir.glob("node-*.ecdc")):
        nid = p.stem.replace("node-", "")
        models[nid] = f"models/{p.name}"

manifest = {
    "version": 2,
    "kind": "wiki-tree-overlay",
    "name": "Wikipedia Entropy Tree (enwik9)",
    "description": f"{n_idx:,} Wikipedia articles organized by unsupervised PPM Markov entropy codecs",
    "article_count": n_idx,
    "tree": "tree.ltree.json",
    "map": "tree.ltmap",
    "article_index": "../index.json",
    "embeddings": emb_files,
    "models": models,
}
(out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
print(f"  [manifest] {n_idx:,} articles aligned, {len(emb_files)} embedding matrices, {len(models)} node codecs")
PY

du -sh "$OUT_DIR" "$OUT_DIR"/*
