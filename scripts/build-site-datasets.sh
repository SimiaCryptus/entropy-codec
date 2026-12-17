#!/usr/bin/env bash
# Build 3 curated static-site Line-Tree dataset bundles in web/line-tree/datasets/
# and generate web/line-tree/datasets.json for the Line-Tree Explorer showcase.
#
# Datasets built from library/.cache/ corpora:
#   1. cloud-logs          — Structured JSONL microservice logs (JSONL field profiler showcase)
#   2. multilingual-prose  — Unsupervised 4-language prose (English, French, German, Spanish)
#   3. polyglot-stream     — Mixed URLs, postal addresses, CSV telemetry, Rust & JS source lines
#
# Usage:
#   ./scripts/build-site-datasets.sh
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
ECDC_BIN="${ECDC_BIN:-$REPO_ROOT/target/release/ecdc}"
CACHE_DIR="$REPO_ROOT/library/.cache"
OUT_ROOT="$REPO_ROOT/web/line-tree/datasets"
WORK_DIR="$(mktemp -d /tmp/ecdc-site-datasets.XXXXXX)"
trap 'rm -rf "$WORK_DIR"' EXIT

if [[ ! -x "$ECDC_BIN" ]]; then
  echo "==> Building release ecdc CLI..." >&2
  cargo build --release --manifest-path "$REPO_ROOT/Cargo.toml" -p entropy-codec-cli --bin ecdc
fi

if [[ ! -d "$CACHE_DIR" ]]; then
  echo "ERROR: $CACHE_DIR not found. Run ./library/fetch-corpora.sh first." >&2
  exit 1
fi

mkdir -p "$OUT_ROOT"

echo "==> [1/4] Preparing 3 balanced corpora in $WORK_DIR"
python3 - "$CACHE_DIR" "$WORK_DIR" <<'PY'
import random, sys
from pathlib import Path

cache = Path(sys.argv[1])
work = Path(sys.argv[2])
rng = random.Random(42)

def read_nonempty(path: Path, min_len: int = 20, max_len: int = 600):
    lines = []
    with path.open("r", encoding="utf-8", errors="replace") as f:
        for raw in f:
            s = raw.strip()
            if min_len <= len(s) <= max_len:
                lines.append(s)
    return lines

# 1. Cloud Microservice Logs (JSONL, 4,500 lines)
log_lines = read_nonempty(cache / "logs.jsonl", min_len=40, max_len=800)
rng.shuffle(log_lines)
(work / "cloud-logs.jsonl").write_text("\n".join(log_lines[:4500]) + "\n", encoding="utf-8")

# 2. Multilingual Prose (EN / FR / DE / ES, 1,000 lines each = 4,000 lines, shuffled)
multi = []
for fn in ("english.txt", "french.txt", "german.txt", "spanish.txt"):
    ls = read_nonempty(cache / fn, min_len=45, max_len=360)
    rng.shuffle(ls)
    multi.extend(ls[:1000])
rng.shuffle(multi)
(work / "multilingual-prose.txt").write_text("\n".join(multi) + "\n", encoding="utf-8")

# 3. Polyglot Mixed Stream (URLs, Postal Addresses, CSV Telemetry, Rust, JS = 4,000 lines)
poly = []
specs = [
    ("urls.txt", 800, 25, 240, False),
    ("postal_addresses.txt", 800, 20, 160, False),
    ("telemetry.csv", 800, 30, 200, True),
    ("rust.rs", 800, 24, 180, False),
    ("javascript.js", 800, 24, 180, False),
]
for fn, count, mn, mx, skip_hdr in specs:
    ls = read_nonempty(cache / fn, min_len=mn, max_len=mx)
    if skip_hdr and ls:
        ls = ls[1:]
    rng.shuffle(ls)
    poly.extend(ls[:count])
rng.shuffle(poly)
(work / "polyglot-stream.txt").write_text("\n".join(poly) + "\n", encoding="utf-8")

print("  Prepared cloud-logs.jsonl (4500), multilingual-prose.txt (4000), polyglot-stream.txt (4000)")
PY

build_and_export() {
  local id="$1"
  local input_file="$2"
  local name="$3"
  local desc="$4"
  local extractor="$5"
  local leaf_ext="$6"
  local target_nodes="$7"
  local extra_flags="$8"

  local tmp_dir="$WORK_DIR/build_${id}"
  local export_dir="$OUT_ROOT/${id}"
  mkdir -p "$tmp_dir"
  rm -rf "$export_dir"

  echo ""
  echo "==> Building dataset: $id ($name)"
  "$ECDC_BIN" line-tree index "$input_file" -o "$tmp_dir/${id}.ltidx"

  # shellcheck disable=SC2086
  "$ECDC_BIN" line-tree build "$input_file" \
    --index "$tmp_dir/${id}.ltidx" \
    -o "$tmp_dir/${id}.ltree.json" \
    --models-dir "$tmp_dir/models" \
    --collections-dir "$tmp_dir/collections" \
    --embeddings-out "$tmp_dir/leaves.ltemb" \
    --extractor "$extractor" \
    --order 3 \
    --max-states 512 \
    --min-leaf-records 40 \
    --target-nodes "$target_nodes" \
    --merge-threshold 0.04 \
    --inline-assignments \
    $extra_flags

  local emb_args=(--embeddings "$tmp_dir/leaves.ltemb")
  if [[ -d "$tmp_dir/collections/above-leaf-1" ]]; then
    # shellcheck disable=SC2086
    "$ECDC_BIN" line-tree embed "$input_file" \
      --index "$tmp_dir/${id}.ltidx" \
      --codec-dir "$tmp_dir/collections/above-leaf-1" \
      -o "$tmp_dir/above-leaf-1.ltemb" \
      $extra_flags
    emb_args+=(--embeddings "$tmp_dir/above-leaf-1.ltemb")
  fi

  "$ECDC_BIN" line-tree export "$input_file" \
    --index "$tmp_dir/${id}.ltidx" \
    --tree "$tmp_dir/${id}.ltree.json" \
    -o "$export_dir" \
    --name "$name" \
    --description "$desc" \
    --leaf-ext "$leaf_ext" \
    "${emb_args[@]}"

  echo "  Probe (leaves.ltemb):"
  "$ECDC_BIN" line-tree probe \
    --tree "$export_dir/tree.ltree.json" \
    --embeddings "$export_dir/embeddings/leaves.ltemb" | tail -n 3
}

echo "==> [2/4] Building & exporting 3 dataset trees"
build_and_export \
  "cloud-logs" \
  "$WORK_DIR/cloud-logs.jsonl" \
  "Cloud Microservice Logs (JSONL)" \
  "4,500 structured HTTP request logs across services, endpoints, status codes, and regions" \
  "jsonl" \
  "jsonl" \
  "48" \
  "--normalize-digits"

build_and_export \
  "multilingual-prose" \
  "$WORK_DIR/multilingual-prose.txt" \
  "Multilingual Prose (EN · FR · DE · ES)" \
  "4,000 unlabeled English, French, German, and Spanish sentences discovered unsupervisedly" \
  "unicode-word" \
  "txt" \
  "32" \
  ""

build_and_export \
  "polyglot-stream" \
  "$WORK_DIR/polyglot-stream.txt" \
  "Polyglot Mixed Stream (5 Formats)" \
  "4,000 mixed URLs, US/UK postal addresses, CSV telemetry rows, Rust, and JavaScript lines" \
  "ascii-word" \
  "txt" \
  "48" \
  "--normalize-digits"

echo ""
echo "==> [3/4] Writing $REPO_ROOT/web/line-tree/datasets.json"
cat > "$REPO_ROOT/web/line-tree/datasets.json" <<'JSON'
{
  "datasets": [
    {
      "id": "cloud-logs",
      "name": "Cloud Microservice Logs (JSONL)",
      "manifest": "./datasets/cloud-logs/manifest.json"
    },
    {
      "id": "multilingual-prose",
      "name": "Multilingual Prose (EN · FR · DE · ES)",
      "manifest": "./datasets/multilingual-prose/manifest.json"
    },
    {
      "id": "polyglot-stream",
      "name": "Polyglot Mixed Stream (5 Formats)",
      "manifest": "./datasets/polyglot-stream/manifest.json"
    }
  ]
}
JSON

echo "==> [4/4] Bundle sizes:"
du -sh "$OUT_ROOT"/* "$OUT_ROOT"
