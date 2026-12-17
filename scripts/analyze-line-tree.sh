#!/usr/bin/env bash
# Analyze a directory or list of JSONL / line-oriented files with `ecdc line-tree`.
#
# Examples:
#   ./scripts/analyze-line-tree.sh /home/andrew/code/mayhem/controller/proto/data/dump --serve
#   ./scripts/analyze-line-tree.sh /path/to/dump --out-dir /tmp/dump-analysis --ext jsonl --criterion heldout
#   ./scripts/analyze-line-tree.sh part-00000.jsonl part-00001.jsonl --out-dir ./out --serve

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
ECDC_BIN="${ECDC_BIN:-$REPO_ROOT/target/release/ecdc}"

OUT_DIR=""
EXT="jsonl"
EXTRACTOR="jsonl"
TARGET_NODES="1000"
CRITERION=""
MODEL_WEIGHT="0.0001"
ORDER="6"
MAX_STATES="1000"
MAX_DEPTH=""
MAX_LEAVES=""
MIN_LEAF_RECORDS="64"
SEED_SAMPLE_SIZE="1024"
SEED_MAX_LINE_BYTES="1024"
EM_SAMPLE_SIZE="4096"
EMBED_FORMAT="ltemb"
EMBED_MAX_LINE_BYTES="4096"
NORMALIZE_DIGITS="0"
MERGE_THRESHOLD=""
NO_EMBED="0"
EXPORT_DIR=""
NO_EXPORT="0"
MAX_LEAF_LINES=""
COPY_UI="0"
SERVE="0"
PORT="7879"
HOST="127.0.0.1"
REINDEX="0"
INPUTS=()
EXTRA_ARGS=()

usage() {
  cat <<'EOF'
Usage: analyze-line-tree.sh <dir-or-file>... [OPTIONS] [-- <extra ecdc build args>]

Options:
  --out-dir <dir>            Output directory for .ltidx, .ltree.json, .ltmap, models/
                             (default: <first-dir>/.line-tree or ./line-tree-out)
  --ext <ext>                Filter extension when input is a directory (default: jsonl; use "" for all)
  --extractor <spec>         Word extractor: jsonl | ascii-word | unicode-word | delim:<c> | shingle:<n>
                             (default: jsonl)
  --target-nodes <M>         Target total node count (default: 128; set to 0 to disable)
  --criterion <mode>         Override split criterion: mdl | data-bits | heldout
  --model-weight <W>         MDL model-size weight when --criterion mdl (default: 0.5)
  --order <k>                PPM Markov order (default: 3)
  --max-states <S>           Max Markov states per node codec (default: 512)
  --max-depth <D>            Max tree depth (default: 16 with --target-nodes, else 8)
  --max-leaves <L>           Max leaves (optional)
  --min-leaf-records <M>     Min lines per leaf (default: 32)
  --seed-sample-size <N>     Max random lines for seed clustering (default: 512)
  --seed-max-line-bytes <B>  Max bytes per line for seed clustering (default: 1024)
  --em-sample-size <N>       Max random lines for EM refinement (default: 4096)
  --embed-format <fmt>       BPB embedding matrix format: ltemb | npy | csv (default: ltemb)
  --embed-max-line-bytes <B> Max bytes per line when scoring embeddings (default: 4096; 0 = uncapped)
  --normalize-digits         Fold ASCII digits ('0'-'9' -> '0') during clustering/training/embedding
  --merge-threshold <bpb>    Bottom-up leaf consolidation threshold in symmetric cross-entropy bpb
  --no-embed                 Skip computing the N x L BPB embedding matrix
  --export-dir <dir>         Directory for static-site export bundle (default: <out-dir>/export)
  --max-leaf-lines <N>       Cap exported lines per leaf JSONL file (optional, for compact web demos)
  --copy-ui                  Copy static viewer HTML/CSS/JS into export dir for direct S3 hosting
  --no-export                Skip generating the static-site export bundle
  --reindex                  Force rebuilding .ltidx even if it already exists
  --serve                    Launch interactive web viewer after analysis
  --host <addr>              Viewer bind host (default: 127.0.0.1)
  --port <port>              Viewer bind port (default: 7879)
  -h, --help                 Show this help
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --out-dir) OUT_DIR="$2"; shift 2 ;;
    --ext) EXT="$2"; shift 2 ;;
    --extractor) EXTRACTOR="$2"; shift 2 ;;
    --target-nodes) TARGET_NODES="$2"; shift 2 ;;
    --criterion) CRITERION="$2"; shift 2 ;;
    --model-weight) MODEL_WEIGHT="$2"; shift 2 ;;
    --order) ORDER="$2"; shift 2 ;;
    --max-states) MAX_STATES="$2"; shift 2 ;;
    --max-depth) MAX_DEPTH="$2"; shift 2 ;;
    --max-leaves) MAX_LEAVES="$2"; shift 2 ;;
    --min-leaf-records) MIN_LEAF_RECORDS="$2"; shift 2 ;;
    --seed-sample-size) SEED_SAMPLE_SIZE="$2"; shift 2 ;;
    --seed-max-line-bytes) SEED_MAX_LINE_BYTES="$2"; shift 2 ;;
    --em-sample-size) EM_SAMPLE_SIZE="$2"; shift 2 ;;
    --embed-format) EMBED_FORMAT="$2"; shift 2 ;;
    --embed-max-line-bytes) EMBED_MAX_LINE_BYTES="$2"; shift 2 ;;
    --normalize-digits) NORMALIZE_DIGITS="1"; shift ;;
    --merge-threshold) MERGE_THRESHOLD="$2"; shift 2 ;;
    --no-embed) NO_EMBED="1"; shift ;;
    --export-dir) EXPORT_DIR="$2"; shift 2 ;;
    --max-leaf-lines) MAX_LEAF_LINES="$2"; shift 2 ;;
    --copy-ui) COPY_UI="1"; shift ;;
    --no-export) NO_EXPORT="1"; shift ;;
    --reindex) REINDEX="1"; shift ;;
    --serve) SERVE="1"; shift ;;
    --host) HOST="$2"; shift 2 ;;
    --port) PORT="$2"; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    --) shift; EXTRA_ARGS+=("$@"); break ;;
    -*) echo "Unknown option: $1" >&2; usage; exit 1 ;;
    *) INPUTS+=("$1"); shift ;;
  esac
done

if [[ ${#INPUTS[@]} -eq 0 ]]; then
  echo "Error: provide at least one input directory or file." >&2
  usage
  exit 1
fi

# Build release binary if missing.
if [[ ! -x "$ECDC_BIN" ]]; then
  echo "Building release ecdc CLI..." >&2
  cargo build --release --manifest-path "$REPO_ROOT/Cargo.toml" -p entropy-codec-cli
fi

# Determine source directory and output directory.
FIRST_IN="${INPUTS[0]%/}"
if [[ -d "$FIRST_IN" ]]; then
  SOURCE_DIR="$(cd "$FIRST_IN" && pwd)"
  STEM="$(basename "$SOURCE_DIR")"
  DEFAULT_OUT="$SOURCE_DIR/.line-tree"
else
  SOURCE_DIR="$(cd "$(dirname "$FIRST_IN")" && pwd)"
  if [[ ${#INPUTS[@]} -eq 1 ]]; then
    STEM="$(basename "$FIRST_IN")"
  else
    STEM="$(basename "$SOURCE_DIR")"
  fi
  DEFAULT_OUT="$SOURCE_DIR/.line-tree"
fi

OUT_DIR="${OUT_DIR:-$DEFAULT_OUT}"
mkdir -p "$OUT_DIR"

IDX_FILE="$OUT_DIR/${STEM}.ltidx"
TREE_FILE="$OUT_DIR/${STEM}.ltree.json"
MODELS_DIR="$OUT_DIR/models"
COLLECTIONS_DIR="$OUT_DIR/collections"
EMBED_FILE="$OUT_DIR/${STEM}.${EMBED_FORMAT}"

EXT_FLAGS=()
if [[ -n "$EXT" ]]; then
  EXT_FLAGS=(--ext "$EXT")
fi

# 1. Index
if [[ "$REINDEX" == "1" || ! -f "$IDX_FILE" ]]; then
  echo "==> [1/3] Indexing inputs -> $IDX_FILE" >&2
  "$ECDC_BIN" line-tree index "${INPUTS[@]}" "${EXT_FLAGS[@]}" -o "$IDX_FILE"
else
  echo "==> [1/3] Reusing existing index: $IDX_FILE (pass --reindex to rebuild)" >&2
fi

# 2. Build line-tree
echo "==> [2/3] Clustering line-tree -> $TREE_FILE" >&2
BUILD_CMD=(
  "$ECDC_BIN" line-tree build "${INPUTS[@]}"
  "${EXT_FLAGS[@]}"
  --index "$IDX_FILE"
  -o "$TREE_FILE"
  --models-dir "$MODELS_DIR"
  --collections-dir "$COLLECTIONS_DIR"
  --extractor "$EXTRACTOR"
  --order "$ORDER"
  --max-states "$MAX_STATES"
  --min-leaf-records "$MIN_LEAF_RECORDS"
  --seed-sample-size "$SEED_SAMPLE_SIZE"
  --seed-max-line-bytes "$SEED_MAX_LINE_BYTES"
  --em-sample-size "$EM_SAMPLE_SIZE"
  --verbose
)
if [[ -n "$TARGET_NODES" && "$TARGET_NODES" != "0" ]]; then
  BUILD_CMD+=(--target-nodes "$TARGET_NODES")
fi
if [[ -n "$CRITERION" ]]; then
  BUILD_CMD+=(--criterion "$CRITERION")
  if [[ "$CRITERION" == "mdl" ]]; then
    BUILD_CMD+=(--model-weight "$MODEL_WEIGHT")
  fi
fi
if [[ -n "$MAX_DEPTH" ]]; then
  BUILD_CMD+=(--max-depth "$MAX_DEPTH")
fi
if [[ -n "$MAX_LEAVES" ]]; then
  BUILD_CMD+=(--max-leaves "$MAX_LEAVES")
fi
if [[ "$NORMALIZE_DIGITS" == "1" ]]; then
  BUILD_CMD+=(--normalize-digits)
fi
if [[ -n "$MERGE_THRESHOLD" ]]; then
  BUILD_CMD+=(--merge-threshold "$MERGE_THRESHOLD")
fi
if [[ "$NO_EMBED" != "1" ]]; then
  BUILD_CMD+=(--embeddings-out "$EMBED_FILE" --embeddings-format "$EMBED_FORMAT" --embed-max-line-bytes "$EMBED_MAX_LINE_BYTES")
fi
if [[ ${#EXTRA_ARGS[@]} -gt 0 ]]; then
  BUILD_CMD+=("${EXTRA_ARGS[@]}")
fi
"${BUILD_CMD[@]}"

# 3. Inspect summary
echo ""
echo "==> [3/4] Tree Summary"
"$ECDC_BIN" line-tree inspect "$TREE_FILE"

EXPORT_DIR="${EXPORT_DIR:-$OUT_DIR/export}"
if [[ "$NO_EXPORT" != "1" ]]; then
  echo ""
  echo "==> [4/4] Exporting static-site bundle -> $EXPORT_DIR" >&2
  EXPORT_CMD=(
    "$ECDC_BIN" line-tree export "${INPUTS[@]}"
    "${EXT_FLAGS[@]}"
    --index "$IDX_FILE"
    --tree "$TREE_FILE"
    -o "$EXPORT_DIR"
    --name "$STEM"
  )
  if [[ -n "$MAX_LEAF_LINES" ]]; then
    EXPORT_CMD+=(--max-leaf-lines "$MAX_LEAF_LINES")
  fi
  if [[ "$COPY_UI" == "1" ]]; then
    EXPORT_CMD+=(--copy-ui)
  fi
  "${EXPORT_CMD[@]}"
fi

echo ""
echo "Artifacts written to: $OUT_DIR"
echo "  Index      : $IDX_FILE"
echo "  Tree       : $TREE_FILE"
echo "  Models     : $MODELS_DIR (all node-<id>.ecdc codecs)"
echo "  Collections: $COLLECTIONS_DIR (symlinks: leaves/, above-leaf-N/, depth-N/, frontier-depth-N/)"
if [[ "$NO_EMBED" != "1" ]]; then
  echo "  Embeddings : $EMBED_FILE (N x L float32 BPB matrix over leaves)"
fi
if [[ "$NO_EXPORT" != "1" ]]; then
  echo "  Static Site: $EXPORT_DIR (manifest.json + leaves/node-<id>.jsonl + embeddings/)"
fi
echo ""
echo "To compute a BPB embedding matrix for any basis collection (e.g. depth-2 or above-leaf-1):"
echo "  $ECDC_BIN line-tree embed ${INPUTS[*]} ${EXT_FLAGS[*]} --index \"$IDX_FILE\" --codec-dir \"$COLLECTIONS_DIR/above-leaf-1\" -o \"$OUT_DIR/${STEM}.above-leaf-1.ltemb\""
echo ""
echo "To probe how well any .ltemb basis predicts next-level splits across the tree:"
echo "  $ECDC_BIN line-tree probe --tree \"$TREE_FILE\" --embeddings \"$EMBED_FILE\""
echo ""
echo "To extract any node <ID>:"
echo "  $ECDC_BIN line-tree extract ${INPUTS[*]} ${EXT_FLAGS[*]} --index \"$IDX_FILE\" --tree \"$TREE_FILE\" --node <ID> -o cluster_<ID>.jsonl"
echo ""
echo "To open the interactive viewer (serving the static export bundle):"
echo "  $ECDC_BIN line-tree serve --dir \"$EXPORT_DIR\" --host $HOST --port $PORT"

if [[ "$SERVE" == "1" ]]; then
  echo ""
  echo "==> Starting Line-Tree Explorer at http://${HOST}:${PORT}"
  cd "$REPO_ROOT"
  exec "$ECDC_BIN" line-tree serve --dir "$EXPORT_DIR" --host "$HOST" --port "$PORT"
fi
