#!/usr/bin/env bash
# Build the Entropy Codec WebAssembly Studio UI and deploy it to S3 + CloudFront.
#
# Usage:
#   ./deploy.sh                  # check, build wasm, deploy web/ + library/ + wiki/data/
#   ./deploy.sh --build-library  # also rebuild prebuilt codec library before deploying
#   ./deploy.sh --build-wiki-tree # build & sync wiki/data/tree/ (line-tree + .ltemb + node models)
#   ./deploy.sh --rebuild-wiki   # rebuild enwik9.ecar via rewrite_archive.py (interleaved+LZ77+EM)
#   ./deploy.sh --force-wiki-data # force re-untar & sync of enwik9.ecar/.ecdc.tar even if unchanged
#   ./deploy.sh --skip-wiki-data # skip unpacking & syncing enwik9.ecar/.ecdc.tar
#   ./deploy.sh --infra          # also run terraform before deploying
#   SKIP_CHECK=1 ./deploy.sh     # skip cargo test / no_std check
#
# Overridable via environment:
#   BUCKET           (default: ecdc.cognotik.com)
#   DISTRIBUTION_ID  (default: auto-detected from terraform output or CloudFront alias)
#   WIKI_ARCHIVE     (default: ./enwik9.ecar if present, else ./enwik9.ecdc.tar)
#   WIKI_SOURCE      (default: ./enwik9.zip; used with --rebuild-wiki)
#   WIKI_UPLOAD_JOBS (default: 12 parallel aws s3 sync workers for exploded articles)
set -euo pipefail

export AWS_PAGER=""
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"

BUCKET="${BUCKET:-ecdc.cognotik.com}"
DISTRIBUTION_ID="${DISTRIBUTION_ID:-}"
if [[ -n "${WIKI_ARCHIVE:-}" ]]; then
  WIKI_ARCHIVE="$WIKI_ARCHIVE"
elif [[ -n "${WIKI_TAR:-}" ]]; then
  WIKI_ARCHIVE="$WIKI_TAR"
elif [[ -f "./enwik9.ecar" ]]; then
  WIKI_ARCHIVE="./enwik9.ecar"
else
  WIKI_ARCHIVE="./enwik9.ecdc.tar"
fi
WIKI_UPLOAD_JOBS="${WIKI_UPLOAD_JOBS:-12}"
WIKI_SOURCE="${WIKI_SOURCE:-./enwik9.zip}"
WIKI_TMP_DIR=""
RUN_INFRA=0
BUILD_LIBRARY=0
BUILD_WIKI_TREE=0
REBUILD_WIKI=0
SKIP_WIKI_DATA=0
FORCE_WIKI_DATA=0

cleanup() {
  if [[ -n "${WIKI_TMP_DIR:-}" && -d "$WIKI_TMP_DIR" ]]; then
    rm -rf "$WIKI_TMP_DIR"
  fi
}
trap cleanup EXIT

for arg in "$@"; do
  case "$arg" in
    --no-recurse) ;; # leaf repo; accepted for uniform invocation
    --infra) RUN_INFRA=1 ;;
    --build-library) BUILD_LIBRARY=1 ;;
    --build-wiki-tree) BUILD_WIKI_TREE=1 ;;
    --rebuild-wiki) REBUILD_WIKI=1; FORCE_WIKI_DATA=1 ;;
    --skip-wiki-data) SKIP_WIKI_DATA=1 ;;
    --force-wiki-data) FORCE_WIKI_DATA=1 ;;
    -h|--help) sed -n '2,/^set -/{/^set -/!p;}' "$0"; exit 0 ;;
    *) echo "Unknown argument: $arg" >&2; exit 2 ;;
  esac
done

log() { printf '\n==> %s\n' "$*"; }
die() { echo "ERROR: $*" >&2; exit 1; }

require() {
  command -v "$1" >/dev/null 2>&1 || die "Required command not found: $1"
}

preflight() {
  require cargo
  require rustup
  require aws
  aws sts get-caller-identity >/dev/null 2>&1 || die "AWS credentials are not configured"

  if ! rustup target list --installed | grep -qx "wasm32-unknown-unknown"; then
    log "Installing rustup target wasm32-unknown-unknown"
    rustup target add wasm32-unknown-unknown || die "Failed to add wasm32-unknown-unknown target"
  fi
}

check() {
  if [[ "${SKIP_CHECK:-0}" == "1" ]]; then
    log "Skipping checks (SKIP_CHECK=1)"
    return
  fi
  log "Running workspace tests and #![no_std] check"
  cargo test --workspace || die "Workspace tests failed"
  cargo check -p entropy-codec --no-default-features || die "no_std check failed"
}

build() {
  log "Building WebAssembly module (web/ecdc.wasm)"
  bash ./web/build-wasm.sh || die "WASM build failed"
  [[ -f ./web/index.html ]] || die "Missing ./web/index.html"
  [[ -f ./web/ecdc.wasm ]] || die "Build did not produce ./web/ecdc.wasm"
}

build_library() {
  if [[ "$BUILD_LIBRARY" == "1" || ! -f ./library/catalog.json || ! -f ./library/index.html ]]; then
    log "Building prebuilt codec library (library/)"
    bash ./library/build-library.sh || die "Prebuilt codec library build failed"
  else
    log "Using prebuilt codec library (library/catalog.json)"
  fi
  [[ -f ./library/catalog.json ]] || die "Missing ./library/catalog.json"
  [[ -f ./library/index.html ]] || die "Missing ./library/index.html"
}

rebuild_wiki_archive() {
  if [[ "$REBUILD_WIKI" != "1" ]]; then
    return
  fi
  require python3
  [[ -f "$WIKI_SOURCE" ]] || die "Wiki source archive not found at ${WIKI_SOURCE} (set WIKI_SOURCE=/path/to/enwik9.zip)"
  log "Building release ecdc, ecar, and libentropy_codec FFI for interleaved+EM archive rewrite"
  cargo build --release -p entropy-codec-cli --bin ecdc --bin ecar \
    && cargo build --release -p entropy-codec-ffi \
    || die "Failed to build release CLI/FFI binaries"
  log "Rebuilding ${WIKI_ARCHIVE} from ${WIKI_SOURCE} (interleaved + orthogonal LZ77 + Hard EM)"
  python3 experiments/wikipedia-encoder/rewrite_archive.py \
    "$WIKI_SOURCE" \
    -o "$WIKI_ARCHIVE" \
    --workers "$(nproc 2>/dev/null || sysctl -n hw.ncpu 2>/dev/null || echo 4)" \
    --sample-size 4000 \
    --retrain-order 3 \
    --retrain-max-states 4096 \
    --interleave-max-k 3 \
    --interleave-em-iters 3 \
    --progress-every 2000 \
    || die "Failed to rebuild ${WIKI_ARCHIVE}"
}

infra() {
  require terraform
  log "Applying terraform"
  pushd terraform >/dev/null || die "Failed to enter terraform/"
  terraform init -input=false || die "terraform init failed"
  terraform apply -input=false -auto-approve || die "terraform apply failed"
  popd >/dev/null
}

resolve_distribution_id() {
  if [[ -n "$DISTRIBUTION_ID" ]]; then
    return
  fi

  if command -v terraform >/dev/null 2>&1 && [[ -d terraform/.terraform ]]; then
    local tf_id
    tf_id="$(terraform -chdir=terraform output -raw cloudfront_distribution_id 2>/dev/null || true)"
    if [[ -n "$tf_id" ]]; then
      DISTRIBUTION_ID="$tf_id"
      return
    fi
  fi

  local cf_id
  cf_id="$(aws cloudfront list-distributions \
    --query "DistributionList.Items[?Aliases.Items && contains(Aliases.Items, '${BUCKET}')].Id | [0]" \
    --output text 2>/dev/null || true)"
  if [[ -n "$cf_id" && "$cf_id" != "None" ]]; then
    DISTRIBUTION_ID="$cf_id"
    return
  fi

  die "Could not determine CloudFront distribution ID for ${BUCKET}. Set DISTRIBUTION_ID or run with --infra."
}

deploy() {
  log "Uploading web/ -> s3://${BUCKET}/"

  # 1. Upload WASM binary with explicit application/wasm Content-Type for streaming instantiation.
  aws s3 cp ./web/ecdc.wasm "s3://${BUCKET}/ecdc.wasm" \
    --content-type "application/wasm" \
    --cache-control "no-cache" \
    || die "Failed to upload web/ecdc.wasm"

  # 2. Sync remaining static Studio UI assets (HTML, ES6 modules, CSS).
  #    Exclude build-wasm.sh, ecdc.wasm (uploaded above), install.sh (uploaded below),
  #    error.html (managed by Terraform), library/* and wiki/data/* (synced separately below).
  aws s3 sync ./web/ "s3://${BUCKET}/" \
    --delete \
    --exclude "build-wasm.sh" \
    --exclude "ecdc.wasm" \
    --exclude "install.sh" \
    --exclude "ecdc-analyze.mjs" \
    --exclude "onboarding.md" \
    --exclude "docs/*" \
    --exclude "error.html" \
    --exclude "library/*" \
    --exclude "wiki/data/*" \
    --cache-control "no-cache" \
    || die "Failed to sync web/ to s3://${BUCKET}/"

  # 2b. Upload curl-to-shell installer script, zero-dep Node.js Agent Kit, and onboarding/docs markdown.
  aws s3 cp ./install.sh "s3://${BUCKET}/install.sh" \
    --content-type "text/plain; charset=utf-8" \
    --cache-control "no-cache" \
    || die "Failed to upload install.sh"

  if [[ -f ./scripts/ecdc-analyze.mjs ]]; then
    aws s3 cp ./scripts/ecdc-analyze.mjs "s3://${BUCKET}/ecdc-analyze.mjs" \
      --content-type "application/javascript; charset=utf-8" \
      --cache-control "no-cache" \
      || die "Failed to upload ecdc-analyze.mjs"
  fi

  if [[ -f ./docs/onboarding.md ]]; then
    aws s3 cp ./docs/onboarding.md "s3://${BUCKET}/onboarding.md" \
      --content-type "text/markdown; charset=utf-8" \
      --cache-control "no-cache" \
      || die "Failed to upload onboarding.md"
  fi

  if [[ -d ./docs ]]; then
    aws s3 sync ./docs/ "s3://${BUCKET}/docs/" \
      --exclude "*" \
      --include "*.md" \
      --content-type "text/markdown; charset=utf-8" \
      --cache-control "no-cache" \
      || die "Failed to sync docs/*.md to s3://${BUCKET}/docs/"
  fi

  # 3. Publish prebuilt codec library (.ecdc/.ecic files, metadata.json, fetch.sh scripts, catalog.json, index.html).
  log "Uploading library/ -> s3://${BUCKET}/library/"
  aws s3 sync ./library/ "s3://${BUCKET}/library/" \
    --delete \
    --exclude ".cache/*" \
    --exclude "*.ecdc" \
    --exclude "*.ecic" \
    --exclude "*.sh" \
    --cache-control "no-cache" \
    || die "Failed to sync library/ metadata & UI to s3://${BUCKET}/library/"

  aws s3 sync ./library/ "s3://${BUCKET}/library/" \
    --exclude "*" \
    --include "*.ecdc" \
    --include "*.ecic" \
    --exclude ".cache/*" \
    --content-type "application/octet-stream" \
    --cache-control "public, max-age=3600" \
    || die "Failed to sync library/ .ecdc/.ecic files to s3://${BUCKET}/library/"

  aws s3 sync ./library/ "s3://${BUCKET}/library/" \
    --exclude "*" \
    --include "*.sh" \
    --exclude ".cache/*" \
    --content-type "text/plain; charset=utf-8" \
    --cache-control "no-cache" \
    || die "Failed to sync library/ fetch scripts to s3://${BUCKET}/library/"

  # 4. Explode default Wikipedia archive (enwik9.ecdc.tar) -> s3://${BUCKET}/wiki/data/
  #    so https://${BUCKET}/wiki/ views it by default via ExplodedUrlSource (./data).
  deploy_wiki_data

  resolve_distribution_id
  log "Invalidating CloudFront distribution ${DISTRIBUTION_ID}"
  aws cloudfront create-invalidation \
    --no-cli-pager \
    --distribution-id "$DISTRIBUTION_ID" \
    --paths "/*" \
    --query 'Invalidation.Id' --output text \
    || die "CloudFront invalidation failed"
}

deploy_wiki_data() {
  if [[ "$SKIP_WIKI_DATA" == "1" ]]; then
    log "Skipping wiki archive deploy (--skip-wiki-data)"
    return
  fi
  if [[ ! -f "$WIKI_ARCHIVE" ]]; then
    log "Wiki archive not found at ${WIKI_ARCHIVE}; skipping wiki/data/ deploy"
    return
  fi

  require gzip

  local stamp_key="wiki/data/.source-stamp.txt"
  local local_size local_mtime local_stamp remote_stamp
  local_size="$(stat -c%s "$WIKI_ARCHIVE" 2>/dev/null || stat -f%z "$WIKI_ARCHIVE")"
  local_mtime="$(stat -c%Y "$WIKI_ARCHIVE" 2>/dev/null || stat -f%m "$WIKI_ARCHIVE")"
  local_stamp="${local_size}:${local_mtime}"

  remote_stamp="$(aws s3 cp "s3://${BUCKET}/${stamp_key}" - 2>/dev/null || true)"
  if [[ "$FORCE_WIKI_DATA" != "1" && "$remote_stamp" == "$local_stamp" ]]; then
    log "Wiki archive s3://${BUCKET}/wiki/data/ unchanged (${local_stamp}); skipping unpack & sync"
    return
  fi

  WIKI_TMP_DIR="$(mktemp -d /tmp/ecdc-wiki-deploy.XXXXXX)"

  if [[ "$WIKI_ARCHIVE" == *.ecar ]]; then
    if [[ ! -x "./target/release/ecar" ]]; then
      log "Building ecar CLI (./target/release/ecar)"
      cargo build --release --bin ecar || die "Failed to build ecar"
    fi
    log "Unpacking ${WIKI_ARCHIVE} -> ${WIKI_TMP_DIR}"
    ./target/release/ecar unpack "$WIKI_ARCHIVE" -C "$WIKI_TMP_DIR" \
      || die "Failed to unpack ${WIKI_ARCHIVE}"
  else
    require tar
    log "Untarring ${WIKI_ARCHIVE} -> ${WIKI_TMP_DIR}"
    tar -xf "$WIKI_ARCHIVE" -C "$WIKI_TMP_DIR" || die "Failed to extract ${WIKI_ARCHIVE}"
  fi

  if [[ -d "${WIKI_TMP_DIR}/codecs" ]]; then
    log "Syncing wiki codecs -> s3://${BUCKET}/wiki/data/codecs/"
    aws s3 sync "${WIKI_TMP_DIR}/codecs/" "s3://${BUCKET}/wiki/data/codecs/" \
      --delete \
      --only-show-errors \
      --content-type "application/octet-stream" \
      --cache-control "public, max-age=86400" \
      || die "Failed to sync wiki codecs"
  fi

  # Upload compact runnable alias wrappers (e.g. 0, 1, 25, 36) so static HTTP clients can
  # resolve `#!../../<alias>` headers directly even without manifest.json.
  local alias_file
  for alias_file in "${WIKI_TMP_DIR}"/*; do
    [[ -f "$alias_file" ]] || continue
    local base
    base="$(basename "$alias_file")"
    if [[ "$base" =~ ^[0-9]+$ ]]; then
      aws s3 cp "$alias_file" "s3://${BUCKET}/wiki/data/${base}" \
        --only-show-errors \
        --content-type "text/plain; charset=utf-8" \
        --cache-control "no-cache" \
        || die "Failed to upload wiki alias wrapper ${base}"
    fi
  done

  # Synthesize fresh static-hosting index.json & manifest.json from the unpacked .ecar
  # (since .ecar archives no longer embed UI-only JSON manifests).
  if [[ ! -f "${WIKI_TMP_DIR}/index.json" || ! -f "${WIKI_TMP_DIR}/manifest.json" ]]; then
    require python3
    log "Synthesizing static-hosting index.json & manifest.json from unpacked ${WIKI_ARCHIVE}"
    python3 - "${WIKI_TMP_DIR}" <<'PY' || die "Failed to synthesize static-hosting index.json/manifest.json"
import json, os, re, sys
from pathlib import Path

root = Path(sys.argv[1])
codecs_dir = root / "codecs"
codec_files = {}
if codecs_dir.is_dir():
    for p in sorted(codecs_dir.iterdir()):
        if p.is_file() and p.suffix in (".ecdc", ".ecic"):
            codec_files[p.stem] = f"codecs/{p.name}"

codec_aliases = {}
for p in sorted(root.iterdir()):
    if p.is_file() and p.name.isdigit():
        txt = p.read_text(encoding="utf-8", errors="replace")
        m = re.search(r'--codec\s+["\']?(?:\$\(dirname "\$0"\)/)?([^\s"\']+\.(?:ecdc|ecic))["\']?', txt)
        if m:
            cid = Path(m.group(1)).stem
            codec_aliases[p.name] = cid

def title_from_path(rel: str) -> str:
    base = rel.rsplit("/", 1)[-1]
    if base.lower().endswith(".sfx"):
        base = base[:-4]
    base = re.sub(r"__\d+$", "", base)
    return base.replace("_", " ")

index_rows = []
total_sfx_bytes = 0
articles_dir = root / "articles"
if articles_dir.is_dir():
    for dirpath, _, filenames in os.walk(articles_dir):
        for fn in filenames:
            if not fn.endswith(".sfx"):
                continue
            fp = Path(dirpath) / fn
            rel = fp.relative_to(root).as_posix()
            sz = fp.stat().st_size
            total_sfx_bytes += sz
            cid = None
            with open(fp, "rb") as fh:
                head = fh.read(256)
            nl = head.find(b"\n")
            if head.startswith(b"#!") and nl > 2:
                line = head[2:nl].decode("utf-8", errors="replace").strip()
                m = re.search(r'(?:--codec|-c)\s+["\']?([^\s"\']+\.(?:ecdc|ecic))["\']?', line)
                if m:
                    cid = Path(m.group(1)).stem
                else:
                    toks = line.split()
                    if len(toks) == 1:
                        alias = toks[0].rsplit("/", 1)[-1]
                        cid = codec_aliases.get(alias)
            index_rows.append([title_from_path(rel), rel, None, sz, cid])

index_rows.sort(key=lambda r: r[0].lower())
(root / "index.json").write_text(
    json.dumps(index_rows, separators=(",", ":"), ensure_ascii=False), encoding="utf-8"
)
manifest = {
    "files_written": len(index_rows),
    "total_sfx_bytes": total_sfx_bytes,
    "codecs": sorted(codec_files.keys()),
    "codec_files": codec_files,
    "codec_aliases": codec_aliases,
    "redirects_file": "redirects.json.sfx" if (root / "redirects.json.sfx").is_file() else (
        "redirects.json" if (root / "redirects.json").is_file() else None
    ),
}
(root / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
print(f"  [synth] {len(index_rows):,} articles, {len(codec_files)} codecs, {len(codec_aliases)} aliases")
PY
  fi

  if [[ -d "${WIKI_TMP_DIR}/articles" ]]; then
    local jobs="$WIKI_UPLOAD_JOBS"
    (( jobs < 1 )) && jobs=1
    local batch_root="${WIKI_TMP_DIR}/_batches"
    mkdir -p "$batch_root"

    local shard_idx=0
    local shard
    for shard in "${WIKI_TMP_DIR}/articles"/*; do
      [[ -e "$shard" ]] || continue
      local b=$(( shard_idx % jobs ))
      mkdir -p "${batch_root}/${b}"
      mv "$shard" "${batch_root}/${b}/"
      shard_idx=$(( shard_idx + 1 ))
    done

    local active_batches=$(( shard_idx < jobs ? shard_idx : jobs ))
    log "Syncing exploded wiki articles (${shard_idx} shards across ${active_batches} parallel workers) -> s3://${BUCKET}/wiki/data/articles/"

    local pids=()
    local b
    for (( b = 0; b < active_batches; b++ )); do
      aws s3 sync "${batch_root}/${b}/" "s3://${BUCKET}/wiki/data/articles/" \
        --only-show-errors \
        --content-type "application/octet-stream" \
        --cache-control "public, max-age=86400" &
      pids+=("$!")
    done

    local failed=0
    local done_count=0
    local pid
    for pid in "${pids[@]}"; do
      if wait "$pid"; then
        done_count=$(( done_count + 1 ))
        printf '  [articles] %d/%d parallel batches complete\n' "$done_count" "$active_batches"
      else
        failed=1
      fi
    done
    (( failed == 0 )) || die "One or more parallel wiki article sync batches failed"
  fi

  if [[ -f "${WIKI_TMP_DIR}/index.json" ]]; then
    log "Uploading gzipped index.json -> s3://${BUCKET}/wiki/data/index.json"
    gzip -6 -c "${WIKI_TMP_DIR}/index.json" > "${WIKI_TMP_DIR}/index.json.gz" \
      || die "Failed to gzip index.json"
    aws s3 cp "${WIKI_TMP_DIR}/index.json.gz" "s3://${BUCKET}/wiki/data/index.json" \
      --only-show-errors \
      --content-type "application/json; charset=utf-8" \
      --content-encoding "gzip" \
      --cache-control "no-cache" \
      || die "Failed to upload wiki/data/index.json"
  fi

  if [[ -f "${WIKI_TMP_DIR}/redirects.json.sfx" ]]; then
    log "Uploading compressed redirects.json.sfx -> s3://${BUCKET}/wiki/data/redirects.json.sfx"
    aws s3 cp "${WIKI_TMP_DIR}/redirects.json.sfx" "s3://${BUCKET}/wiki/data/redirects.json.sfx" \
      --only-show-errors \
      --content-type "application/octet-stream" \
      --cache-control "no-cache" \
      || die "Failed to upload wiki/data/redirects.json.sfx"
  fi

  if [[ -f "${WIKI_TMP_DIR}/redirects.json" ]]; then
    log "Uploading gzipped redirects.json -> s3://${BUCKET}/wiki/data/redirects.json"
    gzip -6 -c "${WIKI_TMP_DIR}/redirects.json" > "${WIKI_TMP_DIR}/redirects.json.gz" \
      || die "Failed to gzip redirects.json"
    aws s3 cp "${WIKI_TMP_DIR}/redirects.json.gz" "s3://${BUCKET}/wiki/data/redirects.json" \
      --only-show-errors \
      --content-type "application/json; charset=utf-8" \
      --content-encoding "gzip" \
      --cache-control "no-cache" \
      || die "Failed to upload wiki/data/redirects.json"
  fi

  if [[ -f "${WIKI_TMP_DIR}/manifest.json" ]]; then
    log "Uploading manifest.json -> s3://${BUCKET}/wiki/data/manifest.json"
    aws s3 cp "${WIKI_TMP_DIR}/manifest.json" "s3://${BUCKET}/wiki/data/manifest.json" \
      --only-show-errors \
      --content-type "application/json; charset=utf-8" \
      --cache-control "no-cache" \
      || die "Failed to upload wiki/data/manifest.json"
  fi

  if [[ "$BUILD_WIKI_TREE" == "1" || -d "${WIKI_TMP_DIR}/tree" ]]; then
    if [[ ! -f "${WIKI_TMP_DIR}/tree/manifest.json" ]]; then
      log "Building Wikipedia Line-Tree & BPB Embedding overlay -> ${WIKI_TMP_DIR}/tree"
      bash ./scripts/build-wiki-tree.sh \
        --unpacked-dir "$WIKI_TMP_DIR" \
        -o "${WIKI_TMP_DIR}/tree" \
        || die "Failed to build Wikipedia Line-Tree overlay"
    fi
    sync_wiki_tree_dir "${WIKI_TMP_DIR}/tree"
  fi

  printf '%s' "$local_stamp" | aws s3 cp - "s3://${BUCKET}/${stamp_key}" \
    --only-show-errors \
    --content-type "text/plain; charset=utf-8" \
    --cache-control "no-cache" \
    || die "Failed to upload ${stamp_key}"

  rm -rf "$WIKI_TMP_DIR"
  WIKI_TMP_DIR=""
}

sync_wiki_tree_dir() {
  local tree_dir="$1"
  [[ -d "$tree_dir" && -f "${tree_dir}/manifest.json" ]] || return 0
  log "Uploading Wikipedia Line-Tree overlay (${tree_dir}) -> s3://${BUCKET}/wiki/data/tree/"
  if [[ -f "${tree_dir}/tree.ltree.json" ]]; then
    gzip -6 -c "${tree_dir}/tree.ltree.json" > "${tree_dir}/tree.ltree.json.gz"
    aws s3 cp "${tree_dir}/tree.ltree.json.gz" "s3://${BUCKET}/wiki/data/tree/tree.ltree.json" \
      --only-show-errors \
      --content-type "application/json; charset=utf-8" \
      --content-encoding "gzip" \
      --cache-control "no-cache" \
      || die "Failed to upload wiki/data/tree/tree.ltree.json"
    rm -f "${tree_dir}/tree.ltree.json.gz"
  fi
  aws s3 cp "${tree_dir}/manifest.json" "s3://${BUCKET}/wiki/data/tree/manifest.json" \
    --only-show-errors \
    --content-type "application/json; charset=utf-8" \
    --cache-control "no-cache" \
    || die "Failed to upload wiki/data/tree/manifest.json"
  # Keep .ltmap and .ltemb uncompressed so CloudFront supports HTTP 206 Range requests
  if [[ -f "${tree_dir}/tree.ltmap" ]]; then
    aws s3 cp "${tree_dir}/tree.ltmap" "s3://${BUCKET}/wiki/data/tree/tree.ltmap" \
      --only-show-errors \
      --content-type "application/octet-stream" \
      --cache-control "public, max-age=86400" \
      || die "Failed to upload wiki/data/tree/tree.ltmap"
  fi
  if [[ -d "${tree_dir}/embeddings" ]]; then
    aws s3 sync "${tree_dir}/embeddings/" "s3://${BUCKET}/wiki/data/tree/embeddings/" \
      --delete \
      --only-show-errors \
      --content-type "application/octet-stream" \
      --cache-control "public, max-age=86400" \
      || die "Failed to sync wiki/data/tree/embeddings/"
  fi
  if [[ -d "${tree_dir}/models" ]]; then
    aws s3 sync "${tree_dir}/models/" "s3://${BUCKET}/wiki/data/tree/models/" \
      --delete \
      --only-show-errors \
      --content-type "application/octet-stream" \
      --cache-control "public, max-age=86400" \
      || die "Failed to sync wiki/data/tree/models/"
  fi
}

main() {
  preflight
  ./fixup.sh --no-recurse
  check
  build
  build_library
  rebuild_wiki_archive
  if [[ "$RUN_INFRA" == "1" ]]; then
    infra
  fi
  deploy
  if [[ "$BUILD_WIKI_TREE" == "1" && -d ./wiki-tree-out && -f ./wiki-tree-out/manifest.json ]]; then
    sync_wiki_tree_dir ./wiki-tree-out
  fi
  log "Deployed to https://${BUCKET}/ (Unified Wikipedia Entropy Codec Studio + https://${BUCKET}/library/)"
}

main
