#!/usr/bin/env python3
"""
Extract all Wikipedia `.sfx` articles from an unpacked `.ecar` directory (or
exploded `wiki/data/` directory) in exact `index.json` order into a single-line-
per-article text file suitable for `ecdc line-tree index` / `build` / `embed`.

Guarantees:
  - Line `i` (0-based) corresponds 1-to-1 with `index.json[i]`.
  - If `index.json` / `manifest.json` do not exist in the unpacked directory yet,
    synthesizes them with the exact same schema and sort order as `deploy.sh`.
  - Decodes `.sfx` payloads in parallel via `libentropy_codec.{so,dylib,dll}`
    (supports both `.ecdc` and `.ecic` codecs, plus `#!../../<alias>` headers).
  - Scales linearly to millions of articles (streaming output, bounded memory).
"""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional, Tuple

ECDC_OK = 0
ECDC_BUFFER_TOO_SMALL = -5


class EcdcFFI:
    def __init__(self, lib_path: str):
        self.lib = ctypes.CDLL(lib_path)

        self.lib.ecdc_codec_load.argtypes = [
            ctypes.c_char_p,
            ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_void_p),
        ]
        self.lib.ecdc_codec_load.restype = ctypes.c_int32

        self.lib.ecdc_codec_free.argtypes = [ctypes.c_void_p]
        self.lib.ecdc_codec_free.restype = None

        self.lib.ecdc_decode_eos.argtypes = [
            ctypes.c_void_p,
            ctypes.c_char_p,
            ctypes.c_size_t,
            ctypes.c_char_p,
            ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_size_t),
        ]
        self.lib.ecdc_decode_eos.restype = ctypes.c_int32

        self.has_decode_exact = hasattr(self.lib, "ecdc_decode_exact")
        if self.has_decode_exact:
            self.lib.ecdc_decode_exact.argtypes = [
                ctypes.c_void_p,
                ctypes.c_char_p,
                ctypes.c_size_t,
                ctypes.c_size_t,
                ctypes.c_char_p,
                ctypes.c_size_t,
                ctypes.POINTER(ctypes.c_size_t),
            ]
            self.lib.ecdc_decode_exact.restype = ctypes.c_int32

        self.has_interleaved = hasattr(self.lib, "ecdc_interleaved_load")
        if self.has_interleaved:
            self.lib.ecdc_interleaved_load.argtypes = [
                ctypes.c_char_p,
                ctypes.c_size_t,
                ctypes.POINTER(ctypes.c_void_p),
            ]
            self.lib.ecdc_interleaved_load.restype = ctypes.c_int32
            self.lib.ecdc_interleaved_free.argtypes = [ctypes.c_void_p]
            self.lib.ecdc_interleaved_free.restype = None
            self.lib.ecdc_interleaved_decode_eos.argtypes = [
                ctypes.c_void_p,
                ctypes.c_char_p,
                ctypes.c_size_t,
                ctypes.c_char_p,
                ctypes.c_size_t,
                ctypes.POINTER(ctypes.c_size_t),
            ]
            self.lib.ecdc_interleaved_decode_eos.restype = ctypes.c_int32

    def load_codec(self, path: Path) -> Tuple[ctypes.c_void_p, bool]:
        data = path.read_bytes()
        is_ecic = path.suffix == ".ecic" or data[:4] == b"ECIC"
        handle = ctypes.c_void_p()
        if is_ecic:
            if not self.has_interleaved:
                raise RuntimeError("libentropy_codec lacks ecdc_interleaved_load")
            rc = self.lib.ecdc_interleaved_load(data, len(data), ctypes.byref(handle))
        else:
            rc = self.lib.ecdc_codec_load(data, len(data), ctypes.byref(handle))
        if rc != ECDC_OK:
            raise RuntimeError(f"Failed to load codec {path} (rc={rc})")
        return handle, is_ecic

    def free_codec(self, handle: ctypes.c_void_p, is_ecic: bool) -> None:
        if not handle:
            return
        if is_ecic:
            self.lib.ecdc_interleaved_free(handle)
        else:
            self.lib.ecdc_codec_free(handle)

    def decode(
        self,
        handle: ctypes.c_void_p,
        is_ecic: bool,
        payload: bytes,
        length: Optional[int],
    ) -> bytes:
        cap = max((length or 0) + 64, len(payload) * 4 + 256)
        while True:
            out_buf = ctypes.create_string_buffer(cap)
            out_len = ctypes.c_size_t(0)
            if is_ecic:
                rc = self.lib.ecdc_interleaved_decode_eos(
                    handle, payload, len(payload), out_buf, cap, ctypes.byref(out_len)
                )
            elif length is not None and length > 0 and self.has_decode_exact:
                rc = self.lib.ecdc_decode_exact(
                    handle, payload, len(payload), length, out_buf, cap, ctypes.byref(out_len)
                )
            else:
                rc = self.lib.ecdc_decode_eos(
                    handle, payload, len(payload), out_buf, cap, ctypes.byref(out_len)
                )
            if rc == ECDC_OK:
                return out_buf.raw[: out_len.value]
            if rc == ECDC_BUFFER_TOO_SMALL:
                cap = max(out_len.value + 64, cap * 2)
                continue
            raise RuntimeError(f"decode failed (rc={rc}, is_ecic={is_ecic})")


def find_ffi_lib(repo_root: Path, explicit: Optional[str]) -> str:
    if explicit:
        return explicit
    for name in ("libentropy_codec.so", "libentropy_codec.dylib", "entropy_codec.dll"):
        p = repo_root / "target" / "release" / name
        if p.is_file():
            return str(p)
    raise FileNotFoundError(
        "Could not find target/release/libentropy_codec.{so,dylib,dll}. "
        "Build it with: cargo build --release -p entropy-codec-ffi"
    )


def title_from_path(rel: str) -> str:
    base = rel.rsplit("/", 1)[-1]
    if base.lower().endswith(".sfx"):
        base = base[:-4]
    base = re.sub(r"__\d+$", "", base)
    return base.replace("_", " ")


def ensure_index_and_manifest(root: Path) -> Tuple[List[list], dict]:
    idx_path = root / "index.json"
    man_path = root / "manifest.json"
    if idx_path.is_file() and man_path.is_file():
        return (
            json.loads(idx_path.read_text(encoding="utf-8")),
            json.loads(man_path.read_text(encoding="utf-8")),
        )

    codecs_dir = root / "codecs"
    codec_files: Dict[str, str] = {}
    if codecs_dir.is_dir():
        for p in sorted(codecs_dir.iterdir()):
            if p.is_file() and p.suffix in (".ecdc", ".ecic"):
                codec_files[p.stem] = f"codecs/{p.name}"

    codec_aliases: Dict[str, str] = {}
    for p in sorted(root.iterdir()):
        if p.is_file() and p.name.isdigit():
            txt = p.read_text(encoding="utf-8", errors="replace")
            m = re.search(
                r'--codec\s+["\']?(?:\$\(dirname "\$0"\)/)?([^\s"\']+\.(?:ecdc|ecic))["\']?',
                txt,
            )
            if m:
                codec_aliases[p.name] = Path(m.group(1)).stem

    index_rows: List[list] = []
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
                    m = re.search(
                        r'(?:--codec|-c)\s+["\']?([^\s"\']+\.(?:ecdc|ecic))["\']?', line
                    )
                    if m:
                        cid = Path(m.group(1)).stem
                    else:
                        toks = line.split()
                        if len(toks) == 1:
                            alias = toks[0].rsplit("/", 1)[-1]
                            cid = codec_aliases.get(alias)
                index_rows.append([title_from_path(rel), rel, None, sz, cid])

    index_rows.sort(key=lambda r: r[0].lower())
    idx_path.write_text(
        json.dumps(index_rows, separators=(",", ":"), ensure_ascii=False),
        encoding="utf-8",
    )
    manifest = {
        "files_written": len(index_rows),
        "total_sfx_bytes": total_sfx_bytes,
        "codecs": sorted(codec_files.keys()),
        "codec_files": codec_files,
        "codec_aliases": codec_aliases,
        "redirects_file": "redirects.json.sfx"
        if (root / "redirects.json.sfx").is_file()
        else ("redirects.json" if (root / "redirects.json").is_file() else None),
    }
    man_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return index_rows, manifest


def parse_sfx(raw: bytes, codec_aliases: Dict[str, str]) -> Tuple[Optional[str], Optional[int], bytes]:
    if not raw.startswith(b"#!"):
        return None, None, raw
    nl = raw.find(b"\n")
    if nl < 2:
        return None, None, raw
    line = raw[2:nl].decode("utf-8", errors="replace").strip()
    payload = raw[nl + 1 :]
    length = None
    ml = re.search(r"(?:--length|-n)\s+(\d+)", line)
    if ml:
        length = int(ml.group(1))
    mc = re.search(r'(?:--codec|-c)\s+["\']?([^\s"\']+\.(?:ecdc|ecic))["\']?', line)
    if mc:
        return Path(mc.group(1)).stem, length, payload
    toks = line.split()
    if len(toks) == 1:
        alias = toks[0].rsplit("/", 1)[-1]
        return codec_aliases.get(alias), length, payload
    return None, length, payload


_WS_RE = re.compile(r"[\r\n\t\x00]+")


def sanitize_line(title: str, text_bytes: bytes, max_bytes: int) -> bytes:
    title_clean = _WS_RE.sub(" ", title).strip()
    body = text_bytes.decode("utf-8", errors="replace")
    body_clean = _WS_RE.sub(" ", body).strip()
    line = f"{title_clean}\t{body_clean}"
    enc = line.encode("utf-8")
    if max_bytes > 0 and len(enc) > max_bytes:
        # Truncate cleanly on UTF-8 boundary
        enc = enc[:max_bytes].decode("utf-8", errors="ignore").encode("utf-8")
    return enc + b"\n"


def main() -> int:
    ap = argparse.ArgumentParser(description="Extract single-line Wikipedia corpus in index.json order.")
    ap.add_argument("unpacked_dir", type=Path, help="Unpacked .ecar or exploded wiki/data/ directory")
    ap.add_argument("-o", "--out", type=Path, required=True, help="Output single-line corpus file")
    ap.add_argument("--ffi-lib", type=str, default=None, help="Path to libentropy_codec.{so,dylib,dll}")
    ap.add_argument("--max-article-bytes", type=int, default=16384, help="Max UTF-8 bytes per line (0 = uncapped)")
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 4, help="Parallel decode workers")
    ap.add_argument("--batch-size", type=int, default=2048, help="Batch size for streaming writes")
    ap.add_argument("--update-raw-sizes", action="store_true", help="Backfill rawBytes into index.json")
    args = ap.parse_args()

    repo_root = Path(__file__).resolve().parent.parent
    lib_path = find_ffi_lib(repo_root, args.ffi_lib)
    ffi = EcdcFFI(lib_path)

    root = args.unpacked_dir
    index_rows, manifest = ensure_index_and_manifest(root)
    codec_files: Dict[str, str] = manifest.get("codec_files") or {}
    codec_aliases: Dict[str, str] = manifest.get("codec_aliases") or {}

    loaded_codecs: Dict[str, Tuple[ctypes.c_void_p, bool]] = {}
    for cid, rel in codec_files.items():
        p = root / rel
        if p.is_file():
            loaded_codecs[cid] = ffi.load_codec(p)

    total = len(index_rows)
    t0 = time.time()
    print(f"[extract-wiki-lines] {total:,} articles, {len(loaded_codecs)} codecs, {args.workers} workers", file=sys.stderr)

    def decode_one(row: list) -> Tuple[bytes, int]:
        title, rel, _raw_sz, _sfx_sz, row_cid = row[0], row[1], row[2], row[3], row[4]
        raw = (root / rel).read_bytes()
        cid, length, payload = parse_sfx(raw, codec_aliases)
        cid = cid or row_cid
        if cid and cid in loaded_codecs:
            handle, is_ecic = loaded_codecs[cid]
            try:
                decoded = ffi.decode(handle, is_ecic, payload, length)
            except Exception:
                decoded = payload
        else:
            decoded = payload
        return sanitize_line(title, decoded, args.max_article_bytes), len(decoded)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    try:
        with args.out.open("wb") as out_fh, ThreadPoolExecutor(max_workers=args.workers) as pool:
            for start in range(0, total, args.batch_size):
                batch = index_rows[start : start + args.batch_size]
                results = list(pool.map(decode_one, batch))
                for i, (line_bytes, raw_len) in enumerate(results):
                    out_fh.write(line_bytes)
                    if args.update_raw_sizes:
                        index_rows[start + i][2] = raw_len
                written += len(batch)
                if written % 20000 < args.batch_size or written == total:
                    dt = max(0.001, time.time() - t0)
                    print(
                        f"  decoded {written:,}/{total:,} ({written / dt:,.0f} articles/s)",
                        file=sys.stderr,
                    )
    finally:
        for handle, is_ecic in loaded_codecs.values():
            ffi.free_codec(handle, is_ecic)

    if args.update_raw_sizes:
        (root / "index.json").write_text(
            json.dumps(index_rows, separators=(",", ":"), ensure_ascii=False),
            encoding="utf-8",
        )

    dt = time.time() - t0
    print(f"[extract-wiki-lines] Done: {written:,} lines -> {args.out} in {dt:.1f}s", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
