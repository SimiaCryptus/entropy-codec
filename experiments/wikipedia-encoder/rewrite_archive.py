#!/usr/bin/env python3
"""Streaming archive rewriter: `.tar.bz2` or Wikipedia `.xml.bz2(.part)` -> `.ecdc.tar`
containing archive-specific `codecs/*.ecdc` + executable self-extracting (`#!`) `.sfx` files.

Two-stage single-pass streaming workflow (enabled by default; disable with `--no-retrain`):
  1. Buffers a bootstrap sample from the stream (`--sample-size`, default 400 files / 32 MB cap).
  2. Encodes the sample with the seed codec bank (`--codecs-dir`) via `libentropy_codec.so`
     and sorts/groups sampled files by their winning seed codec.
  3. Retrains higher-order archive-specific `.ecdc` codecs (`--retrain-order 3`,
     `--retrain-max-states 2048` by default) on each populated cluster + the full sample,
     plus a compact per-entry arithmetic dictionary specialized for small entries
     (`<= --small-entry-bytes`, default 50 B, capturing redirect syntax and EOS framing),
     capturing archive-specific syntax (e.g. Wikipedia `{{cite web|`, `[[Category:`, `<ref>`).
  4. Packages ONLY the archive-specific `.ecdc` codecs into `codecs/` inside `.ecdc.tar`,
     encodes the buffered sample + streams the rest of the archive in parallel across all
     CPU cores, writing executable `#!` `.sfx` files into `.ecar` (or `.tar`).

Untarring and executing any `.sfx` file decompresses the exact original file to stdout.

Examples:
  # Quick test with archive-specific retraining + lossless verification:
  python3 experiments/wikipedia-encoder/rewrite_archive.py \\
    /home/andrew/code/enwiki-latest-pages-articles-multistream.xml.bz2.part \\
    -o /tmp/enwiki-retrained.ecdc.tar --limit 300 --sample-size 150 --verify

  # Full unlimited streaming run (high-ratio order-4 / 4096-state archive-specific codecs):
  python3 experiments/wikipedia-encoder/rewrite_archive.py \\
    /home/andrew/code/enwiki-latest-pages-articles-multistream.xml.bz2.part \\
    -o enwiki.ecdc.tar \\
    --sample-size 600 --retrain-order 4 --retrain-max-states 4096 \\
    --workers $(nproc) --progress-every 1000
"""

import argparse
import bz2
import concurrent.futures
import ctypes
import html
import io
import json
import os
import queue
import random
import re
import struct
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
import zipfile
from collections import Counter, defaultdict

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
DEFAULT_CODECS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".cache", "codecs")
ECDC_BIN = os.path.join(ROOT_DIR, "target", "release", "ecdc")

DEFAULT_SEED_CODECS = [
    "cluster-redirects-range",
    "markov-o2-huff-lz77-fast",
    "markov-o2-huff-lz77",
    "markov-o2-range-lz77",
    "cluster-tables-range-lz77",
    "cluster-prose-large-lz77",
]

ECDC_OK = 0
ECDC_BUFFER_TOO_SMALL = -2

PAGE_RE = re.compile(r"<page>(.*?)</page>", re.DOTALL)
TITLE_RE = re.compile(r"<title>(.*?)</title>", re.DOTALL)
NS_RE = re.compile(r"<ns>(\d+)</ns>")
ID_RE = re.compile(r"<id>(\d+)</id>")
TEXT_RE = re.compile(r"<text[^>]*>(.*?)</text>", re.DOTALL)
REDIRECT_TAG_RE = re.compile(r'<redirect\s+[^>]*title="([^"]+)"', re.IGNORECASE)
REDIRECT_TEXT_RE = re.compile(
    r"^\s*#redirect\s*:?\s*\[\[\s*:?([^\]|#]+?)(?:#[^\]|]*)?(?:\|[^\]]*)?\s*\]\]",
    re.IGNORECASE,
)
SAFE_NAME_RE = re.compile(r"[^A-Za-z0-9._-]+")
NON_MAIN_NS_PREFIXES = (
    "Talk:", "User:", "User talk:", "Wikipedia:", "Wikipedia talk:",
    "Image:", "Image talk:", "File:", "File talk:",
    "MediaWiki:", "MediaWiki talk:", "Template:", "Template talk:",
    "Help:", "Help talk:", "Category:", "Category talk:",
    "Portal:", "Portal talk:", "Special:", "Media:",
)


def extract_redirect_target(text: str, page_xml: str = "") -> str | None:
    """Return the redirect target title if a MediaWiki page is a redirect, else None."""
    m = REDIRECT_TEXT_RE.match(text)
    if m:
        target = m.group(1).replace("_", " ").strip()
        if target:
            return target
    if page_xml:
        tm = REDIRECT_TAG_RE.search(page_xml)
        if tm:
            target = html.unescape(tm.group(1)).replace("_", " ").strip()
            if target:
                return target
    return None


class EcdcFFI:
    """Thread-safe ctypes wrapper around `libentropy_codec.{so,dylib,dll}`."""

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

        self.lib.ecdc_encode_eos.argtypes = [
            ctypes.c_void_p,
            ctypes.c_char_p,
            ctypes.c_size_t,
            ctypes.c_char_p,
            ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_size_t),
        ]
        self.lib.ecdc_encode_eos.restype = ctypes.c_int32

        self.lib.ecdc_decode_eos.argtypes = [
            ctypes.c_void_p,
            ctypes.c_char_p,
            ctypes.c_size_t,
            ctypes.c_char_p,
            ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_size_t),
        ]
        self.lib.ecdc_decode_eos.restype = ctypes.c_int32

        # Optional interleaved composite codec (.ecic v1/v2 with orthogonal LZ77) C-ABI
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

            self.lib.ecdc_interleaved_encode_eos.argtypes = [
                ctypes.c_void_p,
                ctypes.c_char_p,
                ctypes.c_size_t,
                ctypes.c_char_p,
                ctypes.c_size_t,
                ctypes.POINTER(ctypes.c_size_t),
            ]
            self.lib.ecdc_interleaved_encode_eos.restype = ctypes.c_int32

            self.lib.ecdc_interleaved_decode_eos.argtypes = [
                ctypes.c_void_p,
                ctypes.c_char_p,
                ctypes.c_size_t,
                ctypes.c_char_p,
                ctypes.c_size_t,
                ctypes.POINTER(ctypes.c_size_t),
            ]
            self.lib.ecdc_interleaved_decode_eos.restype = ctypes.c_int32

    def load_codec(self, ecdc_bytes: bytes) -> ctypes.c_void_p:
        handle = ctypes.c_void_p()
        rc = self.lib.ecdc_codec_load(ecdc_bytes, len(ecdc_bytes), ctypes.byref(handle))
        if rc != ECDC_OK:
            raise RuntimeError(f"ecdc_codec_load failed with status {rc}")
        return handle

    def free_codec(self, handle: ctypes.c_void_p):
        if handle:
            self.lib.ecdc_codec_free(handle)

    def encode_eos(self, handle: ctypes.c_void_p, data: bytes) -> bytes:
        cap = max(len(data) * 2 + 128, 256)
        while True:
            out_buf = ctypes.create_string_buffer(cap)
            out_len = ctypes.c_size_t(0)
            rc = self.lib.ecdc_encode_eos(
                handle, data, len(data), out_buf, cap, ctypes.byref(out_len)
            )
            if rc == ECDC_OK:
                return out_buf.raw[: out_len.value]
            if rc == ECDC_BUFFER_TOO_SMALL:
                cap *= 2
                continue
            raise RuntimeError(f"ecdc_encode_eos failed with status {rc}")

    def decode_eos(self, handle: ctypes.c_void_p, encoded: bytes, hint_len: int) -> bytes:
        cap = max(hint_len + 64, len(encoded) * 4 + 256)
        while True:
            out_buf = ctypes.create_string_buffer(cap)
            out_len = ctypes.c_size_t(0)
            rc = self.lib.ecdc_decode_eos(
                handle, encoded, len(encoded), out_buf, cap, ctypes.byref(out_len)
            )
            if rc == ECDC_OK:
                return out_buf.raw[: out_len.value]
            if rc == ECDC_BUFFER_TOO_SMALL:
                cap = max(out_len.value + 64, cap * 2)
                continue
            raise RuntimeError(f"ecdc_decode_eos failed with status {rc}")

    def load_interleaved(self, ecic_bytes: bytes) -> ctypes.c_void_p:
        if not self.has_interleaved:
            raise RuntimeError("libentropy_codec does not export ecdc_interleaved_load; rebuild entropy-codec-ffi")
        handle = ctypes.c_void_p()
        rc = self.lib.ecdc_interleaved_load(ecic_bytes, len(ecic_bytes), ctypes.byref(handle))
        if rc != ECDC_OK:
            raise RuntimeError(f"ecdc_interleaved_load failed with status {rc}")
        return handle

    def free_interleaved(self, handle: ctypes.c_void_p):
        if handle and self.has_interleaved:
            self.lib.ecdc_interleaved_free(handle)

    def interleaved_encode_eos(self, handle: ctypes.c_void_p, data: bytes) -> bytes:
        cap = max(len(data) * 2 + 128, 256)
        while True:
            out_buf = ctypes.create_string_buffer(cap)
            out_len = ctypes.c_size_t(0)
            rc = self.lib.ecdc_interleaved_encode_eos(
                handle, data, len(data), out_buf, cap, ctypes.byref(out_len)
            )
            if rc == ECDC_OK:
                return out_buf.raw[: out_len.value]
            if rc == ECDC_BUFFER_TOO_SMALL:
                cap = max(out_len.value + 64, cap * 2)
                continue
            raise RuntimeError(f"ecdc_interleaved_encode_eos failed with status {rc}")

    def interleaved_decode_eos(self, handle: ctypes.c_void_p, encoded: bytes, hint_len: int) -> bytes:
        cap = max(hint_len + 64, len(encoded) * 4 + 256)
        while True:
            out_buf = ctypes.create_string_buffer(cap)
            out_len = ctypes.c_size_t(0)
            rc = self.lib.ecdc_interleaved_decode_eos(
                handle, encoded, len(encoded), out_buf, cap, ctypes.byref(out_len)
            )
            if rc == ECDC_OK:
                return out_buf.raw[: out_len.value]
            if rc == ECDC_BUFFER_TOO_SMALL:
                cap = max(out_len.value + 64, cap * 2)
                continue
            raise RuntimeError(f"ecdc_interleaved_decode_eos failed with status {rc}")


def find_ffi_lib(override: str | None) -> str:
    if override:
        if not os.path.isfile(override):
            raise SystemExit(f"FFI library not found: {override}")
        return override
    for name in ("libentropy_codec.so", "libentropy_codec.dylib", "entropy_codec.dll"):
        cand = os.path.join(ROOT_DIR, "target", "release", name)
        if os.path.isfile(cand):
            return cand
    raise SystemExit(
        "Could not find target/release/libentropy_codec.{so,dylib,dll}. "
        "Build it with: cargo build --release -p entropy-codec-ffi"
    )


def parse_ecdc_header_flags(ecdc_bytes: bytes):
    if len(ecdc_bytes) < 28 or ecdc_bytes[:4] != b"ECDC":
        raise ValueError("Invalid .ecdc file")
    flags = ecdc_bytes[5]
    eos_delimited = (flags & 1) != 0
    alpha_id = (flags >> 3) & 0x03
    has_lz77 = (flags & 0x20) != 0
    return eos_delimited, alpha_id, has_lz77


def load_codec_entry(ffi: EcdcFFI, cid: str, path: str):
    with open(path, "rb") as f:
        raw = f.read()
    eos_delimited, alpha_id, has_lz77 = parse_ecdc_header_flags(raw)
    if alpha_id != 0 or not eos_delimited:
        return None
    handle = ffi.load_codec(raw)
    return {
        "id": cid,
        "path": path,
        "raw_ecdc": raw,
        "handle": handle,
        "has_lz77": has_lz77,
        "is_interleaved": False,
        "ext": ".ecdc",
    }


def load_interleaved_entry(ffi: EcdcFFI, cid: str, path: str):
    with open(path, "rb") as f:
        raw = f.read()
    if len(raw) < 16 or raw[:4] != b"ECIC":
        return None
    has_lz77 = raw[4] >= 2 and (raw[5] & (1 << 3)) != 0
    handle = ffi.load_interleaved(raw)
    return {
        "id": cid,
        "path": path,
        "raw_ecdc": raw,
        "handle": handle,
        "has_lz77": has_lz77,
        "is_interleaved": True,
        "ext": ".ecic",
    }


def load_codec_bank(ffi: EcdcFFI, codecs_dir: str, codec_list: list[str] | None, use_all: bool):
    if not os.path.isdir(codecs_dir):
        raise SystemExit(f"Codecs directory not found: {codecs_dir}")

    available = {}
    for fname in sorted(os.listdir(codecs_dir)):
        if fname.endswith(".ecdc"):
            available[fname[:-5]] = os.path.join(codecs_dir, fname)

    if not available:
        raise SystemExit(f"No .ecdc files found in {codecs_dir}")

    if codec_list:
        selected_ids = [cid for cid in codec_list if cid in available]
        missing = [cid for cid in codec_list if cid not in available]
        if missing:
            raise SystemExit(f"Requested codec(s) not found in {codecs_dir}: {missing}")
    elif not use_all and any(cid in available for cid in DEFAULT_SEED_CODECS):
        selected_ids = [cid for cid in DEFAULT_SEED_CODECS if cid in available]
    else:
        selected_ids = list(available.keys())

    bank = []
    for cid in selected_ids:
        entry = load_codec_entry(ffi, cid, available[cid])
        if entry is not None:
            bank.append(entry)

    if not bank:
        raise SystemExit(f"No EOS-delimited byte-alphabet .ecdc codecs found in {codecs_dir}.")
    return bank


def free_bank(ffi: EcdcFFI, bank: list[dict]):
    for c in bank:
        if c.get("is_interleaved"):
            ffi.free_interleaved(c["handle"])
        else:
            ffi.free_codec(c["handle"])


def sanitize_article_path(page_id: int, title: str) -> str:
    clean = SAFE_NAME_RE.sub("_", title.strip()).strip("_")
    if not clean:
        clean = f"page_{page_id}"
    if len(clean) > 96:
        clean = clean[:96].rstrip("_")
    shard = clean[:2].lower() if len(clean) >= 2 else (clean[:1].lower() or "0")
    shard = re.sub(r"[^a-z0-9]", "_", shard)
    return f"articles/{shard}/{clean}__{page_id}.sfx"


def iter_tar_bz2(path: str):
    with tarfile.open(path, mode="r|bz2") as tf:
        for member in tf:
            if member.isfile():
                fobj = tf.extractfile(member)
                data = fobj.read() if fobj is not None else b""
                yield ("file", member, data)
            else:
                yield ("other", member, None)


def iter_wiki_xml_chunks(chunk_iter, all_namespaces: bool = False, strip_redirects: bool = True):
    """Parse MediaWiki XML (both v0.3 like enwik9 without <ns> and v0.10+ with <ns>)
    from any byte-chunk iterator.
    Yields:
      - ('redirect', (title, target), None) for redirect pages when strip_redirects=True
      - ('wiki', (page_id, title), raw_utf8_bytes) for normal articles
    """
    buf = ""
    for out in chunk_iter:
        if not out:
            continue
        buf += out.decode("utf-8", errors="replace")
        last_end = 0
        for m in PAGE_RE.finditer(buf):
            last_end = m.end()
            page_xml = m.group(1)
            t_m = TITLE_RE.search(page_xml)
            id_m = ID_RE.search(page_xml)
            tx_m = TEXT_RE.search(page_xml)
            if not (t_m and id_m and tx_m):
                continue
            title = html.unescape(t_m.group(1))
            if not all_namespaces:
                ns_m = NS_RE.search(page_xml)
                if ns_m:
                    if ns_m.group(1) != "0":
                        continue
                elif title.startswith(NON_MAIN_NS_PREFIXES):
                    continue
            text = html.unescape(tx_m.group(1))
            if not text:
                continue
            if strip_redirects:
                redir_target = extract_redirect_target(text, page_xml)
                if redir_target is not None:
                    yield ("redirect", (title, redir_target), None)
                    continue
            yield ("wiki", (int(id_m.group(1)), title), text.encode("utf-8"))
        if last_end > 0:
            buf = buf[last_end:]
        elif len(buf) > 16 * 1024 * 1024:
            idx = buf.rfind("<page>")
            buf = buf[idx:] if idx >= 0 else ""


def _bz2_chunks(path: str, chunk_size: int = 256 * 1024):
    decompressor = bz2.BZ2Decompressor()
    with open(path, "rb") as f:
        while True:
            raw = f.read(chunk_size)
            if not raw:
                break
            pos = 0
            while pos < len(raw):
                try:
                    out = decompressor.decompress(raw[pos:])
                except EOFError:
                    unused = decompressor.unused_data
                    decompressor = bz2.BZ2Decompressor()
                    if unused:
                        out = decompressor.decompress(unused)
                    else:
                        break
                except OSError:
                    return
                if out:
                    yield out
                if decompressor.eof:
                    unused = decompressor.unused_data
                    decompressor = bz2.BZ2Decompressor()
                    if unused:
                        raw = unused
                        pos = 0
                        continue
                break


def iter_wiki_xml_bz2(path: str, all_namespaces: bool = False, strip_redirects: bool = True):
    yield from iter_wiki_xml_chunks(
        _bz2_chunks(path), all_namespaces=all_namespaces, strip_redirects=strip_redirects
    )


def iter_wiki_xml_zip(path: str, all_namespaces: bool = False, strip_redirects: bool = True):
    with zipfile.ZipFile(path, "r") as zf:
        # Stream the largest XML entry (e.g., 'enwik9' inside enwik9.zip)
        members = [i for i in zf.infolist() if not i.is_dir()]
        members.sort(key=lambda i: -i.file_size)
        if not members:
            return
        with zf.open(members[0], "r") as f:
            def _chunks():
                while True:
                    c = f.read(256 * 1024)
                    if not c:
                        break
                    yield c
            yield from iter_wiki_xml_chunks(
                _chunks(), all_namespaces=all_namespaces, strip_redirects=strip_redirects
            )


def iter_wiki_xml_plain(path: str, all_namespaces: bool = False, strip_redirects: bool = True):
    with open(path, "rb") as f:
        def _chunks():
            while True:
                c = f.read(256 * 1024)
                if not c:
                    break
                yield c
        yield from iter_wiki_xml_chunks(
            _chunks(), all_namespaces=all_namespaces, strip_redirects=strip_redirects
        )


def iter_generic_zip(path: str):
    """Stream regular files from any generic multi-file .zip archive."""
    now_ts = int(time.time())
    with zipfile.ZipFile(path, "r") as zf:
        for info in zf.infolist():
            if info.is_dir():
                continue
            with zf.open(info, "r") as f:
                data = f.read()
            ti = tarfile.TarInfo(name=info.filename)
            ti.mode = 0o755
            ti.mtime = now_ts
            yield ("file", ti, data)


def detect_input_mode(path: str, requested: str) -> str:
    if requested != "auto":
        return requested
    lower = path.lower()
    if lower.endswith(".tar.bz2") or lower.endswith(".tbz2") or lower.endswith(".tbz"):
        return "tar-bz2"
    if lower.endswith(".zip") or zipfile.is_zipfile(path):
        with zipfile.ZipFile(path, "r") as zf:
            files = [i for i in zf.infolist() if not i.is_dir()]
            if len(files) == 1:
                with zf.open(files[0], "r") as f:
                    head = f.read(512)
                if b"<mediawiki" in head or b"<?xml" in head:
                    return "wiki-xml-zip"
        return "zip"
    if ".xml.bz2" in lower:
        return "wiki-xml-bz2"
    try:
        with open(path, "rb") as f:
            raw_head = f.read(512)
        if b"<mediawiki" in raw_head or b"<?xml" in raw_head:
            return "wiki-xml"
        if raw_head.startswith(b"BZh"):
            dec = bz2.BZ2Decompressor()
            with open(path, "rb") as f:
                head = dec.decompress(f.read(65536))[:512]
            if b"<mediawiki" in head or b"<?xml" in head:
                return "wiki-xml-bz2"
    except Exception:
        pass
    return "tar-bz2"


def quote_shebang(s: str) -> str:
    if any(ch.isspace() or ch in ("'", '"') for ch in s):
        return '"' + s.replace("\\", "\\\\").replace('"', '\\"') + '"'
    return s


def make_full_shebang(
    interpreter: str, codec_ref_prefix: str, codec_id: str, is_interleaved: bool = False
) -> bytes:
    ext = ".ecic" if is_interleaved else ".ecdc"
    subcmd = "interleave-decode" if is_interleaved else "decode"
    codec_ref = os.path.join(codec_ref_prefix, f"{codec_id}{ext}")
    return f"#!{interpreter} {subcmd} --skip-shebang --codec {quote_shebang(codec_ref)}\n".encode("utf-8")


def make_alias_wrapper(
    interpreter: str, codec_ref_prefix: str, codec_id: str, is_interleaved: bool = False
) -> bytes:
    """Create a tiny runnable POSIX sh alias script (e.g. `0`, `1`, ...) at the tar root."""
    ext = ".ecic" if is_interleaved else ".ecdc"
    subcmd = "interleave-decode" if is_interleaved else "decode"
    codec_rel = os.path.join(codec_ref_prefix, f"{codec_id}{ext}")
    if os.path.isabs(codec_ref_prefix):
        codec_expr = quote_shebang(codec_rel)
    else:
        codec_expr = f'"$(dirname "$0")/{codec_rel}"'
    # If interpreter is `/usr/bin/env -S ecdc`, invoke `ecdc` via PATH directly in sh
    if interpreter.strip() in ("/usr/bin/env -S ecdc", "/usr/bin/env ecdc"):
        cmd = "ecdc"
    else:
        cmd = quote_shebang(interpreter)
    return f'#!/bin/sh\nexec {cmd} {subcmd} --skip-shebang --codec {codec_expr} "$@"\n'.encode("utf-8")


def make_compact_shebang(entry_name: str, alias_id: str) -> bytes:
    """Compute minimal relative shebang like `#!./0\\n`, `#!../0\\n`, or `#!../../0\\n`."""
    clean = entry_name.lstrip("./")
    depth = clean.count("/")
    if depth == 0:
        rel = f"./{alias_id}"
    else:
        rel = "../" * depth + alias_id
    return f"#!{rel}\n".encode("utf-8")


def encode_best_in_bank(ffi: EcdcFFI, bank: list[dict], data: bytes):
    best_cid = None
    best_enc = None
    best_entry = None
    data_len = len(data)
    has_non_lz = any(not c["has_lz77"] for c in bank)
    has_general = any(c.get("small_max_bytes") is None for c in bank)

    for c in bank:
        if data_len < 128 and c["has_lz77"] and has_non_lz:
            continue
        small_cap = c.get("small_max_bytes")
        if small_cap is not None and data_len > small_cap and has_general:
            continue
        if c.get("is_interleaved"):
            enc = ffi.interleaved_encode_eos(c["handle"], data)
        else:
            enc = ffi.encode_eos(c["handle"], data)
        if best_enc is None or len(enc) < len(best_enc):
            best_enc = enc
            best_cid = c["id"]
            best_entry = c
    return best_cid, best_enc, best_entry


def retrain_archive_codecs(
    ffi: EcdcFFI,
    seed_bank: list[dict],
    sample_file_items: list[tuple],
    order: int,
    max_states: int,
    min_cluster_files: int,
    workers: int,
    seed: int,
    ecdc_bin: str,
    small_entry_bytes: int = 50,
    small_order: int = 4,
    small_max_states: int = 512,
    small_strategy: str = "arithmetic",
    enable_interleave: bool = True,
    interleave_lz77: bool = True,
    interleave_em_iters: int = 3,
    interleave_max_k: int = 3,
):
    """Classify a random population of sampled items by winning seed codec,
    then retrain archive-specific high-order `.ecdc` codecs per cluster + overall,
    including a dedicated dictionary specialized for small entries (`<= small_entry_bytes`).
    """
    t0 = time.perf_counter()
    # Shuffle deterministically if we subsample or cap per-cluster training bytes
    rng = random.Random(seed)
    indices = list(range(len(sample_file_items)))
    rng.shuffle(indices)

    seed_by_id = {c["id"]: c for c in seed_bank}

    # 1. Encode sample with seed bank in parallel & group by winning seed codec
    def classify_one(idx):
        data = sample_file_items[idx][2]
        cid, enc, _ = encode_best_in_bank(ffi, seed_bank, data)
        return idx, cid, len(enc)

    clusters: dict[str, list[bytes]] = defaultdict(list)
    small_blobs: list[bytes] = []
    seed_total_raw = 0
    seed_total_enc = 0

    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        for idx, cid, enc_len in pool.map(classify_one, indices):
            data = sample_file_items[idx][2]
            if small_entry_bytes > 0 and 0 < len(data) <= small_entry_bytes:
                small_blobs.append(data)
            else:
                clusters[cid].append(data)
            seed_total_raw += len(data)
            seed_total_enc += enc_len

    # If too few small entries to train a dedicated small-entry codec, fold them back into seed clusters
    train_small_codec = (
        small_entry_bytes > 0
        and len(small_blobs) >= min_cluster_files
        and sum(len(b) for b in small_blobs) >= 256
    )
    if small_blobs and not train_small_codec:
        for idx in indices:
            data = sample_file_items[idx][2]
            if 0 < len(data) <= small_entry_bytes:
                cid, _, _ = encode_best_in_bank(ffi, seed_bank, data)
                clusters[cid].append(data)

    seed_ratio = seed_total_raw / max(1, seed_total_enc)
    print(
        f"  Bootstrap sample ({len(sample_file_items)} files, {seed_total_raw/1e6:.2f} MB): "
        f"seed bank ratio = {seed_ratio:.3f}x",
        file=sys.stderr,
        flush=True,
    )
    if train_small_codec:
        print(
            f"    small cluster <= {small_entry_bytes}B{'':<11} {len(small_blobs):>4} files "
            f"({sum(len(b) for b in small_blobs)/1e6:.2f} MB)",
            file=sys.stderr,
            flush=True,
        )
    for cid, blobs in sorted(clusters.items(), key=lambda kv: -len(kv[1])):
        print(
            f"    seed cluster {cid:<28} {len(blobs):>4} files ({sum(len(b) for b in blobs)/1e6:.2f} MB)",
            file=sys.stderr,
            flush=True,
        )

    # 2. Build retraining jobs: archive-wide general LZ77 + dedicated small-entry dictionary + qualifying clusters
    # Each job tuple: (cid, blobs, train_args, per_file, small_max_bytes)
    jobs = []
    max_train_bytes_per_codec = 12 * 1024 * 1024  # cap at 12 MB per codec for fast training
    max_small_train_files = 2000  # cap per-file argv count for fast training

    # Always include an archive-wide general high-order Range+LZ77 codec
    all_blobs = [sample_file_items[i][2] for i in indices]
    jobs.append(
        (
            f"archive-general-o{order}-range-lz77",
            all_blobs,
            [
                "--order", str(order),
                "--max-states", str(max_states),
                "--range",
                "--lz77", "--lz77-window", "65536", "--lz77-max-match", "512",
            ],
            False,
            None,
        )
    )

    small_codec_id = None
    if train_small_codec:
        strat_tag = {"arithmetic": "arith", "range": "range", "huffman": "huff"}[small_strategy]
        small_codec_id = f"archive-small-le{small_entry_bytes}-o{small_order}-{strat_tag}"
        small_args = [
            "--order", str(small_order),
            "--max-states", str(small_max_states),
            "--min-count", "2",
        ]
        if small_strategy == "arithmetic":
            small_args.append("--arithmetic")
        elif small_strategy == "range":
            small_args.append("--range")
        jobs.append(
            (
                small_codec_id,
                small_blobs,
                small_args,
                True,  # Feed each small entry separately to learn BOS (e.g. #REDIRECT [[) & EOS transitions
                max(small_entry_bytes * 4, 256),
            )
        )

    for seed_cid, blobs in sorted(clusters.items(), key=lambda kv: -len(kv[1])):
        total_b = sum(len(b) for b in blobs)
        if len(blobs) < min_cluster_files or total_b < 2048:
            continue
        is_lz = seed_by_id[seed_cid]["has_lz77"]
        short_name = re.sub(r"[^a-z0-9-]+", "-", seed_cid.lower()).strip("-")
        if not is_lz:
            # Small/redirect/stub cluster: high-order pure Range (zero LZ77 overhead)
            new_id = f"archive-{short_name}-o{order}"
            train_args = [
                "--order", str(order),
                "--max-states", str(min(max_states, 2048)),
                "--range",
            ]
        else:
            new_id = f"archive-{short_name}-o{order}"
            win = "65536" if ("64k" in short_name or "large" in short_name) else "32768"
            train_args = [
                "--order", str(order),
                "--max-states", str(max_states),
                "--range",
                "--lz77", "--lz77-window", win, "--lz77-max-match", "512",
            ]
        jobs.append((new_id, blobs, train_args, False, None))

    # 3. Train archive-specific codecs in parallel inside a temp dir, then load into memory
    new_bank = []
    with tempfile.TemporaryDirectory() as td:
        def run_train(job):
            cid, blobs, train_args, per_file, small_cap = job
            ecdc_p = os.path.abspath(os.path.join(td, f"{cid}.ecdc"))
            written = 0
            n_used = 0
            t_tr = time.perf_counter()
            if per_file:
                corpus_dir = os.path.join(td, f"{cid}_files")
                os.makedirs(corpus_dir, exist_ok=True)
                rel_paths = []
                for b in blobs:
                    if n_used >= max_small_train_files:
                        break
                    if written + len(b) > max_train_bytes_per_codec and written > 0:
                        break
                    fname = str(n_used)
                    with open(os.path.join(corpus_dir, fname), "wb") as f:
                        f.write(b)
                    rel_paths.append(fname)
                    written += len(b)
                    n_used += 1
                subprocess.run(
                    [ecdc_bin, "train", *rel_paths, "-o", ecdc_p] + train_args,
                    cwd=corpus_dir,
                    check=True,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
            else:
                corpus_p = os.path.join(td, f"{cid}.corpus")
                with open(corpus_p, "wb") as f:
                    for b in blobs:
                        if written + len(b) > max_train_bytes_per_codec and written > 0:
                            break
                        f.write(b)
                        f.write(b"\n")
                        written += len(b) + 1
                        n_used += 1
                subprocess.run(
                    [ecdc_bin, "train", corpus_p, "-o", ecdc_p] + train_args,
                    check=True,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
            ms = (time.perf_counter() - t_tr) * 1000.0
            entry = load_codec_entry(ffi, cid, ecdc_p)
            if entry is not None and small_cap is not None:
                entry["small_max_bytes"] = small_cap
            return entry, ms, n_used, written

        with concurrent.futures.ThreadPoolExecutor(max_workers=min(workers, len(jobs))) as pool:
            for entry, ms, nfiles, nbytes in pool.map(run_train, jobs):
                if entry is not None:
                    new_bank.append(entry)
                    print(
                        f"    retrained {entry['id']:<34} {len(entry['raw_ecdc'])/1024:7.1f} KB "
                        f"({nfiles} files, {nbytes/1e6:.2f} MB, {ms:.0f} ms)",
                        file=sys.stderr,
                        flush=True,
                    )

        # 3b. Symbol-level EM interleaved + orthogonal LZ77 bundle (.ecic) + PCA diagnostics
        interleave_pca_dim95 = None
        interleave_id = None
        if enable_interleave and ffi.has_interleaved and len(all_blobs) >= 4:
            # Build up to `interleave_max_k` non-LZ77 continuous Range seed codecs from top clusters
            # (or split all_blobs into K slices if fewer than 2 clusters qualified)
            ranked_clusters = [
                (cid, blobs)
                for cid, blobs in sorted(clusters.items(), key=lambda kv: -len(kv[1]))
                if len(blobs) >= max(2, min_cluster_files // 2)
            ][: max(2, interleave_max_k)]
            seed_slices: list[list[bytes]] = [blobs for _, blobs in ranked_clusters]
            if len(seed_slices) < 2 and len(all_blobs) >= 4:
                mid = len(all_blobs) // 2
                seed_slices = [all_blobs[:mid], all_blobs[mid:]]

            if len(seed_slices) >= 2:
                t_il = time.perf_counter()
                seed_ecdc_paths = []
                il_seed_order = max(1, min(order, 2))
                il_seed_states = min(max_states, 512)
                for si, sblobs in enumerate(seed_slices):
                    sp = os.path.join(td, f"il_seed_{si}.corpus")
                    se = os.path.join(td, f"il_seed_{si}.ecdc")
                    wbytes = 0
                    with open(sp, "wb") as f:
                        for b in sblobs:
                            if wbytes + len(b) > 2 * 1024 * 1024 and wbytes > 0:
                                break
                            f.write(b)
                            f.write(b"\n")
                            wbytes += len(b) + 1
                    subprocess.run(
                        [
                            ecdc_bin, "train", sp, "-o", se,
                            "--order", str(il_seed_order),
                            "--max-states", str(il_seed_states),
                            "--range",
                        ],
                        check=True,
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                    )
                    seed_ecdc_paths.append(se)

                # Build compact train/val corpora for symbol-level Hard EM + PCA summary
                em_train_p = os.path.join(td, "em_train.corpus")
                em_val_p = os.path.join(td, "em_val.corpus")
                pca_json_p = os.path.join(td, "pca.json")
                n_em = len(all_blobs)
                split_at = max(1, (n_em * 4) // 5)
                w_tr = 0
                with open(em_train_p, "wb") as f:
                    for b in all_blobs[:split_at]:
                        if w_tr + len(b) > 512 * 1024 and w_tr > 0:
                            break
                        f.write(b)
                        f.write(b"\n")
                        w_tr += len(b) + 1
                w_va = 0
                with open(em_val_p, "wb") as f:
                    for b in all_blobs[split_at:]:
                        if w_va + len(b) > 256 * 1024 and w_va > 0:
                            break
                        f.write(b)
                        f.write(b"\n")
                        w_va += len(b) + 1
                if w_va == 0:
                    em_val_p = em_train_p

                # Run cross-codec PCA summary on validation slice
                try:
                    subprocess.run(
                        [
                            ecdc_bin, "bank-analyze",
                            "--codecs", ",".join(seed_ecdc_paths),
                            em_val_p,
                            "--pca-window", "16",
                            "--export-pca", pca_json_p,
                        ],
                        check=True,
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                    )
                    with open(pca_json_p, "r", encoding="utf-8") as f:
                        pca_doc = json.load(f)
                        interleave_pca_dim95 = pca_doc.get("effective_dim_95")
                except Exception:
                    pass

                # Run symbol-level Hard EM with orthogonal LZ77 layer
                lz_tag = "-lz77" if interleave_lz77 else ""
                interleave_id = f"archive-interleaved-em-k{len(seed_ecdc_paths)}-o{min(order, 3)}{lz_tag}"
                ecic_p = os.path.join(td, f"{interleave_id}.ecic")
                em_cmd = [
                    ecdc_bin, "interleave-train",
                    "--codecs", ",".join(seed_ecdc_paths),
                    "--train", em_train_p,
                    "--val", em_val_p,
                    "--mode", "hard",
                    "--iters", str(max(1, interleave_em_iters)),
                    "--order", str(min(order, 3)),
                    "--max-states", str(min(max_states, 1024)),
                    "--strategy", "range",
                    "-o", ecic_p,
                ]
                if interleave_lz77:
                    em_cmd.append("--lz77")
                subprocess.run(
                    em_cmd,
                    check=True,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
                il_entry = load_interleaved_entry(ffi, interleave_id, ecic_p)
                if il_entry is not None:
                    new_bank.append(il_entry)
                    il_ms = (time.perf_counter() - t_il) * 1000.0
                    print(
                        f"    retrained {il_entry['id']:<34} {len(il_entry['raw_ecdc'])/1024:7.1f} KB "
                        f"(K={len(seed_ecdc_paths)} EM+{'ortho-LZ77' if interleave_lz77 else 'plain'}, "
                        f"PCA dim95={interleave_pca_dim95}, {il_ms:.0f} ms)",
                        file=sys.stderr,
                        flush=True,
                    )

    # 4. Measure new archive-specific bank ratio on the same bootstrap sample
    def eval_new(idx):
        data = sample_file_items[idx][2]
        cid, enc, _ = encode_best_in_bank(ffi, new_bank, data)
        return cid, len(enc)

    new_total_enc = 0
    new_wins = Counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        for cid, enc_len in pool.map(eval_new, indices):
            new_total_enc += enc_len
            new_wins[cid] += 1

    new_ratio = seed_total_raw / max(1, new_total_enc)
    retrain_sec = time.perf_counter() - t0
    print(
        f"  Archive-specific bank ready in {retrain_sec:.1f}s: sample ratio "
        f"{seed_ratio:.3f}x -> {new_ratio:.3f}x ({((seed_total_enc - new_total_enc)/max(1, seed_total_enc))*100:+.1f}% smaller)",
        file=sys.stderr,
        flush=True,
    )

    # Prune any archive codec that won 0 files on the sample (keep at least 1)
    active_bank = [c for c in new_bank if new_wins[c["id"]] > 0]
    if active_bank:
        for c in new_bank:
            if new_wins[c["id"]] == 0:
                if c.get("is_interleaved"):
                    ffi.free_interleaved(c["handle"])
                else:
                    ffi.free_codec(c["handle"])
        new_bank = active_bank

    surviving_small_id = small_codec_id if (small_codec_id and new_wins[small_codec_id] > 0) else None
    surviving_il_id = interleave_id if (interleave_id and new_wins[interleave_id] > 0) else None
    retrain_stats = {
        "sample_files": len(sample_file_items),
        "sample_raw_bytes": seed_total_raw,
        "seed_sample_ratio": round(seed_ratio, 4),
        "retrained_sample_ratio": round(new_ratio, 4),
        "retrain_seconds": round(retrain_sec, 2),
        "retrain_order": order,
        "retrain_max_states": max_states,
        "small_entry_bytes": small_entry_bytes,
        "small_sample_files": len(small_blobs),
        "small_codec_id": surviving_small_id,
        "interleaved_codec_id": surviving_il_id,
        "interleaved_lz77": interleave_lz77 if enable_interleave else False,
        "pca_effective_dim_95": interleave_pca_dim95,
        "seed_cluster_counts": {k: len(v) for k, v in clusters.items()},
    }
    return new_bank, retrain_stats


def encode_varint(val: int) -> bytes:
    out = bytearray()
    while True:
        b = val & 0x7F
        val >>= 7
        if val:
            b |= 0x80
        out.append(b)
        if not val:
            break
    return bytes(out)


def train_ecar_name_codec(
    sample_names: list[str],
    ecdc_bin: str,
    order: int = 2,
    max_states: int = 256,
    strategy: str = "range",
) -> bytes:
    """Train an EOS-delimited byte-alphabet + LZ77 .ecdc codec for ECAR v2 1 KiB filename blocks."""
    corpus = ("\0".join(sample_names)).encode("utf-8") if sample_names else b"articles/aa/Sample__1.sfx"
    with tempfile.TemporaryDirectory(prefix="ecar_names_") as td:
        in_p = os.path.join(td, "names.bin")
        out_p = os.path.join(td, "names.ecdc")
        with open(in_p, "wb") as f:
            f.write(corpus)
        cmd = [
            ecdc_bin,
            "train",
            in_p,
            "-o",
            out_p,
            "--order",
            str(order),
            "--max-states",
            str(max_states),
            "--min-count",
            "2",
            "--alphabet",
            "bytes",
            "--lz77",
            "--lz77-window",
            "4096",
            "--lz77-min-match",
            "3",
        ]
        if strategy == "range":
            cmd.append("--range")
        elif strategy == "arithmetic":
            cmd.append("--arithmetic")
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        with open(out_p, "rb") as f:
            return f.read()


class EcarStreamWriter:
    """Streaming writer for .ecar v2 (incremental 1 KiB filename index blocks + aligned data blocks)."""

    INDEX_BLOCK_SIZE = 1024
    INDEX_BLOCK_HEADER_LEN = 12

    def __init__(self, path: str, ffi: EcdcFFI, name_codec_bytes: bytes):
        self.path = path
        self.ffi = ffi
        self.name_codec_bytes = name_codec_bytes
        self.name_codec_handle = ffi.load_codec(name_codec_bytes)
        self._f = open(path, "wb", buffering=256 * 1024)
        # Header: magic (4B) | version (1B = 2) | flags (1B = 0) | name_codec_len (u32 LE) | name_codec
        self._f.write(b"ECAR")
        self._f.write(bytes([2, 0]))
        self._f.write(struct.pack("<I", len(name_codec_bytes)))
        self._f.write(name_codec_bytes)
        self._cur_block_offset: Optional[int] = None
        self._pending_names: list[bytes] = []
        self._pending_exec: list[bool] = []
        self._last_encoded: bytes = b""
        self._last_encoded_count: int = 0
        self._unencoded_raw_bytes: int = 0

    @classmethod
    def _max_payload(cls, count: int) -> int:
        return cls.INDEX_BLOCK_SIZE - cls.INDEX_BLOCK_HEADER_LEN - ((count + 7) // 8)

    def _reserve_block(self):
        self._cur_block_offset = self._f.tell()
        self._f.write(b"\x00" * self.INDEX_BLOCK_SIZE)

    def _flush_block(self, next_block_offset: int):
        if self._cur_block_offset is None or not self._pending_names:
            return
        if self._last_encoded_count < len(self._pending_names):
            self._last_encoded = self.ffi.encode_eos(
                self.name_codec_handle, b"\x00".join(self._pending_names)
            )
            self._last_encoded_count = len(self._pending_names)
        n = len(self._pending_names)
        bitset_len = (n + 7) // 8
        bitset = bytearray(bitset_len)
        for i, ex in enumerate(self._pending_exec):
            if ex:
                bitset[i // 8] |= 1 << (i % 8)
        block = bytearray(self.INDEX_BLOCK_SIZE)
        struct.pack_into("<QHH", block, 0, next_block_offset, n, len(self._last_encoded))
        block[12 : 12 + bitset_len] = bitset
        p_start = 12 + bitset_len
        block[p_start : p_start + len(self._last_encoded)] = self._last_encoded
        end_pos = self._f.tell()
        self._f.seek(self._cur_block_offset)
        self._f.write(block)
        self._f.seek(end_pos)
        self._pending_names.clear()
        self._pending_exec.clear()
        self._last_encoded = b""
        self._last_encoded_count = 0
        self._unencoded_raw_bytes = 0

    def write_file(self, name: str, data: bytes, executable: bool = False):
        clean_b = name.lstrip("./").encode("utf-8")
        if self._cur_block_offset is None:
            self._reserve_block()
        new_count = len(self._pending_names) + 1
        max_p = self._max_payload(new_count)
        est = len(self._last_encoded) + (self._unencoded_raw_bytes + len(clean_b) + 1) * 4 + 32
        if new_count > 65535 or est > max_p:
            trial_raw = b"\x00".join(self._pending_names + [clean_b])
            trial = self.ffi.encode_eos(self.name_codec_handle, trial_raw)
            if new_count <= 65535 and len(trial) <= max_p:
                self._pending_names.append(clean_b)
                self._pending_exec.append(bool(executable))
                self._last_encoded = trial
                self._last_encoded_count = len(self._pending_names)
                self._unencoded_raw_bytes = 0
            else:
                next_off = self._f.tell()
                self._flush_block(next_off)
                self._reserve_block()
                single = self.ffi.encode_eos(self.name_codec_handle, clean_b)
                if len(single) > self._max_payload(1):
                    raise ValueError(f"ECAR v2 filename too long for 1 KiB index block: {name}")
                self._pending_names.append(clean_b)
                self._pending_exec.append(bool(executable))
                self._last_encoded = single
                self._last_encoded_count = 1
                self._unencoded_raw_bytes = 0
        else:
            self._pending_names.append(clean_b)
            self._pending_exec.append(bool(executable))
            self._unencoded_raw_bytes += len(clean_b) + 1

        self._f.write(encode_varint(len(data)))
        self._f.write(data)

    def close(self):
        if self._f is not None:
            self._flush_block(0)
            self._f.close()
            self._f = None
        if self.name_codec_handle is not None:
            self.ffi.free_codec(self.name_codec_handle)
            self.name_codec_handle = None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()


def main():
    ap = argparse.ArgumentParser(
        description="Stream-rewrite a Wikipedia dump or archive directly into a .ecar (or .tar) of self-extracting .sfx files."
    )
    ap.add_argument("input", help="Input .tar.bz2, .zip (enwik9.zip), or Wikipedia .xml.bz2(.part) archive")
    ap.add_argument("-o", "--output", default=None, help="Output .ecar or .tar path (default: <input>.ecar)")
    ap.add_argument(
        "--input-mode",
        choices=["auto", "tar-bz2", "zip", "wiki-xml-bz2", "wiki-xml-zip", "wiki-xml"],
        default="auto",
        help="Input archive type (default: auto-detect)",
    )
    ap.add_argument(
        "--all-namespaces",
        action="store_true",
        help="Include all Wikipedia namespaces (default: main article namespace only)",
    )
    ap.add_argument(
        "--keep-redirects",
        action="store_true",
        help="Keep Wikipedia redirect pages as .sfx articles instead of stripping them into redirects.json",
    )
    ap.add_argument("--codecs-dir", default=DEFAULT_CODECS_DIR, help="Directory containing seed .ecdc codecs")
    ap.add_argument("--codecs", default=None, help="Comma-separated list of seed codec IDs from --codecs-dir")
    ap.add_argument("--all-codecs", action="store_true", help="Use all byte-alphabet .ecdc codecs in --codecs-dir")
    ap.add_argument("--no-retrain", action="store_true", help="Skip bootstrap sample & archive-specific codec retraining")
    ap.add_argument("--sample-size", type=int, default=400, help="Bootstrap sample file count for archive-specific retraining (default: 400)")
    ap.add_argument("--sample-max-mb", type=float, default=32.0, help="Max uncompressed MB buffered for bootstrap sample (default: 32)")
    ap.add_argument("--retrain-order", type=int, default=3, help="Markov order for archive-specific retrained codecs (default: 3)")
    ap.add_argument("--retrain-max-states", type=int, default=2048, help="Max Markov states for archive-specific codecs (default: 2048)")
    ap.add_argument("--small-entry-bytes", type=int, default=50, help="Max uncompressed bytes for dedicated small-entry dictionary/codec (0 to disable, default: 50)")
    ap.add_argument("--small-order", type=int, default=4, help="Markov order for the small-entry codec (default: 4)")
    ap.add_argument("--small-max-states", type=int, default=512, help="Max Markov states for the small-entry codec (default: 512)")
    ap.add_argument("--small-strategy", choices=["arithmetic", "range", "huffman"], default="arithmetic", help="Entropy coding strategy for the small-entry codec (default: arithmetic)")
    ap.add_argument("--min-cluster-files", type=int, default=15, help="Min sample files in a seed cluster to train a dedicated codec (default: 15)")
    ap.add_argument("--no-interleave", action="store_true", help="Disable symbol-level EM interleaved (.ecic) bundle retraining")
    ap.add_argument("--interleave-no-lz77", action="store_true", help="Disable orthogonal LZ77 layer on the interleaved .ecic bundle")
    ap.add_argument("--interleave-em-iters", type=int, default=3, help="Symbol-level Hard EM iterations for interleaved .ecic training (default: 3)")
    ap.add_argument("--interleave-max-k", type=int, default=3, help="Max constituent codecs K for interleaved .ecic bundle (default: 3)")
    ap.add_argument("--seed", type=int, default=42, help="Deterministic PRNG seed for bootstrap sampling (default: 42)")
    ap.add_argument("--limit", type=int, default=None, help="Optional maximum number of files/articles to rewrite (default: unlimited)")
    ap.add_argument("--workers", type=int, default=min(16, os.cpu_count() or 4), help="Worker threads for parallel encoding")
    ap.add_argument("--verify", action="store_true", help="Verify lossless round-trip decode on every winning encoding")
    ap.add_argument("--interpreter", default="/usr/bin/env -S ecdc", help="Interpreter for alias wrappers or full shebangs")
    ap.add_argument("--codec-ref-prefix", default="codecs", help="Codec path prefix (default: codecs)")
    ap.add_argument("--full-shebang", action="store_true", help="Emit full `#!...ecdc decode --codec ...` headers instead of compact `#!../0` alias headers")
    ap.add_argument("--ffi-lib", default=None, help="Override path to libentropy_codec.{so,dylib,dll}")
    ap.add_argument("--ecdc-bin", default=ECDC_BIN, help="Path to ecdc CLI binary for archive-specific retraining")
    ap.add_argument("--progress-every", type=int, default=250, help="Print progress stats every N files")
    args = ap.parse_args()

    out_path = args.output
    if not out_path:
        base = args.input
        for suf in (".tar.bz2", ".tbz2", ".xml.bz2.part", ".xml.bz2", ".bz2", ".zip", ".xml"):
            if base.endswith(suf):
                base = base[: -len(suf)]
                break
        out_path = base + ".ecar"

    is_ecar = not out_path.endswith(".tar")

    mode = detect_input_mode(args.input, args.input_mode)
    ffi_path = find_ffi_lib(args.ffi_lib)
    ffi = EcdcFFI(ffi_path)

    codec_list = [s.strip() for s in args.codecs.split(",") if s.strip()] if args.codecs else None
    bank = load_codec_bank(ffi, args.codecs_dir, codec_list, args.all_codecs)

    print(
        f"Streaming rewrite: {args.input} ({mode}) -> {out_path}\n"
        f"  Seed codecs ({len(bank)}): {', '.join(c['id'] for c in bank)}\n"
        f"  Retrain: {not args.no_retrain} (sample={args.sample_size}, order={args.retrain_order}, states={args.retrain_max_states}) | "
        f"Workers: {args.workers} | Limit: {args.limit if args.limit is not None else 'unlimited'} | Verify: {args.verify}",
        file=sys.stderr,
        flush=True,
    )

    strip_redirects = not args.keep_redirects
    if mode == "tar-bz2":
        source_iter = iter_tar_bz2(args.input)
    elif mode == "zip":
        source_iter = iter_generic_zip(args.input)
    elif mode == "wiki-xml-zip":
        source_iter = iter_wiki_xml_zip(
            args.input, all_namespaces=args.all_namespaces, strip_redirects=strip_redirects
        )
    elif mode == "wiki-xml":
        source_iter = iter_wiki_xml_plain(
            args.input, all_namespaces=args.all_namespaces, strip_redirects=strip_redirects
        )
    else:
        source_iter = iter_wiki_xml_bz2(
            args.input, all_namespaces=args.all_namespaces, strip_redirects=strip_redirects
        )
    bootstrap_all = []
    bootstrap_files = []
    redirects: dict[str, str] = {}
    retrain_stats = None
    stream_file_count = 0

    try:
        # Phase 1: Buffer bootstrap sample and retrain archive-specific codecs
        if not args.no_retrain:
            if not os.path.isfile(args.ecdc_bin):
                raise SystemExit(
                    f"ecdc CLI not found at {args.ecdc_bin}. Build with: cargo build --release -p entropy-codec-cli"
                )
            sample_cap_bytes = int(args.sample_max_mb * 1024 * 1024)
            sample_bytes = 0
            target_sample = args.sample_size
            if args.limit is not None:
                target_sample = min(target_sample, args.limit)

            for item in source_iter:
                kind = item[0]
                if kind == "redirect":
                    src_title, dst_title = item[1]
                    redirects[src_title] = dst_title
                    continue
                if kind in ("file", "wiki"):
                    if args.limit is not None and stream_file_count >= args.limit:
                        break
                    stream_file_count += 1
                    bootstrap_files.append(item)
                    sample_bytes += len(item[2])
                bootstrap_all.append(item)
                if len(bootstrap_files) >= target_sample or sample_bytes >= sample_cap_bytes:
                    break

            if bootstrap_files:
                seed_bank = bank
                bank, retrain_stats = retrain_archive_codecs(
                    ffi=ffi,
                    seed_bank=seed_bank,
                    sample_file_items=bootstrap_files,
                    order=args.retrain_order,
                    max_states=args.retrain_max_states,
                    min_cluster_files=args.min_cluster_files,
                    workers=args.workers,
                    seed=args.seed,
                    ecdc_bin=args.ecdc_bin,
                    small_entry_bytes=args.small_entry_bytes,
                    small_order=args.small_order,
                    small_max_states=args.small_max_states,
                    small_strategy=args.small_strategy,
                    enable_interleave=not args.no_interleave,
                    interleave_lz77=not args.interleave_no_lz77,
                    interleave_em_iters=args.interleave_em_iters,
                    interleave_max_k=args.interleave_max_k,
                )
                free_bank(ffi, seed_bank)

        codec_aliases = {str(idx): c["id"] for idx, c in enumerate(bank)}
        id_to_alias = {c["id"]: str(idx) for idx, c in enumerate(bank)}
        codec_by_id = {c["id"]: c for c in bank}
        full_shebangs = {
            c["id"]: make_full_shebang(
                args.interpreter, args.codec_ref_prefix, c["id"], c.get("is_interleaved", False)
            )
            for c in bank
        }

        in_q: queue.Queue = queue.Queue(maxsize=max(16, args.workers * 4))
        out_q: queue.Queue = queue.Queue(maxsize=max(16, args.workers * 4))
        SENTINEL = object()
        worker_error: list[BaseException] = []
        stop_event = threading.Event()

        def entry_name_for(kind, meta):
            if kind == "wiki":
                page_id, title = meta
                return sanitize_article_path(page_id, title)
            src_ti: tarfile.TarInfo = meta
            return src_ti.name if src_ti.name.endswith(".sfx") else src_ti.name + ".sfx"

        def worker_fn():
            try:
                while not stop_event.is_set():
                    item = in_q.get()
                    if item is SENTINEL:
                        in_q.task_done()
                        break
                    kind, meta, data = item
                    if kind == "other":
                        out_q.put(("other", meta, None, None, 0))
                    else:
                        cid, enc, entry = encode_best_in_bank(ffi, bank, data)
                        if args.verify:
                            if entry.get("is_interleaved"):
                                dec = ffi.interleaved_decode_eos(entry["handle"], enc, len(data))
                            else:
                                dec = ffi.decode_eos(entry["handle"], enc, len(data))
                            if dec != data:
                                raise RuntimeError(
                                    f"Lossless verification failed for codec {cid} (len={len(data)})"
                                )
                        if args.full_shebang:
                            hdr = full_shebangs[cid]
                        else:
                            ename = entry_name_for(kind, meta)
                            hdr = make_compact_shebang(ename, id_to_alias[cid])
                        out_q.put((kind, meta, cid, hdr + enc, len(data)))
                    in_q.task_done()
            except BaseException as exc:
                worker_error.append(exc)
                stop_event.set()
            finally:
                out_q.put(SENTINEL)

        def reader_fn():
            nonlocal stream_file_count
            try:
                # Emit buffered bootstrap items first, then release memory
                for item in bootstrap_all:
                    if stop_event.is_set():
                        return
                    in_q.put(item)
                bootstrap_all.clear()
                bootstrap_files.clear()

                # Continue streaming the remainder of the archive
                for item in source_iter:
                    if stop_event.is_set():
                        break
                    kind = item[0]
                    if kind == "redirect":
                        src_title, dst_title = item[1]
                        redirects[src_title] = dst_title
                        continue
                    if kind in ("file", "wiki"):
                        if args.limit is not None and stream_file_count >= args.limit:
                            break
                        stream_file_count += 1
                    in_q.put(item)
            except BaseException as exc:
                worker_error.append(exc)
                stop_event.set()
            finally:
                for _ in range(args.workers):
                    in_q.put(SENTINEL)

        t_start = time.perf_counter()
        files_written = 0
        total_raw = 0
        total_sfx = 0
        win_counts = Counter()
        index_entries = []

        os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
        now_ts = int(time.time())

        if is_ecar:
            sample_names = [f"codecs/{c['id']}{c.get('ext', '.ecdc')}" for c in bank]
            if not args.full_shebang:
                sample_names.extend(codec_aliases.keys())
            if redirects:
                sample_names.append("redirects.json.sfx")
            for kind, meta, _ in bootstrap_files:
                sample_names.append(entry_name_for(kind, meta))
            name_codec_bytes = train_ecar_name_codec(
                sample_names,
                ecdc_bin=args.ecdc_bin,
                order=2,
                max_states=256,
                strategy="range",
            )
            archive_ctx = EcarStreamWriter(out_path, ffi, name_codec_bytes)
        else:
            archive_ctx = tarfile.open(out_path, mode="w|")

        def write_archive_entry(arch, name: str, data: bytes, mode_bits: int, mtime: int):
            if is_ecar:
                arch.write_file(name, data, executable=(mode_bits & 0o111) != 0)
            else:
                ti = tarfile.TarInfo(name=name)
                ti.size = len(data)
                ti.mode = mode_bits
                ti.mtime = mtime
                arch.addfile(ti, io.BytesIO(data))

        with archive_ctx as out_arch:
            # 1. Embed the archive-specific codec bank (.ecdc / .ecic) and compact runnable aliases (`0`, `1`, ...)
            for c in bank:
                ext = c.get("ext", ".ecdc")
                write_archive_entry(out_arch, f"codecs/{c['id']}{ext}", c["raw_ecdc"], 0o644, now_ts)
            if not args.full_shebang:
                for alias_id, cid in codec_aliases.items():
                    is_il = codec_by_id[cid].get("is_interleaved", False)
                    wrapper = make_alias_wrapper(args.interpreter, args.codec_ref_prefix, cid, is_il)
                    write_archive_entry(out_arch, alias_id, wrapper, 0o755, now_ts)

            # 2. Stream buffered sample + remaining archive through worker pool
            reader_t = threading.Thread(target=reader_fn, daemon=True)
            workers_t = [threading.Thread(target=worker_fn, daemon=True) for _ in range(args.workers)]
            reader_t.start()
            for w in workers_t:
                w.start()

            finished_workers = 0
            while finished_workers < args.workers:
                res = out_q.get()
                if res is SENTINEL:
                    finished_workers += 1
                    continue
                kind, meta, cid, sfx_bytes, raw_len = res
                if kind == "other":
                    if not is_ecar:
                        out_arch.addfile(meta)
                    continue

                if kind == "wiki":
                    page_id, title = meta
                    entry_name = sanitize_article_path(page_id, title)
                    mode_bits = 0o755
                    mtime = now_ts
                    index_entries.append([title, entry_name, raw_len, len(sfx_bytes), cid])
                else:
                    src_ti: tarfile.TarInfo = meta
                    entry_name = src_ti.name if src_ti.name.endswith(".sfx") else src_ti.name + ".sfx"
                    mode_bits = (src_ti.mode | 0o111) & 0o777
                    mtime = src_ti.mtime
                    index_entries.append([src_ti.name, entry_name, raw_len, len(sfx_bytes), cid])

                write_archive_entry(out_arch, entry_name, sfx_bytes, mode_bits, mtime)
                files_written += 1
                total_raw += raw_len
                total_sfx += len(sfx_bytes)
                win_counts[cid] += 1

                if args.progress_every > 0 and files_written % args.progress_every == 0:
                    dt = max(1e-6, time.perf_counter() - t_start)
                    mb_s = (total_raw / (1024 * 1024)) / dt
                    ratio = total_raw / max(1, total_sfx)
                    print(
                        f"  [{files_written:,} files] raw={total_raw/1e6:.2f} MB -> sfx={total_sfx/1e6:.2f} MB "
                        f"({ratio:.2f}x) | {mb_s:.1f} MB/s ({files_written/dt:.0f} files/s)",
                        file=sys.stderr,
                        flush=True,
                    )

            reader_t.join()
            for w in workers_t:
                w.join()

            if worker_error:
                raise worker_error[0]

            # 3. Write redirects (compressed as redirects.json.sfx for .ecar, raw JSON for .tar)
            if redirects:
                redir_bytes = json.dumps(redirects, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
                wrote_sfx_redir = False
                if is_ecar and bank:
                    best_redir = None
                    for c in bank:
                        try:
                            if c.get("is_interleaved", False):
                                enc = ffi.interleaved_encode_eos(c["handle"], redir_bytes)
                            else:
                                enc = ffi.encode_eos(c["handle"], redir_bytes)
                            cid = c["id"]
                            hdr = (
                                f"#!./{id_to_alias[cid]}\n".encode("ascii")
                                if not args.full_shebang
                                else full_shebangs[cid]
                            )
                            cand = hdr + enc
                            if len(cand) < len(redir_bytes) and (best_redir is None or len(cand) < len(best_redir)):
                                best_redir = cand
                        except Exception:
                            continue
                    if best_redir is not None:
                        write_archive_entry(out_arch, "redirects.json.sfx", best_redir, 0o755, now_ts)
                        wrote_sfx_redir = True
                if not wrote_sfx_redir:
                    write_archive_entry(out_arch, "redirects.json", redir_bytes, 0o644, now_ts)

            # 4. Only embed legacy JSON index/manifest in non-.ecar (.tar) archives;
            #    .ecar readers page through the archive directly and build an in-memory index.
            elapsed = max(1e-6, time.perf_counter() - t_start)
            summary = {
                "source": args.input,
                "input_mode": mode,
                "output_format": "ecar" if is_ecar else "tar",
                "retrained": not args.no_retrain,
                "retrain_stats": retrain_stats,
                "files_written": files_written,
                "redirects_stripped": len(redirects),
                "redirects_file": "redirects.json" if redirects else None,
                "total_raw_bytes": total_raw,
                "total_sfx_bytes": total_sfx,
                "payload_ratio": round(total_raw / max(1, total_sfx), 4),
                "codec_bank_bytes": sum(len(c["raw_ecdc"]) for c in bank),
                "codecs": [c["id"] for c in bank],
                "codec_files": {c["id"]: f"codecs/{c['id']}{c.get('ext', '.ecdc')}" for c in bank},
                "codec_aliases": codec_aliases,
                "compact_shebang": not args.full_shebang,
                "elapsed_seconds": round(elapsed, 2),
                "throughput_mb_s": round((total_raw / (1024 * 1024)) / elapsed, 2),
                "verified": args.verify,
                "codec_wins": dict(win_counts),
            }
            if not is_ecar:
                idx_bytes = json.dumps(index_entries, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
                write_archive_entry(out_arch, "index.json", idx_bytes, 0o644, now_ts)
                m_bytes = (json.dumps(summary, indent=2) + "\n").encode("utf-8")
                write_archive_entry(out_arch, "manifest.json", m_bytes, 0o644, now_ts)

        out_bytes = os.path.getsize(out_path)
        summary["output_bytes"] = out_bytes
        summary["overall_ratio"] = round(total_raw / max(1, out_bytes), 4)
        print(json.dumps(summary, indent=2))
    finally:
        free_bank(ffi, bank)


if __name__ == "__main__":
    main()
