#!/usr/bin/env python3
"""Streaming archive rewriter: `.tar.bz2` or Wikipedia `.xml.bz2(.part)` -> `.ecdc.tar`
containing a shared `codecs/*.ecdc` bank + executable self-extracting (`#!`) `.sfx` files.

Uses `target/release/libentropy_codec.so` (C-ABI FFI via ctypes) for zero-subprocess,
multi-threaded in-process encoding across all CPU cores with bounded memory.

Examples:
  # Quick test on first 200 Wikipedia articles (with lossless verification):
  python3 experiments/wikipedia-encoder/rewrite_archive.py \\
    /home/andrew/code/enwiki-latest-pages-articles-multistream.xml.bz2.part \\
    -o /tmp/enwiki-sample.ecdc.tar --limit 200 --verify

  # Full unlimited streaming run on a Wikipedia dump:
  python3 experiments/wikipedia-encoder/rewrite_archive.py \\
    /home/andrew/code/enwiki-latest-pages-articles-multistream.xml.bz2.part \\
    -o enwiki.ecdc.tar

  # Rewrite any generic .tar.bz2 archive into a .ecdc.tar of executable .sfx files:
  python3 experiments/wikipedia-encoder/rewrite_archive.py \\
    backup.tar.bz2 -o backup.ecdc.tar --codecs-dir experiments/wikipedia-encoder/.cache/codecs
"""

import argparse
import bz2
import ctypes
import html
import io
import json
import os
import queue
import re
import sys
import tarfile
import threading
import time
from collections import Counter

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
DEFAULT_CODECS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".cache", "codecs")

# Default high-ROI byte-alphabet codec subset (fast, covers redirects/stubs + medium/large prose + tables)
DEFAULT_WIKI_CODECS = [
    "cluster-redirects-range",
    "markov-o2-huff-lz77-fast",
    "markov-o2-huff-lz77",
    "markov-o2-range-lz77",
    "cluster-tables-range-lz77",
    "cluster-prose-large-lz77",
]

# Status codes from entropy_codec.h
ECDC_OK = 0
ECDC_BUFFER_TOO_SMALL = -2

PAGE_RE = re.compile(r"<page>(.*?)</page>", re.DOTALL)
TITLE_RE = re.compile(r"<title>(.*?)</title>", re.DOTALL)
NS_RE = re.compile(r"<ns>(\d+)</ns>")
ID_RE = re.compile(r"<id>(\d+)</id>")
TEXT_RE = re.compile(r"<text[^>]*>(.*?)</text>", re.DOTALL)
SAFE_NAME_RE = re.compile(r"[^A-Za-z0-9._-]+")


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
    """Inspect .ecdc binary header (offset 5 = flags) for alphabet and LZ77 bit."""
    if len(ecdc_bytes) < 28 or ecdc_bytes[:4] != b"ECDC":
        raise ValueError("Invalid .ecdc file")
    flags = ecdc_bytes[5]
    eos_delimited = (flags & 1) != 0
    alpha_id = (flags >> 3) & 0x03  # 0=Bytes, 1=Utf8, 2=Tokens, 3=Words
    has_lz77 = (flags & 0x20) != 0
    return eos_delimited, alpha_id, has_lz77


def load_codec_bank(ffi: EcdcFFI, codecs_dir: str, codec_list: list[str] | None, use_all: bool):
    if not os.path.isdir(codecs_dir):
        raise SystemExit(f"Codecs directory not found: {codecs_dir}")

    available = {}
    for fname in sorted(os.listdir(codecs_dir)):
        if fname.endswith(".ecdc"):
            cid = fname[:-5]
            available[cid] = os.path.join(codecs_dir, fname)

    if not available:
        raise SystemExit(f"No .ecdc files found in {codecs_dir}")

    if codec_list:
        selected_ids = [cid for cid in codec_list if cid in available]
        missing = [cid for cid in codec_list if cid not in available]
        if missing:
            raise SystemExit(f"Requested codec(s) not found in {codecs_dir}: {missing}")
    elif not use_all and any(cid in available for cid in DEFAULT_WIKI_CODECS):
        selected_ids = [cid for cid in DEFAULT_WIKI_CODECS if cid in available]
    else:
        selected_ids = list(available.keys())

    bank = []
    for cid in selected_ids:
        path = available[cid]
        with open(path, "rb") as f:
            raw = f.read()
        eos_delimited, alpha_id, has_lz77 = parse_ecdc_header_flags(raw)
        if alpha_id != 0 or not eos_delimited:
            # FFI ecdc_encode_eos operates on Bytes + EOS-delimited codecs
            continue
        handle = ffi.load_codec(raw)
        bank.append(
            {
                "id": cid,
                "path": path,
                "raw_ecdc": raw,
                "handle": handle,
                "has_lz77": has_lz77,
            }
        )

    if not bank:
        raise SystemExit(
            f"No EOS-delimited byte-alphabet .ecdc codecs found in {codecs_dir}."
        )
    return bank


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
    """Stream entries from a .tar.bz2 archive.
    Yields ('file', tarinfo, raw_bytes) or ('other', tarinfo, None).
    """
    with tarfile.open(path, mode="r|bz2") as tf:
        for member in tf:
            if member.isfile():
                fobj = tf.extractfile(member)
                data = fobj.read() if fobj is not None else b""
                yield ("file", member, data)
            else:
                yield ("other", member, None)


def iter_wiki_xml_bz2(path: str):
    """Stream main-namespace articles from a Wikipedia multistream .xml.bz2(.part) dump.
    Yields ('wiki', (page_id, title), raw_utf8_bytes).
    """
    decompressor = bz2.BZ2Decompressor()
    buf = ""
    chunk_size = 256 * 1024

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
                    # Truncated tail of .part file
                    return
                if out:
                    buf += out.decode("utf-8", errors="replace")
                    last_end = 0
                    for m in PAGE_RE.finditer(buf):
                        last_end = m.end()
                        page_xml = m.group(1)
                        ns_m = NS_RE.search(page_xml)
                        if not ns_m or ns_m.group(1) != "0":
                            continue
                        t_m = TITLE_RE.search(page_xml)
                        id_m = ID_RE.search(page_xml)
                        tx_m = TEXT_RE.search(page_xml)
                        if not (t_m and id_m and tx_m):
                            continue
                        title = html.unescape(t_m.group(1))
                        text = html.unescape(tx_m.group(1))
                        if not text:
                            continue
                        yield ("wiki", (int(id_m.group(1)), title), text.encode("utf-8"))
                    if last_end > 0:
                        buf = buf[last_end:]
                    elif len(buf) > 16 * 1024 * 1024:
                        idx = buf.rfind("<page>")
                        buf = buf[idx:] if idx >= 0 else ""
                if decompressor.eof:
                    unused = decompressor.unused_data
                    decompressor = bz2.BZ2Decompressor()
                    if unused:
                        raw = unused
                        pos = 0
                        continue
                break


def detect_input_mode(path: str, requested: str) -> str:
    if requested != "auto":
        return requested
    lower = path.lower()
    if lower.endswith(".tar.bz2") or lower.endswith(".tbz2") or lower.endswith(".tbz"):
        return "tar-bz2"
    if ".xml.bz2" in lower:
        return "wiki-xml-bz2"
    # Probe first decompressed bytes: XML starts with '<mediawiki' or '<?xml'
    try:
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


def make_shebang(interpreter: str, codec_ref_prefix: str, codec_id: str) -> bytes:
    codec_ref = os.path.join(codec_ref_prefix, f"{codec_id}.ecdc")
    return f"#!{interpreter} decode --skip-shebang --codec {quote_shebang(codec_ref)}\n".encode("utf-8")


def main():
    ap = argparse.ArgumentParser(
        description="Stream-rewrite a .tar.bz2 or Wikipedia .xml.bz2(.part) archive into a .ecdc.tar of self-extracting .sfx files."
    )
    ap.add_argument("input", help="Input .tar.bz2 or Wikipedia .xml.bz2(.part) archive")
    ap.add_argument("-o", "--output", default=None, help="Output .ecdc.tar path (default: <input>.ecdc.tar)")
    ap.add_argument(
        "--input-mode",
        choices=["auto", "tar-bz2", "wiki-xml-bz2"],
        default="auto",
        help="Input archive type (default: auto-detect)",
    )
    ap.add_argument("--codecs-dir", default=DEFAULT_CODECS_DIR, help="Directory containing trained .ecdc codecs")
    ap.add_argument("--codecs", default=None, help="Comma-separated list of codec IDs to use from --codecs-dir")
    ap.add_argument("--all-codecs", action="store_true", help="Use all byte-alphabet .ecdc codecs in --codecs-dir")
    ap.add_argument("--limit", type=int, default=None, help="Optional maximum number of files/articles to rewrite (default: unlimited)")
    ap.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 4), help="Worker threads for parallel encoding")
    ap.add_argument("--verify", action="store_true", help="Verify lossless round-trip decode on every winning encoding")
    ap.add_argument("--interpreter", default="/usr/bin/env -S ecdc", help="Shebang interpreter for .sfx entries")
    ap.add_argument("--codec-ref-prefix", default="codecs", help="Codec path prefix written into .sfx #! headers (default: codecs)")
    ap.add_argument("--ffi-lib", default=None, help="Override path to libentropy_codec.{so,dylib,dll}")
    ap.add_argument("--progress-every", type=int, default=250, help="Print progress stats every N files")
    args = ap.parse_args()

    out_path = args.output
    if not out_path:
        base = args.input
        for suf in (".tar.bz2", ".tbz2", ".xml.bz2.part", ".xml.bz2", ".bz2"):
            if base.endswith(suf):
                base = base[: -len(suf)]
                break
        out_path = base + ".ecdc.tar"

    mode = detect_input_mode(args.input, args.input_mode)
    ffi_path = find_ffi_lib(args.ffi_lib)
    ffi = EcdcFFI(ffi_path)

    codec_list = [s.strip() for s in args.codecs.split(",") if s.strip()] if args.codecs else None
    bank = load_codec_bank(ffi, args.codecs_dir, codec_list, args.all_codecs)
    shebangs = {c["id"]: make_shebang(args.interpreter, args.codec_ref_prefix, c["id"]) for c in bank}

    print(
        f"Streaming rewrite: {args.input} ({mode}) -> {out_path}\n"
        f"  Codecs ({len(bank)}): {', '.join(c['id'] for c in bank)}\n"
        f"  Workers: {args.workers} | Limit: {args.limit if args.limit is not None else 'unlimited'} | Verify: {args.verify}",
        file=sys.stderr,
        flush=True,
    )

    in_q: queue.Queue = queue.Queue(maxsize=max(16, args.workers * 4))
    out_q: queue.Queue = queue.Queue(maxsize=max(16, args.workers * 4))
    SENTINEL = object()
    worker_error: list[BaseException] = []
    stop_event = threading.Event()

    def encode_best(data: bytes):
        best_cid = None
        best_enc = None
        best_handle = None
        data_len = len(data)
        has_non_lz = any(not c["has_lz77"] for c in bank)

        for c in bank:
            # Skip LZ77 codecs on tiny <128B blobs when a non-LZ77 codec is available
            if data_len < 128 and c["has_lz77"] and has_non_lz:
                continue
            enc = ffi.encode_eos(c["handle"], data)
            if best_enc is None or len(enc) < len(best_enc):
                best_enc = enc
                best_cid = c["id"]
                best_handle = c["handle"]

        if args.verify and best_handle is not None and best_enc is not None:
            dec = ffi.decode_eos(best_handle, best_enc, data_len)
            if dec != data:
                raise RuntimeError(f"Lossless verification failed for codec {best_cid} (len={data_len})")

        return best_cid, shebangs[best_cid] + best_enc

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
                    cid, sfx_bytes = encode_best(data)
                    out_q.put((kind, meta, cid, sfx_bytes, len(data)))
                in_q.task_done()
        except BaseException as exc:
            worker_error.append(exc)
            stop_event.set()
        finally:
            out_q.put(SENTINEL)

    def reader_fn():
        count = 0
        try:
            source = iter_tar_bz2(args.input) if mode == "tar-bz2" else iter_wiki_xml_bz2(args.input)
            for item in source:
                if stop_event.is_set():
                    break
                kind = item[0]
                if kind in ("file", "wiki"):
                    if args.limit is not None and count >= args.limit:
                        break
                    count += 1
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

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    now_ts = int(time.time())

    try:
        with tarfile.open(out_path, mode="w|") as out_tar:
            # 1. Embed the shared codec bank at the start of the tar archive
            for c in bank:
                ti = tarfile.TarInfo(name=f"codecs/{c['id']}.ecdc")
                ti.size = len(c["raw_ecdc"])
                ti.mode = 0o644
                ti.mtime = now_ts
                out_tar.addfile(ti, io.BytesIO(c["raw_ecdc"]))

            # 2. Launch streaming reader + parallel worker pool
            reader_t = threading.Thread(target=reader_fn, daemon=True)
            workers = [threading.Thread(target=worker_fn, daemon=True) for _ in range(args.workers)]
            reader_t.start()
            for w in workers:
                w.start()

            finished_workers = 0
            while finished_workers < args.workers:
                res = out_q.get()
                if res is SENTINEL:
                    finished_workers += 1
                    continue
                kind, meta, cid, sfx_bytes, raw_len = res
                if kind == "other":
                    # Preserve non-regular entries (dirs, symlinks) from .tar.bz2
                    out_tar.addfile(meta)
                    continue

                if kind == "wiki":
                    page_id, title = meta
                    ti = tarfile.TarInfo(name=sanitize_article_path(page_id, title))
                    ti.size = len(sfx_bytes)
                    ti.mode = 0o755
                    ti.mtime = now_ts
                else:
                    src_ti: tarfile.TarInfo = meta
                    name = src_ti.name if src_ti.name.endswith(".sfx") else src_ti.name + ".sfx"
                    ti = tarfile.TarInfo(name=name)
                    ti.size = len(sfx_bytes)
                    ti.mode = (src_ti.mode | 0o111) & 0o777
                    ti.mtime = src_ti.mtime

                out_tar.addfile(ti, io.BytesIO(sfx_bytes))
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
            for w in workers:
                w.join()

            if worker_error:
                raise worker_error[0]

            # 3. Write summary manifest.json at the end of the tar archive
            elapsed = max(1e-6, time.perf_counter() - t_start)
            manifest = {
                "source": args.input,
                "input_mode": mode,
                "files_written": files_written,
                "total_raw_bytes": total_raw,
                "total_sfx_bytes": total_sfx,
                "payload_ratio": round(total_raw / max(1, total_sfx), 4),
                "codec_bank_bytes": sum(len(c["raw_ecdc"]) for c in bank),
                "elapsed_seconds": round(elapsed, 2),
                "throughput_mb_s": round((total_raw / (1024 * 1024)) / elapsed, 2),
                "verified": args.verify,
                "codec_wins": dict(win_counts),
            }
            m_bytes = (json.dumps(manifest, indent=2) + "\n").encode("utf-8")
            ti = tarfile.TarInfo(name="manifest.json")
            ti.size = len(m_bytes)
            ti.mode = 0o644
            ti.mtime = now_ts
            out_tar.addfile(ti, io.BytesIO(m_bytes))

        out_tar_bytes = os.path.getsize(out_path)
        manifest["output_tar_bytes"] = out_tar_bytes
        manifest["overall_tar_ratio"] = round(total_raw / max(1, out_tar_bytes), 4)
        print(json.dumps(manifest, indent=2))
    finally:
        for c in bank:
            ffi.free_codec(c["handle"])


if __name__ == "__main__":
    main()
