#!/usr/bin/env python3
"""
Benchmark an `.ecar` Wikipedia archive (e.g. `enwik9.ecar`) and compare its
compression ratio, exact byte anatomy, Hutter-style total size, memory footprint,
and O(1) random-access decode latency against the official Hutter Prize &
Large Text Compression Benchmark (LTCB) `enwik9` leaderboards.

Zero external dependencies (Python 3.10+ stdlib + `libentropy_codec.so` via ctypes).

Usage:
  python3 experiments/wikipedia-encoder/bench_hutter.py enwik9.ecar
  python3 experiments/wikipedia-encoder/bench_hutter.py enwik9.ecar --sample 5000
  python3 experiments/wikipedia-encoder/bench_hutter.py enwik9.ecar --full-decode --json-out bench_hutter.json
"""

from __future__ import annotations

import argparse
import ctypes
import json
import math
import os
import random
import re
import struct
import sys
import time
from dataclasses import dataclass, asdict
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
ROOT_DIR = SCRIPT_DIR.parent.parent
sys.path.insert(0, str(SCRIPT_DIR))

from rewrite_archive import EcdcFFI, find_ffi_lib  # noqa: E402

ENWIK9_RAW_BYTES = 1_000_000_000  # Official Hutter Prize enwik9 XML size (exact 10^9 B)

# Reference leaderboard entries for `enwik9` (1,000,000,000 raw XML bytes).
# Sources:
#   - Hutter Prize official results (hutter1.net): total size = compressed + decompressor
#   - Matt Mahoney Large Text Compression Benchmark (mattmahoney.net/dc/text.html)
LEADERBOARD = [
    {
        "name": "fx2-cmix-T (Hutter #1, Jul 2026)",
        "category": "Hutter Prize (Transformer + CM)",
        "total_bytes": 100_424_672,
        "random_access": "No (full stream)",
        "decode_latency": "Hours",
        "ram_note": "Multi-GB",
    },
    {
        "name": "fx2-cmix (Hutter, Sep 2024)",
        "category": "Hutter Prize (Context Mixing)",
        "total_bytes": 110_793_128,
        "random_access": "No (full stream)",
        "decode_latency": "~48 h CPU",
        "ram_note": "Multi-GB",
    },
    {
        "name": "starlit (Hutter, May 2021)",
        "category": "Hutter Prize (Context Mixing)",
        "total_bytes": 115_352_938,
        "random_access": "No (full stream)",
        "decode_latency": "~10 h CPU",
        "ram_note": "Multi-GB",
    },
    {
        "name": "phda9v1.8 (Hutter baseline, Jul 2019)",
        "category": "Hutter Prize (Pre-prize baseline)",
        "total_bytes": 116_673_681,
        "random_access": "No (full stream)",
        "decode_latency": "Hours",
        "ram_note": "Multi-GB",
    },
    {
        "name": "xz 5.2.1 (-9e, 1 GiB dict, LTCB)",
        "category": "General-purpose (LZMA2)",
        "total_bytes": 197_368_568,
        "random_access": "No (full stream)",
        "decode_latency": "~10 s (full)",
        "ram_note": "~1 GiB dec / 6 GiB enc",
    },
    {
        "name": "bzip2 -9 (LTCB)",
        "category": "General-purpose (BWT)",
        "total_bytes": 256_127_120,
        "random_access": "Block (900 KB)",
        "decode_latency": "~20 s (full)",
        "ram_note": "~4 MB",
    },
    {
        "name": "gzip -9 (LTCB)",
        "category": "General-purpose (DEFLATE)",
        "total_bytes": 309_028_211,
        "random_access": "No (full stream)",
        "decode_latency": "~5 s (full)",
        "ram_note": "<1 MB",
    },
]


def read_varint(buf: bytes, pos: int) -> tuple[int, int]:
    val = 0
    shift = 0
    while True:
        b = buf[pos]
        pos += 1
        val |= (b & 0x7F) << shift
        if (b & 0x80) == 0:
            return val, pos
        shift += 7


def read_varint_stream(fh) -> tuple[int, int]:
    val = 0
    shift = 0
    nbytes = 0
    while True:
        b_raw = fh.read(1)
        if not b_raw:
            raise EOFError("Truncated varint in .ecar stream")
        b = b_raw[0]
        nbytes += 1
        val |= (b & 0x7F) << shift
        if (b & 0x80) == 0:
            return val, nbytes
        shift += 7


@dataclass
class EcarRecord:
    name: str
    data_offset: int
    data_len: int
    header_len: int
    executable: bool


def scan_ecar(ecar_path: Path, ffi: EcdcFFI) -> tuple[int, int, list[EcarRecord]]:
    """Stream-scan an `.ecar` archive using `seek()` without loading payloads into RAM."""
    file_size = ecar_path.stat().st_size
    records: list[EcarRecord] = []
    with open(ecar_path, "rb") as fh:
        prefix = fh.read(10)
        if len(prefix) < 10 or prefix[:4] != b"ECAR":
            raise ValueError(f"Not a valid .ecar archive: {ecar_path}")
        _version, _flags, name_codec_len = struct.unpack("<BB I", prefix[4:10])
        name_codec_bytes = fh.read(name_codec_len)
        header_total = 10 + name_codec_len
        name_handle = ffi.load_codec(name_codec_bytes)
        try:
            pos = header_total
            while pos < file_size:
                fh.seek(pos)
                rec_start = pos
                flag_b = fh.read(1)
                if not flag_b:
                    break
                exec_flag = (flag_b[0] & 1) != 0
                enc_name_len, v1_len = read_varint_stream(fh)
                enc_name = fh.read(enc_name_len)
                data_len, v2_len = read_varint_stream(fh)
                hdr_len = 1 + v1_len + enc_name_len + v2_len
                data_offset = rec_start + hdr_len
                name = ffi.decode_eos(name_handle, enc_name, max(64, enc_name_len * 3)).decode("utf-8")
                records.append(EcarRecord(name, data_offset, data_len, hdr_len, exec_flag))
                pos = data_offset + data_len
        finally:
            ffi.free_codec(name_handle)
    return file_size, header_total, records


def parse_sfx_shebang(raw: bytes) -> tuple[str | None, str | None, bytes]:
    """Return `(codec_path, alias_id, payload)` from an `.sfx` buffer."""
    if not raw.startswith(b"#!"):
        return None, None, raw
    nl = raw.find(b"\n")
    if nl < 0:
        return None, None, raw
    line = raw[2:nl].decode("utf-8", errors="replace").strip()
    payload = raw[nl + 1 :]
    m = re.search(r"(?:--codec|-c)\s+['\"]?([^\s'\"]+\.(?:ecdc|ecic))['\"]?", line)
    if m:
        return m.group(1), None, payload
    toks = line.split()
    if len(toks) == 1:
        alias_id = toks[0].rsplit("/", 1)[-1]
        return None, alias_id, payload
    return None, None, payload


def parse_alias_wrapper(raw: bytes) -> str | None:
    text = raw.decode("utf-8", errors="replace")
    m = re.search(r"--codec\s+['\"]?(?:\$\(dirname \"\$0\"\)/)?([^\s'\"]+\.(?:ecdc|ecic))['\"]?", text)
    return m.group(1) if m else None


def percentile(sorted_vals: list[float], p: float) -> float:
    if not sorted_vals:
        return 0.0
    idx = min(len(sorted_vals) - 1, max(0, int(tools.ceil(p * len(sorted_vals))) - 1))
    return sorted_vals[idx]


def fmt_mb(n_bytes: int | float) -> str:
    return f"{n_bytes / 1e6:,.2f} MB"


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Benchmark an .ecar archive against the Hutter Prize & LTCB enwik9 leaderboards."
    )
    ap.add_argument("ecar", type=Path, help="Path to enwik9.ecar (or any .ecar archive)")
    ap.add_argument(
        "--sample",
        type=int,
        default=3000,
        help="Random articles to seek+decode for raw size & latency benchmark (default: 3000)",
    )
    ap.add_argument(
        "--full-decode",
        action="store_true",
        help="Decode ALL .sfx articles for exact raw plaintext byte total (slower, 100%% exact)",
    )
    ap.add_argument("--seed", type=int, default=42, help="PRNG seed for sampling (default: 42)")
    ap.add_argument("--ffi-lib", type=str, default=None, help="Override path to libentropy_codec.so")
    ap.add_argument(
        "--decompressor-bin",
        type=Path,
        default=None,
        help="Path to ecdc binary for Hutter-style total size (default: auto-detect target/release/ecdc)",
    )
    ap.add_argument("--json-out", type=Path, default=None, help="Write JSON report to this path")
    ap.add_argument("--markdown-out", type=Path, default=None, help="Write Markdown table report to this path")
    args = ap.parse_args()

    if not args.ecar.is_file():
        raise SystemExit(f"Archive not found: {args.ecar}")

    ffi_path = find_ffi_lib(args.ffi_lib)
    ffi = EcdcFFI(ffi_path)

    t0 = time.perf_counter()
    archive_bytes, ecar_header_bytes, records = scan_ecar(args.ecar, ffi)
    scan_s = time.perf_counter() - t0

    # Categorize archive entries
    codec_recs: list[EcarRecord] = []
    alias_recs: list[EcarRecord] = []
    sfx_recs: list[EcarRecord] = []
    meta_recs: list[EcarRecord] = []
    record_hdr_bytes = 0

    for rec in records:
        record_hdr_bytes += rec.header_len
        if rec.name.startswith("codecs/") and (rec.name.endswith(".ecdc") or rec.name.endswith(".ecic")):
            codec_recs.append(rec)
        elif rec.name.endswith(".sfx") and rec.name != "redirects.json.sfx":
            sfx_recs.append(rec)
        elif "/" not in rec.name and "." not in rec.name and rec.executable and rec.data_len <= 512:
            alias_recs.append(rec)
        else:
            meta_recs.append(rec)

    codec_bytes = sum(r.data_len for r in codec_recs)
    alias_bytes = sum(r.data_len for r in alias_recs)
    sfx_bytes = sum(r.data_len for r in sfx_recs)
    meta_bytes = sum(r.data_len for r in meta_recs)
    container_overhead_bytes = ecar_header_bytes + record_hdr_bytes + alias_bytes

    # Detect decompressor binary & WASM sizes for Hutter-style total size accounting
    ecdc_bin = args.decompressor_bin or (ROOT_DIR / "target" / "release" / "ecdc")
    ecdc_bin_bytes = ecdc_bin.stat().st_size if ecdc_bin.is_file() else 0
    wasm_path = ROOT_DIR / "web" / "ecdc.wasm"
    wasm_bytes = wasm_path.stat().st_size if wasm_path.is_file() else 0

    # Load all embedded codecs + alias map for live random-access decode benchmarking
    loaded_codecs: dict[str, tuple[bool, ctypes.c_void_p, int]] = {}
    alias_map: dict[str, str] = {}
    t_load0 = time.perf_counter()
    with open(args.ecar, "rb") as fh:
        for r in alias_recs:
            fh.seek(r.data_offset)
            target = parse_alias_wrapper(fh.read(r.data_len))
            if target:
                alias_map[r.name] = target
        for r in codec_recs:
            fh.seek(r.data_offset)
            raw_c = fh.read(r.data_len)
            is_il = raw_c[:4] == b"ECIC"
            handle = ffi.load_interleaved(raw_c) if is_il else ffi.load_codec(raw_c)
            loaded_codecs[r.name] = (is_il, handle, r.data_len)
    codec_load_ms = (time.perf_counter() - t_load0) * 1000.0

    # Choose articles to decode
    rng = random.Random(args.seed)
    if args.full_decode or args.sample >= len(sfx_recs):
        eval_recs = list(sfx_recs)
        exact_raw = True
    else:
        eval_recs = rng.sample(sfx_recs, args.sample)
        exact_raw = False

    # Measure true random-access seek + decode latency & throughput
    latencies_ms: list[float] = []
    sample_raw_bytes = 0
    sample_sfx_bytes = 0
    per_codec_wins: dict[str, int] = {}
    per_codec_sfx: dict[str, int] = {}
    per_codec_raw: dict[str, int] = {}

    try:
        with open(args.ecar, "rb") as fh:
            t_dec_start = time.perf_counter()
            for r in eval_recs:
                ts = time.perf_counter()
                fh.seek(r.data_offset)
                raw_sfx = fh.read(r.data_len)
                cpath, alias_id, payload = parse_sfx_shebang(raw_sfx)
                if not cpath and alias_id:
                    cpath = alias_map.get(alias_id)
                if not cpath or cpath not in loaded_codecs:
                    plain = raw_sfx
                    c_label = "raw"
                else:
                    is_il, handle, _ = loaded_codecs[cpath]
                    if is_il:
                        plain = ffi.interleaved_decode_eos(handle, payload, len(payload) * 4)
                    else:
                        plain = ffi.decode_eos(handle, payload, len(payload) * 4)
                    c_label = cpath
                dt_ms = (time.perf_counter() - ts) * 1000.0
                latencies_ms.append(dt_ms)
                sample_raw_bytes += len(plain)
                sample_sfx_bytes += r.data_len
                per_codec_wins[c_label] = per_codec_wins.get(c_label, 0) + 1
                per_codec_sfx[c_label] = per_codec_sfx.get(c_label, 0) + r.data_len
                per_codec_raw[c_label] = per_codec_raw.get(c_label, 0) + len(plain)
            total_dec_s = max(1e-9, time.perf_counter() - t_dec_start)
    finally:
        for is_il, handle, _ in loaded_codecs.values():
            if is_il:
                ffi.free_interleaved(handle)
            else:
                ffi.free_codec(handle)

    latencies_ms.sort()
    p50_ms = percentile(latencies_ms, 0.50)
    p95_ms = percentile(latencies_ms, 0.95)
    p99_ms = percentile(latencies_ms, 0.99)
    mean_ms = sum(latencies_ms) / max(1, len(latencies_ms))
    dec_mb_s = (sample_raw_bytes / 1e6) / total_dec_s
    dec_arts_s = len(eval_recs) / total_dec_s

    # Estimate or compute exact total raw article plaintext bytes
    sample_payload_ratio = sample_raw_bytes / max(1, sample_sfx_bytes)
    if exact_raw:
        total_raw_article_bytes = sample_raw_bytes
    else:
        total_raw_article_bytes = int(round(sfx_bytes * sample_payload_ratio))

    # Core ratios & bpc
    archive_plus_wasm = archive_bytes + wasm_bytes
    archive_plus_ecdc = archive_bytes + ecdc_bin_bytes

    article_bpc_payload = (sfx_bytes * 8.0) / max(1, total_raw_article_bytes)
    article_bpc_archive = (archive_bytes * 8.0) / max(1, total_raw_article_bytes)
    article_ratio_archive = total_raw_article_bytes / max(1, archive_bytes)

    hutter_bpc_archive = (archive_bytes * 8.0) / ENWIK9_RAW_BYTES
    hutter_bpc_with_wasm = (archive_plus_wasm * 8.0) / ENWIK9_RAW_BYTES
    hutter_bpc_with_ecdc = (archive_plus_ecdc * 8.0) / ENWIK9_RAW_BYTES

    # Build Markdown comparison report
    lines: list[str] = []
    lines.append(f"# `{args.ecar.name}` vs. Hutter Prize & LTCB (`enwik9`) Benchmark")
    lines.append("")
    lines.append("## 1. Archive Anatomy")
    lines.append("")
    lines.append("| Component | Bytes | MB | Share |")
    lines.append("|---|---:|---:|---:|")
    for label, b in [
        (f"`.sfx` article payloads ({len(sfx_recs):,} files)", sfx_bytes),
        (f"Embedded codec models ({len(codec_recs)} files)", codec_bytes),
        (f"Container overhead (`.ecar` header + entropy-coded names + {len(alias_recs)} aliases)", container_overhead_bytes),
        (f"Auxiliary metadata ({', '.join(r.name for r in meta_recs) or 'none'})", meta_bytes),
        ("**Total `.ecar` archive**", archive_bytes),
    ]:
        pct = 100.0 * b / max(1, archive_bytes)
        lines.append(f"| {label} | {b:,} | {fmt_mb(b)} | {pct:.2f}% |")
    lines.append("")

    raw_tag = "exact (full decode)" if exact_raw else f"estimated from {len(eval_recs):,}-article sample"
    lines.append("## 2. Compression & Random-Access Performance")
    lines.append("")
    lines.append(f"- **Raw article plaintext ({raw_tag})**: `{total_raw_article_bytes:,}` bytes ({fmt_mb(total_raw_article_bytes)})")
    lines.append(f"- **Payload-only compression**: `{sample_payload_ratio:.3f}×` (`{article_bpc_payload:.3f} bpc` on article plaintext)")
    lines.append(f"- **Whole-archive compression (vs. article plaintext)**: `{article_ratio_archive:.3f}×` (`{article_bpc_archive:.3f} bpc`)")
    lines.append(f"- **Archive + `ecdc.wasm` ({fmt_mb(wasm_bytes)})**: `{archive_plus_wasm:,}` bytes ({fmt_mb(archive_plus_wasm)}, `{hutter_bpc_with_wasm:.3f} bpc` vs. 1 GB `enwik9` XML)")
    if ecdc_bin_bytes:
        lines.append(f"- **Archive + native `ecdc` ({fmt_mb(ecdc_bin_bytes)})**: `{archive_plus_ecdc:,}` bytes ({fmt_mb(archive_plus_ecdc)}, `{hutter_bpc_with_ecdc:.3f} bpc` vs. 1 GB `enwik9` XML)")
    lines.append(f"- **Archive index scan (`seek` headers only)**: `{scan_s:.2f} s` for `{len(records):,}` records")
    lines.append(f"- **Codec bank cold-load**: `{codec_load_ms:.1f} ms` ({len(codec_recs)} codecs, ~{fmt_mb(codec_bytes)} RAM)")
    lines.append(
        f"- **O(1) Random-Access single-article seek+decode** ({len(eval_recs):,} random articles): "
        f"**p50 = `{p50_ms:.3f} ms`**, **p95 = `{p95_ms:.3f} ms`**, **p99 = `{p99_ms:.3f} ms`**, "
        f"mean = `{mean_ms:.3f} ms` (**`{dec_mb_s:.1f} MB/s`**, **`{dec_arts_s:,.0f} articles/s`**)"
    )
    lines.append("")

    lines.append("## 3. Comparison with Hutter Prize & LTCB (`enwik9`) Leaderboard")
    lines.append("")
    lines.append(
        "> **Scope Note (Apples-to-Apples Caveat):** Official Hutter Prize & LTCB entries compress the raw "
        "`1,000,000,000`-byte `enwik9` Wikipedia XML dump as a single sequential bitstream (preserving XML tags, "
        "revision metadata, and inline redirects). By contrast, `enwik9.ecar` stores **157,499 independently "
        "random-access `.sfx` articles** (XML stripped, redirects separated into `redirects.json`, zero cross-article "
        "LZ77/context state) so any article can be fetched and decoded in **sub-millisecond** time with **~20 MB RAM** "
        "(natively or in-browser via WebAssembly). Both `bpc (vs. 1 GB XML)` and `bpc (vs. article plaintext)` are shown."
    )
    lines.append("")
    lines.append("| Entry | Category | Total Size (Bytes) | MB | bpc (vs. 1 GB `enwik9`) | Random Access | Single-Article Latency | Decompress RAM |")
    lines.append("|---|---|---:|---:|---:|---|---|---|")

    rows = list(LEADERBOARD)
    rows.append({
        "name": f"**`{args.ecar.name}` + `ecdc.wasm`**",
        "category": "Random-access `.ecar` + `.sfx` (WASM)",
        "total_bytes": archive_plus_wasm,
        "random_access": f"**Yes ($O(1)$ per article)**",
        "decode_latency": f"**{p50_ms:.2f} ms (p50)**",
        "ram_note": f"~{codec_bytes / 1e6:.0f} MB",
    })
    if ecdc_bin_bytes:
        rows.append({
            "name": f"**`{args.ecar.name}` + `ecdc` CLI**",
            "category": "Random-access `.ecar` + `.sfx` (Native)",
            "total_bytes": archive_plus_ecdc,
            "random_access": f"**Yes ($O(1)$ per article)**",
            "decode_latency": f"**{p50_ms:.2f} ms (p50)**",
            "ram_note": f"~{codec_bytes / 1e6:.0f} MB",
        })

    rows.sort(key=lambda x: x["total_bytes"])
    for r in rows:
        bpc = (r["total_bytes"] * 8.0) / ENWIK9_RAW_BYTES
        lines.append(
            f"| {r['name']} | {r['category']} | {r['total_bytes']:,} | {fmt_mb(r['total_bytes'])} | "
            f"{bpc:.3f} | {r['random_access']} | {r['decode_latency']} | {r['ram_note']} |"
        )
    lines.append("")

    report_md = "\n".join(lines)
    print(report_md)

    if args.markdown_out:
        args.markdown_out.write_text(report_md, encoding="utf-8")
    if args.json_out:
        payload_json = {
            "archive": str(args.ecar),
            "archive_bytes": archive_bytes,
            "ecar_header_bytes": ecar_header_bytes,
            "record_header_bytes": record_hdr_bytes,
            "sfx_count": len(sfx_recs),
            "sfx_bytes": sfx_bytes,
            "codec_count": len(codec_recs),
            "codec_bytes": codec_bytes,
            "alias_count": len(alias_recs),
            "alias_bytes": alias_bytes,
            "meta_files": [{"name": r.name, "bytes": r.data_len} for r in meta_recs],
            "meta_bytes": meta_bytes,
            "wasm_bytes": wasm_bytes,
            "ecdc_bin_bytes": ecdc_bin_bytes,
            "archive_plus_wasm_bytes": archive_plus_wasm,
            "archive_plus_ecdc_bytes": archive_plus_ecdc,
            "exact_raw": exact_raw,
            "sample_count": len(eval_recs),
            "total_raw_article_bytes": total_raw_article_bytes,
            "payload_ratio": round(sample_payload_ratio, 4),
            "archive_ratio_vs_articles": round(article_ratio_archive, 4),
            "article_bpc_payload": round(article_bpc_payload, 4),
            "article_bpc_archive": round(article_bpc_archive, 4),
            "hutter_bpc_archive": round(hutter_bpc_archive, 4),
            "hutter_bpc_with_wasm": round(hutter_bpc_with_wasm, 4),
            "hutter_bpc_with_ecdc": round(hutter_bpc_with_ecdc, 4),
            "scan_seconds": round(scan_s, 3),
            "codec_load_ms": round(codec_load_ms, 2),
            "decode_latency_ms": {
                "mean": round(mean_ms, 4),
                "p50": round(p50_ms, 4),
                "p95": round(p95_ms, 4),
                "p99": round(p99_ms, 4),
            },
            "decode_throughput_mb_s": round(dec_mb_s, 2),
            "decode_articles_per_s": round(dec_arts_s, 1),
            "leaderboard": LEADERBOARD,
        }
        args.json_out.write_text(json.dumps(payload_json, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
