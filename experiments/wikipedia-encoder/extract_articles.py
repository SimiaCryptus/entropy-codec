#!/usr/bin/env python3
"""Stream-extract stratified train and held-out test Wikipedia articles from a
multistream `.xml.bz2` (or `.xml.bz2.part`), `.zip` (e.g. `enwik9.zip`), or
plain `.xml` MediaWiki dump (supports both XML export-0.3 and export-0.10+).

Outputs into `experiments/wikipedia-encoder/.cache/`:
  - `train_all.txt`            (combined training wikitext)
  - `train_redirects.txt`      (redirects & micro-stubs < 512 B)
  - `train_tables.txt`         (infobox/table-heavy articles)
  - `train_prose_large.txt`    (large prose articles >= 8 KiB)
  - `test_articles.jsonl`      (strictly held-out stratified test articles)
  - `dataset_stats.json`       (counts, byte totals, bucket breakdown)
"""

import argparse
import bz2
import html
import json
import os
import re
import sys
import zipfile
from collections import Counter

DEFAULT_DUMP = "/home/andrew/code/enwiki-latest-pages-articles-multistream.xml.bz2.part"

BUCKETS = [
    ("tiny_<256B", 0, 256),
    ("small_256B_1K", 256, 1024),
    ("med_1K_4K", 1024, 4096),
    ("std_4K_16K", 4096, 16384),
    ("large_16K_64K", 16384, 65536),
    ("xl_>64K", 65536, 1 << 30),
]

PAGE_RE = re.compile(r"<page>(.*?)</page>", re.DOTALL)
TITLE_RE = re.compile(r"<title>(.*?)</title>", re.DOTALL)
NS_RE = re.compile(r"<ns>(\d+)</ns>")
ID_RE = re.compile(r"<id>(\d+)</id>")
TEXT_RE = re.compile(r"<text[^>]*>(.*?)</text>", re.DOTALL)

# MediaWiki XML export-0.3 (e.g. enwik9) omits <ns>; filter non-main namespaces by title prefix.
NON_MAIN_NS_PREFIXES = (
    "Talk:",
    "User:",
    "User talk:",
    "Wikipedia:",
    "Wikipedia talk:",
    "Image:",
    "Image talk:",
    "File:",
    "File talk:",
    "MediaWiki:",
    "MediaWiki talk:",
    "Template:",
    "Template talk:",
    "Help:",
    "Help talk:",
    "Category:",
    "Category talk:",
    "Portal:",
    "Portal talk:",
    "Special:",
    "Media:",
)


def bucket_for(nbytes: int) -> str:
    for name, lo, hi in BUCKETS:
        if lo <= nbytes < hi:
            return name
    return BUCKETS[-1][0]


def classify_article(text: str) -> str:
    n = len(text.encode("utf-8"))
    stripped = text.lstrip()
    if stripped.startswith("#REDIRECT") or stripped.startswith("#redirect"):
        return "redirect"
    table_markers = text.count("{|") + text.count("\n|-") + text.count("{{Infobox") + text.count("{{infobox")
    if table_markers >= 4:
        return "table_infobox"
    non_ascii = sum(1 for ch in text[:4096] if ord(ch) > 127)
    if len(text) > 0 and non_ascii / min(len(text), 4096) > 0.08:
        return "multilingual"
    if n < 512:
        return "stub"
    if n >= 8192:
        return "large_prose"
    return "prose"


def _iter_xml_chunks_bz2(dump_path: str, chunk_size: int = 256 * 1024):
    decompressor = bz2.BZ2Decompressor()
    with open(dump_path, "rb") as f:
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


def _iter_xml_chunks_zip(dump_path: str, chunk_size: int = 512 * 1024):
    with zipfile.ZipFile(dump_path, "r") as zf:
        members = [i for i in zf.infolist() if not i.is_dir()]
        if not members:
            return
        with zf.open(members[0], "r") as f:
            while True:
                chunk = f.read(chunk_size)
                if not chunk:
                    break
                yield chunk


def _iter_xml_chunks_plain(dump_path: str, chunk_size: int = 512 * 1024):
    with open(dump_path, "rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            yield chunk


def iter_articles(dump_path: str, all_namespaces: bool = False):
    """Stream-parse MediaWiki XML (.xml.bz2, .zip like enwik9.zip, or plain .xml)
    and yield (page_id, title, text)."""
    if zipfile.is_zipfile(dump_path):
        chunk_iter = _iter_xml_chunks_zip(dump_path)
    else:
        with open(dump_path, "rb") as f:
            magic = f.read(4)
        if magic.startswith(b"BZh"):
            chunk_iter = _iter_xml_chunks_bz2(dump_path)
        else:
            chunk_iter = _iter_xml_chunks_plain(dump_path)

    buf = ""
    for out in chunk_iter:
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
                if ns_m is not None:
                    if ns_m.group(1) != "0":
                        continue
                elif title.startswith(NON_MAIN_NS_PREFIXES):
                    continue
            text = html.unescape(tx_m.group(1))
            if not text:
                continue
            yield int(id_m.group(1)), title, text
        if last_end > 0:
            buf = buf[last_end:]
        elif len(buf) > 16 * 1024 * 1024:
            idx = buf.rfind("<page>")
            buf = buf[idx:] if idx >= 0 else ""


def main():
    ap = argparse.ArgumentParser(description="Extract stratified Wikipedia train/test articles.")
    ap.add_argument("--dump", default=DEFAULT_DUMP, help="Path to Wikipedia .xml.bz2(.part), .zip (enwik9.zip), or .xml dump")
    ap.add_argument("--out-dir", default="experiments/wikipedia-encoder/.cache", help="Output cache dir")
    ap.add_argument("--train-target-mb", type=float, default=8.0, help="Target total training corpus MB")
    ap.add_argument("--test-per-bucket", type=int, default=60, help="Target held-out test articles per size bucket")
    ap.add_argument("--max-articles-scan", type=int, default=25000, help="Max articles to scan from dump")
    ap.add_argument("--all-namespaces", action="store_true", help="Include non-main namespaces (Talk:, Template:, etc.)")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    train_target_bytes = int(args.train_target_mb * 1024 * 1024)

    train_all = []
    train_all_bytes = 0
    train_redirects = []
    train_redirects_bytes = 0
    train_tables = []
    train_tables_bytes = 0
    train_prose_large = []
    train_prose_large_bytes = 0

    test_articles = []
    test_bucket_counts = Counter()
    scanned = 0

    print(f"Streaming articles from {args.dump} ...", flush=True)
    for page_id, title, text in iter_articles(args.dump, all_namespaces=args.all_namespaces):
        scanned += 1
        raw_bytes = text.encode("utf-8")
        nbytes = len(raw_bytes)
        bname = bucket_for(nbytes)
        cat = classify_article(text)

        # Strictly separate train vs test: every 5th article is eligible for held-out test
        if scanned % 5 == 0 and test_bucket_counts[bname] < args.test_per_bucket:
            test_articles.append(
                {
                    "page_id": page_id,
                    "title": title,
                    "bucket": bname,
                    "category": cat,
                    "raw_bytes": nbytes,
                    "text": text,
                }
            )
            test_bucket_counts[bname] += 1
        else:
            if train_all_bytes < train_target_bytes:
                train_all.append(raw_bytes)
                train_all_bytes += nbytes
            if nbytes < 512 and train_redirects_bytes < 1_500_000:
                train_redirects.append(raw_bytes)
                train_redirects_bytes += nbytes
            if cat == "table_infobox" and train_tables_bytes < 3_000_000:
                train_tables.append(raw_bytes)
                train_tables_bytes += nbytes
            if nbytes >= 8192 and cat in ("large_prose", "prose") and train_prose_large_bytes < 3_000_000:
                train_prose_large.append(raw_bytes)
                train_prose_large_bytes += nbytes

        all_test_full = all(test_bucket_counts[b[0]] >= args.test_per_bucket for b in BUCKETS)
        if (
            all_test_full
            and train_all_bytes >= train_target_bytes
            and train_redirects_bytes >= 500_000
            and train_tables_bytes >= 1_500_000
            and train_prose_large_bytes >= 1_500_000
        ):
            break
        if scanned >= args.max_articles_scan:
            break

    def write_joined(filename, chunks):
        path = os.path.join(args.out_dir, filename)
        with open(path, "wb") as f:
            for c in chunks:
                f.write(c)
                f.write(b"\n")
        return os.path.getsize(path)

    s_all = write_joined("train_all.txt", train_all)
    s_red = write_joined("train_redirects.txt", train_redirects)
    s_tab = write_joined("train_tables.txt", train_tables)
    s_big = write_joined("train_prose_large.txt", train_prose_large)

    test_path = os.path.join(args.out_dir, "test_articles.jsonl")
    with open(test_path, "w", encoding="utf-8") as f:
        for art in test_articles:
            f.write(json.dumps(art, ensure_ascii=False) + "\n")

    stats = {
        "dump_path": args.dump,
        "articles_scanned": scanned,
        "train_all_articles": len(train_all),
        "train_all_bytes": s_all,
        "train_redirects_articles": len(train_redirects),
        "train_redirects_bytes": s_red,
        "train_tables_articles": len(train_tables),
        "train_tables_bytes": s_tab,
        "train_prose_large_articles": len(train_prose_large),
        "train_prose_large_bytes": s_big,
        "test_articles": len(test_articles),
        "test_total_bytes": sum(a["raw_bytes"] for a in test_articles),
        "test_buckets": dict(test_bucket_counts),
        "test_categories": dict(Counter(a["category"] for a in test_articles)),
    }
    stats_path = os.path.join(args.out_dir, "dataset_stats.json")
    with open(stats_path, "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)

    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
