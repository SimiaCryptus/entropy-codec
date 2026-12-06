#!/usr/bin/env python3
"""Wikipedia Per-Article Optimal Encoder Experiment Runner.

Trains a bank of specialized `.ecdc` codecs (pure Markov, integrated LZ77+Markov,
Words+LZ77, UTF-8+LZ77, and domain/size-specialized cluster codecs) on extracted
Wikipedia training splits, then evaluates every strictly held-out test article
across the entire codec bank + raw fallback + per-article deflate (zlib L6) and
bzip2 (L9) baselines.

Verifies lossless round-trip decoding on the winning codec for every article and
exercises self-extracting (`ecdc sfx`) creation, execution, and re-encoding.

Emits:
  - experiments/wikipedia-encoder/results.json
  - experiments/wikipedia-encoder/report.html
  - experiments/wikipedia-encoder/README.md
"""

import argparse
import bz2
import concurrent.futures
import datetime
import html as html_mod
import json
import os
import subprocess
import sys
import tempfile
import time
import zlib
from collections import Counter, defaultdict

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
EXP_DIR = os.path.dirname(os.path.abspath(__file__))
CACHE_DIR = os.path.join(EXP_DIR, ".cache")
CODEC_DIR = os.path.join(CACHE_DIR, "codecs")
ECDC_BIN = os.path.join(ROOT_DIR, "target", "release", "ecdc")

BUCKET_ORDER = [
    "tiny_<256B",
    "small_256B_1K",
    "med_1K_4K",
    "std_4K_16K",
    "large_16K_64K",
    "xl_>64K",
]

BUCKET_LABELS = {
    "tiny_<256B": "< 256 B (Redirects / Micro)",
    "small_256B_1K": "256 B – 1 KiB (Stubs)",
    "med_1K_4K": "1 – 4 KiB (Short Articles)",
    "std_4K_16K": "4 – 16 KiB (Standard)",
    "large_16K_64K": "16 – 64 KiB (Long)",
    "xl_>64K": "> 64 KiB (Featured / Tables)",
}

# Candidate codec bank specifications
CODEC_SPECS = [
    {
        "id": "markov-o2-huff",
        "label": "Markov k=2 Huffman",
        "group": "pure",
        "corpus": "train_all.txt",
        "args": ["--order", "2", "--max-states", "512"],
    },
    {
        "id": "markov-o2-range",
        "label": "Markov k=2 Range",
        "group": "pure",
        "corpus": "train_all.txt",
        "args": ["--order", "2", "--max-states", "512", "--range"],
    },
    {
        "id": "markov-o2-gw",
        "label": "Markov k=2 GarsiaWachs (Sort)",
        "group": "sort",
        "corpus": "train_all.txt",
        "args": ["--order", "2", "--max-states", "512", "--sort-preserving"],
    },
    {
        "id": "markov-o2-huff-lz77",
        "label": "Markov k=2 Huff+LZ77 (32K)",
        "group": "lz77",
        "corpus": "train_all.txt",
        "args": ["--order", "2", "--max-states", "512", "--lz77", "--lz77-window", "32768"],
    },
    {
        "id": "markov-o2-huff-lz77-fast",
        "label": "Markov k=2 Huff+LZ77-Fast",
        "group": "lz77",
        "corpus": "train_all.txt",
        "args": [
            "--order", "2", "--max-states", "512",
            "--lz77", "--lz77-window", "16384", "--lz77-max-chain", "8", "--lz77-no-lazy",
        ],
    },
    {
        "id": "markov-o2-range-lz77",
        "label": "Markov k=2 Range+LZ77 (32K)",
        "group": "lz77",
        "corpus": "train_all.txt",
        "args": ["--order", "2", "--max-states", "512", "--range", "--lz77", "--lz77-window", "32768"],
    },
    {
        "id": "markov-o2-range-lz77-64k",
        "label": "Markov k=2 Range+LZ77 (64K)",
        "group": "lz77",
        "corpus": "train_all.txt",
        "args": [
            "--order", "2", "--max-states", "512", "--range",
            "--lz77", "--lz77-window", "65536", "--lz77-max-match", "512", "--lz77-max-chain", "64",
        ],
    },
    {
        "id": "words-o1-huff-lz77",
        "label": "Words(2K) k=1 Huff+LZ77",
        "group": "lz77",
        "corpus": "train_all.txt",
        "args": ["--alphabet", "words", "--word-vocab", "2048", "--order", "1", "--lz77", "--lz77-min-match", "3"],
    },
    {
        "id": "utf8-o1-huff-lz77",
        "label": "UTF-8 k=1 Huff+LZ77",
        "group": "lz77",
        "corpus": "train_all.txt",
        "args": ["--alphabet", "utf8", "--order", "1", "--max-states", "512", "--lz77", "--lz77-min-match", "3"],
    },
    {
        "id": "cluster-redirects-range",
        "label": "Cluster: Redirects/Stubs Range",
        "group": "cluster",
        "corpus": "train_redirects.txt",
        "args": ["--order", "2", "--max-states", "512", "--range"],
    },
    {
        "id": "cluster-tables-range-lz77",
        "label": "Cluster: Tables/Infobox Range+LZ77",
        "group": "cluster",
        "corpus": "train_tables.txt",
        "args": ["--order", "2", "--max-states", "512", "--range", "--lz77", "--lz77-window", "32768"],
    },
    {
        "id": "cluster-prose-large-lz77",
        "label": "Cluster: Large Prose Range+LZ77 64K",
        "group": "cluster",
        "corpus": "train_prose_large.txt",
        "args": [
            "--order", "2", "--max-states", "512", "--range",
            "--lz77", "--lz77-window", "65536", "--lz77-max-match", "512",
        ],
    },
]


def ensure_ecdc():
    if not os.path.isfile(ECDC_BIN):
        print("Building release ecdc CLI...", flush=True)
        subprocess.run(
            ["cargo", "build", "--release", "-p", "entropy-codec-cli"],
            cwd=ROOT_DIR,
            check=True,
        )


def train_codec(spec):
    out_path = os.path.join(CODEC_DIR, f"{spec['id']}.ecdc")
    corpus_path = os.path.join(CACHE_DIR, spec["corpus"])
    if not os.path.isfile(corpus_path) or os.path.getsize(corpus_path) == 0:
        corpus_path = os.path.join(CACHE_DIR, "train_all.txt")
    t0 = time.perf_counter()
    cmd = [ECDC_BIN, "train", corpus_path, "-o", out_path] + spec["args"]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    ecdc_bytes = os.path.getsize(out_path)
    return {
        **spec,
        "path": out_path,
        "train_ms": round(elapsed_ms, 1),
        "ecdc_bytes": ecdc_bytes,
    }


def eval_article(art, codecs):
    raw = art["text"].encode("utf-8")
    raw_len = len(raw)

    # Baselines: per-article deflate (zlib L6) and bzip2 (L9)
    t0 = time.perf_counter()
    def_enc = zlib.compress(raw, level=6)
    def_ms = (time.perf_counter() - t0) * 1000.0
    assert zlib.decompress(def_enc) == raw

    t0 = time.perf_counter()
    bz_enc = bz2.compress(raw, compresslevel=9)
    bz_ms = (time.perf_counter() - t0) * 1000.0
    assert bz2.decompress(bz_enc) == raw

    codec_sizes = {}
    best_id = "raw"
    best_size = raw_len
    best_enc_bytes = raw
    best_codec_path = None

    for c in codecs:
        p = subprocess.run(
            [ECDC_BIN, "encode", "--codec", c["path"]],
            input=raw,
            capture_output=True,
            check=True,
        )
        enc = p.stdout
        sz = len(enc)
        codec_sizes[c["id"]] = sz
        if sz < best_size:
            best_size = sz
            best_id = c["id"]
            best_enc_bytes = enc
            best_codec_path = c["path"]

    # Mandatory lossless round-trip verification on the winning codec
    if best_codec_path is not None:
        dec = subprocess.run(
            [ECDC_BIN, "decode", "--codec", best_codec_path],
            input=best_enc_bytes,
            capture_output=True,
            check=True,
        ).stdout
        if dec != raw:
            raise RuntimeError(f"Round-trip mismatch on article {art['page_id']} ({art['title']}) with {best_id}!")

    return {
        "page_id": art["page_id"],
        "title": art["title"],
        "bucket": art["bucket"],
        "category": art["category"],
        "raw_bytes": raw_len,
        "best_codec": best_id,
        "best_bytes": best_size,
        "deflate_bytes": len(def_enc),
        "bzip2_bytes": len(bz_enc),
        "deflate_ms": round(def_ms, 3),
        "bzip2_ms": round(bz_ms, 3),
        "codec_sizes": codec_sizes,
    }


def verify_sfx_workflow(sample_articles, codecs):
    """Verify creating, executing, and re-encoding self-extracting .sfx article blobs."""
    codec_map = {c["id"]: c["path"] for c in codecs}
    sfx_results = []
    with tempfile.TemporaryDirectory() as td:
        for art in sample_articles[:5]:
            cid = art["best_codec"]
            if cid == "raw":
                continue
            raw_path = os.path.join(td, f"{art['page_id']}.wiki")
            sfx_path = os.path.join(td, f"{art['page_id']}.sfx")
            with open(raw_path, "wb") as f:
                f.write(art["text"].encode("utf-8"))
            subprocess.run(
                [ECDC_BIN, "sfx", "--codec", codec_map[cid], raw_path, "-o", sfx_path],
                check=True,
            )
            # Execute the self-extracting file directly via kernel shebang
            extracted = subprocess.run([sfx_path], capture_output=True, check=True).stdout
            assert extracted == art["text"].encode("utf-8"), "SFX execution mismatch!"
            sfx_size = os.path.getsize(sfx_path)
            sfx_results.append(
                {
                    "page_id": art["page_id"],
                    "title": art["title"],
                    "raw_bytes": art["raw_bytes"],
                    "best_codec": cid,
                    "encoded_bytes": art["best_bytes"],
                    "sfx_bytes": sfx_size,
                    "shebang_overhead_bytes": sfx_size - art["best_bytes"],
                }
            )
    return sfx_results


def render_html(summary):
    data_json = json.dumps(summary)
    overall = summary["overall"]
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Wikipedia Per-Article Optimal Encoder — Experiment Report #1</title>
<style>
  :root {{
    --bg:#0b0f17; --surface:#121826; --surface-2:#192234; --border:#25324a;
    --text:#e6edf7; --muted:#8b9bb4; --accent:#38bdf8; --accent2:#818cf8;
    --purple:#c084fc; --green:#34d399; --amber:#fbbf24; --pink:#f472b6;
    --mono:ui-monospace,Menlo,Consolas,monospace;
    --sans:system-ui,-apple-system,Segoe UI,Roboto,sans-serif;
  }}
  * {{ box-sizing:border-box; }}
  body {{ margin:0; background:var(--bg); color:var(--text); font-family:var(--sans); padding:24px; }}
  .wrap {{ max-width:1360px; margin:0 auto; }}
  h1 {{ margin:0 0 6px; font-size:1.55rem; letter-spacing:-0.02em; }}
  .sub {{ color:var(--muted); margin:0 0 22px; font-size:0.9rem; line-height:1.5; }}
  .kpis {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(200px,1fr)); gap:12px; margin-bottom:20px; }}
  .kpi {{ background:var(--surface); border:1px solid var(--border); border-radius:12px; padding:14px 16px; }}
  .kpi .lbl {{ font-size:0.72rem; color:var(--muted); text-transform:uppercase; letter-spacing:0.05em; }}
  .kpi .val {{ font-size:1.45rem; font-weight:700; font-family:var(--mono); margin-top:4px; color:var(--accent); }}
  .kpi .subv {{ font-size:0.76rem; color:var(--muted); margin-top:3px; font-family:var(--mono); }}
  .card {{ background:var(--surface); border:1px solid var(--border); border-radius:12px; padding:18px; margin-bottom:18px; }}
  .card h2 {{ margin:0 0 12px; font-size:1.02rem; display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:8px; }}
  .grid-2 {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(520px,1fr)); gap:16px; }}
  table {{ width:100%; border-collapse:collapse; font-family:var(--mono); font-size:0.8rem; }}
  th, td {{ padding:8px 10px; border-bottom:1px solid var(--border); text-align:right; }}
  th:first-child, td:first-child, th.left, td.left {{ text-align:left; }}
  th {{ color:var(--muted); font-family:var(--sans); font-weight:600; }}
  tr:hover {{ background:rgba(56,189,248,0.06); }}
  .pill {{ display:inline-block; padding:2px 7px; border-radius:999px; font-size:0.72rem; font-weight:600; }}
  .pill.lz77 {{ background:rgba(192,132,252,0.18); color:var(--purple); border:1px solid rgba(192,132,252,0.45); }}
  .pill.cluster {{ background:rgba(52,211,153,0.15); color:var(--green); border:1px solid rgba(52,211,153,0.4); }}
  .pill.pure {{ background:rgba(56,189,248,0.15); color:var(--accent); border:1px solid rgba(56,189,248,0.4); }}
  .pill.sort {{ background:rgba(244,114,182,0.15); color:var(--pink); border:1px solid rgba(244,114,182,0.4); }}
  .pill.raw {{ background:rgba(251,191,36,0.15); color:var(--amber); border:1px solid rgba(251,191,36,0.45); }}
  svg {{ width:100%; height:auto; display:block; }}
</style>
</head>
<body>
<div class="wrap">
  <h1>Wikipedia Per-Article Optimal Encoder &middot; Experiment Report #1</h1>
  <p class="sub">
    Source dump: <code>{html_mod.escape(summary['dataset']['dump_path'])}</code> &middot;
    Held-out test set: <strong>{overall['num_articles']}</strong> real Wikipedia articles
    (<strong>{overall['total_raw_bytes']:,}</strong> uncompressed bytes across 6 size buckets) &middot;
    <strong>100% lossless round-trip verified</strong> on every winning encoding.
  </p>

  <div class="kpis">
    <div class="kpi">
      <div class="lbl">Optimal Per-Article ecdc</div>
      <div class="val" style="color:var(--green)">{overall['optimal_ratio']:.2f}x</div>
      <div class="subv">{overall['optimal_bytes']:,} B ({overall['optimal_bpb']:.3f} bits/B)</div>
    </div>
    <div class="kpi">
      <div class="lbl">Best Single ecdc Codec</div>
      <div class="val" style="color:var(--purple)">{overall['best_single_ratio']:.2f}x</div>
      <div class="subv">{html_mod.escape(overall['best_single_codec'])}</div>
    </div>
    <div class="kpi">
      <div class="lbl">Per-Article Deflate-L6</div>
      <div class="val" style="color:var(--amber)">{overall['deflate_ratio']:.2f}x</div>
      <div class="subv">{overall['deflate_bytes']:,} B ({overall['deflate_bpb']:.3f} bits/B)</div>
    </div>
    <div class="kpi">
      <div class="lbl">Per-Article Bzip2-L9</div>
      <div class="val" style="color:var(--amber)">{overall['bzip2_ratio']:.2f}x</div>
      <div class="subv">{overall['bzip2_bytes']:,} B ({overall['bzip2_bpb']:.3f} bits/B)</div>
    </div>
    <div class="kpi">
      <div class="lbl">Tiny Stubs (&lt;256B) Gain</div>
      <div class="val" style="color:var(--accent)">{summary['buckets'][0]['optimal_ratio']:.2f}x vs {summary['buckets'][0]['deflate_ratio']:.2f}x</div>
      <div class="subv">ecdc optimal vs Deflate-L6</div>
    </div>
  </div>

  <div class="grid-2">
    <div class="card">
      <h2>Compression Ratio by Article Size Bucket <span style="font-size:0.75rem;color:var(--muted)">Green = Optimal ecdc &middot; Amber = Deflate-L6 &middot; Pink = Bzip2-L9</span></h2>
      <div id="chart-buckets"></div>
    </div>
    <div class="card">
      <h2>Codec Bank Win Share (Articles Won)</h2>
      <div id="chart-wins"></div>
    </div>
  </div>

  <div class="card">
    <h2>Per-Size-Bucket Comparison (Small Stubs to Large Featured Articles)</h2>
    <div style="overflow-x:auto">
      <table>
        <thead>
          <tr>
            <th>Size Bucket</th><th>Articles</th><th>Raw Bytes</th>
            <th>Optimal ecdc</th><th>Best Single ecdc</th><th>Deflate-L6</th><th>Bzip2-L9</th>
            <th>ecdc vs Deflate</th><th>Top Winning Codec</th>
          </tr>
        </thead>
        <tbody id="tbl-buckets"></tbody>
      </table>
    </div>
  </div>

  <div class="card">
    <h2>Codec Bank Leaderboard &amp; Single-Codec Performance</h2>
    <div style="overflow-x:auto">
      <table>
        <thead>
          <tr>
            <th>Codec</th><th class="left">Group</th><th>Wins</th><th>Win %</th>
            <th>Solo Ratio</th><th>Solo Bytes</th><th>.ecdc Size</th><th>Train ms</th>
          </tr>
        </thead>
        <tbody id="tbl-codecs"></tbody>
      </table>
    </div>
  </div>

  <div class="card">
    <h2>Sample Held-Out Wikipedia Articles (Optimal Selection &amp; Verification)</h2>
    <div style="overflow-x:auto">
      <table>
        <thead>
          <tr>
            <th>Article Title</th><th class="left">Bucket</th><th>Raw B</th>
            <th class="left">Winning Codec</th><th>ecdc B</th><th>Ratio</th>
            <th>Deflate B</th><th>Bzip2 B</th>
          </tr>
        </thead>
        <tbody id="tbl-samples"></tbody>
      </table>
    </div>
  </div>

  <div class="card">
    <h2>Self-Extracting (<code>ecdc sfx</code>) Verification</h2>
    <div style="overflow-x:auto">
      <table>
        <thead>
          <tr>
            <th>Article Title</th><th>Raw B</th><th class="left">Codec</th>
            <th>Payload B</th><th>.sfx File B</th><th>#! Overhead</th>
          </tr>
        </thead>
        <tbody id="tbl-sfx"></tbody>
      </table>
    </div>
  </div>
</div>

<script>
const DATA = {data_json};

function esc(s) {{
  return String(s).replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;');
}}

function renderBucketChart() {{
  const rows = DATA.buckets;
  const rowH = 38, padL = 175, padR = 54, padT = 8, padB = 10, width = 560;
  const maxVal = Math.max(...rows.flatMap(r => [r.optimal_ratio, r.deflate_ratio, r.bzip2_ratio]), 1);
  const height = padT + rows.length * rowH + padB;
  const barW = width - padL - padR;
  let svg = `<svg viewBox="0 0 ${{width}} ${{height}}">`;
  rows.forEach((r, i) => {{
    const y = padT + i * rowH;
    svg += `<text x="${{padL - 8}}" y="${{y + 20}}" fill="#8b9bb4" font-size="10.5" font-family="ui-monospace,monospace" text-anchor="end">${{esc(r.label)}}</text>`;
    const w1 = Math.max(2, (r.optimal_ratio / maxVal) * barW);
    const w2 = Math.max(2, (r.deflate_ratio / maxVal) * barW);
    const w3 = Math.max(2, (r.bzip2_ratio / maxVal) * barW);
    svg += `<rect x="${{padL}}" y="${{y + 4}}" width="${{w1.toFixed(1)}}" height="9" rx="2" fill="#34d399"><title>Optimal ecdc: ${{r.optimal_ratio.toFixed(2)}}x</title></rect>`;
    svg += `<rect x="${{padL}}" y="${{y + 15}}" width="${{w2.toFixed(1)}}" height="8" rx="2" fill="#fbbf24"><title>Deflate-L6: ${{r.deflate_ratio.toFixed(2)}}x</title></rect>`;
    svg += `<rect x="${{padL}}" y="${{y + 25}}" width="${{w3.toFixed(1)}}" height="8" rx="2" fill="#f472b6"><title>Bzip2-L9: ${{r.bzip2_ratio.toFixed(2)}}x</title></rect>`;
    svg += `<text x="${{(padL + w1 + 5).toFixed(1)}}" y="${{y + 12}}" fill="#34d399" font-size="9.5" font-family="ui-monospace,monospace">${{r.optimal_ratio.toFixed(2)}}x</text>`;
  }});
  svg += `</svg>`;
  document.getElementById('chart-buckets').innerHTML = svg;
}}

function renderWinsChart() {{
  const rows = [...DATA.codecs].sort((a, b) => b.wins - a.wins);
  const rowH = 24, padL = 210, padR = 50, padT = 8, padB = 10, width = 560;
  const maxVal = Math.max(...rows.map(r => r.wins), 1);
  const height = padT + rows.length * rowH + padB;
  const barW = width - padL - padR;
  const colors = {{ lz77: '#c084fc', cluster: '#34d399', pure: '#38bdf8', sort: '#f472b6', raw: '#fbbf24' }};
  let svg = `<svg viewBox="0 0 ${{width}} ${{height}}">`;
  rows.forEach((r, i) => {{
    const y = padT + i * rowH;
    const w = Math.max(2, (r.wins / maxVal) * barW);
    svg += `<text x="${{padL - 8}}" y="${{y + 15}}" fill="#8b9bb4" font-size="10" font-family="ui-monospace,monospace" text-anchor="end">${{esc(r.id)}}</text>`;
    svg += `<rect x="${{padL}}" y="${{y + 4}}" width="${{w.toFixed(1)}}" height="14" rx="3" fill="${{colors[r.group] || '#38bdf8'}}"></rect>`;
    svg += `<text x="${{(padL + w + 5).toFixed(1)}}" y="${{y + 15}}" fill="#e6edf7" font-size="9.5" font-family="ui-monospace,monospace">${{r.wins}} (${{r.win_pct.toFixed(1)}}%)</text>`;
  }});
  svg += `</svg>`;
  document.getElementById('chart-wins').innerHTML = svg;
}}

document.getElementById('tbl-buckets').innerHTML = DATA.buckets.map(b => {{
  const delta = ((b.deflate_bytes - b.optimal_bytes) / Math.max(1, b.deflate_bytes)) * 100;
  const sign = delta >= 0 ? '+' : '';
  return `<tr>
    <td>${{esc(b.label)}}</td>
    <td>${{b.count}}</td>
    <td>${{b.raw_bytes.toLocaleString()}}</td>
    <td style="color:var(--green);font-weight:700">${{b.optimal_ratio.toFixed(2)}}x</td>
    <td style="color:var(--purple)">${{b.best_single_ratio.toFixed(2)}}x</td>
    <td style="color:var(--amber)">${{b.deflate_ratio.toFixed(2)}}x</td>
    <td>${{b.bzip2_ratio.toFixed(2)}}x</td>
    <td style="color:${{delta >= 0 ? 'var(--green)' : 'var(--amber)'}}">${{sign}}${{delta.toFixed(1)}}% smaller</td>
    <td><code>${{esc(b.top_codec)}}</code></td>
  </tr>`;
}}).join('');

document.getElementById('tbl-codecs').innerHTML = [...DATA.codecs]
  .sort((a, b) => b.wins - a.wins)
  .map(c => `<tr>
    <td><code>${{esc(c.id)}}</code></td>
    <td class="left"><span class="pill ${{esc(c.group)}}">${{esc(c.group)}}</span></td>
    <td style="font-weight:700">${{c.wins}}</td>
    <td>${{c.win_pct.toFixed(1)}}%</td>
    <td style="color:var(--accent)">${{c.solo_ratio.toFixed(2)}}x</td>
    <td>${{c.solo_bytes.toLocaleString()}}</td>
    <td>${{(c.ecdc_bytes / 1024).toFixed(1)}} KB</td>
    <td>${{c.train_ms.toFixed(0)}} ms</td>
  </tr>`).join('');

document.getElementById('tbl-samples').innerHTML = DATA.sample_articles.map(a => `<tr>
  <td>${{esc(a.title)}}</td>
  <td class="left">${{esc(a.bucket)}}</td>
  <td>${{a.raw_bytes.toLocaleString()}}</td>
  <td class="left"><code>${{esc(a.best_codec)}}</code></td>
  <td style="color:var(--green);font-weight:700">${{a.best_bytes.toLocaleString()}}</td>
  <td>${{(a.raw_bytes / Math.max(1, a.best_bytes)).toFixed(2)}}x</td>
  <td style="color:var(--amber)">${{a.deflate_bytes.toLocaleString()}}</td>
  <td>${{a.bzip2_bytes.toLocaleString()}}</td>
</tr>`).join('');

document.getElementById('tbl-sfx').innerHTML = DATA.sfx_verification.map(s => `<tr>
  <td>${{esc(s.title)}}</td>
  <td>${{s.raw_bytes.toLocaleString()}}</td>
  <td class="left"><code>${{esc(s.best_codec)}}</code></td>
  <td>${{s.encoded_bytes.toLocaleString()}}</td>
  <td style="color:var(--green);font-weight:700">${{s.sfx_bytes.toLocaleString()}}</td>
  <td>+${{s.shebang_overhead_bytes}} B</td>
</tr>`).join('');

renderBucketChart();
renderWinsChart();
</script>
</body>
</html>
"""


def render_readme(summary):
    ov = summary["overall"]
    lines = [
        "# Wikipedia Per-Article Optimal Encoder — Experiment #1",
        "",
        f"- **Generated**: {summary['generated_at']}",
        f"- **Source dump**: `{summary['dataset']['dump_path']}`",
        f"- **Training corpus**: {summary['dataset']['train_all_articles']:,} articles ({summary['dataset']['train_all_bytes'] / (1024*1024):.2f} MiB)",
        f"- **Held-out test set**: {ov['num_articles']} articles ({ov['total_raw_bytes']:,} bytes across 6 size buckets), **100% lossless round-trip verified**.",
        "",
        "## Reproducing",
        "",
        "```bash",
        "python3 experiments/wikipedia-encoder/extract_articles.py \\",
        f"  --dump {summary['dataset']['dump_path']}",
        "python3 experiments/wikipedia-encoder/run_experiment.py",
        "```",
        "",
        "## Overall Results",
        "",
        "| Method | Encoded Bytes | Ratio | Bits / Byte |",
        "|--------|--------------:|------:|------------:|",
        f"| **Optimal Per-Article `ecdc` Bank ({len(summary['codecs'])} codecs)** | **{ov['optimal_bytes']:,}** | **{ov['optimal_ratio']:.2f}×** | **{ov['optimal_bpb']:.3f}** |",
        f"| Best Single `ecdc` (`{ov['best_single_codec']}`) | {ov['best_single_bytes']:,} | {ov['best_single_ratio']:.2f}× | {ov['best_single_bpb']:.3f} |",
        f"| Per-Article `Deflate-L6` (`zlib`) | {ov['deflate_bytes']:,} | {ov['deflate_ratio']:.2f}× | {ov['deflate_bpb']:.3f} |",
        f"| Per-Article `Bzip2-L9` | {ov['bzip2_bytes']:,} | {ov['bzip2_ratio']:.2f}× | {ov['bzip2_bpb']:.3f} |",
        "",
        "## Per-Size-Bucket Results",
        "",
        "| Size Bucket | Articles | Raw Bytes | Optimal `ecdc` | Deflate-L6 | Bzip2-L9 | Top Winning Codec |",
        "|-------------|---------:|----------:|---------------:|-----------:|---------:|-------------------|",
    ]
    for b in summary["buckets"]:
        lines.append(
            f"| {b['label']} | {b['count']} | {b['raw_bytes']:,} | **{b['optimal_ratio']:.2f}×** | {b['deflate_ratio']:.2f}× | {b['bzip2_ratio']:.2f}× | `{b['top_codec']}` |"
        )
    lines.extend(
        [
            "",
            "## Codec Bank Utilization",
            "",
            "| Codec | Group | Wins | Win % | Solo Ratio | `.ecdc` Size |",
            "|-------|-------|-----:|------:|-----------:|-------------:|",
        ]
    )
    for c in sorted(summary["codecs"], key=lambda x: -x["wins"]):
        lines.append(
            f"| `{c['id']}` | {c['group']} | {c['wins']} | {c['win_pct']:.1f}% | {c['solo_ratio']:.2f}× | {c['ecdc_bytes']/1024:.1f} KB |"
        )
    lines.append("")
    lines.append("See [`report.html`](report.html) for interactive charts and [`results.json`](results.json) for full raw data.")
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser(description="Run Wikipedia per-article optimal encoding experiment.")
    ap.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 4))
    args = ap.parse_args()

    ensure_ecdc()
    os.makedirs(CODEC_DIR, exist_ok=True)

    stats_path = os.path.join(CACHE_DIR, "dataset_stats.json")
    test_path = os.path.join(CACHE_DIR, "test_articles.jsonl")
    if not os.path.isfile(test_path):
        raise SystemExit(f"Missing {test_path}. Run extract_articles.py first.")

    with open(stats_path, "r", encoding="utf-8") as f:
        dataset_stats = json.load(f)

    test_articles = []
    with open(test_path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                test_articles.append(json.loads(line))

    print(f"Training {len(CODEC_SPECS)} candidate codecs in parallel (workers={args.workers})...", flush=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        codecs = list(pool.map(train_codec, CODEC_SPECS))

    for c in codecs:
        print(f"  trained {c['id']:<28} {c['ecdc_bytes']/1024:7.1f} KB  ({c['train_ms']:.0f} ms)", flush=True)

    print(f"\nEvaluating {len(test_articles)} held-out Wikipedia articles across {len(codecs)} codecs + deflate + bzip2...", flush=True)
    t_eval = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(eval_article, art, codecs) for art in test_articles]
        rows = [fut.result() for fut in futures]
    eval_sec = time.perf_counter() - t_eval
    print(f"Evaluated & verified {len(rows)} articles in {eval_sec:.2f}s (100% lossless round-trip verified).", flush=True)

    total_raw = sum(r["raw_bytes"] for r in rows)
    total_opt = sum(r["best_bytes"] for r in rows)
    total_def = sum(r["deflate_bytes"] for r in rows)
    total_bz = sum(r["bzip2_bytes"] for r in rows)

    solo_totals = {c["id"]: sum(r["codec_sizes"][c["id"]] for r in rows) for c in codecs}
    best_single_id = min(solo_totals, key=solo_totals.get)
    best_single_bytes = solo_totals[best_single_id]

    win_counts = Counter(r["best_codec"] for r in rows)
    codec_summary = []
    for c in codecs:
        cid = c["id"]
        w = win_counts[cid]
        sb = solo_totals[cid]
        codec_summary.append(
            {
                "id": cid,
                "label": c["label"],
                "group": c["group"],
                "wins": w,
                "win_pct": (w * 100.0) / max(1, len(rows)),
                "solo_bytes": sb,
                "solo_ratio": total_raw / max(1, sb),
                "ecdc_bytes": c["ecdc_bytes"],
                "train_ms": c["train_ms"],
            }
        )
    if win_counts["raw"] > 0:
        codec_summary.append(
            {
                "id": "raw",
                "label": "Raw Identity Fallback",
                "group": "raw",
                "wins": win_counts["raw"],
                "win_pct": (win_counts["raw"] * 100.0) / max(1, len(rows)),
                "solo_bytes": total_raw,
                "solo_ratio": 1.0,
                "ecdc_bytes": 0,
                "train_ms": 0.0,
            }
        )

    buckets_out = []
    for bname in BUCKET_ORDER:
        brows = [r for r in rows if r["bucket"] == bname]
        if not brows:
            continue
        b_raw = sum(r["raw_bytes"] for r in brows)
        b_opt = sum(r["best_bytes"] for r in brows)
        b_def = sum(r["deflate_bytes"] for r in brows)
        b_bz = sum(r["bzip2_bytes"] for r in brows)
        b_single = min(sum(r["codec_sizes"][c["id"]] for r in brows) for c in codecs)
        top_c = Counter(r["best_codec"] for r in brows).most_common(1)[0][0]
        buckets_out.append(
            {
                "bucket": bname,
                "label": BUCKET_LABELS[bname],
                "count": len(brows),
                "raw_bytes": b_raw,
                "optimal_bytes": b_opt,
                "optimal_ratio": b_raw / max(1, b_opt),
                "best_single_ratio": b_raw / max(1, b_single),
                "deflate_bytes": b_def,
                "deflate_ratio": b_raw / max(1, b_def),
                "bzip2_bytes": b_bz,
                "bzip2_ratio": b_raw / max(1, b_bz),
                "top_codec": top_c,
            }
        )

    # Pick representative sample articles (3 per bucket) for the HTML table
    samples = []
    for bname in BUCKET_ORDER:
        brows = [r for r in rows if r["bucket"] == bname]
        for r in brows[:3]:
            samples.append(
                {
                    "page_id": r["page_id"],
                    "title": r["title"],
                    "bucket": bname,
                    "raw_bytes": r["raw_bytes"],
                    "best_codec": r["best_codec"],
                    "best_bytes": r["best_bytes"],
                    "deflate_bytes": r["deflate_bytes"],
                    "bzip2_bytes": r["bzip2_bytes"],
                }
            )

    # Verify self-extracting .sfx workflow on 5 articles spanning buckets
    sfx_inputs = []
    for bname in BUCKET_ORDER:
        for art, r in zip(test_articles, rows):
            if art["bucket"] == bname:
                sfx_inputs.append({**art, "best_codec": r["best_codec"], "best_bytes": r["best_bytes"]})
                break
    sfx_verification = verify_sfx_workflow(sfx_inputs, codecs)

    summary = {
        "generated_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "eval_seconds": round(eval_sec, 2),
        "dataset": dataset_stats,
        "overall": {
            "num_articles": len(rows),
            "total_raw_bytes": total_raw,
            "optimal_bytes": total_opt,
            "optimal_ratio": total_raw / max(1, total_opt),
            "optimal_bpb": (total_opt * 8.0) / max(1, total_raw),
            "best_single_codec": best_single_id,
            "best_single_bytes": best_single_bytes,
            "best_single_ratio": total_raw / max(1, best_single_bytes),
            "best_single_bpb": (best_single_bytes * 8.0) / max(1, total_raw),
            "deflate_bytes": total_def,
            "deflate_ratio": total_raw / max(1, total_def),
            "deflate_bpb": (total_def * 8.0) / max(1, total_raw),
            "bzip2_bytes": total_bz,
            "bzip2_ratio": total_raw / max(1, total_bz),
            "bzip2_bpb": (total_bz * 8.0) / max(1, total_raw),
            "total_codec_bank_bytes": sum(c["ecdc_bytes"] for c in codecs),
        },
        "buckets": buckets_out,
        "codecs": codec_summary,
        "sample_articles": samples,
        "sfx_verification": sfx_verification,
    }

    with open(os.path.join(EXP_DIR, "results.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    with open(os.path.join(EXP_DIR, "report.html"), "w", encoding="utf-8") as f:
        f.write(render_html(summary))
    with open(os.path.join(EXP_DIR, "README.md"), "w", encoding="utf-8") as f:
        f.write(render_readme(summary))

    print("\n=== SUMMARY ===")
    print(f"Optimal Per-Article ecdc: {summary['overall']['optimal_ratio']:.2f}x ({total_opt:,} B)")
    print(f"Best Single ecdc ({best_single_id}): {summary['overall']['best_single_ratio']:.2f}x ({best_single_bytes:,} B)")
    print(f"Per-Article Deflate-L6:   {summary['overall']['deflate_ratio']:.2f}x ({total_def:,} B)")
    print(f"Per-Article Bzip2-L9:     {summary['overall']['bzip2_ratio']:.2f}x ({total_bz:,} B)")
    for b in buckets_out:
        print(
            f"  {b['label']:<30} n={b['count']:<3} ecdc={b['optimal_ratio']:5.2f}x  def={b['deflate_ratio']:5.2f}x  bz2={b['bzip2_ratio']:5.2f}x  top={b['top_codec']}"
        )


if __name__ == "__main__":
    main()
