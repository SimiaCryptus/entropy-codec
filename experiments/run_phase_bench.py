#!/usr/bin/env python3
"""
Standardized Phase Experiment & Benchmark Harness for `entropy-codec`.

Runs workspace invariants (`cargo test --workspace`, `#![no_std]` check),
executes `bench_hutter.py` on a target `.ecar` archive, diffs all metrics
against `research/baselines/baseline-v0.json`, saves an immutable JSON run
artifact in `research/runs/`, and optionally appends a row to `research/LEDGER.md`.

Zero external dependencies (Python 3.10+ stdlib).

Usage:
  # Tier 1 fast dev gate (<15s)
  python3 experiments/run_phase_bench.py enwik9.ecar --phase phase1a --tier 1

  # Tier 2 promotion gate + record in LEDGER.md
  python3 experiments/run_phase_bench.py /tmp/enwik9-phase1a.ecar \
      --phase phase1a --slug compressed-redirects --tier 2 --record-ledger

  # Refresh or create a baseline snapshot
  python3 experiments/run_phase_bench.py enwik9.ecar \
      --phase baseline-v0 --tier 2 --save-baseline research/baselines/baseline-v0.json
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
BENCH_SCRIPT = ROOT_DIR / "experiments" / "wikipedia-encoder" / "bench_hutter.py"
DEFAULT_BASELINE = ROOT_DIR / "research" / "baselines" / "baseline-v0.json"
RUNS_DIR = ROOT_DIR / "research" / "runs"
LEDGER_PATH = ROOT_DIR / "research" / "LEDGER.md"


def run_cmd(cmd: list[str], label: str) -> tuple[bool, float, str]:
    t0 = dt.datetime.now(dt.timezone.utc)
    proc = subprocess.run(cmd, cwd=ROOT_DIR, capture_output=True, text=True)
    elapsed = (dt.datetime.now(dt.timezone.utc) - t0).total_seconds()
    ok = proc.returncode == 0
    out = (proc.stdout or "") + (proc.stderr or "")
    status = "PASS" if ok else "FAIL"
    print(f"  [gate] {label:<42} {status} ({elapsed:.1f}s)")
    if not ok:
        print(out[-2000:], file=sys.stderr)
    return ok, elapsed, out


def git_info() -> dict[str, object]:
    sha = "unknown"
    dirty = False
    try:
        sha = (
            subprocess.check_output(
                ["git", "rev-parse", "--short", "HEAD"],
                cwd=ROOT_DIR,
                text=True,
                stderr=subprocess.DEVNULL,
            )
            .strip()
        )
        status = subprocess.check_output(
            ["git", "status", "--porcelain"],
            cwd=ROOT_DIR,
            text=True,
            stderr=subprocess.DEVNULL,
        )
        dirty = bool(status.strip())
    except Exception:
        pass
    return {"sha": sha, "dirty": dirty}


def fmt_delta_mb(cur_bytes: int, base_bytes: int) -> str:
    d_mb = (cur_bytes - base_bytes) / 1e6
    sign = "+" if d_mb > 0 else ""
    return f"{sign}{d_mb:.2f} MB"


def fmt_delta_f(cur: float, base: float, unit: str = "", prec: int = 3) -> str:
    d = cur - base
    sign = "+" if d > 0 else ""
    return f"{sign}{d:.{prec}f}{unit}"


def main() -> None:
    ap = argparse.ArgumentParser(description="Standardized phase benchmark & invariant gate harness.")
    ap.add_argument("ecar", type=Path, help="Path to target .ecar archive")
    ap.add_argument("--phase", required=True, help="Phase identifier (e.g. phase1a, phase1b, phase2b)")
    ap.add_argument("--slug", default="run", help="Short descriptive slug for the run artifact")
    ap.add_argument("--tier", type=int, choices=[1, 2], default=1, help="Benchmark tier: 1=fast (2k), 2=promotion (5k)")
    ap.add_argument("--sample", type=int, default=None, help="Override sample count (default: 2000 for tier 1, 5000 for tier 2)")
    ap.add_argument("--full-decode", action="store_true", help="Pass --full-decode to bench_hutter.py (100%% exact raw bytes)")
    ap.add_argument("--seed", type=int, default=42, help="Deterministic PRNG seed (default: 42)")
    ap.add_argument("--compare", type=Path, default=DEFAULT_BASELINE, help="Baseline JSON to diff against")
    ap.add_argument("--save-baseline", type=Path, default=None, help="Save result as a pinned baseline JSON")
    ap.add_argument("--skip-cargo", action="store_true", help="Skip cargo test / no_std gates (benchmark only)")
    ap.add_argument("--record-ledger", action="store_true", help="Append summary row to research/LEDGER.md")
    args = ap.parse_args()

    ecar_path = args.ecar if args.ecar.is_absolute() else (ROOT_DIR / args.ecar)
    if not ecar_path.is_file():
        raise SystemExit(f"Archive not found: {ecar_path}")

    sample_n = args.sample if args.sample is not None else (2000 if args.tier == 1 else 5000)
    print(f"=== Phase Benchmark Harness: {args.phase} ({args.slug}) | Tier {args.tier} ===")

    gates: dict[str, bool] = {}
    all_gates_ok = True
    if not args.skip_cargo:
        ok_test, _, _ = run_cmd(["cargo", "test", "--workspace", "--quiet"], "cargo test --workspace")
        gates["cargo_test_workspace"] = ok_test
        ok_nostd, _, _ = run_cmd(
            ["cargo", "check", "-p", "entropy-codec", "--no-default-features", "--quiet"],
            "cargo check --no-default-features",
        )
        gates["no_std_check"] = ok_nostd
        all_gates_ok = ok_test and ok_nostd
    else:
        print("  [gate] cargo gates skipped (--skip-cargo)")

    # Run bench_hutter.py into a temporary JSON file
    with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as tf:
        tmp_json = Path(tf.name)

    try:
        bench_cmd = [
            sys.executable,
            str(BENCH_SCRIPT),
            str(ecar_path),
            "--sample",
            str(sample_n),
            "--seed",
            str(args.seed),
            "--json-out",
            str(tmp_json),
        ]
        if args.full_decode:
            bench_cmd.append("--full-decode")

        ok_bench, _, bench_out = run_cmd(bench_cmd, f"bench_hutter.py (sample={sample_n})")
        if not ok_bench:
            raise SystemExit("Benchmark execution failed.")
        bench_data = json.loads(tmp_json.read_text(encoding="utf-8"))
    finally:
        tmp_json.unlink(missing_ok=True)

    now_utc = dt.datetime.now(dt.timezone.utc)
    ginfo = git_info()
    record = {
        "timestamp_utc": now_utc.isoformat(),
        "date": now_utc.strftime("%Y-%m-%d"),
        "phase": args.phase,
        "slug": args.slug,
        "tier": args.tier,
        "git": ginfo,
        "gates": gates,
        "all_gates_ok": all_gates_ok,
        "metrics": bench_data,
    }

    # Save baseline if requested
    if args.save_baseline:
        out_b = args.save_baseline if args.save_baseline.is_absolute() else (ROOT_DIR / args.save_baseline)
        out_b.parent.mkdir(parents=True, exist_ok=True)
        out_b.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
        print(f"  [save] wrote baseline -> {out_b.relative_to(ROOT_DIR)}")

    # Always write immutable run record under research/runs/
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    stamp = now_utc.strftime("%Y-%m-%d_%H%M%S")
    run_filename = f"{stamp}_{args.phase}_{args.slug}.json"
    run_path = RUNS_DIR / run_filename
    run_path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(f"  [save] wrote run log  -> {run_path.relative_to(ROOT_DIR)}")

    # Print Delta Scorecard against baseline
    base_path = args.compare if args.compare.is_absolute() else (ROOT_DIR / args.compare)
    delta_archive_mb = 0.0
    if base_path.is_file():
        base_rec = json.loads(base_path.read_text(encoding="utf-8"))
        bm = base_rec.get("metrics", base_rec)
        cm = bench_data
        delta_archive_mb = (cm["archive_bytes"] - bm["archive_bytes"]) / 1e6

        print("\n=== Delta Scorecard vs. Baseline ===")
        print(f"Baseline: {base_path.relative_to(ROOT_DIR)}")
        print(f"{'Metric':<34} {'Baseline':>14} {'Candidate':>14} {'Delta':>14}")
        print("-" * 78)
        print(
            f"{'Total .ecar archive':<34} {bm['archive_bytes']/1e6:>11.2f} MB "
            f"{cm['archive_bytes']/1e6:>11.2f} MB {fmt_delta_mb(cm['archive_bytes'], bm['archive_bytes']):>14}"
        )
        print(
            f"{'  .sfx payloads':<34} {bm['sfx_bytes']/1e6:>11.2f} MB "
            f"{cm['sfx_bytes']/1e6:>11.2f} MB {fmt_delta_mb(cm['sfx_bytes'], bm['sfx_bytes']):>14}"
        )
        print(
            f"{'  Embedded codec models':<34} {bm['codec_bytes']/1e6:>11.2f} MB "
            f"{cm['codec_bytes']/1e6:>11.2f} MB {fmt_delta_mb(cm['codec_bytes'], bm['codec_bytes']):>14}"
        )
        print(
            f"{'  Auxiliary metadata':<34} {bm['meta_bytes']/1e6:>11.2f} MB "
            f"{cm['meta_bytes']/1e6:>11.2f} MB {fmt_delta_mb(cm['meta_bytes'], bm['meta_bytes']):>14}"
        )
        print(
            f"{'Archive + ecdc.wasm (bpc vs 1GB)':<34} {bm['hutter_bpc_with_wasm']:>14.3f} "
            f"{cm['hutter_bpc_with_wasm']:>14.3f} {fmt_delta_f(cm['hutter_bpc_with_wasm'], bm['hutter_bpc_with_wasm']):>14}"
        )
        print(
            f"{'Random-access p50 latency (ms)':<34} {bm['decode_latency_ms']['p50']:>14.3f} "
            f"{cm['decode_latency_ms']['p50']:>14.3f} "
            f"{fmt_delta_f(cm['decode_latency_ms']['p50'], bm['decode_latency_ms']['p50'], ' ms'):>14}"
        )
        print(
            f"{'Random-access p95 latency (ms)':<34} {bm['decode_latency_ms']['p95']:>14.3f} "
            f"{cm['decode_latency_ms']['p95']:>14.3f} "
            f"{fmt_delta_f(cm['decode_latency_ms']['p95'], bm['decode_latency_ms']['p95'], ' ms'):>14}"
        )
        print(
            f"{'Decode throughput (MB/s)':<34} {bm['decode_throughput_mb_s']:>14.1f} "
            f"{cm['decode_throughput_mb_s']:>14.1f} "
            f"{fmt_delta_f(cm['decode_throughput_mb_s'], bm['decode_throughput_mb_s'], ' MB/s', 1):>14}"
        )
        mdl_verdict = "WIN (MDL < 0)" if cm["archive_bytes"] < bm["archive_bytes"] else (
            "UNCHANGED" if cm["archive_bytes"] == bm["archive_bytes"] else "REGRESSION (MDL > 0)"
        )
        print(f"\nVerdict: Gates={'PASS' if all_gates_ok else 'FAIL'} | Global MDL={mdl_verdict}")
    else:
        print(f"\n(No baseline found at {base_path}; pass --save-baseline to pin one.)")

    if args.record_ledger and LEDGER_PATH.is_file():
        cm = bench_data
        sha_str = f"`{ginfo['sha']}{'*' if ginfo['dirty'] else ''}`"
        sign = "+" if delta_archive_mb > 0 else ""
        status_str = "PASS" if all_gates_ok else "FAIL"
        row = (
            f"| {record['date']} | `{args.phase}` ({args.slug}) | {args.tier} | {sha_str} | "
            f"{cm['archive_bytes']/1e6:.2f} | {sign}{delta_archive_mb:.2f} | "
            f"{cm['sfx_bytes']/1e6:.2f} | {cm['codec_bytes']/1e6:.2f} | "
            f"{cm['hutter_bpc_with_wasm']:.3f} | {cm['decode_latency_ms']['p50']:.3f} | "
            f"{cm['decode_throughput_mb_s']:.1f} MB/s | {status_str} | "
            f"[{run_filename}](runs/{run_filename}) |\n"
        )
        with open(LEDGER_PATH, "a", encoding="utf-8") as fh:
            fh.write(row)
        print(f"  [ledger] appended row -> {LEDGER_PATH.relative_to(ROOT_DIR)}")

    if not all_gates_ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
