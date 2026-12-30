"""Compare two pipeline runs side-by-side (e.g. run2_repro vs. run3).

Compares BGE baseline spatial summaries, TF-IDF v3 spatial summaries,
all matching LLM verifier spatial summaries, and spatial autocorrelation
headline statistics on:
  - total AI-marketing firms
  - Urban vs. Peripheral LQ (v1) and optional DST 5-tier sensitivity
  - municipality-level LQ correlation (Pearson r & Spearman rho on valid non-null pairs)

Usage:
    python -m pipeline.compare_runs --run-a outputs/run2_repro --run-b outputs/run3
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import pearsonr, spearmanr

from pipeline.common import atomic_write_json, utc_now_iso


def _load_lq_map(csv_path: Path, col: str) -> dict[str, float | None]:
    with csv_path.open("r", encoding="utf-8-sig", newline="") as fh:
        out: dict[str, float | None] = {}
        for r in csv.DictReader(fh):
            raw = r.get(col)
            out[r["kommune_code"].zfill(3)] = (
                float(raw) if raw not in (None, "") else None
            )
        return out


def _correlate_maps(
    map_a: dict[str, float | None],
    map_b: dict[str, float | None],
    *,
    active_only: bool = False,
) -> dict[str, Any]:
    codes = sorted(
        c for c in (set(map_a) & set(map_b))
        if map_a[c] is not None
        and map_b[c] is not None
        and (not active_only or (map_a[c] > 0 or map_b[c] > 0))
    )
    if len(codes) < 3:
        return {"n_municipalities": len(codes), "pearson_r": None, "spearman_rho": None}
    va = np.asarray([map_a[c] for c in codes], dtype=float)
    vb = np.asarray([map_b[c] for c in codes], dtype=float)
    pr = round(float(pearsonr(va, vb).statistic), 4) if (np.std(va) > 0 and np.std(vb) > 0) else None
    sr = round(float(spearmanr(va, vb).statistic), 4) if (np.std(va) > 0 and np.std(vb) > 0) else None
    return {"n_municipalities": len(codes), "pearson_r": pr, "spearman_rho": sr}


def _discover_verifiers(run_dir: Path) -> dict[str, Path]:
    vroot = run_dir / "verifiers"
    if not vroot.exists():
        return {}
    out: dict[str, Path] = {}
    for p in sorted(vroot.glob("*/spatial_verified/verified_spatial_summary.json")):
        vid = p.parents[1].name
        key = "gemini" if "gemini" in vid else ("gemma4" if "gemma" in vid else vid)
        out[key] = p.parent
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare two pipeline run directories.")
    parser.add_argument("--run-a", required=True, type=Path)
    parser.add_argument("--run-b", required=True, type=Path)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    sum_a = json.loads((args.run_a / "spatial_bge" / "bge_spatial_summary.json").read_text(encoding="utf-8"))
    sum_b = json.loads((args.run_b / "spatial_bge" / "bge_spatial_summary.json").read_text(encoding="utf-8"))
    map_a = _load_lq_map(args.run_a / "spatial_bge" / "bge_statbank_lq_municipalities.csv", "lq_bge_ge1")
    map_b = _load_lq_map(args.run_b / "spatial_bge" / "bge_statbank_lq_municipalities.csv", "lq_bge_ge1")
    bge_corr_all = _correlate_maps(map_a, map_b, active_only=False)
    bge_corr_active = _correlate_maps(map_a, map_b, active_only=True)

    verifiers_a = _discover_verifiers(args.run_a)
    verifiers_b = _discover_verifiers(args.run_b)
    verifier_comparisons: dict[str, Any] = {}
    for key in sorted(set(verifiers_a) & set(verifiers_b)):
        sa = json.loads((verifiers_a[key] / "verified_spatial_summary.json").read_text(encoding="utf-8"))
        sb = json.loads((verifiers_b[key] / "verified_spatial_summary.json").read_text(encoding="utf-8"))
        ma = _load_lq_map(verifiers_a[key] / "verified_statbank_lq_municipalities.csv", "lq_verified_ge1")
        mb = _load_lq_map(verifiers_b[key] / "verified_statbank_lq_municipalities.csv", "lq_verified_ge1")
        verifier_comparisons[key] = {
            "run_a_summary": sa,
            "run_b_summary": sb,
            "municipality_lq_correlation_all": _correlate_maps(ma, mb, active_only=False),
            "municipality_lq_correlation_active": _correlate_maps(ma, mb, active_only=True),
        }

    autocorr_cmp: dict[str, Any] | None = None
    ac_a = args.run_a / "spatial_autocorrelation" / "spatial_autocorrelation_report.json"
    ac_b = args.run_b / "spatial_autocorrelation" / "spatial_autocorrelation_report.json"
    if ac_a.exists() and ac_b.exists():
        ra = json.loads(ac_a.read_text(encoding="utf-8"))
        rb = json.loads(ac_b.read_text(encoding="utf-8"))
        autocorr_cmp = {
            "run_a_primary_global": ra.get("primary_global"),
            "run_b_primary_global": rb.get("primary_global"),
            "run_a_robust_hot_spots": ra.get("robust_hot_spots"),
            "run_b_robust_hot_spots": rb.get("robust_hot_spots"),
        }

    result: dict[str, Any] = {
        "created_at_utc": utc_now_iso(),
        "run_a": {"path": args.run_a.as_posix(), "bge_summary": sum_a},
        "run_b": {"path": args.run_b.as_posix(), "bge_summary": sum_b},
        "municipality_lq_correlation": bge_corr_all,
        "municipality_lq_correlation_active": bge_corr_active,
        "verifiers": verifier_comparisons,
    }
    if autocorr_cmp is not None:
        result["spatial_autocorrelation"] = autocorr_cmp

    out_path = args.out or (args.run_b / "comparison" / f"vs_{args.run_a.name}.json")
    atomic_write_json(out_path, result)
    print(f"Wrote {out_path}")
    print(f"  {args.run_a.name}: AI={sum_a['ai_firms_bge_ge1_mapped']} | Urban LQ={sum_a['urban_lq']} | Periph LQ={sum_a['peripheral_lq']}")
    print(f"  {args.run_b.name}: AI={sum_b['ai_firms_bge_ge1_mapped']} | Urban LQ={sum_b['urban_lq']} | Periph LQ={sum_b['peripheral_lq']}")
    print(f"  BGE LQ corr (active): Pearson r={bge_corr_active['pearson_r']}, Spearman rho={bge_corr_active['spearman_rho']}")


if __name__ == "__main__":
    main()
