"""Run 2 spatial geocoding, StatBank GF12 Location Quotient comparison,
and Gemini vs. Gemma 4 disagreement export.

Compares 5 firm-level specifications across all 1,109 Run 2 firms:
  - bge_ge1    : BGE-M3 + LogReg v3 (p >= 0.404352, >= 1 paragraph)
  - gemini_ge1 : Two-stage BGE + Gemini (>= 1 confirmed)
  - gemini_ge2 : Two-stage BGE + Gemini (>= 2 confirmed)
  - gemma4_ge1 : Two-stage BGE + Gemma 4 e4b (>= 1 confirmed)
  - gemma4_ge2 : Two-stage BGE + Gemma 4 e4b (>= 2 confirmed)

Outputs are written to ``data/processed/spatial_run2_v1/`` and
``data/processed/run2_gemma4_v1/disagreements_gemini_vs_gemma4_ge1.csv``.
"""
from __future__ import annotations

import csv
import json
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from scipy.stats import pearsonr, spearmanr

from ai_spatial.municipalities import (
    compute_lq,
    load_geonames_postal_lookup,
    load_statbank_gf12_enterprises,
)
from pipeline.common import load_spatial_classification

SPECS: tuple[str, ...] = (
    "bge_ge1",
    "gemini_ge1",
    "gemini_ge2",
    "gemma4_ge1",
    "gemma4_ge2",
)


def _load_jsonl(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def _load_csv(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh))


def _write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with path.open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    gem_csv = Path("data/processed/run2_gemini_v1/run2_verified_firms.csv")
    g4_csv = Path("data/processed/run2_gemma4_v1/run2_verified_firms_gemma4.csv")
    gem_jsonl = Path("data/processed/run2_gemini_v1/run2_firm_verify_gemini.jsonl")
    g4_jsonl = Path("data/processed/run2_gemma4_v1/run2_firm_verify_gemma4.jsonl")
    out_dir = Path("data/processed/spatial_run2_v1")
    out_dir.mkdir(parents=True, exist_ok=True)

    postal_lookup = load_geonames_postal_lookup("data/external/geonames_dk.zip")
    dst_muns, dst_total = load_statbank_gf12_enterprises(
        "data/external/statbank_GF12_enterprises_2024_coded.csv"
    )

    gem_rows = _load_csv(gem_csv)
    g4_by_id = {r["company_id"]: r for r in _load_csv(g4_csv)}

    enriched_firms: list[dict] = []
    unmapped: list[str] = []
    by_kom: dict[str, list[dict]] = defaultdict(list)

    for r in gem_rows:
        cid = str(r["company_id"])
        g4 = g4_by_id[cid]
        raw_post = str(r.get("postnr") or "").strip()
        postal = raw_post.zfill(4) if raw_post else ""
        geo = postal_lookup.get(postal) if postal else None
        if not geo:
            unmapped.append(f"{cid}:{raw_post}")
            kom_code, kom_name, region_name, lat, lon = "999", "Unknown", "Unknown", None, None
        else:
            kom_code = geo["kommune_code"]
            kom_name = dst_muns.get(kom_code, {}).get("kommune_name_dst", geo["kommune_name"])
            region_name = geo["region_name"]
            lat = geo["lat"]
            lon = geo["lon"]

        rec = {
            "company_id": cid,
            "company_name": r["company_name"],
            "hovedbranche": r["hovedbranche"],
            "postnr": postal,
            "by": r["by"],
            "kommune_code": kom_code,
            "kommune_name": kom_name,
            "region_name": region_name,
            "location_tier": r["location_tier"],
            "urban_hub": r["urban_hub"],
            "lat": lat,
            "lon": lon,
            "derived_domain": r["derived_domain"],
            "in_run1_ai_web": int(r["in_run1_ai_web"]),
            "bge_max_p": float(r["bge_max_p"]),
            "bge_flagged_paras": int(r["bge_flagged_paras"]),
            "bge_ge1": int(r["bge_ai_ge1"]),
            "gemini_checked_paras": int(r["gemini_checked_paras"]),
            "gemini_confirmed_paras": int(r["gemini_confirmed_paras"]),
            "gemini_ge1": int(r["llm_verified_ai_ge1"]),
            "gemini_ge2": int(r["llm_verified_ai_ge2"]),
            "gemma4_checked_paras": int(g4["gemma_checked_paras"]),
            "gemma4_confirmed_paras": int(g4["gemma_confirmed_paras"]),
            "gemma4_ge1": int(g4["llm_verified_ai_ge1"]),
            "gemma4_ge2": int(g4["llm_verified_ai_ge2"]),
        }
        enriched_firms.append(rec)
        if kom_code in dst_muns:
            by_kom[kom_code].append(rec)

    _write_csv(out_dir / "run2_company_municipality_map.csv", enriched_firms)

    totals = {s: sum(f[s] for f in enriched_firms) for s in SPECS}
    mapped_totals = {
        s: sum(f[s] for f in enriched_firms if f["kommune_code"] in dst_muns) for s in SPECS
    }

    # Build 98-municipality LQ table
    lq_rows: list[dict] = []
    for kom_code in sorted(dst_muns.keys()):
        dst = dst_muns[kom_code]
        sub = by_kom.get(kom_code, [])
        ent_m = dst["total_enterprises_dst"]
        tier = (
            Counter(f["location_tier"] for f in sub).most_common(1)[0][0]
            if sub
            else ("urban" if kom_code in {"101", "147", "461", "751", "851"} else "peripheral")
        )
        region = sub[0]["region_name"] if sub else ""
        row = {
            "kommune_code": kom_code,
            "kommune_name": dst["kommune_name_dst"],
            "region_name": region,
            "location_tier": tier,
            "firms_in_sample": len(sub),
            "total_enterprises_dst_2024": ent_m,
            "dst_share_of_dk_pct": round(ent_m / dst_total * 100, 4),
        }
        for s in SPECS:
            n_m = sum(f[s] for f in sub)
            lq = compute_lq(n_m, mapped_totals[s], ent_m, dst_total)
            row[f"ai_firms_{s}"] = n_m
            row[f"lq_{s}"] = round(lq, 4) if lq is not None else None
        row["small_count_flag_gemini_ge1"] = int(0 < row["ai_firms_gemini_ge1"] < 3)
        lq_rows.append(row)

    lq_rows.sort(key=lambda r: (r["ai_firms_gemini_ge1"], r["lq_gemini_ge1"] or 0.0), reverse=True)
    _write_csv(out_dir / "run2_statbank_lq_municipalities.csv", lq_rows)

    # Urban vs. peripheral enterprise denominators from frozen spatial_classification_v1.yaml
    tier_by_kom: dict[str, str] = {}
    cls_yaml = Path("configs/spatial_classification_v1.yaml")
    if cls_yaml.exists():
        tier_by_kom.update(load_spatial_classification(cls_yaml)["tier_by_kommune"])
    for r in lq_rows:
        if r["kommune_code"] not in tier_by_kom:
            tier_by_kom[r["kommune_code"]] = r["location_tier"]

    urban_ent = sum(
        r["total_enterprises_dst_2024"] for r in lq_rows if tier_by_kom[r["kommune_code"]] == "urban"
    )
    periph_ent = sum(
        r["total_enterprises_dst_2024"]
        for r in lq_rows
        if tier_by_kom[r["kommune_code"]] == "peripheral"
    )

    active_codes = [r["kommune_code"] for r in lq_rows if r["ai_firms_gemini_ge1"] > 0]
    lq_by_code = {r["kommune_code"]: r for r in lq_rows}
    base_vec = np.asarray([float(lq_by_code[c]["lq_gemini_ge1"] or 0.0) for c in active_codes])

    spec_rows: list[dict] = []
    for s in SPECS:
        urb_ai = sum(
            r[f"ai_firms_{s}"] for r in lq_rows if tier_by_kom[r["kommune_code"]] == "urban"
        )
        per_ai = sum(
            r[f"ai_firms_{s}"] for r in lq_rows if tier_by_kom[r["kommune_code"]] == "peripheral"
        )
        urb_lq = compute_lq(urb_ai, mapped_totals[s], urban_ent, dst_total)
        per_lq = compute_lq(per_ai, mapped_totals[s], periph_ent, dst_total)
        cand_vec = np.asarray([float(lq_by_code[c][f"lq_{s}"] or 0.0) for c in active_codes])
        pr_r = round(float(pearsonr(base_vec, cand_vec).statistic), 4)
        sp_r = round(float(spearmanr(base_vec, cand_vec).statistic), 4)
        spec_rows.append(
            {
                "spec": s,
                "ai_firms_total": totals[s],
                "ai_firms_mapped": mapped_totals[s],
                "share_of_1109_pct": round(totals[s] / len(enriched_firms) * 100, 1),
                "active_municipalities": sum(1 for r in lq_rows if r[f"ai_firms_{s}"] > 0),
                "mun_lq_gt_1": sum(1 for r in lq_rows if (r[f"lq_{s}"] or 0.0) > 1.0),
                "mun_lq_gt_1_min3": sum(
                    1 for r in lq_rows if (r[f"lq_{s}"] or 0.0) > 1.0 and r[f"ai_firms_{s}"] >= 3
                ),
                "urban_ai_firms": urb_ai,
                "urban_ai_share_pct": round(urb_ai / mapped_totals[s] * 100, 2),
                "urban_lq": round(urb_lq, 3) if urb_lq is not None else None,
                "peripheral_ai_firms": per_ai,
                "peripheral_ai_share_pct": round(per_ai / mapped_totals[s] * 100, 2),
                "peripheral_lq": round(per_lq, 3) if per_lq is not None else None,
                "urban_to_peripheral_ratio": round(urb_lq / per_lq, 2)
                if (urb_lq and per_lq)
                else None,
                "pearson_r_vs_gemini_ge1": pr_r,
                "spearman_rho_vs_gemini_ge1": sp_r,
            }
        )
    _write_csv(out_dir / "run2_spec_comparison.csv", spec_rows)

    top_10 = [
        {
            "kommune_code": r["kommune_code"],
            "kommune_name": r["kommune_name"],
            "location_tier": tier_by_kom[r["kommune_code"]],
            "dst_enterprises": r["total_enterprises_dst_2024"],
            "bge_ge1": r["ai_firms_bge_ge1"],
            "gemini_ge1": r["ai_firms_gemini_ge1"],
            "lq_gemini_ge1": r["lq_gemini_ge1"],
            "gemini_ge2": r["ai_firms_gemini_ge2"],
            "lq_gemini_ge2": r["lq_gemini_ge2"],
            "gemma4_ge1": r["ai_firms_gemma4_ge1"],
            "lq_gemma4_ge1": r["lq_gemma4_ge1"],
            "gemma4_ge2": r["ai_firms_gemma4_ge2"],
            "lq_gemma4_ge2": r["lq_gemma4_ge2"],
        }
        for r in lq_rows[:10]
    ]

    summary = {
        "created_at_utc": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "total_run2_companies": len(enriched_firms),
        "mapped_companies": len(enriched_firms) - len(unmapped),
        "unmapped_companies": unmapped,
        "statbank_table": "GF12 (2024, TOT Industry total)",
        "statbank_total_enterprises_dk": dst_total,
        "urban_dst_enterprises": urban_ent,
        "urban_dst_share_pct": round(urban_ent / dst_total * 100, 2),
        "peripheral_dst_enterprises": periph_ent,
        "peripheral_dst_share_pct": round(periph_ent / dst_total * 100, 2),
        "spec_comparison": spec_rows,
        "top_10_by_gemini_ge1": top_10,
    }
    (out_dir / "run2_spatial_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # Step 3: Export firm-level disagreements (Gemini vs Gemma 4 at >= 1)
    gem_by_cid: dict[str, list[dict]] = defaultdict(list)
    for rec in _load_jsonl(gem_jsonl):
        gem_by_cid[str(rec["company_id"])].append(rec)
    g4_by_cid: dict[str, list[dict]] = defaultdict(list)
    for rec in _load_jsonl(g4_jsonl):
        g4_by_cid[str(rec["company_id"])].append(rec)

    disagree_rows: list[dict] = []
    for f in enriched_firms:
        if f["gemini_ge1"] == f["gemma4_ge1"]:
            continue
        cid = f["company_id"]
        direction = "gemini_only" if f["gemini_ge1"] == 1 else "gemma4_only"
        g_recs = sorted(gem_by_cid[cid], key=lambda x: x["p_bge_logreg_cal"], reverse=True)
        o_recs = sorted(g4_by_cid[cid], key=lambda x: x["p_bge_logreg_cal"], reverse=True)
        disagree_rows.append(
            {
                "company_id": cid,
                "company_name": f["company_name"],
                "hovedbranche": f["hovedbranche"],
                "kommune_name": f["kommune_name"],
                "location_tier": f["location_tier"],
                "derived_domain": f["derived_domain"],
                "disagreement": direction,
                "bge_max_p": f["bge_max_p"],
                "bge_flagged_paras": f["bge_flagged_paras"],
                "gemini_checked": f["gemini_checked_paras"],
                "gemini_confirmed": f["gemini_confirmed_paras"],
                "gemini_rules": "; ".join(f"{r['gemini_rule']}({r['gemini_label']})" for r in g_recs),
                "gemini_rationales": " | ".join(
                    f"[{r['paragraph_id']}:{r['gemini_rule']}] {r.get('rationale', '')}"
                    for r in g_recs
                ),
                "gemma4_checked": f["gemma4_checked_paras"],
                "gemma4_confirmed": f["gemma4_confirmed_paras"],
                "gemma4_rules": "; ".join(f"{r['gemma_rule']}({r['gemma_label']})" for r in o_recs),
                "gemma4_rationales": " | ".join(
                    f"[{r['paragraph_id']}:{r['gemma_rule']}] {r.get('rationale', '')}"
                    for r in o_recs
                ),
                "manual_label": "",
                "manual_note": "",
            }
        )
    disagree_rows.sort(key=lambda r: (r["disagreement"], -r["bge_max_p"]))
    disagree_out = Path("data/processed/run2_gemma4_v1/disagreements_gemini_vs_gemma4_ge1.csv")
    _write_csv(disagree_out, disagree_rows)

    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"\nExported {len(disagree_rows)} disagreements to {disagree_out}")


if __name__ == "__main__":
    main()
