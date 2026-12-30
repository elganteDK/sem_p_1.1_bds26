from __future__ import annotations

import argparse
import csv
import json
import zipfile
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from scipy.stats import pearsonr, spearmanr

from ai_web_crawler.freeze_pilot03 import sha256_file


SENSITIVITY_THRESHOLDS: tuple[float, ...] = (0.50, 0.60, 0.70)
SPOTLIGHT_MUNICIPALITIES: tuple[tuple[str, str], ...] = (
    ("101", "copenhagen"),
    ("751", "aarhus"),
    ("851", "aalborg"),
    ("461", "odense"),
    ("147", "frederiksberg"),
    ("151", "ballerup"),
    ("230", "rudersdal"),
    ("740", "silkeborg"),
)


def _threshold_tag(t: float) -> str:
    return f"p{int(round(t * 100)):02d}"


def _load_pool_probs_by_company(
    pool_preds_jsonl: Path | None,
) -> dict[str, list[float]]:
    by_company: dict[str, list[float]] = defaultdict(list)
    if pool_preds_jsonl is None or not pool_preds_jsonl.exists():
        return by_company
    with pool_preds_jsonl.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            rec = json.loads(line)
            by_company[str(rec["company_id"])].append(float(rec["y_prob"]))
    return by_company


def load_geonames_postal_lookup(
    geonames_zip: str | Path = "data/external/geonames_dk.zip",
) -> dict[str, dict]:
    """Load Danish postal-code -> (kommune_code, kommune_name, region_name, lat, lon)."""
    zip_path = Path(geonames_zip)
    if not zip_path.exists():
        raise FileNotFoundError(f"Missing GeoNames DK lookup: {zip_path}")

    lookup: dict[str, dict] = {}
    with zipfile.ZipFile(zip_path) as zf:
        raw = zf.read("DK.txt").decode("utf-8")
    for line in raw.splitlines():
        parts = line.split("\t")
        if len(parts) < 11:
            continue
        postal = parts[1].strip().zfill(4)
        kommune_code = parts[6].strip().zfill(3)
        if not kommune_code.isdigit():
            continue
        lookup[postal] = {
            "postal_code": postal,
            "postal_city": parts[2].strip(),
            "region_name": parts[3].strip(),
            "kommune_name": parts[5].strip(),
            "kommune_code": kommune_code,
            "lat": float(parts[9]),
            "lon": float(parts[10]),
        }
    return lookup


def load_statbank_gf12_enterprises(
    gf12_csv: str | Path = "data/external/statbank_GF12_enterprises_2024_coded.csv",
) -> tuple[dict[str, dict], int]:
    """
    Load official Statistics Denmark `GF12` (2024, TOT Industry total) enterprise counts
    for Denmark's 98 municipalities. Returns `(by_kommune_code, national_total)`.
    """
    csv_path = Path(gf12_csv)
    if not csv_path.exists():
        raise FileNotFoundError(f"Missing StatBank GF12 CSV: {csv_path}")

    excluded_agg = {"000", "081", "082", "083", "084", "085", "098", "099"}
    municipalities: dict[str, dict] = {}
    national_total = 0

    with csv_path.open("r", encoding="utf-8-sig") as handle:
        header = next(handle)
        if ";" not in header:
            raise ValueError(f"Unexpected delimiter in {csv_path}: {header!r}")
        for line in handle:
            line = line.strip()
            if not line:
                continue
            kom_part, _, _, val_part = line.split(";")
            code, name = kom_part.split(" ", 1)
            count = int(val_part)
            if code == "000":
                national_total = count
                continue
            if len(code) == 3 and code.isdigit() and code not in excluded_agg:
                municipalities[code] = {
                    "kommune_code": code,
                    "kommune_name_dst": name.strip(),
                    "total_enterprises_dst": count,
                }

    if national_total == 0:
        national_total = sum(m["total_enterprises_dst"] for m in municipalities.values())
    return municipalities, national_total


def compute_lq(ai_m: int, ai_total: int, ent_m: int, ent_total: int) -> float | None:
    """
    Location Quotient:
        LQ_m = (ai_m / ai_total) / (ent_m / ent_total)
    Returns `None` if any denominator is zero.
    """
    if ai_total <= 0 or ent_m <= 0 or ent_total <= 0:
        return None
    share_ai = ai_m / ai_total
    share_ent = ent_m / ent_total
    return share_ai / share_ent


def build_spatial_outputs(
    *,
    company_predictions_csv: str | Path = "data/processed/models_pilot03_v1/aggregation/company_predictions.csv",
    pool_predictions_jsonl: str | Path | None = "data/processed/models_pilot03_v1/aggregation/paragraph_predictions_pool.jsonl",
    geonames_zip: str | Path = "data/external/geonames_dk.zip",
    gf12_csv: str | Path = "data/external/statbank_GF12_enterprises_2024_coded.csv",
    output_dir: str | Path = "data/processed/spatial_pilot03_v1",
    sensitivity_thresholds: tuple[float, ...] = SENSITIVITY_THRESHOLDS,
) -> dict:
    """
    Join classified firms (`company_predictions.csv`) to Denmark's 98 municipalities
    and compute:
      1. Sample-only municipality distribution (`company_municipality_map.csv`, `sample_municipality_summary.csv`)
      2. Statistics Denmark `GF12` (2024) Location Quotient table (`statbank_lq_municipalities.csv`)
      3. Firm-level LQ sensitivity across paragraph probability thresholds (`0.50`, `0.60`, `0.70`)
         and paragraph count rules (`>= 1` vs. `>= 2`) (`lq_threshold_sensitivity.csv`).
    """
    preds_path = Path(company_predictions_csv)
    pool_preds_path = Path(pool_predictions_jsonl) if pool_predictions_jsonl else None
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    postal_lookup = load_geonames_postal_lookup(geonames_zip)
    dst_muns, dst_total = load_statbank_gf12_enterprises(gf12_csv)
    pool_probs_by_cid = _load_pool_probs_by_company(pool_preds_path)

    with preds_path.open("r", encoding="utf-8-sig", newline="") as handle:
        firms = list(csv.DictReader(handle))

    enriched_firms: list[dict] = []
    unmapped_postals: list[str] = []
    by_kom_firms: dict[str, list[dict]] = defaultdict(list)

    for row in firms:
        cid = str(row["company_id"])
        postal = str(row.get("postal_code") or "").strip().zfill(4)
        geo = postal_lookup.get(postal)
        if not geo:
            unmapped_postals.append(postal)
            kom_code, kom_name, region_name, lat, lon = "999", "Unknown", "Unknown", None, None
        else:
            kom_code = geo["kommune_code"]
            kom_name = geo["kommune_name"]
            region_name = geo["region_name"]
            lat = geo["lat"]
            lon = geo["lon"]

        dst_info = dst_muns.get(kom_code, {})
        sens_flags: dict[str, int] = {}
        for t in sensitivity_thresholds:
            tag = _threshold_tag(t)
            cnt_col = f"pos_count_{tag}"
            ge1_col = f"is_ai_ge1_{tag}"
            ge2_col = f"is_ai_ge2_{tag}"
            if ge1_col in row and ge2_col in row:
                cnt_val = int(row.get(cnt_col, 0))
                ge1_val = int(row[ge1_col])
                ge2_val = int(row[ge2_col])
            elif cid in pool_probs_by_cid:
                cnt_val = sum(1 for p in pool_probs_by_cid[cid] if p >= t)
                ge1_val = int(cnt_val >= 1)
                ge2_val = int(cnt_val >= 2)
            elif abs(t - 0.50) < 1e-6:
                cnt_val = int(row["positive_paragraphs_count"])
                ge1_val = int(row["is_ai_marketing_ge1"])
                ge2_val = int(row["is_ai_marketing_ge2"])
            else:
                # Fallback if neither multi-threshold columns nor pool predictions exist
                max_p = float(row.get("max_paragraph_prob") or 0.0)
                ge1_val = int(int(row["is_ai_marketing_ge1"]) == 1 and max_p >= t)
                ge2_val = int(int(row["is_ai_marketing_ge2"]) == 1 and max_p >= t)
                cnt_val = 2 if ge2_val else ge1_val
            sens_flags[cnt_col] = cnt_val
            sens_flags[ge1_col] = ge1_val
            sens_flags[ge2_col] = ge2_val

        enriched = {
            **row,
            "postal_code": postal,
            "kommune_code": kom_code,
            "kommune_name": dst_info.get("kommune_name_dst", kom_name),
            "region_name": region_name,
            "lat": lat,
            "lon": lon,
            "is_ai_marketing_ge1": int(row["is_ai_marketing_ge1"]),
            "is_ai_marketing_ge2": int(row["is_ai_marketing_ge2"]),
            "positive_paragraphs_count": int(row["positive_paragraphs_count"]),
            "offering_paragraphs_total": int(row["offering_paragraphs_total"]),
            **sens_flags,
        }
        enriched_firms.append(enriched)
        by_kom_firms[kom_code].append(enriched)

    if unmapped_postals:
        raise ValueError(f"Unmapped Danish postal codes: {sorted(set(unmapped_postals))}")

    total_scored = len(enriched_firms)
    total_ge1 = sum(r["is_ai_marketing_ge1"] for r in enriched_firms)
    total_ge2 = sum(r["is_ai_marketing_ge2"] for r in enriched_firms)
    totals_by_spec: dict[tuple[str, str], int] = {}
    for t in sensitivity_thresholds:
        tag = _threshold_tag(t)
        for rule_key in ("ge1", "ge2"):
            totals_by_spec[(tag, rule_key)] = sum(
                r[f"is_ai_{rule_key}_{tag}"] for r in enriched_firms
            )

    # Save enriched firm table
    firm_out = out_path / "company_municipality_map.csv"
    with firm_out.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(enriched_firms[0].keys()))
        writer.writeheader()
        writer.writerows(enriched_firms)

    # Build full 98-municipality table combining sample counts + StatBank GF12 LQ
    lq_rows: list[dict] = []
    sample_only_rows: list[dict] = []

    for kom_code in sorted(dst_muns.keys()):
        dst = dst_muns[kom_code]
        sub = by_kom_firms.get(kom_code, [])
        n_scored = len(sub)
        n_ge1 = sum(r["is_ai_marketing_ge1"] for r in sub)
        n_ge2 = sum(r["is_ai_marketing_ge2"] for r in sub)
        ent_m = dst["total_enterprises_dst"]
        tier = Counter(r["location_tier"] for r in sub).most_common(1)[0][0] if sub else (
            "urban" if kom_code in {"101", "147", "461", "751", "851"} else "peripheral"
        )
        region = sub[0]["region_name"] if sub else ""

        lq_ge1 = compute_lq(n_ge1, total_ge1, ent_m, dst_total)
        lq_ge2 = compute_lq(n_ge2, total_ge2, ent_m, dst_total)
        ai_per_10k_ge1 = (n_ge1 / ent_m * 10000.0) if ent_m > 0 else 0.0
        ai_per_10k_ge2 = (n_ge2 / ent_m * 10000.0) if ent_m > 0 else 0.0

        extra_lq_cols: dict[str, int | float | None] = {}
        for t in sensitivity_thresholds:
            tag = _threshold_tag(t)
            for rule_key in ("ge1", "ge2"):
                n_m = sum(r[f"is_ai_{rule_key}_{tag}"] for r in sub)
                tot_dk = totals_by_spec[(tag, rule_key)]
                lq_val = compute_lq(n_m, tot_dk, ent_m, dst_total)
                extra_lq_cols[f"ai_firms_{rule_key}_{tag}"] = n_m
                extra_lq_cols[f"lq_statbank_{rule_key}_{tag}"] = (
                    round(lq_val, 4) if lq_val is not None else None
                )

        row = {
            "kommune_code": kom_code,
            "kommune_name": dst["kommune_name_dst"],
            "region_name": region,
            "location_tier": tier,
            "firms_in_sample": n_scored,
            "ai_firms_ge1": n_ge1,
            "ai_firms_ge2": n_ge2,
            "ai_share_of_dk_ge1_pct": round(n_ge1 / total_ge1 * 100, 4) if total_ge1 else 0.0,
            "ai_share_of_dk_ge2_pct": round(n_ge2 / total_ge2 * 100, 4) if total_ge2 else 0.0,
            "within_sample_ai_rate_ge1": round(n_ge1 / n_scored, 4) if n_scored else None,
            "total_enterprises_dst_2024": ent_m,
            "dst_share_of_dk_pct": round(ent_m / dst_total * 100, 4) if dst_total else 0.0,
            "ai_per_10k_enterprises_ge1": round(ai_per_10k_ge1, 3),
            "ai_per_10k_enterprises_ge2": round(ai_per_10k_ge2, 3),
            "lq_statbank_ge1": round(lq_ge1, 4) if lq_ge1 is not None else None,
            "lq_statbank_ge2": round(lq_ge2, 4) if lq_ge2 is not None else None,
            "small_count_flag_ge1": int(0 < n_ge1 < 3),
            **extra_lq_cols,
        }
        lq_rows.append(row)
        if n_scored > 0:
            sample_only_rows.append(
                {
                    "kommune_code": kom_code,
                    "kommune_name": dst["kommune_name_dst"],
                    "region_name": region,
                    "location_tier": tier,
                    "firms_in_sample": n_scored,
                    "ai_firms_ge1": n_ge1,
                    "ai_firms_ge2": n_ge2,
                    "ai_share_of_dk_ge1_pct": row["ai_share_of_dk_ge1_pct"],
                    "ai_share_of_dk_ge2_pct": row["ai_share_of_dk_ge2_pct"],
                    "within_sample_ai_rate_ge1": row["within_sample_ai_rate_ge1"],
                    "within_sample_ai_rate_ge2": round(n_ge2 / n_scored, 4) if n_scored else None,
                    "mean_max_prob": round(
                        sum(float(r["max_paragraph_prob"]) for r in sub) / n_scored, 4
                    ),
                }
            )

    sample_only_rows.sort(key=lambda r: (r["ai_firms_ge1"], r["firms_in_sample"]), reverse=True)
    lq_rows.sort(key=lambda r: (r["lq_statbank_ge1"] or 0.0, r["ai_firms_ge1"]), reverse=True)

    sample_out = out_path / "sample_municipality_summary.csv"
    with sample_out.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(sample_only_rows[0].keys()))
        writer.writeheader()
        writer.writerows(sample_only_rows)

    lq_out = out_path / "statbank_lq_municipalities.csv"
    with lq_out.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(lq_rows[0].keys()))
        writer.writeheader()
        writer.writerows(lq_rows)

    # Regional (urban vs peripheral) LQ
    urban_ai_ge1 = sum(r["ai_firms_ge1"] for r in lq_rows if r["location_tier"] == "urban")
    periph_ai_ge1 = sum(r["ai_firms_ge1"] for r in lq_rows if r["location_tier"] == "peripheral")
    urban_ent = sum(r["total_enterprises_dst_2024"] for r in lq_rows if r["location_tier"] == "urban")
    periph_ent = sum(r["total_enterprises_dst_2024"] for r in lq_rows if r["location_tier"] == "peripheral")

    # Build firm-level LQ sensitivity table across (0.50, 0.60, 0.70) x (>=1, >=2)
    lq_by_code = {r["kommune_code"]: r for r in lq_rows}
    active_baseline_codes = [
        r["kommune_code"] for r in lq_rows if r["ai_firms_ge1"] > 0 and r["lq_statbank_ge1"] is not None
    ]
    baseline_vec = np.asarray(
        [float(lq_by_code[c]["lq_statbank_ge1"]) for c in active_baseline_codes], dtype=float
    )

    sens_rows: list[dict] = []
    for t in sensitivity_thresholds:
        tag = _threshold_tag(t)
        for rule_key, rule_label in (("ge1", ">= 1"), ("ge2", ">= 2")):
            cnt_col = f"ai_firms_{rule_key}_{tag}"
            lq_col = f"lq_statbank_{rule_key}_{tag}"
            tot_ai = totals_by_spec[(tag, rule_key)]
            urb_ai = sum(r[cnt_col] for r in lq_rows if r["location_tier"] == "urban")
            per_ai = sum(r[cnt_col] for r in lq_rows if r["location_tier"] == "peripheral")
            urb_lq = compute_lq(urb_ai, tot_ai, urban_ent, dst_total)
            per_lq = compute_lq(per_ai, tot_ai, periph_ent, dst_total)
            ratio_up = (urb_lq / per_lq) if (urb_lq is not None and per_lq and per_lq > 0) else None

            pearson_val: float | None = None
            spearman_val: float | None = None
            if tot_ai > 0 and len(active_baseline_codes) >= 3:
                cand_vec = np.asarray(
                    [float(lq_by_code[c][lq_col] or 0.0) for c in active_baseline_codes],
                    dtype=float,
                )
                if np.std(baseline_vec) > 0 and np.std(cand_vec) > 0:
                    pearson_val = round(float(pearsonr(baseline_vec, cand_vec).statistic), 4)
                    spearman_val = round(float(spearmanr(baseline_vec, cand_vec).statistic), 4)

            spotlight_cols: dict[str, float | int | None] = {}
            for k_code, k_slug in SPOTLIGHT_MUNICIPALITIES:
                k_row = lq_by_code.get(k_code)
                spotlight_cols[f"{k_slug}_n"] = int(k_row[cnt_col]) if k_row else 0
                spotlight_cols[f"{k_slug}_lq"] = k_row[lq_col] if k_row else None

            sens_rows.append(
                {
                    "spec_id": f"{tag}_{rule_key}",
                    "paragraph_threshold": round(float(t), 2),
                    "firm_rule": rule_label,
                    "ai_firms_total": tot_ai,
                    "within_sample_ai_rate": round(tot_ai / total_scored, 4) if total_scored else 0.0,
                    "municipalities_with_ai_firms": sum(1 for r in lq_rows if r[cnt_col] > 0),
                    "municipalities_lq_gt_1": sum(
                        1 for r in lq_rows if (r[lq_col] or 0.0) > 1.0
                    ),
                    "municipalities_lq_gt_1_min3firms": sum(
                        1 for r in lq_rows if (r[lq_col] or 0.0) > 1.0 and r[cnt_col] >= 3
                    ),
                    "urban_ai_firms": urb_ai,
                    "urban_ai_share_pct": round(urb_ai / tot_ai * 100, 2) if tot_ai else 0.0,
                    "urban_lq": round(urb_lq, 3) if urb_lq is not None else None,
                    "peripheral_ai_firms": per_ai,
                    "peripheral_ai_share_pct": round(per_ai / tot_ai * 100, 2) if tot_ai else 0.0,
                    "peripheral_lq": round(per_lq, 3) if per_lq is not None else None,
                    "urban_to_peripheral_lq_ratio": round(ratio_up, 2) if ratio_up is not None else None,
                    "pearson_r_vs_p50_ge1": pearson_val,
                    "spearman_rho_vs_p50_ge1": spearman_val,
                    **spotlight_cols,
                }
            )

    sens_out = out_path / "lq_threshold_sensitivity.csv"
    with sens_out.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(sens_rows[0].keys()))
        writer.writeheader()
        writer.writerows(sens_rows)

    summary = {
        "created_at_utc": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "sources": {
            "company_predictions": preds_path.as_posix(),
            "postal_lookup": Path(geonames_zip).as_posix(),
            "statbank_table": "GF12 (2024, TOT Industry total)",
            "statbank_total_enterprises_dk": dst_total,
        },
        "counts": {
            "municipalities_in_denmark": len(dst_muns),
            "municipalities_with_sample_firms": len(sample_only_rows),
            "municipalities_with_ai_firms_ge1": sum(1 for r in lq_rows if r["ai_firms_ge1"] > 0),
            "municipalities_with_ai_firms_ge2": sum(1 for r in lq_rows if r["ai_firms_ge2"] > 0),
            "municipalities_lq_gt_1_ge1": sum(
                1 for r in lq_rows if (r["lq_statbank_ge1"] or 0.0) > 1.0
            ),
            "municipalities_lq_gt_1_ge1_min3firms": sum(
                1 for r in lq_rows if (r["lq_statbank_ge1"] or 0.0) > 1.0 and r["ai_firms_ge1"] >= 3
            ),
            "firms_total_mapped": total_scored,
            "ai_firms_ge1_total": total_ge1,
            "ai_firms_ge2_total": total_ge2,
            "unmapped_postal_codes": len(unmapped_postals),
        },
        "urban_vs_peripheral_lq_ge1": {
            "urban_ai_firms": urban_ai_ge1,
            "urban_ai_share_pct": round(urban_ai_ge1 / total_ge1 * 100, 2),
            "urban_dst_enterprises": urban_ent,
            "urban_dst_share_pct": round(urban_ent / dst_total * 100, 2),
            "urban_lq": round(compute_lq(urban_ai_ge1, total_ge1, urban_ent, dst_total) or 0.0, 3),
            "peripheral_ai_firms": periph_ai_ge1,
            "peripheral_ai_share_pct": round(periph_ai_ge1 / total_ge1 * 100, 2),
            "peripheral_dst_enterprises": periph_ent,
            "peripheral_dst_share_pct": round(periph_ent / dst_total * 100, 2),
            "peripheral_lq": round(compute_lq(periph_ai_ge1, total_ge1, periph_ent, dst_total) or 0.0, 3),
        },
        "top_10_by_ai_count_ge1": [
            {
                "kommune_name": r["kommune_name"],
                "ai_firms_ge1": r["ai_firms_ge1"],
                "dst_enterprises": r["total_enterprises_dst_2024"],
                "lq_ge1": r["lq_statbank_ge1"],
            }
            for r in sorted(lq_rows, key=lambda x: x["ai_firms_ge1"], reverse=True)[:10]
        ],
        "threshold_sensitivity": sens_rows,
        "file_sha256": {
            firm_out.name: sha256_file(firm_out),
            sample_out.name: sha256_file(sample_out),
            lq_out.name: sha256_file(lq_out),
            sens_out.name: sha256_file(sens_out),
        },
    }
    (out_path / "spatial_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build Denmark municipality mapping & StatBank GF12 Location Quotient outputs."
    )
    parser.add_argument(
        "--predictions",
        default="data/processed/models_pilot03_v1/aggregation/company_predictions.csv",
    )
    parser.add_argument("--output-dir", default="data/processed/spatial_pilot03_v1")
    args = parser.parse_args()
    summary = build_spatial_outputs(
        company_predictions_csv=args.predictions,
        output_dir=args.output_dir,
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
