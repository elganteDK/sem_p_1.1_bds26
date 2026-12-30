from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import joblib

from ai_modeling.classifiers import load_representation
from ai_nlp.location import load_company_locations
from ai_web_crawler.freeze_pilot03 import sha256_file


SENSITIVITY_THRESHOLDS: tuple[float, ...] = (0.50, 0.60, 0.70)


def _threshold_tag(t: float) -> str:
    return f"p{int(round(t * 100)):02d}"


def _resolve_model_id(models_dir: Path, explicit_model_id: str | None) -> str:
    if explicit_model_id:
        return explicit_model_id
    eval_report = models_dir / "evaluation" / "evaluation_report.json"
    if eval_report.exists():
        data = json.loads(eval_report.read_text(encoding="utf-8"))
        return str(data["winning_model_id"])
    raise FileNotFoundError(
        f"No --model-id specified and no evaluation report found at {eval_report}. Run evaluate.py first."
    )


def aggregate_firm_classifications(
    *,
    model_id: str | None = None,
    models_dir: str | Path = "data/processed/models_pilot03_v1",
    data_dir: str | Path = "data/processed/nlp_pilot03_v1",
    features_dir: str | Path = "data/processed/features_pilot03_v1",
    frozen_dir: str | Path = "data/processed/pilot-03-frozen-v1",
    locations_csv: str | Path = "data/ai_web.csv",
    output_dir: str | Path = "data/processed/models_pilot03_v1/aggregation",
    threshold: float = 0.5,
    sensitivity_thresholds: tuple[float, ...] = SENSITIVITY_THRESHOLDS,
) -> dict:
    """
    Apply the winning (or specified) model across all offering-page paragraphs in
    `paragraph_pool_unlabeled.jsonl`, and aggregate to firm level (`company_id`):
      - Primary definition (`project.md` Section 4): >= 1 positive paragraph (at `threshold`, default 0.50)
      - Robustness check (`project.md` Section 4):   >= 2 positive paragraphs (at `threshold`, default 0.50)
      - Probability threshold sensitivity:           firm-level >= 1 and >= 2 flags across (0.50, 0.60, 0.70)
    """
    m_dir = Path(models_dir)
    resolved_model_id = _resolve_model_id(m_dir, model_id)
    rep_name, clf_name = resolved_model_id.split("__", 1)

    model_artifact = m_dir / "artifacts" / f"{resolved_model_id}.joblib"
    if not model_artifact.exists():
        raise FileNotFoundError(f"Missing model artifact: {model_artifact}")

    model = joblib.load(model_artifact)
    rep = load_representation(
        rep_name,
        features_dir=features_dir,
        data_dir=data_dir,
        include_pool=True,
    )
    assert rep.X_pool is not None and rep.pool_rows is not None

    probs = model.predict_proba(rep.X_pool)[:, 1]
    preds = (probs >= threshold).astype(int)

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    # Write paragraph-level pool predictions
    para_out_path = out_path / "paragraph_predictions_pool.jsonl"
    by_company: dict[str, list[dict]] = defaultdict(list)

    with para_out_path.open("w", encoding="utf-8") as handle:
        for row, prob, pred in zip(rep.pool_rows, probs, preds):
            cid = str(row["company_id"])
            rec = {
                "paragraph_id": row["paragraph_id"],
                "company_id": cid,
                "page_url": row.get("page_url", ""),
                "page_type": row.get("page_type", ""),
                "language": row.get("language", ""),
                "is_keyword_candidate": bool(row.get("is_keyword_candidate")),
                "y_prob": round(float(prob), 6),
                "y_pred": int(pred),
            }
            handle.write(json.dumps(rec, ensure_ascii=False) + "\n")
            by_company[cid].append(rec)

    # Join frozen company metadata + location tier
    frozen_companies_path = Path(frozen_dir) / "company_corpus_frozen.json"
    frozen_by_id: dict[str, dict] = {}
    if frozen_companies_path.exists():
        frozen_by_id = {
            str(c["company_id"]): c
            for c in json.loads(frozen_companies_path.read_text(encoding="utf-8"))
        }
    locations = load_company_locations(locations_csv)

    company_rows: list[dict] = []
    for cid in sorted(by_company.keys()):
        p_recs = by_company[cid]
        pos_recs = [r for r in p_recs if r["y_pred"] == 1]
        pos_count = len(pos_recs)
        total_p = len(p_recs)
        max_prob = max(r["y_prob"] for r in p_recs)
        loc = locations.get(cid, {})
        f_meta = frozen_by_id.get(cid, {})

        sens_cols: dict[str, int] = {}
        for t in sensitivity_thresholds:
            tag = _threshold_tag(t)
            cnt_t = sum(1 for r in p_recs if r["y_prob"] >= t)
            sens_cols[f"pos_count_{tag}"] = cnt_t
            sens_cols[f"is_ai_ge1_{tag}"] = int(cnt_t >= 1)
            sens_cols[f"is_ai_ge2_{tag}"] = int(cnt_t >= 2)

        company_rows.append(
            {
                "company_id": cid,
                "company_name": f_meta.get("company_name") or "",
                "postal_code": loc.get("postal_code", ""),
                "city": loc.get("city", ""),
                "location_tier": loc.get("location_tier", "unknown"),
                "urban_hub": loc.get("urban_hub", "unknown"),
                "in_manual_review_30": bool(f_meta.get("in_manual_review_30")),
                "model_id": resolved_model_id,
                "offering_paragraphs_total": total_p,
                "positive_paragraphs_count": pos_count,
                "positive_paragraphs_share": round(pos_count / total_p, 4) if total_p else 0.0,
                "max_paragraph_prob": round(float(max_prob), 4),
                "positive_da_count": sum(1 for r in pos_recs if r["language"] == "da"),
                "positive_en_count": sum(1 for r in pos_recs if r["language"] == "en"),
                "is_ai_marketing_ge1": int(pos_count >= 1),
                "is_ai_marketing_ge2": int(pos_count >= 2),
                **sens_cols,
            }
        )

    comp_json_path = out_path / "company_predictions.json"
    comp_csv_path = out_path / "company_predictions.csv"
    comp_json_path.write_text(
        json.dumps(company_rows, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    if company_rows:
        with comp_csv_path.open("w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(company_rows[0].keys()))
            writer.writeheader()
            writer.writerows(company_rows)

    # Regional summary (urban vs peripheral) for both thresholds
    by_tier: dict[str, dict] = {}
    for tier in sorted({r["location_tier"] for r in company_rows}):
        sub = [r for r in company_rows if r["location_tier"] == tier]
        ge1 = sum(r["is_ai_marketing_ge1"] for r in sub)
        ge2 = sum(r["is_ai_marketing_ge2"] for r in sub)
        by_tier[tier] = {
            "companies_total": len(sub),
            "ai_firms_ge1": ge1,
            "ai_rate_ge1": round(ge1 / len(sub), 4) if sub else 0.0,
            "ai_firms_ge2": ge2,
            "ai_rate_ge2": round(ge2 / len(sub), 4) if sub else 0.0,
        }

    total_c = len(company_rows)
    total_ge1 = sum(r["is_ai_marketing_ge1"] for r in company_rows)
    total_ge2 = sum(r["is_ai_marketing_ge2"] for r in company_rows)
    hub_counts_ge1 = Counter(
        r["urban_hub"] for r in company_rows if r["is_ai_marketing_ge1"] == 1
    )

    prob_sensitivity_summary: dict[str, dict] = {}
    for t in sensitivity_thresholds:
        tag = _threshold_tag(t)
        preds_t = probs >= t
        ge1_col = f"is_ai_ge1_{tag}"
        ge2_col = f"is_ai_ge2_{tag}"
        t_ge1 = sum(r[ge1_col] for r in company_rows)
        t_ge2 = sum(r[ge2_col] for r in company_rows)
        tier_t: dict[str, dict] = {}
        for tier in sorted({r["location_tier"] for r in company_rows}):
            sub = [r for r in company_rows if r["location_tier"] == tier]
            s_ge1 = sum(r[ge1_col] for r in sub)
            s_ge2 = sum(r[ge2_col] for r in sub)
            tier_t[tier] = {
                "companies_total": len(sub),
                "ai_firms_ge1": s_ge1,
                "ai_rate_ge1": round(s_ge1 / len(sub), 4) if sub else 0.0,
                "ai_firms_ge2": s_ge2,
                "ai_rate_ge2": round(s_ge2 / len(sub), 4) if sub else 0.0,
            }
        prob_sensitivity_summary[f"{t:.2f}"] = {
            "threshold": round(float(t), 2),
            "tag": tag,
            "paragraphs_predicted_positive": int(preds_t.sum()),
            "paragraphs_positive_rate": round(float(preds_t.mean()), 4) if len(probs) else 0.0,
            "ai_firms_ge1": t_ge1,
            "ai_firms_ge1_rate": round(t_ge1 / total_c, 4) if total_c else 0.0,
            "ai_firms_ge2": t_ge2,
            "ai_firms_ge2_rate": round(t_ge2 / total_c, 4) if total_c else 0.0,
            "agreement_ge1_vs_ge2": (
                round(sum(1 for r in company_rows if r[ge1_col] == r[ge2_col]) / total_c, 4)
                if total_c
                else 0.0
            ),
            "by_location_tier": tier_t,
        }

    summary = {
        "created_at_utc": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "model_id": resolved_model_id,
        "representation": rep_name,
        "classifier": clf_name,
        "paragraph_threshold": threshold,
        "counts": {
            "paragraphs_scored": int(len(preds)),
            "paragraphs_predicted_positive": int(preds.sum()),
            "paragraphs_positive_rate": round(float(preds.mean()), 4),
            "companies_scored": total_c,
            "ai_firms_ge1_primary": total_ge1,
            "ai_firms_ge1_rate": round(total_ge1 / total_c, 4) if total_c else 0.0,
            "ai_firms_ge2_robustness": total_ge2,
            "ai_firms_ge2_rate": round(total_ge2 / total_c, 4) if total_c else 0.0,
            "threshold_agreement_ge1_vs_ge2": round(
                sum(
                    1
                    for r in company_rows
                    if r["is_ai_marketing_ge1"] == r["is_ai_marketing_ge2"]
                )
                / total_c,
                4,
            )
            if total_c
            else 0.0,
        },
        "by_location_tier": by_tier,
        "ai_firms_ge1_by_urban_hub": dict(sorted(hub_counts_ge1.items())),
        "probability_threshold_sensitivity": prob_sensitivity_summary,
        "file_sha256": {
            para_out_path.name: sha256_file(para_out_path),
            comp_json_path.name: sha256_file(comp_json_path),
            comp_csv_path.name: sha256_file(comp_csv_path),
        },
    }
    (out_path / "aggregation_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Apply winning model to full offering-page pool and aggregate to firm level (>=1 vs >=2)."
    )
    parser.add_argument("--model-id", default=None, help="Defaults to winning model from evaluation_report.json")
    parser.add_argument("--models-dir", default="data/processed/models_pilot03_v1")
    parser.add_argument("--data-dir", default="data/processed/nlp_pilot03_v1")
    parser.add_argument("--features-dir", default="data/processed/features_pilot03_v1")
    parser.add_argument("--frozen-dir", default="data/processed/pilot-03-frozen-v1")
    parser.add_argument("--locations-csv", default="data/ai_web.csv")
    parser.add_argument("--output-dir", default="data/processed/models_pilot03_v1/aggregation")
    parser.add_argument("--threshold", type=float, default=0.5)
    args = parser.parse_args()

    summary = aggregate_firm_classifications(
        model_id=args.model_id,
        models_dir=args.models_dir,
        data_dir=args.data_dir,
        features_dir=args.features_dir,
        frozen_dir=args.frozen_dir,
        locations_csv=args.locations_csv,
        output_dir=args.output_dir,
        threshold=args.threshold,
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
