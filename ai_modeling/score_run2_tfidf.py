from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from ai_modeling.representations.tfidf import preprocess_for_tfidf
from ai_nlp.location import classify_danish_location_tier
from pipeline.common import atomic_write_csv, atomic_write_json, atomic_write_jsonl


def score_corpus_tfidf_v3(
    *,
    pool_jsonl: Path,
    rf_v3_artifact: Path,
    logreg_v3_artifact: Path,
    rf_threshold: float = 0.176246,
    logreg_threshold: float = 0.210198,
    output_dir: Path,
    company_corpus_json: Path | None = None,
) -> dict[str, Any]:
    """Score an unlabeled paragraph pool with the FIXED retrained v3 TF-IDF Pipeline models.

    Writes isolated outputs under ``output_dir`` without mutating historical ``data/processed/run2_tfidf_v1``.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    company_meta: dict[str, dict[str, Any]] = {}
    if company_corpus_json is not None and company_corpus_json.exists():
        companies_raw = json.loads(company_corpus_json.read_text(encoding="utf-8"))
        company_meta = {
            str(c["company_id"]): c
            for c in companies_raw
            if c.get("corpus_eligible", True)
        }

    rows: list[dict[str, Any]] = []
    texts: list[str] = []
    with pool_jsonl.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            rec = json.loads(line)
            rows.append(rec)
            texts.append(preprocess_for_tfidf(rec.get("text", ""), language=rec.get("language")))

    rf_model = joblib.load(rf_v3_artifact)
    lr_model = joblib.load(logreg_v3_artifact)
    p_rf = rf_model.predict_proba(texts)[:, 1]
    p_lr = lr_model.predict_proba(texts)[:, 1]

    para_rows: list[dict[str, Any]] = []
    by_company: dict[str, list[tuple[dict[str, Any], float, float]]] = defaultdict(list)
    for rec, pl, pr in zip(rows, p_lr, p_rf):
        cid = str(rec["company_id"])
        kw = bool(rec.get("has_ai_keyword"))
        pl_f = float(pl)
        pr_f = float(pr)
        by_company[cid].append((rec, pl_f, pr_f))
        para_rows.append(
            {
                "paragraph_id": rec["paragraph_id"],
                "company_id": cid,
                "language": rec.get("language", ""),
                "has_ai_keyword": kw,
                "p_tfidf_rf_v3_cal": round(pr_f, 6),
                "p_tfidf_rf_v3_gated": round(pr_f if kw else 0.0, 6),
                "p_tfidf_logreg_v3_cal": round(pl_f, 6),
                "p_tfidf_logreg_v3_gated": round(pl_f if kw else 0.0, 6),
            }
        )

    para_out = output_dir / "paragraph_predictions_tfidf_v3.jsonl"
    atomic_write_jsonl(para_out, para_rows)

    company_rows: list[dict[str, Any]] = []
    for cid in sorted(by_company.keys()):
        items = by_company[cid]
        first = items[0][0]
        meta = company_meta.get(cid, first)
        pls = np.array([x[1] for x in items], dtype=np.float64)
        prs = np.array([x[2] for x in items], dtype=np.float64)
        kws = np.array([bool(x[0].get("has_ai_keyword")) for x in items], dtype=bool)
        pls_gated = np.where(kws, pls, 0.0)
        prs_gated = np.where(kws, prs, 0.0)
        postnr = str(meta.get("postnr") or first.get("postnr") or "").strip()

        rf_gated_pos = int((prs_gated >= rf_threshold).sum())
        rf_raw_pos = int((prs >= rf_threshold).sum())
        lr_gated_pos = int((pls_gated >= logreg_threshold).sum())
        lr_raw_pos = int((pls >= logreg_threshold).sum())

        company_rows.append(
            {
                "company_id": cid,
                "company_name": meta.get("company_name", first.get("company_name", "")),
                "hovedbranche": meta.get("hovedbranche", first.get("hovedbranche", "")),
                "postnr": postnr,
                "by": meta.get("by", first.get("by", "")),
                "derived_domain": meta.get("derived_domain", first.get("derived_domain", "")),
                "in_run1_ai_web": int(bool(meta.get("in_run1_ai_web", first.get("in_run1_ai_web", False)))),
                "total_paragraphs": len(items),
                "kw_candidate_paragraphs": int(kws.sum()),
                "rf_v3_max_p_gated": round(float(prs_gated.max()), 6),
                "rf_v3_pos_gated": rf_gated_pos,
                "rf_v3_gated_ge1": int(rf_gated_pos >= 1),
                "rf_v3_gated_ge2": int(rf_gated_pos >= 2),
                "rf_v3_raw_ge1": int(rf_raw_pos >= 1),
                "logreg_v3_max_p_gated": round(float(pls_gated.max()), 6),
                "logreg_v3_pos_gated": lr_gated_pos,
                "logreg_v3_gated_ge1": int(lr_gated_pos >= 1),
                "logreg_v3_gated_ge2": int(lr_gated_pos >= 2),
                "logreg_v3_raw_ge1": int(lr_raw_pos >= 1),
            }
        )

    comp_out = output_dir / "company_predictions_tfidf_v3.csv"
    atomic_write_csv(comp_out, company_rows)

    summary: dict[str, Any] = {
        "created_at_utc": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "model_family": "tfidf_v3_retrained",
        "primary_spec": "tfidf_rf_v3_kw_gated",
        "rf_v3_artifact": rf_v3_artifact.as_posix(),
        "rf_v3_sha256": _sha256_file(rf_v3_artifact),
        "rf_v3_oof_threshold": rf_threshold,
        "logreg_v3_artifact": logreg_v3_artifact.as_posix(),
        "logreg_v3_sha256": _sha256_file(logreg_v3_artifact),
        "logreg_v3_oof_threshold": logreg_threshold,
        "total_paragraphs_scored": len(rows),
        "total_companies_scored": len(company_rows),
        "firm_level_counts": {
            "rf_v3_gated_ge1": sum(r["rf_v3_gated_ge1"] for r in company_rows),
            "rf_v3_gated_ge2": sum(r["rf_v3_gated_ge2"] for r in company_rows),
            "rf_v3_raw_ge1": sum(r["rf_v3_raw_ge1"] for r in company_rows),
            "logreg_v3_gated_ge1": sum(r["logreg_v3_gated_ge1"] for r in company_rows),
            "logreg_v3_gated_ge2": sum(r["logreg_v3_gated_ge2"] for r in company_rows),
            "logreg_v3_raw_ge1": sum(r["logreg_v3_raw_ge1"] for r in company_rows),
        },
        "sha256": {
            para_out.name: _sha256_file(para_out),
            comp_out.name: _sha256_file(comp_out),
        },
    }
    atomic_write_json(output_dir / "tfidf_v3_run_summary.json", summary)
    return summary


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def score_run2_tfidf(
    corpus_dir: Path,
    tfidf_vectorizer_path: Path,
    logreg_model_path: Path,
    rf_model_path: Path,
    output_dir: Path,
) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)

    companies_raw = json.loads((corpus_dir / "company_corpus.json").read_text(encoding="utf-8"))
    company_meta = {
        str(c["company_id"]): c
        for c in companies_raw
        if c.get("corpus_eligible")
    }

    rows: list[dict[str, Any]] = []
    texts: list[str] = []
    with (corpus_dir / "paragraph_pool_unlabeled.jsonl").open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            rec = json.loads(line)
            rows.append(rec)
            texts.append(preprocess_for_tfidf(rec.get("text", ""), language=rec.get("language")))

    vectorizer = joblib.load(tfidf_vectorizer_path)
    logreg = joblib.load(logreg_model_path)
    rf = joblib.load(rf_model_path)

    X = vectorizer.transform(texts)
    p_logreg = logreg.predict_proba(X)[:, 1]
    p_rf = rf.predict_proba(X)[:, 1]

    # Save compact paragraph predictions
    para_out = output_dir / "paragraph_predictions_tfidf.jsonl"
    with para_out.open("w", encoding="utf-8") as fh:
        for rec, pl, pr in zip(rows, p_logreg, p_rf):
            fh.write(
                json.dumps(
                    {
                        "paragraph_id": rec["paragraph_id"],
                        "company_id": rec["company_id"],
                        "language": rec["language"],
                        "has_ai_keyword": bool(rec.get("has_ai_keyword")),
                        "p_tfidf_logreg": round(float(pl), 6),
                        "p_tfidf_rf": round(float(pr), 6),
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )

    # Aggregate to firm level
    by_company: dict[str, list[tuple[dict[str, Any], float, float]]] = defaultdict(list)
    for rec, pl, pr in zip(rows, p_logreg, p_rf):
        by_company[str(rec["company_id"])].append((rec, float(pl), float(pr)))

    company_rows: list[dict[str, Any]] = []
    for cid in sorted(by_company.keys()):
        items = by_company[cid]
        meta = company_meta.get(cid, {})
        pls = np.array([x[1] for x in items], dtype=np.float64)
        prs = np.array([x[2] for x in items], dtype=np.float64)
        kw_count = sum(1 for x in items if x[0].get("has_ai_keyword"))
        postnr = str(meta.get("postnr") or "").strip()
        tier = classify_danish_location_tier(postnr) if postnr else "unknown"

        company_rows.append(
            {
                "company_id": cid,
                "company_name": meta.get("company_name", items[0][0].get("company_name", "")),
                "hovedbranche": meta.get("hovedbranche", ""),
                "postnr": postnr,
                "by": meta.get("by", ""),
                "location_tier": tier,
                "derived_domain": meta.get("derived_domain", ""),
                "in_run1_ai_web": int(bool(meta.get("in_run1_ai_web", False))),
                "total_paragraphs": len(items),
                "kw_candidate_paragraphs": kw_count,
                "logreg_max_p": round(float(pls.max()), 6),
                "logreg_pos_p50": int((pls >= 0.50).sum()),
                "logreg_pos_p60": int((pls >= 0.60).sum()),
                "logreg_pos_p70": int((pls >= 0.70).sum()),
                "logreg_ai_p50_ge1": int((pls >= 0.50).sum() >= 1),
                "logreg_ai_p50_ge2": int((pls >= 0.50).sum() >= 2),
                "logreg_ai_p60_ge1": int((pls >= 0.60).sum() >= 1),
                "logreg_ai_p60_ge2": int((pls >= 0.60).sum() >= 2),
                "logreg_ai_p70_ge1": int((pls >= 0.70).sum() >= 1),
                "rf_max_p": round(float(prs.max()), 6),
                "rf_pos_p50": int((prs >= 0.50).sum()),
                "rf_ai_p50_ge1": int((prs >= 0.50).sum() >= 1),
                "rf_ai_p50_ge2": int((prs >= 0.50).sum() >= 2),
            }
        )

    comp_df = pd.DataFrame(company_rows)
    comp_out = output_dir / "company_predictions_tfidf.csv"
    comp_df.to_csv(comp_out, index=False, encoding="utf-8")

    # Sector summary (top 20 by total companies)
    sector_stats = []
    for sector, grp in comp_df.groupby("hovedbranche"):
        sector_stats.append(
            {
                "hovedbranche": sector,
                "companies": int(len(grp)),
                "logreg_p50_ge1": int(grp["logreg_ai_p50_ge1"].sum()),
                "logreg_p50_ge1_pct": round(float(grp["logreg_ai_p50_ge1"].mean() * 100), 1),
                "logreg_p50_ge2": int(grp["logreg_ai_p50_ge2"].sum()),
                "logreg_p60_ge1": int(grp["logreg_ai_p60_ge1"].sum()),
                "rf_p50_ge1": int(grp["rf_ai_p50_ge1"].sum()),
            }
        )
    sector_stats.sort(key=lambda d: (-d["companies"], d["hovedbranche"]))

    tier_stats = {}
    for tier, grp in comp_df.groupby("location_tier"):
        tier_stats[str(tier)] = {
            "companies": int(len(grp)),
            "logreg_p50_ge1": int(grp["logreg_ai_p50_ge1"].sum()),
            "logreg_p50_ge1_pct": round(float(grp["logreg_ai_p50_ge1"].mean() * 100), 1),
            "logreg_p50_ge2": int(grp["logreg_ai_p50_ge2"].sum()),
            "rf_p50_ge1": int(grp["rf_ai_p50_ge1"].sum()),
        }

    summary: dict[str, Any] = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "total_paragraphs_scored": len(rows),
        "total_companies_scored": len(comp_df),
        "tfidf_logreg_pos_paragraphs_p50": int((p_logreg >= 0.50).sum()),
        "tfidf_logreg_pos_paragraphs_p50_pct": round(float((p_logreg >= 0.50).mean() * 100), 2),
        "tfidf_rf_pos_paragraphs_p50": int((p_rf >= 0.50).sum()),
        "tfidf_rf_pos_paragraphs_p50_pct": round(float((p_rf >= 0.50).mean() * 100), 2),
        "firm_level_counts": {
            "logreg_p50_ge1": int(comp_df["logreg_ai_p50_ge1"].sum()),
            "logreg_p50_ge2": int(comp_df["logreg_ai_p50_ge2"].sum()),
            "logreg_p60_ge1": int(comp_df["logreg_ai_p60_ge1"].sum()),
            "logreg_p60_ge2": int(comp_df["logreg_ai_p60_ge2"].sum()),
            "logreg_p70_ge1": int(comp_df["logreg_ai_p70_ge1"].sum()),
            "rf_p50_ge1": int(comp_df["rf_ai_p50_ge1"].sum()),
            "rf_p50_ge2": int(comp_df["rf_ai_p50_ge2"].sum()),
        },
        "location_tier_breakdown": tier_stats,
        "sector_breakdown_top20": sector_stats[:20],
        "sha256": {
            "paragraph_predictions_tfidf.jsonl": _sha256_file(para_out),
            "company_predictions_tfidf.csv": _sha256_file(comp_out),
        },
    }
    (output_dir / "tfidf_run2_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Score Run 2 paragraph pool with frozen Run 1 TF-IDF models.")
    parser.add_argument("--corpus-dir", type=Path, default=Path("data/processed/run2_corpus_v1"))
    parser.add_argument(
        "--vectorizer",
        type=Path,
        default=Path("data/processed/features_pilot03_v1/tfidf/tfidf_vectorizer.joblib"),
    )
    parser.add_argument(
        "--logreg-model",
        type=Path,
        default=Path("data/processed/models_pilot03_v1/artifacts/tfidf__logreg.joblib"),
    )
    parser.add_argument(
        "--rf-model",
        type=Path,
        default=Path("data/processed/models_pilot03_v1/artifacts/tfidf__rf.joblib"),
    )
    parser.add_argument("--output-dir", type=Path, default=Path("data/processed/run2_tfidf_v1"))
    args = parser.parse_args()

    summary = score_run2_tfidf(
        corpus_dir=args.corpus_dir,
        tfidf_vectorizer_path=args.vectorizer,
        logreg_model_path=args.logreg_model,
        rf_model_path=args.rf_model,
        output_dir=args.output_dir,
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
