from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from ai_nlp.location import classify_danish_location_tier


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def _nace_group(hovedbranche: str) -> str:
    code = (hovedbranche or "").strip()[:6]
    if code in {"621000", "622000", "582900", "631000", "629000", "639200"}:
        return "it_software"
    if code in {"702000", "711290", "712090", "731190", "732000"}:
        return "consulting_advisory"
    if code in {"721000"}:
        return "rd_science"
    if code.startswith(("26", "28")):
        return "industry_medtech_machinery"
    if code in {"692000", "691000"}:
        return "accounting_legal_contrast"
    if code in {"781000", "782000"}:
        return "staffing_contrast"
    return "other_sectors"


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_splits(
    run1_labeled_jsonl: Path,
    run2_corpus_dir: Path,
    run2_old_tfidf_preds: Path,
    output_dir: Path,
    n_run2_sample: int = 500,
    seed: int = 42,
) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)

    # 1. Load Run 1 human-labeled paragraphs (480)
    r1_rows = _load_jsonl(run1_labeled_jsonl)
    r1_records: list[dict[str, Any]] = []
    r1_cids: set[str] = set()
    r1_audit30_cids: set[str] = set()
    for r in r1_rows:
        cid = str(r["company_id"])
        r1_cids.add(cid)
        in_a30 = bool(r.get("in_manual_review_30", False))
        if in_a30:
            r1_audit30_cids.add(cid)
        r1_records.append(
            {
                "paragraph_id": str(r["paragraph_id"]),
                "company_id": cid,
                "company_name": str(r.get("company_name") or ""),
                "source_run": "run1",
                "in_manual_review_30": in_a30,
                "hovedbranche": "",
                "nace_group": "run1_ai_seed",
                "page_url": str(r.get("page_url") or ""),
                "page_type": str(r.get("page_type") or ""),
                "language": str(r.get("language") or ""),
                "location_tier": str(r.get("location_tier") or "unknown"),
                "has_ai_keyword": bool(r.get("is_keyword_candidate", False)),
                "sample_stratum": str(r.get("sample_stratum") or ""),
                "text": str(r.get("text") or ""),
                "codebook_version": "v1.0",
                "label": str(r.get("label")),
                "codebook_rule": str(r.get("codebook_rule") or ""),
                "substitution_test_note": "",
                "review_status": "human_labeled_run1",
            }
        )

    # 2. Load Run 2 pool & metadata, excluding Run 1 overlapping companies so splits never leak
    companies_raw = json.loads((run2_corpus_dir / "company_corpus.json").read_text(encoding="utf-8"))
    comp_meta = {str(c["company_id"]): c for c in companies_raw if c.get("corpus_eligible")}

    old_p = {}
    if run2_old_tfidf_preds.exists():
        for r in _load_jsonl(run2_old_tfidf_preds):
            old_p[r["paragraph_id"]] = float(r["p_tfidf_logreg"])

    # Bucket Run 2 candidates by (nace_group, type)
    buckets: dict[str, list[dict[str, Any]]] = {}
    for rec in _load_jsonl(run2_corpus_dir / "paragraph_pool_unlabeled.jsonl"):
        cid = str(rec["company_id"])
        if cid in r1_cids:
            continue
        meta = comp_meta.get(cid, {})
        sec = str(meta.get("hovedbranche") or "")
        ng = _nace_group(sec)
        has_kw = bool(rec.get("has_ai_keyword"))
        p_old = old_p.get(rec["paragraph_id"], 0.0)
        postnr = str(meta.get("postnr") or "").strip()
        tier = str(classify_danish_location_tier(postnr)[0]) if postnr else "unknown"

        item = {
            "paragraph_id": str(rec["paragraph_id"]),
            "company_id": cid,
            "company_name": str(rec.get("company_name") or ""),
            "source_run": "run2",
            "in_manual_review_30": False,
            "hovedbranche": sec,
            "nace_group": ng,
            "page_url": str(rec.get("page_url") or ""),
            "page_type": str(rec.get("page_type") or ""),
            "language": str(rec.get("language") or ""),
            "location_tier": tier,
            "has_ai_keyword": has_kw,
            "old_tfidf_logreg_p": round(p_old, 6),
            "text": str(rec.get("text") or ""),
            "codebook_version": "v1.1",
            "label": "",
            "codebook_rule": "",
            "substitution_test_note": "",
            "review_status": "pending_human_review",
        }
        if has_kw:
            key = f"kw::{ng}"
        elif p_old >= 0.50:
            key = f"hardneg::{ng}"
        else:
            key = f"bg::{ng}"
        buckets.setdefault(key, []).append(item)

    # Target quotas summing to 500 Run 2 rows (heavy on hard negatives 0A + stratified by NACE sector)
    quotas: list[tuple[str, int, str]] = [
        # AI keyword candidates across sectors (170)
        ("kw::it_software", 75, "run2_kw_it"),
        ("kw::consulting_advisory", 40, "run2_kw_consulting"),
        ("kw::rd_science", 20, "run2_kw_rd"),
        ("kw::industry_medtech_machinery", 20, "run2_kw_industry"),
        ("kw::accounting_legal_contrast", 10, "run2_kw_accounting"),
        ("kw::staffing_contrast", 5, "run2_kw_staffing"),
        # Hard non-AI negatives (old tfidf__logreg >= 0.50, kw=False) stratified by NACE sector (250)
        ("hardneg::accounting_legal_contrast", 60, "run2_hardneg_accounting"),
        ("hardneg::staffing_contrast", 45, "run2_hardneg_staffing"),
        ("hardneg::industry_medtech_machinery", 55, "run2_hardneg_industry"),
        ("hardneg::consulting_advisory", 40, "run2_hardneg_consulting"),
        ("hardneg::it_software", 30, "run2_hardneg_it"),
        ("hardneg::other_sectors", 20, "run2_hardneg_other"),
        # Random background non-keyword paragraphs (80)
        ("bg::it_software", 20, "run2_bg_it"),
        ("bg::consulting_advisory", 20, "run2_bg_consulting"),
        ("bg::industry_medtech_machinery", 15, "run2_bg_industry"),
        ("bg::accounting_legal_contrast", 10, "run2_bg_accounting"),
        ("bg::staffing_contrast", 5, "run2_bg_staffing"),
        ("bg::other_sectors", 10, "run2_bg_other"),
    ]

    r2_selected: list[dict[str, Any]] = []
    seen_pids: set[str] = set()
    for bkey, target, stratum in quotas:
        pool = [x for x in buckets.get(bkey, []) if x["paragraph_id"] not in seen_pids]
        da = [x for x in pool if x["language"] == "da"]
        en = [x for x in pool if x["language"] == "en"]
        rng.shuffle(da)
        rng.shuffle(en)
        half = target // 2
        chosen = da[:half] + en[: target - half]
        # Top up from remaining pool if one language is short
        if len(chosen) < target:
            chosen_ids = {x["paragraph_id"] for x in chosen}
            extras = [x for x in pool if x["paragraph_id"] not in chosen_ids]
            rng.shuffle(extras)
            chosen.extend(extras[: target - len(chosen)])
        for x in chosen:
            x["sample_stratum"] = stratum
            seen_pids.add(x["paragraph_id"])
            r2_selected.append(x)

    # Save standalone Run 2 human labeling sheet (500 rows)
    r2_df = pd.DataFrame(r2_selected)
    r2_df = r2_df.sort_values(["nace_group", "sample_stratum", "company_id", "paragraph_id"]).reset_index(drop=True)
    r2_sheet_path = output_dir / "run2_labeling_sample_500.csv"
    r2_df.to_csv(r2_sheet_path, index=False, encoding="utf-8")

    # 3. Build fixed, company-grouped train/test split manifest for combined 980 rows
    #    - All Run 1 audit-30 companies are pinned to TEST (never in train)
    #    - Remaining companies split ~72% train / ~28% test grouped by company_id
    #      so overall test size is comfortably larger than n=96 (~260 rows!)
    combined = r1_records + [
        {k: v for k, v in x.items() if k != "old_tfidf_logreg_p"} for x in r2_selected
    ]
    comb_df = pd.DataFrame(combined)

    # Assign company-level stratification key for train/test split
    comp_keys = (
        comb_df.groupby("company_id")
        .agg(
            source_run=("source_run", "first"),
            nace_group=("nace_group", "first"),
            in_a30=("in_manual_review_30", "max"),
        )
        .reset_index()
    )

    test_cids: set[str] = set(r1_audit30_cids)
    # Fixed deterministic 25% of non-audit30 companies stratified by (source_run, nace_group)
    for (_, _), grp in comp_keys[~comp_keys["in_a30"]].groupby(["source_run", "nace_group"]):
        cids = sorted(grp["company_id"].tolist())
        rng.shuffle(cids)
        n_test = max(1, round(len(cids) * 0.25)) if len(cids) >= 4 else 0
        test_cids.update(cids[:n_test])

    comb_df["split"] = np.where(comb_df["company_id"].isin(test_cids), "test", "train")

    # Assign fixed 5-fold StratifiedGroupKFold cv_fold inside TRAIN ONLY (-1 for test)
    train_mask = comb_df["split"] == "train"
    train_df = comb_df[train_mask].copy()
    strat_proxy = train_df["source_run"] + "::" + train_df["nace_group"] + "::" + train_df["has_ai_keyword"].astype(str)
    # Collapse rare proxy levels (<5 unique companies) so StratifiedGroupKFold stays clean
    vc = train_df.groupby(strat_proxy)["company_id"].nunique()
    rare = set(vc[vc < 5].index)
    strat_proxy = strat_proxy.where(~strat_proxy.isin(rare), train_df["source_run"])

    sgkf = StratifiedGroupKFold(n_splits=5)
    comb_df["cv_fold"] = -1
    train_indices = comb_df.index[train_mask].to_numpy()
    for fold, (_, va_pos) in enumerate(sgkf.split(train_df, strat_proxy, train_df["company_id"])):
        comb_df.loc[train_indices[va_pos], "cv_fold"] = fold

    # Verify zero company overlap
    train_cids = set(comb_df[comb_df["split"] == "train"]["company_id"])
    test_cids_actual = set(comb_df[comb_df["split"] == "test"]["company_id"])
    assert len(train_cids & test_cids_actual) == 0, "Company leakage detected!"

    manifest_cols = [
        "paragraph_id",
        "company_id",
        "source_run",
        "in_manual_review_30",
        "hovedbranche",
        "nace_group",
        "language",
        "location_tier",
        "has_ai_keyword",
        "sample_stratum",
        "split",
        "cv_fold",
        "codebook_version",
        "label",
        "codebook_rule",
        "review_status",
    ]
    manifest_csv = output_dir / "combined_split_manifest.csv"
    comb_df[manifest_cols].to_csv(manifest_csv, index=False, encoding="utf-8")

    # Save full combined text + splits JSONL (handy for Colab & local retraining)
    combined_jsonl = output_dir / "combined_paragraphs_with_splits.jsonl"
    with combined_jsonl.open("w", encoding="utf-8") as fh:
        for rec in comb_df.to_dict(orient="records"):
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    summary = {
        "seed": seed,
        "run2_labeling_sample_rows": int(len(r2_df)),
        "run2_sample_strata": dict(Counter(r2_df["sample_stratum"])),
        "run2_sample_nace_groups": dict(Counter(r2_df["nace_group"])),
        "run2_sample_language": dict(Counter(r2_df["language"])),
        "combined_total_rows": int(len(comb_df)),
        "combined_total_companies": int(comb_df["company_id"].nunique()),
        "train_rows": int((comb_df["split"] == "train").sum()),
        "train_companies": int(len(train_cids)),
        "test_rows": int((comb_df["split"] == "test").sum()),
        "test_companies": int(len(test_cids_actual)),
        "test_run1_rows": int(((comb_df["split"] == "test") & (comb_df["source_run"] == "run1")).sum()),
        "test_run2_rows": int(((comb_df["split"] == "test") & (comb_df["source_run"] == "run2")).sum()),
        "train_test_company_overlap": int(len(train_cids & test_cids_actual)),
        "audit30_companies_in_test": int(len(r1_audit30_cids & test_cids_actual)),
        "audit30_companies_in_train": int(len(r1_audit30_cids & train_cids)),
        "cv_fold_counts": {int(k): int(v) for k, v in sorted(comb_df[train_mask]["cv_fold"].value_counts().items())},
        "sha256": {
            "run2_labeling_sample_500.csv": _sha256_file(r2_sheet_path),
            "combined_split_manifest.csv": _sha256_file(manifest_csv),
            "combined_paragraphs_with_splits.jsonl": _sha256_file(combined_jsonl),
        },
    }
    (output_dir / "split_manifest_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Build NACE-stratified Run 2 labeling batch and fixed company-grouped split manifest.")
    parser.add_argument("--run1-labeled", type=Path, default=Path("data/processed/nlp_pilot03_v1/labeled_paragraphs.jsonl"))
    parser.add_argument("--run2-corpus-dir", type=Path, default=Path("data/processed/run2_corpus_v1"))
    parser.add_argument("--run2-old-preds", type=Path, default=Path("data/processed/run2_tfidf_v1/paragraph_predictions_tfidf.jsonl"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/processed/nlp_run2_v1"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    summary = build_splits(
        run1_labeled_jsonl=args.run1_labeled,
        run2_corpus_dir=args.run2_corpus_dir,
        run2_old_tfidf_preds=args.run2_old_preds,
        output_dir=args.output_dir,
        seed=args.seed,
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
