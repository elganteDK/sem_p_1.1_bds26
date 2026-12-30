from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline

from ai_modeling.representations.tfidf import preprocess_for_tfidf
from ai_nlp.location import classify_danish_location_tier


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def _make_tfidf_vectorizer() -> TfidfVectorizer:
    return TfidfVectorizer(
        ngram_range=(1, 2),
        sublinear_tf=True,
        min_df=2,
        max_df=0.95,
        token_pattern=r"(?u)\S+",
    )


def _eval_metrics(y_true: np.ndarray, probs: np.ndarray, threshold: float = 0.50) -> dict[str, Any]:
    preds = (probs >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, preds, labels=[0, 1]).ravel()
    return {
        "precision": round(float(precision_score(y_true, preds, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, preds, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, preds, zero_division=0)), 4),
        "pr_auc": round(float(average_precision_score(y_true, probs)), 4),
        "brier": round(float(brier_score_loss(y_true, probs)), 4),
        "log_loss": round(float(log_loss(y_true, np.clip(probs, 1e-6, 1 - 1e-6))), 4),
        "tp": int(tp),
        "fp": int(fp),
        "fn": int(fn),
        "tn": int(tn),
    }


def _build_run2_labeling_sample(
    run2_corpus_dir: Path,
    run2_tfidf_preds_path: Path,
    output_csv: Path,
    seed: int = 42,
) -> dict[str, Any]:
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)

    companies = json.loads((run2_corpus_dir / "company_corpus.json").read_text(encoding="utf-8"))
    comp_meta = {str(c["company_id"]): c for c in companies if c.get("corpus_eligible")}

    old_p = {}
    if run2_tfidf_preds_path.exists():
        for r in _load_jsonl(run2_tfidf_preds_path):
            old_p[r["paragraph_id"]] = float(r["p_tfidf_logreg"])

    kw_it_rd: list[dict[str, Any]] = []
    hard_neg_contrast: list[dict[str, Any]] = []
    bg_non_kw: list[dict[str, Any]] = []

    it_prefixes = ("621000", "622000", "582900", "631000", "629000", "721000", "711290", "265100", "266090", "28")
    contrast_prefixes = ("692000", "782000", "781000", "282900", "702000")

    for rec in _load_jsonl(run2_corpus_dir / "paragraph_pool_unlabeled.jsonl"):
        cid = str(rec["company_id"])
        meta = comp_meta.get(cid, {})
        sec = str(meta.get("hovedbranche") or "")
        p_old = old_p.get(rec["paragraph_id"], 0.0)
        has_kw = bool(rec.get("has_ai_keyword"))

        enriched = {
            "paragraph_id": rec["paragraph_id"],
            "company_id": cid,
            "company_name": rec.get("company_name", ""),
            "hovedbranche": sec,
            "page_url": rec.get("page_url", ""),
            "page_type": rec.get("page_type", ""),
            "language": rec.get("language", ""),
            "has_ai_keyword": has_kw,
            "old_tfidf_logreg_p": round(p_old, 6),
            "text": rec.get("text", ""),
        }
        if has_kw and sec.startswith(it_prefixes):
            kw_it_rd.append({**enriched, "sample_stratum": "run2_ai_keyword_candidate"})
        elif (not has_kw) and p_old >= 0.50 and sec.startswith(contrast_prefixes):
            hard_neg_contrast.append({**enriched, "sample_stratum": "run2_hard_neg_contrast"})
        elif not has_kw:
            bg_non_kw.append({**enriched, "sample_stratum": "run2_random_non_kw"})

    def take_bilingual(items: list[dict[str, Any]], total: int) -> list[dict[str, Any]]:
        da = [x for x in items if x["language"] == "da"]
        en = [x for x in items if x["language"] == "en"]
        rng.shuffle(da)
        rng.shuffle(en)
        half = total // 2
        chosen = da[:half] + en[: total - half]
        return chosen

    selected = (
        take_bilingual(kw_it_rd, 140)
        + take_bilingual(hard_neg_contrast, 120)
        + take_bilingual(bg_non_kw, 60)
    )
    rng.shuffle(selected)

    df = pd.DataFrame(selected)
    # Blank columns ready for human review under codebook_v1.0.md
    df["codebook_version"] = "v1.1"
    df["label"] = ""
    df["codebook_rule"] = ""
    df["substitution_test_note"] = ""
    df["review_status"] = "pending_human_review"
    df.to_csv(output_csv, index=False, encoding="utf-8")

    return {
        "output_csv": str(output_csv),
        "total_rows": int(len(df)),
        "strata": df["sample_stratum"].value_counts().to_dict(),
        "language": df["language"].value_counts().to_dict(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Retrain TF-IDF LogReg & RF with stopword fix and alpha grid.")
    parser.add_argument("--train-jsonl", type=Path, default=Path("data/processed/nlp_pilot03_v1/train_paragraphs.jsonl"))
    parser.add_argument("--test-jsonl", type=Path, default=Path("data/processed/nlp_pilot03_v1/test_paragraphs.jsonl"))
    parser.add_argument("--run2-corpus-dir", type=Path, default=Path("data/processed/run2_corpus_v1"))
    parser.add_argument("--run2-old-preds", type=Path, default=Path("data/processed/run2_tfidf_v1/paragraph_predictions_tfidf.jsonl"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/processed/models_tfidf_v2"))
    parser.add_argument("--labeling-sample-csv", type=Path, default=Path("data/processed/nlp_run2_v1/run2_labeling_sample.csv"))
    args = parser.parse_args()

    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    (out / "artifacts").mkdir(exist_ok=True)

    train_rows = _load_jsonl(args.train_jsonl)
    test_rows = _load_jsonl(args.test_jsonl)

    X_train_text = [preprocess_for_tfidf(r["text"], language=r.get("language")) for r in train_rows]
    y_train = np.array([int(r["label"]) for r in train_rows], dtype=int)
    groups_train = np.array([str(r["company_id"]) for r in train_rows])

    X_test_text = [preprocess_for_tfidf(r["text"], language=r.get("language")) for r in test_rows]
    y_test = np.array([int(r["label"]) for r in test_rows], dtype=int)

    # Verify stopword fix before training
    check_vec = _make_tfidf_vectorizer()
    check_vec.fit(X_train_text)
    vocab = set(check_vec.get_feature_names_out())
    stopword_audit = {"med_in_vocab": "med" in vocab, "and_in_vocab": "and" in vocab, "vocab_size": len(vocab)}

    cv = StratifiedGroupKFold(n_splits=5)
    splits = list(cv.split(X_train_text, y_train, groups_train))

    # 1. Tune tfidf__logreg inside train ONLY (alpha = 1 / C, l1_ratio = 0.0 pure L2)
    alpha_grid = [0.1, 0.5, 1.0, 2.0, 10.0]
    cw_grid = ["balanced", None]
    logreg_cv_results: list[dict[str, Any]] = []
    best_logreg_cfg: dict[str, Any] | None = None
    best_logreg_score = (-1.0, -1.0)

    for alpha in alpha_grid:
        for cw in cw_grid:
            oof = np.zeros(len(y_train), dtype=np.float64)
            for tr_idx, va_idx in splits:
                pipe = Pipeline(
                    [
                        ("tfidf", _make_tfidf_vectorizer()),
                        (
                            "clf",
                            LogisticRegression(
                                alpha=alpha,
                                l1_ratio=0.0,
                                class_weight=cw,
                                max_iter=2000,
                                solver="lbfgs",
                                random_state=42,
                            ),
                        ),
                    ]
                )
                pipe.fit([X_train_text[i] for i in tr_idx], y_train[tr_idx])
                oof[va_idx] = pipe.predict_proba([X_train_text[i] for i in va_idx])[:, 1]

            m = _eval_metrics(y_train, oof)
            rec = {
                "alpha": alpha,
                "equivalent_C": round(1.0 / alpha, 4),
                "class_weight": cw if cw is not None else "none",
                **m,
                "oof_p50": round(float(np.percentile(oof, 50)), 4),
                "oof_p95": round(float(np.percentile(oof, 95)), 4),
                "oof_max": round(float(oof.max()), 4),
            }
            logreg_cv_results.append(rec)
            # Primary selection: CV PR-AUC, tie-break CV F1
            score_key = (m["pr_auc"], m["f1"])
            if score_key > best_logreg_score:
                best_logreg_score = score_key
                best_logreg_cfg = {"alpha": alpha, "class_weight": cw}

    # Fit winning tfidf__logreg on full 80% train
    assert best_logreg_cfg is not None
    best_logreg_pipe = Pipeline(
        [
            ("tfidf", _make_tfidf_vectorizer()),
            (
                "clf",
                LogisticRegression(
                    alpha=best_logreg_cfg["alpha"],
                    l1_ratio=0.0,
                    class_weight=best_logreg_cfg["class_weight"],
                    max_iter=2000,
                    solver="lbfgs",
                    random_state=42,
                ),
            ),
        ]
    )
    best_logreg_pipe.fit(X_train_text, y_train)
    logreg_test_probs = best_logreg_pipe.predict_proba(X_test_text)[:, 1]
    logreg_test_metrics = _eval_metrics(y_test, logreg_test_probs)

    # 2. Tune tfidf__rf inside train ONLY
    rf_cv_results: list[dict[str, Any]] = []
    best_rf_cfg: dict[str, Any] | None = None
    best_rf_score = (-1.0, -1.0)

    for max_depth in [None, 20, 40]:
        for min_leaf in [1, 2, 4]:
            oof = np.zeros(len(y_train), dtype=np.float64)
            for tr_idx, va_idx in splits:
                pipe = Pipeline(
                    [
                        ("tfidf", _make_tfidf_vectorizer()),
                        (
                            "clf",
                            RandomForestClassifier(
                                n_estimators=400,
                                max_depth=max_depth,
                                min_samples_leaf=min_leaf,
                                class_weight="balanced_subsample",
                                random_state=42,
                                n_jobs=-1,
                            ),
                        ),
                    ]
                )
                pipe.fit([X_train_text[i] for i in tr_idx], y_train[tr_idx])
                oof[va_idx] = pipe.predict_proba([X_train_text[i] for i in va_idx])[:, 1]

            m = _eval_metrics(y_train, oof)
            rec = {
                "max_depth": max_depth if max_depth is not None else "none",
                "min_samples_leaf": min_leaf,
                **m,
            }
            rf_cv_results.append(rec)
            score_key = (m["pr_auc"], m["f1"])
            if score_key > best_rf_score:
                best_rf_score = score_key
                best_rf_cfg = {"max_depth": max_depth, "min_samples_leaf": min_leaf}

    assert best_rf_cfg is not None
    best_rf_pipe = Pipeline(
        [
            ("tfidf", _make_tfidf_vectorizer()),
            (
                "clf",
                RandomForestClassifier(
                    n_estimators=400,
                    max_depth=best_rf_cfg["max_depth"],
                    min_samples_leaf=best_rf_cfg["min_samples_leaf"],
                    class_weight="balanced_subsample",
                    random_state=42,
                    n_jobs=-1,
                ),
            ),
        ]
    )
    best_rf_pipe.fit(X_train_text, y_train)
    rf_test_probs = best_rf_pipe.predict_proba(X_test_text)[:, 1]
    rf_test_metrics = _eval_metrics(y_test, rf_test_probs)

    # Save model pipelines
    joblib.dump(best_logreg_pipe, out / "artifacts" / "tfidf__logreg_v2.joblib")
    joblib.dump(best_rf_pipe, out / "artifacts" / "tfidf__rf_v2.joblib")

    # Inspect top positive/negative coefficients
    vec_fit = best_logreg_pipe.named_steps["tfidf"]
    clf_fit = best_logreg_pipe.named_steps["clf"]
    feats = np.array(vec_fit.get_feature_names_out())
    coef = clf_fit.coef_[0]
    top_pos = [{"term": str(feats[i]), "coef": round(float(coef[i]), 4)} for i in np.argsort(coef)[::-1][:20]]
    top_neg = [{"term": str(feats[i]), "coef": round(float(coef[i]), 4)} for i in np.argsort(coef)[:15]]

    # 3. Score all 139,300 Run 2 paragraphs and inspect contrast sectors + named false positives
    companies_raw = json.loads((args.run2_corpus_dir / "company_corpus.json").read_text(encoding="utf-8"))
    comp_meta = {str(c["company_id"]): c for c in companies_raw if c.get("corpus_eligible")}

    r2_rows = _load_jsonl(args.run2_corpus_dir / "paragraph_pool_unlabeled.jsonl")
    r2_texts = [preprocess_for_tfidf(r["text"], language=r.get("language")) for r in r2_rows]
    r2_p_lr = best_logreg_pipe.predict_proba(r2_texts)[:, 1]
    r2_p_rf = best_rf_pipe.predict_proba(r2_texts)[:, 1]

    by_comp: dict[str, list[tuple[float, float]]] = defaultdict(list)
    for r, pl, pr in zip(r2_rows, r2_p_lr, r2_p_rf):
        by_comp[str(r["company_id"])].append((float(pl), float(pr)))

    comp_records = []
    for cid in sorted(by_comp.keys()):
        meta = comp_meta.get(cid, {})
        pls = np.array([x[0] for x in by_comp[cid]])
        prs = np.array([x[1] for x in by_comp[cid]])
        postnr = str(meta.get("postnr") or "").strip()
        tier = classify_danish_location_tier(postnr) if postnr else "unknown"
        comp_records.append(
            {
                "company_id": cid,
                "company_name": meta.get("company_name", ""),
                "hovedbranche": meta.get("hovedbranche", ""),
                "location_tier": str(tier),
                "total_paragraphs": len(pls),
                "logreg_max_p": round(float(pls.max()), 6),
                "logreg_pos_p50": int((pls >= 0.50).sum()),
                "logreg_ai_p50_ge1": int((pls >= 0.50).sum() >= 1),
                "logreg_ai_p50_ge2": int((pls >= 0.50).sum() >= 2),
                "logreg_ai_p60_ge1": int((pls >= 0.60).sum() >= 1),
                "rf_max_p": round(float(prs.max()), 6),
                "rf_pos_p50": int((prs >= 0.50).sum()),
                "rf_ai_p50_ge1": int((prs >= 0.50).sum() >= 1),
            }
        )
    comp_df = pd.DataFrame(comp_records)
    comp_df.to_csv(out / "company_predictions_tfidf_v2.csv", index=False, encoding="utf-8")

    # Key sector audit
    key_sectors = {}
    for code in ["621000", "622000", "582900", "702000", "721000", "692000", "782000", "282900"]:
        sub = comp_df[comp_df["hovedbranche"].str.startswith(code)]
        if not sub.empty:
            key_sectors[code] = {
                "companies": int(len(sub)),
                "logreg_p50_ge1": int(sub["logreg_ai_p50_ge1"].sum()),
                "logreg_p50_ge1_pct": round(float(sub["logreg_ai_p50_ge1"].mean() * 100), 1),
                "logreg_p60_ge1": int(sub["logreg_ai_p60_ge1"].sum()),
                "rf_p50_ge1": int(sub["rf_ai_p50_ge1"].sum()),
            }

    # Check the 3 named false-positive examples
    watched_names = ["JYSK VIKARSERVICE", "Egtved Revision", "C.C. JENSEN"]
    watched_results = []
    for name in watched_names:
        m = comp_df[comp_df["company_name"].str.contains(name, case=False, na=False)]
        for _, row in m.iterrows():
            watched_results.append(row.to_dict())

    # Build Run 2 human-labeling sample sheet aligned to codebook_v1.0.md
    sample_info = _build_run2_labeling_sample(
        run2_corpus_dir=args.run2_corpus_dir,
        run2_tfidf_preds_path=args.run2_old_preds,
        output_csv=args.labeling_sample_csv,
    )

    pcts = [50, 75, 90, 95, 99, 100]
    summary = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "codebook_reference": "codebook_v1.0.md (v1.1 quick reference)",
        "training_data": "Run 1 human-labeled 80/20 grouped split (384 train / 96 test); Run 2 320-row human labeling sheet generated separately (no fabricated labels)",
        "stopword_audit": stopword_audit,
        "logreg_cv_grid": logreg_cv_results,
        "best_logreg_config": {
            "alpha": best_logreg_cfg["alpha"],
            "equivalent_C": round(1.0 / best_logreg_cfg["alpha"], 4),
            "class_weight": best_logreg_cfg["class_weight"] if best_logreg_cfg["class_weight"] is not None else "none",
            "intercept_": round(float(clf_fit.intercept_[0]), 6),
        },
        "best_logreg_test_metrics": logreg_test_metrics,
        "best_logreg_top_positive": top_pos,
        "best_logreg_top_negative": top_neg,
        "rf_cv_grid": rf_cv_results,
        "best_rf_config": best_rf_cfg,
        "best_rf_test_metrics": rf_test_metrics,
        "run2_scoring_summary": {
            "total_paragraphs": len(r2_rows),
            "total_companies": int(len(comp_df)),
            "logreg_pos_paragraphs_p50": int((r2_p_lr >= 0.50).sum()),
            "logreg_pos_paragraphs_p50_pct": round(float((r2_p_lr >= 0.50).mean() * 100), 2),
            "logreg_prob_percentiles": {
                k: round(float(v), 6)
                for k, v in zip(["p50", "p75", "p90", "p95", "p99", "max"], np.percentile(r2_p_lr, pcts))
            },
            "logreg_ai_firms_p50_ge1": int(comp_df["logreg_ai_p50_ge1"].sum()),
            "logreg_ai_firms_p50_ge2": int(comp_df["logreg_ai_p50_ge2"].sum()),
            "logreg_ai_firms_p60_ge1": int(comp_df["logreg_ai_p60_ge1"].sum()),
            "rf_pos_paragraphs_p50": int((r2_p_rf >= 0.50).sum()),
            "rf_pos_paragraphs_p50_pct": round(float((r2_p_rf >= 0.50).mean() * 100), 2),
            "rf_ai_firms_p50_ge1": int(comp_df["rf_ai_p50_ge1"].sum()),
            "key_sectors": key_sectors,
            "watched_false_positive_firms": watched_results,
        },
        "run2_labeling_sample": sample_info,
    }
    summary_path = out / "tfidf_v2_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
