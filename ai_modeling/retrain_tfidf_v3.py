from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_recall_curve,
    precision_score,
    recall_score,
)
from sklearn.pipeline import Pipeline

from ai_modeling.representations.tfidf import preprocess_for_tfidf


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


def _precision_at_recall(y_true: np.ndarray, probs: np.ndarray, target_recall: float) -> tuple[float, float]:
    prec, rec, thr = precision_recall_curve(y_true, probs)
    # prec/rec have length len(thr)+1; align thresholds
    valid = np.where(rec[:-1] >= target_recall)[0]
    if len(valid) == 0:
        return 0.0, 0.0
    best_idx = valid[np.argmax(prec[valid])]
    return float(prec[best_idx]), float(thr[best_idx])


def _bootstrap_metrics(
    y_true: np.ndarray,
    probs: np.ndarray,
    threshold: float,
    n_boot: int = 1000,
    seed: int = 42,
) -> dict[str, dict[str, float]]:
    rng = np.random.default_rng(seed)
    n = len(y_true)
    pr_aucs, f1s, p_r70, p_r80, p_r90 = [], [], [], [], []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yb = y_true[idx]
        pb = probs[idx]
        if yb.min() == yb.max():
            continue
        pr_aucs.append(average_precision_score(yb, pb))
        f1s.append(f1_score(yb, (pb >= threshold).astype(int), zero_division=0))
        p_r70.append(_precision_at_recall(yb, pb, 0.70)[0])
        p_r80.append(_precision_at_recall(yb, pb, 0.80)[0])
        p_r90.append(_precision_at_recall(yb, pb, 0.90)[0])

    def ci(vals: list[float]) -> dict[str, float]:
        arr = np.array(vals)
        return {
            "mean": round(float(arr.mean()), 4),
            "ci95_low": round(float(np.percentile(arr, 2.5)), 4),
            "ci95_high": round(float(np.percentile(arr, 97.5)), 4),
        }

    return {
        "pr_auc": ci(pr_aucs),
        "f1_at_oof_thr": ci(f1s),
        "prec_at_rec_70": ci(p_r70),
        "prec_at_rec_80": ci(p_r80),
        "prec_at_rec_90": ci(p_r90),
    }


def _bootstrap_rate_ci(flags: np.ndarray, n_boot: int = 1000, seed: int = 42) -> dict[str, float]:
    rng = np.random.default_rng(seed)
    n = len(flags)
    if n == 0:
        return {"rate_pct": 0.0, "ci95_low": 0.0, "ci95_high": 0.0}
    rates = [float(flags[rng.integers(0, n, size=n)].mean() * 100) for _ in range(n_boot)]
    arr = np.array(rates)
    return {
        "rate_pct": round(float(flags.mean() * 100), 1),
        "ci95_low": round(float(np.percentile(arr, 2.5)), 1),
        "ci95_high": round(float(np.percentile(arr, 97.5)), 1),
    }


def _eval_block(y_true: np.ndarray, probs: np.ndarray, threshold: float, n_boot: int = 1000) -> dict[str, Any]:
    preds = (probs >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, preds, labels=[0, 1]).ravel()
    p70, t70 = _precision_at_recall(y_true, probs, 0.70)
    p80, t80 = _precision_at_recall(y_true, probs, 0.80)
    p90, t90 = _precision_at_recall(y_true, probs, 0.90)
    return {
        "threshold_used": round(float(threshold), 6),
        "precision": round(float(precision_score(y_true, preds, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, preds, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, preds, zero_division=0)), 4),
        "pr_auc": round(float(average_precision_score(y_true, probs)), 4),
        "brier": round(float(brier_score_loss(y_true, probs)), 4),
        "log_loss": round(float(log_loss(y_true, np.clip(probs, 1e-6, 1 - 1e-6))), 4),
        "prec_at_rec_70": round(p70, 4),
        "thr_at_rec_70": round(t70, 6),
        "prec_at_rec_80": round(p80, 4),
        "thr_at_rec_80": round(t80, 6),
        "prec_at_rec_90": round(p90, 4),
        "thr_at_rec_90": round(t90, 6),
        "tp": int(tp),
        "fp": int(fp),
        "fn": int(fn),
        "tn": int(tn),
        "bootstrap_95ci": _bootstrap_metrics(y_true, probs, threshold, n_boot=n_boot),
    }


def _load_combined_labeled(
    combined_jsonl: Path,
    run2_labeled_csv: Path,
) -> pd.DataFrame:
    base_rows = _load_jsonl(combined_jsonl)
    df = pd.DataFrame(base_rows)

    r2_df = pd.read_csv(run2_labeled_csv, dtype=str)
    label_map = {}
    rule_map = {}
    for _, row in r2_df.iterrows():
        lbl = str(row.get("label") or "").strip()
        if lbl in {"0", "1"}:
            pid = str(row["paragraph_id"]).strip()
            label_map[pid] = int(lbl)
            rule_map[pid] = str(row.get("codebook_rule") or "").strip()

    def resolve_label(row: pd.Series) -> int | None:
        if row["source_run"] == "run1":
            return int(row["label"])
        return label_map.get(str(row["paragraph_id"]))

    df["resolved_label"] = df.apply(resolve_label, axis=1)
    missing_r2 = int(df["resolved_label"].isna().sum())
    if missing_r2 > 0:
        raise SystemExit(
            f"STOP: {missing_r2} rows in {run2_labeled_csv} do not have a valid label (0 or 1) yet. "
            f"Finish labeling before running retrain_tfidf_v3."
        )
    df["label"] = df["resolved_label"].astype(int)
    df["codebook_rule"] = df.apply(
        lambda r: rule_map.get(str(r["paragraph_id"]), r["codebook_rule"]) if r["source_run"] == "run2" else r["codebook_rule"],
        axis=1,
    )
    return df.drop(columns=["resolved_label"])


def main() -> None:
    parser = argparse.ArgumentParser(description="Retrain TF-IDF LogReg & RF on combined Run 1 + Run 2 fixed splits with calibration & OOF threshold selection.")
    parser.add_argument("--combined-jsonl", type=Path, default=Path("data/processed/nlp_run2_v1/combined_paragraphs_with_splits.jsonl"))
    parser.add_argument("--run2-labeled-csv", type=Path, default=Path("data/processed/nlp_run2_v1/run2_labeling_sample_500.csv"))
    parser.add_argument("--run2-corpus-dir", type=Path, default=Path("data/processed/run2_corpus_v1"))
    parser.add_argument("--target-recall", type=float, default=0.80)
    parser.add_argument("--output-dir", type=Path, default=Path("data/processed/models_tfidf_v3"))
    args = parser.parse_args()

    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    (out / "artifacts").mkdir(exist_ok=True)

    df = _load_combined_labeled(args.combined_jsonl, args.run2_labeled_csv)
    df["tfidf_text"] = [preprocess_for_tfidf(t, language=l) for t, l in zip(df["text"], df["language"])]

    train_df = df[df["split"] == "train"].reset_index(drop=True)
    test_df = df[df["split"] == "test"].reset_index(drop=True)

    y_train = train_df["label"].to_numpy(dtype=int)
    y_test = test_df["label"].to_numpy(dtype=int)
    folds = train_df["cv_fold"].to_numpy(dtype=int)
    unique_folds = sorted(f for f in np.unique(folds) if f >= 0)
    splits = [(np.where(folds != f)[0], np.where(folds == f)[0]) for f in unique_folds]

    # Stopword verification
    chk = _make_tfidf_vectorizer().fit(train_df["tfidf_text"])
    vocab = set(chk.get_feature_names_out())
    stopword_audit = {"med_in_vocab": "med" in vocab, "and_in_vocab": "and" in vocab, "vocab_size": len(vocab)}

    # 1. LogReg grid (exact spec: alpha in [0.5, 1.0, 2.0], balanced vs none, pure L2)
    lr_results = []
    best_lr_cfg = None
    best_lr_oof = None
    best_lr_pr_auc = -1.0
    for alpha in [0.5, 1.0, 2.0]:
        for cw in ["balanced", None]:
            oof = np.zeros(len(train_df), dtype=np.float64)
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
                pipe.fit(train_df["tfidf_text"].iloc[tr_idx], y_train[tr_idx])
                oof[va_idx] = pipe.predict_proba(train_df["tfidf_text"].iloc[va_idx])[:, 1]
            pr = float(average_precision_score(y_train, oof))
            brier = float(brier_score_loss(y_train, oof))
            lr_results.append(
                {
                    "alpha": alpha,
                    "equivalent_C": round(1.0 / alpha, 4),
                    "class_weight": cw if cw is not None else "none",
                    "oof_pr_auc": round(pr, 4),
                    "oof_brier": round(brier, 4),
                    "oof_p50": round(float(np.percentile(oof, 50)), 4),
                    "oof_p95": round(float(np.percentile(oof, 95)), 4),
                    "oof_max": round(float(oof.max()), 4),
                }
            )
            if pr > best_lr_pr_auc:
                best_lr_pr_auc = pr
                best_lr_cfg = {"alpha": alpha, "class_weight": cw}
                best_lr_oof = oof.copy()

    # Fit base LogReg + Platt (sigmoid) & Isotonic calibration inside TRAIN ONLY
    assert best_lr_cfg is not None and best_lr_oof is not None
    base_lr = Pipeline(
        [
            ("tfidf", _make_tfidf_vectorizer()),
            (
                "clf",
                LogisticRegression(
                    alpha=best_lr_cfg["alpha"],
                    l1_ratio=0.0,
                    class_weight=best_lr_cfg["class_weight"],
                    max_iter=2000,
                    solver="lbfgs",
                    random_state=42,
                ),
            ),
        ]
    )
    base_lr.fit(train_df["tfidf_text"], y_train)
    lr_platt = CalibratedClassifierCV(base_lr, method="sigmoid", cv=splits)
    lr_platt.fit(train_df["tfidf_text"], y_train)
    lr_iso = CalibratedClassifierCV(base_lr, method="isotonic", cv=splits)
    lr_iso.fit(train_df["tfidf_text"], y_train)

    # Choose best calibration by OOF Brier score using fold-safe calibrated OOF predictions
    def _cal_oof(estimator_fn, method: str) -> np.ndarray:
        oof_cal = np.zeros(len(train_df), dtype=np.float64)
        for tr_idx, va_idx in splits:
            inner_est = estimator_fn()
            cal = CalibratedClassifierCV(inner_est, method=method, cv=3)
            cal.fit(train_df["tfidf_text"].iloc[tr_idx], y_train[tr_idx])
            oof_cal[va_idx] = cal.predict_proba(train_df["tfidf_text"].iloc[va_idx])[:, 1]
        return oof_cal

    lr_maker = lambda: Pipeline(
        [
            ("tfidf", _make_tfidf_vectorizer()),
            (
                "clf",
                LogisticRegression(
                    alpha=best_lr_cfg["alpha"],
                    l1_ratio=0.0,
                    class_weight=best_lr_cfg["class_weight"],
                    max_iter=2000,
                    solver="lbfgs",
                    random_state=42,
                ),
            ),
        ]
    )
    lr_oof_platt = _cal_oof(lr_maker, "sigmoid")
    lr_oof_iso = _cal_oof(lr_maker, "isotonic")
    lr_cal_candidates = {
        "raw": (best_lr_oof, base_lr),
        "platt": (lr_oof_platt, lr_platt),
        "isotonic": (lr_oof_iso, lr_iso),
    }
    best_lr_cal_name = min(
        lr_cal_candidates, key=lambda k: brier_score_loss(y_train, lr_cal_candidates[k][0])
    )
    lr_oof_final, lr_model_final = lr_cal_candidates[best_lr_cal_name]
    _, lr_thr = _precision_at_recall(y_train, lr_oof_final, args.target_recall)

    # 2. RF grid (exact spec: max_depth, min_samples_leaf, max_features, balanced_subsample)
    rf_results = []
    best_rf_cfg = None
    best_rf_oof = None
    best_rf_pr_auc = -1.0
    for md in [None, 20, 40]:
        for ml in [1, 2, 4]:
            for mf in ["sqrt", 0.1]:
                oof = np.zeros(len(train_df), dtype=np.float64)
                tr_scores = []
                for tr_idx, va_idx in splits:
                    pipe = Pipeline(
                        [
                            ("tfidf", _make_tfidf_vectorizer()),
                            (
                                "clf",
                                RandomForestClassifier(
                                    n_estimators=400,
                                    max_depth=md,
                                    min_samples_leaf=ml,
                                    max_features=mf,
                                    class_weight="balanced_subsample",
                                    random_state=42,
                                    n_jobs=-1,
                                ),
                            ),
                        ]
                    )
                    pipe.fit(train_df["tfidf_text"].iloc[tr_idx], y_train[tr_idx])
                    oof[va_idx] = pipe.predict_proba(train_df["tfidf_text"].iloc[va_idx])[:, 1]
                    tr_p = pipe.predict_proba(train_df["tfidf_text"].iloc[tr_idx])[:, 1]
                    tr_scores.append(average_precision_score(y_train[tr_idx], tr_p))
                pr = float(average_precision_score(y_train, oof))
                tr_pr = float(np.mean(tr_scores))
                rf_results.append(
                    {
                        "max_depth": md if md is not None else "none",
                        "min_samples_leaf": ml,
                        "max_features": str(mf),
                        "train_pr_auc_mean": round(tr_pr, 4),
                        "oof_pr_auc": round(pr, 4),
                        "overfit_gap": round(tr_pr - pr, 4),
                        "oof_brier": round(float(brier_score_loss(y_train, oof)), 4),
                    }
                )
                if pr > best_rf_pr_auc:
                    best_rf_pr_auc = pr
                    best_rf_cfg = {"max_depth": md, "min_samples_leaf": ml, "max_features": mf}
                    best_rf_oof = oof.copy()

    assert best_rf_cfg is not None and best_rf_oof is not None
    rf_maker = lambda: Pipeline(
        [
            ("tfidf", _make_tfidf_vectorizer()),
            (
                "clf",
                RandomForestClassifier(
                    n_estimators=400,
                    max_depth=best_rf_cfg["max_depth"],
                    min_samples_leaf=best_rf_cfg["min_samples_leaf"],
                    max_features=best_rf_cfg["max_features"],
                    class_weight="balanced_subsample",
                    random_state=42,
                    n_jobs=-1,
                ),
            ),
        ]
    )
    base_rf = rf_maker().fit(train_df["tfidf_text"], y_train)
    rf_platt = CalibratedClassifierCV(base_rf, method="sigmoid", cv=splits).fit(train_df["tfidf_text"], y_train)
    rf_iso = CalibratedClassifierCV(base_rf, method="isotonic", cv=splits).fit(train_df["tfidf_text"], y_train)
    rf_oof_platt = _cal_oof(rf_maker, "sigmoid")
    rf_oof_iso = _cal_oof(rf_maker, "isotonic")
    rf_cal_candidates = {
        "raw": (best_rf_oof, base_rf),
        "platt": (rf_oof_platt, rf_platt),
        "isotonic": (rf_oof_iso, rf_iso),
    }
    best_rf_cal_name = min(
        rf_cal_candidates, key=lambda k: brier_score_loss(y_train, rf_cal_candidates[k][0])
    )
    rf_oof_final, rf_model_final = rf_cal_candidates[best_rf_cal_name]
    _, rf_thr = _precision_at_recall(y_train, rf_oof_final, args.target_recall)

    # Save artifacts
    joblib.dump(lr_model_final, out / "artifacts" / "tfidf__logreg_v3.joblib")
    joblib.dump(rf_model_final, out / "artifacts" / "tfidf__rf_v3.joblib")

    # Test evaluation (UNTOUCHED until right here!)
    lr_test_p = lr_model_final.predict_proba(test_df["tfidf_text"])[:, 1]
    rf_test_p = rf_model_final.predict_proba(test_df["tfidf_text"])[:, 1]
    kw_test = test_df["has_ai_keyword"].astype(bool).to_numpy()
    lr_test_p_gated = np.where(kw_test, lr_test_p, 0.0)
    rf_test_p_gated = np.where(kw_test, rf_test_p, 0.0)

    # Save identical OOF & test prediction rows for direct comparison with Colab BGE-M3 & LLM models
    oof_out = out / "oof_predictions_tfidf_v3.jsonl"
    with oof_out.open("w", encoding="utf-8") as fh:
        for idx, row in train_df.iterrows():
            fh.write(
                json.dumps(
                    {
                        "paragraph_id": row["paragraph_id"],
                        "company_id": row["company_id"],
                        "cv_fold": int(row["cv_fold"]),
                        "label": int(row["label"]),
                        "has_ai_keyword": bool(row["has_ai_keyword"]),
                        "p_logreg_raw": round(float(best_lr_oof[idx]), 6),
                        "p_logreg_cal": round(float(lr_oof_final[idx]), 6),
                        "p_rf_raw": round(float(best_rf_oof[idx]), 6),
                        "p_rf_cal": round(float(rf_oof_final[idx]), 6),
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )

    test_out = out / "test_predictions_tfidf_v3.jsonl"
    with test_out.open("w", encoding="utf-8") as fh:
        for idx, row in test_df.iterrows():
            fh.write(
                json.dumps(
                    {
                        "paragraph_id": row["paragraph_id"],
                        "company_id": row["company_id"],
                        "source_run": row["source_run"],
                        "nace_group": row["nace_group"],
                        "label": int(row["label"]),
                        "has_ai_keyword": bool(row["has_ai_keyword"]),
                        "p_logreg_cal": round(float(lr_test_p[idx]), 6),
                        "p_logreg_gated": round(float(lr_test_p_gated[idx]), 6),
                        "p_rf_cal": round(float(rf_test_p[idx]), 6),
                        "p_rf_gated": round(float(rf_test_p_gated[idx]), 6),
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )

    # Top coefficients from base LogReg
    vec_fit = base_lr.named_steps["tfidf"]
    clf_fit = base_lr.named_steps["clf"]
    feats = np.array(vec_fit.get_feature_names_out())
    coefs = clf_fit.coef_[0]
    top_pos = [{"term": str(feats[i]), "coef": round(float(coefs[i]), 4)} for i in np.argsort(coefs)[::-1][:20]]
    top_neg = [{"term": str(feats[i]), "coef": round(float(coefs[i]), 4)} for i in np.argsort(coefs)[:15]]

    # Score full Run 2 pool & report flagged rate by sector with bootstrap 95% CIs
    companies_raw = json.loads((args.run2_corpus_dir / "company_corpus.json").read_text(encoding="utf-8"))
    comp_meta = {str(c["company_id"]): c for c in companies_raw if c.get("corpus_eligible")}
    r2_rows = _load_jsonl(args.run2_corpus_dir / "paragraph_pool_unlabeled.jsonl")
    r2_texts = [preprocess_for_tfidf(r["text"], language=r.get("language")) for r in r2_rows]
    r2_kw = np.array([bool(r.get("has_ai_keyword")) for r in r2_rows])
    r2_lr = lr_model_final.predict_proba(r2_texts)[:, 1]
    r2_rf = rf_model_final.predict_proba(r2_texts)[:, 1]

    r2_df = pd.DataFrame(
        {
            "company_id": [str(r["company_id"]) for r in r2_rows],
            "hovedbranche": [comp_meta.get(str(r["company_id"]), {}).get("hovedbranche", "") for r in r2_rows],
            "has_kw": r2_kw,
            "lr_flag": (r2_lr >= lr_thr).astype(int),
            "lr_flag_gated": ((r2_lr >= lr_thr) & r2_kw).astype(int),
            "rf_flag": (r2_rf >= rf_thr).astype(int),
            "rf_flag_gated": ((r2_rf >= rf_thr) & r2_kw).astype(int),
        }
    )
    firm_df = r2_df.groupby(["company_id", "hovedbranche"], as_index=False).max()
    sector_rates = {}
    for code in ["621000", "622000", "582900", "702000", "721000", "692000", "782000", "282900"]:
        sub = firm_df[firm_df["hovedbranche"].str.startswith(code)]
        if len(sub) == 0:
            continue
        sector_rates[code] = {
            "companies": int(len(sub)),
            "logreg_flagged": _bootstrap_rate_ci(sub["lr_flag"].to_numpy()),
            "logreg_gated": _bootstrap_rate_ci(sub["lr_flag_gated"].to_numpy()),
            "rf_flagged": _bootstrap_rate_ci(sub["rf_flag"].to_numpy()),
            "rf_gated": _bootstrap_rate_ci(sub["rf_flag_gated"].to_numpy()),
        }

    summary = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "target_recall_for_oof_threshold": args.target_recall,
        "stopword_audit": stopword_audit,
        "split_sizes": {
            "train_rows": int(len(train_df)),
            "test_rows": int(len(test_df)),
            "train_pos": int(y_train.sum()),
            "test_pos": int(y_test.sum()),
        },
        "logreg": {
            "cv_grid": lr_results,
            "best_config": {
                "alpha": best_lr_cfg["alpha"],
                "equivalent_C": round(1.0 / best_lr_cfg["alpha"], 4),
                "class_weight": best_lr_cfg["class_weight"] if best_lr_cfg["class_weight"] is not None else "none",
                "selected_calibration": best_lr_cal_name,
                "oof_threshold": round(float(lr_thr), 6),
            },
            "test_metrics": _eval_block(y_test, lr_test_p, lr_thr),
            "test_metrics_kw_gated": _eval_block(y_test, lr_test_p_gated, lr_thr),
            "top_positive_coefs": top_pos,
            "top_negative_coefs": top_neg,
        },
        "rf": {
            "cv_grid": rf_results,
            "best_config": {**best_rf_cfg, "selected_calibration": best_rf_cal_name, "oof_threshold": round(float(rf_thr), 6)},
            "test_metrics": _eval_block(y_test, rf_test_p, rf_thr),
            "test_metrics_kw_gated": _eval_block(y_test, rf_test_p_gated, rf_thr),
        },
        "run2_sector_flagged_rates_with_95ci": sector_rates,
    }
    (out / "tfidf_v3_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
