"""Standalone GPU script to embed Run 1 + Run 2 paragraphs with BAAI/bge-m3,
retrain bge_m3__logreg_v3 and bge_m3__rf_v3 on the EXACT fixed company-grouped
splits from `combined_paragraphs_with_splits.jsonl`, calibrate inside train only,
select threshold from CV OOF PR curve at target recall, evaluate once on the
untouched 272-row test set, and score all 139,300 Run 2 paragraphs.

Usage:
    python run_bge_m3_colab.py --work-dir /content/drive/MyDrive/sem_p_1.1_run2
    python run_bge_m3_colab.py --work-dir . --out-dir ./run2_bge_m3_v3 --batch-size 64
"""
from __future__ import annotations

import argparse
import inspect
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import torch
from sentence_transformers import SentenceTransformer
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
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


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def _precision_at_recall(y_true: np.ndarray, probs: np.ndarray, target_recall: float) -> tuple[float, float]:
    prec, rec, thr = precision_recall_curve(y_true, probs)
    valid = np.where(rec[:-1] >= target_recall)[0]
    if len(valid) == 0:
        return 0.0, 0.0
    best_idx = valid[np.argmax(prec[valid])]
    return float(prec[best_idx]), float(thr[best_idx])


def _bootstrap_metrics(y_true: np.ndarray, probs: np.ndarray, threshold: float, n_boot: int = 1000, seed: int = 42) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    n = len(y_true)
    pr_aucs, f1s, p70s, p80s, p90s = [], [], [], [], []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yb, pb = y_true[idx], probs[idx]
        if yb.min() == yb.max():
            continue
        pr_aucs.append(average_precision_score(yb, pb))
        f1s.append(f1_score(yb, (pb >= threshold).astype(int), zero_division=0))
        p70s.append(_precision_at_recall(yb, pb, 0.70)[0])
        p80s.append(_precision_at_recall(yb, pb, 0.80)[0])
        p90s.append(_precision_at_recall(yb, pb, 0.90)[0])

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
        "prec_at_rec_70": ci(p70s),
        "prec_at_rec_80": ci(p80s),
        "prec_at_rec_90": ci(p90s),
    }


def _bootstrap_rate_ci(flags: np.ndarray, n_boot: int = 1000, seed: int = 42) -> dict[str, float]:
    rng = np.random.default_rng(seed)
    n = len(flags)
    if n == 0:
        return {"rate_pct": 0.0, "ci95_low": 0.0, "ci95_high": 0.0}
    rates = np.array([float(flags[rng.integers(0, n, size=n)].mean() * 100) for _ in range(n_boot)])
    return {
        "rate_pct": round(float(flags.mean() * 100), 1),
        "ci95_low": round(float(np.percentile(rates, 2.5)), 1),
        "ci95_high": round(float(np.percentile(rates, 97.5)), 1),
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


def _encode_with_checkpoints(
    model: SentenceTransformer,
    texts: list[str],
    ckpt_dir: Path,
    prefix: str,
    batch_size: int,
    chunk_size: int = 5000,
) -> np.ndarray:
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    chunks: list[np.ndarray] = []
    total = len(texts)
    for start in range(0, total, chunk_size):
        end = min(start + chunk_size, total)
        ckpt_file = ckpt_dir / f"{prefix}_{start:06d}_{end:06d}.npy"
        if ckpt_file.exists():
            print(f"[cache] {ckpt_file.name}")
            chunks.append(np.load(ckpt_file))
            continue
        print(f"[encode] {prefix} {start:,}-{end:,} / {total:,} ...")
        emb = model.encode(
            texts[start:end],
            batch_size=batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=True,
        )
        emb = np.asarray(emb, dtype=np.float32)
        np.save(ckpt_file, emb)
        chunks.append(emb)
    return np.vstack(chunks)


def _make_logreg(alpha: float, class_weight: str | None) -> LogisticRegression:
    params = inspect.signature(LogisticRegression.__init__).parameters
    kwargs: dict[str, Any] = {
        "class_weight": class_weight,
        "max_iter": 2000,
        "solver": "lbfgs",
        "random_state": 42,
    }
    if "alpha" in params:
        kwargs["alpha"] = alpha
        if "l1_ratio" in params:
            kwargs["l1_ratio"] = 0.0
    else:
        kwargs["C"] = 1.0 / alpha
        if "penalty" in params:
            kwargs["penalty"] = "l2"
    return LogisticRegression(**kwargs)


def main() -> None:
    parser = argparse.ArgumentParser(description="Embed & retrain BAAI/bge-m3 v3 on fixed company-grouped splits.")
    parser.add_argument("--work-dir", type=Path, required=True, help="Folder containing the 4 uploaded input files")
    parser.add_argument("--out-dir", type=Path, default=None, help="Output directory (defaults to <work-dir>/run2_bge_m3_v3)")
    parser.add_argument("--model-name", default="BAAI/bge-m3")
    parser.add_argument("--max-seq-length", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--chunk-size", type=int, default=5000)
    parser.add_argument("--target-recall", type=float, default=0.80)
    parser.add_argument("--skip-pool", action="store_true", help="Only train/eval on the 980 labeled rows (skip 139,300 pool scoring)")
    args = parser.parse_args()

    work = args.work_dir
    out = args.out_dir or (work / "run2_bge_m3_v3")
    ckpt_dir = out / "_chunks"
    out.mkdir(parents=True, exist_ok=True)

    combined_jsonl = work / "combined_paragraphs_with_splits.jsonl"
    run2_labels_csv = work / "run2_labeling_sample_500.csv"
    pool_jsonl = work / "paragraph_pool_unlabeled.jsonl"
    comp_json = work / "company_corpus.json"

    for req in [combined_jsonl, run2_labels_csv]:
        if not req.exists():
            raise SystemExit(f"Missing required file: {req}")

    # 1. Load combined 980-row fixed splits & merge Run 2 labels
    df = pd.DataFrame(_load_jsonl(combined_jsonl))
    r2_lbl = pd.read_csv(run2_labels_csv, dtype=str)
    lbl_map = {
        str(r["paragraph_id"]).strip(): int(str(r["label"]).strip())
        for _, r in r2_lbl.iterrows()
        if str(r.get("label") or "").strip() in {"0", "1"}
    }
    df["label"] = df.apply(
        lambda r: int(r["label"]) if r["source_run"] == "run1" else lbl_map.get(str(r["paragraph_id"])),
        axis=1,
    )
    if df["label"].isna().any():
        raise SystemExit(f"Found {int(df['label'].isna().sum())} unlabeled rows!")
    df["label"] = df["label"].astype(int)

    train_df = df[df["split"] == "train"].reset_index(drop=True)
    test_df = df[df["split"] == "test"].reset_index(drop=True)
    print(f"Loaded fixed splits: train={len(train_df)} (pos={int(train_df['label'].sum())}), test={len(test_df)} (pos={int(test_df['label'].sum())})")

    # 2. Load BGE-M3 on GPU
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Loading {args.model_name} on device={device} (batch_size={args.batch_size})")
    model = SentenceTransformer(args.model_name, device=device)
    model.max_seq_length = args.max_seq_length
    if device == "cuda":
        model = model.half()

    # 3. Embed 980 labeled rows (train + test)
    X_train = _encode_with_checkpoints(model, train_df["text"].tolist(), ckpt_dir, "labeled_train", args.batch_size, args.chunk_size)
    X_test = _encode_with_checkpoints(model, test_df["text"].tolist(), ckpt_dir, "labeled_test", args.batch_size, args.chunk_size)

    y_train = train_df["label"].to_numpy(dtype=int)
    y_test = test_df["label"].to_numpy(dtype=int)
    folds = train_df["cv_fold"].to_numpy(dtype=int)
    unique_folds = sorted(f for f in np.unique(folds) if f >= 0)
    splits = [(np.where(folds != f)[0], np.where(folds == f)[0]) for f in unique_folds]

    # 4. Tune bge_m3__logreg inside TRAIN ONLY (alpha = 1/C, l1_ratio=0.0 pure L2)
    lr_results = []
    best_lr_cfg, best_lr_oof, best_lr_pr = None, None, -1.0
    for alpha in [0.5, 1.0, 2.0]:
        for cw in ["balanced", None]:
            oof = np.zeros(len(train_df), dtype=np.float64)
            for tr_idx, va_idx in splits:
                clf = _make_logreg(alpha, cw)
                clf.fit(X_train[tr_idx], y_train[tr_idx])
                oof[va_idx] = clf.predict_proba(X_train[va_idx])[:, 1]
            pr = float(average_precision_score(y_train, oof))
            lr_results.append(
                {
                    "alpha": alpha,
                    "equivalent_C": round(1.0 / alpha, 4),
                    "class_weight": cw if cw is not None else "none",
                    "oof_pr_auc": round(pr, 4),
                    "oof_brier": round(float(brier_score_loss(y_train, oof)), 4),
                    "oof_p50": round(float(np.percentile(oof, 50)), 4),
                    "oof_p95": round(float(np.percentile(oof, 95)), 4),
                    "oof_max": round(float(oof.max()), 4),
                }
            )
            if pr > best_lr_pr:
                best_lr_pr = pr
                best_lr_cfg = {"alpha": alpha, "class_weight": cw}
                best_lr_oof = oof.copy()

    def _cal_oof(maker, method: str) -> np.ndarray:
        oof_c = np.zeros(len(train_df), dtype=np.float64)
        for tr_idx, va_idx in splits:
            cal = CalibratedClassifierCV(maker(), method=method, cv=3)
            cal.fit(X_train[tr_idx], y_train[tr_idx])
            oof_c[va_idx] = cal.predict_proba(X_train[va_idx])[:, 1]
        return oof_c

    assert best_lr_cfg is not None and best_lr_oof is not None
    lr_maker = lambda: _make_logreg(best_lr_cfg["alpha"], best_lr_cfg["class_weight"])
    base_lr = lr_maker().fit(X_train, y_train)
    lr_platt = CalibratedClassifierCV(base_lr, method="sigmoid", cv=splits).fit(X_train, y_train)
    lr_iso = CalibratedClassifierCV(base_lr, method="isotonic", cv=splits).fit(X_train, y_train)
    lr_cals = {
        "raw": (best_lr_oof, base_lr),
        "platt": (_cal_oof(lr_maker, "sigmoid"), lr_platt),
        "isotonic": (_cal_oof(lr_maker, "isotonic"), lr_iso),
    }
    best_lr_cal = min(lr_cals, key=lambda k: brier_score_loss(y_train, lr_cals[k][0]))
    lr_oof_final, lr_model_final = lr_cals[best_lr_cal]
    _, lr_thr = _precision_at_recall(y_train, lr_oof_final, args.target_recall)

    # 5. Tune bge_m3__rf inside TRAIN ONLY
    rf_results = []
    best_rf_cfg, best_rf_oof, best_rf_pr = None, None, -1.0
    for md in [None, 12, 24]:
        for ml in [1, 2, 4]:
            for mf in ["sqrt", 0.1]:
                oof = np.zeros(len(train_df), dtype=np.float64)
                tr_scores = []
                for tr_idx, va_idx in splits:
                    clf = RandomForestClassifier(
                        n_estimators=400,
                        max_depth=md,
                        min_samples_leaf=ml,
                        max_features=mf,
                        class_weight="balanced_subsample",
                        random_state=42,
                        n_jobs=-1,
                    )
                    clf.fit(X_train[tr_idx], y_train[tr_idx])
                    oof[va_idx] = clf.predict_proba(X_train[va_idx])[:, 1]
                    tr_scores.append(average_precision_score(y_train[tr_idx], clf.predict_proba(X_train[tr_idx])[:, 1]))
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
                if pr > best_rf_pr:
                    best_rf_pr = pr
                    best_rf_cfg = {"max_depth": md, "min_samples_leaf": ml, "max_features": mf}
                    best_rf_oof = oof.copy()

    assert best_rf_cfg is not None and best_rf_oof is not None
    rf_maker = lambda: RandomForestClassifier(
        n_estimators=400,
        max_depth=best_rf_cfg["max_depth"],
        min_samples_leaf=best_rf_cfg["min_samples_leaf"],
        max_features=best_rf_cfg["max_features"],
        class_weight="balanced_subsample",
        random_state=42,
        n_jobs=-1,
    )
    base_rf = rf_maker().fit(X_train, y_train)
    rf_platt = CalibratedClassifierCV(base_rf, method="sigmoid", cv=splits).fit(X_train, y_train)
    rf_iso = CalibratedClassifierCV(base_rf, method="isotonic", cv=splits).fit(X_train, y_train)
    rf_cals = {
        "raw": (best_rf_oof, base_rf),
        "platt": (_cal_oof(rf_maker, "sigmoid"), rf_platt),
        "isotonic": (_cal_oof(rf_maker, "isotonic"), rf_iso),
    }
    best_rf_cal = min(rf_cals, key=lambda k: brier_score_loss(y_train, rf_cals[k][0]))
    rf_oof_final, rf_model_final = rf_cals[best_rf_cal]
    _, rf_thr = _precision_at_recall(y_train, rf_oof_final, args.target_recall)

    # Save models
    joblib.dump(lr_model_final, out / "bge_m3__logreg_v3.joblib")
    joblib.dump(rf_model_final, out / "bge_m3__rf_v3.joblib")

    # 6. Evaluate ONCE on untouched 272-row test set
    lr_test_p = lr_model_final.predict_proba(X_test)[:, 1]
    rf_test_p = rf_model_final.predict_proba(X_test)[:, 1]
    kw_test = test_df["has_ai_keyword"].astype(bool).to_numpy()

    with (out / "oof_predictions_bge_m3_v3.jsonl").open("w", encoding="utf-8") as fh:
        for idx, row in train_df.iterrows():
            fh.write(
                json.dumps(
                    {
                        "paragraph_id": row["paragraph_id"],
                        "company_id": row["company_id"],
                        "cv_fold": int(row["cv_fold"]),
                        "label": int(row["label"]),
                        "has_ai_keyword": bool(row["has_ai_keyword"]),
                        "p_bge_logreg_raw": round(float(best_lr_oof[idx]), 6),
                        "p_bge_logreg_cal": round(float(lr_oof_final[idx]), 6),
                        "p_bge_rf_raw": round(float(best_rf_oof[idx]), 6),
                        "p_bge_rf_cal": round(float(rf_oof_final[idx]), 6),
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )

    with (out / "test_predictions_bge_m3_v3.jsonl").open("w", encoding="utf-8") as fh:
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
                        "p_bge_logreg_cal": round(float(lr_test_p[idx]), 6),
                        "p_bge_logreg_gated": round(float(lr_test_p[idx] if kw_test[idx] else 0.0), 6),
                        "p_bge_rf_cal": round(float(rf_test_p[idx]), 6),
                        "p_bge_rf_gated": round(float(rf_test_p[idx] if kw_test[idx] else 0.0), 6),
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )

    sector_rates: dict[str, Any] = {}
    if not args.skip_pool and pool_jsonl.exists() and comp_json.exists():
        pool_rows = _load_jsonl(pool_jsonl)
        X_pool = _encode_with_checkpoints(
            model, [r["text"] for r in pool_rows], ckpt_dir, "run2_pool", args.batch_size, args.chunk_size
        )
        np.save(out / "X_pool_bge_m3_fp16.npy", X_pool.astype(np.float16))
        (out / "pool_paragraph_ids.json").write_text(json.dumps([r["paragraph_id"] for r in pool_rows]), encoding="utf-8")

        p_pool_lr = lr_model_final.predict_proba(X_pool)[:, 1]
        p_pool_rf = rf_model_final.predict_proba(X_pool)[:, 1]
        with (out / "paragraph_predictions_bge_m3_v3.jsonl").open("w", encoding="utf-8") as fh:
            for r, pl, pr in zip(pool_rows, p_pool_lr, p_pool_rf):
                fh.write(
                    json.dumps(
                        {
                            "paragraph_id": r["paragraph_id"],
                            "company_id": r["company_id"],
                            "language": r["language"],
                            "has_ai_keyword": bool(r.get("has_ai_keyword")),
                            "p_bge_logreg_cal": round(float(pl), 6),
                            "p_bge_rf_cal": round(float(pr), 6),
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )

        companies = json.loads(comp_json.read_text(encoding="utf-8"))
        cmeta = {str(c["company_id"]): c for c in companies if c.get("corpus_eligible")}
        r2_kw = np.array([bool(r.get("has_ai_keyword")) for r in pool_rows])
        r2_df = pd.DataFrame(
            {
                "company_id": [str(r["company_id"]) for r in pool_rows],
                "hovedbranche": [cmeta.get(str(r["company_id"]), {}).get("hovedbranche", "") for r in pool_rows],
                "lr_flag": (p_pool_lr >= lr_thr).astype(int),
                "lr_gated": ((p_pool_lr >= lr_thr) & r2_kw).astype(int),
                "rf_flag": (p_pool_rf >= rf_thr).astype(int),
                "rf_gated": ((p_pool_rf >= rf_thr) & r2_kw).astype(int),
            }
        )
        firm_df = r2_df.groupby(["company_id", "hovedbranche"], as_index=False).max()
        for code in ["621000", "622000", "582900", "702000", "721000", "692000", "782000", "282900"]:
            sub = firm_df[firm_df["hovedbranche"].str.startswith(code)]
            if len(sub) == 0:
                continue
            sector_rates[code] = {
                "companies": int(len(sub)),
                "logreg_flagged": _bootstrap_rate_ci(sub["lr_flag"].to_numpy()),
                "logreg_gated": _bootstrap_rate_ci(sub["lr_gated"].to_numpy()),
                "rf_flagged": _bootstrap_rate_ci(sub["rf_flag"].to_numpy()),
                "rf_gated": _bootstrap_rate_ci(sub["rf_gated"].to_numpy()),
            }

    summary = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "model_name": args.model_name,
        "device": device,
        "target_recall": args.target_recall,
        "split_sizes": {"train": len(train_df), "test": len(test_df), "train_pos": int(y_train.sum()), "test_pos": int(y_test.sum())},
        "logreg": {
            "cv_grid": lr_results,
            "best_config": {**best_lr_cfg, "selected_calibration": best_lr_cal, "oof_threshold": round(float(lr_thr), 6)},
            "test_metrics": _eval_block(y_test, lr_test_p, lr_thr),
            "test_metrics_kw_gated": _eval_block(y_test, np.where(kw_test, lr_test_p, 0.0), lr_thr),
        },
        "rf": {
            "cv_grid": rf_results,
            "best_config": {**best_rf_cfg, "selected_calibration": best_rf_cal, "oof_threshold": round(float(rf_thr), 6)},
            "test_metrics": _eval_block(y_test, rf_test_p, rf_thr),
            "test_metrics_kw_gated": _eval_block(y_test, np.where(kw_test, rf_test_p, 0.0), rf_thr),
        },
        "run2_sector_flagged_rates_with_95ci": sector_rates,
    }
    (out / "bge_m3_v3_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"\nALL DONE -> outputs saved in {out}")


if __name__ == "__main__":
    main()
