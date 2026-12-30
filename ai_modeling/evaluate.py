from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)


def compute_binary_metrics(
    y_true: list[int] | np.ndarray,
    y_pred: list[int] | np.ndarray,
    y_prob: list[float] | np.ndarray,
) -> dict:
    yt = np.asarray(y_true, dtype=int)
    yp = np.asarray(y_pred, dtype=int)
    pr = np.asarray(y_prob, dtype=float)

    tn, fp, fn, tp = confusion_matrix(yt, yp, labels=[0, 1]).ravel()
    has_both_classes = len(set(yt.tolist())) == 2

    return {
        "n": int(len(yt)),
        "positives": int(yt.sum()),
        "negatives": int((yt == 0).sum()),
        "precision": round(float(precision_score(yt, yp, zero_division=0)), 4),
        "recall": round(float(recall_score(yt, yp, zero_division=0)), 4),
        "f1": round(float(f1_score(yt, yp, zero_division=0)), 4),
        "pr_auc": (
            round(float(average_precision_score(yt, pr)), 4) if has_both_classes else None
        ),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def plot_confusion_matrices(records_by_model: dict[str, list[dict]], output_path: Path) -> Path:
    """Save a 2x2 comparison plot with counts and true-class-normalized percentages."""
    if not records_by_model:
        raise ValueError("Cannot plot confusion matrices without model predictions.")

    expected_models = ["tfidf__logreg", "tfidf__rf", "bge_m3__logreg", "bge_m3__rf"]
    model_ids = [model_id for model_id in expected_models if model_id in records_by_model]
    model_ids.extend(sorted(set(records_by_model) - set(model_ids)))

    columns = min(2, len(model_ids))
    rows = (len(model_ids) + columns - 1) // columns
    figure = Figure(figsize=(5.5 * columns, 4.5 * rows), constrained_layout=True)
    axes = np.asarray(figure.subplots(rows, columns), dtype=object).reshape(-1)
    image = None
    active_axes = axes[: len(model_ids)]
    for ax in axes[len(model_ids) :]:
        ax.set_axis_off()
    for ax, model_id in zip(active_axes, model_ids):
        records = records_by_model[model_id]
        matrix = confusion_matrix(
            [r["y_true"] for r in records],
            [r["y_pred"] for r in records],
            labels=[0, 1],
        )
        row_totals = matrix.sum(axis=1, keepdims=True)
        normalized = np.divide(
            matrix.astype(float),
            row_totals,
            out=np.zeros_like(matrix, dtype=float),
            where=row_totals != 0,
        )

        image = ax.imshow(normalized, cmap="Blues", vmin=0, vmax=1)
        ax.set_xticks([0, 1], labels=["Negative", "Positive"])
        ax.set_yticks([0, 1], labels=["Negative", "Positive"])
        ax.set_xlabel("Predicted class")
        ax.set_ylabel("True class")
        ax.set_title(model_id, fontweight="bold")

        threshold = 0.5
        for row in range(2):
            for column in range(2):
                share = normalized[row, column]
                ax.text(
                    column,
                    row,
                    f"{matrix[row, column]}\n{share:.1%}",
                    ha="center",
                    va="center",
                    color="white" if share > threshold else "black",
                    fontsize=11,
                    fontweight="bold",
                )

    figure.suptitle(
        "Confusion Matrices - Raw Count and True-Class Percentage",
        fontsize=15,
        fontweight="bold",
    )
    if image is not None:
        colorbar = figure.colorbar(image, ax=active_axes.tolist(), shrink=0.75, pad=0.02)
        colorbar.set_label("Percentage within true class")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=180, bbox_inches="tight")
    return output_path


def _slice_metrics(records: list[dict], key: str) -> dict[str, dict]:
    buckets: dict[str, list[dict]] = defaultdict(list)
    for r in records:
        buckets[str(r.get(key) or "unknown")].append(r)

    result: dict[str, dict] = {}
    for val in sorted(buckets.keys()):
        sub = buckets[val]
        result[val] = compute_binary_metrics(
            [r["y_true"] for r in sub],
            [r["y_pred"] for r in sub],
            [r["y_prob"] for r in sub],
        )
    return result


def evaluate_models(
    models_dir: str | Path = "data/processed/models_pilot03_v1",
    *,
    error_sample_size: int = 15,
) -> dict:
    """
    Evaluate all trained model configurations on the held-out 20% test split
    (aligned with `project.md` Section 5):
      - Overall positive-class Precision, Recall, F1, PR-AUC, Confusion Matrix
      - Regional error check (`urban` vs `peripheral` Precision/Recall/F1/PR-AUC & gap)
      - Language error check (`da` vs `en`)
      - Qualitative error analysis export (FP/FN CSVs highlighting keyword-hit FPs)
    """
    m_dir = Path(models_dir)
    preds_path = m_dir / "test_predictions.jsonl"
    if not preds_path.exists():
        raise FileNotFoundError(f"Missing predictions file: {preds_path}. Run classifiers.py first.")

    eval_dir = m_dir / "evaluation"
    errors_dir = eval_dir / "error_samples"
    errors_dir.mkdir(parents=True, exist_ok=True)

    by_model: dict[str, list[dict]] = defaultdict(list)
    with preds_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            rec = json.loads(line)
            by_model[str(rec["model_id"])].append(rec)

    training_summary_path = m_dir / "training_summary.json"
    training_summary = (
        json.loads(training_summary_path.read_text(encoding="utf-8"))
        if training_summary_path.exists()
        else {}
    )
    trained_meta = training_summary.get("models_trained", {})

    comparison_rows: list[dict] = []
    regional_rows: list[dict] = []
    model_reports: dict[str, dict] = {}

    for model_id in sorted(by_model.keys()):
        recs = by_model[model_id]
        overall = compute_binary_metrics(
            [r["y_true"] for r in recs],
            [r["y_pred"] for r in recs],
            [r["y_prob"] for r in recs],
        )
        by_location = _slice_metrics(recs, "location_tier")
        by_language = _slice_metrics(recs, "language")

        # Regional error gap (urban vs peripheral)
        reg_gap: dict[str, float | None] = {}
        if "urban" in by_location and "peripheral" in by_location:
            reg_gap = {
                "precision_diff_urban_minus_peripheral": round(
                    by_location["urban"]["precision"] - by_location["peripheral"]["precision"], 4
                ),
                "recall_diff_urban_minus_peripheral": round(
                    by_location["urban"]["recall"] - by_location["peripheral"]["recall"], 4
                ),
                "f1_diff_urban_minus_peripheral": round(
                    by_location["urban"]["f1"] - by_location["peripheral"]["f1"], 4
                ),
            }

        # Error analysis (FP & FN)
        fps = [r for r in recs if r["y_true"] == 0 and r["y_pred"] == 1]
        fns = [r for r in recs if r["y_true"] == 1 and r["y_pred"] == 0]
        fp_keyword_hits = sum(1 for r in fps if r.get("is_keyword_candidate"))
        fps_sorted = sorted(fps, key=lambda r: r["y_prob"], reverse=True)
        fns_sorted = sorted(fns, key=lambda r: r["y_prob"])

        error_rows = [
            {
                "error_type": "FP",
                "model_id": model_id,
                "paragraph_id": r["paragraph_id"],
                "company_id": r["company_id"],
                "company_name": r.get("company_name", ""),
                "language": r.get("language", ""),
                "location_tier": r.get("location_tier", ""),
                "codebook_rule": r.get("codebook_rule", ""),
                "is_keyword_candidate": r.get("is_keyword_candidate", False),
                "ai_keyword_hits": "; ".join(r.get("ai_keyword_hits") or []),
                "y_true": r["y_true"],
                "y_pred": r["y_pred"],
                "y_prob": r["y_prob"],
                "text": r.get("text", ""),
            }
            for r in fps_sorted[:error_sample_size]
        ] + [
            {
                "error_type": "FN",
                "model_id": model_id,
                "paragraph_id": r["paragraph_id"],
                "company_id": r["company_id"],
                "company_name": r.get("company_name", ""),
                "language": r.get("language", ""),
                "location_tier": r.get("location_tier", ""),
                "codebook_rule": r.get("codebook_rule", ""),
                "is_keyword_candidate": r.get("is_keyword_candidate", False),
                "ai_keyword_hits": "; ".join(r.get("ai_keyword_hits") or []),
                "y_true": r["y_true"],
                "y_pred": r["y_pred"],
                "y_prob": r["y_prob"],
                "text": r.get("text", ""),
            }
            for r in fns_sorted[:error_sample_size]
        ]

        err_csv = errors_dir / f"error_analysis_{model_id}.csv"
        fieldnames = [
            "error_type",
            "model_id",
            "paragraph_id",
            "company_id",
            "company_name",
            "language",
            "location_tier",
            "codebook_rule",
            "is_keyword_candidate",
            "ai_keyword_hits",
            "y_true",
            "y_pred",
            "y_prob",
            "text",
        ]
        with err_csv.open("w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(error_rows)

        meta = trained_meta.get(model_id, {})
        comparison_rows.append(
            {
                "model_id": model_id,
                "representation": recs[0]["representation"],
                "classifier": recs[0]["classifier"],
                "cv_best_f1": meta.get("cv_best_score"),
                **overall,
                "fp_with_ai_keyword": fp_keyword_hits,
                "fp_keyword_share": (
                    round(fp_keyword_hits / len(fps), 4) if fps else 0.0
                ),
            }
        )
        for tier, metrics in by_location.items():
            regional_rows.append({"model_id": model_id, "location_tier": tier, **metrics})

        model_reports[model_id] = {
            "overall": overall,
            "by_location_tier": by_location,
            "regional_gap": reg_gap,
            "by_language": by_language,
            "error_summary": {
                "total_fp": len(fps),
                "total_fn": len(fns),
                "fp_with_ai_keyword": fp_keyword_hits,
                "error_sample_csv": err_csv.as_posix(),
            },
        }

    # Select winning model: highest test F1 -> PR-AUC -> Recall
    comparison_rows.sort(
        key=lambda r: (
            r["f1"],
            r["pr_auc"] if r["pr_auc"] is not None else -1.0,
            r["recall"],
        ),
        reverse=True,
    )
    winner = comparison_rows[0]["model_id"]

    # Save CSV tables
    comp_csv = eval_dir / "model_comparison.csv"
    with comp_csv.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(comparison_rows[0].keys()))
        writer.writeheader()
        writer.writerows(comparison_rows)

    reg_csv = eval_dir / "regional_error_check.csv"
    with reg_csv.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(regional_rows[0].keys()))
        writer.writeheader()
        writer.writerows(regional_rows)

    confusion_plot_path = plot_confusion_matrices(
        by_model,
        eval_dir / "confusion_matrices_all_models.png",
    )

    report = {
        "created_at_utc": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "winning_model_id": winner,
        "selection_criterion": "test_f1 > test_pr_auc > test_recall",
        "models_ranked": comparison_rows,
        "detailed_reports": model_reports,
        "outputs": {
            "model_comparison_csv": comp_csv.as_posix(),
            "regional_error_check_csv": reg_csv.as_posix(),
            "error_samples_dir": errors_dir.as_posix(),
            "confusion_matrices_plot": confusion_plot_path.as_posix(),
        },
    }
    report_path = eval_dir / "evaluation_report.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate trained models with overall, regional (urban/peripheral), and error analysis."
    )
    parser.add_argument("--models-dir", default="data/processed/models_pilot03_v1")
    parser.add_argument("--error-sample-size", type=int, default=15)
    args = parser.parse_args()

    report = evaluate_models(
        models_dir=args.models_dir,
        error_sample_size=args.error_sample_size,
    )
    print(f"Winning model: {report['winning_model_id']}")
    print(json.dumps(report["models_ranked"], indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
