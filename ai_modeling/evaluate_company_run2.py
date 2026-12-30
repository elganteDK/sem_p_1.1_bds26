from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)


DEFAULT_OUTPUT_DIR = Path("data/processed/run2_company_evaluation")
DEFAULT_CORPUS = Path("data/processed/nlp_run2_v1/combined_paragraphs_with_splits.jsonl")
DEFAULT_RUN2_LABELS = Path("data/processed/nlp_run2_v1/run2_labeling_sample_500.csv")
DEFAULT_MODELS = [
    ("tfidf_logreg_v3_raw", Path("data/processed/models_tfidf_v3/test_predictions_tfidf_v3.jsonl"), "p_logreg_cal", 0.210198),
    ("tfidf_logreg_v3_gated", Path("data/processed/models_tfidf_v3/test_predictions_tfidf_v3.jsonl"), "p_logreg_gated", 0.210198),
    ("tfidf_rf_v3_raw", Path("data/processed/models_tfidf_v3/test_predictions_tfidf_v3.jsonl"), "p_rf_cal", 0.176246),
    ("tfidf_rf_v3_gated", Path("data/processed/models_tfidf_v3/test_predictions_tfidf_v3.jsonl"), "p_rf_gated", 0.176246),
    ("bge_m3_logreg_v3_raw", Path("data/processed/run2_bge_m3_v3/test_predictions_bge_m3_v3.jsonl"), "p_bge_logreg_cal", 0.404352),
    ("bge_m3_logreg_v3_gated", Path("data/processed/run2_bge_m3_v3/test_predictions_bge_m3_v3.jsonl"), "p_bge_logreg_gated", 0.404352),
    ("bge_m3_rf_v3_raw", Path("data/processed/run2_bge_m3_v3/test_predictions_bge_m3_v3.jsonl"), "p_bge_rf_cal", 0.328836),
    ("bge_m3_rf_v3_gated", Path("data/processed/run2_bge_m3_v3/test_predictions_bge_m3_v3.jsonl"), "p_bge_rf_gated", 0.328836),
    ("gemini_raw", Path("data/processed/run2_gemini_v1/test_predictions_gemini.jsonl"), "p_gemini", 0.5),
    ("gemini_kw_gated", Path("data/processed/run2_gemini_v1/test_predictions_gemini.jsonl"), "p_gemini", 0.5),
]


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8-sig")
        return
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _load_run2_labels(path: Path) -> dict[str, dict[str, str]]:
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return {
        str(row["paragraph_id"]): {
            "label": str(row.get("label") or "").strip(),
            "codebook_rule": str(row.get("codebook_rule") or "").strip(),
        }
        for row in csv.DictReader(handle)
        if str(row.get("paragraph_id") or "").strip()
        }


def _gated_probability(record: dict[str, Any], probability_field: str, gated: bool) -> float:
    probability = float(record[probability_field])
    return probability if not gated or bool(record.get("has_ai_keyword")) else 0.0


def aggregate_company_predictions(
    paragraph_predictions: list[dict[str, Any]],
    corpus_by_paragraph: dict[str, dict[str, Any]],
    *,
    model_id: str,
    probability_field: str,
    threshold: float,
    gated: bool = False,
    min_positive_paragraphs: int = 1,
) -> list[dict[str, Any]]:
    """Aggregate held-out paragraph predictions to one decision per company."""
    by_company: dict[str, list[tuple[dict[str, Any], dict[str, Any]]]] = defaultdict(list)
    for prediction in paragraph_predictions:
        paragraph_id = str(prediction["paragraph_id"])
        if paragraph_id not in corpus_by_paragraph:
            raise KeyError(f"Paragraph {paragraph_id} is missing from the labeled corpus.")
        by_company[str(prediction["company_id"])].append(
            (prediction, corpus_by_paragraph[paragraph_id])
        )

    company_rows: list[dict[str, Any]] = []
    for company_id, pairs in sorted(by_company.items()):
        first_meta = pairs[0][1]
        scored = [
            {
                **meta,
                **prediction,
                "score": _gated_probability(prediction, probability_field, gated),
            }
            for prediction, meta in pairs
        ]
        scored.sort(key=lambda row: (-row["score"], str(row["paragraph_id"])))
        positive_paragraphs = [row for row in scored if row["score"] >= threshold]
        y_true = int(any(int(row["label"]) == 1 for row in scored))
        y_pred = int(len(positive_paragraphs) >= min_positive_paragraphs)
        if y_true == 1 and y_pred == 1:
            error_type = "TP"
        elif y_true == 0 and y_pred == 1:
            error_type = "FP"
        elif y_true == 1 and y_pred == 0:
            error_type = "FN"
        else:
            error_type = "TN"

        fp_reason_counts: dict[str, int] = defaultdict(int)
        for row in positive_paragraphs:
            if int(row["label"]) == 0:
                rule = str(row.get("codebook_rule") or "unknown")
                fp_reason_counts[rule] += 1

        company_rows.append(
            {
                "model_id": model_id,
                "company_id": company_id,
                "company_name": first_meta.get("company_name", ""),
                "location_tier": first_meta.get("location_tier", "unknown"),
                "language_mix": (
                    "mixed"
                    if len({row.get("language") for row in scored}) > 1
                    else next(iter({row.get("language") for row in scored}), "unknown")
                ),
                "source_run": first_meta.get("source_run", ""),
                "nace_group": first_meta.get("nace_group", ""),
                "threshold": round(float(threshold), 6),
                "minimum_positive_paragraphs": min_positive_paragraphs,
                "labeled_paragraphs": len(scored),
                "true_positive_paragraphs": sum(int(row["label"]) for row in scored),
                "predicted_positive_paragraphs": len(positive_paragraphs),
                "company_true": y_true,
                "company_score": round(float(scored[0]["score"]), 6),
                "company_pred": y_pred,
                "error_type": error_type,
                "has_ai_keyword_in_top_evidence": bool(scored[0].get("has_ai_keyword")),
                "false_positive_rule_counts": dict(sorted(fp_reason_counts.items())),
                "evidence": [
                    {
                        "paragraph_id": row["paragraph_id"],
                        "label": int(row["label"]),
                        "codebook_rule": row.get("codebook_rule", ""),
                        "has_ai_keyword": bool(row.get("has_ai_keyword")),
                        "language": row.get("language", ""),
                        "score": round(float(row["score"]), 6),
                        "paragraph_pred": int(row["score"] >= threshold),
                        "text": row.get("text", ""),
                    }
                    for row in scored[:5]
                ],
            }
        )
    return company_rows


def _metric_block(rows: list[dict[str, Any]], n_bootstrap: int, seed: int) -> dict[str, Any]:
    y_true = np.array([row["company_true"] for row in rows], dtype=int)
    y_pred = np.array([row["company_pred"] for row in rows], dtype=int)
    scores = np.array([row["company_score"] for row in rows], dtype=float)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    metrics = {
        "companies": len(rows),
        "positives": int(y_true.sum()),
        "negatives": int((y_true == 0).sum()),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "pr_auc": (
            round(float(average_precision_score(y_true, scores)), 4)
            if len(set(y_true.tolist())) == 2
            else None
        ),
        "tp": int(tp),
        "fp": int(fp),
        "fn": int(fn),
        "tn": int(tn),
    }
    if n_bootstrap and len(rows):
        rng = np.random.default_rng(seed)
        samples = {"precision": [], "recall": [], "f1": []}
        for _ in range(n_bootstrap):
            indices = rng.integers(0, len(rows), size=len(rows))
            yt, yp = y_true[indices], y_pred[indices]
            samples["precision"].append(float(precision_score(yt, yp, zero_division=0)))
            samples["recall"].append(float(recall_score(yt, yp, zero_division=0)))
            samples["f1"].append(float(f1_score(yt, yp, zero_division=0)))
        metrics["bootstrap_95ci"] = {
            name: {
                "low": round(float(np.percentile(values, 2.5)), 4),
                "high": round(float(np.percentile(values, 97.5)), 4),
            }
            for name, values in samples.items()
        }
    return metrics


def _error_rows(company_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    errors = []
    for company in company_rows:
        if company["error_type"] not in {"FP", "FN"}:
            continue
        evidence = company["evidence"]
        errors.append(
            {
                "model_id": company["model_id"],
                "company_id": company["company_id"],
                "company_name": company["company_name"],
                "location_tier": company["location_tier"],
                "source_run": company["source_run"],
                "nace_group": company["nace_group"],
                "error_type": company["error_type"],
                "company_true": company["company_true"],
                "company_pred": company["company_pred"],
                "company_score": company["company_score"],
                "labeled_paragraphs": company["labeled_paragraphs"],
                "true_positive_paragraphs": company["true_positive_paragraphs"],
                "predicted_positive_paragraphs": company["predicted_positive_paragraphs"],
                "false_positive_rule_counts": json.dumps(
                    company["false_positive_rule_counts"], ensure_ascii=False
                ),
                "top_evidence": json.dumps(evidence, ensure_ascii=False),
            }
        )
    return sorted(errors, key=lambda row: (row["error_type"], -row["company_score"]))


def _plot_confusion_matrices(comparisons: list[dict[str, Any]], output_path: Path) -> None:
    primary = [row for row in comparisons if row["minimum_positive_paragraphs"] == 1]
    columns = 2
    rows = (len(primary) + columns - 1) // columns
    figure, axes = plt.subplots(rows, columns, figsize=(11, 4.2 * rows), constrained_layout=True)
    axes_array = np.asarray(axes, dtype=object).reshape(-1)
    for ax in axes_array[len(primary) :]:
        ax.set_axis_off()
    image = None
    for ax, comparison in zip(axes_array, primary):
        counts = np.array(
            [[comparison["tn"], comparison["fp"]], [comparison["fn"], comparison["tp"]]]
        )
        shares = counts / counts.sum(axis=1, keepdims=True)
        image = ax.imshow(shares, cmap="Blues", vmin=0, vmax=1)
        ax.set_xticks([0, 1], labels=["Negative", "Positive"])
        ax.set_yticks([0, 1], labels=["Negative", "Positive"])
        ax.set_xlabel("Predicted company class")
        ax.set_ylabel("True company class")
        ax.set_title(comparison["model_id"], fontweight="bold")
        for row in range(2):
            for column in range(2):
                share = shares[row, column]
                ax.text(
                    column,
                    row,
                    f"{counts[row, column]}\n{share:.1%}",
                    ha="center",
                    va="center",
                    color="white" if share > 0.5 else "black",
                    fontweight="bold",
                )
    figure.suptitle("Run 2 Company-Level Confusion Matrices (>=1 paragraph)", fontweight="bold")
    if image is not None:
        colorbar = figure.colorbar(image, ax=axes_array[: len(primary)].tolist(), shrink=0.7)
        colorbar.set_label("Percentage within true company class")
    figure.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(figure)


def evaluate_company_run2(
    *,
    corpus_path: Path = DEFAULT_CORPUS,
    run2_labels_path: Path = DEFAULT_RUN2_LABELS,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    n_bootstrap: int = 1000,
    seed: int = 42,
) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    corpus_by_paragraph = {
        str(row["paragraph_id"]): row
        for row in _load_jsonl(corpus_path)
        if row.get("split") == "test"
    }
    run2_labels = _load_run2_labels(run2_labels_path)
    for paragraph_id, row in corpus_by_paragraph.items():
        if paragraph_id in run2_labels:
            row = dict(row)
            row.update(run2_labels[paragraph_id])
            corpus_by_paragraph[paragraph_id] = row
    all_comparisons: list[dict[str, Any]] = []
    all_errors: list[dict[str, Any]] = []
    all_slices: list[dict[str, Any]] = []

    prediction_cache: dict[Path, list[dict[str, Any]]] = {}
    for model_id, prediction_path, probability_field, threshold in DEFAULT_MODELS:
        predictions = prediction_cache.setdefault(prediction_path, _load_jsonl(prediction_path))
        mismatched = set(corpus_by_paragraph) ^ {str(row["paragraph_id"]) for row in predictions}
        if mismatched:
            raise ValueError(
                f"{model_id} predictions do not exactly match held-out corpus rows; "
                f"{len(mismatched)} paragraph IDs differ."
            )
        gated = model_id.endswith("_gated")
        for minimum in (1, 2):
            company_rows = aggregate_company_predictions(
                predictions,
                corpus_by_paragraph,
                model_id=model_id,
                probability_field=probability_field,
                threshold=threshold,
                gated=gated,
                min_positive_paragraphs=minimum,
            )
            unique_ids = {row["company_id"] for row in company_rows}
            if len(unique_ids) != len(company_rows):
                raise AssertionError("Company evaluation contains duplicate company_id rows.")
            metrics = _metric_block(company_rows, n_bootstrap=n_bootstrap, seed=seed)
            comparison = {
                "model_id": model_id,
                "threshold": threshold,
                "minimum_positive_paragraphs": minimum,
                **metrics,
            }
            all_comparisons.append(comparison)
            if minimum == 1:
                for slice_key in ("location_tier", "language_mix"):
                    for slice_value in sorted(
                        {str(row[slice_key]) for row in company_rows}
                    ):
                        subset = [
                            row
                            for row in company_rows
                            if str(row[slice_key]) == slice_value
                        ]
                        all_slices.append(
                            {
                                "model_id": model_id,
                                "slice_key": slice_key,
                                "slice_value": slice_value,
                                **_metric_block(
                                    subset, n_bootstrap=n_bootstrap, seed=seed
                                ),
                            }
                        )
                model_slug = model_id.replace(":", "_").replace("/", "_")
                _write_jsonl(
                    output_dir / f"company_predictions_{model_slug}.jsonl",
                    company_rows,
                )
                _write_csv(
                    output_dir / f"company_errors_{model_slug}.csv",
                    _error_rows(company_rows),
                )
                all_errors.extend(_error_rows(company_rows))

    primary = [row for row in all_comparisons if row["minimum_positive_paragraphs"] == 1]
    primary.sort(
        key=lambda row: (
            row["f1"],
            row["pr_auc"] if row["pr_auc"] is not None else -1,
            row["recall"],
        ),
        reverse=True,
    )
    primary_stage1 = [
        row
        for row in primary
        if row["model_id"].startswith(("tfidf_", "bge_m3_"))
    ]
    _write_csv(output_dir / "company_model_comparison.csv", all_comparisons)
    _write_csv(output_dir / "company_slice_metrics.csv", all_slices)
    _write_csv(output_dir / "company_errors_all_models.csv", all_errors)
    _plot_confusion_matrices(
        primary,
        output_dir / "company_confusion_matrices.png",
    )

    report = {
        "evaluation_unit": "company_id",
        "source_evaluation": "held-out sampled paragraphs",
        "test_paragraphs": len(corpus_by_paragraph),
        "test_companies": len(
            {str(row["company_id"]) for row in corpus_by_paragraph.values()}
        ),
        "primary_rule": "at least one paragraph score >= model threshold",
        "selection_criterion": "company_f1 > company_pr_auc > company_recall",
        "winning_all_setup": primary[0]["model_id"],
        "winning_stage1_setup": primary_stage1[0]["model_id"],
        "operational_stage1_model": "bge_m3_logreg_v3",
        "operational_note": (
            "Company-level benchmarking does not automatically replace the fixed deployment "
            "artifact; threshold, artifact checksums, and deployment configuration remain "
            "governed by the pipeline configuration."
        ),
        "models_ranked_primary": primary,
        "models_ranked_stage1": primary_stage1,
        "all_comparisons": all_comparisons,
        "slice_metrics": all_slices,
        "limitation": (
            "Company truth is aggregated from labeled benchmark paragraphs, not a complete "
            "audit of every offering paragraph belonging to the company."
        ),
        "outputs": {
            "company_model_comparison_csv": str(
                (output_dir / "company_model_comparison.csv").as_posix()
            ),
            "company_errors_all_models_csv": str(
                (output_dir / "company_errors_all_models.csv").as_posix()
            ),
            "company_slice_metrics_csv": str(
                (output_dir / "company_slice_metrics.csv").as_posix()
            ),
            "company_confusion_matrices_plot": str(
                (output_dir / "company_confusion_matrices.png").as_posix()
            ),
        },
    }
    (output_dir / "company_evaluation_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Aggregate cached Run 2 test predictions and evaluate at company_id level."
    )
    parser.add_argument("--corpus", type=Path, default=DEFAULT_CORPUS)
    parser.add_argument("--run2-labels", type=Path, default=DEFAULT_RUN2_LABELS)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--bootstrap", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    report = evaluate_company_run2(
        corpus_path=args.corpus,
        run2_labels_path=args.run2_labels,
        output_dir=args.output_dir,
        n_bootstrap=args.bootstrap,
        seed=args.seed,
    )
    print(
        json.dumps(
            {
                "test_companies": report["test_companies"],
                "winning_stage1_setup": report["winning_stage1_setup"],
                "winning_all_setup": report["winning_all_setup"],
                "output_dir": args.output_dir.as_posix(),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
