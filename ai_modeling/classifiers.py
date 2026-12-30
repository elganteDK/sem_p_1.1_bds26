from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from scipy import sparse
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold

from ai_web_crawler.freeze_pilot03 import sha256_file


REPRESENTATION_SPECS: dict[str, dict[str, str]] = {
    "tfidf": {
        "subdir": "tfidf",
        "train_matrix": "X_train_tfidf.npz",
        "test_matrix": "X_test_tfidf.npz",
        "pool_matrix": "X_pool_tfidf.npz",
        "format": "npz",
    },
    "bge_m3": {
        "subdir": "bge_m3",
        "train_matrix": "X_train_bge_m3.npy",
        "test_matrix": "X_test_bge_m3.npy",
        "pool_matrix": "X_pool_bge_m3.npy",
        "format": "npy",
    },
}

CLASSIFIER_NAMES = ("logreg", "rf")


@dataclass
class LoadedRepresentation:
    name: str
    X_train: Any
    X_test: Any
    y_train: np.ndarray
    y_test: np.ndarray
    groups_train: np.ndarray
    train_rows: list[dict]
    test_rows: list[dict]
    X_pool: Any | None = None
    pool_rows: list[dict] | None = None


def _load_jsonl(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _load_matrix(path: Path, fmt: str) -> Any:
    if fmt == "npz":
        return sparse.load_npz(path)
    if fmt == "npy":
        return np.load(path)
    raise ValueError(f"Unsupported matrix format: {fmt}")


def _assert_id_alignment(expected_ids: list[str], ids_json_path: Path, label: str) -> None:
    actual_ids = json.loads(ids_json_path.read_text(encoding="utf-8"))
    if actual_ids != expected_ids:
        raise ValueError(
            f"Paragraph ID alignment mismatch for {label} ({ids_json_path}): "
            f"expected {len(expected_ids)} IDs, got {len(actual_ids)} IDs."
        )


def representation_is_ready(
    rep_name: str,
    features_dir: str | Path = "data/processed/features_pilot03_v1",
) -> bool:
    spec = REPRESENTATION_SPECS[rep_name]
    rep_dir = Path(features_dir) / spec["subdir"]
    required = [
        rep_dir / spec["train_matrix"],
        rep_dir / spec["test_matrix"],
        rep_dir / "train_paragraph_ids.json",
        rep_dir / "test_paragraph_ids.json",
    ]
    return all(p.exists() for p in required)


def load_representation(
    rep_name: str,
    *,
    features_dir: str | Path = "data/processed/features_pilot03_v1",
    data_dir: str | Path = "data/processed/nlp_pilot03_v1",
    include_pool: bool = False,
) -> LoadedRepresentation:
    """Load cached feature matrices and verify strict `paragraph_id` & `company_id` integrity."""
    if rep_name not in REPRESENTATION_SPECS:
        raise ValueError(f"Unknown representation: {rep_name!r}. Choose from {list(REPRESENTATION_SPECS)}")

    spec = REPRESENTATION_SPECS[rep_name]
    rep_dir = Path(features_dir) / spec["subdir"]
    d_dir = Path(data_dir)

    train_rows = _load_jsonl(d_dir / "train_paragraphs.jsonl")
    test_rows = _load_jsonl(d_dir / "test_paragraphs.jsonl")

    train_cids = {str(r["company_id"]) for r in train_rows}
    test_cids = {str(r["company_id"]) for r in test_rows}
    if train_cids & test_cids:
        raise AssertionError(f"Company leakage detected: {train_cids & test_cids}")

    _assert_id_alignment(
        [r["paragraph_id"] for r in train_rows],
        rep_dir / "train_paragraph_ids.json",
        f"{rep_name}/train",
    )
    _assert_id_alignment(
        [r["paragraph_id"] for r in test_rows],
        rep_dir / "test_paragraph_ids.json",
        f"{rep_name}/test",
    )

    X_train = _load_matrix(rep_dir / spec["train_matrix"], spec["format"])
    X_test = _load_matrix(rep_dir / spec["test_matrix"], spec["format"])

    y_train = np.asarray([int(r["label"]) for r in train_rows], dtype=np.int64)
    y_test = np.asarray([int(r["label"]) for r in test_rows], dtype=np.int64)
    groups_train = np.asarray([str(r["company_id"]) for r in train_rows], dtype=object)

    X_pool = None
    pool_rows = None
    if include_pool:
        pool_matrix_path = rep_dir / spec["pool_matrix"]
        pool_ids_path = rep_dir / "pool_paragraph_ids.json"
        if not pool_matrix_path.exists() or not pool_ids_path.exists():
            raise FileNotFoundError(
                f"Pool matrix missing for '{rep_name}': expected {pool_matrix_path} and {pool_ids_path}"
            )
        pool_rows = _load_jsonl(d_dir / "paragraph_pool_unlabeled.jsonl")
        _assert_id_alignment(
            [r["paragraph_id"] for r in pool_rows],
            pool_ids_path,
            f"{rep_name}/pool",
        )
        X_pool = _load_matrix(pool_matrix_path, spec["format"])

    return LoadedRepresentation(
        name=rep_name,
        X_train=X_train,
        X_test=X_test,
        y_train=y_train,
        y_test=y_test,
        groups_train=groups_train,
        train_rows=train_rows,
        test_rows=test_rows,
        X_pool=X_pool,
        pool_rows=pool_rows,
    )


def build_classifier_and_grid(
    clf_name: str,
    *,
    random_state: int = 42,
) -> tuple[Any, dict[str, list[Any]]]:
    """
    Create the supervised classifier and compact hyperparameter grid specified in `project.md` Section 4:
      - `logreg`: L2-regularized Logistic Regression
      - `rf`: Random Forest
    """
    if clf_name == "logreg":
        # L2 regularization with `lbfgs` and `alpha = 1/C` (warning-free on scikit-learn >= 1.10)
        estimator = LogisticRegression(
            solver="lbfgs",
            class_weight="balanced",
            max_iter=2000,
            random_state=random_state,
        )
        param_grid = {"alpha": [0.1, 0.2, 0.5, 1.0, 2.0, 4.0, 10.0, 20.0]}
        return estimator, param_grid

    if clf_name == "rf":
        estimator = RandomForestClassifier(
            n_estimators=400,
            class_weight="balanced_subsample",
            random_state=random_state,
            n_jobs=-1,
        )
        param_grid = {
            "max_depth": [None, 10, 20],
            "min_samples_leaf": [1, 2, 4],
        }
        return estimator, param_grid

    raise ValueError(f"Unknown classifier: {clf_name!r}. Choose from {CLASSIFIER_NAMES}")


def train_models(
    *,
    representations: list[str] | None = None,
    classifiers: list[str] | None = None,
    data_dir: str | Path = "data/processed/nlp_pilot03_v1",
    features_dir: str | Path = "data/processed/features_pilot03_v1",
    output_dir: str | Path = "data/processed/models_pilot03_v1",
    cv_splits: int = 5,
    scoring: str = "f1",
    threshold: float = 0.5,
    random_state: int = 42,
) -> dict:
    """
    Train all requested `(representation, classifier)` configurations using
    `StratifiedGroupKFold` grouped by `company_id` on the 80% training split,
    and save fitted models + held-out test probability predictions.
    """
    rep_list = list(representations or REPRESENTATION_SPECS.keys())
    clf_list = list(classifiers or CLASSIFIER_NAMES)

    out_path = Path(output_dir)
    models_dir = out_path / "artifacts"
    models_dir.mkdir(parents=True, exist_ok=True)

    trained_configs: dict[str, dict] = {}
    skipped_reps: list[str] = []
    test_predictions: list[dict] = []

    for rep_name in rep_list:
        if not representation_is_ready(rep_name, features_dir):
            print(f"[classifiers] Skipping '{rep_name}' (cached matrices not found in {features_dir})")
            skipped_reps.append(rep_name)
            continue

        rep = load_representation(rep_name, features_dir=features_dir, data_dir=data_dir)
        unique_groups = len(set(rep.groups_train.tolist()))
        n_splits = min(cv_splits, unique_groups)
        if n_splits < 2:
            raise ValueError(
                f"Need at least 2 distinct training companies for grouped CV, got {unique_groups}"
            )
        cv = StratifiedGroupKFold(n_splits=n_splits)

        for clf_name in clf_list:
            model_id = f"{rep_name}__{clf_name}"
            print(f"[classifiers] Training {model_id} (CV={n_splits}-fold StratifiedGroupKFold, scoring={scoring})...")
            estimator, param_grid = build_classifier_and_grid(clf_name, random_state=random_state)

            grid = GridSearchCV(
                estimator=estimator,
                param_grid=param_grid,
                cv=cv,
                scoring=scoring,
                refit=True,
                n_jobs=1,
            )
            grid.fit(rep.X_train, rep.y_train, groups=rep.groups_train)

            best_model = grid.best_estimator_
            model_path = models_dir / f"{model_id}.joblib"
            joblib.dump(best_model, model_path)

            test_proba = best_model.predict_proba(rep.X_test)[:, 1]
            test_pred = (test_proba >= threshold).astype(int)

            for row, prob, pred in zip(rep.test_rows, test_proba, test_pred):
                test_predictions.append(
                    {
                        "model_id": model_id,
                        "representation": rep_name,
                        "classifier": clf_name,
                        "paragraph_id": row["paragraph_id"],
                        "company_id": str(row["company_id"]),
                        "company_name": row.get("company_name", ""),
                        "language": row.get("language", ""),
                        "location_tier": row.get("location_tier", "unknown"),
                        "urban_hub": row.get("urban_hub", "unknown"),
                        "in_manual_review_30": bool(row.get("in_manual_review_30")),
                        "is_keyword_candidate": bool(row.get("is_keyword_candidate")),
                        "ai_keyword_hits": row.get("ai_keyword_hits") or [],
                        "codebook_rule": row.get("codebook_rule", ""),
                        "y_true": int(row["label"]),
                        "y_prob": round(float(prob), 6),
                        "y_pred": int(pred),
                        "threshold": threshold,
                        "text": row.get("text", ""),
                    }
                )

            trained_configs[model_id] = {
                "model_id": model_id,
                "representation": rep_name,
                "classifier": clf_name,
                "best_params": grid.best_params_,
                "cv_best_score": round(float(grid.best_score_), 4),
                "cv_scoring": scoring,
                "cv_splits": n_splits,
                "threshold": threshold,
                "artifact_path": model_path.as_posix(),
                "artifact_sha256": sha256_file(model_path),
            }

    if not trained_configs:
        raise RuntimeError(
            f"No models were trained. Checked representations: {rep_list}; skipped: {skipped_reps}"
        )

    preds_path = out_path / "test_predictions.jsonl"
    with preds_path.open("w", encoding="utf-8") as handle:
        for rec in test_predictions:
            handle.write(json.dumps(rec, ensure_ascii=False) + "\n")

    summary = {
        "created_at_utc": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "data_dir": Path(data_dir).as_posix(),
        "features_dir": Path(features_dir).as_posix(),
        "random_state": random_state,
        "models_trained": trained_configs,
        "representations_skipped": skipped_reps,
        "test_predictions_file": preds_path.as_posix(),
        "test_predictions_sha256": sha256_file(preds_path),
    }
    (out_path / "training_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train L2 Logistic Regression & Random Forest across cached TF-IDF and BGE-M3 features."
    )
    parser.add_argument(
        "--representations",
        nargs="+",
        default=list(REPRESENTATION_SPECS.keys()),
        choices=list(REPRESENTATION_SPECS.keys()),
    )
    parser.add_argument(
        "--classifiers",
        nargs="+",
        default=list(CLASSIFIER_NAMES),
        choices=list(CLASSIFIER_NAMES),
    )
    parser.add_argument("--data-dir", default="data/processed/nlp_pilot03_v1")
    parser.add_argument("--features-dir", default="data/processed/features_pilot03_v1")
    parser.add_argument("--output-dir", default="data/processed/models_pilot03_v1")
    parser.add_argument("--cv-splits", type=int, default=5)
    parser.add_argument("--scoring", default="f1")
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    summary = train_models(
        representations=args.representations,
        classifiers=args.classifiers,
        data_dir=args.data_dir,
        features_dir=args.features_dir,
        output_dir=args.output_dir,
        cv_splits=args.cv_splits,
        scoring=args.scoring,
        threshold=args.threshold,
        random_state=args.seed,
    )
    print(json.dumps(summary["models_trained"], indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
