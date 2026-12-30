"""Score completed manual audit CSVs and write audit_metrics.json.

Validates that filled ``manual_label`` values are strictly ``0`` or ``1``
(ignoring blank unreviewed rows) and that prediction columns are strictly binary
``0``/``1`` unless ``--min-count`` is explicitly supplied to threshold paragraph
counts (e.g. ``>= 1``). Supports scoring one or more prediction columns
head-to-head on the same CSV and saves results atomically.

Usage:
    python -m pipeline.score_audit --audit-dir outputs/run2_repro/verifiers/gemini_historical/audit --pred-col llm_verified_ai_ge1
    python -m pipeline.score_audit --csv outputs/run2_repro/audit/model_comparison_sample.csv --pred-col left_llm_verified_ai_ge1 --pred-col right_llm_verified_ai_ge1
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Any

from pipeline.common import atomic_write_json, sha256_file, utc_now_iso


def score_csv(
    csv_path: Path,
    pred_col: str,
    label_col: str = "manual_label",
    *,
    min_count: int | None = None,
) -> dict[str, Any]:
    with csv_path.open("r", encoding="utf-8-sig", newline="") as fh:
        rows = list(csv.DictReader(fh))
    if not rows:
        return {"file": csv_path.as_posix(), "pred_col": pred_col, "n_total": 0, "n_scored": 0}
    if label_col not in rows[0]:
        raise ValueError(f"{csv_path} missing label column '{label_col}'")
    if pred_col not in rows[0]:
        raise ValueError(f"{csv_path} missing prediction column '{pred_col}'")

    tp = fp = fn = tn = 0
    for i, r in enumerate(rows, 1):
        raw_y = str(r.get(label_col) or "").strip()
        if raw_y == "":
            continue
        if raw_y not in {"0", "1"}:
            raise ValueError(f"{csv_path} row {i}: invalid {label_col}={raw_y!r} (expected '0' or '1')")
        y = int(raw_y)

        raw_p = str(r.get(pred_col) or "").strip()
        if raw_p == "":
            raise ValueError(f"{csv_path} row {i}: empty prediction value in '{pred_col}'")
        p_num = float(raw_p)
        if min_count is not None:
            p = int(p_num >= min_count)
        else:
            if p_num not in (0.0, 1.0):
                raise ValueError(
                    f"{csv_path} row {i}: non-binary {pred_col}={raw_p!r}. "
                    "Use a binary 0/1 prediction column or pass --min-count (e.g. --min-count 1)."
                )
            p = int(p_num)

        if p == 1 and y == 1:
            tp += 1
        elif p == 1 and y == 0:
            fp += 1
        elif p == 0 and y == 1:
            fn += 1
        else:
            tn += 1

    n_scored = tp + fp + fn + tn
    prec = round(tp / (tp + fp), 4) if (tp + fp) else None
    rec = round(tp / (tp + fn), 4) if (tp + fn) else None
    f1 = (
        round(2 * prec * rec / (prec + rec), 4)
        if (prec is not None and rec is not None and (prec + rec) > 0)
        else None
    )
    acc = round((tp + tn) / n_scored, 4) if n_scored else None
    out: dict[str, Any] = {
        "file": csv_path.as_posix(),
        "sha256": sha256_file(csv_path),
        "pred_col": pred_col,
        "n_total": len(rows),
        "n_scored": n_scored,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "precision": prec,
        "recall": rec,
        "f1": f1,
        "accuracy": acc,
    }
    if min_count is not None:
        out["min_count"] = int(min_count)
    return out


def _parse_pred_cols(raw_cols: list[str]) -> list[str]:
    cols: list[str] = []
    for item in raw_cols:
        for sub in item.split(","):
            s = sub.strip()
            if s and s not in cols:
                cols.append(s)
    if not cols:
        raise ValueError("At least one --pred-col must be specified")
    return cols


def main() -> None:
    parser = argparse.ArgumentParser(description="Score filled manual audit CSVs.")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--audit-dir", type=Path, help="Directory containing *.csv audit files")
    group.add_argument("--csv", type=Path, help="Single audit CSV file")
    parser.add_argument(
        "--pred-col",
        action="append",
        required=True,
        help="Automated prediction column(s) (0/1); repeat or comma-separate for head-to-head comparison",
    )
    parser.add_argument("--label-col", default="manual_label")
    parser.add_argument(
        "--min-count",
        type=int,
        default=None,
        help="Optional threshold when scoring a paragraph-count column (e.g. --min-count 1)",
    )
    parser.add_argument("--out", type=Path, default=None, help="Output JSON path")
    args = parser.parse_args()

    pred_cols = _parse_pred_cols(args.pred_col)
    if args.csv:
        results = [
            score_csv(args.csv, col, args.label_col, min_count=args.min_count)
            for col in pred_cols
        ]
        payload = {"created_at_utc": utc_now_iso(), "results": results}
        out_path = args.out or args.csv.with_suffix(".metrics.json")
    else:
        csv_files = sorted(args.audit_dir.glob("*.csv"))
        results = [
            score_csv(p, col, args.label_col, min_count=args.min_count)
            for p in csv_files
            for col in pred_cols
        ]
        payload = {
            "created_at_utc": utc_now_iso(),
            "audit_dir": args.audit_dir.as_posix(),
            "results": results,
        }
        out_path = args.out or (args.audit_dir / "audit_metrics.json")

    atomic_write_json(out_path, payload)
    print(f"Wrote {out_path}")
    for r in payload["results"]:
        print(
            f"  {Path(r['file']).name} [{r['pred_col']}]: scored={r['n_scored']}/{r['n_total']} | "
            f"TP={r.get('tp', 0)} FP={r.get('fp', 0)} FN={r.get('fn', 0)} TN={r.get('tn', 0)} | "
            f"P={r.get('precision')} R={r.get('recall')} F1={r.get('f1')} Acc={r.get('accuracy')}"
        )


if __name__ == "__main__":
    main()
