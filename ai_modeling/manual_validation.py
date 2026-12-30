from __future__ import annotations

import argparse
import csv
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score


KEY_LQ_HUBS = frozenset({"Ballerup", "Rudersdal", "Silkeborg"})


def _load_top_paragraphs(
    pool_jsonl: Path,
    pool_preds_jsonl: Path,
) -> dict[str, list[dict]]:
    text_by_pid: dict[str, tuple[str, str]] = {}
    with pool_jsonl.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            text_by_pid[str(row["paragraph_id"])] = (
                str(row.get("page_url") or ""),
                str(row.get("text") or ""),
            )

    by_company: dict[str, list[dict]] = defaultdict(list)
    with pool_preds_jsonl.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            pred = json.loads(line)
            pid = str(pred["paragraph_id"])
            url, text = text_by_pid.get(pid, (str(pred.get("page_url") or ""), ""))
            by_company[str(pred["company_id"])].append(
                {
                    "paragraph_id": pid,
                    "y_prob": float(pred["y_prob"]),
                    "y_pred": int(pred["y_pred"]),
                    "url": url,
                    "text": text,
                }
            )

    for cid in by_company:
        by_company[cid].sort(key=lambda r: r["y_prob"], reverse=True)
    return by_company


def generate_validation_sheet(
    *,
    company_map_csv: str | Path = "data/processed/spatial_pilot03_v1/company_municipality_map.csv",
    frozen_companies_json: str | Path = "data/processed/pilot-03-frozen-v1/company_corpus_frozen.json",
    pool_jsonl: str | Path = "data/processed/nlp_pilot03_v1/paragraph_pool_unlabeled.jsonl",
    pool_preds_jsonl: str | Path = "data/processed/models_pilot03_v1/aggregation/paragraph_predictions_pool.jsonl",
    output_csv: str | Path = "data/processed/models_pilot03_v1/manual_firm_validation_sheet.csv",
    random_pos_sample: int = 15,
    seed: int = 42,
) -> dict:
    with Path(company_map_csv).open("r", encoding="utf-8-sig", newline="") as handle:
        firms = list(csv.DictReader(handle))

    frozen_urls = {
        str(c["company_id"]): str(c.get("source_url") or c.get("start_url") or "")
        for c in json.loads(Path(frozen_companies_json).read_text(encoding="utf-8"))
    }
    top_paras = _load_top_paragraphs(Path(pool_jsonl), Path(pool_preds_jsonl))

    selected: dict[str, tuple[str, dict]] = {}

    # 1. All predicted-0 firms (FN check)
    for f in firms:
        if int(f["is_ai_marketing_ge1"]) == 0:
            selected[f["company_id"]] = ("pred_0_fn_check", f)

    # 2. All borderline firms with exactly 1 positive paragraph (>=1 vs >=2 check)
    for f in firms:
        if int(f["positive_paragraphs_count"]) == 1:
            selected[f["company_id"]] = ("borderline_count_1", f)

    # 3. All firms in key LQ spotlight hubs (Ballerup, Rudersdal, Silkeborg)
    for f in firms:
        if f.get("kommune_name") in KEY_LQ_HUBS and f["company_id"] not in selected:
            selected[f["company_id"]] = ("key_lq_hub", f)

    # 4. Random sample of confident predicted-1 firms (count >= 2)
    candidates = [
        f
        for f in firms
        if int(f["is_ai_marketing_ge2"]) == 1 and f["company_id"] not in selected
    ]
    rng = random.Random(seed)
    candidates.sort(key=lambda r: str(r["company_id"]))
    rng.shuffle(candidates)
    for f in candidates[:random_pos_sample]:
        selected[f["company_id"]] = ("random_pred_1_sample", f)

    group_order = {
        "borderline_count_1": 0,
        "pred_0_fn_check": 1,
        "key_lq_hub": 2,
        "random_pred_1_sample": 3,
    }
    ordered = sorted(
        selected.values(),
        key=lambda pair: (group_order.get(pair[0], 9), -float(pair[1]["max_paragraph_prob"])),
    )

    out_rows: list[dict] = []
    for group_name, f in ordered:
        cid = str(f["company_id"])
        paras = top_paras.get(cid, [])
        p1 = paras[0] if len(paras) >= 1 else {"y_prob": "", "url": "", "text": ""}
        p2 = paras[1] if len(paras) >= 2 else {"y_prob": "", "url": "", "text": ""}
        out_rows.append(
            {
                "validation_group": group_name,
                "company_id": cid,
                "company_name": f.get("company_name", ""),
                "kommune_name": f.get("kommune_name", ""),
                "location_tier": f.get("location_tier", ""),
                "website_url": frozen_urls.get(cid, ""),
                "offering_paragraphs_total": f.get("offering_paragraphs_total", ""),
                "positive_paragraphs_count": f.get("positive_paragraphs_count", ""),
                "is_ai_marketing_ge1": f.get("is_ai_marketing_ge1", ""),
                "is_ai_marketing_ge2": f.get("is_ai_marketing_ge2", ""),
                "max_paragraph_prob": f.get("max_paragraph_prob", ""),
                "top_1_prob": round(float(p1["y_prob"]), 4) if p1["y_prob"] != "" else "",
                "top_1_url": p1["url"],
                "top_1_text": p1["text"],
                "top_2_prob": round(float(p2["y_prob"]), 4) if p2["y_prob"] != "" else "",
                "top_2_text": p2["text"],
                "manual_label": "",
                "manual_note": "",
            }
        )

    out_path = Path(output_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(out_rows[0].keys()))
        writer.writeheader()
        writer.writerows(out_rows)

    counts = Counter(r["validation_group"] for r in out_rows)
    return {
        "output_csv": out_path.as_posix(),
        "total_firms_to_review": len(out_rows),
        "by_group": dict(sorted(counts.items())),
    }


def score_validation_sheet(
    sheet_csv: str | Path = "data/processed/models_pilot03_v1/manual_firm_validation_sheet.csv",
    company_predictions_csv: str | Path = "data/processed/models_pilot03_v1/aggregation/company_predictions.csv",
) -> dict:
    with Path(sheet_csv).open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))

    labeled = [r for r in rows if str(r.get("manual_label") or "").strip() in {"0", "1"}]
    if not labeled:
        raise ValueError(
            f"No rows have manual_label filled (0/1) in {sheet_csv} yet."
        )

    y_true = [int(r["manual_label"].strip()) for r in labeled]
    results = {}
    for col in ("is_ai_marketing_ge1", "is_ai_marketing_ge2"):
        y_pred = [int(r[col]) for r in labeled]
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
        results[col] = {
            "n": len(labeled),
            "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
            "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
            "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
            "tp": int(tp),
            "fp": int(fp),
            "fn": int(fn),
            "tn": int(tn),
        }

    threshold_metrics: dict[str, dict] = {}
    preds_path = Path(company_predictions_csv)
    if preds_path.exists():
        with preds_path.open("r", encoding="utf-8-sig", newline="") as handle:
            comp_by_id = {str(r["company_id"]): r for r in csv.DictReader(handle)}
        for tag in ("p50", "p60", "p70"):
            ge1_col = f"is_ai_ge1_{tag}"
            ge2_col = f"is_ai_ge2_{tag}"
            if all(
                str(r["company_id"]) in comp_by_id
                and ge1_col in comp_by_id[str(r["company_id"])]
                for r in labeled
            ):
                threshold_metrics[tag] = {}
                for rule_name, c_name in (("ge1", ge1_col), ("ge2", ge2_col)):
                    yp = [int(comp_by_id[str(r["company_id"])][c_name]) for r in labeled]
                    tn, fp, fn, tp = confusion_matrix(y_true, yp, labels=[0, 1]).ravel()
                    threshold_metrics[tag][rule_name] = {
                        "n": len(labeled),
                        "precision": round(float(precision_score(y_true, yp, zero_division=0)), 4),
                        "recall": round(float(recall_score(y_true, yp, zero_division=0)), 4),
                        "f1": round(float(f1_score(y_true, yp, zero_division=0)), 4),
                        "tp": int(tp),
                        "fp": int(fp),
                        "fn": int(fn),
                        "tn": int(tn),
                    }

    borderline = [r for r in labeled if r["validation_group"] == "borderline_count_1"]
    hub_check = {}
    for hub in sorted(KEY_LQ_HUBS):
        sub = [r for r in labeled if r["kommune_name"] == hub]
        if sub:
            hub_check[hub] = {
                "checked": len(sub),
                "confirmed_ai_1": sum(int(r["manual_label"]) for r in sub),
            }

    out = {
        "rows_labeled": len(labeled),
        "rows_total": len(rows),
        "metrics": results,
        "borderline_count_1_confirmed_ai": (
            f"{sum(int(r['manual_label']) for r in borderline)}/{len(borderline)}"
            if borderline
            else "0/0"
        ),
        "key_lq_hubs": hub_check,
    }
    if threshold_metrics:
        out["probability_threshold_sensitivity"] = threshold_metrics
    return out


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate or score the firm-level manual validation CSV."
    )
    parser.add_argument("--score", action="store_true", help="Score a completed manual_label CSV.")
    parser.add_argument(
        "--output-csv",
        default="data/processed/models_pilot03_v1/manual_firm_validation_sheet.csv",
    )
    args = parser.parse_args()

    if args.score:
        print(json.dumps(score_validation_sheet(args.output_csv), indent=2, ensure_ascii=False))
    else:
        print(json.dumps(generate_validation_sheet(output_csv=args.output_csv), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
