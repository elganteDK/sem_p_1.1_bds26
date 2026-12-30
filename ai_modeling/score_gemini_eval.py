"""Resumable Gemini API classifier & 3-paradigm benchmark script.

Evaluates Gemini (structured JSON output, temperature=0.0) using `codebook_v1.0.md`
verbatim as the system instruction on the EXACT same untouched 272-row test set
used by TF-IDF v3 and BGE-M3 v3.

Usage:
    1. Put GEMINI_API_KEY=... in .env (already gitignored).
    2. Run test benchmark (272 rows, ~1-2 min):
       python -m ai_modeling.score_gemini_eval --mode test
    3. Optional Stage-2 verifier on BGE-M3-flagged Run 2 paragraphs:
       python -m ai_modeling.score_gemini_eval --mode run2-verify --max-rows 200
"""
from __future__ import annotations

import argparse
import json
import os
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import requests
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


ALLOWED_RULES = {"1A", "1B", "1C", "0A", "0B", "0C", "0D", "0E"}


def _load_dotenv(env_path: Path = Path(".env")) -> None:
    if not env_path.exists():
        return
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        k = k.strip()
        v = v.strip().strip('"').strip("'")
        if k and k not in os.environ:
            os.environ[k] = v


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def _precision_at_recall(y_true: np.ndarray, probs: np.ndarray, target_recall: float) -> float:
    prec, rec, _ = precision_recall_curve(y_true, probs)
    valid = np.where(rec[:-1] >= target_recall)[0]
    if len(valid) == 0:
        return 0.0
    return float(prec[valid[np.argmax(prec[valid])]])


def _bootstrap_ci(y_true: np.ndarray, probs: np.ndarray, threshold: float = 0.50, n_boot: int = 1000, seed: int = 42) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    n = len(y_true)
    pr_aucs, f1s = [], []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yb, pb = y_true[idx], probs[idx]
        if yb.min() == yb.max():
            continue
        pr_aucs.append(average_precision_score(yb, pb))
        f1s.append(f1_score(yb, (pb >= threshold).astype(int), zero_division=0))

    def fmt(vals: list[float]) -> dict[str, float]:
        arr = np.array(vals)
        return {
            "mean": round(float(arr.mean()), 4),
            "ci95_low": round(float(np.percentile(arr, 2.5)), 4),
            "ci95_high": round(float(np.percentile(arr, 97.5)), 4),
        }

    return {"pr_auc": fmt(pr_aucs), "f1": fmt(f1s)}


def _eval_block(y_true: np.ndarray, probs: np.ndarray, threshold: float = 0.50) -> dict[str, Any]:
    preds = (probs >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, preds, labels=[0, 1]).ravel()
    return {
        "threshold": round(float(threshold), 4),
        "precision": round(float(precision_score(y_true, preds, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, preds, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, preds, zero_division=0)), 4),
        "pr_auc": round(float(average_precision_score(y_true, probs)), 4),
        "brier": round(float(brier_score_loss(y_true, probs)), 4),
        "log_loss": round(float(log_loss(y_true, np.clip(probs, 1e-6, 1 - 1e-6))), 4),
        "prec_at_rec_70": round(_precision_at_recall(y_true, probs, 0.70), 4),
        "prec_at_rec_80": round(_precision_at_recall(y_true, probs, 0.80), 4),
        "prec_at_rec_90": round(_precision_at_recall(y_true, probs, 0.90), 4),
        "tp": int(tp),
        "fp": int(fp),
        "fn": int(fn),
        "tn": int(tn),
        "bootstrap_95ci": _bootstrap_ci(y_true, probs, threshold),
    }


def _build_system_prompt(codebook_path: Path) -> str:
    cb = codebook_path.read_text(encoding="utf-8")
    return (
        "You are a strict research coder classifying single website paragraphs (Danish or English) "
        "from Danish companies according to the codebook below.\n\n"
        f"{cb}\n\n"
        "CRITICAL CODING RULES:\n"
        "- Judge ONLY from the paragraph text itself (do NOT guess from company name or sector).\n"
        "- A paragraph is label=1 ONLY if it contains BOTH (1) an AI/ML technological capability "
        "AND (2) a commercial offering/product/service/advisory/training pitch by the firm.\n"
        "- Return ONLY valid JSON with keys: label (0 or 1), codebook_rule (one of 1A,1B,1C,0A,0B,0C,0D,0E), "
        "prob_positive (calibrated float 0.0 to 1.0 estimating P(label=1)), and rationale (<=20 words)."
    )


def _call_gemini(
    api_key: str,
    model: str,
    system_prompt: str,
    paragraph_text: str,
    language: str,
    timeout: int = 45,
    max_retries: int = 5,
) -> dict[str, Any]:
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
    payload = {
        "systemInstruction": {"parts": [{"text": system_prompt}]},
        "contents": [
            {
                "role": "user",
                "parts": [
                    {
                        "text": f"Language: {language}\nParagraph:\n\"\"\"{paragraph_text}\"\"\""
                    }
                ],
            }
        ],
        "generationConfig": {
            "temperature": 0.0,
            "responseMimeType": "application/json",
            "responseSchema": {
                "type": "OBJECT",
                "properties": {
                    "label": {"type": "INTEGER"},
                    "codebook_rule": {"type": "STRING"},
                    "prob_positive": {"type": "NUMBER"},
                    "rationale": {"type": "STRING"},
                },
                "required": ["label", "codebook_rule", "prob_positive", "rationale"],
            },
        },
    }
    headers = {"Content-Type": "application/json", "x-goog-api-key": api_key}

    last_err: Exception | None = None
    for attempt in range(max_retries):
        try:
            resp = requests.post(url, headers=headers, json=payload, timeout=timeout)
            if resp.status_code in (429, 500, 502, 503, 504):
                wait = min(30.0, 2.0 ** (attempt + 1))
                print(f"  [retry {attempt+1}/{max_retries}] HTTP {resp.status_code}, sleeping {wait:.0f}s...")
                time.sleep(wait)
                continue
            resp.raise_for_status()
            data = resp.json()
            text = data["candidates"][0]["content"]["parts"][0]["text"]
            parsed = json.loads(text)
            lbl = 1 if int(parsed.get("label", 0)) == 1 else 0
            rule = str(parsed.get("codebook_rule", "")).strip().upper()
            if rule not in ALLOWED_RULES:
                rule = "1A" if lbl == 1 else "0A"
            prob = float(parsed.get("prob_positive", float(lbl)))
            prob = max(0.0, min(1.0, prob))
            rationale = re.sub(r"\s+", " ", str(parsed.get("rationale", ""))).strip()[:200]
            return {"label": lbl, "codebook_rule": rule, "prob_positive": round(prob, 4), "rationale": rationale}
        except Exception as exc:  # noqa: BLE001
            last_err = exc
            wait = min(20.0, 1.5 ** (attempt + 1))
            print(f"  [retry {attempt+1}/{max_retries}] error: {exc}, sleeping {wait:.1f}s...")
            time.sleep(wait)
    raise RuntimeError(f"Gemini API call failed after {max_retries} retries: {last_err}")


def main() -> None:
    _load_dotenv()
    parser = argparse.ArgumentParser(description="Score paragraphs with Gemini API using codebook_v1.0.md.")
    parser.add_argument("--mode", choices=["test", "run2-verify"], default="test")
    parser.add_argument("--model", default=os.environ.get("GEMINI_MODEL", "gemini-2.5-flash"))
    parser.add_argument("--codebook", type=Path, default=Path("codebook_v1.0.md"))
    parser.add_argument("--delay", type=float, default=0.15, help="Seconds between API calls")
    parser.add_argument("--max-rows", type=int, default=0, help="0 = all rows; >0 limits rows for quick test")
    parser.add_argument("--output-dir", type=Path, default=Path("data/processed/run2_gemini_v1"))
    args = parser.parse_args()

    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key or api_key == "your_gemini_api_key_here":
        raise SystemExit(
            "GEMINI_API_KEY is missing. Create a .env file in the repo root containing:\n"
            "  GEMINI_API_KEY=your_real_key"
        )

    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    system_prompt = _build_system_prompt(args.codebook)

    if args.mode == "test":
        combined = {r["paragraph_id"]: r for r in _load_jsonl(Path("data/processed/nlp_run2_v1/combined_paragraphs_with_splits.jsonl"))}
        test_meta = _load_jsonl(Path("data/processed/run2_bge_m3_v3/test_predictions_bge_m3_v3.jsonl"))
        rows = [
            {
                "paragraph_id": r["paragraph_id"],
                "company_id": r["company_id"],
                "source_run": r["source_run"],
                "nace_group": r["nace_group"],
                "true_label": int(r["label"]),
                "has_ai_keyword": bool(r["has_ai_keyword"]),
                "language": combined[r["paragraph_id"]].get("language", "da"),
                "text": combined[r["paragraph_id"]]["text"],
            }
            for r in test_meta
        ]
        preds_path = out / "test_predictions_gemini.jsonl"
    else:
        pool = {r["paragraph_id"]: r for r in _load_jsonl(Path("data/processed/run2_corpus_v1/paragraph_pool_unlabeled.jsonl"))}
        bge_preds = _load_jsonl(Path("data/processed/run2_bge_m3_v3/paragraph_predictions_bge_m3_v3.jsonl"))
        thr = 0.404352
        rows = [
            {
                "paragraph_id": r["paragraph_id"],
                "company_id": r["company_id"],
                "has_ai_keyword": bool(r["has_ai_keyword"]),
                "p_bge_logreg_cal": float(r["p_bge_logreg_cal"]),
                "language": pool[r["paragraph_id"]].get("language", "da"),
                "text": pool[r["paragraph_id"]]["text"],
            }
            for r in bge_preds
            if float(r["p_bge_logreg_cal"]) >= thr
        ]
        preds_path = out / "run2_verify_gemini.jsonl"

    if args.max_rows > 0:
        rows = rows[: args.max_rows]

    # Resume cleanly from existing checkpoint JSONL
    done: dict[str, dict[str, Any]] = {}
    if preds_path.exists():
        for rec in _load_jsonl(preds_path):
            done[rec["paragraph_id"]] = rec
    print(f"Mode={args.mode} | model={args.model} | target={len(rows)} rows | already_cached={len(done)}")

    t0 = time.time()
    with preds_path.open("a", encoding="utf-8") as fh:
        for i, row in enumerate(rows, 1):
            pid = row["paragraph_id"]
            if pid in done:
                continue
            res = _call_gemini(
                api_key=api_key,
                model=args.model,
                system_prompt=system_prompt,
                paragraph_text=row["text"],
                language=row["language"],
            )
            out_rec = {
                "paragraph_id": pid,
                "company_id": row["company_id"],
                "has_ai_keyword": row["has_ai_keyword"],
                "language": row["language"],
                "gemini_label": res["label"],
                "gemini_rule": res["codebook_rule"],
                "p_gemini": res["prob_positive"],
                "rationale": res["rationale"],
            }
            if "true_label" in row:
                out_rec["label"] = row["true_label"]
                out_rec["source_run"] = row["source_run"]
                out_rec["nace_group"] = row["nace_group"]
            else:
                out_rec["p_bge_logreg_cal"] = row["p_bge_logreg_cal"]

            fh.write(json.dumps(out_rec, ensure_ascii=False) + "\n")
            fh.flush()
            done[pid] = out_rec
            if i % 25 == 0 or i == len(rows):
                elapsed = time.time() - t0
                print(f"  [{i}/{len(rows)}] elapsed={elapsed:.1f}s | last={pid} -> label={res['label']} ({res['codebook_rule']}, p={res['prob_positive']})")
            if args.delay > 0:
                time.sleep(args.delay)

    if args.mode == "test" and len(done) == len(rows):
        ordered = [done[r["paragraph_id"]] for r in rows]
        y_true = np.array([int(r["label"]) for r in ordered], dtype=int)
        p_gem = np.array([float(r["p_gemini"]) for r in ordered], dtype=np.float64)
        kw = np.array([bool(r["has_ai_keyword"]) for r in ordered], dtype=bool)
        p_gem_gated = np.where(kw, p_gem, 0.0)

        # Load TF-IDF v3 and BGE-M3 v3 on identical test rows for side-by-side summary
        tf_map = {r["paragraph_id"]: r for r in _load_jsonl(Path("data/processed/models_tfidf_v3/test_predictions_tfidf_v3.jsonl"))}
        bg_map = {r["paragraph_id"]: r for r in _load_jsonl(Path("data/processed/run2_bge_m3_v3/test_predictions_bge_m3_v3.jsonl"))}

        summary = {
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "model": args.model,
            "codebook": str(args.codebook),
            "n_test_rows": len(ordered),
            "n_positive": int(y_true.sum()),
            "gemini_raw": _eval_block(y_true, p_gem, threshold=0.50),
            "gemini_kw_gated": _eval_block(y_true, p_gem_gated, threshold=0.50),
            "comparison_identical_rows": {
                "tfidf_rf_v3_gated": _eval_block(
                    y_true, np.array([float(tf_map[r["paragraph_id"]]["p_rf_gated"]) for r in ordered]), threshold=0.176246
                ),
                "bge_m3_logreg_v3_raw": _eval_block(
                    y_true, np.array([float(bg_map[r["paragraph_id"]]["p_bge_logreg_cal"]) for r in ordered]), threshold=0.404352
                ),
                "bge_m3_logreg_v3_gated": _eval_block(
                    y_true, np.array([float(bg_map[r["paragraph_id"]]["p_bge_logreg_gated"]) for r in ordered]), threshold=0.404352
                ),
            },
        }
        summary_path = out / "gemini_test_summary.json"
        summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
        print("\n=== 3-PARADIGM BENCHMARK SUMMARY ===")
        print(json.dumps(summary, indent=2, ensure_ascii=False))
    else:
        print(f"Saved {len(done)} rows to {preds_path}")


if __name__ == "__main__":
    main()
