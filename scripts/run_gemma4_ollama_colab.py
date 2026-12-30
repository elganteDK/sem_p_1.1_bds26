"""Standalone Google Colab script to run Gemma 4 via Ollama for both Gemini tasks:

1. ``--mode test``   : Benchmark Gemma 4 against the untouched 272-row test set
                       using ``codebook_v1.0.md`` verbatim (mirrors ``score_gemini_eval.py``).
2. ``--mode verify`` : Stage-2 firm verifier on the 435 BGE-M3-flagged Run 2 firms
                       (mirrors ``verify_run2_firms_gemini.py``).

Both modes call Ollama's local ``/api/chat`` endpoint with:
  - ``temperature = 0.0``
  - structured JSON schema output (``format``)
  - ``think = false`` by default (fast, avoids reasoning/schema conflicts; pass ``--think`` to enable)
  - resumable JSONL checkpointing (every answer flushed immediately)

Typical Colab usage (after starting ``ollama serve`` and ``ollama pull gemma4:e4b``):
    python run_gemma4_ollama_colab.py --mode test --model gemma4:e4b \\
        --work-dir /content/drive/MyDrive/sem_p_1.1_run2

    python run_gemma4_ollama_colab.py --mode verify --model gemma4:e4b \\
        --work-dir /content/drive/MyDrive/sem_p_1.1_run2
"""
from __future__ import annotations

import argparse
import json
import re
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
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

try:
    from ai_nlp.location import classify_danish_location_tier
except ImportError:
    def classify_danish_location_tier(_postnr: str) -> tuple[str, str]:
        return ("unknown", "unknown")


ALLOWED_RULES = {"1A", "1B", "1C", "0A", "0B", "0C", "0D", "0E"}

RESPONSE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "label": {"type": "integer", "enum": [0, 1]},
        "codebook_rule": {"type": "string", "enum": sorted(ALLOWED_RULES)},
        "prob_positive": {"type": "number"},
        "rationale": {"type": "string"},
    },
    "required": ["label", "codebook_rule", "prob_positive", "rationale"],
}


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def _resolve_file(work_dir: Path, *candidates: str) -> Path:
    """Find a required file in either a flat Drive folder or the repo layout."""
    for rel in candidates:
        p = work_dir / rel
        if p.exists():
            return p
    searched = "\n  - ".join(str(work_dir / rel) for rel in candidates)
    raise SystemExit(f"Missing required file. Searched:\n  - {searched}")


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
        "- Return ONLY valid JSON (no markdown fences, no extra prose) with keys: "
        "label (0 or 1), codebook_rule (one of 1A,1B,1C,0A,0B,0C,0D,0E), "
        "prob_positive (calibrated float 0.0 to 1.0 estimating P(label=1)), and rationale (<=20 words)."
    )


def _check_ollama(host: str, model: str, timeout: int = 10) -> None:
    base = host.rstrip("/")
    try:
        resp = requests.get(f"{base}/api/tags", timeout=timeout)
        resp.raise_for_status()
    except Exception as exc:  # noqa: BLE001
        raise SystemExit(
            f"Cannot reach Ollama at {base} ({exc}).\n"
            "Make sure `ollama serve` is running in the background."
        ) from exc

    models = [m.get("name", "") for m in resp.json().get("models", [])]
    if model not in models and f"{model}:latest" not in models:
        available = ", ".join(models) if models else "(none)"
        raise SystemExit(
            f"Model '{model}' is not pulled in Ollama.\n"
            f"Available models: {available}\n"
            f"Run: ollama pull {model}"
        )


def _extract_json_object(raw_text: str) -> dict[str, Any]:
    text = raw_text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
        text = re.sub(r"\s*```$", "", text)
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", text, flags=re.DOTALL)
        if not match:
            raise
        return json.loads(match.group(0))


def _call_ollama(
    host: str,
    model: str,
    system_prompt: str,
    paragraph_text: str,
    language: str,
    num_ctx: int = 4096,
    think: bool = False,
    keep_alive: str = "30m",
    timeout: int = 120,
    max_retries: int = 4,
) -> dict[str, Any]:
    url = f"{host.rstrip('/')}/api/chat"
    payload: dict[str, Any] = {
        "model": model,
        "stream": False,
        "think": think,
        "keep_alive": keep_alive,
        "format": RESPONSE_SCHEMA,
        "options": {
            "temperature": 0.0,
            "num_ctx": num_ctx,
        },
        "messages": [
            {"role": "system", "content": system_prompt},
            {
                "role": "user",
                "content": f"Language: {language}\nParagraph:\n\"\"\"{paragraph_text}\"\"\"",
            },
        ],
    }

    last_err: Exception | None = None
    for attempt in range(max_retries):
        try:
            resp = requests.post(url, json=payload, timeout=timeout)
            if resp.status_code in (429, 500, 502, 503, 504):
                wait = min(20.0, 2.0 ** (attempt + 1))
                print(f"  [retry {attempt + 1}/{max_retries}] HTTP {resp.status_code}, sleeping {wait:.0f}s...")
                time.sleep(wait)
                continue
            resp.raise_for_status()
            data = resp.json()
            message = data.get("message", {})
            raw_content = message.get("content", "")
            if not raw_content.strip():
                raise ValueError("Empty content returned by Ollama")

            parsed = _extract_json_object(raw_content)
            lbl = 1 if int(parsed.get("label", 0)) == 1 else 0
            rule = str(parsed.get("codebook_rule", "")).strip().upper()
            if rule not in ALLOWED_RULES:
                rule = "1A" if lbl == 1 else "0A"
            prob = float(parsed.get("prob_positive", float(lbl)))
            prob = max(0.0, min(1.0, prob))
            rationale = re.sub(r"\s+", " ", str(parsed.get("rationale", ""))).strip()[:200]
            return {
                "label": lbl,
                "codebook_rule": rule,
                "prob_positive": round(prob, 4),
                "rationale": rationale,
            }
        except Exception as exc:  # noqa: BLE001
            last_err = exc
            wait = min(15.0, 1.5 ** (attempt + 1))
            print(f"  [retry {attempt + 1}/{max_retries}] error: {exc}, sleeping {wait:.1f}s...")
            time.sleep(wait)
    raise RuntimeError(f"Ollama call failed after {max_retries} retries: {last_err}")


def _precision_at_recall(y_true: np.ndarray, probs: np.ndarray, target_recall: float) -> float:
    prec, rec, _ = precision_recall_curve(y_true, probs)
    valid = np.where(rec[:-1] >= target_recall)[0]
    if len(valid) == 0:
        return 0.0
    return float(prec[valid[np.argmax(prec[valid])]])


def _bootstrap_ci(
    y_true: np.ndarray,
    probs: np.ndarray,
    threshold: float = 0.50,
    n_boot: int = 1000,
    seed: int = 42,
) -> dict[str, Any]:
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


def _run_test_mode(args: argparse.Namespace, system_prompt: str, out: Path) -> None:
    combined_path = _resolve_file(
        args.work_dir,
        "combined_paragraphs_with_splits.jsonl",
        "data/processed/nlp_run2_v1/combined_paragraphs_with_splits.jsonl",
    )
    bge_test_path = _resolve_file(
        args.work_dir,
        "test_predictions_bge_m3_v3.jsonl",
        "run2_bge_m3_v3/test_predictions_bge_m3_v3.jsonl",
        "data/processed/run2_bge_m3_v3/test_predictions_bge_m3_v3.jsonl",
    )

    combined = {r["paragraph_id"]: r for r in _load_jsonl(combined_path)}
    test_meta = _load_jsonl(bge_test_path)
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
    if args.max_rows > 0:
        rows = rows[: args.max_rows]

    preds_path = out / "test_predictions_gemma4.jsonl"
    done: dict[str, dict[str, Any]] = {}
    if preds_path.exists():
        for rec in _load_jsonl(preds_path):
            done[rec["paragraph_id"]] = rec
    print(f"Mode=test | model={args.model} | target={len(rows)} rows | already_cached={len(done)}")

    t0 = time.time()
    new_calls = 0
    with preds_path.open("a", encoding="utf-8") as fh:
        for i, row in enumerate(rows, 1):
            pid = row["paragraph_id"]
            if pid in done:
                continue
            res = _call_ollama(
                host=args.ollama_host,
                model=args.model,
                system_prompt=system_prompt,
                paragraph_text=row["text"],
                language=row["language"],
                num_ctx=args.num_ctx,
                think=args.think,
                keep_alive=args.keep_alive,
                timeout=args.timeout,
            )
            out_rec = {
                "paragraph_id": pid,
                "company_id": row["company_id"],
                "source_run": row["source_run"],
                "nace_group": row["nace_group"],
                "label": row["true_label"],
                "has_ai_keyword": row["has_ai_keyword"],
                "language": row["language"],
                "gemma_label": res["label"],
                "gemma_rule": res["codebook_rule"],
                "p_gemma": res["prob_positive"],
                "rationale": res["rationale"],
            }
            fh.write(json.dumps(out_rec, ensure_ascii=False) + "\n")
            fh.flush()
            done[pid] = out_rec
            new_calls += 1
            if i % 20 == 0 or i == len(rows):
                elapsed = time.time() - t0
                rate = new_calls / elapsed if elapsed > 0 else 0.0
                print(
                    f"  [{i}/{len(rows)}] elapsed={elapsed:.1f}s ({rate:.2f} calls/s) | "
                    f"last={pid} -> label={res['label']} ({res['codebook_rule']}, p={res['prob_positive']})"
                )

    if len(done) == len(rows) and args.max_rows == 0:
        ordered = [done[r["paragraph_id"]] for r in rows]
        y_true = np.array([int(r["label"]) for r in ordered], dtype=int)
        p_gemma = np.array([float(r["p_gemma"]) for r in ordered], dtype=np.float64)
        pred_lbl = np.array([int(r["gemma_label"]) for r in ordered], dtype=int)
        kw = np.array([bool(r["has_ai_keyword"]) for r in ordered], dtype=bool)
        p_gemma_gated = np.where(kw, p_gemma, 0.0)

        bg_map = {r["paragraph_id"]: r for r in test_meta}
        comparison: dict[str, Any] = {
            "bge_m3_logreg_v3_raw": _eval_block(
                y_true, np.array([float(bg_map[r["paragraph_id"]]["p_bge_logreg_cal"]) for r in ordered]), threshold=0.404352
            ),
            "bge_m3_logreg_v3_gated": _eval_block(
                y_true, np.array([float(bg_map[r["paragraph_id"]]["p_bge_logreg_gated"]) for r in ordered]), threshold=0.404352
            ),
        }

        for label, candidates in [
            ("tfidf_rf_v3_gated", ("test_predictions_tfidf_v3.jsonl", "data/processed/models_tfidf_v3/test_predictions_tfidf_v3.jsonl")),
            ("gemini_raw", ("test_predictions_gemini.jsonl", "data/processed/run2_gemini_v1/test_predictions_gemini.jsonl")),
        ]:
            for rel in candidates:
                cand = args.work_dir / rel
                if cand.exists():
                    m = {r["paragraph_id"]: r for r in _load_jsonl(cand)}
                    if label == "tfidf_rf_v3_gated":
                        comparison[label] = _eval_block(
                            y_true, np.array([float(m[r["paragraph_id"]]["p_rf_gated"]) for r in ordered]), threshold=0.176246
                        )
                    else:
                        comparison[label] = _eval_block(
                            y_true, np.array([float(m[r["paragraph_id"]]["p_gemini"]) for r in ordered]), threshold=0.50
                        )
                    break

        # Two-stage test check: BGE-M3 >= 0.404352 AND Gemma label == 1
        bge_flag = np.array([float(bg_map[r["paragraph_id"]]["p_bge_logreg_cal"]) >= 0.404352 for r in ordered], dtype=bool)
        two_stage = (bge_flag & (pred_lbl == 1)).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_true, two_stage, labels=[0, 1]).ravel()

        summary = {
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "model": args.model,
            "think": args.think,
            "num_ctx": args.num_ctx,
            "codebook": str(args.codebook),
            "n_test_rows": len(ordered),
            "n_positive": int(y_true.sum()),
            "gemma4_by_prob_raw": _eval_block(y_true, p_gemma, threshold=0.50),
            "gemma4_by_prob_kw_gated": _eval_block(y_true, p_gemma_gated, threshold=0.50),
            "gemma4_by_label": {
                "precision": round(float(precision_score(y_true, pred_lbl, zero_division=0)), 4),
                "recall": round(float(recall_score(y_true, pred_lbl, zero_division=0)), 4),
                "f1": round(float(f1_score(y_true, pred_lbl, zero_division=0)), 4),
            },
            "two_stage_bge_and_gemma4": {
                "precision": round(float(precision_score(y_true, two_stage, zero_division=0)), 4),
                "recall": round(float(recall_score(y_true, two_stage, zero_division=0)), 4),
                "f1": round(float(f1_score(y_true, two_stage, zero_division=0)), 4),
                "tp": int(tp),
                "fp": int(fp),
                "fn": int(fn),
                "tn": int(tn),
            },
            "comparison_identical_rows": comparison,
        }
        summary_path = out / "gemma4_test_summary.json"
        summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
        print("\n=== GEMMA 4 (OLLAMA) BENCHMARK SUMMARY ===")
        print(json.dumps(summary, indent=2, ensure_ascii=False))
    else:
        print(f"Saved {len(done)} rows to {preds_path}")


def _run_verify_mode(args: argparse.Namespace, system_prompt: str, out: Path) -> None:
    comp_path = _resolve_file(
        args.work_dir,
        "company_corpus.json",
        "data/processed/run2_corpus_v1/company_corpus.json",
    )
    pool_path = _resolve_file(
        args.work_dir,
        "paragraph_pool_unlabeled.jsonl",
        "data/processed/run2_corpus_v1/paragraph_pool_unlabeled.jsonl",
    )
    bge_preds_path = _resolve_file(
        args.work_dir,
        "paragraph_predictions_bge_m3_v3.jsonl",
        "run2_bge_m3_v3/paragraph_predictions_bge_m3_v3.jsonl",
        "data/processed/run2_bge_m3_v3/paragraph_predictions_bge_m3_v3.jsonl",
    )

    companies = json.loads(comp_path.read_text(encoding="utf-8"))
    comp_meta = {str(c["company_id"]): c for c in companies if c.get("corpus_eligible")}
    pool = {r["paragraph_id"]: r for r in _load_jsonl(pool_path)}
    bge_preds = _load_jsonl(bge_preds_path)

    all_cids = sorted({str(r["company_id"]) for r in bge_preds})
    flagged_by_firm: dict[str, list[dict[str, Any]]] = defaultdict(list)
    bge_count_by_firm: dict[str, int] = defaultdict(int)
    bge_max_by_firm: dict[str, float] = defaultdict(float)

    for r in bge_preds:
        cid = str(r["company_id"])
        p = float(r["p_bge_logreg_cal"])
        if p > bge_max_by_firm[cid]:
            bge_max_by_firm[cid] = p
        if p >= args.bge_threshold:
            bge_count_by_firm[cid] += 1
            flagged_by_firm[cid].append(r)

    for cid in flagged_by_firm:
        flagged_by_firm[cid].sort(key=lambda x: -float(x["p_bge_logreg_cal"]))

    log_path = out / "run2_firm_verify_gemma4.jsonl"
    cached: dict[str, dict[str, Any]] = {}
    confirmed_so_far: dict[str, int] = defaultdict(int)
    checked_so_far: dict[str, int] = defaultdict(int)
    if log_path.exists():
        for rec in _load_jsonl(log_path):
            cached[rec["paragraph_id"]] = rec
            cid = str(rec["company_id"])
            checked_so_far[cid] += 1
            if int(rec["gemma_label"]) == 1:
                confirmed_so_far[cid] += 1

    flagged_cids = sorted(flagged_by_firm.keys())
    if args.max_firms > 0:
        flagged_cids = flagged_cids[: args.max_firms]

    print(
        f"Mode=verify | model={args.model} | flagged_firms={len(flagged_cids)} / {len(all_cids)} | "
        f"cached_checks={len(cached)} | stop_after={args.stop_after_confirmed} | max_per_firm={args.max_per_firm}"
    )

    t0 = time.time()
    new_calls = 0
    with log_path.open("a", encoding="utf-8") as fh:
        for fi, cid in enumerate(flagged_cids, 1):
            cands = flagged_by_firm[cid][: args.max_per_firm]
            for r in cands:
                if confirmed_so_far[cid] >= args.stop_after_confirmed:
                    break
                if checked_so_far[cid] >= args.max_per_firm:
                    break
                pid = r["paragraph_id"]
                if pid in cached:
                    continue
                p_info = pool[pid]
                res = _call_ollama(
                    host=args.ollama_host,
                    model=args.model,
                    system_prompt=system_prompt,
                    paragraph_text=p_info["text"],
                    language=p_info.get("language", "da"),
                    num_ctx=args.num_ctx,
                    think=args.think,
                    keep_alive=args.keep_alive,
                    timeout=args.timeout,
                )
                out_rec = {
                    "paragraph_id": pid,
                    "company_id": cid,
                    "language": p_info.get("language", "da"),
                    "has_ai_keyword": bool(r.get("has_ai_keyword")),
                    "p_bge_logreg_cal": round(float(r["p_bge_logreg_cal"]), 6),
                    "gemma_label": res["label"],
                    "gemma_rule": res["codebook_rule"],
                    "p_gemma": res["prob_positive"],
                    "rationale": res["rationale"],
                }
                fh.write(json.dumps(out_rec, ensure_ascii=False) + "\n")
                fh.flush()
                cached[pid] = out_rec
                checked_so_far[cid] += 1
                if res["label"] == 1:
                    confirmed_so_far[cid] += 1
                new_calls += 1

            if fi % 20 == 0 or fi == len(flagged_cids):
                elapsed = time.time() - t0
                rate = new_calls / elapsed if elapsed > 0 else 0.0
                n_conf1 = sum(1 for c in flagged_cids if confirmed_so_far[c] >= 1)
                n_conf2 = sum(1 for c in flagged_cids if confirmed_so_far[c] >= 2)
                print(
                    f"  [firm {fi}/{len(flagged_cids)}] elapsed={elapsed / 60:.1f}m | "
                    f"new_calls={new_calls} ({rate:.2f}/s) | verified_ge1={n_conf1} | verified_ge2={n_conf2}"
                )

    if args.max_firms > 0:
        print(f"Partial run finished (--max-firms={args.max_firms}). Log saved to {log_path}")
        return

    firm_rows = []
    for cid in all_cids:
        meta = comp_meta.get(cid, {})
        postnr = str(meta.get("postnr") or "").strip()
        tier_tuple = classify_danish_location_tier(postnr) if postnr else ("unknown", "unknown")
        bge_cnt = bge_count_by_firm.get(cid, 0)
        chk_cnt = checked_so_far.get(cid, 0)
        conf_cnt = confirmed_so_far.get(cid, 0)
        firm_rows.append(
            {
                "company_id": cid,
                "company_name": meta.get("company_name", ""),
                "hovedbranche": meta.get("hovedbranche", ""),
                "postnr": postnr,
                "by": meta.get("by", ""),
                "location_tier": tier_tuple[0],
                "urban_hub": tier_tuple[1],
                "derived_domain": meta.get("derived_domain", ""),
                "in_run1_ai_web": int(bool(meta.get("in_run1_ai_web", False))),
                "bge_max_p": round(bge_max_by_firm.get(cid, 0.0), 6),
                "bge_flagged_paras": bge_cnt,
                "bge_ai_ge1": int(bge_cnt >= 1),
                "gemma_checked_paras": chk_cnt,
                "gemma_confirmed_paras": conf_cnt,
                "llm_verified_ai_ge1": int(conf_cnt >= 1),
                "llm_verified_ai_ge2": int(conf_cnt >= 2),
            }
        )

    firm_df = pd.DataFrame(firm_rows)
    csv_path = out / "run2_verified_firms_gemma4.csv"
    firm_df.to_csv(csv_path, index=False, encoding="utf-8")

    sector_summary = {}
    for code in ["621000", "622000", "582900", "702000", "721000", "692000", "782000", "282900"]:
        sub = firm_df[firm_df["hovedbranche"].str.startswith(code)]
        if len(sub) == 0:
            continue
        sector_summary[code] = {
            "companies": int(len(sub)),
            "bge_ge1": int(sub["bge_ai_ge1"].sum()),
            "bge_ge1_pct": round(float(sub["bge_ai_ge1"].mean() * 100), 1),
            "llm_verified_ge1": int(sub["llm_verified_ai_ge1"].sum()),
            "llm_verified_ge1_pct": round(float(sub["llm_verified_ai_ge1"].mean() * 100), 1),
            "llm_verified_ge2": int(sub["llm_verified_ai_ge2"].sum()),
            "llm_verified_ge2_pct": round(float(sub["llm_verified_ai_ge2"].mean() * 100), 1),
        }

    summary = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "model": args.model,
        "think": args.think,
        "num_ctx": args.num_ctx,
        "bge_threshold": args.bge_threshold,
        "stop_after_confirmed": args.stop_after_confirmed,
        "max_per_firm": args.max_per_firm,
        "total_run2_companies": int(len(firm_df)),
        "bge_flagged_companies": int(firm_df["bge_ai_ge1"].sum()),
        "total_gemma_checks": int(len(cached)),
        "llm_verified_ai_firms_ge1": int(firm_df["llm_verified_ai_ge1"].sum()),
        "llm_verified_ai_firms_ge1_pct": round(float(firm_df["llm_verified_ai_ge1"].mean() * 100), 1),
        "llm_verified_ai_firms_ge2": int(firm_df["llm_verified_ai_ge2"].sum()),
        "llm_verified_ai_firms_ge2_pct": round(float(firm_df["llm_verified_ai_ge2"].mean() * 100), 1),
        "bge_false_positive_firms_rejected": int(
            firm_df["bge_ai_ge1"].sum() - firm_df["llm_verified_ai_ge1"].sum()
        ),
        "sector_summary": sector_summary,
        "output_csv": str(csv_path),
    }
    (out / "run2_verified_summary_gemma4.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print("\n=== RUN 2 GEMMA 4 (OLLAMA) VERIFIED FIRM SUMMARY ===")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run Gemma 4 via Ollama for the project's test benchmark or Stage-2 firm verification."
    )
    parser.add_argument("--mode", choices=["test", "verify"], default="test")
    parser.add_argument("--work-dir", type=Path, default=Path("."), help="Repo root or Google Drive folder")
    parser.add_argument("--out-dir", type=Path, default=None, help="Output folder (defaults to <work-dir>/run2_gemma4_v1)")
    parser.add_argument("--codebook", type=Path, default=None, help="Path to codebook_v1.0.md")
    parser.add_argument("--model", default="gemma4:e4b", help="Ollama tag (e.g. gemma4:e2b, gemma4:e4b, gemma4:12b, gemma4:26b)")
    parser.add_argument("--ollama-host", default="http://127.0.0.1:11434")
    parser.add_argument("--num-ctx", type=int, default=4096)
    parser.add_argument("--think", action="store_true", help="Enable Gemma 4 thinking tokens (slower)")
    parser.add_argument("--keep-alive", default="30m")
    parser.add_argument("--timeout", type=int, default=120)
    parser.add_argument("--bge-threshold", type=float, default=0.404352)
    parser.add_argument("--stop-after-confirmed", type=int, default=2)
    parser.add_argument("--max-per-firm", type=int, default=5)
    parser.add_argument("--max-rows", type=int, default=0, help="test mode only: >0 limits rows for a smoke test")
    parser.add_argument("--max-firms", type=int, default=0, help="verify mode only: >0 limits firms for a smoke test")
    args = parser.parse_args()

    out = args.out_dir or (args.work_dir / "run2_gemma4_v1")
    out.mkdir(parents=True, exist_ok=True)
    codebook_path = args.codebook or _resolve_file(args.work_dir, "codebook_v1.0.md")
    system_prompt = _build_system_prompt(codebook_path)

    _check_ollama(args.ollama_host, args.model)
    if args.mode == "test":
        _run_test_mode(args, system_prompt, out)
    else:
        _run_verify_mode(args, system_prompt, out)


if __name__ == "__main__":
    main()
