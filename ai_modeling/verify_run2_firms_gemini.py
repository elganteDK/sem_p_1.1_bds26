"""Fast, resumable Stage-2 LLM verifier for the 435 BGE-M3-flagged Run 2 firms.

Sorts each flagged company's `bge_m3__logreg_v3` positive paragraphs (p >= 0.404352)
by probability descending, verifies them with Gemini (codebook_v1.0.md verbatim,
structured JSON output, temperature=0.0), and short-circuits a company as soon as
`stop_after_confirmed` (default 2) paragraphs are confirmed label=1 (or after
`max_per_firm` checks, default 5).

Produces:
  - data/processed/run2_gemini_v1/run2_firm_verify_gemini.jsonl (resumable log)
  - data/processed/run2_gemini_v1/run2_verified_firms.csv (all 1,109 Run 2 firms)
  - data/processed/run2_gemini_v1/run2_verified_summary.json
"""
from __future__ import annotations

import argparse
import json
import os
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from ai_modeling.score_gemini_eval import (
    _build_system_prompt,
    _call_gemini,
    _load_dotenv,
    _load_jsonl,
)
from ai_nlp.location import classify_danish_location_tier


def main() -> None:
    _load_dotenv()
    parser = argparse.ArgumentParser(description="Stage-2 Gemini verifier for BGE-M3-flagged Run 2 firms.")
    parser.add_argument("--model", default=os.environ.get("GEMINI_MODEL", "gemini-2.5-flash"))
    parser.add_argument("--codebook", type=Path, default=Path("codebook_v1.0.md"))
    parser.add_argument("--bge-threshold", type=float, default=0.404352)
    parser.add_argument("--stop-after-confirmed", type=int, default=2)
    parser.add_argument("--max-per-firm", type=int, default=5)
    parser.add_argument("--delay", type=float, default=0.15)
    parser.add_argument("--output-dir", type=Path, default=Path("data/processed/run2_gemini_v1"))
    args = parser.parse_args()

    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key or api_key == "your_gemini_api_key_here":
        raise SystemExit("GEMINI_API_KEY is missing in .env")

    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    log_path = out / "run2_firm_verify_gemini.jsonl"
    system_prompt = _build_system_prompt(args.codebook)

    # Load company metadata & paragraph pool
    companies = json.loads(Path("data/processed/run2_corpus_v1/company_corpus.json").read_text(encoding="utf-8"))
    comp_meta = {str(c["company_id"]): c for c in companies if c.get("corpus_eligible")}
    pool = {r["paragraph_id"]: r for r in _load_jsonl(Path("data/processed/run2_corpus_v1/paragraph_pool_unlabeled.jsonl"))}
    bge_preds = _load_jsonl(Path("data/processed/run2_bge_m3_v3/paragraph_predictions_bge_m3_v3.jsonl"))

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

    # Sort each firm's flagged paragraphs highest-probability first
    for cid in flagged_by_firm:
        flagged_by_firm[cid].sort(key=lambda x: -float(x["p_bge_logreg_cal"]))

    # Resume cleanly from checkpoint
    cached: dict[str, dict[str, Any]] = {}
    confirmed_so_far: dict[str, int] = defaultdict(int)
    checked_so_far: dict[str, int] = defaultdict(int)
    if log_path.exists():
        for rec in _load_jsonl(log_path):
            cached[rec["paragraph_id"]] = rec
            cid = str(rec["company_id"])
            checked_so_far[cid] += 1
            if int(rec["gemini_label"]) == 1:
                confirmed_so_far[cid] += 1

    flagged_cids = sorted(flagged_by_firm.keys())
    print(
        f"Flagged firms: {len(flagged_cids)} / {len(all_cids)} | "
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
                res = _call_gemini(
                    api_key=api_key,
                    model=args.model,
                    system_prompt=system_prompt,
                    paragraph_text=p_info["text"],
                    language=p_info.get("language", "da"),
                )
                out_rec = {
                    "paragraph_id": pid,
                    "company_id": cid,
                    "language": p_info.get("language", "da"),
                    "has_ai_keyword": bool(r.get("has_ai_keyword")),
                    "p_bge_logreg_cal": round(float(r["p_bge_logreg_cal"]), 6),
                    "gemini_label": res["label"],
                    "gemini_rule": res["codebook_rule"],
                    "p_gemini": res["prob_positive"],
                    "rationale": res["rationale"],
                }
                fh.write(json.dumps(out_rec, ensure_ascii=False) + "\n")
                fh.flush()
                cached[pid] = out_rec
                checked_so_far[cid] += 1
                if res["label"] == 1:
                    confirmed_so_far[cid] += 1
                new_calls += 1
                if args.delay > 0:
                    time.sleep(args.delay)

            if fi % 25 == 0 or fi == len(flagged_cids):
                elapsed = time.time() - t0
                n_conf1 = sum(1 for c in flagged_cids if confirmed_so_far[c] >= 1)
                n_conf2 = sum(1 for c in flagged_cids if confirmed_so_far[c] >= 2)
                print(
                    f"  [firm {fi}/{len(flagged_cids)}] elapsed={elapsed/60:.1f}m | new_calls={new_calls} | "
                    f"verified_ge1={n_conf1} | verified_ge2={n_conf2}"
                )

    # Build final 1,109-firm table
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
                "gemini_checked_paras": chk_cnt,
                "gemini_confirmed_paras": conf_cnt,
                "llm_verified_ai_ge1": int(conf_cnt >= 1),
                "llm_verified_ai_ge2": int(conf_cnt >= 2),
            }
        )

    firm_df = pd.DataFrame(firm_rows)
    csv_path = out / "run2_verified_firms.csv"
    firm_df.to_csv(csv_path, index=False, encoding="utf-8")

    # Sector summary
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
        "bge_threshold": args.bge_threshold,
        "stop_after_confirmed": args.stop_after_confirmed,
        "max_per_firm": args.max_per_firm,
        "total_run2_companies": int(len(firm_df)),
        "bge_flagged_companies": int(firm_df["bge_ai_ge1"].sum()),
        "total_gemini_checks": int(len(cached)),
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
    (out / "run2_verified_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n=== RUN 2 LLM-VERIFIED FIRM SUMMARY ===")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
