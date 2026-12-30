"""Pipeline 2: Checksum-bound LLM verifier runner (Phase 1 & Phase 2).

Refuses to run unless Pipeline 1's ``bge_score`` stage is marked ``completed``
and every Stage 1 output SHA-256 matches ``stage_status.json``.

Writes ALL LLM-verified outputs under:
    outputs/<run_id>/verifiers/<verifier_id>/
        verified_firms.csv
        verifier_metadata.json
        spatial_verified/
            verified_statbank_lq_municipalities.csv
            verified_dst_kommune_groups.csv  (when DST typology sensitivity configured)
            verified_spatial_summary.json

Completely separated from Pipeline 1's BGE baseline spatial outputs.

Usage:
    python -m pipeline.run_verifier --config configs/run2_repro.yaml --verifier gemini_historical
    python -m pipeline.run_verifier --config configs/run2_repro.yaml --verifier gemma4_historical
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import random
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

from ai_spatial.municipalities import compute_lq, load_statbank_gf12_enterprises
from pipeline.adapters import build_adapter
from pipeline.common import (
    atomic_write_csv,
    atomic_write_json,
    git_commit_info,
    load_spatial_classification,
    load_yaml,
    setup_run_logger,
    sha256_file,
    utc_now_iso,
    verify_stage_completed,
    write_stage_status,
)
from pipeline.score_audit import score_csv


def _read_csv(path: str | Path) -> list[dict[str, str]]:
    with Path(path).open("r", encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh))


def _read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    with Path(path).open("r", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def compute_dst_typology_summary(
    mun_rows: list[dict[str, Any]],
    dst_cls: dict[str, Any],
    *,
    count_col: str,
    total_ai: int,
    dst_total: int,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Aggregate municipality counts & GF12 LQs across Statistics Denmark's 5-tier Kommunegrupper."""
    gmap = dst_cls["group_by_kommune"]
    glabels = dst_cls["group_labels"]
    gorder = dst_cls["group_order"] or sorted(set(gmap.values()))
    tmap = dst_cls["tier_by_kommune"]

    group_rows: list[dict[str, Any]] = []
    for gkey in gorder:
        sub = [r for r in mun_rows if gmap.get(r["kommune_code"]) == gkey]
        ai_g = sum(int(r[count_col]) for r in sub)
        firms_g = sum(int(r["firms_in_sample"]) for r in sub)
        ent_g = sum(int(r["total_enterprises_dst_2024"]) for r in sub)
        lq_g = compute_lq(ai_g, total_ai, ent_g, dst_total)
        group_rows.append(
            {
                "dst_group_key": gkey,
                "dst_group_label": glabels.get(gkey, gkey),
                "binary_tier_dst": "urban" if all(tmap.get(r["kommune_code"]) == "urban" for r in sub) else "peripheral",
                "municipalities_total": len(sub),
                "municipalities_sampled": sum(1 for r in sub if int(r["firms_in_sample"]) > 0),
                "firms_in_sample": firms_g,
                "ai_firms": ai_g,
                "within_sample_ai_share_pct": round(ai_g / firms_g * 100, 2) if firms_g else None,
                "ai_share_of_dk_pct": round(ai_g / total_ai * 100, 2) if total_ai else 0.0,
                "total_enterprises_dst_2024": ent_g,
                "dst_enterprise_share_pct": round(ent_g / dst_total * 100, 2) if dst_total else 0.0,
                "lq_gf12": round(lq_g, 3) if lq_g is not None else None,
            }
        )

    urb_ai = sum(int(r[count_col]) for r in mun_rows if tmap.get(r["kommune_code"]) == "urban")
    per_ai = sum(int(r[count_col]) for r in mun_rows if tmap.get(r["kommune_code"]) == "peripheral")
    urb_ent = sum(int(r["total_enterprises_dst_2024"]) for r in mun_rows if tmap.get(r["kommune_code"]) == "urban")
    per_ent = sum(int(r["total_enterprises_dst_2024"]) for r in mun_rows if tmap.get(r["kommune_code"]) == "peripheral")
    urb_lq = compute_lq(urb_ai, total_ai, urb_ent, dst_total)
    per_lq = compute_lq(per_ai, total_ai, per_ent, dst_total)
    meta = {
        "classification_version": dst_cls["classification_version"],
        "classification_sha256": dst_cls["sha256"],
        "metro_urban_municipalities": len(dst_cls["urban_codes"]),
        "non_metro_peripheral_municipalities": len(dst_cls["peripheral_codes"]),
        "metro_urban_ai_firms": urb_ai,
        "metro_urban_dst_enterprises": urb_ent,
        "metro_urban_lq": round(urb_lq, 3) if urb_lq is not None else None,
        "non_metro_peripheral_ai_firms": per_ai,
        "non_metro_peripheral_dst_enterprises": per_ent,
        "non_metro_peripheral_lq": round(per_lq, 3) if per_lq is not None else None,
        "groups": group_rows,
    }
    return group_rows, meta


def _run_live_verification(
    cfg: dict[str, Any],
    vcfg: dict[str, Any],
    v_dir: Path,
    bge_rows: list[dict[str, str]],
    *,
    max_firms: int,
    dry_run: bool,
    logger,
) -> tuple[Path, dict[str, dict[str, Any]]]:
    """Run resumable live LLM verification using a pluggable adapter with per-row provenance."""
    pool_path = Path(cfg["inputs"]["paragraph_pool_jsonl"])
    preds_path = Path(cfg["inputs"]["paragraph_predictions_jsonl"])
    codebook_path = Path(cfg["inputs"]["codebook_md"])
    bge_threshold = float(cfg["model"]["bge_threshold"])
    stop_after = int(vcfg.get("stop_after_confirmed", 2))
    max_per_firm = int(vcfg.get("max_per_firm", 5))
    delay = float(vcfg.get("delay_seconds", 0.0))
    allow_mixed = bool(vcfg.get("allow_mixed_provenance", False))

    flagged_cids = sorted({r["company_id"] for r in bge_rows if int(r["bge_ai_ge1"]) == 1})
    if max_firms > 0:
        flagged_cids = flagged_cids[:max_firms]

    est_max_calls = len(flagged_cids) * max_per_firm
    logger.info(
        "Live mode plan: provider=%s model=%s | %d flagged firms | max %d calls (stop_after=%d, max_per_firm=%d)",
        vcfg["provider"],
        vcfg.get("model"),
        len(flagged_cids),
        est_max_calls,
        stop_after,
        max_per_firm,
    )
    if dry_run:
        return v_dir / "verify_responses.jsonl", {}

    pool = {r["paragraph_id"]: r for r in _read_jsonl(pool_path)}
    para_preds = _read_jsonl(preds_path)
    flagged_set = set(flagged_cids)
    flagged_by_firm: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in para_preds:
        cid = str(rec["company_id"])
        p = float(rec["p_bge_logreg_cal"])
        if p >= bge_threshold and cid in flagged_set:
            flagged_by_firm[cid].append(rec)
    for cid in flagged_by_firm:
        cands = sorted(
            flagged_by_firm[cid],
            key=lambda x: (-float(x["p_bge_logreg_cal"]), str(x["paragraph_id"])),
        )
        # Round-robin diversify across distinct pages so near-duplicate snippets on one page
        # do not crowd out AI offering descriptions on other pages before hitting max_per_firm.
        by_page: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for cand in cands:
            para_meta = pool.get(str(cand["paragraph_id"]), {})
            page_key = str(para_meta.get("url") or para_meta.get("page_id") or cand["paragraph_id"])
            by_page[page_key].append(cand)
        page_queues = sorted(
            by_page.values(),
            key=lambda q: (-float(q[0]["p_bge_logreg_cal"]), str(q[0]["paragraph_id"])),
        )
        diversified: list[dict[str, Any]] = []
        while any(page_queues):
            for q in page_queues:
                if q:
                    diversified.append(q.pop(0))
        flagged_by_firm[cid] = diversified

    adapter = build_adapter(vcfg, codebook_path)
    log_path = v_dir / "verify_responses.jsonl"
    cached_by_pid: dict[str, dict[str, Any]] = {}
    if log_path.exists():
        for line_no, rec in enumerate(_read_jsonl(log_path), 1):
            if not allow_mixed:
                mismatches = []
                if rec.get("model") and rec["model"] != adapter.model:
                    mismatches.append(f"model ({rec['model']} != {adapter.model})")
                if rec.get("prompt_sha256") and rec["prompt_sha256"] != adapter.prompt_sha256:
                    mismatches.append("prompt_sha256")
                if rec.get("codebook_sha256") and rec["codebook_sha256"] != adapter.codebook_sha256:
                    mismatches.append("codebook_sha256")
                if mismatches:
                    raise RuntimeError(
                        f"Provenance mismatch on resume in {log_path} line {line_no}: {', '.join(mismatches)}. "
                        "Use a new verifier ID or set allow_mixed_provenance: true explicitly."
                    )
            cached_by_pid[str(rec["paragraph_id"])] = rec
    logger.info("Resuming from %d cached responses in %s", len(cached_by_pid), log_path)

    checked: dict[str, int] = defaultdict(int)
    confirmed: dict[str, int] = defaultdict(int)
    with log_path.open("a", encoding="utf-8") as fh:
        for cid in flagged_cids:
            for cand in flagged_by_firm.get(cid, []):
                if confirmed[cid] >= stop_after or checked[cid] >= max_per_firm:
                    break
                pid = str(cand["paragraph_id"])
                if pid in cached_by_pid:
                    rec = cached_by_pid[pid]
                    checked[cid] += 1
                    if int(rec["label"]) == 1:
                        confirmed[cid] += 1
                    continue
                para = pool[pid]
                res = adapter.score_paragraph(text=para["text"], language=para.get("language", "da"))
                out_rec = {
                    "paragraph_id": pid,
                    "company_id": cid,
                    "language": para.get("language", "da"),
                    "has_ai_keyword": bool(cand.get("has_ai_keyword", False)),
                    "p_bge_logreg_cal": round(float(cand["p_bge_logreg_cal"]), 6),
                    **res,
                }
                fh.write(json.dumps(out_rec, ensure_ascii=False) + "\n")
                fh.flush()
                cached_by_pid[pid] = out_rec
                checked[cid] += 1
                if int(res["label"]) == 1:
                    confirmed[cid] += 1
                if delay > 0:
                    time.sleep(delay)

    by_id = {
        cid: {
            "checked": checked[cid],
            "confirmed": confirmed[cid],
            "ge1": int(confirmed[cid] >= 1),
            "ge2": int(confirmed[cid] >= 2),
        }
        for cid in {r["company_id"] for r in bge_rows}
    }
    return log_path, by_id


def _export_verifier_audit(
    cfg: dict[str, Any], v_dir: Path, verified_rows: list[dict[str, Any]], logger
) -> None:
    rng = random.Random(int(cfg.get("random_seed", 42)))
    audit_cfg = cfg.get("audit", {})
    audit_dir = v_dir / "audit"
    audit_dir.mkdir(parents=True, exist_ok=True)
    sorted_rows = sorted(verified_rows, key=lambda r: str(r["company_id"]))
    buckets = {
        "confirmed_sample.csv": (
            [r for r in sorted_rows if r["llm_verified_ai_ge1"] == 1],
            int(audit_cfg.get("confirmed_sample_size", 30)),
        ),
        "rejected_sample.csv": (
            [r for r in sorted_rows if r["bge_ai_ge1"] == 1 and r["llm_verified_ai_ge1"] == 0],
            int(audit_cfg.get("rejected_sample_size", 30)),
        ),
        "borderline_sample.csv": (
            [r for r in sorted_rows if r["confirmed_paras"] == 1],
            int(audit_cfg.get("borderline_sample_size", 30)),
        ),
    }
    for fname, (pool_rows, k) in buckets.items():
        sample = rng.sample(pool_rows, min(k, len(pool_rows)))
        out = [
            {
                "company_id": r["company_id"],
                "company_name": r["company_name"],
                "kommune_code": r["kommune_code"],
                "kommune_name": r["kommune_name"],
                "location_tier_v1": r["location_tier_v1"],
                "derived_domain": r["derived_domain"],
                "bge_max_p": r["bge_max_p"],
                "checked_paras": r["checked_paras"],
                "confirmed_paras": r["confirmed_paras"],
                "llm_verified_ai_ge1": r["llm_verified_ai_ge1"],
                "llm_verified_ai_ge2": r["llm_verified_ai_ge2"],
                "manual_label": "",
                "manual_note": "",
            }
            for r in sample
        ]
        atomic_write_csv(audit_dir / fname, out)
    logger.info("Exported verifier audit samples -> %s", audit_dir)


def _export_model_comparison_audit(
    run_dir: Path, cfg: dict[str, Any], logger
) -> None:
    verifier_rows: dict[str, dict[str, dict[str, Any]]] = {}
    providers: dict[str, str] = {}
    for verifier_id, vcfg in cfg.get("verifiers", {}).items():
        path = run_dir / "verifiers" / verifier_id / "verified_firms.csv"
        if path.exists():
            verifier_rows[verifier_id] = {
                row["company_id"]: row for row in _read_csv(path)
            }
            providers[verifier_id] = str(vcfg.get("provider", verifier_id))
    if len(verifier_rows) < 2:
        return

    hist_adjudicated: dict[str, dict[str, str]] = {}
    hist_disagree_path = cfg.get("audit", {}).get("historical_disagreements_csv")
    if hist_disagree_path and Path(hist_disagree_path).exists():
        hist_adjudicated = {
            str(r["company_id"]): r for r in _read_csv(hist_disagree_path)
        }

    verifier_ids = sorted(verifier_rows)
    left_id, right_id = verifier_ids[0], verifier_ids[1]
    left, right = verifier_rows[left_id], verifier_rows[right_id]
    common = sorted(set(left) & set(right))
    disagreements = []
    for cid in common:
        lrow, rrow = left[cid], right[cid]
        l_ge1 = int(lrow["llm_verified_ai_ge1"])
        r_ge1 = int(rrow["llm_verified_ai_ge1"])
        if l_ge1 == r_ge1:
            continue
        h = hist_adjudicated.get(cid, {})
        disagreement_dir = f"{providers[left_id]}_only" if l_ge1 == 1 else f"{providers[right_id]}_only"
        disagreements.append(
            {
                "company_id": cid,
                "company_name": lrow["company_name"],
                "hovedbranche": lrow.get("hovedbranche", h.get("hovedbranche", "")),
                "kommune_code": lrow["kommune_code"],
                "kommune_name": lrow["kommune_name"],
                "location_tier_v1": lrow.get("location_tier_v1", ""),
                "derived_domain": lrow.get("derived_domain", h.get("derived_domain", "")),
                "disagreement": disagreement_dir,
                "bge_max_p": lrow["bge_max_p"],
                "left_verifier_id": left_id,
                "left_provider": providers[left_id],
                "left_llm_verified_ai_ge1": l_ge1,
                "left_confirmed_paras": int(lrow["confirmed_paras"]),
                "right_verifier_id": right_id,
                "right_provider": providers[right_id],
                "right_llm_verified_ai_ge1": r_ge1,
                "right_confirmed_paras": int(rrow["confirmed_paras"]),
                "gemini_rules": h.get("gemini_rules", ""),
                "gemma4_rules": h.get("gemma4_rules", ""),
                "manual_label": str(h.get("manual_label", "")).strip(),
                "manual_note": str(h.get("manual_note", "")).strip(),
            }
        )
    limit = int(cfg.get("audit", {}).get("model_comparison_sample_size", 40))
    rng = random.Random(int(cfg.get("random_seed", 42)))
    sample = rng.sample(disagreements, min(limit, len(disagreements)))
    sample.sort(key=lambda r: (r["disagreement"], -float(r["bge_max_p"]), r["company_id"]))

    out = run_dir / "audit" / "model_comparison_sample.csv"
    atomic_write_csv(out, sample)
    outputs_sha = {out.as_posix(): sha256_file(out)}

    if any(r["manual_label"] in {"0", "1"} for r in sample):
        left_metrics = score_csv(out, "left_llm_verified_ai_ge1")
        left_metrics["verifier_id"] = left_id
        left_metrics["provider"] = providers[left_id]
        right_metrics = score_csv(out, "right_llm_verified_ai_ge1")
        right_metrics["verifier_id"] = right_id
        right_metrics["provider"] = providers[right_id]
        metrics_out = run_dir / "audit" / "model_comparison_metrics.json"
        atomic_write_json(
            metrics_out,
            {
                "created_at_utc": utc_now_iso(),
                "sample_csv": out.as_posix(),
                "results": [left_metrics, right_metrics],
            },
        )
        outputs_sha[metrics_out.as_posix()] = sha256_file(metrics_out)

    write_stage_status(
        run_dir / "stage_status.json",
        "audit_model_comparison",
        "completed",
        outputs_sha256=outputs_sha,
        details={
            "sampled": len(sample),
            "disagreements": len(disagreements),
            "adjudicated": sum(1 for r in sample if r["manual_label"] in {"0", "1"}),
            "verifiers": [left_id, right_id],
        },
    )
    logger.info(
        "Exported %d/%d verifier disagreements -> %s",
        len(sample),
        len(disagreements),
        out,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Pipeline 2: Checksum-bound LLM verifier runner.")
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--verifier", required=True, help="Key under config.verifiers")
    parser.add_argument("--dry-run", action="store_true", help="Verify Stage 1 checksums and exit")
    parser.add_argument("--max-firms", type=int, default=0, help="Limit flagged firms in live mode (0 = all)")
    args = parser.parse_args()

    cfg = load_yaml(args.config)
    run_dir = Path(cfg["output_root"])
    vcfg = cfg["verifiers"][args.verifier]
    mode = str(vcfg.get("mode", "historical")).lower()
    v_dir = run_dir / "verifiers" / args.verifier
    v_dir.mkdir(parents=True, exist_ok=True)
    logger = setup_run_logger(v_dir / "verifier.log", name=f"run_verifier.{args.verifier}")

    stage1_entry = verify_stage_completed(run_dir / "stage_status.json", "bge_score")
    logger.info(
        "Verified Stage 1 handoff (bge_score completed; %d SHA-256 outputs matched).",
        len(stage1_entry["outputs_sha256"]),
    )

    bge_csv = run_dir / "predictions" / "bge_firms.csv"
    bge_rows = _read_csv(bge_csv)

    if mode == "live":
        if str(vcfg.get("provider", "")).lower() == "gemini":
            api_key = os.environ.get("GEMINI_API_KEY", "").strip()
            if not api_key or api_key == "your_gemini_api_key_here":
                from ai_modeling.score_gemini_eval import _load_dotenv

                _load_dotenv()
                api_key = os.environ.get("GEMINI_API_KEY", "").strip()
            if not api_key or api_key == "your_gemini_api_key_here":
                raise RuntimeError("GEMINI_API_KEY is missing for Gemini live verification")
        log_path, live_by_id = _run_live_verification(
            cfg, vcfg, v_dir, bge_rows, max_firms=args.max_firms, dry_run=args.dry_run, logger=logger
        )
        if args.dry_run:
            logger.info("Dry-run complete (no outputs written).")
            return
        hist_csv = None
        hist_jsonl = log_path
    else:
        if args.dry_run:
            logger.info("Dry-run complete (no outputs written).")
            return
        hist_csv = Path(vcfg["historical_verified_csv"])
        hist_jsonl = Path(vcfg["historical_verify_jsonl"])
        hist_by_id = {r["company_id"]: r for r in _read_csv(hist_csv)}
        live_by_id = {
            cid: {
                "checked": int(hv[vcfg["checked_col"]]),
                "confirmed": int(hv[vcfg["confirmed_col"]]),
                "ge1": int(hv[vcfg["ge1_col"]]),
                "ge2": int(hv[vcfg["ge2_col"]]),
            }
            for cid, hv in hist_by_id.items()
        }

    cls_info = load_spatial_classification(cfg["spatial"]["classification_yaml"])
    dst_sens_path = cfg["spatial"].get("sensitivity_classification_yaml")
    dst_sens_cls = load_spatial_classification(dst_sens_path) if dst_sens_path and Path(dst_sens_path).exists() else None
    dst_muns, dst_total = load_statbank_gf12_enterprises(cfg["spatial"]["gf12_csv"])
    tier_map = cls_info["tier_by_kommune"]

    verified_rows: list[dict[str, Any]] = []
    by_kom: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in bge_rows:
        cid = r["company_id"]
        vr = live_by_id[cid]
        rec = {
            **r,
            "bge_ai_ge1": int(r["bge_ai_ge1"]),
            "checked_paras": vr["checked"],
            "confirmed_paras": vr["confirmed"],
            "llm_verified_ai_ge1": vr["ge1"],
            "llm_verified_ai_ge2": vr["ge2"],
        }
        verified_rows.append(rec)
        if rec["kommune_code"] in dst_muns:
            by_kom[rec["kommune_code"]].append(rec)

    verified_out = v_dir / "verified_firms.csv"
    atomic_write_csv(verified_out, verified_rows)
    _export_verifier_audit(cfg, v_dir, verified_rows, logger)
    _export_model_comparison_audit(run_dir, cfg, logger)

    sp_dir = v_dir / "spatial_verified"
    sp_dir.mkdir(parents=True, exist_ok=True)
    tot_ge1 = sum(r["llm_verified_ai_ge1"] for r in verified_rows if r["kommune_code"] in dst_muns)
    tot_ge2 = sum(r["llm_verified_ai_ge2"] for r in verified_rows if r["kommune_code"] in dst_muns)

    mun_rows: list[dict[str, Any]] = []
    for code in sorted(dst_muns.keys()):
        dst = dst_muns[code]
        sub = by_kom.get(code, [])
        n_ge1 = sum(r["llm_verified_ai_ge1"] for r in sub)
        n_ge2 = sum(r["llm_verified_ai_ge2"] for r in sub)
        ent_m = dst["total_enterprises_dst"]
        lq1 = compute_lq(n_ge1, tot_ge1, ent_m, dst_total)
        lq2 = compute_lq(n_ge2, tot_ge2, ent_m, dst_total)
        row_out: dict[str, Any] = {
            "kommune_code": code,
            "kommune_name": dst["kommune_name_dst"],
            "location_tier": tier_map[code],
        }
        if dst_sens_cls is not None:
            gkey = dst_sens_cls["group_by_kommune"].get(code, "")
            row_out["dst_kommune_group"] = dst_sens_cls["group_labels"].get(gkey, gkey)
            row_out["location_tier_dst"] = dst_sens_cls["tier_by_kommune"].get(code, "")
        row_out.update(
            {
                "firms_in_sample": len(sub),
                "ai_firms_verified_ge1": n_ge1,
                "ai_firms_verified_ge2": n_ge2,
                "total_enterprises_dst_2024": ent_m,
                "lq_verified_ge1": round(lq1, 4) if lq1 is not None else None,
                "lq_verified_ge2": round(lq2, 4) if lq2 is not None else None,
                "small_count_flag_ge1": int(0 < n_ge1 < 3),
            }
        )
        mun_rows.append(row_out)
    mun_rows.sort(key=lambda r: (r["ai_firms_verified_ge1"], r["lq_verified_ge1"] or 0.0), reverse=True)
    mun_out = sp_dir / "verified_statbank_lq_municipalities.csv"
    atomic_write_csv(mun_out, mun_rows)

    urb_ent = sum(r["total_enterprises_dst_2024"] for r in mun_rows if r["location_tier"] == "urban")
    per_ent = sum(r["total_enterprises_dst_2024"] for r in mun_rows if r["location_tier"] == "peripheral")
    urb_ge1 = sum(r["ai_firms_verified_ge1"] for r in mun_rows if r["location_tier"] == "urban")
    per_ge1 = sum(r["ai_firms_verified_ge1"] for r in mun_rows if r["location_tier"] == "peripheral")
    urb_ge2 = sum(r["ai_firms_verified_ge2"] for r in mun_rows if r["location_tier"] == "urban")
    per_ge2 = sum(r["ai_firms_verified_ge2"] for r in mun_rows if r["location_tier"] == "peripheral")

    sp_summary: dict[str, Any] = {
        "created_at_utc": utc_now_iso(),
        "run_id": cfg["run_id"],
        "verifier_id": args.verifier,
        "spatial_layer": "llm_verified",
        "provider": vcfg["provider"],
        "model": vcfg["model"],
        "classification_version": cls_info["classification_version"],
        "statbank_table": f"GF12 ({cfg['spatial']['gf12_year']}, TOT Industry total)",
        "statbank_total_enterprises_dk": dst_total,
        "ai_firms_verified_ge1": tot_ge1,
        "ai_firms_verified_ge2": tot_ge2,
        "bge_false_positives_rejected": sum(r["bge_ai_ge1"] for r in verified_rows) - tot_ge1,
        "urban_lq_ge1": round(compute_lq(urb_ge1, tot_ge1, urb_ent, dst_total) or 0.0, 3),
        "peripheral_lq_ge1": round(compute_lq(per_ge1, tot_ge1, per_ent, dst_total) or 0.0, 3),
        "urban_lq_ge2": round(compute_lq(urb_ge2, tot_ge2, urb_ent, dst_total) or 0.0, 3),
        "peripheral_lq_ge2": round(compute_lq(per_ge2, tot_ge2, per_ent, dst_total) or 0.0, 3),
        "top_5_ge1": [
            {
                "kommune_code": r["kommune_code"],
                "kommune_name": r["kommune_name"],
                "ai_firms_verified_ge1": r["ai_firms_verified_ge1"],
                "lq_verified_ge1": r["lq_verified_ge1"],
            }
            for r in mun_rows[:5]
        ],
    }

    outputs_sha = {
        verified_out.as_posix(): sha256_file(verified_out),
        mun_out.as_posix(): sha256_file(mun_out),
    }
    if dst_sens_cls is not None:
        dst_rows, dst_meta = compute_dst_typology_summary(
            mun_rows,
            dst_sens_cls,
            count_col="ai_firms_verified_ge1",
            total_ai=tot_ge1,
            dst_total=dst_total,
        )
        dst_csv_out = sp_dir / "verified_dst_kommune_groups.csv"
        atomic_write_csv(dst_csv_out, dst_rows)
        outputs_sha[dst_csv_out.as_posix()] = sha256_file(dst_csv_out)
        sp_summary["dst_typology_sensitivity_ge1"] = dst_meta

    sp_sum_out = sp_dir / "verified_spatial_summary.json"
    atomic_write_json(sp_sum_out, sp_summary)
    outputs_sha[sp_sum_out.as_posix()] = sha256_file(sp_sum_out)

    input_hashes: dict[str, str] = {hist_jsonl.as_posix(): sha256_file(hist_jsonl)}
    if hist_csv is not None:
        input_hashes[hist_csv.as_posix()] = sha256_file(hist_csv)

    meta = {
        "created_at_utc": utc_now_iso(),
        "run_id": cfg["run_id"],
        "verifier_id": args.verifier,
        "mode": mode,
        "provider": vcfg["provider"],
        "model": vcfg["model"],
        "random_seed": cfg.get("random_seed", 42),
        "classification_thresholds": {
            "bge_threshold": cfg["model"]["bge_threshold"],
            "stop_after_confirmed": vcfg.get("stop_after_confirmed"),
            "max_per_firm": vcfg.get("max_per_firm"),
            "max_firms": args.max_firms,
        },
        "git": git_commit_info("."),
        "stage1_bge_outputs_sha256": stage1_entry["outputs_sha256"],
        "verifier_inputs_sha256": input_hashes,
        "codebook_sha256": sha256_file(cfg["inputs"]["codebook_md"]),
        "spatial_summary": sp_summary,
        "companies_processed": len(verified_rows),
        "errors": [],
    }
    meta_out = v_dir / "verifier_metadata.json"
    atomic_write_json(meta_out, meta)
    outputs_sha[meta_out.as_posix()] = sha256_file(meta_out)

    write_stage_status(
        v_dir / "verifier_status.json",
        "verify_and_spatial",
        "completed",
        inputs_sha256=stage1_entry["outputs_sha256"],
        outputs_sha256=outputs_sha,
        details={
            "ge1": tot_ge1,
            "ge2": tot_ge2,
            "urban_lq_ge1": sp_summary["urban_lq_ge1"],
            "peripheral_lq_ge1": sp_summary["peripheral_lq_ge1"],
        },
    )
    logger.info(
        "Verifier '%s' OK: ge1=%d (Urban LQ=%.3f, Periph LQ=%.3f) | ge2=%d (Urban LQ=%.3f, Periph LQ=%.3f) -> %s",
        args.verifier,
        tot_ge1,
        sp_summary["urban_lq_ge1"],
        sp_summary["peripheral_lq_ge1"],
        tot_ge2,
        sp_summary["urban_lq_ge2"],
        sp_summary["peripheral_lq_ge2"],
        v_dir,
    )


def _main_with_error_metadata() -> None:
    try:
        main()
    except Exception as exc:
        config_path = None
        verifier_id = None
        for index, value in enumerate(sys.argv):
            if value == "--config" and index + 1 < len(sys.argv):
                config_path = Path(sys.argv[index + 1])
            elif value == "--verifier" and index + 1 < len(sys.argv):
                verifier_id = sys.argv[index + 1]
        if config_path is not None and config_path.exists():
            cfg = load_yaml(config_path)
            metadata_path = (
                Path(cfg["output_root"])
                / "verifiers"
                / str(verifier_id or "unknown")
                / "verifier_metadata.json"
            )
            metadata = (
                json.loads(metadata_path.read_text(encoding="utf-8"))
                if metadata_path.exists()
                else {
                    "run_id": cfg.get("run_id"),
                    "verifier_id": verifier_id,
                    "config_path": config_path.as_posix(),
                }
            )
            metadata.setdefault("errors", []).append(
                {"timestamp_utc": utc_now_iso(), "stage": "verifier", "error": str(exc)}
            )
            atomic_write_json(metadata_path, metadata)
        raise


if __name__ == "__main__":
    _main_with_error_metadata()
