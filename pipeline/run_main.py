"""Pipeline 1: Main local baseline pipeline (Phase 1 & Phase 2).

Reads a YAML config (e.g. configs/run2_repro.yaml), validates inputs & fixed
municipality-level spatial classification (v1 primary + optional official
Statistics Denmark 5-tier sensitivity layer), binds a checksum-identified
Stage 1 BGE prediction output without modifying historical artefacts, scores
or binds retrained v3 TF-IDF spatial baselines, writes separated BGE baseline
spatial LQ tables under ``outputs/<run_id>/spatial_bge/``, and exports
reproducible audit CSVs under ``outputs/<run_id>/audit/``.

Usage:
    python -m pipeline.run_main --config configs/run2_repro.yaml
"""
from __future__ import annotations

import argparse
import csv
import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Any

from ai_modeling.score_run2_tfidf import score_corpus_tfidf_v3
from ai_spatial.municipalities import (
    compute_lq,
    load_geonames_postal_lookup,
    load_statbank_gf12_enterprises,
)
from pipeline.common import (
    atomic_write_csv,
    atomic_write_json,
    git_commit_info,
    load_spatial_classification,
    load_yaml,
    select_stages,
    setup_run_logger,
    sha256_file,
    utc_now_iso,
    validate_seed_csv,
    write_stage_status,
)
from pipeline.run_verifier import compute_dst_typology_summary


def _read_csv(path: str | Path) -> list[dict[str, str]]:
    with Path(path).open("r", encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh))


def _stage_preflight(cfg: dict[str, Any], out_dir: Path, logger) -> dict[str, Any]:
    inp = cfg["inputs"]
    sp = cfg["spatial"]
    mcfg = cfg["model"]
    required_files = {
        "seed_csv": inp["seed_csv"],
        "corpus_summary_json": inp["corpus_summary_json"],
        "stage1_company_csv": inp["stage1_company_csv"],
        "stage1_bge_summary_json": inp["stage1_bge_summary_json"],
        "codebook_md": inp["codebook_md"],
        "model_artifact": mcfg["artifact"],
        "classification_yaml": sp["classification_yaml"],
        "geonames_zip": sp["geonames_zip"],
        "gf12_csv": sp["gf12_csv"],
        "geojson_path": sp["geojson_path"],
    }
    if sp.get("sensitivity_classification_yaml"):
        required_files["sensitivity_classification_yaml"] = sp["sensitivity_classification_yaml"]
    if mcfg.get("tfidf_rf_v3_artifact") and mcfg.get("tfidf_logreg_v3_artifact"):
        required_files["tfidf_rf_v3_artifact"] = mcfg["tfidf_rf_v3_artifact"]
        required_files["tfidf_logreg_v3_artifact"] = mcfg["tfidf_logreg_v3_artifact"]
        if inp.get("paragraph_pool_jsonl"):
            required_files["paragraph_pool_jsonl"] = inp["paragraph_pool_jsonl"]
    elif inp.get("tfidf_company_csv"):
        required_files["tfidf_company_csv"] = inp["tfidf_company_csv"]

    input_hashes: dict[str, str] = {}
    for key, rel in required_files.items():
        p = Path(rel)
        if not p.exists():
            raise FileNotFoundError(f"Preflight failed — missing {key}: {p}")
        input_hashes[rel] = sha256_file(p)

    cls_info = load_spatial_classification(sp["classification_yaml"])
    dst_muns, dst_total = load_statbank_gf12_enterprises(sp["gf12_csv"])
    missing_muns = sorted(set(dst_muns.keys()) - set(cls_info["tier_by_kommune"].keys()))
    if missing_muns:
        raise ValueError(f"Spatial classification missing GF12 municipalities: {missing_muns}")

    sens_cls_info = None
    if sp.get("sensitivity_classification_yaml"):
        sens_cls_info = load_spatial_classification(sp["sensitivity_classification_yaml"])
        missing_sens = sorted(set(dst_muns.keys()) - set(sens_cls_info["tier_by_kommune"].keys()))
        if missing_sens:
            raise ValueError(f"Sensitivity classification missing GF12 municipalities: {missing_sens}")

    seed_report = validate_seed_csv(inp["seed_csv"])
    if seed_report["invalid_or_non_dk_postal"]:
        logger.warning(
            "Seed has missing/non-DK postal codes: %s",
            seed_report["invalid_or_non_dk_postal"][:10],
        )
    if seed_report["duplicate_domains"]:
        logger.warning(
            "Seed contains %d duplicate domains (crawler will consolidate company/domain variants)",
            len(seed_report["duplicate_domains"]),
        )

    stage1_rows = _read_csv(inp["stage1_company_csv"])
    if not stage1_rows:
        raise ValueError("Stage 1 CSV is empty")
    req_cols = {"company_id", "company_name", "postnr", "bge_max_p", "bge_flagged_paras", "bge_ai_ge1"}
    missing_cols = sorted(req_cols - set(stage1_rows[0].keys()))
    if missing_cols:
        raise ValueError(f"Stage 1 CSV missing required columns: {missing_cols}")

    cids = [r["company_id"] for r in stage1_rows]
    if len(cids) != len(set(cids)):
        raise ValueError("Duplicate company_id entries in Stage 1 CSV")

    logger.info(
        "Preflight OK: %d companies | %d GF12 municipalities (%d urban / %d peripheral, v=%s) | %d total DK enterprises",
        len(stage1_rows),
        len(dst_muns),
        len(cls_info["urban_codes"]),
        len(cls_info["peripheral_codes"]),
        cls_info["classification_version"],
        dst_total,
    )
    write_stage_status(
        out_dir / "stage_status.json",
        "preflight",
        "completed",
        inputs_sha256=input_hashes,
        details={"companies": len(stage1_rows), "gf12_municipalities": len(dst_muns)},
    )
    return {
        "input_hashes": input_hashes,
        "cls_info": cls_info,
        "sens_cls_info": sens_cls_info,
        "dst_muns": dst_muns,
        "dst_total": dst_total,
        "seed_report": seed_report,
    }


def _stage_bind_bge_predictions(
    cfg: dict[str, Any],
    out_dir: Path,
    cls_info: dict[str, Any],
    sens_cls_info: dict[str, Any] | None,
    logger,
) -> tuple[Path, list[dict[str, Any]]]:
    """Bind immutable historical Stage 1 BGE predictions into outputs/<run_id>/predictions/."""
    src_csv = Path(cfg["inputs"]["stage1_company_csv"])
    postal_lookup = load_geonames_postal_lookup(cfg["spatial"]["geonames_zip"])
    tier_map = cls_info["tier_by_kommune"]
    bge_rows = _read_csv(src_csv)

    normalized: list[dict[str, Any]] = []
    unmapped: list[str] = []
    for r in bge_rows:
        raw_post = str(r.get("postnr") or "").strip()
        postal = raw_post.zfill(4) if raw_post else ""
        geo = postal_lookup.get(postal) if postal else None
        if not geo:
            unmapped.append(f"{r['company_id']}:{raw_post}")
            kom_code, kom_name, region_name, lat, lon, tier = (
                "999", "Unknown", "Unknown", None, None, "unmapped"
            )
            dst_grp, dst_tier = "unmapped", "unmapped"
        else:
            kom_code = geo["kommune_code"]
            kom_name = geo["kommune_name"]
            region_name = geo["region_name"]
            lat = geo["lat"]
            lon = geo["lon"]
            tier = tier_map.get(kom_code, "unmapped")
            if sens_cls_info is not None:
                gkey = sens_cls_info["group_by_kommune"].get(kom_code, "unmapped")
                dst_grp = sens_cls_info["group_labels"].get(gkey, gkey)
                dst_tier = sens_cls_info["tier_by_kommune"].get(kom_code, "unmapped")
            else:
                dst_grp, dst_tier = "", ""

        rec: dict[str, Any] = {
            "company_id": r["company_id"],
            "company_name": r["company_name"],
            "hovedbranche": r.get("hovedbranche", ""),
            "postnr": postal,
            "by": r.get("by", ""),
            "kommune_code": kom_code,
            "kommune_name": kom_name,
            "region_name": region_name,
            "location_tier_v1": tier,
        }
        if sens_cls_info is not None:
            rec["dst_kommune_group"] = dst_grp
            rec["location_tier_dst"] = dst_tier
        rec.update(
            {
                "lat": lat,
                "lon": lon,
                "derived_domain": r.get("derived_domain", ""),
                "in_run1_ai_web": int(r.get("in_run1_ai_web", 0)),
                "bge_max_p": float(r["bge_max_p"]),
                "bge_flagged_paras": int(r["bge_flagged_paras"]),
                "bge_ai_ge1": int(r["bge_ai_ge1"]),
            }
        )
        normalized.append(rec)

    bge_out = out_dir / "predictions" / "bge_firms.csv"
    atomic_write_csv(bge_out, normalized)
    bge_hash = sha256_file(bge_out)

    flagged_out = out_dir / "predictions" / "bge_flagged_firms.csv"
    flagged = [r for r in normalized if r["bge_ai_ge1"] == 1]
    atomic_write_csv(flagged_out, flagged)
    flagged_hash = sha256_file(flagged_out)

    write_stage_status(
        out_dir / "stage_status.json",
        "bge_score",
        "completed",
        inputs_sha256={src_csv.as_posix(): sha256_file(src_csv)},
        outputs_sha256={
            bge_out.as_posix(): bge_hash,
            flagged_out.as_posix(): flagged_hash,
        },
        details={
            "total_companies": len(normalized),
            "bge_flagged_ge1": len(flagged),
            "unmapped_companies": unmapped,
            "bge_threshold": cfg["model"]["bge_threshold"],
            "model": cfg["model"]["name"],
        },
    )
    logger.info(
        "Stage 1 bound (bge_score): %d firms | %d flagged (bge_ai_ge1=1) | %d unmapped -> %s",
        len(normalized),
        len(flagged),
        len(unmapped),
        bge_out,
    )
    return bge_out, normalized


def _stage_spatial_bge(
    cfg: dict[str, Any],
    out_dir: Path,
    bge_csv: Path,
    bge_rows: list[dict[str, Any]],
    cls_info: dict[str, Any],
    sens_cls_info: dict[str, Any] | None,
    dst_muns: dict[str, dict],
    dst_total: int,
    logger,
) -> dict[str, Any]:
    """Compute BGE-ONLY baseline spatial LQ outputs under outputs/<run_id>/spatial_bge/."""
    sp_dir = out_dir / "spatial_bge"
    sp_dir.mkdir(parents=True, exist_ok=True)
    tier_map = cls_info["tier_by_kommune"]

    by_kom: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in bge_rows:
        if r["kommune_code"] in dst_muns:
            by_kom[r["kommune_code"]].append(r)

    total_ai = sum(r["bge_ai_ge1"] for r in bge_rows if r["kommune_code"] in dst_muns)
    mun_rows: list[dict[str, Any]] = []
    for code in sorted(dst_muns.keys()):
        dst = dst_muns[code]
        sub = by_kom.get(code, [])
        n_ai = sum(r["bge_ai_ge1"] for r in sub)
        ent_m = dst["total_enterprises_dst"]
        lq = compute_lq(n_ai, total_ai, ent_m, dst_total)
        row_out: dict[str, Any] = {
            "kommune_code": code,
            "kommune_name": dst["kommune_name_dst"],
            "location_tier": tier_map[code],
        }
        if sens_cls_info is not None:
            gkey = sens_cls_info["group_by_kommune"].get(code, "")
            row_out["dst_kommune_group"] = sens_cls_info["group_labels"].get(gkey, gkey)
            row_out["location_tier_dst"] = sens_cls_info["tier_by_kommune"].get(code, "")
        row_out.update(
            {
                "firms_in_sample": len(sub),
                "ai_firms_bge_ge1": n_ai,
                "total_enterprises_dst_2024": ent_m,
                "dst_share_of_dk_pct": round(ent_m / dst_total * 100, 4),
                "lq_bge_ge1": round(lq, 4) if lq is not None else None,
                "small_count_flag": int(0 < n_ai < 3),
            }
        )
        mun_rows.append(row_out)
    mun_rows.sort(key=lambda r: (r["ai_firms_bge_ge1"], r["lq_bge_ge1"] or 0.0), reverse=True)

    urb_ai = sum(r["ai_firms_bge_ge1"] for r in mun_rows if r["location_tier"] == "urban")
    per_ai = sum(r["ai_firms_bge_ge1"] for r in mun_rows if r["location_tier"] == "peripheral")
    urb_ent = sum(r["total_enterprises_dst_2024"] for r in mun_rows if r["location_tier"] == "urban")
    per_ent = sum(r["total_enterprises_dst_2024"] for r in mun_rows if r["location_tier"] == "peripheral")
    urb_lq = compute_lq(urb_ai, total_ai, urb_ent, dst_total)
    per_lq = compute_lq(per_ai, total_ai, per_ent, dst_total)

    mun_out = sp_dir / "bge_statbank_lq_municipalities.csv"
    atomic_write_csv(mun_out, mun_rows)
    outputs_sha = {mun_out.as_posix(): sha256_file(mun_out)}

    summary: dict[str, Any] = {
        "created_at_utc": utc_now_iso(),
        "run_id": cfg["run_id"],
        "spatial_layer": "bge_baseline",
        "classification_version": cls_info["classification_version"],
        "statbank_table": f"GF12 ({cfg['spatial']['gf12_year']}, TOT Industry total)",
        "statbank_total_enterprises_dk": dst_total,
        "ai_firms_bge_ge1_mapped": total_ai,
        "active_municipalities": sum(1 for r in mun_rows if r["ai_firms_bge_ge1"] > 0),
        "mun_lq_gt_1": sum(1 for r in mun_rows if (r["lq_bge_ge1"] or 0.0) > 1.0),
        "mun_lq_gt_1_min3": sum(1 for r in mun_rows if (r["lq_bge_ge1"] or 0.0) > 1.0 and r["ai_firms_bge_ge1"] >= 3),
        "urban_ai_firms": urb_ai,
        "urban_ai_share_pct": round(urb_ai / total_ai * 100, 2) if total_ai else 0.0,
        "urban_dst_enterprises": urb_ent,
        "urban_lq": round(urb_lq, 3) if urb_lq is not None else None,
        "peripheral_ai_firms": per_ai,
        "peripheral_ai_share_pct": round(per_ai / total_ai * 100, 2) if total_ai else 0.0,
        "peripheral_dst_enterprises": per_ent,
        "peripheral_lq": round(per_lq, 3) if per_lq is not None else None,
    }
    if sens_cls_info is not None:
        dst_rows, dst_meta = compute_dst_typology_summary(
            mun_rows,
            sens_cls_info,
            count_col="ai_firms_bge_ge1",
            total_ai=total_ai,
            dst_total=dst_total,
        )
        dst_out = sp_dir / "bge_dst_kommune_groups.csv"
        atomic_write_csv(dst_out, dst_rows)
        outputs_sha[dst_out.as_posix()] = sha256_file(dst_out)
        summary["dst_typology_sensitivity"] = dst_meta

    sum_out = sp_dir / "bge_spatial_summary.json"
    atomic_write_json(sum_out, summary)
    outputs_sha[sum_out.as_posix()] = sha256_file(sum_out)

    write_stage_status(
        out_dir / "stage_status.json",
        "spatial_bge",
        "completed",
        inputs_sha256={bge_csv.as_posix(): sha256_file(bge_csv)},
        outputs_sha256=outputs_sha,
        details={"urban_lq": summary["urban_lq"], "peripheral_lq": summary["peripheral_lq"]},
    )
    logger.info(
        "spatial_bge OK: %d AI firms | Urban LQ=%.3f | Peripheral LQ=%.3f -> %s",
        total_ai,
        summary["urban_lq"],
        summary["peripheral_lq"],
        sp_dir,
    )
    return summary


def _stage_spatial_tfidf(
    cfg: dict[str, Any],
    out_dir: Path,
    cls_info: dict[str, Any],
    sens_cls_info: dict[str, Any] | None,
    dst_muns: dict[str, dict],
    dst_total: int,
    logger,
) -> dict[str, Any]:
    """Compute TF-IDF spatial LQ tables using retrained v3 keyword-gated artifacts (leaving v1 untouched)."""
    mcfg = cfg["model"]
    inp = cfg["inputs"]
    inputs_sha: dict[str, str] = {}

    if inp.get("tfidf_company_csv") and Path(inp["tfidf_company_csv"]).exists():
        src = Path(inp["tfidf_company_csv"])
        inputs_sha[src.as_posix()] = sha256_file(src)
    elif mcfg.get("tfidf_rf_v3_artifact") and mcfg.get("tfidf_logreg_v3_artifact"):
        tfidf_pred_dir = out_dir / "predictions" / "tfidf_v3"
        src = tfidf_pred_dir / "company_predictions_tfidf_v3.csv"
        pool_path = Path(inp["paragraph_pool_jsonl"])
        rf_art = Path(mcfg["tfidf_rf_v3_artifact"])
        lr_art = Path(mcfg["tfidf_logreg_v3_artifact"])
        comp_json = Path(inp["company_corpus_json"]) if inp.get("company_corpus_json") else None
        logger.info("Scoring corpus with fixed retrained v3 TF-IDF models -> %s", tfidf_pred_dir)
        score_corpus_tfidf_v3(
            pool_jsonl=pool_path,
            rf_v3_artifact=rf_art,
            logreg_v3_artifact=lr_art,
            rf_threshold=float(mcfg.get("tfidf_rf_v3_threshold", 0.176246)),
            logreg_threshold=float(mcfg.get("tfidf_logreg_v3_threshold", 0.210198)),
            output_dir=tfidf_pred_dir,
            company_corpus_json=comp_json,
        )
        inputs_sha[pool_path.as_posix()] = sha256_file(pool_path)
        inputs_sha[rf_art.as_posix()] = sha256_file(rf_art)
        inputs_sha[lr_art.as_posix()] = sha256_file(lr_art)
    else:
        raise ValueError("No TF-IDF v3 artifacts or tfidf_company_csv configured")

    postal_lookup = load_geonames_postal_lookup(cfg["spatial"]["geonames_zip"])
    tier_map = cls_info["tier_by_kommune"]
    rows = _read_csv(src)
    is_v3 = bool(rows and "rf_v3_gated_ge1" in rows[0])
    primary_flag_col = "rf_v3_gated_ge1" if is_v3 else "logreg_ai_p50_ge1"
    classification_name = "tfidf_rf_v3_kw_gated_ge1" if is_v3 else "tfidf_logreg_p50_ge1"

    by_kom: dict[str, list[dict[str, Any]]] = defaultdict(list)
    unmapped: list[str] = []
    for row in rows:
        postal = str(row.get("postnr") or "").strip().zfill(4)
        geo = postal_lookup.get(postal)
        if geo and geo["kommune_code"] in dst_muns:
            normalized = dict(row)
            normalized["kommune_code"] = geo["kommune_code"]
            normalized["kommune_name"] = geo["kommune_name"]
            normalized["location_tier"] = tier_map[geo["kommune_code"]]
            normalized["tfidf_ai_ge1"] = int(row[primary_flag_col])
            normalized["tfidf_logreg_v3_ge1"] = int(row.get("logreg_v3_gated_ge1", row[primary_flag_col]))
            by_kom[geo["kommune_code"]].append(normalized)
        else:
            unmapped.append(f"{row['company_id']}:{postal}")

    total_ai = sum(int(row["tfidf_ai_ge1"]) for sub in by_kom.values() for row in sub)
    total_lr_ai = sum(int(row["tfidf_logreg_v3_ge1"]) for sub in by_kom.values() for row in sub)
    mun_rows: list[dict[str, Any]] = []
    for code in sorted(dst_muns.keys()):
        dst = dst_muns[code]
        sub = by_kom.get(code, [])
        n_ai = sum(row["tfidf_ai_ge1"] for row in sub)
        n_lr = sum(row["tfidf_logreg_v3_ge1"] for row in sub)
        lq_val = compute_lq(n_ai, total_ai, dst["total_enterprises_dst"], dst_total)
        lq_lr = compute_lq(n_lr, total_lr_ai, dst["total_enterprises_dst"], dst_total)
        row_out: dict[str, Any] = {
            "kommune_code": code,
            "kommune_name": dst["kommune_name_dst"],
            "location_tier": tier_map[code],
        }
        if sens_cls_info is not None:
            gkey = sens_cls_info["group_by_kommune"].get(code, "")
            row_out["dst_kommune_group"] = sens_cls_info["group_labels"].get(gkey, gkey)
            row_out["location_tier_dst"] = sens_cls_info["tier_by_kommune"].get(code, "")
        row_out.update(
            {
                "firms_in_sample": len(sub),
                "ai_firms_tfidf_ge1": n_ai,
                "ai_firms_tfidf_logreg_v3_ge1": n_lr,
                "total_enterprises_dst_2024": dst["total_enterprises_dst"],
                "lq_tfidf_ge1": round(lq_val, 4) if lq_val is not None else None,
                "lq_tfidf_logreg_v3_ge1": round(lq_lr, 4) if lq_lr is not None else None,
                "small_count_flag": int(0 < n_ai < 3),
            }
        )
        mun_rows.append(row_out)
    mun_rows.sort(
        key=lambda row: (row["ai_firms_tfidf_ge1"], row["lq_tfidf_ge1"] or 0.0),
        reverse=True,
    )

    urban_ai = sum(row["ai_firms_tfidf_ge1"] for row in mun_rows if row["location_tier"] == "urban")
    peripheral_ai = sum(
        row["ai_firms_tfidf_ge1"] for row in mun_rows if row["location_tier"] == "peripheral"
    )
    urban_enterprises = sum(
        row["total_enterprises_dst_2024"] for row in mun_rows if row["location_tier"] == "urban"
    )
    peripheral_enterprises = sum(
        row["total_enterprises_dst_2024"]
        for row in mun_rows
        if row["location_tier"] == "peripheral"
    )
    urban_lq = compute_lq(urban_ai, total_ai, urban_enterprises, dst_total)
    peripheral_lq = compute_lq(
        peripheral_ai, total_ai, peripheral_enterprises, dst_total
    )

    spatial_dir = out_dir / "spatial_tfidf"
    municipalities_path = spatial_dir / "tfidf_statbank_lq_municipalities.csv"
    summary_path = spatial_dir / "tfidf_spatial_summary.json"
    atomic_write_csv(municipalities_path, mun_rows)
    outputs_sha = {municipalities_path.as_posix(): sha256_file(municipalities_path)}

    summary: dict[str, Any] = {
        "created_at_utc": utc_now_iso(),
        "run_id": cfg["run_id"],
        "spatial_layer": "tfidf_v3_baseline" if is_v3 else "tfidf_baseline",
        "classification": classification_name,
        "classification_version": cls_info["classification_version"],
        "statbank_table": f"GF12 ({cfg['spatial']['gf12_year']}, TOT Industry total)",
        "statbank_total_enterprises_dk": dst_total,
        "ai_firms_tfidf_ge1_mapped": total_ai,
        "ai_firms_tfidf_logreg_v3_ge1_mapped": total_lr_ai,
        "companies_mapped": sum(len(sub) for sub in by_kom.values()),
        "unmapped_companies": unmapped,
        "urban_lq": round(urban_lq, 3) if urban_lq is not None else None,
        "peripheral_lq": round(peripheral_lq, 3) if peripheral_lq is not None else None,
    }
    if sens_cls_info is not None:
        dst_rows, dst_meta = compute_dst_typology_summary(
            mun_rows,
            sens_cls_info,
            count_col="ai_firms_tfidf_ge1",
            total_ai=total_ai,
            dst_total=dst_total,
        )
        dst_out = spatial_dir / "tfidf_dst_kommune_groups.csv"
        atomic_write_csv(dst_out, dst_rows)
        outputs_sha[dst_out.as_posix()] = sha256_file(dst_out)
        summary["dst_typology_sensitivity"] = dst_meta

    atomic_write_json(summary_path, summary)
    outputs_sha[summary_path.as_posix()] = sha256_file(summary_path)
    write_stage_status(
        out_dir / "stage_status.json",
        "spatial_tfidf",
        "completed",
        inputs_sha256=inputs_sha,
        outputs_sha256=outputs_sha,
        details={
            "classification": classification_name,
            "ai_firms": total_ai,
            "urban_lq": summary["urban_lq"],
            "peripheral_lq": summary["peripheral_lq"],
        },
    )
    logger.info(
        "spatial_tfidf (%s) OK: %d AI firms | Urban LQ=%s | Peripheral LQ=%s -> %s",
        classification_name,
        total_ai,
        summary["urban_lq"],
        summary["peripheral_lq"],
        spatial_dir,
    )
    return summary


def _stage_audit_bge(
    cfg: dict[str, Any], out_dir: Path, bge_csv: Path, bge_rows: list[dict[str, Any]], logger
) -> None:
    rng = random.Random(int(cfg.get("random_seed", 42)))
    audit_dir = out_dir / "audit"
    audit_dir.mkdir(parents=True, exist_ok=True)
    n_pos = int(cfg.get("audit", {}).get("bge_flagged_sample_size", 40))
    n_neg = int(cfg.get("audit", {}).get("bge_negative_sample_size", 40))

    sorted_rows = sorted(bge_rows, key=lambda r: str(r["company_id"]))
    flagged = [r for r in sorted_rows if r["bge_ai_ge1"] == 1]
    neg = [r for r in sorted_rows if r["bge_ai_ge1"] == 0]
    pos_sample = rng.sample(flagged, min(n_pos, len(flagged)))
    neg_sample = rng.sample(neg, min(n_neg, len(neg)))

    def fmt(items: list[dict[str, Any]], bucket: str) -> list[dict[str, Any]]:
        return [
            {
                "audit_bucket": bucket,
                "company_id": r["company_id"],
                "company_name": r["company_name"],
                "kommune_code": r["kommune_code"],
                "kommune_name": r["kommune_name"],
                "location_tier_v1": r["location_tier_v1"],
                "derived_domain": r["derived_domain"],
                "bge_max_p": r["bge_max_p"],
                "bge_flagged_paras": r["bge_flagged_paras"],
                "bge_ai_ge1": r["bge_ai_ge1"],
                "manual_label": "",
                "manual_note": "",
            }
            for r in items
        ]

    pos_out = audit_dir / "bge_flagged_sample.csv"
    neg_out = audit_dir / "bge_negative_sample.csv"
    atomic_write_csv(pos_out, fmt(pos_sample, "bge_flagged"))
    atomic_write_csv(neg_out, fmt(neg_sample, "bge_negative"))

    write_stage_status(
        out_dir / "stage_status.json",
        "audit_bge",
        "completed",
        inputs_sha256={bge_csv.as_posix(): sha256_file(bge_csv)},
        outputs_sha256={
            pos_out.as_posix(): sha256_file(pos_out),
            neg_out.as_posix(): sha256_file(neg_out),
        },
        details={"bge_flagged_sample": len(pos_sample), "bge_negative_sample": len(neg_sample)},
    )
    logger.info("audit_bge OK: %d flagged / %d negative sampled -> %s", len(pos_sample), len(neg_sample), audit_dir)


def _normalize_existing_output_row(row: dict[str, str]) -> dict[str, Any]:
    out: dict[str, Any] = dict(row)
    out["bge_ai_ge1"] = int(float(row.get("bge_ai_ge1") or 0))
    out["bge_flagged_paras"] = int(float(row.get("bge_flagged_paras") or 0))
    out["bge_max_p"] = float(row.get("bge_max_p") or 0)
    return out


def _paragraph_count(cfg: dict[str, Any]) -> int:
    path = Path(cfg["inputs"]["corpus_summary_json"])
    if not path.exists():
        return 0
    summary = json.loads(path.read_text(encoding="utf-8"))
    return int(summary.get("paragraph_pool_total", 0))


def main() -> None:
    parser = argparse.ArgumentParser(description="Pipeline 1: Main local baseline runner.")
    parser.add_argument("--config", required=True, type=Path, help="YAML config path")
    parser.add_argument("--from", dest="from_stage", help="Start at stage: preflight, bge_score, spatial_tfidf, spatial_bge, audit_bge")
    parser.add_argument("--only", action="append", help="Execute only named stage(s); repeat or use commas")
    parser.add_argument("--skip", action="append", help="Skip named stage(s); repeat or use commas")
    args = parser.parse_args()

    cfg = load_yaml(args.config)
    out_dir = Path(cfg["output_root"])
    out_dir.mkdir(parents=True, exist_ok=True)
    logger = setup_run_logger(out_dir / "run.log", name=f"run_main.{cfg['run_id']}")
    stages = select_stages(
        ["preflight", "bge_score", "spatial_tfidf", "spatial_bge", "audit_bge"],
        from_stage=args.from_stage,
        only=args.only,
        skip=args.skip,
    )
    logger.info("Starting Pipeline 1 (run_id=%s, mode=%s, stages=%s)", cfg["run_id"], cfg["mode"], stages)

    try:
        pre = _stage_preflight(cfg, out_dir, logger)
        bge_csv = out_dir / "predictions" / "bge_firms.csv"
        if "bge_score" in stages:
            bge_csv, bge_rows = _stage_bind_bge_predictions(
                cfg, out_dir, pre["cls_info"], pre["sens_cls_info"], logger
            )
        else:
            bge_rows = [_normalize_existing_output_row(row) for row in _read_csv(bge_csv)] if bge_csv.exists() else []

        spatial_summary = None
        tfidf_spatial_summary = None
        has_tfidf = bool(
            cfg["inputs"].get("tfidf_company_csv")
            or (cfg["model"].get("tfidf_rf_v3_artifact") and cfg["model"].get("tfidf_logreg_v3_artifact"))
        )
        if "spatial_tfidf" in stages and has_tfidf:
            tfidf_spatial_summary = _stage_spatial_tfidf(
                cfg,
                out_dir,
                pre["cls_info"],
                pre["sens_cls_info"],
                pre["dst_muns"],
                pre["dst_total"],
                logger,
            )
        if "spatial_bge" in stages:
            if not bge_rows:
                raise FileNotFoundError(f"Missing prerequisite BGE output: {bge_csv}")
            spatial_summary = _stage_spatial_bge(
                cfg,
                out_dir,
                bge_csv,
                bge_rows,
                pre["cls_info"],
                pre["sens_cls_info"],
                pre["dst_muns"],
                pre["dst_total"],
                logger,
            )
        if "audit_bge" in stages:
            if not bge_rows:
                raise FileNotFoundError(f"Missing prerequisite BGE output: {bge_csv}")
            _stage_audit_bge(cfg, out_dir, bge_csv, bge_rows, logger)

        metadata_path = out_dir / "metadata.json"
        metadata = json.loads(metadata_path.read_text(encoding="utf-8")) if metadata_path.exists() else {}
        metadata.update({
            "created_at_utc": utc_now_iso(),
            "run_id": cfg["run_id"],
            "mode": cfg["mode"],
            "config_path": args.config.as_posix(),
            "config_sha256": sha256_file(args.config),
            "git": git_commit_info("."),
            "model": {
                **cfg["model"],
                "artifact_sha256": sha256_file(cfg["model"]["artifact"]),
            },
            "random_seed": cfg.get("random_seed", 42),
            "spatial_classification_version": pre["cls_info"]["classification_version"],
            "spatial_classification_sha256": pre["cls_info"]["sha256"],
            "spatial_sensitivity_classification_version": (
                pre["sens_cls_info"]["classification_version"] if pre["sens_cls_info"] else None
            ),
            "input_hashes": pre["input_hashes"],
            "external_spatial_references": {
                "gf12": {
                    "path": cfg["spatial"]["gf12_csv"],
                    "year": cfg["spatial"]["gf12_year"],
                    "sha256": sha256_file(cfg["spatial"]["gf12_csv"]),
                },
                "geonames": {
                    "path": cfg["spatial"]["geonames_zip"],
                    "sha256": sha256_file(cfg["spatial"]["geonames_zip"]),
                },
                "geojson": {
                    "path": cfg["spatial"]["geojson_path"],
                    "sha256": sha256_file(cfg["spatial"]["geojson_path"]),
                },
            },
            "classification_thresholds": {
                "bge_threshold": cfg["model"]["bge_threshold"],
                "tfidf_rf_v3_threshold": cfg["model"].get("tfidf_rf_v3_threshold"),
                "tfidf_logreg_v3_threshold": cfg["model"].get("tfidf_logreg_v3_threshold"),
            },
            "companies_processed": len(bge_rows),
            "paragraphs_processed": _paragraph_count(cfg),
            "skipped_records": len(pre["seed_report"]["invalid_or_non_dk_postal"]),
            "errors": [],
        })
        if spatial_summary is not None:
            metadata["spatial_bge_summary"] = spatial_summary
        if tfidf_spatial_summary is not None:
            metadata["spatial_tfidf_summary"] = tfidf_spatial_summary
        atomic_write_json(metadata_path, metadata)
        logger.info("Pipeline 1 completed cleanly -> %s", out_dir)
    except Exception as exc:
        logger.exception("Pipeline 1 FAILED: %s", exc)
        metadata_path = out_dir / "metadata.json"
        metadata = (
            json.loads(metadata_path.read_text(encoding="utf-8"))
            if metadata_path.exists()
            else {
                "run_id": cfg["run_id"],
                "config_path": args.config.as_posix(),
            }
        )
        metadata.setdefault("errors", []).append(
            {"timestamp_utc": utc_now_iso(), "stage": "pipeline_1", "error": str(exc)}
        )
        atomic_write_json(metadata_path, metadata)
        write_stage_status(
            out_dir / "stage_status.json",
            "pipeline_error",
            "failed",
            details={"error": str(exc)},
        )
        raise


if __name__ == "__main__":
    main()
