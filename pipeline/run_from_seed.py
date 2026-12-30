"""End-to-end ``from_seed`` wrapper that REUSES the exact existing methodology:

  1. Crawler       : ``python -m ai_web_crawler`` (Scrapy + Playwright fallback)
  2. NLP Corpus    : ``ai_web_crawler.process_run2.process_run2`` (exact Run 2 preprocessing)
  3. TF-IDF v3     : FIXED ``tfidf__rf_v3.joblib`` & ``tfidf__logreg_v3.joblib`` (keyword-gated)
  4. BGE-M3 Score  : ``BAAI/bge-m3`` (resumable chunked fp16 persistence) + FIXED ``bge_m3__logreg_v3.joblib``
  5. Main Baseline : ``pipeline.run_main`` (spatial_tfidf + spatial_bge + reproducible audit CSVs)

Strictly records and optionally enforces the SHA-256 checksum of the fixed
trained classifier artifact (``model.expected_sha256`` in YAML) so Run 3 uses
the exact same model as Run 2.

Usage:
    python -m pipeline.run_from_seed --config configs/run3.yaml --dry-run
    python -m pipeline.run_from_seed --config configs/run3.yaml
    python -m pipeline.run_from_seed --config configs/run3.yaml --skip-crawl
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

from ai_modeling.score_run2_tfidf import score_corpus_tfidf_v3, score_run2_tfidf
from ai_web_crawler.process_run2 import process_run2
from pipeline.common import (
    atomic_write_csv,
    atomic_write_json,
    atomic_write_jsonl,
    git_commit_info,
    load_yaml,
    select_stages,
    setup_run_logger,
    sha256_file,
    utc_now_iso,
    validate_seed_csv,
    write_stage_status,
)


def _encode_pool_chunked_fp16(
    *,
    texts: list[str],
    paragraph_ids: list[str],
    embedding_model_name: str,
    bge_dir: Path,
    batch_size: int,
    chunk_size: int,
    logger,
):
    """Encode paragraphs in resumable numpy chunks and persist float16 pool matrix + IDs."""
    import numpy as np
    from sentence_transformers import SentenceTransformer

    chunks_dir = bge_dir / "_chunks"
    chunks_dir.mkdir(parents=True, exist_ok=True)
    fp16_out = bge_dir / "X_pool_bge_m3_fp16.npy"
    ids_out = bge_dir / "pool_paragraph_ids.json"

    n_total = len(texts)
    if fp16_out.exists() and ids_out.exists():
        cached_ids = json.loads(ids_out.read_text(encoding="utf-8"))
        if cached_ids == paragraph_ids:
            arr = np.load(fp16_out)
            if arr.shape[0] == n_total:
                logger.info("Reusing complete cached BGE-M3 embedding matrix: %s (%s)", fp16_out, arr.shape)
                return arr.astype(np.float32)

    encoder = None
    chunk_arrays = []
    for start in range(0, n_total, chunk_size):
        end = min(start + chunk_size, n_total)
        cpath = chunks_dir / f"run_pool_{start:06d}_{end:06d}.npy"
        if cpath.exists():
            part = np.load(cpath)
            if part.shape[0] == (end - start):
                chunk_arrays.append(part)
                continue
        if encoder is None:
            logger.info("Loading %s (max_seq_length=512, normalized)...", embedding_model_name)
            encoder = SentenceTransformer(embedding_model_name)
            encoder.max_seq_length = 512
        logger.info("Encoding BGE-M3 chunk [%d:%d] / %d...", start, end, n_total)
        part = encoder.encode(
            texts[start:end],
            batch_size=batch_size,
            normalize_embeddings=True,
            show_progress_bar=False,
            convert_to_numpy=True,
        ).astype(np.float32)
        tmp_path = cpath.with_suffix(".tmp.npy")
        np.save(tmp_path, part)
        tmp_path.replace(cpath)
        chunk_arrays.append(part)

    X_fp32 = np.vstack(chunk_arrays) if chunk_arrays else np.zeros((0, 1024), dtype=np.float32)
    tmp_fp16 = fp16_out.with_suffix(".tmp.npy")
    np.save(tmp_fp16, X_fp32.astype(np.float16))
    tmp_fp16.replace(fp16_out)
    atomic_write_json(ids_out, paragraph_ids)
    logger.info("Persisted BGE-M3 embeddings (%s, float16) -> %s", X_fp32.shape, fp16_out)
    return X_fp32


def _score_with_fixed_bge_model(
    *,
    pool_jsonl: Path,
    model_artifact: Path,
    embedding_model_name: str,
    bge_threshold: float,
    paragraph_predictions_path: Path,
    firms_path: Path,
    summary_path: Path,
    batch_size: int,
    chunk_size: int,
    logger,
) -> tuple[Path, Path]:
    """Encode paragraphs with resumable BGE-M3 chunks and score with the FIXED trained joblib artifact."""
    import joblib

    paragraph_predictions_path.parent.mkdir(parents=True, exist_ok=True)
    with pool_jsonl.open("r", encoding="utf-8") as fh:
        pool_rows = [json.loads(line) for line in fh if line.strip()]
    texts = [r["text"] for r in pool_rows]
    pids = [str(r["paragraph_id"]) for r in pool_rows]

    X = _encode_pool_chunked_fp16(
        texts=texts,
        paragraph_ids=pids,
        embedding_model_name=embedding_model_name,
        bge_dir=paragraph_predictions_path.parent,
        batch_size=batch_size,
        chunk_size=chunk_size,
        logger=logger,
    )

    clf = joblib.load(model_artifact)
    probs = clf.predict_proba(X)[:, 1]

    para_out = paragraph_predictions_path
    by_firm_max: dict[str, float] = defaultdict(float)
    by_firm_cnt: dict[str, int] = defaultdict(int)
    by_firm_gated_cnt: dict[str, int] = defaultdict(int)
    by_firm_meta: dict[str, dict[str, Any]] = {}
    paragraph_rows: list[dict[str, Any]] = []
    for r, p in zip(pool_rows, probs):
        pf = float(p)
        cid = str(r["company_id"])
        has_kw = bool(r.get("has_ai_keyword", False))
        if pf > by_firm_max[cid]:
            by_firm_max[cid] = pf
        if pf >= bge_threshold:
            by_firm_cnt[cid] += 1
            if has_kw:
                by_firm_gated_cnt[cid] += 1
        by_firm_meta.setdefault(cid, r)
        paragraph_rows.append(
            {
                "paragraph_id": r["paragraph_id"],
                "company_id": cid,
                "language": r.get("language", ""),
                "has_ai_keyword": has_kw,
                "p_bge_logreg_cal": round(pf, 6),
                "p_bge_logreg_gated": round(pf if has_kw else 0.0, 6),
            }
        )
    atomic_write_jsonl(para_out, paragraph_rows)

    firm_rows: list[dict[str, Any]] = []
    for cid in sorted(by_firm_meta.keys()):
        meta = by_firm_meta[cid]
        cnt = by_firm_cnt[cid]
        gated_cnt = by_firm_gated_cnt[cid]
        firm_rows.append(
            {
                "company_id": cid,
                "company_name": meta.get("company_name", ""),
                "hovedbranche": meta.get("hovedbranche", ""),
                "postnr": meta.get("postnr", ""),
                "by": meta.get("by", ""),
                "derived_domain": meta.get("derived_domain", ""),
                "in_run1_ai_web": int(bool(meta.get("in_run1_ai_web", False))),
                "bge_max_p": round(by_firm_max[cid], 6),
                "bge_flagged_paras": cnt,
                "bge_ai_ge1": int(cnt >= 1),
                "bge_gated_flagged_paras": gated_cnt,
                "bge_gated_ai_ge1": int(gated_cnt >= 1),
            }
        )
    firms_out = firms_path
    atomic_write_csv(firms_out, firm_rows)

    summary = {
        "created_at_utc": utc_now_iso(),
        "embedding_model": embedding_model_name,
        "classifier_artifact": model_artifact.as_posix(),
        "classifier_sha256": sha256_file(model_artifact),
        "retrained": False,
        "bge_threshold": bge_threshold,
        "paragraphs_scored": len(pool_rows),
        "companies_scored": len(firm_rows),
        "bge_flagged_companies_ge1": sum(r["bge_ai_ge1"] for r in firm_rows),
        "embeddings_fp16_path": (paragraph_predictions_path.parent / "X_pool_bge_m3_fp16.npy").as_posix(),
    }
    atomic_write_json(summary_path, summary)
    return para_out, firms_out


def main() -> None:
    parser = argparse.ArgumentParser(description="End-to-end from_seed wrapper reusing existing Run 2 methodology.")
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--skip-crawl", action="store_true", help="Reuse existing crawl directory")
    parser.add_argument("--skip-nlp", action="store_true", help="Reuse existing corpus_dir")
    parser.add_argument("--skip-embed", action="store_true", help="Reuse existing BGE predictions")
    parser.add_argument("--from", dest="from_stage", help="Start at stage: crawl, nlp, tfidf_score, bge_score, main")
    parser.add_argument("--only", action="append", help="Execute only named stage(s); repeat or use commas")
    parser.add_argument("--skip", action="append", help="Skip named stage(s); repeat or use commas")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--chunk-size", type=int, default=4000)
    parser.add_argument("--dry-run", action="store_true", help="Verify config & fixed model SHA-256 and exit")
    args = parser.parse_args()

    cfg = load_yaml(args.config)
    if cfg["model"].get("retrain", False):
        raise SystemExit("Refusing to run: model.retrain must be false to keep fixed Run 2 methodology.")

    run_id = cfg["run_id"]
    out_dir = Path(cfg["output_root"])
    out_dir.mkdir(parents=True, exist_ok=True)
    logger = setup_run_logger(out_dir / "run.log", name=f"run_from_seed.{run_id}")

    model_path = Path(cfg["model"]["artifact"])
    if not model_path.exists():
        raise FileNotFoundError(f"Missing fixed classifier artifact: {model_path}")
    actual_sha = sha256_file(model_path)
    expected_sha = cfg["model"].get("expected_sha256")
    if expected_sha and actual_sha != expected_sha:
        raise RuntimeError(
            f"Classifier SHA-256 mismatch for {model_path}: expected {expected_sha}, got {actual_sha}"
        )
    logger.info("Fixed model verified: %s (sha256=%s)", model_path, actual_sha[:16])

    seed_csv = Path(cfg["inputs"]["seed_csv"])
    if not seed_csv.exists():
        raise FileNotFoundError(f"Missing seed CSV: {seed_csv}")
    seed_report = validate_seed_csv(seed_csv)
    if seed_report["duplicate_domains"]:
        logger.warning(
            "Seed contains %d duplicate domains (crawler will consolidate variants): %s",
            len(seed_report["duplicate_domains"]),
            seed_report["duplicate_domains"][:10],
        )
    if seed_report["invalid_or_non_dk_postal"]:
        logger.warning(
            "Seed contains missing/non-DK postal codes: %s",
            seed_report["invalid_or_non_dk_postal"][:10],
        )
    if seed_report["missing_postal"] or seed_report["missing_websites"]:
        logger.warning(
            "Seed missing values: postal=%d website=%d",
            len(seed_report["missing_postal"]),
            len(seed_report["missing_websites"]),
        )
    logger.info("Seed CSV OK: %s (%d rows, delimiter=%r)", seed_csv, seed_report["rows"], seed_report["delimiter"])

    skip_values = list(args.skip or [])
    if args.skip_crawl:
        skip_values.append("crawl")
    if args.skip_nlp:
        skip_values.append("nlp")
    if args.skip_embed:
        skip_values.append("bge_score")
    stages = select_stages(
        ["crawl", "nlp", "tfidf_score", "bge_score", "main"],
        from_stage=args.from_stage,
        only=args.only,
        skip=skip_values,
    )
    logger.info("Selected stages: %s", ", ".join(stages) or "none")
    metadata = {
        "created_at_utc": utc_now_iso(),
        "run_id": run_id,
        "mode": "from_seed",
        "config_path": args.config.as_posix(),
        "config_sha256": sha256_file(args.config),
        "git": git_commit_info("."),
        "model": cfg["model"],
        "model_artifact_sha256": actual_sha,
        "random_seed": cfg.get("random_seed", 42),
        "seed": {
            "path": seed_csv.as_posix(),
            "sha256": sha256_file(seed_csv),
            **seed_report,
        },
        "selected_stages": stages,
        "companies_processed": 0,
        "paragraphs_processed": 0,
        "errors": [],
        "skipped_records": len(seed_report["missing_postal"]) + len(seed_report["invalid_or_non_dk_postal"]),
    }
    atomic_write_json(out_dir / "metadata.json", metadata)

    if args.dry_run:
        logger.info("Dry-run complete; no selected stage was executed.")
        return

    def mark_running(stage: str) -> None:
        metadata["current_stage"] = stage
        atomic_write_json(out_dir / "metadata.json", metadata)
        write_stage_status(
            out_dir / "stage_status.json",
            stage,
            "running",
            details={"started_from": "pipeline.run_from_seed"},
        )

    crawl_parent = Path(cfg["inputs"].get("crawl_parent", out_dir / "crawl"))
    crawl_dir = Path(cfg["inputs"].get("crawl_dir", crawl_parent / run_id))
    corpus_dir = Path(cfg["inputs"]["corpus_summary_json"]).parent
    pool_path = Path(cfg["inputs"]["paragraph_pool_jsonl"])
    predictions_path = Path(cfg["inputs"]["paragraph_predictions_jsonl"])
    firms_path = Path(cfg["inputs"]["stage1_company_csv"])
    bge_summary_path = Path(cfg["inputs"]["stage1_bge_summary_json"])
    tfidf_path = Path(cfg["inputs"]["tfidf_company_csv"])

    if "crawl" in stages:
        mark_running("crawl")
        cmd = [
            sys.executable, "-m", "ai_web_crawler",
            "--input", str(seed_csv),
            "--output", str(crawl_parent),
            "--run-id", run_id,
        ]
        logger.info("Running existing crawler: %s", " ".join(cmd))
        subprocess.run(cmd, check=True)
        write_stage_status(
            out_dir / "stage_status.json",
            "crawl",
            "completed",
            inputs_sha256={seed_csv.as_posix(): sha256_file(seed_csv)},
            details={"crawl_dir": crawl_dir.as_posix()},
        )

    if "nlp" in stages:
        mark_running("nlp")
        logger.info("Running existing NLP processor (process_run2) -> %s", corpus_dir)
        corpus_summary = process_run2(
            batch_dirs=[crawl_dir],
            seed_csv=seed_csv,
            output_dir=corpus_dir,
            summary_filename=Path(cfg["inputs"]["corpus_summary_json"]).name,
        )
        metadata["companies_processed"] = int(corpus_summary["corpus_eligible_companies"])
        metadata["paragraphs_processed"] = int(corpus_summary["paragraph_pool_total"])
        write_stage_status(
            out_dir / "stage_status.json",
            "nlp",
            "completed",
            inputs_sha256={seed_csv.as_posix(): sha256_file(seed_csv)},
            outputs_sha256={
                p.as_posix(): sha256_file(p)
                for p in [Path(cfg["inputs"]["corpus_summary_json"]), pool_path]
            },
            details={"corpus_dir": corpus_dir.as_posix()},
        )
        atomic_write_json(out_dir / "metadata.json", metadata)

    if "tfidf_score" in stages:
        mark_running("tfidf_score")
        mcfg = cfg["model"]
        if mcfg.get("tfidf_rf_v3_artifact") and mcfg.get("tfidf_logreg_v3_artifact"):
            rf_v3 = Path(mcfg["tfidf_rf_v3_artifact"])
            lr_v3 = Path(mcfg["tfidf_logreg_v3_artifact"])
            score_corpus_tfidf_v3(
                pool_jsonl=pool_path,
                rf_v3_artifact=rf_v3,
                logreg_v3_artifact=lr_v3,
                rf_threshold=float(mcfg.get("tfidf_rf_v3_threshold", 0.176246)),
                logreg_threshold=float(mcfg.get("tfidf_logreg_v3_threshold", 0.210198)),
                output_dir=tfidf_path.parent,
                company_corpus_json=corpus_dir / "company_corpus.json",
            )
            write_stage_status(
                out_dir / "stage_status.json",
                "tfidf_score",
                "completed",
                inputs_sha256={
                    rf_v3.as_posix(): sha256_file(rf_v3),
                    lr_v3.as_posix(): sha256_file(lr_v3),
                    pool_path.as_posix(): sha256_file(pool_path),
                },
                outputs_sha256={tfidf_path.as_posix(): sha256_file(tfidf_path)},
            )
        else:
            score_run2_tfidf(
                corpus_dir=corpus_dir,
                tfidf_vectorizer_path=Path(mcfg["tfidf_vectorizer"]),
                logreg_model_path=Path(mcfg["tfidf_logreg_artifact"]),
                rf_model_path=Path(mcfg["tfidf_rf_artifact"]),
                output_dir=tfidf_path.parent,
            )
            write_stage_status(
                out_dir / "stage_status.json",
                "tfidf_score",
                "completed",
                inputs_sha256={
                    Path(mcfg["tfidf_vectorizer"]).as_posix(): sha256_file(mcfg["tfidf_vectorizer"]),
                    Path(mcfg["tfidf_logreg_artifact"]).as_posix(): sha256_file(mcfg["tfidf_logreg_artifact"]),
                    pool_path.as_posix(): sha256_file(pool_path),
                },
                outputs_sha256={tfidf_path.as_posix(): sha256_file(tfidf_path)},
            )

    if "bge_score" in stages:
        mark_running("bge_score")
        _score_with_fixed_bge_model(
            pool_jsonl=pool_path,
            model_artifact=model_path,
            embedding_model_name=str(cfg["model"].get("embedding_model", "BAAI/bge-m3")),
            bge_threshold=float(cfg["model"]["bge_threshold"]),
            paragraph_predictions_path=predictions_path,
            firms_path=firms_path,
            summary_path=bge_summary_path,
            batch_size=args.batch_size,
            chunk_size=args.chunk_size,
            logger=logger,
        )
        write_stage_status(
            out_dir / "stage_status.json",
            "bge_score",
            "completed",
            inputs_sha256={
                pool_path.as_posix(): sha256_file(pool_path),
                model_path.as_posix(): actual_sha,
            },
            outputs_sha256={
                path.as_posix(): sha256_file(path)
                for path in [predictions_path, firms_path, bge_summary_path]
            },
        )

    if "main" in stages:
        mark_running("main")
        logger.info("Delegating spatial_bge + audit_bge to pipeline.run_main...")
        subprocess.run(
            [sys.executable, "-m", "pipeline.run_main", "--config", str(args.config)],
            check=True,
        )
        write_stage_status(
            out_dir / "stage_status.json",
            "main",
            "completed",
            details={"delegated_to": "pipeline.run_main"},
        )
    metadata_path = out_dir / "metadata.json"
    if metadata_path.exists():
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    metadata["current_stage"] = None
    metadata["completed_at_utc"] = utc_now_iso()
    atomic_write_json(metadata_path, metadata)


def _main_with_error_metadata() -> None:
    try:
        main()
    except Exception as exc:
        config_path = None
        for index, value in enumerate(sys.argv):
            if value == "--config" and index + 1 < len(sys.argv):
                config_path = Path(sys.argv[index + 1])
                break
        if config_path is not None and config_path.exists():
            cfg = load_yaml(config_path)
            metadata_path = Path(cfg["output_root"]) / "metadata.json"
            metadata = (
                json.loads(metadata_path.read_text(encoding="utf-8"))
                if metadata_path.exists()
                else {"run_id": cfg.get("run_id"), "config_path": config_path.as_posix()}
            )
            metadata.setdefault("errors", []).append(
                {"timestamp_utc": utc_now_iso(), "stage": "from_seed", "error": str(exc)}
            )
            atomic_write_json(metadata_path, metadata)
            write_stage_status(
                Path(cfg["output_root"]) / "stage_status.json",
                metadata.get("current_stage") or "from_seed",
                "failed",
                details={"error": str(exc)},
            )
        raise


if __name__ == "__main__":
    _main_with_error_metadata()
