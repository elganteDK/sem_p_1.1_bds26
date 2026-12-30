from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import shutil
import stat
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

from ai_web_crawler.preprocess_text import MIN_PAGE_CLEAN_CHARS


DATASET_VERSION = "pilot-03-frozen-v1"
MIN_COMPANY_CLEAN_CHARS = 300
OFFERING_PAGE_TYPES = ("home", "solution", "service")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _set_read_only(path: Path) -> None:
    os.chmod(path, stat.S_IREAD | stat.S_IRGRP | stat.S_IROTH)


def _set_writable(path: Path) -> None:
    os.chmod(path, stat.S_IWRITE | stat.S_IREAD)


def _unlock_directory_files(directory: Path) -> None:
    if not directory.exists():
        return
    for item in directory.iterdir():
        if item.is_file():
            _set_writable(item)


def verify_frozen_pilot03(
    frozen_dir: str | Path = "data/processed/pilot-03-frozen-v1",
    require_read_only: bool = True,
) -> dict:
    frozen_path = Path(frozen_dir)
    manifest_path = frozen_path / "freeze_manifest_v1.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"Missing freeze manifest: {manifest_path}")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    expected_hashes: dict[str, str] = manifest.get("file_sha256", {})
    if not expected_hashes:
        raise ValueError(f"Freeze manifest has no file_sha256 entries: {manifest_path}")

    mismatches: list[str] = []
    writable_files: list[str] = []
    verified_files: dict[str, str] = {}

    for filename, expected_sha in expected_hashes.items():
        file_path = frozen_path / filename
        if not file_path.exists():
            mismatches.append(f"{filename}: missing")
            continue
        actual_sha = sha256_file(file_path)
        verified_files[filename] = actual_sha
        if actual_sha != expected_sha:
            mismatches.append(
                f"{filename}: sha256 mismatch (expected {expected_sha}, got {actual_sha})"
            )
        if require_read_only and os.access(file_path, os.W_OK):
            writable_files.append(filename)

    if require_read_only and os.access(manifest_path, os.W_OK):
        writable_files.append(manifest_path.name)

    if mismatches:
        raise RuntimeError(
            "Frozen corpus integrity check failed:\n  - " + "\n  - ".join(mismatches)
        )
    if require_read_only and writable_files:
        raise RuntimeError(
            "Frozen corpus lock check failed (files are writable): "
            + ", ".join(writable_files)
        )

    return {
        "verified": True,
        "dataset_version": manifest.get("dataset_version"),
        "frozen_dir": str(frozen_path),
        "files_checked": len(verified_files),
        "read_only_enforced": require_read_only,
        "counts": manifest.get("counts", {}),
    }


def freeze_pilot03(
    pilot03_processed_dir: str | Path = "data/processed/pilot-03",
    pilot02_sample_json: str | Path = "data/processed/pilot-02/manual_review_sample.json",
    output_dir: str | Path = "data/processed/pilot-03-frozen-v1",
    lock_read_only: bool = True,
    overwrite: bool = False,
) -> dict:
    src_dir = Path(pilot03_processed_dir)
    sample_json_path = Path(pilot02_sample_json)
    out_dir = Path(output_dir)

    manifest_out = out_dir / "freeze_manifest_v1.json"
    if manifest_out.exists() and not overwrite:
        raise FileExistsError(
            f"{out_dir} is already frozen ({manifest_out} exists). "
            "Pass overwrite=True (or --overwrite) only if deliberately creating a replacement."
        )

    src_summary_path = src_dir / "pilot02_vs_pilot03_full_summary.json"
    src_company_path = src_dir / "company_audit.json"
    src_pages_path = src_dir / "page_corpus_clean.jsonl"
    src_quarantine_path = src_dir / "quarantined_pages.jsonl"

    for required in (src_company_path, src_pages_path, src_quarantine_path, sample_json_path):
        if not required.exists():
            raise FileNotFoundError(f"Required input file missing: {required}")

    src_summary = (
        json.loads(src_summary_path.read_text(encoding="utf-8"))
        if src_summary_path.exists()
        else {}
    )
    expected_src_hashes = src_summary.get("file_sha256", {})
    for fname, expected_hash in expected_src_hashes.items():
        actual_hash = sha256_file(src_dir / fname)
        if actual_hash != expected_hash:
            raise RuntimeError(
                f"Source file {src_dir / fname} failed pre-freeze SHA-256 verification: "
                f"expected {expected_hash}, got {actual_hash}"
            )

    if overwrite and out_dir.exists():
        _unlock_directory_files(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    company_audit: list[dict] = json.loads(src_company_path.read_text(encoding="utf-8"))
    sample30: list[dict] = json.loads(sample_json_path.read_text(encoding="utf-8"))

    # Map Phase-1 excluded holding company 41465751 -> operating company 41211792 (Teton.ai ApS)
    mapped_sample_entries: list[tuple[str, str, str]] = []
    for item in sample30:
        orig_cid = str(item["company_id"])
        active_cid = "41211792" if orig_cid == "41465751" else orig_cid
        mapped_sample_entries.append((orig_cid, active_cid, str(item.get("company_name") or "")))

    audit30_active_set = {active_cid for _, active_cid, _ in mapped_sample_entries}

    pages: list[dict] = []
    pages_by_company: dict[str, list[dict]] = defaultdict(list)
    page_type_counts: Counter[str] = Counter()
    language_counts: Counter[str] = Counter()
    offering_companies: set[str] = set()
    offering_pages_count = 0

    with src_pages_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            page = json.loads(line)
            cid = str(page["company_id"])
            pages.append(page)
            pages_by_company[cid].append(page)
            ptype = str(page.get("page_type") or "other")
            lang = str(page.get("language") or "unknown")
            page_type_counts[ptype] += 1
            language_counts[lang] += 1
            if ptype in OFFERING_PAGE_TYPES:
                offering_pages_count += 1
                offering_companies.add(cid)

    quarantined_pages: list[dict] = []
    quarantine_reason_counts: Counter[str] = Counter()
    with src_quarantine_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            qpage = json.loads(line)
            quarantined_pages.append(qpage)
            reason = str(qpage.get("_quarantine_reason") or "unknown")
            quarantine_reason_counts[reason] += 1

    frozen_companies: list[dict] = []
    status_counts: Counter[str] = Counter()
    failure_counts: Counter[str] = Counter()

    for comp in company_audit:
        cid = str(comp["company_id"])
        record = dict(comp)
        budget_exhausted = bool(
            record.get("corpus_eligible")
            and (
                record.get("max_pages_reached")
                or int(record.get("pages_stored") or 0) >= 30
            )
        )
        record["budget_exhausted"] = budget_exhausted
        record["in_manual_review_30"] = cid in audit30_active_set
        status_counts[str(record.get("crawl_status") or "failed")] += 1
        if not record.get("corpus_eligible"):
            failure_counts[str(record.get("failure_reason") or "unknown_failure")] += 1
        frozen_companies.append(record)

    frozen_by_id = {str(c["company_id"]): c for c in frozen_companies}

    # Build 30-company audit status & page exports matching pilot-02-frozen-v1 schema
    review30_status: list[dict] = []
    review30_pages_jsonl: list[dict] = []

    for orig_cid, active_cid, orig_name in mapped_sample_entries:
        if active_cid not in frozen_by_id:
            review30_status.append(
                {
                    "company_id": active_cid,
                    "original_sample_company_id": orig_cid,
                    "cvr_name": orig_name,
                    "pilot03_frozen_status": "excluded_phase1",
                    "corpus_eligible": False,
                    "exported_pages": 0,
                    "note": "Excluded in Phase 1 due to invalid/unrecoverable non-company domain mapping",
                }
            )
            continue

        f_comp = frozen_by_id[active_cid]
        c_pages = pages_by_company.get(active_cid, [])
        status_entry = {
            "company_id": active_cid,
            "original_sample_company_id": orig_cid,
            "cvr_name": f_comp["company_name"],
            "pilot03_frozen_status": f_comp["crawl_status"],
            "failure_reason": f_comp.get("failure_reason"),
            "corpus_eligible": bool(f_comp["corpus_eligible"]),
            "exported_pages": len(c_pages),
            "total_clean_characters": int(f_comp.get("total_clean_characters") or 0),
            "company_ai_term_hit_count": int(f_comp.get("ai_term_hit_count") or 0),
        }
        if orig_cid != active_cid:
            status_entry["note"] = (
                f"Replaced Phase-1 excluded holding company {orig_name} ({orig_cid}) "
                f"with operating company {f_comp['company_name']} ({active_cid})"
            )
        review30_status.append(status_entry)

        for p in c_pages:
            clean_text = p.get("visible_text") or ""
            removed = int(p.get("characters_removed") or 0)
            orig_len = len(clean_text) + removed
            review30_pages_jsonl.append(
                {
                    "company_id": active_cid,
                    "cvr_name": f_comp["company_name"],
                    "corpus_eligible_in_frozen_v1": bool(f_comp["corpus_eligible"]),
                    "company_frozen_status": f_comp["crawl_status"],
                    "page_url": p.get("url"),
                    "page_type": p.get("page_type"),
                    "depth": p.get("depth"),
                    "language": p.get("language"),
                    "render_mode": p.get("render_mode"),
                    "clean_text_length": len(clean_text),
                    "characters_removed": removed,
                    "boilerplate_removed_ratio": round(removed / orig_len, 4) if orig_len > 0 else 0.0,
                    "ai_term_hits_unique": p.get("ai_term_hits_unique") or [],
                    "ai_term_hit_count": int(p.get("ai_term_hit_count") or 0),
                    "title": p.get("title"),
                    "meta_description": p.get("meta_description"),
                    "headings": p.get("headings") or [],
                    "cleaned_text": clean_text,
                }
            )

    # Write byte-identical copies of core pilot-03 processed files + frozen convention files
    company_audit_out = out_dir / "company_audit.json"
    company_frozen_out = out_dir / "company_corpus_frozen.json"
    pages_clean_out = out_dir / "page_corpus_clean.jsonl"
    pages_frozen_out = out_dir / "page_corpus_frozen.jsonl"
    quarantine_out = out_dir / "quarantined_pages.jsonl"
    review30_jsonl_out = out_dir / "manual_review_30_pages.jsonl"
    review30_csv_out = out_dir / "manual_review_30_pages.csv"
    review30_status_out = out_dir / "manual_review_30_company_status.json"

    shutil.copyfile(src_company_path, company_audit_out)
    shutil.copyfile(src_pages_path, pages_clean_out)
    shutil.copyfile(src_pages_path, pages_frozen_out)
    shutil.copyfile(src_quarantine_path, quarantine_out)

    company_frozen_out.write_text(
        json.dumps(frozen_companies, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    with review30_jsonl_out.open("w", encoding="utf-8") as handle:
        for row in review30_pages_jsonl:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    csv_fields = [
        "company_id",
        "cvr_name",
        "corpus_eligible_in_frozen_v1",
        "company_frozen_status",
        "page_url",
        "page_type",
        "depth",
        "language",
        "render_mode",
        "clean_text_length",
        "characters_removed",
        "boilerplate_removed_ratio",
        "ai_term_hit_count",
        "ai_term_hits_unique",
        "title",
        "cleaned_text",
    ]
    with review30_csv_out.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=csv_fields)
        writer.writeheader()
        for row in review30_pages_jsonl:
            out_row = {k: row.get(k) for k in csv_fields}
            out_row["ai_term_hits_unique"] = "; ".join(row.get("ai_term_hits_unique") or [])
            writer.writerow(out_row)

    review30_status_out.write_text(
        json.dumps(review30_status, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    eligible_companies = [c for c in frozen_companies if c.get("corpus_eligible")]
    exhausted_count = sum(1 for c in eligible_companies if c.get("budget_exhausted"))
    total_clean_chars = sum(int(c.get("total_clean_characters") or 0) for c in eligible_companies)

    audit30_in_registry_ids = sorted(
        c["company_id"] for c in frozen_companies if c.get("in_manual_review_30")
    )
    audit30_eligible_ids = sorted(
        c["company_id"]
        for c in eligible_companies
        if c.get("in_manual_review_30")
    )

    tracked_files = [
        company_corpus_file
        for company_corpus_file in (
            company_frozen_out,
            company_audit_out,
            pages_clean_out,
            pages_frozen_out,
            quarantine_out,
            review30_jsonl_out,
            review30_csv_out,
            review30_status_out,
        )
    ]

    crawl_report = src_summary.get("crawl_report", {})
    manifest = {
        "dataset_version": DATASET_VERSION,
        "frozen_at_utc": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "source_run": "pilot-03",
        "source_processed_dir": src_dir.as_posix(),
        "source_crawl_input_sha256": crawl_report.get("input_hash"),
        "locked_read_only": lock_read_only,
        "rules_applied": {
            "min_company_clean_characters": MIN_COMPANY_CLEAN_CHARS,
            "min_page_clean_characters": MIN_PAGE_CLEAN_CHARS,
            "soft_404_stub_filter": True,
            "intra_page_ui_block_dedup": True,
            "cross_page_recurring_boilerplate_strip": True,
            "context_filtered_ai_mentions": True,
            "holding_companies_excluded": True,
            "non_company_redirect_filtered": True,
        },
        "counts": {
            "companies_total_in_registry": len(frozen_companies),
            "companies_corpus_eligible": len(eligible_companies),
            "companies_budget_exhausted_30_pages": exhausted_count,
            "companies_tagged_failed_or_thin": len(frozen_companies) - len(eligible_companies),
            "pages_frozen_eligible": len(pages),
            "pages_offering_home_solution_service": offering_pages_count,
            "companies_with_offering_pages_home_solution_service": len(offering_companies),
            "companies_with_dedicated_solution_or_service": sum(
                1
                for c in eligible_companies
                if c.get("solution_present") or c.get("service_present")
            ),
            "total_clean_characters": total_clean_chars,
            "page_type_distribution": dict(sorted(page_type_counts.items())),
            "language_distribution": dict(sorted(language_counts.items())),
            "pages_quarantined": len(quarantined_pages),
            "quarantined_page_reasons": dict(sorted(quarantine_reason_counts.items())),
            "manual_review_30_in_registry": len(audit30_in_registry_ids),
            "manual_review_30_corpus_eligible": len(audit30_eligible_ids),
            "manual_review_30_exported_pages": len(review30_pages_jsonl),
        },
        "audit_30_holdout": {
            "note": (
                "Keep these 30-company audit set IDs strictly out of the 80% training split "
                "during GroupShuffleSplit paragraph labeling and modeling."
            ),
            "in_registry_company_ids": audit30_in_registry_ids,
            "corpus_eligible_company_ids": audit30_eligible_ids,
        },
        "status_distribution": dict(sorted(status_counts.items())),
        "ineligible_reason_distribution": dict(sorted(failure_counts.items())),
        "file_sha256": {f.name: sha256_file(f) for f in tracked_files},
    }

    manifest_out.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    if lock_read_only:
        for f in tracked_files:
            _set_read_only(f)
        _set_read_only(manifest_out)

    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Freeze or verify data/processed/pilot-03 as immutable pilot-03-frozen-v1."
    )
    parser.add_argument(
        "--source-dir",
        default="data/processed/pilot-03",
        help="Processed pilot-03 directory to freeze.",
    )
    parser.add_argument(
        "--output-dir",
        default="data/processed/pilot-03-frozen-v1",
        help="Target frozen dataset directory.",
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Verify SHA-256 checksums and read-only lock of an existing frozen directory.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Allow replacing an existing frozen directory.",
    )
    args = parser.parse_args()

    if args.verify:
        result = verify_frozen_pilot03(frozen_dir=args.output_dir, require_read_only=True)
        print(json.dumps(result, indent=2, ensure_ascii=False))
    else:
        manifest = freeze_pilot03(
            pilot03_processed_dir=args.source_dir,
            output_dir=args.output_dir,
            lock_read_only=True,
            overwrite=args.overwrite,
        )
        verification = verify_frozen_pilot03(
            frozen_dir=args.output_dir,
            require_read_only=True,
        )
        print(
            json.dumps(
                {
                    "dataset_version": manifest["dataset_version"],
                    "frozen_at_utc": manifest["frozen_at_utc"],
                    "counts": manifest["counts"],
                    "file_sha256": manifest["file_sha256"],
                    "verification": verification,
                },
                indent=2,
                ensure_ascii=False,
            )
        )


if __name__ == "__main__":
    main()
