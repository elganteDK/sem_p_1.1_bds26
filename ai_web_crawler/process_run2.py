from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from ai_nlp.keywords import extract_paragraph_ai_keywords
from ai_nlp.language import classify_paragraph_language
from ai_nlp.paragraphs import (
    OFFERING_PAGE_TYPES,
    PAGE_TYPE_PRIORITY,
    _norm_key,
    is_clean_prose_paragraph,
    reconstruct_page_paragraphs,
)
from ai_web_crawler.preprocess_text import preprocess_company_pages
from pipeline.common import atomic_write_json, atomic_write_jsonl

MIN_COMPANY_CLEAN_CHARS = 300


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _make_paragraph_id(company_id: str, page_url: str, norm_text: str) -> str:
    payload = f"{company_id}|{page_url}|{_norm_key(norm_text)}".encode("utf-8")
    return "r2_" + hashlib.sha1(payload).hexdigest()[:12]


def process_run2(
    batch_dirs: list[Path],
    seed_csv: Path,
    output_dir: Path,
    summary_filename: str = "run2_corpus_summary.json",
) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load sector / location metadata from run2_seed_unique_domains.csv
    seed_df = pd.read_csv(seed_csv, dtype=str)
    seed_meta = {
        str(row["CVR-nummer"]).strip(): {
            "hovedbranche": str(row.get("Hovedbranche") or "").strip(),
            "postnr": str(row.get("Postnr.") or "").strip(),
            "by": str(row.get("By") or "").strip(),
            "derived_domain": str(row.get("derived_domain") or "").strip(),
            "in_run1_ai_web": str(row.get("in_run1_ai_web") or "0").strip() == "1",
        }
        for _, row in seed_df.iterrows()
    }

    manifest: list[dict[str, Any]] = []
    raw_pages_by_company: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for bdir in batch_dirs:
        b_manifest = json.loads((bdir / "company_manifest.json").read_text(encoding="utf-8"))
        manifest.extend(b_manifest)
        with (bdir / "pages.jsonl").open("r", encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                page = json.loads(line)
                raw_pages_by_company[str(page["company_id"])].append(page)

    # Step 1: Clean pages & determine corpus eligibility (same rule as Run 1)
    processed_companies: list[dict[str, Any]] = []
    clean_pages: list[dict[str, Any]] = []
    quarantine_reasons: Counter[str] = Counter()
    eligible_companies: dict[str, dict[str, Any]] = {}

    for comp in manifest:
        cid = str(comp["company_id"])
        record = dict(comp)
        meta = seed_meta.get(cid, {})
        record.update(meta)

        raw_pages = raw_pages_by_company.get(cid, [])
        retained, dropped = preprocess_company_pages(
            raw_pages,
            company_name=record.get("company_name"),
        )
        for dp in dropped:
            reason = dp.pop("_drop_reason", "filtered_stub_page")
            quarantine_reasons[reason] += 1

        total_chars = int(sum(int(p["clean_text_length"]) for p in retained))
        orig_status = record.get("crawl_status") or "failed"

        if orig_status == "completed" and total_chars < MIN_COMPANY_CLEAN_CHARS:
            quarantine_reasons["thin_or_empty_extraction"] += len(retained)
            record["crawl_status"] = "failed"
            record["failure_reason"] = "thin_or_empty_extraction"
            record["stored_pages"] = 0
            record["total_clean_characters"] = total_chars
            record["corpus_eligible"] = False
        elif orig_status == "completed" and len(retained) > 0:
            clean_pages.extend(retained)
            record["stored_pages"] = len(retained)
            record["total_clean_characters"] = total_chars
            record["corpus_eligible"] = True
            eligible_companies[cid] = record
        else:
            record["stored_pages"] = 0
            record["total_clean_characters"] = 0
            record["corpus_eligible"] = False

        processed_companies.append(record)

    # Step 2: Build offering-page bilingual (da / en) paragraph pool
    offering_pages: list[dict[str, Any]] = []
    skipped_page_types: Counter[str] = Counter()
    for page in clean_pages:
        cid = str(page["company_id"])
        if cid not in eligible_companies:
            continue
        ptype = str(page.get("page_type") or "other")
        if ptype not in OFFERING_PAGE_TYPES:
            skipped_page_types[ptype] += 1
            continue
        offering_pages.append(page)

    offering_pages.sort(
        key=lambda p: (
            str(p["company_id"]),
            PAGE_TYPE_PRIORITY.get(str(p.get("page_type")), 99),
            int(p.get("depth") if p.get("depth") is not None else 99),
            str(p.get("url") or ""),
        )
    )

    drop_reasons: Counter[str] = Counter()
    lang_counts: Counter[str] = Counter()
    seen_company_paragraphs: set[tuple[str, str]] = set()
    pool: list[dict[str, Any]] = []
    keyword_hits = 0

    for page in offering_pages:
        cid = str(page["company_id"])
        comp = eligible_companies[cid]
        cname = str(comp.get("company_name") or "")
        page_url = str(page.get("url") or "")
        ptype = str(page.get("page_type") or "other")
        html_lang = str(page.get("language") or "unknown")
        headings = page.get("headings") or []

        candidates = reconstruct_page_paragraphs(
            page.get("visible_text") or "",
            headings=headings,
        )
        for raw_para in candidates:
            ok, reason = is_clean_prose_paragraph(raw_para)
            if not ok:
                drop_reasons[str(reason)] += 1
                continue

            norm = _norm_key(raw_para)
            dedup_key = (cid, norm)
            if dedup_key in seen_company_paragraphs:
                drop_reasons["company_duplicate_paragraph"] += 1
                continue
            seen_company_paragraphs.add(dedup_key)

            lang = classify_paragraph_language(
                raw_para,
                html_lang=html_lang,
                page_url=page_url,
            )
            if lang not in ("da", "en"):
                drop_reasons[f"lang_{lang}"] += 1
                continue

            kw_hits = extract_paragraph_ai_keywords(raw_para, company_name=cname)
            has_kw = bool(kw_hits)
            if has_kw:
                keyword_hits += 1

            lang_counts[lang] += 1
            pool.append(
                {
                    "paragraph_id": _make_paragraph_id(cid, page_url, raw_para),
                    "company_id": cid,
                    "company_name": cname,
                    "hovedbranche": comp.get("hovedbranche", ""),
                    "postnr": comp.get("postnr", ""),
                    "by": comp.get("by", ""),
                    "derived_domain": comp.get("derived_domain", ""),
                    "in_run1_ai_web": comp.get("in_run1_ai_web", False),
                    "page_url": page_url,
                    "page_type": ptype,
                    "language": lang,
                    "html_lang": html_lang,
                    "has_ai_keyword": has_kw,
                    "ai_keywords": list(kw_hits),
                    "text": raw_para,
                    "char_count": len(raw_para),
                    "word_count": len(raw_para.split()),
                }
            )

    # Write outputs
    comp_path = output_dir / "company_corpus.json"
    atomic_write_json(comp_path, processed_companies)

    pages_path = output_dir / "page_corpus_clean.jsonl"
    atomic_write_jsonl(pages_path, clean_pages)

    pool_path = output_dir / "paragraph_pool_unlabeled.jsonl"
    atomic_write_jsonl(pool_path, pool)

    companies_with_paras = len({r["company_id"] for r in pool})
    summary: dict[str, Any] = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "batch_dirs": [str(d) for d in batch_dirs],
        "total_domains_in_manifest": len(processed_companies),
        "corpus_eligible_companies": len(eligible_companies),
        "companies_with_da_en_offering_paragraphs": companies_with_paras,
        "clean_pages_total": len(clean_pages),
        "offering_pages_total": len(offering_pages),
        "skipped_non_offering_page_types": dict(skipped_page_types),
        "paragraph_pool_total": len(pool),
        "paragraph_language_counts": dict(lang_counts),
        "paragraph_keyword_candidates": keyword_hits,
        "page_quarantine_reasons": dict(quarantine_reasons),
        "paragraph_drop_reasons": dict(drop_reasons),
        "sha256": {
            "company_corpus.json": _sha256_file(comp_path),
            "page_corpus_clean.jsonl": _sha256_file(pages_path),
            "paragraph_pool_unlabeled.jsonl": _sha256_file(pool_path),
        },
    }
    summary_path = output_dir / summary_filename
    atomic_write_json(summary_path, summary)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Merge, clean, and build paragraph pool for Run 2 batches.")
    parser.add_argument(
        "--batches",
        nargs="+",
        type=Path,
        default=[Path(f"data/scraping/run2-b{i}") for i in range(1, 6)],
    )
    parser.add_argument("--seed-csv", type=Path, default=Path("data/processed/run2_seed_unique_domains.csv"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/processed/run2_corpus_v1"))
    args = parser.parse_args()

    summary = process_run2(
        batch_dirs=args.batches,
        seed_csv=args.seed_csv,
        output_dir=args.output_dir,
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
