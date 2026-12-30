from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from ai_nlp.keywords import extract_paragraph_ai_keywords
from ai_nlp.language import classify_paragraph_language
from ai_web_crawler.freeze_pilot03 import sha256_file, verify_frozen_pilot03


OFFERING_PAGE_TYPES = ("home", "solution", "service")
PAGE_TYPE_PRIORITY = {"home": 0, "solution": 1, "service": 2}

MIN_PARAGRAPH_CHARS = 55
MAX_PARAGRAPH_CHARS = 1800
MIN_PARAGRAPH_WORDS = 8
MIN_ALPHA_RATIO = 0.65

LEADING_PUNCT_RE = re.compile(r"^[,.;:!?)\]\}/»”’]+(?:\s|$)")
TERMINAL_PUNCT_RE = re.compile(r"[.!?…:;\"”’)\]]$")
SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-ZÆØÅ])")

# Obvious non-offering UI / cookie / legal / pure-address / citation noise patterns
UI_NOISE_PATTERNS = (
    re.compile(
        r"(?i)\b(?:vi\s+bruger\s+cookies|we\s+use\s+cookies|cookie[-\s]?policy|"
        r"cookiepolitik|privatlivspolitik|all\s+rights\s+reserved|alle\s+rettigheder\s+forbeholdes|"
        r"lorem\s+ipsum|consectetur\s+adipiscing|voluptatem\s+accusantium)\b"
    ),
    re.compile(
        r"(?i)^(?:log\s*in|sign\s*in|tilmeld\s+dig\s+vores\s+nyhedsbrev|"
        r"subscribe\s+to\s+our\s+newsletter)\b"
    ),
)


def _norm_key(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().lower()


def reconstruct_page_paragraphs(
    visible_text: str,
    headings: list[str] | None = None,
) -> list[str]:
    """
    Reconstruct clean prose paragraphs from `visible_text`, stitching inline `<a>`/`<strong>`/`<span>`
    fragments that HTML node-walking split onto adjacent lines, without merging headings or nav menus.
    """
    if not visible_text:
        return []

    heading_set = {_norm_key(h) for h in (headings or []) if h and h.strip()}
    raw_lines = [re.sub(r"\s+", " ", ln).strip() for ln in visible_text.splitlines()]
    raw_lines = [ln for ln in raw_lines if ln]
    if not raw_lines:
        return []

    merged: list[str] = []
    i = 0
    n = len(raw_lines)
    while i < n:
        cur = raw_lines[i]

        # 1. Detached leading punctuation from inline element tail (e.g. ", Ishøj..." or ".")
        if merged and LEADING_PUNCT_RE.match(cur):
            merged[-1] = merged[-1].rstrip() + cur
            i += 1
            continue

        # 2. Inline anchor/span (`cur` <= 55 chars, non-heading) between unclosed prefix and tail
        if (
            merged
            and len(cur) <= 55
            and _norm_key(cur) not in heading_set
            and not TERMINAL_PUNCT_RE.search(merged[-1])
            and _norm_key(merged[-1]) not in heading_set
            and i + 1 < n
            and (
                LEADING_PUNCT_RE.match(raw_lines[i + 1])
                or (len(merged[-1]) >= 25 and raw_lines[i + 1][0].islower())
            )
        ):
            nxt = raw_lines[i + 1]
            if LEADING_PUNCT_RE.match(nxt):
                merged[-1] = f"{merged[-1]} {cur}{nxt}"
            else:
                merged[-1] = f"{merged[-1]} {cur} {nxt}"
            i += 2
            continue

        # 3. Lowercase continuation of an unclosed prose clause
        if (
            merged
            and len(merged[-1]) >= 25
            and cur[0].islower()
            and not cur.startswith(("http://", "https://", "www."))
            and not TERMINAL_PUNCT_RE.search(merged[-1])
            and _norm_key(merged[-1]) not in heading_set
        ):
            merged[-1] = f"{merged[-1]} {cur}"
            i += 1
            continue

        merged.append(cur)
        i += 1

    # Split abnormally huge single-block paragraphs (> MAX_PARAGRAPH_CHARS) along sentence boundaries
    chunks: list[str] = []
    for block in merged:
        if len(block) <= MAX_PARAGRAPH_CHARS:
            chunks.append(block)
            continue
        sentences = SENTENCE_SPLIT_RE.split(block)
        buf = ""
        for sent in sentences:
            candidate = f"{buf} {sent}".strip() if buf else sent.strip()
            if len(candidate) <= MAX_PARAGRAPH_CHARS:
                buf = candidate
            else:
                if buf:
                    chunks.append(buf)
                buf = sent.strip()[:MAX_PARAGRAPH_CHARS]
        if buf:
            chunks.append(buf)

    return chunks


def is_clean_prose_paragraph(
    text: str,
    *,
    min_chars: int = MIN_PARAGRAPH_CHARS,
    min_words: int = MIN_PARAGRAPH_WORDS,
    min_alpha_ratio: float = MIN_ALPHA_RATIO,
) -> tuple[bool, str | None]:
    """Filter out short UI chrome, nav items, contact/cookie fragments, and non-prose strings."""
    cleaned = (text or "").strip()
    if len(cleaned) < min_chars:
        return False, "too_short_chars"

    words = cleaned.split()
    if len(words) < min_words:
        return False, "too_few_words"

    alpha_count = sum(1 for ch in cleaned if ch.isalpha())
    if alpha_count / len(cleaned) < min_alpha_ratio:
        return False, "low_alpha_ratio"

    for pat in UI_NOISE_PATTERNS:
        if pat.search(cleaned):
            return False, "ui_or_cookie_noise"

    # Reject pipe/bullet menu bars ("Home | Solutions | Pricing | About | Contact | Book Demo")
    separator_count = cleaned.count(" | ") + cleaned.count(" · ") + cleaned.count(" / ")
    if separator_count >= 4 and separator_count / max(len(words), 1) > 0.18:
        return False, "menu_or_breadcrumb_list"

    return True, None


def _make_paragraph_id(company_id: str, page_url: str, norm_text: str) -> str:
    payload = f"{company_id}|{page_url}|{_norm_key(norm_text)}".encode("utf-8")
    return "p03_" + hashlib.sha1(payload).hexdigest()[:12]


def build_paragraph_pool(
    frozen_dir: str | Path = "data/processed/pilot-03-frozen-v1",
    output_dir: str | Path = "data/processed/nlp_pilot03_v1",
    verify_lock: bool = True,
) -> dict:
    """
    Build the unlabeled Danish (`da`) and English (`en`) paragraph pool from
    `pilot-03-frozen-v1` offering pages (`home`, `solution`, `service`).
    """
    frozen_path = Path(frozen_dir)
    if verify_lock:
        verify_frozen_pilot03(frozen_path, require_read_only=True)

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    companies_raw = json.loads(
        (frozen_path / "company_corpus_frozen.json").read_text(encoding="utf-8")
    )
    eligible_companies = {
        str(c["company_id"]): c for c in companies_raw if c.get("corpus_eligible")
    }

    offering_pages: list[dict] = []
    skipped_page_types: Counter[str] = Counter()
    with (frozen_path / "page_corpus_clean.jsonl").open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            page = json.loads(line)
            cid = str(page["company_id"])
            if cid not in eligible_companies:
                continue
            ptype = str(page.get("page_type") or "other")
            if ptype not in OFFERING_PAGE_TYPES:
                skipped_page_types[ptype] += 1
                continue
            offering_pages.append(page)

    # Sort deterministically so deduplication within a company prefers home -> solution -> service, shallowest depth, URL
    offering_pages.sort(
        key=lambda p: (
            str(p["company_id"]),
            PAGE_TYPE_PRIORITY.get(str(p.get("page_type")), 99),
            int(p.get("depth") if p.get("depth") is not None else 99),
            str(p.get("url") or ""),
        )
    )

    drop_reasons: Counter[str] = Counter()
    seen_company_paragraphs: set[tuple[str, str]] = set()
    pool: list[dict] = []

    for page in offering_pages:
        cid = str(page["company_id"])
        comp = eligible_companies[cid]
        cname = str(comp.get("company_name") or "")
        in_audit_30 = bool(comp.get("in_manual_review_30"))
        page_url = str(page.get("url") or "")
        ptype = str(page.get("page_type") or "other")
        html_lang = str(page.get("language") or "unknown")
        headings = page.get("headings") or []

        candidates = reconstruct_page_paragraphs(
            page.get("visible_text") or "",
            headings=headings,
        )

        kept_idx = 0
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

            lang = classify_paragraph_language(
                raw_para, html_lang=html_lang, page_url=page_url
            )
            if lang not in {"da", "en"}:
                drop_reasons[f"non_da_en_language_{lang}"] += 1
                continue

            seen_company_paragraphs.add(dedup_key)
            ai_hits = extract_paragraph_ai_keywords(raw_para, company_name=cname)
            para_id = _make_paragraph_id(cid, page_url, raw_para)

            pool.append(
                {
                    "paragraph_id": para_id,
                    "company_id": cid,
                    "company_name": cname,
                    "in_manual_review_30": in_audit_30,
                    "page_url": page_url,
                    "page_title": page.get("title"),
                    "page_type": ptype,
                    "page_depth": page.get("depth"),
                    "html_lang": html_lang,
                    "language": lang,
                    "paragraph_index_on_page": kept_idx,
                    "char_length": len(raw_para),
                    "word_count": len(raw_para.split()),
                    "ai_keyword_hits": ai_hits,
                    "ai_keyword_hit_count": len(ai_hits),
                    "is_keyword_candidate": len(ai_hits) > 0,
                    "text": raw_para,
                }
            )
            kept_idx += 1

    pool_out = out_path / "paragraph_pool_unlabeled.jsonl"
    with pool_out.open("w", encoding="utf-8") as handle:
        for row in pool:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    lang_counts = Counter(r["language"] for r in pool)
    ptype_counts = Counter(r["page_type"] for r in pool)
    kw_by_lang = Counter((r["language"], r["is_keyword_candidate"]) for r in pool)
    companies_in_pool = {r["company_id"] for r in pool}
    audit_companies_in_pool = {r["company_id"] for r in pool if r["in_manual_review_30"]}

    summary = {
        "created_at_utc": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "source_frozen_dataset": "pilot-03-frozen-v1",
        "source_page_corpus_sha256": sha256_file(frozen_path / "page_corpus_clean.jsonl"),
        "rules": {
            "offering_page_types": list(OFFERING_PAGE_TYPES),
            "target_languages": ["da", "en"],
            "min_paragraph_chars": MIN_PARAGRAPH_CHARS,
            "max_paragraph_chars": MAX_PARAGRAPH_CHARS,
            "min_paragraph_words": MIN_PARAGRAPH_WORDS,
            "min_alpha_ratio": MIN_ALPHA_RATIO,
            "company_level_deduplication": True,
        },
        "counts": {
            "eligible_companies_total": len(eligible_companies),
            "offering_pages_processed": len(offering_pages),
            "non_offering_pages_skipped": dict(sorted(skipped_page_types.items())),
            "paragraphs_unlabeled_total": len(pool),
            "companies_represented_in_pool": len(companies_in_pool),
            "audit_30_companies_in_pool": len(audit_companies_in_pool),
            "non_audit_companies_in_pool": len(companies_in_pool - audit_companies_in_pool),
            "language_distribution": dict(sorted(lang_counts.items())),
            "page_type_distribution": dict(sorted(ptype_counts.items())),
            "keyword_candidates_total": sum(1 for r in pool if r["is_keyword_candidate"]),
            "non_keyword_paragraphs_total": sum(1 for r in pool if not r["is_keyword_candidate"]),
            "language_by_keyword_candidate": {
                "da_keyword": kw_by_lang[("da", True)],
                "da_non_keyword": kw_by_lang[("da", False)],
                "en_keyword": kw_by_lang[("en", True)],
                "en_non_keyword": kw_by_lang[("en", False)],
            },
            "dropped_fragment_reasons": dict(sorted(drop_reasons.items())),
        },
        "output_file": pool_out.as_posix(),
        "output_sha256": sha256_file(pool_out),
    }

    summary_out = out_path / "paragraph_pool_summary.json"
    summary_out.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build clean Danish & English unlabeled offering-page paragraph pool from pilot-03-frozen-v1."
    )
    parser.add_argument("--frozen-dir", default="data/processed/pilot-03-frozen-v1")
    parser.add_argument("--output-dir", default="data/processed/nlp_pilot03_v1")
    args = parser.parse_args()
    summary = build_paragraph_pool(frozen_dir=args.frozen_dir, output_dir=args.output_dir)
    print(json.dumps(summary["counts"], indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
