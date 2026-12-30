from __future__ import annotations

import math
import re
from collections import Counter
from typing import Iterable


MIN_PAGE_CLEAN_CHARS = 250
MAX_CONSECUTIVE_BLOCK_LINES = 15
MIN_INTRA_PAGE_DEDUP_LINE_CHARS = 35
MIN_CROSS_PAGE_BOILERPLATE_LINE_CHARS = 25
MIN_CROSS_PAGE_COMPANY_PAGES = 4
CROSS_PAGE_BOILERPLATE_SHARE = 0.30

SOFT_404_TITLE_OR_H1_PATTERN = re.compile(
    r"(?i)(?:"
    r"\b404\b"
    r"|page\s+not\s+found"
    r"|signal\s+#?\d*\s*not\s+found"
    r"|\bnot\s+found\b"
    r"|siden\s+findes\s+ikke"
    r"|siden\s+blev\s+ikke\s+fundet"
    r"|siden\s+kunne\s+ikke\s+findes"
    r"|denne\s+side\s+eksisterer\s+ikke"
    r"|fejl\s*404"
    r"|error\s*404"
    r")"
)

SOFT_404_BODY_PATTERN = re.compile(
    r"(?i)(?:"
    r"(?:^|\n)\s*404\s*(?:\n|$|[-–—:]\s*(?:page\s+)?not\s+found)"
    r"|page\s+not\s+found"
    r"|signal\s+not\s+found"
    r"|siden\s+findes\s+ikke"
    r"|siden\s+blev\s+ikke\s+fundet"
    r"|siden\s+kunne\s+ikke\s+findes"
    r"|denne\s+side\s+eksisterer\s+ikke"
    r"|the\s+page\s+you\s+(?:are\s+looking\s+for|requested)\s+(?:does\s+not|doesn't)\s+exist"
    r")"
)

AI_TERM_PATTERN = re.compile(
    r"\b("
    r"ai-agent(?:er|s)?|ai-drevet|ai-baseret|ai-løsning(?:er)?|ai-platform|"
    r"artificial\s+intelligence|kunstig\s+intelligens|"
    r"machine\s+learning|maskinlæring|deep\s+learning|"
    r"large\s+language\s+models?|llms?|sprogmodel(?:ler)?|"
    r"generativ\s+ai|generative\s+ai|agentic(?:\s+ai)?|"
    r"computer\s+vision|natural\s+language\s+processing|\bnlp\b|neural\s+networks?|"
    r"chatgpt|copilot|claude|\bai\b"
    r")",
    re.IGNORECASE,
)

# Incidental / non-offering contexts that cause false-positive AI hits on non-AI companies
HISTORICAL_NAME_PATTERN = re.compile(
    r"(?i)\b(?:tidligere\s+navn|former\s+name|previously\s+named|formerly\s+known\s+as)\s+[^\n.]{0,60}"
)
BIOGRAPHICAL_CV_LINE_PATTERN = re.compile(
    r"(?i)\b(?:har\s+arbejdet\s+med\s+.{0,80}\b(?:kunstig\s+intelligens|ai)\b|"
    r"været\s+med\s+hele\s+vejen\s+til\s+i\s*dag\s+med\s+.{0,60}\b(?:kunstig\s+intelligens|ai)\b)"
)


def _norm_line(line: str) -> str:
    return re.sub(r"\s+", " ", line).strip().lower()


def deduplicate_ui_blocks(
    text: str,
    *,
    max_block_lines: int = MAX_CONSECUTIVE_BLOCK_LINES,
    min_paragraph_chars: int = MIN_INTRA_PAGE_DEDUP_LINE_CHARS,
) -> str:
    """Collapse repeated responsive/carousel multi-line UI blocks and repeated identical paragraphs."""
    if not text:
        return ""
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if not lines:
        return ""

    # Pass 1: collapse consecutive identical k-line blocks (e.g. A,B,C, A,B,C -> A,B,C)
    for _ in range(2):
        norm = [_norm_line(line) for line in lines]
        out_lines: list[str] = []
        i = 0
        n = len(lines)
        while i < n:
            matched_k = 0
            max_k = min(max_block_lines, (n - i) // 2)
            for k in range(max_k, 0, -1):
                if norm[i : i + k] == norm[i + k : i + 2 * k]:
                    matched_k = k
                    break
            if matched_k:
                out_lines.extend(lines[i : i + matched_k])
                step = i + 2 * matched_k
                while step + matched_k <= n and norm[step : step + matched_k] == norm[i : i + matched_k]:
                    step += matched_k
                i = step
            else:
                out_lines.append(lines[i])
                i += 1
        lines = out_lines

    # Pass 2: collapse non-consecutive identical substantive paragraphs/form messages on the same page
    seen_paragraphs: set[str] = set()
    deduped: list[str] = []
    for line in lines:
        key = _norm_line(line)
        if len(key) >= min_paragraph_chars:
            if key in seen_paragraphs:
                continue
            seen_paragraphs.add(key)
        deduped.append(line)

    return "\n".join(deduped)


def compute_company_recurring_boilerplate(
    pages_texts: Iterable[str],
    *,
    min_company_pages: int = MIN_CROSS_PAGE_COMPANY_PAGES,
    min_line_chars: int = MIN_CROSS_PAGE_BOILERPLATE_LINE_CHARS,
    min_page_share: float = CROSS_PAGE_BOILERPLATE_SHARE,
) -> set[str]:
    """Identify verbatim lines (bios, footnotes, cookie/CTA widgets) repeated across many pages of one site."""
    texts = list(pages_texts)
    num_pages = len(texts)
    if num_pages < min_company_pages:
        return set()

    threshold = max(min_company_pages, math.ceil(min_page_share * num_pages))
    doc_freq: Counter[str] = Counter()
    for text in texts:
        unique_keys = {
            _norm_line(line)
            for line in text.splitlines()
            if len(_norm_line(line)) >= min_line_chars
        }
        doc_freq.update(unique_keys)

    return {key for key, count in doc_freq.items() if count >= threshold}


def strip_recurring_lines(text: str, recurring_keys: set[str]) -> str:
    if not text or not recurring_keys:
        return text
    kept = [
        line
        for line in text.splitlines()
        if line.strip() and _norm_line(line) not in recurring_keys
    ]
    return "\n".join(kept)


def is_error_or_stub_page(
    text: str,
    *,
    title: str | None = None,
    headings: list[str] | None = None,
    min_chars: int = MIN_PAGE_CLEAN_CHARS,
) -> tuple[bool, str | None]:
    """Return (should_drop, reason) for short stubs (<250 chars) and soft-404/not-found pages."""
    clean = (text or "").strip()
    if len(clean) < min_chars:
        if SOFT_404_TITLE_OR_H1_PATTERN.search(title or "") or SOFT_404_BODY_PATTERN.search(clean):
            return True, "soft_404_or_not_found"
        return True, f"below_min_chars_{min_chars}"

    first_heading = (headings[0] if headings else "") or ""
    if SOFT_404_TITLE_OR_H1_PATTERN.search(title or "") or SOFT_404_TITLE_OR_H1_PATTERN.search(first_heading):
        return True, "soft_404_or_not_found"

    if len(clean) < 1_200 and SOFT_404_BODY_PATTERN.search(clean):
        return True, "soft_404_or_not_found"

    return False, None


def extract_filtered_ai_mentions(
    text: str,
    company_name: str | None = None,
) -> list[str]:
    """Extract AI keyword mentions after masking company self-name, former-name footnotes, and author CV bios."""
    if not text:
        return []

    filtered_lines: list[str] = []
    # Build company self-name pattern when the company's legal name contains standalone 'AI'
    self_name_pattern: re.Pattern[str] | None = None
    if company_name:
        clean_name = re.sub(
            r"\b(aps|a/s|i/s|ivs|holding|filial|af|denmark|danmark|inc|ltd|b\.v\.)\b",
            "",
            company_name,
            flags=re.IGNORECASE,
        ).strip(" ,.-")
        if re.search(r"\bai\b", clean_name, re.IGNORECASE) and len(clean_name) >= 5:
            # Mask exact brand/legal name occurrences (e.g. 'AI Radio Svanninge', 'AI A/S') so name alone isn't an AI hit
            escaped = re.escape(clean_name)
            self_name_pattern = re.compile(rf"(?i)\b{escaped}\b")

    if company_name:
        full_escaped = re.escape(company_name.strip())
        full_name_pattern = re.compile(rf"(?i)\b{full_escaped}\b")
    else:
        full_name_pattern = None

    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if BIOGRAPHICAL_CV_LINE_PATTERN.search(line):
            continue
        line = HISTORICAL_NAME_PATTERN.sub(" ", line)
        if full_name_pattern:
            line = full_name_pattern.sub(" ", line)
        if self_name_pattern:
            line = self_name_pattern.sub(" ", line)
        filtered_lines.append(line)

    scrubbed = "\n".join(filtered_lines)
    return [m.group(0).lower() for m in AI_TERM_PATTERN.finditer(scrubbed)]


def preprocess_company_pages(
    pages: list[dict],
    *,
    company_name: str | None = None,
    min_page_chars: int = MIN_PAGE_CLEAN_CHARS,
) -> tuple[list[dict], list[dict]]:
    """
    Apply all three preprocessing filters to one company's pages:
      1. Deduplicate repeated intra-page UI/carousel/form blocks.
      2. Strip cross-page recurring boilerplate (recurring author bios, footnotes, cookie/CTA blocks).
      3. Drop single-page soft-404/error stubs and pages under `min_page_chars` (~250 chars),
         and compute context-filtered AI mention hits.
    Returns (retained_pages, dropped_pages).
    """
    if not pages:
        return [], []

    # Step 1: Intra-page UI block & repeated paragraph deduplication
    ui_cleaned_texts = [
        deduplicate_ui_blocks(page.get("visible_text") or page.get("cleaned_text") or "")
        for page in pages
    ]

    # Step 2: Cross-page recurring boilerplate stripping across the company's site
    recurring_keys = compute_company_recurring_boilerplate(ui_cleaned_texts)

    retained: list[dict] = []
    dropped: list[dict] = []

    for page, ui_text in zip(pages, ui_cleaned_texts):
        orig_text = page.get("visible_text_original") or page.get("visible_text") or ""
        cleaned_text = strip_recurring_lines(ui_text, recurring_keys)

        drop, drop_reason = is_error_or_stub_page(
            cleaned_text,
            title=page.get("title"),
            headings=page.get("headings") or [],
            min_chars=min_page_chars,
        )

        updated = dict(page)
        updated["visible_text"] = cleaned_text
        updated["clean_text_length"] = len(cleaned_text)
        updated["characters_removed"] = len(orig_text) - len(cleaned_text)
        ai_hits = extract_filtered_ai_mentions(cleaned_text, company_name=company_name)
        updated["ai_term_hit_count"] = len(ai_hits)
        updated["ai_term_hits_unique"] = sorted(set(ai_hits))

        if drop:
            updated["_drop_reason"] = drop_reason
            dropped.append(updated)
        else:
            retained.append(updated)

    return retained, dropped
