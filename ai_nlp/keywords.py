from __future__ import annotations

import re

from ai_web_crawler.preprocess_text import (
    BIOGRAPHICAL_CV_LINE_PATTERN,
    HISTORICAL_NAME_PATTERN,
)


BILINGUAL_AI_KEYWORD_PATTERN = re.compile(
    r"(?i)(?<![a-zA-ZæøåÆØÅ0-9])("
    # Danish compounds & phrases (preserving æ, ø, å)
    r"kunstig\s+intelligens"
    r"|maskinlæring"
    r"|sprogmodel(?:ler|len|lerne)?"
    r"|generativ\s+ai"
    r"|agentisk\s+ai"
    r"|neurale\s+netværk"
    r"|talegenkendelse"
    r"|billedgenkendelse"
    r"|ai[-\s]?agent(?:er|en|erne|s)?"
    r"|ai[-\s]?(?:drevet|drevne|baseret|baserede|løsning(?:er)?|platform(?:e|en)?|"
    r"værktøj(?:er)?|implementering|rådgivning|automatisering|assistent(?:er)?|"
    r"kursus|kurser|workshop(?:s)?|udvikling|strategi|modeller|model|system(?:er)?)"
    # English compounds & phrases
    r"|artificial\s+intelligence"
    r"|machine\s+learning"
    r"|deep\s+learning"
    r"|large\s+language\s+models?"
    r"|llms?"
    r"|generative\s+ai"
    r"|agentic\s+ai"
    r"|computer\s+vision"
    r"|natural\s+language\s+processing"
    r"|nlp"
    r"|neural\s+networks?"
    r"|conversational\s+ai"
    r"|voice\s+ai"
    r"|speech[-\s]to[-\s]text"
    r"|text[-\s]to[-\s](?:speech|video|image)"
    r"|predictive\s+(?:analytics|maintenance|models?|modeling)"
    r"|retrieval[-\s]augmented\s+generation"
    # Named mainstream LLM / foundation tools & standalone AI
    r"|chatgpt"
    r"|copilot"
    r"|co-pilot"
    r"|claude"
    r"|openai"
    r"|gpt[-\s]?4[o0-9a-z.-]*"
    r"|ai"
    r")(?![a-zA-ZæøåÆØÅ0-9])"
)


def _build_self_name_patterns(
    company_name: str | None,
) -> tuple[re.Pattern[str] | None, re.Pattern[str] | None]:
    if not company_name or not company_name.strip():
        return None, None

    full_escaped = re.escape(company_name.strip())
    full_pattern = re.compile(
        rf"(?i)(?<![a-zA-ZæøåÆØÅ0-9]){full_escaped}(?![a-zA-ZæøåÆØÅ0-9])"
    )

    clean_name = re.sub(
        r"\b(aps|a/s|i/s|ivs|holding|filial|af|denmark|danmark|inc|ltd|b\.v\.|k/s|p/s)\b",
        "",
        company_name,
        flags=re.IGNORECASE,
    ).strip(" ,.-")

    short_pattern: re.Pattern[str] | None = None
    if re.search(r"(?i)(?<![a-zæøå])ai(?![a-zæøå])", clean_name) and len(clean_name) >= 5:
        escaped = re.escape(clean_name)
        short_pattern = re.compile(
            rf"(?i)(?<![a-zA-ZæøåÆØÅ0-9]){escaped}(?![a-zA-ZæøåÆØÅ0-9])"
        )

    return full_pattern, short_pattern


def extract_paragraph_ai_keywords(
    text: str,
    *,
    company_name: str | None = None,
) -> list[str]:
    """
    Return sorted unique bilingual AI keyword matches in `text` after masking
    incidental self-name occurrences, former-name footnotes, URLs/emails, and biographical CV lines.
    """
    if not text or not text.strip():
        return []

    if BIOGRAPHICAL_CV_LINE_PATTERN.search(text) and not re.search(
        r"(?i)\b(?:vi|vores)\s+har\s+arbejdet\s+med\b", text
    ):
        return []

    # Strip URLs and email addresses so '.ai' domains (e.g. info@company.ai) don't trigger '\bai\b'
    scrubbed = re.sub(r"(?i)\b(?:https?://|www\.)\S+", " ", text)
    scrubbed = re.sub(r"(?i)\b[\w.+-]+@[\w-]+\.[\w.-]+\b", " ", scrubbed)
    scrubbed = re.sub(r"(?i)\b[a-z0-9-]+\.ai\b", " ", scrubbed)
    scrubbed = HISTORICAL_NAME_PATTERN.sub(" ", scrubbed)

    full_pat, short_pat = _build_self_name_patterns(company_name)
    if full_pat:
        scrubbed = full_pat.sub(" ", scrubbed)
    if short_pat:
        scrubbed = short_pat.sub(" ", scrubbed)

    hits = {
        re.sub(r"\s+", " ", match.group(0).strip().lower())
        for match in BILINGUAL_AI_KEYWORD_PATTERN.finditer(scrubbed)
    }
    return sorted(hits)
