from __future__ import annotations

import re


FOREIGN_HTML_LANGS = frozenset(
    {
        "cs",
        "de",
        "el",
        "es",
        "fi",
        "fr",
        "it",
        "kl",
        "lt",
        "nb",
        "nl",
        "nn",
        "no",
        "pl",
        "pt",
        "ru",
        "sk",
        "sv",
        "uk",
    }
)

DA_FUNCTION_WORDS = frozenset(
    {
        "du",
        "jeg",
        "mit",
        "min",
        "giv",
        "mulighed",
        "levere",
        "leverer",
        "hurtigt",
        "hurtige",
        "kunder",
        "svar",
        "ofte",
        "igen",
        "nu",
        "meget",
        "af",
        "alle",
        "arbejde",
        "arbejder",
        "blive",
        "bliver",
        "bruge",
        "bruger",
        "både",
        "danmark",
        "dansk",
        "danske",
        "dem",
        "den",
        "denne",
        "der",
        "deres",
        "det",
        "dette",
        "dig",
        "din",
        "dine",
        "disse",
        "dit",
        "efter",
        "egen",
        "egne",
        "eller",
        "end",
        "enkelte",
        "er",
        "få",
        "får",
        "flere",
        "fordi",
        "fra",
        "før",
        "første",
        "gennem",
        "gør",
        "gøre",
        "har",
        "hele",
        "her",
        "hjælpe",
        "hjælper",
        "hos",
        "hvad",
        "hvem",
        "hver",
        "hvilke",
        "hvilken",
        "hvis",
        "hvor",
        "hvordan",
        "hvorfor",
        "ikke",
        "ind",
        "jer",
        "jeres",
        "kan",
        "kun",
        "løsning",
        "løsninger",
        "man",
        "mange",
        "med",
        "medarbejdere",
        "melde",
        "mellem",
        "men",
        "mere",
        "mod",
        "måde",
        "når",
        "noget",
        "nogle",
        "nye",
        "og",
        "også",
        "om",
        "op",
        "opgaver",
        "os",
        "over",
        "på",
        "sammen",
        "samt",
        "se",
        "selv",
        "sig",
        "sin",
        "sine",
        "sit",
        "skabe",
        "skaber",
        "skal",
        "som",
        "store",
        "så",
        "sådan",
        "til",
        "ud",
        "uden",
        "under",
        "ved",
        "vi",
        "vil",
        "virksomhed",
        "virksomheder",
        "vores",
        "være",
        "værdi",
    }
)

EN_FUNCTION_WORDS = frozenset(
    {
        "about",
        "across",
        "after",
        "all",
        "also",
        "an",
        "and",
        "any",
        "are",
        "as",
        "automated",
        "based",
        "be",
        "because",
        "been",
        "before",
        "between",
        "both",
        "build",
        "built",
        "business",
        "businesses",
        "but",
        "by",
        "can",
        "clients",
        "companies",
        "company",
        "create",
        "customer",
        "customers",
        "designed",
        "do",
        "does",
        "each",
        "every",
        "from",
        "get",
        "has",
        "have",
        "help",
        "helps",
        "how",
        "if",
        "into",
        "is",
        "it",
        "its",
        "make",
        "makes",
        "more",
        "most",
        "need",
        "new",
        "not",
        "of",
        "on",
        "one",
        "only",
        "or",
        "other",
        "our",
        "out",
        "platform",
        "provide",
        "provides",
        "scale",
        "services",
        "so",
        "solutions",
        "such",
        "support",
        "system",
        "systems",
        "team",
        "teams",
        "than",
        "that",
        "the",
        "their",
        "them",
        "then",
        "there",
        "these",
        "they",
        "this",
        "through",
        "time",
        "to",
        "tools",
        "turn",
        "use",
        "used",
        "users",
        "using",
        "we",
        "what",
        "when",
        "where",
        "which",
        "while",
        "who",
        "will",
        "with",
        "within",
        "without",
        "work",
        "workflows",
        "you",
        "your",
    }
)

# High-signal non-Danish/non-English words to catch untranslated German, Swedish, French, Spanish, Italian, etc.
FOREIGN_STOPWORDS = frozenset(
    {
        # German
        "und",
        "oder",
        "für",
        "wir",
        "ihre",
        "ihren",
        "unternehmen",
        "lösungen",
        "durch",
        "nicht",
        "sich",
        "wird",
        "werden",
        # Swedish / Norwegian Bokmål & Nynorsk markers not used in Danish
        "och",
        "att",
        "för",
        "från",
        "företag",
        "också",
        "våra",
        "era",
        "gjennom",
        "bedrift",
        "bedrifter",
        "ikkje",
        "reduser",
        "tidsbruken",
        "utvikler",
        # French / Spanish / Italian
        "avec",
        "dans",
        "pour",
        "votre",
        "entreprises",
        "nous",
        "vous",
        "para",
        "empresas",
        "nuestra",
        "nuestro",
        "della",
        "delle",
        "nella",
        "aziende",
    }
)

NON_LATIN_SCRIPT_RE = re.compile(r"[\u0370-\u03ff\u0400-\u04ff]")  # Greek, Cyrillic
DANISH_CHAR_RE = re.compile(r"[æøåÆØÅ]")
FOREIGN_DIACRITIC_RE = re.compile(r"[äöüßÄÖÜñÑ¿¡čřšžěůČŘŠŽĚŮőűŐŰ]")
WORD_TOKEN_RE = re.compile(r"[a-zA-ZæøåÆØÅäöüßÄÖÜéèêëáàâãíìîóòôõúùûñçőű]+")
FOREIGN_LOCALE_URL_RE = re.compile(
    r"(?i)(?:^https?://[^/]+/(?:(?:de|fr|es|it|sv|se|no|nb|nn|nl|fi|pl|cs|sk|el|pt)(?:-[a-z]{2})?)(?:/|$)"
    r"|/(?:norwegian|swedish|german|french|spanish|italian|dutch|finnish|portuguese)(?:/|$))"
)


def classify_paragraph_language(
    text: str,
    *,
    html_lang: str | None = None,
    page_url: str | None = None,
) -> str:
    """
    Classify a clean paragraph into `'da'`, `'en'`, or `'other'`.

    Uses paragraph-level lexical and orthographic features first (preventing mis-tagged
    `<html lang="en">` Danish pages and `<html lang="da">` English pages from polluting
    language-specific NLP preprocessing), and filters out foreign translations (`'other'`).
    """
    if not text or not text.strip():
        return "other"

    if page_url and FOREIGN_LOCALE_URL_RE.search(page_url.strip()):
        return "other"

    norm_html = (html_lang or "unknown").strip().lower().split("-")[0].split("_")[0]

    # Explicit foreign language page (e.g. /de, /it, /el, /sv, /cs, /sk, /nb, /fr, /es)
    if norm_html in FOREIGN_HTML_LANGS:
        return "other"

    if NON_LATIN_SCRIPT_RE.search(text) or re.search(r"[őűŐŰčřšžěůČŘŠŽĚŮ¿¡ß]", text):
        return "other"

    tokens = [tok.lower() for tok in WORD_TOKEN_RE.findall(text)]
    if len(tokens) < 5:
        return "other"

    da_word_hits = sum(1 for tok in tokens if tok in DA_FUNCTION_WORDS)
    en_word_hits = sum(1 for tok in tokens if tok in EN_FUNCTION_WORDS)
    foreign_word_hits = sum(1 for tok in tokens if tok in FOREIGN_STOPWORDS)

    da_chars = len(DANISH_CHAR_RE.findall(text))
    foreign_chars = len(FOREIGN_DIACRITIC_RE.findall(text))

    # Reject paragraphs dominated by German/Swedish/Romance stopwords or diacritics
    if foreign_chars >= 2 and da_chars == 0 and en_word_hits == 0:
        return "other"
    if foreign_word_hits >= 2 and foreign_word_hits >= max(da_word_hits, en_word_hits):
        return "other"
    if foreign_chars >= 3 and foreign_word_hits >= 1 and da_chars == 0:
        return "other"

    # Weighted lexical + orthographic score (`æ/ø/å` in prose is strong Danish evidence,
    # though a single Danish person/city name like 'Søren' or 'København' can appear in English prose)
    da_score = da_word_hits + (1.5 if da_chars >= 1 else 0.0)
    en_score = float(en_word_hits)

    if da_score == 0 and en_score == 0:
        return "other"

    if da_score > en_score:
        return "da" if (da_word_hits >= 1 or da_chars >= 2) else "other"
    if en_score > da_score:
        return "en" if en_word_hits >= 1 else "other"

    # Tie-breaker when lexical scores are equal
    if da_chars > 0:
        return "da"
    if norm_html == "da":
        return "da"
    if norm_html == "en":
        return "en"
    return "other"
