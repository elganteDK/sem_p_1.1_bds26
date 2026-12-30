from __future__ import annotations

import re
import unicodedata
from urllib.parse import parse_qsl, urlencode, urljoin, urlsplit, urlunsplit


TRACKING_PARAMETERS = {
    "fbclid",
    "gclid",
    "mc_cid",
    "mc_eid",
    "ref",
    "utm_campaign",
    "utm_content",
    "utm_medium",
    "utm_source",
    "utm_term",
}

EXCLUDED_PATTERNS = re.compile(
    r"(?i)(?:"
    r"/(?:login|log-in|sign-in|signin|sign-up|signup|register|auth|authentication|"
    r"account|dashboard|settings|profile|checkout|cart|basket|booking|bookings|lander|"
    r"privacy|privatliv|cookie|terms|conditions|vilkaar|vilkår|career|careers|jobs|"
    r"ledige-stillinger|press|news|blog|events|calendar|search|tag|author|legal)/?"
    r"|(?:\.pdf|\.zip|\.docx?|\.xlsx?|\.png|\.jpe?g|\.gif|\.svg|\.webp|\.mp4|\.mp3)$"
    r")"
)

APP_SUBDOMAIN_PREFIXES = {
    "app",
    "auth",
    "docs",
    "help",
    "login",
    "my",
    "portal",
    "signin",
    "signup",
    "status",
    "support",
    "tenant",
}

PAGE_PATTERNS: tuple[tuple[str, int, re.Pattern[str]], ...] = (
    (
        "solution",
        900,
        re.compile(
            r"(?i)(^|[/\-_\s])(product|products|platform|solution|solutions|software|technology|"
            r"ai|produkt|produkter|platform|losning|losninger|løsning|løsninger|teknologi)"
            r"([/\-_\s]|$)"
        ),
    ),
    (
        "service",
        850,
        re.compile(
            r"(?i)(^|[/\-_\s])(service|services|consulting|what-we-do|industries|ydelse|ydelser|"
            r"raadgivning|rådgivning|konsulentydelser|brancher)"
            r"([/\-_\s]|$)"
        ),
    ),
    (
        "case",
        700,
        re.compile(
            r"(?i)(^|[/\-_\s])(case|cases|use-case|use-cases|customer|customers|kunde|kunder|"
            r"kundecase|kundecases)([/\-_\s]|$)"
        ),
    ),
    (
        "about",
        600,
        re.compile(
            r"(?i)(^|[/\-_\s])(about|company|who-we-are|team|om-os|virksomhed|virksomheden|"
            r"medarbejder|medarbejdere)([/\-_\s]|$)"
        ),
    ),
)

CONTENT_PAGE_PATTERNS: tuple[tuple[str, int, re.Pattern[str]], ...] = (
    (
        "solution",
        900,
        re.compile(
            r"(?i)(^|[/\-_\s])(product|products|platform|solution|solutions|software|technology|"
            r"produkt|produkter|platform|losning|losninger|løsning|løsninger|teknologi)"
            r"([/\-_\s]|$)"
        ),
    ),
    *PAGE_PATTERNS[1:],
)


def normalize_url(value: str, base_url: str | None = None) -> str | None:
    value = value.strip()
    if not value or value.startswith(("mailto:", "tel:", "javascript:", "data:")):
        return None
    absolute = urljoin(base_url, value) if base_url else value
    if not absolute.startswith(("http://", "https://")):
        return None
    parts = urlsplit(absolute)
    if not parts.hostname:
        return None
    hostname = parts.hostname.lower()
    try:
        port = parts.port
    except ValueError:
        return None
    netloc = hostname
    if port and not (
        (parts.scheme == "http" and port == 80) or (parts.scheme == "https" and port == 443)
    ):
        netloc = f"{netloc}:{port}"
    query = [
        (key, value)
        for key, value in parse_qsl(parts.query, keep_blank_values=True)
        if key.lower() not in TRACKING_PARAMETERS
    ]
    path = re.sub(r"/{2,}", "/", parts.path or "/")
    if len(path) > 1:
        path = path.rstrip("/")
    return urlunsplit((parts.scheme.lower(), netloc, path, urlencode(query), ""))


def hostname(url: str) -> str:
    return (urlsplit(url).hostname or "").lower()


def in_scope(url: str, start_url: str) -> bool:
    candidate_host = hostname(url)
    start_host = hostname(start_url).removeprefix("www.")
    candidate_host_without_www = candidate_host.removeprefix("www.")
    if not candidate_host or not start_host:
        return False
    if candidate_host_without_www == start_host:
        return True
    if not candidate_host_without_www.endswith(f".{start_host}"):
        return False
    prefix = candidate_host_without_www[: -(len(start_host) + 1)].split(".")
    return not bool(set(prefix) & APP_SUBDOMAIN_PREFIXES)


def is_excluded(url: str) -> bool:
    path = urlsplit(url).path
    return bool(EXCLUDED_PATTERNS.search(path))


def _comparison_text(value: str) -> str:
    normalized = unicodedata.normalize("NFKD", value)
    normalized = "".join(char for char in normalized if not unicodedata.combining(char))
    return normalized.lower().replace("æ", "ae").replace("ø", "o").replace("å", "a")


def classify_page_type(
    url: str,
    link_text: str = "",
    title: str = "",
    headings: list[str] | None = None,
    body_text: str = "",
) -> tuple[str, int]:
    url_text = _comparison_text(f"{urlsplit(url).path} {link_text} {title}")
    content_text = _comparison_text(
        " ".join(headings or []) + " " + body_text[:2_000]
    )
    if not f"{url_text} {content_text}".strip("/ "):
        return "home", 1_000
    for page_type, priority, pattern in PAGE_PATTERNS:
        if pattern.search(url_text):
            return page_type, priority
    for page_type, priority, pattern in CONTENT_PAGE_PATTERNS:
        if pattern.search(content_text):
            return page_type, priority
    return "other", 100


def is_homepage(url: str) -> bool:
    return urlsplit(url).path in {"", "/"} and not urlsplit(url).query

