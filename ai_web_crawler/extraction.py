from __future__ import annotations

import json
import re
from dataclasses import dataclass
from html import unescape
from urllib.parse import urljoin

from scrapy.http import TextResponse


MEANINGFUL_TEXT_LIMIT = 200
JAVASCRIPT_SHELL_MARKERS = (
    'id="__next"',
    'id="root"',
    'id="app"',
    "data-reactroot",
    "ng-version",
    "__nuxt__",
)


@dataclass(frozen=True)
class ExtractedPage:
    title: str | None
    meta_description: str | None
    headings: list[str]
    visible_text: str
    language: str
    canonical_url: str | None
    links: list[tuple[str, str]]
    open_graph_title: str | None
    open_graph_description: str | None
    structured_data: list[dict]


def _clean(value: str | None) -> str | None:
    if not value:
        return None
    cleaned = re.sub(r"\s+", " ", unescape(value)).strip()
    return cleaned or None


def _text_from_nodes(nodes: list) -> str:
    lines = [_clean(node) for node in nodes if _clean(node)]
    unique_lines: list[str] = []
    previous: str | None = None
    for line in lines:
        if line and line != previous:
            unique_lines.append(line)
            previous = line
    return "\n".join(unique_lines)


EXCLUDED_TAGS = frozenset({"script", "style", "nav", "footer", "svg", "form", "noscript"})


def _extract_text_from_root(root) -> str:
    root_el = getattr(root, "root", None)
    if root_el is None:
        return ""

    # Precompute ancestors of any <main>/<article> inside root (only relevant when root is <body>)
    protected: set = {root_el}
    for landmark in root_el.xpath(".//main | .//article"):
        cur = landmark
        while cur is not None and cur not in protected:
            protected.add(cur)
            cur = cur.getparent()

    chunks: list[str] = []

    def _walk(el) -> None:
        tag = el.tag if isinstance(el.tag, str) else ""
        tag_lower = tag.lower()
        if tag_lower in EXCLUDED_TAGS:
            return
        if "hidden" in el.attrib:
            return
        if el not in protected:
            cls = (el.attrib.get("class") or "").lower()
            if "cookie" in cls:
                return

        if el.text:
            chunks.append(el.text)
        for child in el:
            if isinstance(child.tag, str):
                _walk(child)
            if child.tail:
                chunks.append(child.tail)

    _walk(root_el)
    return _text_from_nodes(chunks)


def extract_page(response: TextResponse) -> ExtractedPage:
    candidates = [
        *response.xpath("//main[not(@hidden)]")[:1],
        *response.xpath("//article[not(@hidden)]")[:1],
        *response.xpath("//body")[:1],
    ]
    root = response
    text = ""
    for candidate in candidates:
        root = candidate
        text = _extract_text_from_root(candidate)
        if text:
            break

    language = (
        response.xpath("normalize-space(/html/@lang)").get()
        or response.headers.get("Content-Language", b"").decode("latin-1", errors="ignore")
        or "unknown"
    )
    language = language.lower().split("-")[0].strip() or "unknown"

    links: list[tuple[str, str]] = []
    for anchor in response.xpath("//a[@href and not(ancestor::footer)]"):
        href = anchor.xpath("@href").get()
        anchor_text = _clean(" ".join(anchor.xpath(".//text()").getall()))
        if href:
            links.append((urljoin(response.url, href), anchor_text or ""))

    structured_data: list[dict] = []
    for raw in response.xpath('//script[@type="application/ld+json"]/text()').getall():
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, dict):
            structured_data.append(parsed)
        elif isinstance(parsed, list):
            structured_data.extend(value for value in parsed if isinstance(value, dict))

    return ExtractedPage(
        title=_clean(response.xpath("normalize-space(//title)").get()),
        meta_description=_clean(
            response.xpath('//meta[@name="description"]/@content').get()
        ),
        headings=[
            value
            for value in (_clean(node) for node in root.xpath(".//h1 | .//h2 | .//h3").xpath("string()").getall())
            if value
        ],
        visible_text=text,
        language=language,
        canonical_url=_clean(response.xpath('//link[@rel="canonical"]/@href').get()),
        links=links,
        open_graph_title=_clean(
            response.xpath('//meta[@property="og:title"]/@content').get()
        ),
        open_graph_description=_clean(
            response.xpath('//meta[@property="og:description"]/@content').get()
        ),
        structured_data=structured_data,
    )


def needs_playwright(response: TextResponse, page: ExtractedPage) -> bool:
    html = response.text.lower()
    if len(page.visible_text) < MEANINGFUL_TEXT_LIMIT:
        return True
    marker_count = sum(marker in html for marker in JAVASCRIPT_SHELL_MARKERS)
    return marker_count >= 1 and len(page.visible_text) < 500

