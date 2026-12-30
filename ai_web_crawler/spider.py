from __future__ import annotations

import hashlib
import json
from pathlib import Path
from urllib.parse import urljoin

import scrapy
from scrapy.http import HtmlResponse, Request, TextResponse
from scrapy_playwright.page import PageMethod

from ai_web_crawler.extraction import extract_page, needs_playwright
from ai_web_crawler.input import (
    Company,
    _is_third_party,
    is_non_company_domain,
    load_companies,
    recovery_company_ids,
)
from ai_web_crawler.storage import utc_now
from ai_web_crawler.urls import (
    classify_page_type,
    hostname,
    in_scope,
    is_excluded,
    is_homepage,
    normalize_url,
)


class CompanySpider(scrapy.Spider):
    name = "company_websites"

    def __init__(
        self,
        input_path: str,
        run_directory: str,
        run_id: str,
        max_pages: int = 30,
        max_depth: int = 3,
        recovery_manifest: str | None = None,
        *args,
        **kwargs,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.input_path = Path(input_path).resolve()
        self.run_directory = Path(run_directory).resolve()
        self.run_id = run_id
        self.max_pages = int(max_pages)
        self.max_depth = int(max_depth)
        self.companies = load_companies(self.input_path)
        if recovery_manifest:
            recoverable_ids = recovery_company_ids(recovery_manifest)
            self.companies = [
                company
                for company in self.companies
                if company.company_id in recoverable_ids
            ]
        self.input_hash = hashlib.sha256(self.input_path.read_bytes()).hexdigest()
        self.started_at_utc = utc_now()
        self.crawl_settings = {
            "max_pages": self.max_pages,
            "max_depth": self.max_depth,
            "robots_obey": True,
            "browser_fallback": True,
        }
        self.seen: dict[str, set[str]] = {
            company.company_id: set() for company in self.companies
        }
        self.stored: dict[str, set[str]] = {
            company.company_id: set() for company in self.companies
        }
        self.page_counts: dict[str, int] = {
            company.company_id: 0 for company in self.companies
        }
        self.company_states = {
            company.company_id: {
                "company_id": company.company_id,
                "cvr_number": company.cvr_number,
                "company_name": company.name,
                "source_names": list(company.source_names),
                "source_rows": company.source_rows,
                "source_url": company.source_url,
                "start_url": company.start_url,
                "final_domain": None,
                "robots_allowed": "unknown",
                "crawl_status": "pending",
                "failure_reason": None,
                "pages_discovered": 0,
                "pages_stored": 0,
                "pages_deduplicated": 0,
                "subpages_robots_blocked": 0,
                "http_errors": 0,
                "max_pages_reached": False,
                "started_at_utc": None,
                "finished_at_utc": None,
            }
            for company in self.companies
        }

    async def start(self):
        for company in self.companies:
            state = self.company_states[company.company_id]
            if not company.start_url:
                state["crawl_status"] = "failed"
                state["failure_reason"] = "no_website"
                state["finished_at_utc"] = utc_now()
                continue
            if company.third_party_profile:
                state["crawl_status"] = "failed"
                state["failure_reason"] = "third_party_profile"
                state["finished_at_utc"] = utc_now()
                continue
            if company.invalid_domain:
                state["crawl_status"] = "failed"
                state["failure_reason"] = "invalid_non_company_domain"
                state["finished_at_utc"] = utc_now()
                continue
            state["started_at_utc"] = utc_now()
            yield Request(
                company.start_url,
                callback=self.parse_page,
                errback=self.handle_error,
                dont_filter=True,
                priority=1_000,
                meta={
                    "company_id": company.company_id,
                    "start_url": company.start_url,
                    "crawl_depth": 0,
                    "render_mode": "static",
                    "download_timeout": 30,
                },
            )

    def parse_page(self, response: TextResponse):
        company_id = response.meta["company_id"]
        depth = response.meta.get("crawl_depth", 0)
        state = self.company_states[company_id]
        state["robots_allowed"] = True

        if response.status < 200 or response.status >= 300:
            if depth == 0 and state["final_domain"] is None:
                state["final_domain"] = hostname(response.url) or None
            state["http_errors"] += 1
            if state["pages_stored"] == 0:
                state["failure_reason"] = f"http_{response.status}"
                state["crawl_status"] = "failed"
            state["finished_at_utc"] = utc_now()
            return

        if depth == 0:
            if _is_third_party(response.url) or is_non_company_domain(response.url):
                state["final_domain"] = hostname(response.url) or None
                state["failure_reason"] = "redirected_to_non_company_domain"
                state["crawl_status"] = "failed"
                state["finished_at_utc"] = utc_now()
                return
            state["final_domain"] = hostname(response.url) or None
            scope_url = normalize_url(response.url) or response.meta["start_url"]
        else:
            scope_url = response.meta.get("scope_url") or response.meta["start_url"]

        content_type = response.headers.get("Content-Type", b"").decode(
            "latin-1", errors="ignore"
        )
        if not isinstance(response, HtmlResponse) or (
            "text/html" not in content_type and "application/xhtml+xml" not in content_type
        ):
            if state["pages_stored"] == 0:
                state["failure_reason"] = "non_html"
                state["crawl_status"] = "failed"
            return

        extracted = extract_page(response)
        rendered = response.meta["render_mode"] == "browser"
        if not rendered and needs_playwright(response, extracted):
            retry_meta = {
                "company_id": company_id,
                "start_url": response.meta["start_url"],
                "scope_url": scope_url,
                "crawl_depth": depth,
                "depth": depth,
                "render_mode": "browser",
                "playwright": True,
                "playwright_context": "crawl",
                "download_timeout": 45,
                "playwright_page_methods": [
                    PageMethod("wait_for_timeout", 1_500),
                    PageMethod("wait_for_load_state", "domcontentloaded", timeout=10_000),
                ],
            }
            yield response.request.replace(
                callback=self.parse_page,
                errback=self.handle_error,
                dont_filter=True,
                priority=response.request.priority + 50,
                meta=retry_meta,
            )
            return

        normalized_response_url = normalize_url(response.url)
        if not normalized_response_url:
            return
        if self.page_counts[company_id] >= self.max_pages:
            state["max_pages_reached"] = True
            state["crawl_status"] = "completed"
            return
        self.seen[company_id].add(normalized_response_url)
        if normalized_response_url not in self.stored[company_id]:
            self.stored[company_id].add(normalized_response_url)
            state["failure_reason"] = None
            yield self._page_item(
                response=response,
                extracted=extracted,
                page_url=normalized_response_url,
            )

        if self.page_counts[company_id] >= self.max_pages:
            state["pages_stored"] = self.page_counts[company_id]
            state["max_pages_reached"] = True
            state["crawl_status"] = "completed"
            state["finished_at_utc"] = utc_now()
            return
        yield from self._discover_links(response, extracted.links, company_id, scope_url)
        state["pages_stored"] = self.page_counts[company_id]
        state["max_pages_reached"] = self.page_counts[company_id] >= self.max_pages
        state["crawl_status"] = "completed"
        state["finished_at_utc"] = utc_now()

    def _discover_links(
        self,
        response: TextResponse,
        links: list[tuple[str, str]],
        company_id: str,
        scope_url: str,
    ) -> None:
        start_url = response.meta["start_url"]
        depth = response.meta.get("crawl_depth", 0)
        state = self.company_states[company_id]
        if depth >= self.max_depth:
            return
        for raw_url, anchor_text in links:
            url = normalize_url(raw_url, response.url)
            if (
                not url
                or not in_scope(url, scope_url)
                or is_excluded(url)
                or url in self.seen[company_id]
            ):
                continue
            if len(self.seen[company_id]) >= self.max_pages:
                break
            self.seen[company_id].add(url)
            state["pages_discovered"] += 1
            _, priority = classify_page_type(url, anchor_text)
            yield Request(
                url,
                callback=self.parse_page,
                errback=self.handle_error,
                dont_filter=True,
                priority=priority,
                meta={
                    "company_id": company_id,
                    "start_url": start_url,
                    "scope_url": scope_url,
                    "crawl_depth": depth + 1,
                    "render_mode": "static",
                    "download_timeout": 30,
                },
            )

    def _page_item(self, response: TextResponse, extracted, page_url: str) -> dict:
        company_id = response.meta["company_id"]
        page_type, priority = classify_page_type(
            page_url,
            title=extracted.title or "",
            headings=extracted.headings,
            body_text=extracted.visible_text,
        )
        if is_homepage(page_url):
            page_type = "home"
            priority = 1_000
        self.page_counts[company_id] += 1
        self.company_states[company_id]["pages_stored"] = self.page_counts[company_id]
        return {
            "_kind": "page",
            "company_id": company_id,
            "url": page_url,
            "source_url": response.request.url,
            "canonical_url": (
                urljoin(page_url, extracted.canonical_url)
                if extracted.canonical_url
                else None
            ),
            "page_type": page_type,
            "priority": priority,
            "depth": response.meta.get("crawl_depth", 0),
            "title": extracted.title,
            "meta_description": extracted.meta_description,
            "headings": extracted.headings,
            "visible_text": extracted.visible_text,
            "open_graph_title": extracted.open_graph_title,
            "open_graph_description": extracted.open_graph_description,
            "structured_data": extracted.structured_data,
            "language": extracted.language,
            "http_status": response.status,
            "content_type": response.headers.get("Content-Type", b"").decode(
                "latin-1", errors="ignore"
            ),
            "render_mode": response.meta["render_mode"],
            "robots_allowed": True,
            "crawl_timestamp_utc": utc_now(),
            "duplicate_of": None,
            "error_code": None,
            "_raw_html": response.body,
            "_response_headers": {
                key.decode("latin-1"): ", ".join(
                    value.decode("latin-1", errors="replace") for value in values
                )
                for key, values in response.headers.items()
            },
            "_redirect_chain": response.meta.get("redirect_urls", []),
            "_retry_count": response.meta.get("retry_times", 0),
        }

    def record_deduplicated_page(self, company_id: str) -> None:
        if self.page_counts.get(company_id, 0) > 0:
            self.page_counts[company_id] -= 1
        state = self.company_states[company_id]
        state["pages_stored"] = self.page_counts[company_id]
        state["pages_deduplicated"] += 1

    def handle_error(self, failure) -> None:
        request = failure.request
        company_id = request.meta["company_id"]
        depth = request.meta.get("crawl_depth", 0)
        state = self.company_states[company_id]
        message = failure.getErrorMessage()
        is_robots = "robots.txt" in message.lower()

        if is_robots:
            if depth == 0 and state["pages_stored"] == 0:
                state["robots_allowed"] = False
                state["failure_reason"] = "Forbidden by robots.txt"
                state["crawl_status"] = "failed"
            else:
                state["subpages_robots_blocked"] += 1
        else:
            state["http_errors"] += 1
            if state["pages_stored"] == 0:
                state["failure_reason"] = message
                state["crawl_status"] = "failed"

        state["finished_at_utc"] = utc_now()
        self.logger.warning(
            "Crawl error for %s (%s, depth=%d): %s",
            state["company_name"],
            request.url,
            depth,
            message,
        )

    def company_manifest(self, company_id: str) -> dict:
        state = dict(self.company_states[company_id])
        if state["crawl_status"] == "pending":
            state["crawl_status"] = "failed"
            state["failure_reason"] = "not_started"
        elif state["pages_stored"] > 0:
            state["failure_reason"] = None
            state["max_pages_reached"] = state["pages_stored"] >= self.max_pages
            state["crawl_status"] = "completed"
        else:
            state["crawl_status"] = "failed"
        if state["finished_at_utc"] is None:
            state["finished_at_utc"] = utc_now()
        return state

