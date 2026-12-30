from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from itemadapter import ItemAdapter


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


class JsonStorage:
    def __init__(self, run_directory: str | Path) -> None:
        self.run_directory = Path(run_directory)
        self.raw_directory = self.run_directory / "raw"
        self.metadata_directory = self.run_directory / "metadata"
        if self.run_directory.exists():
            raise FileExistsError(
                f"Run directory already exists: {self.run_directory}. Choose another --run-id."
            )
        self.raw_directory.mkdir(parents=True)
        self.metadata_directory.mkdir(parents=True)
        self.pages_path = self.run_directory / "pages.jsonl"
        self._pages_handle = self.pages_path.open("w", encoding="utf-8")
        self._stored_hashes: set[tuple[str, str]] = set()
        self.stats: dict[str, int] = {
            "pages_discovered": 0,
            "pages_stored": 0,
            "pages_rendered": 0,
            "pages_deduplicated": 0,
            "http_errors": 0,
        }

    @staticmethod
    def _json_bytes(value: Any) -> bytes:
        return json.dumps(
            value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
        ).encode("utf-8")

    def store_page(self, raw_item: dict) -> bool:
        item = dict(ItemAdapter(raw_item))
        item.pop("_kind", None)
        raw_html = item.pop("_raw_html")
        response_headers = item.pop("_response_headers", {})
        redirect_chain = item.pop("_redirect_chain", [])
        retry_count = item.pop("_retry_count", 0)
        raw_hash = hashlib.sha256(raw_html).hexdigest()
        visible_text = item.get("visible_text", "")
        text_hash = hashlib.sha256(visible_text.encode("utf-8")).hexdigest()
        company_id = item["company_id"]
        # Never collapse distinct URLs into a single record just because visible_text is empty
        dedup_token = text_hash if visible_text.strip() else f"empty:{raw_hash}"
        duplicate_key = (company_id, dedup_token)

        if duplicate_key in self._stored_hashes:
            self.stats["pages_deduplicated"] += 1
            return False
        self._stored_hashes.add(duplicate_key)

        item["raw_hash"] = raw_hash
        item["text_hash"] = text_hash
        item["duplicate_of"] = None

        company_raw_dir = self.raw_directory / company_id
        company_metadata_dir = self.metadata_directory / company_id
        company_raw_dir.mkdir(parents=True, exist_ok=True)
        company_metadata_dir.mkdir(parents=True, exist_ok=True)
        raw_path = company_raw_dir / f"{raw_hash}.html"
        if not raw_path.exists():
            raw_path.write_bytes(raw_html)

        metadata = {
            "company_id": company_id,
            "crawl_timestamp_utc": item["crawl_timestamp_utc"],
            "url": item["url"],
            "redirect_chain": redirect_chain,
            "response_headers": response_headers,
            "render_mode": item["render_mode"],
            "retry_count": retry_count,
            "raw_path": str(raw_path.relative_to(self.run_directory)),
            "raw_hash": raw_hash,
        }
        (company_metadata_dir / f"{raw_hash}.json").write_bytes(self._json_bytes(metadata))
        self._pages_handle.write(
            self._json_bytes(item).decode("utf-8") + "\n"
        )
        self._pages_handle.flush()
        self.stats["pages_stored"] += 1
        if item["render_mode"] == "browser":
            self.stats["pages_rendered"] += 1
        return True

    def finish(self, companies: list[dict], report: dict[str, Any]) -> None:
        self._pages_handle.close()
        (self.run_directory / "company_manifest.json").write_bytes(
            self._json_bytes(companies)
        )
        report = {**report, **self.stats, "finished_at_utc": utc_now()}
        (self.run_directory / "crawl_report.json").write_bytes(self._json_bytes(report))


class JsonStoragePipeline:
    @classmethod
    def from_crawler(cls, crawler):
        pipeline = cls()
        pipeline.crawler = crawler
        return pipeline

    def open_spider(self) -> None:
        self.storage = JsonStorage(self.crawler.spider.run_directory)

    def process_item(self, item):
        if item.get("_kind") != "page":
            return item
        stored = self.storage.store_page(item)
        if not stored and hasattr(self.crawler.spider, "record_deduplicated_page"):
            self.crawler.spider.record_deduplicated_page(item["company_id"])
        return item

    def close_spider(self) -> None:
        spider = self.crawler.spider
        self.storage.stats["pages_discovered"] = sum(
            company["pages_discovered"] for company in spider.company_states.values()
        )
        self.storage.stats["http_errors"] = sum(
            company["http_errors"] for company in spider.company_states.values()
        )
        self.storage.finish(
            [spider.company_manifest(company_id) for company_id in spider.company_states],
            {
                "input_path": str(spider.input_path),
                "input_hash": spider.input_hash,
                "run_id": spider.run_id,
                "started_at_utc": spider.started_at_utc,
                "companies_total": len(spider.company_states),
                "settings": spider.crawl_settings,
            },
        )
