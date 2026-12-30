from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path

from scrapy.crawler import CrawlerProcess
from scrapy.utils.project import get_project_settings

from ai_web_crawler.spider import CompanySpider
from ai_web_crawler.storage import JsonStoragePipeline


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Crawl company websites with Scrapy and Playwright fallback."
    )
    parser.add_argument("--input", default="data/ai_web.csv", help="Input website CSV")
    parser.add_argument(
        "--output", default="data/scraping", help="Parent directory for crawl runs"
    )
    parser.add_argument(
        "--run-id",
        default=datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"),
        help="Unique run directory name",
    )
    parser.add_argument("--max-pages", type=int, default=30)
    parser.add_argument("--max-depth", type=int, default=3)
    parser.add_argument("--delay", type=float, default=2.0)
    parser.add_argument("--concurrent-requests", type=int, default=None)
    parser.add_argument("--download-timeout", type=int, default=None)
    parser.add_argument("--retry-times", type=int, default=None)
    parser.add_argument("--log-level", default="INFO")
    parser.add_argument(
        "--recovery-manifest",
        help="Prior run company_manifest.json; retries only transient failed/partial companies",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    input_path = Path(args.input).resolve()
    if not input_path.is_file():
        raise SystemExit(f"Input CSV does not exist: {input_path}")
    run_directory = Path(args.output).resolve() / args.run_id
    settings = get_project_settings()
    settings.setmodule("ai_web_crawler.settings")
    settings.set("DOWNLOAD_DELAY", args.delay)
    if args.concurrent_requests is not None:
        settings.set("CONCURRENT_REQUESTS", args.concurrent_requests)
    if args.download_timeout is not None:
        settings.set("DOWNLOAD_TIMEOUT", args.download_timeout)
    if args.retry_times is not None:
        settings.set("RETRY_TIMES", args.retry_times)
    settings.set("LOG_LEVEL", args.log_level.upper())
    # Scrapy request depth also counts Playwright retries. Logical depth is enforced by
    # CompanySpider using crawl_depth, so avoid rejecting valid rendered links here.
    settings.set("DEPTH_LIMIT", 100)

    process = CrawlerProcess(settings)
    process.crawl(
        CompanySpider,
        input_path=str(input_path),
        run_directory=str(run_directory),
        run_id=args.run_id,
        max_pages=args.max_pages,
        max_depth=args.max_depth,
        recovery_manifest=args.recovery_manifest,
    )
    process.start()


if __name__ == "__main__":
    main()

