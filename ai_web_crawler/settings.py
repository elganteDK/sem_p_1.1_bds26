BOT_NAME = "ai_web_crawler"

SPIDER_MODULES = ["ai_web_crawler.spider"]
NEWSPIDER_MODULE = "ai_web_crawler.spider"

ROBOTSTXT_OBEY = True
USER_AGENT = "AIWebsiteResearchCrawler/1.0 (+research crawler)"

CONCURRENT_REQUESTS = 4
CONCURRENT_REQUESTS_PER_DOMAIN = 1
DOWNLOAD_DELAY = 2.0
RANDOMIZE_DOWNLOAD_DELAY = True
DOWNLOAD_TIMEOUT = 30
DOWNLOAD_MAXSIZE = 10_485_760
DOWNLOAD_WARNSIZE = 5_242_880
RESPONSE_MAX_ACTIVE_SIZE = 100_000_000
COOKIES_ENABLED = False
REDIRECT_MAX_TIMES = 5

AUTOTHROTTLE_ENABLED = True
AUTOTHROTTLE_START_DELAY = 2.0
AUTOTHROTTLE_MAX_DELAY = 15.0
AUTOTHROTTLE_TARGET_CONCURRENCY = 1.0

RETRY_ENABLED = True
RETRY_TIMES = 3
RETRY_HTTP_CODES = [408, 429, 500, 502, 503, 504]
HTTPERROR_ALLOW_ALL = True

DEPTH_LIMIT = 100
TELNETCONSOLE_ENABLED = False
REMOTE_CONTROL_ENABLED = False
DEFAULT_REQUEST_HEADERS = {
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "da,en;q=0.9",
}

DOWNLOAD_HANDLERS = {
    "http": "scrapy_playwright.handler.ScrapyPlaywrightDownloadHandler",
    "https": "scrapy_playwright.handler.ScrapyPlaywrightDownloadHandler",
}
TWISTED_REACTOR = "twisted.internet.asyncioreactor.AsyncioSelectorReactor"
PLAYWRIGHT_BROWSER_TYPE = "chromium"
PLAYWRIGHT_LAUNCH_OPTIONS = {"headless": True}
PLAYWRIGHT_DEFAULT_NAVIGATION_TIMEOUT = 25_000
PLAYWRIGHT_MAX_PAGES_PER_CONTEXT = 4

ITEM_PIPELINES = {
    "ai_web_crawler.storage.JsonStoragePipeline": 300,
}

LOG_LEVEL = "INFO"
LOG_ENABLED = True
