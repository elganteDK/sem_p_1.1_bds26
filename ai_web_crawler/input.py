from __future__ import annotations

import csv
import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlsplit

from ai_web_crawler.urls import normalize_url


THIRD_PARTY_HOSTS = {
    "facebook.com",
    "github.com",
    "instagram.com",
    "linkedin.com",
    "notion.site",
    "thehub.io",
    "twitter.com",
    "x.com",
}

WEBMAIL_AND_NON_COMPANY_HOSTS = {
    "afternic.com",
    "aol.com",
    "au.dk",
    "aau.dk",
    "bodis.com",
    "cbs.dk",
    "cbsstudents.dk",
    "cybercity.dk",
    "dan.com",
    "dandomain.dk",
    "dbmail.dk",
    "dtu.dk",
    "dukamail.dk",
    "fastmail.com",
    "gmail.com",
    "gmx.com",
    "gvdnet.dk",
    "hey.com",
    "hotmail.com",
    "hotmail.dk",
    "hugedomains.com",
    "icloud.com",
    "inbox.eu",
    "itu.dk",
    "jubii.dk",
    "ku.dk",
    "live.com",
    "live.dk",
    "mail.dk",
    "mail.tele.dk",
    "me.com",
    "msn.com",
    "outlook.com",
    "outlook.dk",
    "parkingcrew.net",
    "post.tele.dk",
    "privat.dk",
    "proton.me",
    "protonmail.com",
    "regionh.dk",
    "ruc.dk",
    "sdu.dk",
    "sedo.com",
    "stofanet.dk",
    "tdcadsl.dk",
    "teliamail.dk",
    "webspeed.dk",
    "yahoo.co.uk",
    "yahoo.com",
    "yahoo.dk",
    "youmail.dk",
    "zoho.com",
}

HOLDING_NAME_PATTERN = re.compile(r"\bholding(?:s|selskab|selskabet)?\b", re.IGNORECASE)
HOLDING_INDUSTRY_PREFIXES = ("6420", "6421")


@dataclass(frozen=True)
class Company:
    company_id: str
    cvr_number: str | None
    name: str
    source_url: str
    start_url: str | None
    third_party_profile: bool
    invalid_domain: bool = False
    source_names: tuple[str, ...] = ()
    source_rows: int = 1


def _company_id(cvr_number: str | None, name: str, website: str) -> str:
    if cvr_number:
        return cvr_number
    hostname = urlsplit(website).hostname or ""
    value = f"{name.strip().lower()}|{hostname.lower()}"
    return hashlib.sha256(value.encode("utf-8")).hexdigest()[:16]


def _matches_host_set(url: str, hosts: set[str]) -> bool:
    hostname = (urlsplit(url).hostname or "").lower().removeprefix("www.")
    return any(hostname == host or hostname.endswith(f".{host}") for host in hosts)


def _is_third_party(url: str) -> bool:
    return _matches_host_set(url, THIRD_PARTY_HOSTS)


def is_non_company_domain(url: str) -> bool:
    return _matches_host_set(url, WEBMAIL_AND_NON_COMPANY_HOSTS)


def is_holding_company(name: str | None, industry: str | None = None) -> bool:
    clean_name = (name or "").strip()
    clean_industry = (industry or "").strip()
    industry_lower = clean_industry.lower()
    if clean_industry.startswith(HOLDING_INDUSTRY_PREFIXES) or "holdingselskab" in industry_lower:
        return True
    return bool(HOLDING_NAME_PATTERN.search(clean_name))


def load_companies(
    path: str | Path,
    *,
    exclude_holdings: bool = True,
) -> list[Company]:
    input_path = Path(path)
    with input_path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        required = {"CVR-nummer", "Navn", "Website"}
        missing = required.difference(reader.fieldnames or ())
        if missing:
            raise ValueError(f"Missing required CSV columns: {', '.join(sorted(missing))}")

        grouped: dict[str, list[Company]] = {}
        for row in reader:
            raw_cvr = (row.get("CVR-nummer") or "").strip()
            raw_name = (row.get("Navn") or "").strip()
            source_url = (row.get("Website") or "").strip()
            industry = (row.get("Hovedbranche") or "").strip()

            if not raw_cvr and not raw_name and not source_url:
                continue
            if exclude_holdings and is_holding_company(raw_name, industry):
                continue

            normalized = normalize_url(source_url) if source_url else None
            cvr_number = raw_cvr or None
            name = raw_name or "Unknown company"
            third_party = bool(normalized and _is_third_party(normalized))
            invalid_domain = bool(normalized and is_non_company_domain(normalized))
            company = Company(
                company_id=_company_id(cvr_number, name, normalized or source_url),
                cvr_number=cvr_number,
                name=name,
                source_url=source_url,
                start_url=normalized,
                third_party_profile=third_party,
                invalid_domain=invalid_domain,
                source_names=(name,),
            )
            grouped.setdefault(company.company_id, []).append(company)

    companies: list[Company] = []
    for company_id, variants in grouped.items():
        preferred = next(
            (
                company
                for company in variants
                if company.start_url
                and not company.third_party_profile
                and not company.invalid_domain
            ),
            next(
                (
                    company
                    for company in variants
                    if company.start_url and not company.invalid_domain
                ),
                next((company for company in variants if company.start_url), variants[0]),
            ),
        )
        companies.append(
            Company(
                company_id=company_id,
                cvr_number=preferred.cvr_number,
                name=preferred.name,
                source_url=preferred.source_url,
                start_url=preferred.start_url,
                third_party_profile=preferred.third_party_profile,
                invalid_domain=preferred.invalid_domain,
                source_names=tuple(dict.fromkeys(c.name for c in variants)),
                source_rows=len(variants),
            )
        )
    return companies


PERMANENT_FAILURES = {
    "invalid_non_company_domain",
    "no_website",
    "non_html",
    "third_party_profile",
    "http_400",
    "http_401",
    "http_403",
    "http_404",
    "http_410",
    "http_451",
}


def recovery_company_ids(manifest_path: str | Path) -> set[str]:
    path = Path(manifest_path)
    records = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(records, list):
        raise ValueError("Recovery manifest must contain a JSON array")

    recoverable: set[str] = set()
    for record in records:
        reason = str(record.get("failure_reason") or "")
        status = str(record.get("crawl_status") or "")
        company_id = str(record.get("company_id") or "")
        if (
            company_id
            and status in {"failed", "partial"}
            and reason not in PERMANENT_FAILURES
            and "robots.txt" not in reason
            and "DNS lookup failed" not in reason
            and "CERT_" not in reason
        ):
            recoverable.add(company_id)
    return recoverable

