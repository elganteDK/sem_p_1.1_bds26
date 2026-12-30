from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path
from typing import Any

import pandas as pd

from ai_web_crawler.input import (
    THIRD_PARTY_HOSTS,
    WEBMAIL_AND_NON_COMPANY_HOSTS,
    is_holding_company,
)

EMAIL_REGEX = re.compile(r"^[^@\s]+@([a-z0-9.-]+\.[a-z]{2,})$", re.IGNORECASE)
BANKRUPT_OR_LIQUIDATION_RE = re.compile(
    r"\b(under\s+konkurs|under\s+tvangsopløsning|under\s+likvidation|konkursbo|opløst)\b",
    re.IGNORECASE,
)


def is_bankrupt_or_liquidation(name: str) -> bool:
    return bool(BANKRUPT_OR_LIQUIDATION_RE.search(name or ""))


def is_greenland_or_faroe_postal(postal: str) -> bool:
    digits = re.sub(r"\D", "", postal or "")
    if not digits:
        return False
    code = int(digits)
    return (100 <= code <= 999) or (3900 <= code <= 3999)

OUTPUT_COLUMNS = [
    "CVR-nummer",
    "Startdato",
    "Ophørsdato",
    "Navn",
    "Adresse",
    "Postnr.",
    "By",
    "Virksomhedsform",
    "Hovedbranche",
    "Telefonnr",
    "Email",
    "Website",
    "Focus Area",
    "derived_domain",
    "domain_company_count",
    "is_primary_for_domain",
    "in_run1_ai_web",
    "Reklamebeskyttet",
    "source_file",
]


def _clean_str(val: Any) -> str:
    if pd.isna(val):
        return ""
    return str(val).strip()


def _matches_host_set(domain: str, hosts: set[str]) -> bool:
    host = domain.lower().removeprefix("www.")
    return any(host == h or host.endswith(f".{h}") for h in hosts)


def _extract_domain(email: str) -> str | None:
    candidate = email.strip().lower()
    if not candidate:
        return None
    # Handle occasional multiple emails separated by comma/semicolon
    candidate = re.split(r"[;,]", candidate)[0].strip()
    match = EMAIL_REGEX.match(candidate)
    if not match:
        return None
    domain = match.group(1).lower().strip(".")
    if ".." in domain:
        return None
    return domain


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_run2_seed(
    raw_dir: Path,
    run1_csv: Path,
    output_csv: Path,
    excluded_csv: Path,
    summary_json: Path,
) -> dict[str, Any]:
    files = sorted(raw_dir.glob("*.xlsx"))
    if not files:
        raise FileNotFoundError(f"No .xlsx files found in {raw_dir}")

    dfs: list[pd.DataFrame] = []
    file_counts: dict[str, int] = {}
    for path in files:
        df = pd.read_excel(path, dtype=str)
        df = df.copy()
        df["source_file"] = path.name
        file_counts[path.name] = len(df)
        dfs.append(df)

    raw_df = pd.concat(dfs, ignore_index=True)
    raw_rows = len(raw_df)

    # Normalize CVR column name
    if "CVR-nummer/REG-nummer" in raw_df.columns:
        raw_df["CVR-nummer"] = raw_df["CVR-nummer/REG-nummer"].map(_clean_str)
    elif "CVR-nummer" in raw_df.columns:
        raw_df["CVR-nummer"] = raw_df["CVR-nummer"].map(_clean_str)
    else:
        raise ValueError(f"Missing CVR column in {raw_dir}. Found: {list(raw_df.columns)}")

    for col in [
        "Startdato",
        "Ophørsdato",
        "Navn",
        "Adresse",
        "Postnr.",
        "By",
        "Virksomhedsform",
        "Hovedbranche",
        "Telefonnr",
        "Email",
        "Reklamebeskyttet",
    ]:
        if col in raw_df.columns:
            raw_df[col] = raw_df[col].map(_clean_str)
        else:
            raw_df[col] = ""

    # Deduplicate by CVR-nummer (keep first occurrence in sorted file order)
    dedup_df = raw_df.drop_duplicates(subset=["CVR-nummer"], keep="first").copy()
    duplicate_rows_dropped = raw_rows - len(dedup_df)

    # Load Run 1 CVRs for overlap flagging (do not drop silently)
    run1_cvrs: set[str] = set()
    if run1_csv.exists():
        r1 = pd.read_csv(run1_csv, dtype=str)
        if "CVR-nummer" in r1.columns:
            run1_cvrs = {v for v in r1["CVR-nummer"].map(_clean_str) if v}

    kept_rows: list[dict[str, Any]] = []
    excluded_rows: list[dict[str, Any]] = []
    exclusion_counts: dict[str, int] = {}

    def exclude(row: dict[str, Any], reason: str) -> None:
        exclusion_counts[reason] = exclusion_counts.get(reason, 0) + 1
        out = dict(row)
        out["exclusion_reason"] = reason
        excluded_rows.append(out)

    for rec in dedup_df.to_dict(orient="records"):
        cvr = rec["CVR-nummer"]
        name = rec["Navn"]
        industry = rec["Hovedbranche"]
        closed = rec["Ophørsdato"]
        email = rec["Email"]

        if not cvr:
            exclude(rec, "missing_cvr")
            continue
        if closed:
            exclude(rec, "closed_company")
            continue
        if is_bankrupt_or_liquidation(name):
            exclude(rec, "bankrupt_or_liquidation")
            continue
        if is_greenland_or_faroe_postal(rec.get("Postnr.", "")):
            exclude(rec, "non_mainland_dk_postal")
            continue
        if is_holding_company(name, industry):
            exclude(rec, "holding_company")
            continue
        if not email:
            exclude(rec, "missing_email")
            continue

        domain = _extract_domain(email)
        if not domain:
            exclude(rec, "invalid_email_domain")
            continue
        if _matches_host_set(domain, WEBMAIL_AND_NON_COMPANY_HOSTS):
            exclude(rec, "webmail_or_non_company_domain")
            continue
        if _matches_host_set(domain, THIRD_PARTY_HOSTS):
            exclude(rec, "third_party_domain")
            continue

        rec["derived_domain"] = domain.removeprefix("www.")
        rec["Website"] = f"https://{rec['derived_domain']}"
        rec["Focus Area"] = ""
        rec["in_run1_ai_web"] = 1 if cvr in run1_cvrs else 0
        kept_rows.append(rec)

    kept_df = pd.DataFrame(kept_rows)
    if not kept_df.empty:
        # Sort deterministically by CVR-nummer for reproducible primary-domain assignment
        kept_df = kept_df.sort_values(by=["CVR-nummer"]).reset_index(drop=True)
        domain_counts = kept_df["derived_domain"].value_counts().to_dict()
        kept_df["domain_company_count"] = kept_df["derived_domain"].map(domain_counts).astype(int)
        kept_df["is_primary_for_domain"] = (~kept_df.duplicated(subset=["derived_domain"], keep="first")).astype(int)
        kept_df = kept_df[OUTPUT_COLUMNS]
    else:
        kept_df = pd.DataFrame(columns=OUTPUT_COLUMNS)

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    kept_df.to_csv(output_csv, index=False, encoding="utf-8")

    excluded_df = pd.DataFrame(excluded_rows)
    excluded_cols = [
        "CVR-nummer",
        "Navn",
        "Postnr.",
        "By",
        "Hovedbranche",
        "Email",
        "Ophørsdato",
        "exclusion_reason",
        "source_file",
    ]
    if not excluded_df.empty:
        excluded_df = excluded_df[[c for c in excluded_cols if c in excluded_df.columns]]
    excluded_df.to_csv(excluded_csv, index=False, encoding="utf-8")

    unique_domains = int(kept_df["derived_domain"].nunique()) if not kept_df.empty else 0
    in_run1_count = int(kept_df["in_run1_ai_web"].sum()) if not kept_df.empty else 0
    top_sectors = (
        kept_df["Hovedbranche"].value_counts().head(30).to_dict()
        if not kept_df.empty
        else {}
    )

    summary: dict[str, Any] = {
        "raw_dir": str(raw_dir),
        "raw_files_count": len(files),
        "raw_rows": int(raw_rows),
        "duplicate_cvr_rows_dropped": int(duplicate_rows_dropped),
        "unique_cvr_rows": int(len(dedup_df)),
        "excluded_total": int(len(excluded_df)),
        "exclusion_breakdown": dict(sorted(exclusion_counts.items())),
        "kept_seed_rows": int(len(kept_df)),
        "unique_derived_domains": unique_domains,
        "shared_domain_secondary_rows": int(len(kept_df) - unique_domains),
        "overlap_with_run1_ai_web_kept": in_run1_count,
        "net_new_vs_run1_kept": int(len(kept_df) - in_run1_count),
        "output_csv": str(output_csv),
        "output_csv_sha256": _sha256_file(output_csv),
        "excluded_csv": str(excluded_csv),
        "top_sectors_kept": top_sectors,
        "file_row_counts": file_counts,
    }
    summary_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Merge and deduplicate Run 2 CVR .xlsx exports into a reproducible seed CSV."
    )
    parser.add_argument("--raw-dir", type=Path, default=Path("data/run2_raw"))
    parser.add_argument("--run1-csv", type=Path, default=Path("data/ai_web.csv"))
    parser.add_argument("--output-csv", type=Path, default=Path("data/processed/run2_seed.csv"))
    parser.add_argument("--excluded-csv", type=Path, default=Path("data/processed/run2_excluded.csv"))
    parser.add_argument("--summary-json", type=Path, default=Path("data/processed/run2_seed_summary.json"))
    args = parser.parse_args()

    summary = build_run2_seed(
        raw_dir=args.raw_dir,
        run1_csv=args.run1_csv,
        output_csv=args.output_csv,
        excluded_csv=args.excluded_csv,
        summary_json=args.summary_json,
    )
    print(json.dumps({k: v for k, v in summary.items() if k not in {"file_row_counts", "top_sectors_kept"}}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
