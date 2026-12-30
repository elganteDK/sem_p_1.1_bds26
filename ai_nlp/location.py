from __future__ import annotations

import csv
from pathlib import Path


def parse_danish_postal_code(value: str | None) -> int | None:
    """Extract numeric 4-digit Danish postal code from a raw CSV string."""
    if not value:
        return None
    digits = "".join(ch for ch in str(value) if ch.isdigit())
    if not digits:
        return None
    code = int(digits)
    return code if 1000 <= code <= 9999 else None


def classify_danish_location_tier(postal_code_raw: str | None) -> tuple[str, str]:
    """
    Map a Danish postal code to `(location_tier, urban_hub)` using Denmark's four
    major urban centres (Greater Copenhagen, Odense, Aarhus, Aalborg) as `urban`
    and all remaining municipalities/towns as `peripheral`.
    """
    code = parse_danish_postal_code(postal_code_raw)
    if code is None:
        return "unknown", "unknown"
    if 1000 <= code <= 2999:
        return "urban", "greater_copenhagen"
    if 5000 <= code <= 5270:
        return "urban", "odense"
    if 8000 <= code <= 8270:
        return "urban", "aarhus"
    if 9000 <= code <= 9220:
        return "urban", "aalborg"
    return "peripheral", "non_major_urban"


def load_company_locations(
    input_csv: str | Path = "data/ai_web.csv",
) -> dict[str, dict[str, str]]:
    """
    Load CVR-indexed postal code, city, urban hub, and `location_tier` (`urban` / `peripheral`)
    from the cleaned company registry CSV (`data/ai_web.csv`).
    """
    csv_path = Path(input_csv)
    locations: dict[str, dict[str, str]] = {}
    if not csv_path.exists():
        return locations

    with csv_path.open("r", encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            cid = (row.get("CVR-nummer") or "").strip()
            if not cid:
                continue
            postal_raw = (row.get("Postnr.") or "").strip()
            city = (row.get("By") or "").strip()
            tier, hub = classify_danish_location_tier(postal_raw)

            # Prefer non-empty postal code if a CVR appears on multiple rows
            if cid not in locations or (postal_raw and not locations[cid]["postal_code"]):
                locations[cid] = {
                    "postal_code": postal_raw,
                    "city": city,
                    "location_tier": tier,
                    "urban_hub": hub,
                }
    return locations
