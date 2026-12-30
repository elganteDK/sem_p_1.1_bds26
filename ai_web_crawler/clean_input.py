from __future__ import annotations

import csv
import json
import shutil
from collections import Counter
from pathlib import Path
from urllib.parse import urlsplit

from ai_web_crawler.input import is_holding_company, is_non_company_domain


URL_REPLACEMENTS: dict[str, tuple[str, str]] = {
    "46690494": (
        "https://ai-kuja.dk",
        "Replaced email domain (selvstudier.dk) with registered company website (ai-kuja.dk)",
    ),
    "37240834": (
        "https://www.veo.com",
        "Replaced legacy redirect domain (veo.co) with canonical commercial domain (www.veo.com)",
    ),
    "46236815": (
        "https://cartesia.ai",
        "Replaced C/O Norwegian VAT representative domain (momspartner.com) with Cartesia official site (branch link to be confirmed)",
    ),
}

GROUP_DUPLICATE_EXCLUSIONS: dict[str, str] = {
    "41481129": "Parent/group entity (AI Group A/S) sharing https://valuer.ai with operating subsidiary Valuer.ai ApS (CVR 38409336 shown on website)",
}

WRONG_DOMAIN_EXCLUSIONS: dict[str, str] = {
    "41078979": "C/O law firm email domain (magnussonlaw.com belongs to Magnusson Denmark Advokatpartnerselskab, not Genimous AI Denmark ApS)",
    "36703377": "C/O distributor email domain (cloudfactorygroup.com belongs to Cloud Factory A/S, CVR 35393692, not Levitrax AI ApS)",
    "40236074": "C/O law firm email domain (riemannlaw.com belongs to Riemann Advokatfirma, CVR 30044363, not Advantage AI Investment ApS)",
    "44965267": "C/O accounting firm email domain (crowe.dk belongs to Crowe Statsautoriseret Revisionsinteressentskab, not AI Process Systems Ltd)",
    "32629873": "C/O property administrator email domain (azets.com, CVR 79189626) on owners' association for cadastral parcel '57 ai'",
    "43450514": "C/O venture firm email domain (akashaventures.com belongs to Akasha Ventures ApS, CVR 14343896, not Earth Surveillance ApS)",
    "46735927": "Real-estate parent/manager email domain (accessinvest.dk belongs to Access Invest A/S, CVR 87186512, not AI Irmabyen ApS)",
    "45456277": "Employer email domain (tmceurope.com belongs to TMC Europe, not XiniX AI ApS)",
    "45666395": "Employee sports association sharing employer domain ai.dk (belongs to architecture firm AI A/S, CVR 58684910)",
    "45486095": "Media/tabloid email domain (seher.dk belongs to SE og HØR / Aller Media, not AI Formidling)",
    "45544966": "Unrelated brand domain (minaipartner.dk identifies CVR 30536193; manual audit confirmed no link to Geisler Fundament)",
    "41322705": "Unrelated holiday-rental domain (loff.dk identifies Loff Holiday Homes, CVR 15178280, not VE Jord ApS)",
    "39353725": "Expired domain (bergkomfort.dk) hijacked by online casino affiliate spam, unrelated to AI Trading ApS",
}

ENTITY_WATCHLIST: dict[str, tuple[str, str]] = {
    "44853280": ("entity_cvr_mismatch", "Site lupa-ai.com / ai-lupa.com identifies Lupa Technologies ApS (CVR 46077687) vs sample CVR 44853280 (AI-Lupa)"),
    "46236815": ("branch_affiliation_check", "Replaced momspartner.com with cartesia.ai; confirm Danish foreign-company registration is affiliated with Cartesia AI, Inc."),
    "46315936": ("branch_affiliation_check", "Filial af Wonderful AI B.V. mapped to wonderful.ai; confirm branch-to-brand link"),
    "45994333": ("founder_entity_transition", "therightw.ai identifies Kristian Storgaard under newer ApS CVR 46731077 vs sole proprietorship CVR 45994333"),
    "45750302": ("founder_entity_transition", "streamline360.ai identifies Mathias Højgaard Jensen's ApS CVR 46390261 vs sole proprietorship CVR 45750302"),
    "45844641": ("related_group_domain", "enablen.dk identifies parent consultancy Enablen ApS (CVR 40326820) vs enablen-ai aps (CVR 45844641)"),
    "43393278": ("related_group_domain", "visionpeople.dk identifies sister/parent VisionPeople Consulting A/S (CVR 29011869) vs Vision AI ApS (CVR 43393278)"),
    "44903199": ("related_owner_domain", "irvold.dk identifies Anton Irvold's main firm (CVR 30695445) vs sole proprietorship AI Consultancy (CVR 44903199)"),
    "40276750": ("entity_cvr_mismatch", "innoregnskab.dk identifies CVR 40787054 vs Telos Solutions ApS (CVR 40276750)"),
    "45860736": ("entity_cvr_mismatch", "digitello.dk identifies CVR 37407739 vs Digitello (CVR 45860736)"),
    "26984823": ("entity_cvr_mismatch", "myliit.dk identifies Myliit Ventures (CVR 21489805) vs VICH 6997 ApS (CVR 26984823)"),
    "44257963": ("dissolving_and_cvr_mismatch", "The Narcissus Project ApS (Under tvangsopløsning); plain.insurance identifies CVR 44929546"),
    "41586540": ("under_bankruptcy", "AI-DEAS ApS (Under konkurs); domain ai-deas.dk failed DNS"),
    "44092174": ("under_bankruptcy", "AIC RÅDGIVENDE INGENIØRER ApS (Under konkurs)"),
    "41548304": ("under_bankruptcy", "Finscale ApS (Under konkurs)"),
    "45651258": ("third_party_profile", "LinkedIn company profile URL (skipped by crawler as third_party_profile)"),
    "45653471": ("third_party_profile", "The Hub startup profile URL (skipped by crawler as third_party_profile)"),
}


def clean_ai_web_csv(
    csv_path: str | Path = "data/ai_web.csv",
    audit_dir: str | Path = "data/processed/phase1_input_audit",
) -> dict:
    csv_path = Path(csv_path)
    audit_dir = Path(audit_dir)
    audit_dir.mkdir(parents=True, exist_ok=True)

    backup_path = audit_dir / "ai_web_pre_phase1.csv"
    if not backup_path.exists():
        shutil.copy2(csv_path, backup_path)

    # Always read from the immutable pre-Phase-1 backup so reruns are idempotent
    with backup_path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        fieldnames = list(reader.fieldnames or [])
        raw_rows = list(reader)

    changes: list[dict[str, str]] = []
    retained_by_key: dict[str, dict[str, str]] = {}
    ordered_keys: list[str] = []
    counts: Counter[str] = Counter()

    for idx, row in enumerate(raw_rows, start=2):
        cvr = (row.get("CVR-nummer") or "").strip()
        name = (row.get("Navn") or "").strip()
        industry = (row.get("Hovedbranche") or "").strip()
        website = (row.get("Website") or "").strip()

        if not cvr and not name and not website:
            counts["excluded_blank_row"] += 1
            changes.append(
                {
                    "source_row": str(idx),
                    "cvr_number": "",
                    "company_name": "",
                    "action": "excluded_blank_row",
                    "original_website": "",
                    "new_website": "",
                    "reason": "Empty CSV row (previously generated phantom 'Unknown company' record)",
                }
            )
            continue

        if is_holding_company(name, industry):
            counts["excluded_holding_company"] += 1
            changes.append(
                {
                    "source_row": str(idx),
                    "cvr_number": cvr,
                    "company_name": name,
                    "action": "excluded_holding_company",
                    "original_website": website,
                    "new_website": "",
                    "reason": f"Holding company excluded (Hovedbranche='{industry}')",
                }
            )
            continue

        if cvr in GROUP_DUPLICATE_EXCLUSIONS:
            counts["excluded_group_duplicate"] += 1
            changes.append(
                {
                    "source_row": str(idx),
                    "cvr_number": cvr,
                    "company_name": name,
                    "action": "excluded_group_duplicate",
                    "original_website": website,
                    "new_website": "",
                    "reason": GROUP_DUPLICATE_EXCLUSIONS[cvr],
                }
            )
            continue

        if cvr in URL_REPLACEMENTS:
            new_url, reason = URL_REPLACEMENTS[cvr]
            if website != new_url:
                counts["replaced_url"] += 1
                changes.append(
                    {
                        "source_row": str(idx),
                        "cvr_number": cvr,
                        "company_name": name,
                        "action": "replaced_url",
                        "original_website": website,
                        "new_website": new_url,
                        "reason": reason,
                    }
                )
                row = dict(row)
                row["Website"] = new_url
                website = new_url

        if website and is_non_company_domain(website):
            host = (urlsplit(website).hostname or "").lower().removeprefix("www.")
            counts["excluded_webmail_or_non_company_domain"] += 1
            changes.append(
                {
                    "source_row": str(idx),
                    "cvr_number": cvr,
                    "company_name": name,
                    "action": "excluded_webmail_or_non_company_domain",
                    "original_website": website,
                    "new_website": "",
                    "reason": f"Email-inferred domain '{host}' is a webmail, ISP, or public institution host rather than a company website",
                }
            )
            continue

        if cvr in WRONG_DOMAIN_EXCLUSIONS:
            counts["excluded_wrong_third_party_or_agent_domain"] += 1
            changes.append(
                {
                    "source_row": str(idx),
                    "cvr_number": cvr,
                    "company_name": name,
                    "action": "excluded_wrong_third_party_or_agent_domain",
                    "original_website": website,
                    "new_website": "",
                    "reason": WRONG_DOMAIN_EXCLUSIONS[cvr],
                }
            )
            continue

        dedup_key = cvr or f"{name.lower()}|{website.lower()}"
        if dedup_key in retained_by_key:
            existing = retained_by_key[dedup_key]
            for col in fieldnames:
                if not (existing.get(col) or "").strip() and (row.get(col) or "").strip():
                    existing[col] = row[col]
            counts["merged_duplicate_cvr"] += 1
            changes.append(
                {
                    "source_row": str(idx),
                    "cvr_number": cvr,
                    "company_name": name,
                    "action": "merged_duplicate_cvr",
                    "original_website": website,
                    "new_website": existing.get("Website", ""),
                    "reason": f"Duplicate CVR merged into primary record '{existing.get('Navn', '')}' (backfilled missing metadata such as Focus Area)",
                }
            )
            continue

        retained_by_key[dedup_key] = dict(row)
        ordered_keys.append(dedup_key)

    cleaned_rows = [retained_by_key[k] for k in ordered_keys]

    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(cleaned_rows)

    changes_path = audit_dir / "phase1_changes_log.csv"
    with changes_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "source_row",
                "cvr_number",
                "company_name",
                "action",
                "original_website",
                "new_website",
                "reason",
            ],
        )
        writer.writeheader()
        writer.writerows(changes)

    watchlist_rows = []
    for row in cleaned_rows:
        cvr = (row.get("CVR-nummer") or "").strip()
        if cvr in ENTITY_WATCHLIST:
            flag_type, note = ENTITY_WATCHLIST[cvr]
            watchlist_rows.append(
                {
                    "cvr_number": cvr,
                    "company_name": row.get("Navn", ""),
                    "website": row.get("Website", ""),
                    "flag_type": flag_type,
                    "note": note,
                }
            )

    watchlist_path = audit_dir / "entity_verification_watchlist.csv"
    with watchlist_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["cvr_number", "company_name", "website", "flag_type", "note"],
        )
        writer.writeheader()
        writer.writerows(watchlist_rows)

    # Assert no duplicate active domains remain among crawlable records
    domain_Check: dict[str, list[str]] = {}
    for row in cleaned_rows:
        w = (row.get("Website") or "").strip()
        host = (urlsplit(w).hostname or "").lower().removeprefix("www.")
        if host:
            domain_Check.setdefault(host, []).append(
                f"{row.get('CVR-nummer')} ({row.get('Navn')})"
            )
    shared_domains = {h: v for h, v in domain_Check.items() if len(v) > 1}

    summary = {
        "input_rows_before": len(raw_rows),
        "cleaned_rows_after": len(cleaned_rows),
        "action_counts": dict(counts),
        "watchlist_count": len(watchlist_rows),
        "remaining_shared_domains": shared_domains,
        "backup_csv": str(backup_path),
        "changes_log_csv": str(changes_path),
        "watchlist_csv": str(watchlist_path),
    }
    (audit_dir / "phase1_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return summary


if __name__ == "__main__":
    result = clean_ai_web_csv()
    print(json.dumps(result, indent=2, ensure_ascii=False))
