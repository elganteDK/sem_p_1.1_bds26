from __future__ import annotations

import argparse
import csv
import json
import random
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

from ai_nlp.location import load_company_locations
from ai_web_crawler.freeze_pilot03 import sha256_file


CSV_EXPORT_FIELDS = [
    "paragraph_id",
    "split",
    "label",
    "codebook_rule",
    "label_note",
    "company_id",
    "company_name",
    "postal_code",
    "city",
    "location_tier",
    "urban_hub",
    "in_manual_review_30",
    "language",
    "sample_stratum",
    "page_type",
    "page_url",
    "page_title",
    "char_length",
    "word_count",
    "is_keyword_candidate",
    "ai_keyword_hits",
    "text",
]


def _load_audit_holdout_ids(frozen_dir: Path) -> set[str]:
    manifest_path = frozen_dir / "freeze_manifest_v1.json"
    if not manifest_path.exists():
        return set()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    holdout = manifest.get("audit_30_holdout", {})
    return {
        str(cid)
        for cid in (
            holdout.get("in_registry_company_ids", [])
            + holdout.get("corpus_eligible_company_ids", [])
        )
    }


def _write_split_files(rows: list[dict], jsonl_path: Path, csv_path: Path) -> None:
    with jsonl_path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    with csv_path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_EXPORT_FIELDS)
        writer.writeheader()
        for row in rows:
            out = {k: row.get(k) for k in CSV_EXPORT_FIELDS}
            out["ai_keyword_hits"] = "; ".join(row.get("ai_keyword_hits") or [])
            writer.writerow(out)


def _summarize_subset(rows: list[dict]) -> dict:
    total = len(rows)
    pos = sum(1 for r in rows if int(r["label"]) == 1)
    neg = total - pos
    da = sum(1 for r in rows if r["language"] == "da")
    en = sum(1 for r in rows if r["language"] == "en")
    urban = sum(1 for r in rows if r.get("location_tier") == "urban")
    peripheral = sum(1 for r in rows if r.get("location_tier") == "peripheral")
    unknown_loc = total - urban - peripheral
    cell_counts = Counter((r["language"], int(r["label"])) for r in rows)
    rule_counts = Counter(str(r.get("codebook_rule") or "unspecified") for r in rows)
    loc_by_comp = {str(r["company_id"]): r.get("location_tier") or "unknown" for r in rows}
    comp_tier_counts = Counter(loc_by_comp.values())
    return {
        "paragraphs": total,
        "companies": len({str(r["company_id"]) for r in rows}),
        "audit_30_companies": len(
            {str(r["company_id"]) for r in rows if r.get("in_manual_review_30")}
        ),
        "audit_30_paragraphs": sum(1 for r in rows if r.get("in_manual_review_30")),
        "positive_label_1": pos,
        "negative_label_0": neg,
        "positive_rate": round(pos / total, 4) if total else 0.0,
        "da_paragraphs": da,
        "en_paragraphs": en,
        "da_rate": round(da / total, 4) if total else 0.0,
        "location_tier_paragraphs": {
            "urban": urban,
            "peripheral": peripheral,
            **({"unknown": unknown_loc} if unknown_loc else {}),
        },
        "location_tier_companies": dict(sorted(comp_tier_counts.items())),
        "urban_paragraph_rate": round(urban / total, 4) if total else 0.0,
        "language_by_label": {
            "da_1": cell_counts[("da", 1)],
            "da_0": cell_counts[("da", 0)],
            "en_1": cell_counts[("en", 1)],
            "en_0": cell_counts[("en", 0)],
        },
        "codebook_rule_distribution": dict(sorted(rule_counts.items())),
    }


def split_labeled_by_company(
    labeled_jsonl: str | Path = "data/processed/nlp_pilot03_v1/labeled_paragraphs.jsonl",
    frozen_dir: str | Path = "data/processed/pilot-03-frozen-v1",
    output_dir: str | Path = "data/processed/nlp_pilot03_v1",
    *,
    company_locations_csv: str | Path | None = "data/ai_web.csv",
    test_size: float = 0.20,
    n_restarts: int = 8000,
    seed: int = 42,
) -> dict:
    """
    Perform a leakage-free 80/20 `company_id`-grouped split (multi-objective stratified GroupShuffleSplit)
    guaranteeing:
      1. Zero `company_id` overlap between `train` (80%) and `test` (20%).
      2. Zero companies from the 30-company manual audit holdout in `train` (all placed in `test`).
      3. Preserved class (`0` vs `1`), language (`da` vs `en`), location (`urban` vs `peripheral`),
         and positive sub-category (`1A`, `1B`, `1C`) proportions across splits.
    """
    if not (0.05 <= test_size <= 0.50):
        raise ValueError(f"test_size must be between 0.05 and 0.50, got {test_size}")

    labeled_path = Path(labeled_jsonl)
    frozen_path = Path(frozen_dir)
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    audit_holdout_ids = _load_audit_holdout_ids(frozen_path)
    locations = (
        load_company_locations(company_locations_csv)
        if company_locations_csv is not None
        else {}
    )

    rows: list[dict] = []
    seen_ids: set[str] = set()
    with labeled_path.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            pid = str(row["paragraph_id"])
            if pid in seen_ids:
                raise ValueError(f"Duplicate paragraph_id {pid} at line {line_no}")
            seen_ids.add(pid)

            lbl = row.get("label")
            if lbl not in (0, 1):
                raise ValueError(
                    f"Paragraph {pid} (line {line_no}) has invalid/missing binary label: {lbl!r}"
                )
            lang = row.get("language")
            if lang not in ("da", "en"):
                raise ValueError(f"Paragraph {pid} has non-da/en language: {lang!r}")

            cid = str(row["company_id"])
            is_audit = bool(row.get("in_manual_review_30")) or (cid in audit_holdout_ids)
            loc = locations.get(cid, {})
            normalized = dict(row)
            normalized["company_id"] = cid
            normalized["label"] = int(lbl)
            normalized["in_manual_review_30"] = is_audit
            normalized["postal_code"] = row.get("postal_code") or loc.get("postal_code", "")
            normalized["city"] = row.get("city") or loc.get("city", "")
            normalized["location_tier"] = row.get("location_tier") or loc.get(
                "location_tier", "unknown"
            )
            normalized["urban_hub"] = row.get("urban_hub") or loc.get("urban_hub", "unknown")
            rows.append(normalized)

    if len(rows) < 10:
        raise ValueError(f"Too few labeled paragraphs ({len(rows)}) to perform 80/20 group split.")

    by_company: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_company[r["company_id"]].append(r)

    all_cids = sorted(by_company.keys())
    if len(all_cids) < 5:
        raise ValueError(
            f"Need at least 5 distinct companies for grouped 80/20 split, got {len(all_cids)}"
        )

    locked_test_cids = [
        cid for cid in all_cids if any(r["in_manual_review_30"] for r in by_company[cid])
    ]
    pool_cids = [cid for cid in all_cids if cid not in set(locked_test_cids)]

    total_n = len(rows)
    total_companies = len(all_cids)
    target_test_n = total_n * test_size
    target_test_companies = total_companies * test_size
    target_pos_rate = sum(r["label"] for r in rows) / total_n
    target_da_rate = sum(1 for r in rows if r["language"] == "da") / total_n
    target_da_pos_rate = sum(
        1 for r in rows if r["language"] == "da" and r["label"] == 1
    ) / total_n

    has_location = any(r["location_tier"] in ("urban", "peripheral") for r in rows)
    target_urban_rate = (
        sum(1 for r in rows if r["location_tier"] == "urban") / total_n
        if has_location
        else 0.0
    )

    total_pos = sum(r["label"] for r in rows)
    target_rule_shares = {
        rule: (
            sum(1 for r in rows if r.get("codebook_rule") == rule) / total_pos
            if total_pos > 0
            else 0.0
        )
        for rule in ("1A", "1B", "1C")
    }

    locked_n = sum(len(by_company[c]) for c in locked_test_cids)
    if locked_n > total_n * (test_size + 0.08):
        raise ValueError(
            f"Audit-30 holdout paragraphs ({locked_n}/{total_n} = {locked_n/total_n:.1%}) "
            f"exceed target test split budget ({test_size:.1%})."
        )

    # Precompute per-company vector: (n, pos, da, da_pos, urban, r1A, r1B, r1C)
    comp_stats = {
        c: (
            len(by_company[c]),
            sum(r["label"] for r in by_company[c]),
            sum(1 for r in by_company[c] if r["language"] == "da"),
            sum(1 for r in by_company[c] if r["language"] == "da" and r["label"] == 1),
            sum(1 for r in by_company[c] if r["location_tier"] == "urban"),
            sum(1 for r in by_company[c] if r.get("codebook_rule") == "1A"),
            sum(1 for r in by_company[c] if r.get("codebook_rule") == "1B"),
            sum(1 for r in by_company[c] if r.get("codebook_rule") == "1C"),
        )
        for c in all_cids
    }
    base_vec = [sum(comp_stats[c][i] for c in locked_test_cids) for i in range(8)]

    rng = random.Random(seed)
    best_extra_test: list[str] = []
    best_loss = float("inf")

    for _ in range(n_restarts):
        shuffled = list(pool_cids)
        rng.shuffle(shuffled)

        cur_n, cur_pos, cur_da, cur_da_pos, cur_urb, cur_1a, cur_1b, cur_1c = base_vec
        extra: list[str] = []

        for cid in shuffled:
            if cur_n >= target_test_n:
                break
            cn, cpos, cda, cdapos, curb, c1a, c1b, c1c = comp_stats[cid]
            if (
                abs((cur_n + cn) - target_test_n) <= abs(cur_n - target_test_n)
                or cur_n < target_test_n * 0.92
            ):
                extra.append(cid)
                cur_n += cn
                cur_pos += cpos
                cur_da += cda
                cur_da_pos += cdapos
                cur_urb += curb
                cur_1a += c1a
                cur_1b += c1b
                cur_1c += c1c

        if cur_n == 0 or cur_n == total_n:
            continue

        test_c_count = len(locked_test_cids) + len(extra)
        size_err = abs(cur_n - target_test_n) / total_n
        comp_err = abs(test_c_count - target_test_companies) / total_companies
        pos_err = abs((cur_pos / cur_n) - target_pos_rate)
        da_err = abs((cur_da / cur_n) - target_da_rate)
        cell_err = abs((cur_da_pos / cur_n) - target_da_pos_rate)
        urban_err = abs((cur_urb / cur_n) - target_urban_rate) if has_location else 0.0

        if cur_pos > 0 and total_pos > 0:
            rule_err = (
                abs((cur_1a / cur_pos) - target_rule_shares["1A"])
                + abs((cur_1b / cur_pos) - target_rule_shares["1B"])
                + abs((cur_1c / cur_pos) - target_rule_shares["1C"])
            )
            # Soft guard against near-empty positive sub-categories in test
            min_1c_target = 1 if sum(1 for r in rows if r.get("codebook_rule") == "1C") >= 5 else 0
            subcat_penalty = 0.25 if (cur_1c < min_1c_target) else 0.0
        else:
            rule_err = 0.0
            subcat_penalty = 0.0

        loss = (
            (4.0 * size_err)
            + (1.0 * comp_err)
            + (2.5 * pos_err)
            + (2.0 * da_err)
            + (1.5 * cell_err)
            + (2.0 * urban_err)
            + (1.2 * rule_err)
            + subcat_penalty
        )
        if loss < best_loss:
            best_loss = loss
            best_extra_test = extra

    test_company_set = set(locked_test_cids) | set(best_extra_test)
    train_company_set = set(all_cids) - test_company_set

    overlap = train_company_set & test_company_set
    if overlap:
        raise AssertionError(f"Company leakage detected between train and test: {overlap}")

    audit_in_train = {
        cid
        for cid in train_company_set
        if cid in audit_holdout_ids or any(r["in_manual_review_30"] for r in by_company[cid])
    }
    if audit_in_train:
        raise AssertionError(
            f"Audit-30 holdout companies leaked into train split: {audit_in_train}"
        )

    train_rows: list[dict] = []
    test_rows: list[dict] = []
    for r in rows:
        item = dict(r)
        if r["company_id"] in test_company_set:
            item["split"] = "test"
            test_rows.append(item)
        else:
            item["split"] = "train"
            train_rows.append(item)

    train_jsonl = out_path / "train_paragraphs.jsonl"
    train_csv = out_path / "train_paragraphs.csv"
    test_jsonl = out_path / "test_paragraphs.jsonl"
    test_csv = out_path / "test_paragraphs.csv"

    _write_split_files(train_rows, train_jsonl, train_csv)
    _write_split_files(test_rows, test_jsonl, test_csv)

    test_audit_paragraphs = sum(1 for r in test_rows if r["in_manual_review_30"])
    test_audit_companies = len(
        {r["company_id"] for r in test_rows if r["in_manual_review_30"]}
    )

    manifest = {
        "created_at_utc": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "source_labeled_file": labeled_path.as_posix(),
        "source_labeled_sha256": sha256_file(labeled_path),
        "company_locations_source": (
            Path(company_locations_csv).as_posix() if company_locations_csv else None
        ),
        "split_parameters": {
            "group_key": "company_id",
            "stratify_targets": [
                "label (0/1)",
                "language (da/en)",
                "location_tier (urban/peripheral)",
                "positive_subcategories (1A/1B/1C)",
            ],
            "target_train_ratio": round(1.0 - test_size, 4),
            "target_test_ratio": round(test_size, 4),
            "seed": seed,
            "n_restarts": n_restarts,
            "audit_30_holdout_enforced": True,
        },
        "leakage_checks": {
            "company_overlap_count": len(overlap),
            "paragraph_overlap_count": len(
                {r["paragraph_id"] for r in train_rows} & {r["paragraph_id"] for r in test_rows}
            ),
            "audit_30_companies_in_train": len(audit_in_train),
            "audit_30_paragraphs_in_train": sum(
                1 for r in train_rows if r["in_manual_review_30"]
            ),
            "audit_30_share_of_test_companies": (
                round(test_audit_companies / len(test_company_set), 4)
                if test_company_set
                else 0.0
            ),
            "audit_30_share_of_test_paragraphs": (
                round(test_audit_paragraphs / len(test_rows), 4) if test_rows else 0.0
            ),
            "passed": True,
        },
        "overall": _summarize_subset(rows),
        "train": {
            **_summarize_subset(train_rows),
            "actual_paragraph_share": round(len(train_rows) / total_n, 4),
            "actual_company_share": round(len(train_company_set) / total_companies, 4),
        },
        "test": {
            **_summarize_subset(test_rows),
            "actual_paragraph_share": round(len(test_rows) / total_n, 4),
            "actual_company_share": round(len(test_company_set) / total_companies, 4),
        },
        "train_company_ids": sorted(train_company_set),
        "test_company_ids": sorted(test_company_set),
        "file_sha256": {
            train_jsonl.name: sha256_file(train_jsonl),
            train_csv.name: sha256_file(train_csv),
            test_jsonl.name: sha256_file(test_jsonl),
            test_csv.name: sha256_file(test_csv),
        },
    }

    manifest_path = out_path / "split_manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Split labeled paragraphs 80/20 grouped by company_id with zero audit-30 leakage, "
            "stratified by label, language, urban/peripheral location, and 1A-1C sub-categories."
        )
    )
    parser.add_argument(
        "--labeled",
        default="data/processed/nlp_pilot03_v1/labeled_paragraphs.jsonl",
    )
    parser.add_argument("--frozen-dir", default="data/processed/pilot-03-frozen-v1")
    parser.add_argument("--locations-csv", default="data/ai_web.csv")
    parser.add_argument("--output-dir", default="data/processed/nlp_pilot03_v1")
    parser.add_argument("--test-size", type=float, default=0.20)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    manifest = split_labeled_by_company(
        labeled_jsonl=args.labeled,
        frozen_dir=args.frozen_dir,
        output_dir=args.output_dir,
        company_locations_csv=args.locations_csv,
        test_size=args.test_size,
        seed=args.seed,
    )
    print(
        json.dumps(
            {
                "leakage_checks": manifest["leakage_checks"],
                "overall": manifest["overall"],
                "train": manifest["train"],
                "test": manifest["test"],
            },
            indent=2,
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
