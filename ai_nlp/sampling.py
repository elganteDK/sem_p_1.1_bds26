from __future__ import annotations

import argparse
import csv
import json
import random
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

from ai_web_crawler.freeze_pilot03 import sha256_file


DEFAULT_STRATA_QUOTAS = {
    ("da", True): 140,   # Danish keyword-matching candidates
    ("da", False): 100,  # Danish random non-keyword offering paragraphs
    ("en", True): 140,   # English keyword-matching candidates
    ("en", False): 100,  # English random non-keyword offering paragraphs
}


def _round_robin_company_sample(
    candidates: list[dict],
    quota: int,
    *,
    rng: random.Random,
    company_totals: Counter[str],
    max_per_company: int,
    audit_selected_Ref: list[int],
    max_audit_total: int,
    priority_ids: frozenset[str] = frozenset(),
) -> list[dict]:
    """
    Draw up to `quota` paragraphs while maximizing company diversity (round-robin across companies),
    capping total paragraphs per company at `max_per_company`, and keeping audit-30 paragraphs
    bounded by `max_audit_total` so the 30-company audit holdout never exceeds the 20% test budget.
    """
    by_company: dict[str, list[dict]] = defaultdict(list)
    for row in candidates:
        by_company[str(row["company_id"])].append(row)

    company_ids = sorted(by_company.keys())
    rng.shuffle(company_ids)
    for cid in company_ids:
        rng.shuffle(by_company[cid])
        # Stable sort: previously annotated paragraphs (from an earlier seeded random draw) first
        by_company[cid].sort(key=lambda r: str(r["paragraph_id"]) not in priority_ids)

    selected: list[dict] = []
    made_progress = True
    while len(selected) < quota and made_progress:
        made_progress = False
        # Prefer companies with fewer already-selected paragraphs across all strata
        ordered_cids = sorted(company_ids, key=lambda c: company_totals[c])
        for cid in ordered_cids:
            if len(selected) >= quota:
                break
            if not by_company[cid]:
                continue
            if company_totals[cid] >= max_per_company:
                continue
            cand = by_company[cid][0]
            if cand.get("in_manual_review_30") and audit_selected_Ref[0] >= max_audit_total:
                continue
            by_company[cid].pop(0)
            selected.append(cand)
            company_totals[cid] += 1
            if cand.get("in_manual_review_30"):
                audit_selected_Ref[0] += 1
            made_progress = True

    # Fallback relaxation on max_per_company only if a stratum had fewer companies than quota
    if len(selected) < quota:
        remaining = [
            item
            for cid in company_ids
            for item in by_company[cid]
            if not (item.get("in_manual_review_30") and audit_selected_Ref[0] >= max_audit_total)
        ]
        rng.shuffle(remaining)
        for item in remaining:
            if len(selected) >= quota:
                break
            selected.append(item)
            company_totals[str(item["company_id"])] += 1
            if item.get("in_manual_review_30"):
                audit_selected_Ref[0] += 1

    return selected


def sample_paragraphs_for_labeling(
    pool_jsonl: str | Path = "data/processed/nlp_pilot03_v1/paragraph_pool_unlabeled.jsonl",
    output_dir: str | Path = "data/processed/nlp_pilot03_v1",
    *,
    quotas: dict[tuple[str, bool], int] | None = None,
    max_per_company: int = 5,
    max_audit_share: float = 0.11,
    seed: int = 42,
    reuse_annotated_ids: set[str] | None = None,
) -> dict:
    """
    Pull a reproducible, company-diversified stratified sample of keyword-matching
    and random non-keyword paragraphs across Danish (`da`) and English (`en`).
    """
    pool_path = Path(pool_jsonl)
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    strata_quotas = dict(quotas or DEFAULT_STRATA_QUOTAS)
    target_total = sum(strata_quotas.values())
    max_audit_total = int(round(target_total * max_audit_share))

    strata_buckets: dict[tuple[str, bool], list[dict]] = defaultdict(list)
    with pool_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            key = (str(row["language"]), bool(row["is_keyword_candidate"]))
            if key in strata_quotas:
                strata_buckets[key].append(row)

    company_totals: Counter[str] = Counter()
    audit_counter = [0]
    sampled: list[dict] = []

    # Sample keyword strata first (rarer companies), then non-keyword random strata,
    # using an independent deterministic RNG per stratum so strata don't shift each other's PRNG state.
    ordered_keys = [
        ("da", True),
        ("en", True),
        ("da", False),
        ("en", False),
    ]
    for key in ordered_keys:
        if key not in strata_quotas:
            continue
        quota = strata_quotas[key]
        lang, is_kw = key
        stratum_name = f"{lang}_{'keyword' if is_kw else 'random'}"
        stratum_rng = random.Random(f"{seed}:{stratum_name}")
        chosen = _round_robin_company_sample(
            strata_buckets[key],
            quota,
            rng=stratum_rng,
            company_totals=company_totals,
            max_per_company=max_per_company,
            audit_selected_Ref=audit_counter,
            max_audit_total=max_audit_total,
            priority_ids=frozenset(reuse_annotated_ids or ()),
        )
        for item in chosen:
            enriched = dict(item)
            enriched["sample_stratum"] = stratum_name
            enriched["label"] = None
            enriched["codebook_rule"] = None
            enriched["label_note"] = None
            sampled.append(enriched)

    # Sort deterministically by paragraph_id for stable diffs and reproducible labeling order
    sampled.sort(key=lambda r: (str(r["language"]), str(r["paragraph_id"])))

    unlabeled_sample_jsonl = out_path / "labeling_sample_unlabeled.jsonl"
    unlabeled_sample_csv = out_path / "labeling_sample_unlabeled.csv"

    with unlabeled_sample_jsonl.open("w", encoding="utf-8") as handle:
        for row in sampled:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    csv_fields = [
        "paragraph_id",
        "company_id",
        "company_name",
        "in_manual_review_30",
        "language",
        "sample_stratum",
        "page_type",
        "page_url",
        "page_title",
        "ai_keyword_hits",
        "text",
        "label",
        "codebook_rule",
        "label_note",
    ]
    with unlabeled_sample_csv.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=csv_fields)
        writer.writeheader()
        for row in sampled:
            out_row = {k: row.get(k) for k in csv_fields}
            out_row["ai_keyword_hits"] = "; ".join(row.get("ai_keyword_hits") or [])
            writer.writerow(out_row)

    stratum_counts = Counter(r["sample_stratum"] for r in sampled)
    summary = {
        "created_at_utc": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "seed": seed,
        "max_per_company": max_per_company,
        "max_audit_share": max_audit_share,
        "reused_previously_annotated": sum(
            1 for r in sampled if str(r["paragraph_id"]) in (reuse_annotated_ids or set())
        ),
        "total_sampled": len(sampled),
        "unique_companies_sampled": len({r["company_id"] for r in sampled}),
        "audit_30_paragraphs_sampled": sum(1 for r in sampled if r["in_manual_review_30"]),
        "audit_30_companies_sampled": len(
            {r["company_id"] for r in sampled if r["in_manual_review_30"]}
        ),
        "stratum_distribution": dict(sorted(stratum_counts.items())),
        "output_jsonl": unlabeled_sample_jsonl.as_posix(),
        "output_jsonl_sha256": sha256_file(unlabeled_sample_jsonl),
        "output_csv": unlabeled_sample_csv.as_posix(),
    }
    (out_path / "sampling_manifest.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Draw stratified keyword + random paragraph sample for manual codebook labeling."
    )
    parser.add_argument(
        "--pool",
        default="data/processed/nlp_pilot03_v1/paragraph_pool_unlabeled.jsonl",
    )
    parser.add_argument("--output-dir", default="data/processed/nlp_pilot03_v1")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--reuse-annotations",
        default=None,
        help="Optional JSON annotation file; already-annotated eligible paragraphs are drawn first.",
    )
    args = parser.parse_args()
    reuse_ids: set[str] | None = None
    if args.reuse_annotations and Path(args.reuse_annotations).exists():
        reuse_ids = {
            str(a["paragraph_id"])
            for a in json.loads(Path(args.reuse_annotations).read_text(encoding="utf-8"))
        }
    res = sample_paragraphs_for_labeling(
        pool_jsonl=args.pool,
        output_dir=args.output_dir,
        seed=args.seed,
        reuse_annotated_ids=reuse_ids,
    )
    print(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
