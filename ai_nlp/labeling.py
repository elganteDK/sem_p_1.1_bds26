from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from ai_web_crawler.freeze_pilot03 import sha256_file


VALID_POSITIVE_RULES = frozenset({"1A", "1B", "1C"})
VALID_NEGATIVE_RULES = frozenset({"0A", "0B", "0C", "0D", "0E"})
VALID_RULES = VALID_POSITIVE_RULES | VALID_NEGATIVE_RULES

LABELED_CSV_FIELDS = [
    "paragraph_id",
    "label",
    "codebook_rule",
    "label_note",
    "company_id",
    "company_name",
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


def validate_annotation_record(
    paragraph_id: str,
    label: int | None,
    codebook_rule: str | None,
    label_note: str | None,
) -> tuple[int, str, str]:
    if label not in (0, 1):
        raise ValueError(f"{paragraph_id}: label must be 0 or 1, got {label!r}")
    rule = (codebook_rule or "").strip().upper()
    if rule not in VALID_RULES:
        raise ValueError(
            f"{paragraph_id}: codebook_rule must be one of {sorted(VALID_RULES)}, got {codebook_rule!r}"
        )
    if label == 1 and rule not in VALID_POSITIVE_RULES:
        raise ValueError(
            f"{paragraph_id}: label=1 requires positive rule (1A/1B/1C), got {rule}"
        )
    if label == 0 and rule not in VALID_NEGATIVE_RULES:
        raise ValueError(
            f"{paragraph_id}: label=0 requires negative rule (0A-0E), got {rule}"
        )
    note = (label_note or "").strip()
    if not note:
        raise ValueError(f"{paragraph_id}: label_note rationale is required")
    return int(label), rule, note


def apply_codebook_annotations(
    unlabeled_sample_jsonl: str | Path = "data/processed/nlp_pilot03_v1/labeling_sample_unlabeled.jsonl",
    annotations_json: str | Path = "data/processed/nlp_pilot03_v1/manual_annotations_v1.json",
    output_dir: str | Path = "data/processed/nlp_pilot03_v1",
) -> dict:
    """
    Merge human/codebook-adjudicated binary annotations onto the stratified unlabeled sample,
    enforcing 100% ID coverage and strict codebook rule consistency (`1A-1C` -> `1`, `0A-0E` -> `0`).
    """
    sample_path = Path(unlabeled_sample_jsonl)
    ann_path = Path(annotations_json)
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    sample_rows: list[dict] = []
    with sample_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                sample_rows.append(json.loads(line))

    raw_annotations: list[dict] = json.loads(ann_path.read_text(encoding="utf-8"))
    ann_by_id: dict[str, dict] = {}
    for item in raw_annotations:
        pid = str(item["paragraph_id"])
        if pid in ann_by_id:
            raise ValueError(f"Duplicate annotation entry for paragraph_id={pid}")
        ann_by_id[pid] = item

    sample_ids = {str(r["paragraph_id"]) for r in sample_rows}
    missing_ids = sorted(sample_ids - set(ann_by_id.keys()))
    extra_ids = sorted(set(ann_by_id.keys()) - sample_ids)
    if missing_ids:
        raise ValueError(
            f"Missing annotations for {len(missing_ids)} paragraphs (first 5: {missing_ids[:5]})"
        )
    if extra_ids:
        raise ValueError(
            f"Annotations contain {len(extra_ids)} unknown paragraph_ids (first 5: {extra_ids[:5]})"
        )

    labeled_rows: list[dict] = []
    for row in sample_rows:
        pid = str(row["paragraph_id"])
        ann = ann_by_id[pid]
        lbl, rule, note = validate_annotation_record(
            pid,
            ann.get("label"),
            ann.get("codebook_rule"),
            ann.get("label_note"),
        )
        merged = dict(row)
        merged["label"] = lbl
        merged["codebook_rule"] = rule
        merged["label_note"] = note
        labeled_rows.append(merged)

    labeled_jsonl = out_path / "labeled_paragraphs.jsonl"
    labeled_csv = out_path / "labeled_paragraphs.csv"

    with labeled_jsonl.open("w", encoding="utf-8") as handle:
        for row in labeled_rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    with labeled_csv.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=LABELED_CSV_FIELDS)
        writer.writeheader()
        for row in labeled_rows:
            out_row = {k: row.get(k) for k in LABELED_CSV_FIELDS}
            out_row["ai_keyword_hits"] = "; ".join(row.get("ai_keyword_hits") or [])
            writer.writerow(out_row)

    total = len(labeled_rows)
    pos = sum(1 for r in labeled_rows if r["label"] == 1)
    neg = total - pos
    by_stratum_label = Counter((r["sample_stratum"], r["label"]) for r in labeled_rows)
    by_rule = Counter(r["codebook_rule"] for r in labeled_rows)
    by_lang_label = Counter((r["language"], r["label"]) for r in labeled_rows)

    summary = {
        "created_at_utc": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "codebook_path": "codebook.md",
        "total_labeled": total,
        "unique_companies": len({r["company_id"] for r in labeled_rows}),
        "positive_label_1": pos,
        "negative_label_0": neg,
        "positive_rate": round(pos / total, 4) if total else 0.0,
        "language_by_label": {
            "da_1": by_lang_label[("da", 1)],
            "da_0": by_lang_label[("da", 0)],
            "en_1": by_lang_label[("en", 1)],
            "en_0": by_lang_label[("en", 0)],
        },
        "stratum_by_label": {
            f"{stratum}_label_{lbl}": count
            for (stratum, lbl), count in sorted(by_stratum_label.items())
        },
        "codebook_rule_distribution": dict(sorted(by_rule.items())),
        "file_sha256": {
            ann_path.name: sha256_file(ann_path),
            labeled_jsonl.name: sha256_file(labeled_jsonl),
            labeled_csv.name: sha256_file(labeled_csv),
        },
    }

    (out_path / "labeling_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Validate and merge manual codebook annotations onto the stratified paragraph sample."
    )
    parser.add_argument(
        "--sample",
        default="data/processed/nlp_pilot03_v1/labeling_sample_unlabeled.jsonl",
    )
    parser.add_argument(
        "--annotations",
        default="data/processed/nlp_pilot03_v1/manual_annotations_v1.json",
    )
    parser.add_argument("--output-dir", default="data/processed/nlp_pilot03_v1")
    args = parser.parse_args()
    summary = apply_codebook_annotations(
        unlabeled_sample_jsonl=args.sample,
        annotations_json=args.annotations,
        output_dir=args.output_dir,
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
