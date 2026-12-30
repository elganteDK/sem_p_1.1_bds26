"""Lightweight smoke tests for Phase 1–3 pipeline guardrails.

Verifies:
  1. Checksum-identified Stage 1 handoff passes on untouched outputs/run2_repro/.
  2. Tampered SHA-256 in a temporary stage_status.json causes verify_stage_completed() to fail fast.
  3. Spatial classification v1 covers all 98 GF12 municipalities with zero overlap.
  4. Prompt & codebook SHA-256 provenance hashing is deterministic.

Usage:
    python -m pipeline.smoke_test
"""
from __future__ import annotations

import json
import tempfile
from pathlib import Path

from ai_spatial.municipalities import load_statbank_gf12_enterprises
from pipeline.adapters import normalize_rule, sha256_text
from pipeline.common import load_spatial_classification, verify_stage_completed


def main() -> None:
    # 1. Stage 1 handoff passes on outputs/run2_repro
    status_path = Path("outputs/run2_repro/stage_status.json")
    entry = verify_stage_completed(status_path, "bge_score")
    assert entry["status"] == "completed"
    print("[PASS] Stage 1 SHA-256 handoff verified on outputs/run2_repro")

    # 2. Tampered checksum MUST fail fast
    with tempfile.TemporaryDirectory() as tmp:
        bad_status = Path(tmp) / "stage_status.json"
        data = json.loads(status_path.read_text(encoding="utf-8"))
        first_key = next(iter(data["bge_score"]["outputs_sha256"]))
        data["bge_score"]["outputs_sha256"][first_key] = "0" * 64
        bad_status.write_text(json.dumps(data), encoding="utf-8")
        try:
            verify_stage_completed(bad_status, "bge_score")
            raise AssertionError("Expected RuntimeError on SHA-256 mismatch")
        except RuntimeError:
            print("[PASS] Tampered SHA-256 failed fast as expected")

    # 3. Spatial classification v1 & DST 5-tier sensitivity cover all 98 GF12 municipalities
    cls_info = load_spatial_classification("configs/spatial_classification_v1.yaml")
    dst_cls = load_spatial_classification("configs/spatial_classification_dst_v1.yaml")
    dst_muns, _ = load_statbank_gf12_enterprises("data/external/statbank_GF12_enterprises_2024_coded.csv")
    assert set(dst_muns.keys()) == set(cls_info["tier_by_kommune"].keys())
    assert len(cls_info["urban_codes"]) == 16
    assert len(cls_info["peripheral_codes"]) == 82
    assert set(dst_muns.keys()) == set(dst_cls["tier_by_kommune"].keys())
    assert set(dst_muns.keys()) == set(dst_cls["group_by_kommune"].keys())
    assert len(dst_cls["urban_codes"]) == 27
    assert len(dst_cls["peripheral_codes"]) == 71
    print("[PASS] Spatial classifications v1 (16/82) & DST Kommunegrupper (27/71, 5 tiers) cover all 98 municipalities")

    # 4. Deterministic rule normalization & text hashing
    assert normalize_rule("invalid", 1) == "1A"
    assert normalize_rule("invalid", 0) == "0A"
    assert normalize_rule("1b", 1) == "1B"
    assert sha256_text("abc") == sha256_text("abc")
    print("[PASS] Adapter rule normalization & SHA-256 provenance helpers OK")


if __name__ == "__main__":
    main()
