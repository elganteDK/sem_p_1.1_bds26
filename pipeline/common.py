"""Shared helpers for atomic writes, SHA-256 provenance, stage markers, and logging."""
from __future__ import annotations

import csv
import hashlib
import io
import json
import logging
import os
import re
import subprocess
import tempfile
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import yaml


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def sha256_file(path: str | Path, chunk_size: int = 1024 * 1024) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        while True:
            chunk = fh.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def git_commit_info(repo_root: str | Path = ".") -> dict[str, Any]:
    root = str(Path(repo_root).resolve())
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=root, stderr=subprocess.DEVNULL, text=True
        ).strip()
        status = subprocess.check_output(
            ["git", "status", "--porcelain"], cwd=root, stderr=subprocess.DEVNULL, text=True
        ).strip()
        return {"commit": commit, "dirty": bool(status)}
    except Exception:
        return {"commit": "unknown", "dirty": None}


def load_yaml(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    if not isinstance(data, dict):
        raise ValueError(f"Expected YAML mapping in {path}")
    return data


def atomic_write_text(path: str | Path, text: str, encoding: str = "utf-8") -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=target.parent, prefix=f".{target.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding=encoding, newline="") as fh:
            fh.write(text)
        os.replace(tmp_name, target)
    except Exception:
        if os.path.exists(tmp_name):
            os.remove(tmp_name)
        raise


def atomic_write_json(path: str | Path, payload: Any) -> None:
    atomic_write_text(path, json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def atomic_write_csv(path: str | Path, rows: list[dict[str, Any]], fieldnames: list[str] | None = None) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    cols = fieldnames or (list(rows[0].keys()) if rows else [])
    fd, tmp_name = tempfile.mkstemp(dir=target.parent, prefix=f".{target.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8-sig", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=cols)
            if cols:
                writer.writeheader()
                writer.writerows(rows)
        os.replace(tmp_name, target)
    except Exception:
        if os.path.exists(tmp_name):
            os.remove(tmp_name)
        raise


def atomic_write_jsonl(path: str | Path, rows: list[dict[str, Any]]) -> None:
    atomic_write_text(
        path,
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )


def select_stages(
    stages: list[str],
    *,
    from_stage: str | None = None,
    only: list[str] | None = None,
    skip: list[str] | None = None,
) -> list[str]:
    known = set(stages)
    requested_only = {
        item.strip()
        for value in (only or [])
        for item in value.split(",")
        if item.strip()
    }
    requested_skip = {
        item.strip()
        for value in (skip or [])
        for item in value.split(",")
        if item.strip()
    }
    unknown = (requested_only | requested_skip | ({from_stage} if from_stage else set())) - known
    if unknown:
        raise ValueError(f"Unknown pipeline stage(s): {sorted(unknown)}")
    if from_stage and requested_only:
        raise ValueError("--from and --only cannot be used together")
    if from_stage:
        selected = stages[stages.index(from_stage) :]
    elif requested_only:
        selected = [stage for stage in stages if stage in requested_only]
    else:
        selected = list(stages)
    return [stage for stage in selected if stage not in requested_skip]


def validate_seed_csv(path: str | Path) -> dict[str, Any]:
    seed_path = Path(path)
    required = {"CVR-nummer", "Navn", "Website", "Postnr.", "By", "Hovedbranche"}
    try:
        raw = seed_path.read_text(encoding="utf-8-sig")
    except UnicodeDecodeError as exc:
        raise ValueError(f"Seed CSV is not valid UTF-8: {seed_path}") from exc
    if not raw.strip():
        raise ValueError(f"Seed CSV is empty: {seed_path}")
    try:
        dialect = csv.Sniffer().sniff(raw[:8192], delimiters=",;\t")
    except csv.Error as exc:
        raise ValueError(f"Could not detect CSV delimiter in {seed_path}") from exc
    reader = csv.DictReader(io.StringIO(raw), dialect=dialect)
    columns = set(reader.fieldnames or [])
    missing = sorted(required - columns)
    if missing:
        raise ValueError(f"Seed CSV missing required columns: {missing}")

    rows = list(reader)
    cvr_counts = Counter(str(row.get("CVR-nummer") or "").strip() for row in rows if str(row.get("CVR-nummer") or "").strip())
    domains: Counter[str] = Counter()
    invalid_postal: list[str] = []
    missing_postal: list[str] = []
    missing_websites: list[str] = []
    for row_no, row in enumerate(rows, start=2):
        cid = str(row.get("CVR-nummer") or "").strip() or f"row-{row_no}"
        postal = str(row.get("Postnr.") or "").strip()
        if not postal:
            missing_postal.append(cid)
        elif not re.fullmatch(r"\d{4}", postal) or not 1000 <= int(postal) <= 9999 or postal.startswith("38") or postal.startswith("39"):
            invalid_postal.append(f"{cid}:{postal}")
        website = str(row.get("Website") or "").strip()
        if not website:
            missing_websites.append(cid)
            continue
        parsed = urlsplit(website if "://" in website else f"https://{website}")
        domain = (parsed.hostname or "").lower().removeprefix("www.").rstrip(".")
        if domain:
            domains[domain] += 1

    duplicate_cvrs = sorted(cvr for cvr, count in cvr_counts.items() if count > 1)
    duplicate_domains = sorted(domain for domain, count in domains.items() if count > 1)
    if duplicate_cvrs:
        raise ValueError(f"Duplicate CVR numbers in seed: {duplicate_cvrs[:10]}")
    return {
        "rows": len(rows),
        "delimiter": dialect.delimiter,
        "duplicate_cvrs": duplicate_cvrs,
        "duplicate_domains": duplicate_domains,
        "missing_postal": missing_postal,
        "invalid_or_non_dk_postal": invalid_postal,
        "missing_websites": missing_websites,
    }


def load_spatial_classification(path: str | Path) -> dict[str, Any]:
    cfg = load_yaml(path)
    urban = {str(c).strip().zfill(3) for c in cfg["urban_kommune_codes"]}
    peripheral = {str(c).strip().zfill(3) for c in cfg["peripheral_kommune_codes"]}
    overlap = sorted(urban & peripheral)
    if overlap:
        raise ValueError(f"Municipality codes in both urban and peripheral: {overlap}")
    tier_map = {c: "urban" for c in urban}
    tier_map.update({c: "peripheral" for c in peripheral})

    group_by_kommune: dict[str, str] = {}
    group_labels: dict[str, str] = {}
    group_order: list[str] = []
    raw_groups = cfg.get("dst_groups") or {}
    if isinstance(raw_groups, dict):
        for gkey, gmeta in raw_groups.items():
            group_order.append(str(gkey))
            label = str(gmeta.get("label", gkey)) if isinstance(gmeta, dict) else str(gkey)
            codes = gmeta.get("kommune_codes", []) if isinstance(gmeta, dict) else gmeta
            group_labels[str(gkey)] = label
            for raw_c in codes:
                code = str(raw_c).strip().zfill(3)
                if code in group_by_kommune:
                    raise ValueError(f"Duplicate municipality {code} in dst_groups ({path})")
                group_by_kommune[code] = str(gkey)

    return {
        "classification_version": str(cfg["classification_version"]),
        "method": str(cfg["method"]),
        "urban_codes": sorted(urban),
        "peripheral_codes": sorted(peripheral),
        "tier_by_kommune": tier_map,
        "group_by_kommune": group_by_kommune,
        "group_labels": group_labels,
        "group_order": group_order,
        "sha256": sha256_file(path),
        "path": str(Path(path).as_posix()),
    }


def setup_run_logger(log_path: str | Path, name: str = "pipeline") -> logging.Logger:
    target = Path(log_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s", datefmt="%Y-%m-%dT%H:%M:%SZ")
    fh = logging.FileHandler(target, encoding="utf-8")
    fh.setFormatter(fmt)
    sh = logging.StreamHandler()
    sh.setFormatter(fmt)
    logger.addHandler(fh)
    logger.addHandler(sh)
    return logger


def write_stage_status(
    status_path: str | Path,
    stage: str,
    status: str,
    *,
    inputs_sha256: dict[str, str] | None = None,
    outputs_sha256: dict[str, str] | None = None,
    details: dict[str, Any] | None = None,
) -> dict[str, Any]:
    path = Path(status_path)
    state: dict[str, Any] = {}
    if path.exists():
        state = json.loads(path.read_text(encoding="utf-8"))
    state[stage] = {
        "status": status,
        "updated_at_utc": utc_now_iso(),
        "inputs_sha256": inputs_sha256 or {},
        "outputs_sha256": outputs_sha256 or {},
        "details": details or {},
    }
    atomic_write_json(path, state)
    return state


def verify_stage_completed(status_path: str | Path, stage: str) -> dict[str, Any]:
    path = Path(status_path)
    if not path.exists():
        raise FileNotFoundError(f"Missing stage status file: {path}")
    state = json.loads(path.read_text(encoding="utf-8"))
    entry = state.get(stage)
    if not entry or entry.get("status") != "completed":
        raise RuntimeError(
            f"Stage '{stage}' is not marked completed in {path} (found: {entry})"
        )
    for out_file, expected_hash in (entry.get("outputs_sha256") or {}).items():
        p = Path(out_file)
        if not p.exists():
            raise FileNotFoundError(f"Expected Stage 1 output missing: {p}")
        actual_hash = sha256_file(p)
        if actual_hash != expected_hash:
            raise RuntimeError(
                f"SHA-256 mismatch for {p}: expected {expected_hash[:12]}..., got {actual_hash[:12]}..."
            )
    return entry
