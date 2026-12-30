"""Pipeline Stage: Checksum-bound Spatial Autocorrelation & Sub-Question 3 Runner.

Promotes EB-Rate Moran's I, LISA, Getis-Ord Gi*, distance correlogram, and SQ3
quasi-binomial GLM / regional exclusion tests to a first-class pipeline stage
tracked in ``outputs/<run_id>/stage_status.json`` (so notebooks act as pure
read-only visual consumers rather than running heavy Monte Carlo simulations as
a hidden side effect).

Usage:
    python -m pipeline.run_spatial_autocorrelation --config configs/run2_repro.yaml
"""
from __future__ import annotations

import argparse
from pathlib import Path

from ai_spatial.spatial_autocorrelation import (
    analyze_spatial_autocorrelation,
    resolve_run_inputs,
)
from pipeline.common import (
    load_yaml,
    setup_run_logger,
    sha256_file,
    verify_stage_completed,
    write_stage_status,
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Execute checksum-bound spatial autocorrelation analysis for a pipeline run."
    )
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--primary-classifier", type=str, default=None)
    parser.add_argument("--permutations", type=int, default=None)
    parser.add_argument("--sensitivity-permutations", type=int, default=None)
    args = parser.parse_args()

    cfg = load_yaml(args.config)
    run_dir = Path(cfg["output_root"]).resolve()
    sp_cfg = cfg["spatial"]
    out_dir = run_dir / "spatial_autocorrelation"
    out_dir.mkdir(parents=True, exist_ok=True)
    logger = setup_run_logger(run_dir / "run.log", name=f"spatial_autocorr.{cfg['run_id']}")

    # Verify Stage 1 spatial baseline is completed and untampered
    bge_sp_entry = verify_stage_completed(run_dir / "stage_status.json", "spatial_bge")
    inputs_sha = dict(bge_sp_entry.get("outputs_sha256") or {})

    # Verify any completed verifiers under run_dir/verifiers/
    verifiers_root = run_dir / "verifiers"
    if verifiers_root.exists():
        for v_status in sorted(verifiers_root.glob("*/verifier_status.json")):
            v_entry = verify_stage_completed(v_status, "verify_and_spatial")
            inputs_sha.update(v_entry.get("outputs_sha256") or {})

    geojson_path = Path(sp_cfg["geojson_path"]).resolve()
    island_links = Path(sp_cfg.get("island_links_csv", "data/external/island_links.csv")).resolve()
    dst_typology_yaml = (
        Path(sp_cfg["sensitivity_classification_yaml"]).resolve()
        if sp_cfg.get("sensitivity_classification_yaml")
        else None
    )
    inputs_sha[geojson_path.as_posix()] = sha256_file(geojson_path)
    if island_links.exists():
        inputs_sha[island_links.as_posix()] = sha256_file(island_links)
    if dst_typology_yaml is not None and dst_typology_yaml.exists():
        inputs_sha[dst_typology_yaml.as_posix()] = sha256_file(dst_typology_yaml)

    primary_clf = str(args.primary_classifier or sp_cfg.get("primary_classifier", "bge_ge1"))
    perms = int(args.permutations or sp_cfg.get("autocorrelation_permutations", 99_999))
    sens_perms = int(
        args.sensitivity_permutations
        or sp_cfg.get("autocorrelation_sensitivity_permutations", 9_999)
    )
    seed = int(cfg.get("random_seed", 42))

    mun_csv, company_map_csv = resolve_run_inputs(run_dir, Path.cwd().resolve(), out_dir)
    logger.info(
        "Running spatial autocorrelation (primary=%s, perms=%d, sens_perms=%d, dst_typology=%s) -> %s",
        primary_clf,
        perms,
        sens_perms,
        dst_typology_yaml.name if dst_typology_yaml else "none",
        out_dir,
    )
    report = analyze_spatial_autocorrelation(
        municipality_csv=mun_csv,
        company_map_csv=company_map_csv,
        geojson_path=geojson_path,
        island_links_path=island_links,
        dst_classification_yaml=dst_typology_yaml,
        output_dir=out_dir,
        primary_classifier=primary_clf,
        permutations=perms,
        sensitivity_permutations=sens_perms,
        seed=seed,
    )

    cwd = Path.cwd().resolve()
    outputs_sha = {
        (p.relative_to(cwd).as_posix() if p.is_relative_to(cwd) else p.as_posix()): sha256_file(p)
        for p in sorted(out_dir.iterdir())
        if p.is_file()
    }
    pg = report["primary_global"]
    write_stage_status(
        run_dir / "stage_status.json",
        "spatial_autocorrelation",
        "completed",
        inputs_sha256=inputs_sha,
        outputs_sha256=outputs_sha,
        details={
            "primary_classifier": report["primary_specification"]["classifier"],
            "n_analysed": report["analysis_set"]["n_analysed"],
            "moran_i": pg["i"],
            "p_sim": pg["p_sim"],
            "permutations": perms,
            "robust_hot_spots": report["robust_hot_spots"],
        },
    )
    logger.info(
        "spatial_autocorrelation OK: clf=%s | I=%.4f (p=%.5f) | robust_hot_spots=%d -> %s",
        report["primary_specification"]["classifier"],
        pg["i"],
        pg["p_sim"],
        len(report["robust_hot_spots"]),
        out_dir,
    )


if __name__ == "__main__":
    main()
