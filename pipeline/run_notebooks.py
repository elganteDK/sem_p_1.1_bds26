"""Copy and execute Run 2/3 notebooks into ``outputs/<run_id>/notebooks/``.

Never overwrites historical notebooks under ``notebooks/``. Passes
``PIPELINE_RUN_DIR`` and ``PIPELINE_RUN_ID`` as environment variables so
notebooks can read the selected run directory dynamically, merges per-notebook
SHA-256 provenance when executing subsets, and prunes stale notebook filenames
on full-suite runs.

Usage:
    python -m pipeline.run_notebooks --config configs/run2_repro.yaml
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

from pipeline.common import load_yaml, setup_run_logger, sha256_file, write_stage_status

DEFAULT_NOTEBOOKS: tuple[str, ...] = (
    "notebooks/run2_corpus_nlp_audit.ipynb",
    "notebooks/run2_representation_comparison.ipynb",
    "notebooks/run2_modeling_and_llm_eval.ipynb",
    "notebooks/run2_llm_verification_audit.ipynb",
    "notebooks/run2_spatial_lq_statbank.ipynb",
    "notebooks/run2_spatial_autocorrelation.ipynb",
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Execute notebooks into outputs/<run_id>/notebooks/.")
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--notebook", action="append", default=None, help="Specific notebook(s) to run")
    parser.add_argument(
        "--keep-stale",
        action="store_true",
        help="Keep unreferenced *.ipynb files in outputs/<run_id>/notebooks/ during a full-suite run",
    )
    args = parser.parse_args()

    cfg = load_yaml(args.config)
    run_dir = Path(cfg["output_root"]).resolve()
    nb_out_dir = run_dir / "notebooks"
    nb_out_dir.mkdir(parents=True, exist_ok=True)
    logger = setup_run_logger(run_dir / "run.log", name=f"run_notebooks.{cfg['run_id']}")

    full_suite = args.notebook is None
    sources = [Path(p) for p in (args.notebook or DEFAULT_NOTEBOOKS)]
    env = os.environ.copy()
    env["PIPELINE_RUN_DIR"] = str(run_dir)
    env["PIPELINE_RUN_ID"] = str(cfg["run_id"])
    env["PIPELINE_REPO_ROOT"] = str(Path.cwd().resolve())

    status_path = run_dir / "stage_status.json"
    existing_inputs: dict[str, str] = {}
    existing_outputs: dict[str, str] = {}
    if not full_suite and status_path.exists():
        prior = json.loads(status_path.read_text(encoding="utf-8")).get("notebooks", {})
        existing_inputs = {
            k: v for k, v in (prior.get("inputs_sha256") or {}).items() if Path(k).exists()
        }
        existing_outputs = {
            k: v for k, v in (prior.get("outputs_sha256") or {}).items() if Path(k).exists()
        }

    if full_suite and not args.keep_stale:
        expected_names = {s.name for s in sources}
        for existing in sorted(nb_out_dir.glob("*.ipynb")):
            if existing.name not in expected_names:
                logger.info("Removing stale orphaned notebook output: %s", existing)
                existing.unlink()

    inputs_sha: dict[str, str] = dict(existing_inputs)
    outputs_sha: dict[str, str] = dict(existing_outputs)
    for src in sources:
        if not src.exists():
            raise FileNotFoundError(f"Missing notebook: {src}")
        inputs_sha[src.as_posix()] = sha256_file(src)
        dst = nb_out_dir / src.name
        shutil.copy2(src, dst)
        logger.info("Executing notebook copy: %s (PIPELINE_RUN_DIR=%s)", dst, run_dir)
        subprocess.run(
            [sys.executable, "-m", "jupyter", "nbconvert", "--to", "notebook", "--execute", "--inplace", str(dst)],
            check=True,
            env=env,
        )
        rel_dst = dst.relative_to(Path.cwd().resolve()).as_posix() if dst.is_relative_to(Path.cwd().resolve()) else dst.as_posix()
        # Clean any duplicate absolute-path key from older runs
        outputs_sha.pop(dst.as_posix(), None)
        outputs_sha[rel_dst] = sha256_file(dst)

    write_stage_status(
        status_path,
        "notebooks",
        "completed",
        inputs_sha256=inputs_sha,
        outputs_sha256=outputs_sha,
        details={"count": len(outputs_sha), "executed_in_last_call": len(sources)},
    )
    logger.info("Executed %d notebook(s) (%d tracked total) -> %s", len(sources), len(outputs_sha), nb_out_dir)


if __name__ == "__main__":
    main()
