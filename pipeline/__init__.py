"""Lightweight two-pipeline infrastructure (Phase 1 & Phase 2).

Modules:
  - pipeline.common       : hashing, atomic IO, stage status markers, YAML & logging
  - pipeline.run_main     : Pipeline 1 (local baseline + separated BGE spatial + audit export)
  - pipeline.run_verifier : Pipeline 2 (checksum-bound LLM verifier + separated verified spatial)
"""
