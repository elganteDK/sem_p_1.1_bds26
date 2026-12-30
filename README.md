# Identifying and Mapping AI-Marketing Firms in Denmark

This project investigates whether **company website text** can reveal where Denmark's AI-marketing firms are located—and to what extent AI activity extends beyond the major urban centres.

It implements an end-to-end, reproducible pipeline:

1. **Web crawling & scraping** (`ai_web_crawler/`) — Scrapy + Playwright fallback obeying `robots.txt`.
2. **Bilingual NLP preprocessing** (`ai_nlp/`, `ai_web_crawler/process_run2.py`) — extracts offering-page prose (`home`, `solution`, `service`), detects Danish (`da`) vs. English (`en`), deduplicates, and flags AI keywords.
3. **Stage-1 ML classification** (independent TF-IDF and `BAAI/bge-m3` baselines; BGE-M3 uses fixed Platt-calibrated Logistic Regression `bge_m3__logreg_v3.joblib`).
4. **Stage-2 LLM verification (optional, pluggable)** (`pipeline/run_verifier.py`) — checks flagged firms' top paragraphs against [codebook_v1.0.md](codebook_v1.0.md) using **Gemini** or local **Gemma 4** (via Ollama).
5. **Spatial & Location Quotient (LQ) analysis** (`ai_spatial/`) — maps firms to Denmark's 98 municipalities via GeoNames DK and benchmarks against Statistics Denmark `GF12` (2024, `414,663` active enterprises).
6. **Reproducible audit & notebooks** (`pipeline/score_audit.py`, `notebooks/run2_*.ipynb`).

## Installation

Requires **Python 3.12** (tested on Windows PowerShell).

```powershell
# 1. Create and activate virtual environment
python -m venv semp1.1_venv
.\semp1.1_venv\Scripts\Activate.ps1

# 2. Install Python dependencies
pip install -r requirements.txt

# 3. Install Playwright Chromium browser (only needed for crawling)
playwright install chromium

# 4. (Optional) Configure Gemini API key for live Stage-2 verification
copy .env.example .env
# Edit .env and set GEMINI_API_KEY
```

For local open-weights verification with **Gemma 4**, install [Ollama](https://ollama.com/) and pull the model:

```powershell
ollama pull gemma4:e4b
```

---

## How to Run

### 1. Reproduce Historical Run 2 (Zero API Cost)

Writes isolated outputs to `outputs/run2_repro/` using the frozen `v1` municipality classification (`configs/spatial_classification_v1.yaml`) and verifies checksum-identified Stage 1 → Verifier handoffs:

```powershell
# Pipeline 1: preflight + bind Stage 1 + TF-IDF/BGE baseline spatial LQ + audit samples
.\semp1.1_venv\Scripts\python.exe -m pipeline.run_main --config configs/run2_repro.yaml

# Select, resume, or skip stages (preflight checks still run for prerequisite validation)
.\semp1.1_venv\Scripts\python.exe -m pipeline.run_main --config configs/run2_repro.yaml --only spatial_bge
.\semp1.1_venv\Scripts\python.exe -m pipeline.run_main --config configs/run2_repro.yaml --from bge_score --skip audit_bge

# Pipeline 2: checksum-bound LLM-verified spatial LQ (separated from spatial_bge/)
.\semp1.1_venv\Scripts\python.exe -m pipeline.run_verifier --config configs/run2_repro.yaml --verifier gemini_historical
.\semp1.1_venv\Scripts\python.exe -m pipeline.run_verifier --config configs/run2_repro.yaml --verifier gemma4_historical

# Run smoke tests (SHA-256 handoff, tampered-checksum fail-fast, 98/98 GF12 coverage)
.\semp1.1_venv\Scripts\python.exe -m pipeline.smoke_test
```

### 2. Run a New Seed Dataset (Run 3)

Uses the **existing** crawler, NLP processor (`process_run2`), and **fixed** Run 2 classifier (`bge_m3__logreg_v3.joblib`, SHA-256 pinned, `retrain: false`):

```powershell
copy configs\run3_template.yaml configs\run3.yaml
# Change inputs.seed_csv; generated intermediate and final paths stay under outputs/run3/

# Dry run (validates seed CSV & fixed model SHA-256 without crawling)
.\semp1.1_venv\Scripts\python.exe -m pipeline.run_from_seed --config configs/run3.yaml --dry-run

# Full Stage 1: crawl -> NLP -> fixed BGE-M3 scoring -> spatial_bge + audit export
.\semp1.1_venv\Scripts\python.exe -m pipeline.run_from_seed --config configs/run3.yaml

# Stage selectors are available on run_from_seed (crawl, nlp, tfidf_score, bge_score, main)
.\semp1.1_venv\Scripts\python.exe -m pipeline.run_from_seed --config configs/run3.yaml --from nlp

# Stage 2: live LLM verification (supports --dry-run and --max-firms guardrails; resumable)
.\semp1.1_venv\Scripts\python.exe -m pipeline.run_verifier --config configs/run3.yaml --verifier gemini_live --dry-run
.\semp1.1_venv\Scripts\python.exe -m pipeline.run_verifier --config configs/run3.yaml --verifier gemini_live

# Compare two runs side-by-side
.\semp1.1_venv\Scripts\python.exe -m pipeline.compare_runs --run-a outputs/run2_repro --run-b outputs/run3

# Recompute Run 2 company-level held-out evaluation from cached predictions
.\semp1.1_venv\Scripts\python.exe -m ai_modeling.evaluate_company_run2

# Recompute Global Moran's I and LISA from cached Run 2 spatial outputs
.\semp1.1_venv\Scripts\python.exe -m ai_spatial.spatial_autocorrelation
```

### 3. Score Manual Audits

After filling in `manual_label` (`0` or `1`) in any exported audit CSV:

```powershell
.\semp1.1_venv\Scripts\python.exe -m pipeline.score_audit `
  --audit-dir outputs/run2_repro/verifiers/gemini_historical/audit `
  --pred-col llm_verified_ai_ge1
```

The pipeline exports:

- BGE baseline samples: `audit/bge_flagged_sample.csv` and `audit/bge_negative_sample.csv`
- Per-verifier samples: `confirmed_sample.csv`, `rejected_sample.csv`, and `borderline_sample.csv`
- Cross-model disagreements: `audit/model_comparison_sample.csv`

Scoring writes `audit_metrics.json` beside the selected audit CSVs.

### 4. View or Re-Run Notebooks

Source Run 2 notebooks live in `notebooks/`:

- `notebooks/run2_corpus_nlp_audit.ipynb` — scraping yield, language split, DB07 sectors, v3 split
- `notebooks/run2_representation_comparison.ipynb` — side-by-side TF-IDF/BGE-M3 construction, sparsity, embeddings, PCA, and interpretation
- `notebooks/run2_modeling_and_llm_eval.ipynb` — 272-row benchmark, PR curves, confusion matrices
- `notebooks/run2_llm_verification_audit.ipynb` — Gemini vs. Gemma 4 funnel, rule counts, disagreements
- `notebooks/run2_spatial_lq_statbank.ipynb` — sample coverage, municipality representation, BGE/Gemini/Gemma LQ sensitivity, low-count warnings, rankings, choropleths, and concentration/Lorenz diagnostics
- `notebooks/run2_spatial_autocorrelation.ipynb` — Global Moran's I, LISA, Getis-Ord $G_i^*$, quasi-binomial GLM residual tests, and distance-ring correlogram

To execute isolated copies into `outputs/<run_id>/notebooks/` without overwriting originals:

```powershell
.\semp1.1_venv\Scripts\python.exe -m pipeline.run_notebooks --config configs/run2_repro.yaml
```

You may pass `--notebook` multiple times to execute selected notebooks. Executed copies inherit `PIPELINE_RUN_DIR`, so figures and tables read from the selected run instead of mutating historical Run 2 artefacts.

### 5. Run Tests

```powershell
# Complete test suite
.\semp1.1_venv\Scripts\python.exe -m unittest discover -s tests -p "test_*.py" -v

# Focused automation guardrails
.\semp1.1_venv\Scripts\python.exe -m unittest tests.test_pipeline_automation -v
```

---

## Generated Run Contract

Each run is isolated below `outputs/<run_id>/`:

```text
metadata.json
run.log
stage_status.json
corpus/                         # from_seed: corpus summary and paragraph pool
bge_raw/                        # from_seed: fixed-model paragraph and firm predictions
tfidf_raw/                      # from_seed: TF-IDF paragraph and firm predictions
predictions/                    # normalized BGE firm tables consumed by Stage 2
spatial_tfidf/                  # TF-IDF baseline municipality LQ
spatial_bge/                    # BGE baseline municipality LQ
audit/
  bge_flagged_sample.csv
  bge_negative_sample.csv
  model_comparison_sample.csv
verifiers/<verifier_id>/
  verify_responses.jsonl        # live-mode resumable checkpoint, when applicable
  verified_firms.csv
  verifier_metadata.json
  verifier_status.json
  audit/
  spatial_verified/
notebooks/                      # executed copies of source notebooks
comparison/                     # optional cross-run report
```

Stage 2 refuses to consume the Stage 1 handoff unless `bge_score` is marked completed and all recorded output SHA-256 checksums match.

---

## Project Structure

```text
configs/
  spatial_classification_v1.yaml       # Frozen 16 urban / 82 peripheral kommune_code list (v1)
  spatial_classification_dst_v1.yaml   # Official Statistics Denmark 5-tier Kommunegrupper sensitivity
  run2_repro.yaml                      # Historical Run 2 reproduction config
  run3_template.yaml                   # Template for new seed datasets (Run 3+)
pipeline/
  common.py                            # SHA-256 hashing, atomic writes, seed validation, stage controls, logging
  adapters.py                          # Pluggable Gemini & Ollama adapters (per-row provenance)
  run_main.py                          # Pipeline 1: local baseline + spatial_bge + audit export
  run_verifier.py                      # Pipeline 2: checksum-bound verifier + spatial_verified
  run_spatial_autocorrelation.py       # Pipeline 3: Global Moran's I, LISA, Gi*, and SQ3 robustness tests
  run_from_seed.py                     # End-to-end wrapper reusing existing crawler/NLP/fixed BGE model
  run_notebooks.py                     # Executes notebook copies into outputs/<run_id>/notebooks/
  score_audit.py                       # Scores filled manual_label CSVs -> audit_metrics.json
  compare_runs.py                      # Side-by-side LQ comparison across two runs
  smoke_test.py                        # Guardrail & handoff verification tests
tests/
  test_pipeline_automation.py          # Seed, stage-selector, config, and notebook contract tests
  fixtures/smoke_seed.csv              # Tiny 3-company seed fixture
ai_web_crawler/                        # Scrapy/Playwright crawler & Run 2 NLP processor
ai_nlp/                                # Language detector, paragraph reconstruction, keyword rules
ai_modeling/                           # Training, evaluation, Gemini verification scripts
ai_spatial/                            # GeoNames DK mapping, StatBank GF12 LQ, spatial autocorrelation
notebooks/                             # Run 2 analysis notebooks (6 notebooks, separated by concern)
scripts/                               # Colab scripts (BGE-M3, Gemma 4 Ollama) & notebook generator
reports/final_results.md               # Full Run 2 benchmark, spatial LQ, and autocorrelation findings
methodology.md                         # Full methodology documentation
codebook_v1.0.md                       # Coding rules (1A-1C positive, 0A-0E negative)
docs/notes/automation.md               # Two-pipeline automation design specification
data/                                  # Local datasets & historical artefacts (git-ignored)
outputs/                               # Generated isolated pipeline run folders
```
