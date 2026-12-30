# Mapping the geographical distribution of AI-related businesses in Denmark.
 A website-based text analysis and classification approach
#


This project investigates whether **company website text** can reveal where Denmark's AI-marketing firms are located—and to what extent AI activity extends beyond the major urban centres.

It implements an end-to-end, reproducible pipeline:

1. **Web crawling & scraping** (`ai_web_crawler/`) — Scrapy + Playwright fallback obeying `robots.txt`.
2. **Bilingual NLP preprocessing** (`ai_nlp/`, `ai_web_crawler/process_run2.py`) — extracts offering-page prose (`home`, `solution`, `service`), detects Danish (`da`) vs. English (`en`), deduplicates, and flags AI keywords.
3. **Stage-1 ML classification** (independent TF-IDF and `BAAI/bge-m3` baselines; BGE-M3 uses fixed Logistic Regression `bge_m3__logreg_v3.joblib`).
4. **Stage-2 LLM verification (optional, pluggable)** (`pipeline/run_verifier.py`) — checks flagged firms' top paragraphs against codebook_v1.0.md using **Gemini** or local **Gemma 4** (via Ollama).
5. **Spatial & Location Quotient (LQ) analysis** (`ai_spatial/`) — maps firms to Denmark's 98 municipalities via GeoNames DK and benchmarks against Statistics Denmark `GF12` (2024, `414,663` active enterprises).
6. **Reproducible audit & notebooks** (`pipeline/score_audit.py`, `notebooks/run2_*.ipynb`).

---

## Data Sources & Expected Inputs

Raw scraped HTML, large corpora, `data/` and trained `.joblib` model binaries are excluded from the code submission. To run the full pipeline on a new dataset (**Run 3**), place the following inputs under `data/`:

| File Path | Source | Purpose |
| :--- | :--- | :--- |
| `data/processed/run3_seed.csv` | Danish Central Business Register (CVR / Virk) export | Seed list of companies to crawl. Required UTF-8 columns: `CVR-nummer,Navn,Website,Postnr.,By,Hovedbranche` (see `tests/fixtures/smoke_seed.csv` for an example). |
| `data/external/geonames_dk.zip` | [GeoNames Denmark Postal Codes](https://download.geonames.org/export/zip/) (`DK.zip`) | Maps 4-digit Danish postal codes (`Postnr.`) to the 98 municipalities. |
| `data/external/statbank_GF12_enterprises_2024_coded.csv` | [Statistics Denmark StatBank `GF12`](https://www.statbank.dk/GF12) (2024, `TOT` Industry total) | Official active enterprise counts per municipality (`414,663` total DK enterprises) used as the Location Quotient (LQ) denominator. |
| `data/external/github_post_kom.json` | Danish municipality boundary GeoJSON (98 municipalities) | Polygon geometry for choropleths, spatial weights, Moran's I, and LISA. |
| `data/external/island_links.csv` | Curated ferry/bridge contiguity links | Connects island municipalities for spatial weights (`islands` spec). |
| `data/processed/run2_bge_m3_v3/bge_m3__logreg_v3.joblib` | Trained Stage-1 model (produced by `scripts/run_bge_m3_colab.py`) | Fixed Platt-calibrated BGE-M3 Logistic Regression classifier (`retrain: false`). |
| `data/processed/models_tfidf_v3/artifacts/tfidf__*_v3.joblib` | Trained TF-IDF `v3` baselines (produced by `ai_modeling/retrain_tfidf_v3.py`) | Fixed TF-IDF Random Forest & Logistic Regression baselines. |

Municipality urban/peripheral tiers are version-controlled directly in `configs/spatial_classification_v1.yaml` (16 urban / 82 peripheral) and `configs/spatial_classification_dst_v1.yaml` (official Statistics Denmark 5-tier *Kommunegrupper*).

---

## Installation

Requires **Python 3.12** (tested on Windows PowerShell).

```powershell
# 1. Create and activate virtual environment
python -m venv semp1.1_venv
.\semp1.1_venv\Scripts\Activate.ps1

# 2. Install Python dependencies
pip install -r requirements.txt

# 3. Install Playwright Chromium browser (needed for crawling JS-rendered websites)
playwright install chromium

# 4. (Optional) Configure Gemini API key for live Stage-2 LLM verification
copy .env.example .env
# Edit .env and set GEMINI_API_KEY
```

For local open-weights Stage-2 verification with **Gemma 4**, install [Ollama](https://ollama.com/) and pull the model:

```powershell
ollama pull gemma4:e4b
```

---

## How to Run on a New Dataset (Run 3)

Run 3 reuses the existing crawler, bilingual NLP processor (`process_run2`), and fixed Run 2 Stage-1 classifiers (`retrain: false`, SHA-256 pinned) so results are directly comparable across runs. All outputs are isolated under `outputs/run3/`. *(Commands below assume your virtual environment is activated.)*

### Step 1: Configure Run 3 and Dry-Run Preflight

```powershell
copy configs\run3_template.yaml configs\run3.yaml
# Edit configs\run3.yaml and set inputs.seed_csv to your seed CSV path

# Validate seed CSV format, external spatial files, and model SHA-256 without crawling
python -m pipeline.run_from_seed --config configs/run3.yaml --dry-run
```

### Step 2: Run Stage 1 End-to-End (Crawl → NLP → ML Scoring → Spatial LQ)

```powershell
# Full Stage 1: crawl -> nlp -> tfidf_score -> bge_score -> spatial_bge + spatial_tfidf + audit export
python -m pipeline.run_from_seed --config configs/run3.yaml

# Resume from a specific stage if interrupted (stages: crawl, nlp, tfidf_score, bge_score, main)
python -m pipeline.run_from_seed --config configs/run3.yaml --from nlp
```

### Step 3: Run Stage 2 Live LLM Verification (Optional)

Stage 2 verifies Stage 1's SHA-256 checksums before running and writes resumable checkpoints under `outputs/run3/verifiers/<verifier_id>/`.

```powershell
# Preview firm/paragraph counts without calling an LLM
python -m pipeline.run_verifier --config configs/run3.yaml --verifier gemini_live --dry-run

# Run live verification with Gemini (use --max-firms N for a small test batch)
python -m pipeline.run_verifier --config configs/run3.yaml --verifier gemini_live

# Or run locally with Ollama Gemma 4 (zero API cost)
python -m pipeline.run_verifier --config configs/run3.yaml --verifier gemma4_live
```

### Step 4: Run Spatial Autocorrelation

Computes Global Moran's I and LISA to  `outputs/run3/spatial_autocorrelation/`:

```powershell
python -m pipeline.run_spatial_autocorrelation --config configs/run3.yaml
```

### Step 5: Generate Executed Notebooks for Run 3

Copies the 6 source notebooks from `notebooks/` into `outputs/run3/notebooks/` and executes them against `PIPELINE_RUN_DIR=outputs/run3` without overwriting the source notebooks:

```powershell
python -m pipeline.run_notebooks --config configs/run3.yaml
```

Included notebooks (`notebooks/`):
- `run2_corpus_nlp_audit.ipynb` — scraping yield, language split
- `run2_representation_comparison.ipynb` — TF-IDF vs. BGE-M3 sparsity, embeddings, PCA
- `run2_modeling_and_llm_eval.ipynb` — benchmark evaluation, PR curves, confusion matrices
- `run2_llm_verification_audit.ipynb` — Gemini vs. Gemma 4 verification funnel & disagreements
- `run2_spatial_lq_statbank.ipynb` — municipality coverage, GF12 LQ rankings, choropleths, Lorenz curve
- `run2_spatial_autocorrelation.ipynb` — Global Moran's I, LISA, Getis-Ord $G_i^*$, GLM residual tests, correlogram

*(Pass `--notebook notebooks/run2_spatial_lq_statbank.ipynb` to run a single notebook.)*

### Step 6: Score Manual Audits & Compare Against Run 2

```powershell
# Score manual audit CSVs after filling in manual_label (0 or 1)
python -m pipeline.score_audit `
  --audit-dir outputs/run3/verifiers/gemini_live/audit `
  --pred-col llm_verified_ai_ge1

# Side-by-side spatial LQ & autocorrelation comparison vs. Run 2
python -m pipeline.compare_runs --run-a outputs/run2_repro --run-b outputs/run3
```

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
codebook_v1.0.md                       # Coding rules (1A-1C positive, 0A-0E negative)
docs/notes/automation.md               # Two-pipeline automation design specification
data/                                  # Local datasets & historical artefacts (git-ignored)
outputs/                               # Generated isolated pipeline run folders
```
