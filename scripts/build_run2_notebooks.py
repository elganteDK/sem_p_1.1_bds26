"""Generate the 6 Run 2 Jupyter notebooks (separation of concerns):

1. notebooks/run2_corpus_nlp_audit.ipynb
2. notebooks/run2_representation_comparison.ipynb
3. notebooks/run2_modeling_and_llm_eval.ipynb
4. notebooks/run2_llm_verification_audit.ipynb
5. notebooks/run2_spatial_lq_statbank.ipynb
6. notebooks/run2_spatial_autocorrelation.ipynb

Each notebook dynamically reads ``PIPELINE_RUN_DIR`` (with read-only fallback
to historical Run 2 artefacts when needed), uses the unified ``PROJECT_PALETTE``
and cartographic inset helpers (`Greater Copenhagen` zoom + `Bornholm` box),
and presents crisp markdown, tables, and publication-grade figures.
"""
from __future__ import annotations

from pathlib import Path

import nbformat as nbf


def md(text: str):
    return nbf.v4.new_markdown_cell(text.strip() + "\n")


def code(src: str):
    return nbf.v4.new_code_cell(src.strip() + "\n")


def new_nb(cells: list) -> nbf.NotebookNode:
    nb = nbf.v4.new_notebook(cells=cells)
    nb.metadata["kernelspec"] = {
        "display_name": "Python 3",
        "language": "python",
        "name": "python3",
    }
    nb.metadata["language_info"] = {"name": "python", "version": "3.12"}
    return nb


def build_corpus_nlp_nb() -> nbf.NotebookNode:
    return new_nb([
        md("""
# Run 2 — Corpus & NLP Quality Audit

**Concern:** Scraping yield, offering-page filtering, bilingual (`da`/`en`) paragraph pool, municipality tier coverage (`v1` baseline + official Statistics Denmark 5-tier `Kommunegrupper`), and grouped v3 train/test split (`run2_corpus_v1` & `nlp_run2_v1`).
"""),
        code("""
import json
import os
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(os.environ.get("PIPELINE_REPO_ROOT", Path.cwd())).resolve()
while not (ROOT / "data").exists() and ROOT.parent != ROOT:
    ROOT = ROOT.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
RUN_DIR = Path(os.environ.get("PIPELINE_RUN_DIR", ROOT / "outputs/run2_repro")).resolve()

from ai_spatial.plotting import PROJECT_PALETTE

CORPUS_SUMMARY = RUN_DIR / "corpus/corpus_summary.json"
if not CORPUS_SUMMARY.exists():
    CORPUS_SUMMARY = ROOT / "data/processed/run2_corpus_v1/run2_corpus_summary.json"
SPLIT_SUMMARY = ROOT / "data/processed/nlp_run2_v1/split_manifest_summary.json"
FIRMS_CSV = RUN_DIR / "predictions/bge_firms.csv"
if not FIRMS_CSV.exists():
    FIRMS_CSV = ROOT / "data/processed/run2_gemini_v1/run2_verified_firms.csv"

corpus = json.loads(CORPUS_SUMMARY.read_text(encoding="utf-8"))
split_info = json.loads(SPLIT_SUMMARY.read_text(encoding="utf-8"))
firms = pd.read_csv(FIRMS_CSV)
if "location_tier" not in firms and "location_tier_v1" in firms:
    firms["location_tier"] = firms["location_tier_v1"]

plt.rcParams["figure.dpi"] = 120
plt.rcParams["axes.spines.top"] = False
plt.rcParams["axes.spines.right"] = False
print(f"Loaded {len(firms):,} scored Run 2 firms | {corpus['paragraph_pool_total']:,} offering paragraphs")
"""),
        md("## 1. Run 2 Corpus Funnel & Headline Counts"),
        code("""
funnel = pd.DataFrame([
    ("Domains in manifest", corpus["total_domains_in_manifest"]),
    ("Corpus-eligible companies", corpus["corpus_eligible_companies"]),
    ("Scored companies (da/en offering prose)", corpus["companies_with_da_en_offering_paragraphs"]),
    ("Clean pages total", corpus["clean_pages_total"]),
    ("Offering pages (home/solution/service)", corpus["offering_pages_total"]),
    ("Unlabeled offering paragraphs (da/en)", corpus["paragraph_pool_total"]),
    ("Keyword-candidate paragraphs", corpus["paragraph_keyword_candidates"]),
], columns=["Stage", "Count"])
display(funnel)

print("SHA-256 checksums:")
for k, v in corpus["sha256"].items():
    print(f"  {k}: {v[:16]}...")
"""),
        md("## 2. Language Split, Non-Offering Page Types & Drop Reasons"),
        code("""
fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.3))

lang = corpus["paragraph_language_counts"]
axes[0].bar(
    ["Danish (da)", "English (en)"],
    [lang["da"], lang["en"]],
    color=[PROJECT_PALETTE["bge"], PROJECT_PALETTE["peripheral"]],
)
axes[0].set_title("A. Offering Paragraphs by Language", fontweight="bold")
axes[0].set_ylabel("Paragraphs")
for i, val in enumerate([lang["da"], lang["en"]]):
    axes[0].text(i, val + 1400, f"{val:,}\\n({val/sum(lang.values())*100:.1f}%)", ha="center", fontsize=9.2)
axes[0].set_ylim(0, max(lang.values()) * 1.22)

skipped = corpus["skipped_non_offering_page_types"]
axes[1].bar(list(skipped.keys()), list(skipped.values()), color=PROJECT_PALETTE["tfidf"])
axes[1].set_title("B. Skipped Non-Offering Page Types", fontweight="bold")
axes[1].set_ylabel("Pages")
for i, val in enumerate(skipped.values()):
    axes[1].text(i, val + 35, f"{val:,}", ha="center", fontsize=9.2)
axes[1].set_ylim(0, max(skipped.values()) * 1.20)

drops = {k: v for k, v in corpus["paragraph_drop_reasons"].items() if k != "too_short_chars"}
s_drops = pd.Series(drops).sort_values()
axes[2].barh(s_drops.index, s_drops.values, color=PROJECT_PALETTE["gemma4"])
axes[2].set_title("C. Paragraph Drop Reasons (excl. <55 chars)", fontweight="bold")
axes[2].set_xlabel("Dropped paragraphs")
axes[2].set_xlim(0, s_drops.max() * 1.18)
for i, val in enumerate(s_drops.values):
    axes[2].text(val + 140, i, f"{val:,}", va="center", fontsize=8.5)

plt.tight_layout()
plt.show()
print(f"Also dropped for too_short_chars (<55 chars): {corpus['paragraph_drop_reasons']['too_short_chars']:,}")
print(f"Page quarantine reasons: {corpus['page_quarantine_reasons']}")
"""),
        md("## 3. Company Sample Composition (`v1` Location Tier, Official DST 5-Tier Typology & Top DB07 Sectors)"),
        code("""
firms["db07_code"] = firms["hovedbranche"].astype(str).str.slice(0, 6)
mapped_firms = firms[firms["location_tier"].isin(["urban", "peripheral"])].copy()
tier_counts = mapped_firms["location_tier"].value_counts().reindex(["urban", "peripheral"]).fillna(0).astype(int)

top_sectors = firms["db07_code"].value_counts().head(10).sort_values()
db07_names = {
    "621000": "Computer programming",
    "622000": "Computer consultancy",
    "702000": "Business & management consulting",
    "582900": "Other software publishing",
    "721000": "Natural-science R&D",
    "692000": "Accounting & tax consultancy",
    "282900": "General-purpose machinery",
    "711290": "Other technical consultancy",
    "629000": "Other IT services",
    "631000": "IT infrastructure & hosting",
}
sector_table = (
    top_sectors.rename("Companies")
    .rename_axis("DB07 code")
    .reset_index()
    .sort_values("Companies", ascending=False)
)
sector_table["Industry"] = sector_table["DB07 code"].map(db07_names).fillna("Other")
sector_table["Label"] = sector_table["DB07 code"] + " — " + sector_table["Industry"]
display(sector_table)

has_dst = "dst_kommune_group" in firms.columns and firms["dst_kommune_group"].notna().any()
ncols = 3 if has_dst else 2
fig, axes = plt.subplots(1, ncols, figsize=(16.5 if has_dst else 13.5, 4.6))

axes[0].bar(
    ["Urban (v1)", "Peripheral (v1)"],
    tier_counts.values,
    color=[PROJECT_PALETTE["urban"], PROJECT_PALETTE["peripheral"]],
)
axes[0].set_title(f"A. Baseline v1 Tier (n = {int(tier_counts.sum()):,} mapped)", fontweight="bold")
axes[0].set_ylabel("Companies")
for i, val in enumerate(tier_counts.values):
    axes[0].text(i, val + 14, f"{val:,}\\n({val/tier_counts.sum()*100:.1f}%)", ha="center", fontsize=9)
axes[0].set_ylim(0, tier_counts.max() * 1.24)

if has_dst:
    dst_sub = firms[firms["dst_kommune_group"].astype(str).str.startswith(("1.", "2.", "3.", "4.", "5."))]
    dst_counts = dst_sub["dst_kommune_group"].value_counts().sort_index()
    dst_cols = [
        PROJECT_PALETTE["hovedstadskommuner"],
        PROJECT_PALETTE["storbykommuner"],
        PROJECT_PALETTE["provinsbykommuner"],
        PROJECT_PALETTE["oplandskommuner"],
        PROJECT_PALETTE["landkommuner"],
    ][: len(dst_counts)]
    axes[1].barh(dst_counts.index[::-1], dst_counts.values[::-1], color=dst_cols[::-1])
    axes[1].set_title("B. Official DST 5-Tier Kommunegrupper", fontweight="bold")
    axes[1].set_xlabel("Companies")
    axes[1].set_xlim(0, dst_counts.max() * 1.22)
    for i, val in enumerate(dst_counts.values[::-1]):
        axes[1].text(val + 6, i, f"{val:,} ({val/dst_counts.sum()*100:.1f}%)", va="center", fontsize=8.3)

ax_sec = axes[-1]
ax_sec.barh(sector_table["Label"].iloc[::-1], sector_table["Companies"].iloc[::-1], color="#0F766E")
ax_sec.set_title(f"{'C' if has_dst else 'B'}. Top 10 DB07 Sectors in Run 2", fontweight="bold")
ax_sec.set_xlabel("Companies")
ax_sec.set_xlim(0, sector_table["Companies"].max() * 1.18)
for i, val in enumerate(sector_table["Companies"].iloc[::-1]):
    ax_sec.text(val + 3, i, f"{val:,}", va="center", fontsize=8.5)

plt.tight_layout()
plt.show()
print(f"Overlap with Run 1 ai_web.csv: {int(firms['in_run1_ai_web'].sum())} companies | Unmapped Greenland postals: {int((~firms['location_tier'].isin(['urban', 'peripheral'])).sum())}")
"""),
        md("""
## 4. Labeled Benchmark and Company-Grouped Split (`nlp_run2_v1`)

This section distinguishes the **980-row model-development benchmark** from the
**139,300-paragraph Run 2 inference corpus**. Only the labeled benchmark combines
earlier Run 1 labels with new Run 2 labels; spatial analysis uses Run 2 alone.
"""),
        code("""
run2_strata = pd.DataFrame([
    {"Stratum": k, "Rows": v} for k, v in sorted(split_info.get("run2_sample_strata", {}).items())
])

split_summary = pd.DataFrame([
    {
        "Dataset": "Combined labeled benchmark",
        "Rows": split_info["combined_total_rows"],
        "Companies": split_info["combined_total_companies"],
        "Positive rows": 272,
        "Negative rows": split_info["combined_total_rows"] - 272,
    },
    {
        "Dataset": "Training",
        "Rows": split_info["train_rows"],
        "Companies": split_info["train_companies"],
        "Positive rows": 192,
        "Negative rows": split_info["train_rows"] - 192,
    },
    {
        "Dataset": "Held-out test",
        "Rows": split_info["test_rows"],
        "Companies": split_info["test_companies"],
        "Positive rows": 80,
        "Negative rows": split_info["test_rows"] - 80,
    },
    {
        "Dataset": "Run 2 labeling sample",
        "Rows": split_info["run2_labeling_sample_rows"],
        "Companies": 274,
        "Positive rows": 77,
        "Negative rows": split_info["run2_labeling_sample_rows"] - 77,
    },
])
display(split_summary)

checks = pd.DataFrame([
    ("Company overlap between train and test", split_info["train_test_company_overlap"], "PASS when 0"),
    ("Run 1 audit companies in training", split_info["audit30_companies_in_train"], "PASS when 0"),
    ("Run 1 audit companies in test", split_info["audit30_companies_in_test"], "17 expected/eligible"),
    ("Run 2 sample language: Danish", split_info["run2_sample_language"]["da"], "243"),
    ("Run 2 sample language: English", split_info["run2_sample_language"]["en"], "257"),
], columns=["Check", "Observed", "Expected"])
display(checks)
"""),
        code("""
from matplotlib.patches import Patch

fig, axes = plt.subplots(1, 2, figsize=(14.5, 4.7))

axes[0].bar(
    ["Training (80% target)", "Held-out Test (20% target)"],
    [split_info["train_rows"], split_info["test_rows"]],
    color=[PROJECT_PALETTE["bge"], PROJECT_PALETTE["gemma4"]],
)
axes[0].set_title("A. Company-Grouped Benchmark Split (0 Overlap)", fontweight="bold")
axes[0].set_ylabel("Labeled paragraphs")
for i, (rows, companies) in enumerate([
    (split_info["train_rows"], split_info["train_companies"]),
    (split_info["test_rows"], split_info["test_companies"]),
]):
    axes[0].text(i, rows + 18, f"{rows} rows\\n({companies} companies)", ha="center", fontsize=9)
axes[0].set_ylim(0, split_info["train_rows"] * 1.25)

strata_plot = run2_strata.sort_values("Rows")
colors = [
    "#7C3AED" if "_kw_" in s
    else "#DC2626" if "_hardneg_" in s
    else "#0D9488"
    for s in strata_plot["Stratum"]
]
axes[1].barh(strata_plot["Stratum"], strata_plot["Rows"], color=colors)
axes[1].set_title("B. Run 2 Labeling Sample by Stratum (n = 500)", fontweight="bold")
axes[1].set_xlabel("Labeled paragraphs")
axes[1].set_xlim(0, strata_plot["Rows"].max() * 1.14)
for i, value in enumerate(strata_plot["Rows"]):
    axes[1].text(value + 1, i, str(value), va="center", fontsize=8.2)
axes[1].legend(
    handles=[
        Patch(facecolor="#7C3AED", label="AI-keyword candidate (170)"),
        Patch(facecolor="#DC2626", label="TF-IDF hard negative (250)"),
        Patch(facecolor="#0D9488", label="Random background (80)"),
    ],
    loc="lower right", frameon=False, fontsize=8.5,
)
plt.tight_layout()
plt.show()
"""),
    ])


def build_representation_comparison_nb() -> nbf.NotebookNode:
    return new_nb([
        md("""
# Run 2 — TF-IDF and BGE-M3 Representation Comparison

This notebook compares the sparse lexical TF-IDF representation with the dense
semantic BGE-M3 representation. It resolves isolated pipeline run outputs first
(`PIPELINE_RUN_DIR`) with read-only fallback to historical Run 2 embeddings, and
directly illustrates *why* dense cross-lingual embeddings separate commercial AI
offerings from AI-buzzword commentary (`0D/0E` hard negatives).
"""),
        code("""
import json
import os
import sys
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

ROOT = Path(os.environ.get("PIPELINE_REPO_ROOT", Path.cwd())).resolve()
while not (ROOT / "data").exists() and ROOT.parent != ROOT:
    ROOT = ROOT.parent
RUN_DIR = Path(os.environ.get("PIPELINE_RUN_DIR", ROOT / "outputs/run2_repro")).resolve()
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ai_modeling.representations.tfidf import preprocess_for_tfidf
from ai_spatial.plotting import PROJECT_PALETTE

plt.rcParams["figure.dpi"] = 120
plt.rcParams["axes.spines.top"] = False
plt.rcParams["axes.spines.right"] = False

def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]

rows = load_jsonl(ROOT / "data/processed/nlp_run2_v1/combined_paragraphs_with_splits.jsonl")
texts = [preprocess_for_tfidf(r["text"], language=r.get("language")) for r in rows]
train_rows = [r for r in rows if r.get("split") == "train"]
train_texts = [preprocess_for_tfidf(r["text"], language=r.get("language")) for r in train_rows]

tfidf_model = joblib.load(ROOT / "data/processed/models_tfidf_v3/artifacts/tfidf__logreg_v3.joblib")
tfidf_v3_summary = json.loads((ROOT / "data/processed/models_tfidf_v3/tfidf_v3_summary.json").read_text(encoding="utf-8"))
vectorizer = tfidf_model.estimator.named_steps["tfidf"]
matrix = vectorizer.transform(texts)
train_matrix = vectorizer.transform(train_texts)
terms = vectorizer.get_feature_names_out()
idf = vectorizer.idf_
term_table = pd.DataFrame({
    "Term": terms,
    "IDF": idf,
    "N-gram": [len(term.split()) for term in terms],
})
term_table["Document frequency"] = (
    (len(train_rows) + 1) / np.exp(term_table["IDF"] - 1) - 1
).round().astype(int)

# Resolve run-isolated embeddings & pool first, falling back to read-only Run 2 artefacts
bge_fp16_path = RUN_DIR / "bge_raw/X_pool_bge_m3_fp16.npy"
if not bge_fp16_path.exists():
    bge_fp16_path = ROOT / "data/processed/run2_bge_m3_v3/X_pool_bge_m3_fp16.npy"
pool_jsonl_path = RUN_DIR / "corpus/paragraph_pool_unlabeled.jsonl"
if not pool_jsonl_path.exists():
    pool_jsonl_path = ROOT / "data/processed/run2_corpus_v1/paragraph_pool_unlabeled.jsonl"

bge_embeddings = np.load(bge_fp16_path, mmap_mode="r")
bge_train_embeddings = np.load(ROOT / "data/processed/run2_bge_m3_v3/_chunks/labeled_train_000000_000708.npy")
pool_rows = load_jsonl(pool_jsonl_path)

print(f"Training TF-IDF: {train_matrix.shape[0]} × {train_matrix.shape[1]:,} | Pool BGE-M3: {bge_embeddings.shape[0]:,} × {bge_embeddings.shape[1]:,} ({bge_fp16_path.relative_to(ROOT)})")
"""),
        md("## 1. Training-Set Matrix Structure (`708` Training Paragraphs)"),
        code("""
train_sparsity = 1 - train_matrix.nnz / np.prod(train_matrix.shape)
train_bge_norms = np.linalg.norm(bge_train_embeddings, axis=1)

overview = pd.DataFrame([
    {
        "Representation": "TF-IDF v3 (train)",
        "Matrix shape": f"{train_matrix.shape[0]:,} × {train_matrix.shape[1]:,}",
        "Stored non-zero cells": f"{train_matrix.nnz:,}",
        "Sparsity (% zero)": f"{train_sparsity * 100:.4f}%",
        "Dtype": str(train_matrix.dtype),
        "Row L2 norm": "Variable (0 if OOV)",
    },
    {
        "Representation": "BGE-M3 v3 (train)",
        "Matrix shape": f"{bge_train_embeddings.shape[0]:,} × {bge_train_embeddings.shape[1]:,}",
        "Stored non-zero cells": f"{int(np.prod(bge_train_embeddings.shape)):,}",
        "Sparsity (% zero)": "0.0000%",
        "Dtype": str(bge_train_embeddings.dtype),
        "Row L2 norm": f"{float(train_bge_norms.mean()):.6f} (unit L2)",
    },
])
display(overview)
"""),
        md("## 2. TF-IDF Vocabulary Composition & Top Learned Coefficients (`v3`)"),
        code("""
pos_coefs = pd.DataFrame(tfidf_v3_summary["logreg"]["top_positive_coefs"]).head(12)
neg_coefs = pd.DataFrame(tfidf_v3_summary["logreg"]["top_negative_coefs"]).head(12)
coef_df = pd.concat([neg_coefs.sort_values("coef"), pos_coefs.sort_values("coef")], ignore_index=True)

fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.8), gridspec_kw={"width_ratios": [0.85, 1.0, 1.35]})

unigrams = int((term_table["N-gram"] == 1).sum())
bigrams = int((term_table["N-gram"] == 2).sum())
axes[0].bar(["Unigrams", "Bigrams"], [unigrams, bigrams], color=[PROJECT_PALETTE["bge"], PROJECT_PALETTE["peripheral"]])
axes[0].set_title("A. TF-IDF Vocabulary Split", fontweight="bold")
axes[0].set_ylabel("Features")
for i, v in enumerate([unigrams, bigrams]):
    axes[0].text(i, v + 30, f"{v:,}", ha="center", fontsize=9)
axes[0].set_ylim(0, max(unigrams, bigrams) * 1.18)

axes[1].hist(term_table["Document frequency"], bins=36, color=PROJECT_PALETTE["tfidf"], edgecolor="white")
axes[1].set_title("B. Term Document Frequency (Train)", fontweight="bold")
axes[1].set_xlabel("Training paragraphs containing term")
axes[1].set_ylabel("Vocabulary terms")
axes[1].set_xlim(0, max(25, float(np.percentile(term_table["Document frequency"], 98))))

c_colors = [PROJECT_PALETTE["gemini"] if c > 0 else "#DC2626" for c in coef_df["coef"]]
axes[2].barh(coef_df["term"], coef_df["coef"], color=c_colors)
axes[2].axvline(0, color="#0F172A", lw=0.9)
axes[2].set_title("C. Top Positive & Negative TF-IDF LogReg v3 Weights", fontweight="bold")
axes[2].set_xlabel("L2 Logistic Regression coefficient")

plt.tight_layout()
plt.show()
"""),
        md("## 3. BGE-M3 Normalization & Chunked Storage Audit (`139,300` Pool Paragraphs)"),
        code("""
rng = np.random.default_rng(42)
sample_idx = np.sort(rng.choice(len(pool_rows), size=min(5000, len(pool_rows)), replace=False))
sample_embeddings = np.asarray(bge_embeddings[sample_idx], dtype=np.float32)
norms = np.linalg.norm(sample_embeddings, axis=1)

display(pd.DataFrame([{
    "Pool paragraphs": bge_embeddings.shape[0],
    "Dimensions": bge_embeddings.shape[1],
    "Storage dtype": str(bge_embeddings.dtype),
    "Array size (MiB)": round(bge_embeddings.nbytes / 1024**2, 1),
    "Sampled mean L2 norm": round(float(norms.mean()), 6),
    "Min L2 norm": round(float(norms.min()), 6),
    "Max L2 norm": round(float(norms.max()), 6),
}]))

fig, ax = plt.subplots(figsize=(8.5, 3.6))
ax.hist(norms, bins=48, color=PROJECT_PALETTE["bge"], edgecolor="white")
ax.axvline(1.0, color="#DC2626", linestyle="--", lw=1.6, label="Exact unit L2 norm (1.0000)")
ax.ticklabel_format(axis="x", style="plain", useOffset=False)
ax.set_title("L2 Norms of 5,000 Sampled float16 BGE-M3 Pool Embeddings", fontweight="bold")
ax.set_xlabel("Euclidean L2 norm")
ax.set_ylabel("Paragraphs")
ax.legend(frameon=False)
plt.tight_layout()
plt.show()
"""),
        md("""
## 4. Semantic Separation on Held-Out Benchmark vs. 2D PCA Preview

Two-dimensional PCA retains only `~4.9%` of variance across `1,024` dimensions.
To see *why* BGE-M3 outperforms TF-IDF in classification (`PR-AUC = 0.805` vs `0.641`),
Panel C compares held-out test probability distributions (`n = 272`) across:
1. **True AI Offerings (`label = 1`, `1A–1C`)**
2. **AI-Keyword Non-Offerings (`label = 0`, `has_ai_keyword = True` — `0D/0E` commentary/internal use)**
3. **Non-Keyword Negatives (`label = 0`, `has_ai_keyword = False` — conventional IT & hard negatives)**
"""),
        code("""
pca = PCA(n_components=2, random_state=42)
sample_2d = pca.fit_transform(sample_embeddings)
languages = np.array([pool_rows[int(i)].get("language", "unknown") for i in sample_idx])
keywords = np.array([bool(pool_rows[int(i)].get("has_ai_keyword", False)) for i in sample_idx])

tf_test = {r["paragraph_id"]: r for r in load_jsonl(ROOT / "data/processed/models_tfidf_v3/test_predictions_tfidf_v3.jsonl")}
bge_test = {r["paragraph_id"]: r for r in load_jsonl(ROOT / "data/processed/run2_bge_m3_v3/test_predictions_bge_m3_v3.jsonl")}
pids_test = sorted(bge_test.keys())
test_groups = []
for pid in pids_test:
    br = bge_test[pid]
    tr = tf_test[pid]
    lbl = int(br["label"])
    kw = bool(br["has_ai_keyword"])
    grp = "1. True AI Offering (1A–1C)" if lbl == 1 else (
        "2. Keyword Negative (0D/0E)" if kw else "3. Non-Keyword Negative (0A/0C)"
    )
    test_groups.append({
        "group": grp,
        "BGE-M3 LogReg v3": float(br["p_bge_logreg_cal"]),
        "TF-IDF RF v3 (raw)": float(tr["p_rf_cal"]),
    })
test_sep_df = pd.DataFrame(test_groups)

fig, axes = plt.subplots(1, 3, figsize=(16.8, 5.0), gridspec_kw={"width_ratios": [1.0, 1.0, 1.25]})

for language, marker, color in [("da", "o", PROJECT_PALETTE["bge"]), ("en", "^", PROJECT_PALETTE["gemma4"])]:
    mask = languages == language
    axes[0].scatter(sample_2d[mask, 0], sample_2d[mask, 1], s=8, alpha=0.25, marker=marker, color=color, label=language.upper())
axes[0].set_title("A. BGE-M3 2D PCA by Language", fontweight="bold")
axes[0].set_xlabel(f"PC 1 ({pca.explained_variance_ratio_[0]*100:.1f}% var.)")
axes[0].set_ylabel(f"PC 2 ({pca.explained_variance_ratio_[1]*100:.1f}% var.)")
axes[0].legend(frameon=False)

axes[1].scatter(sample_2d[~keywords, 0], sample_2d[~keywords, 1], s=8, alpha=0.15, color="#94A3B8", label="No AI keyword")
axes[1].scatter(sample_2d[keywords, 0], sample_2d[keywords, 1], s=10, alpha=0.50, color="#DC2626", label="AI keyword")
axes[1].set_title("B. BGE-M3 2D PCA by Keyword", fontweight="bold")
axes[1].set_xlabel(f"PC 1 ({pca.explained_variance_ratio_[0]*100:.1f}% var.)")
axes[1].legend(frameon=False)

g_order = [
    "1. True AI Offering (1A–1C)",
    "2. Keyword Negative (0D/0E)",
    "3. Non-Keyword Negative (0A/0C)",
]
pos_y = np.arange(len(g_order))
bge_means = [test_sep_df.loc[test_sep_df["group"] == g, "BGE-M3 LogReg v3"].to_numpy() for g in g_order]
tf_means = [test_sep_df.loc[test_sep_df["group"] == g, "TF-IDF RF v3 (raw)"].to_numpy() for g in g_order]

bp1 = axes[2].boxplot(
    bge_means, positions=pos_y - 0.16, widths=0.26, vert=False, patch_artist=True,
    boxprops={"facecolor": PROJECT_PALETTE["bge"], "alpha": 0.78},
    medianprops={"color": "white", "lw": 1.6}, showfliers=False,
)
bp2 = axes[2].boxplot(
    tf_means, positions=pos_y + 0.16, widths=0.26, vert=False, patch_artist=True,
    boxprops={"facecolor": PROJECT_PALETTE["tfidf"], "alpha": 0.72},
    medianprops={"color": "white", "lw": 1.6}, showfliers=False,
)
axes[2].axvline(0.404352, color=PROJECT_PALETTE["bge"], ls="--", lw=1.1, label="BGE thr (0.404)")
axes[2].set_yticks(pos_y)
axes[2].set_yticklabels(g_order, fontsize=8.8)
axes[2].invert_yaxis()
axes[2].set_xlabel("Predicted P(Commercial AI Offering)")
axes[2].set_title("C. Held-Out Score Separation (n = 272)", fontweight="bold")
axes[2].legend(
    [bp1["boxes"][0], bp2["boxes"][0]],
    ["BGE-M3 LogReg v3", "TF-IDF RF v3"],
    frameon=False, loc="lower right", fontsize=8.5,
)
axes[2].grid(axis="x", linestyle="--", alpha=0.35)

plt.tight_layout()
plt.show()
"""),
        md("## 5. Side-by-Side Representation Summary"),
        code("""
comparison = pd.DataFrame([
    {
        "Representation": "TF-IDF v3",
        "Audited dataset": "980 labeled benchmark rows (708 train vocab)",
        "Shape": f"{matrix.shape[0]:,} × {matrix.shape[1]:,}",
        "Structure": "Sparse lexical unigrams + bigrams",
        "Storage pattern": f"{matrix.nnz / np.prod(matrix.shape) * 100:.4f}% non-zero",
        "Strength": "Transparent term weights; cheap CPU scoring",
        "Limitation": "Triggered by AI buzzwords in non-offering prose (0D/0E)",
    },
    {
        "Representation": "BGE-M3 v3",
        "Audited dataset": f"{bge_embeddings.shape[0]:,} Run 2 inference paragraphs",
        "Shape": f"{bge_embeddings.shape[0]:,} × {bge_embeddings.shape[1]:,}",
        "Structure": "Dense L2-normalized multilingual vectors",
        "Storage pattern": "100% dense (resumable float16 chunks)",
        "Strength": "Separates commercial pitches from buzzword commentary across da/en",
        "Limitation": "Requires GPU/batched transformer encoding; less transparent per dimension",
    },
])
display(comparison)
"""),
    ])


def build_modeling_eval_nb() -> nbf.NotebookNode:
    return new_nb([
        md("""
# Run 2 — Model & LLM Evaluation (Paragraph & Company Level)

**Concern:** Apples-to-apples evaluation on the held-out `nlp_run2_v1` test set
(**`272` paragraphs across `126` unseen companies**; `0` company overlap with training):
1. Paragraph-level Precision, Recall, F1 (with **company-clustered 95% bootstrap CIs**), and PR curves (with Two-Stage operating points).
2. Row-normalized confusion matrices (`count` + `% of true class`).
3. **Company-level aggregation (`n = 126` firms)** and **Regional (`urban` vs `peripheral`) & Language (`da` / `en` / `mixed`) Fairness Slices** ensuring classification errors do not induce spatial LQ bias.
"""),
        code("""
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, confusion_matrix, f1_score, precision_recall_curve, precision_score, recall_score

ROOT = Path(os.environ.get("PIPELINE_REPO_ROOT", Path.cwd())).resolve()
while not (ROOT / "data").exists() and ROOT.parent != ROOT:
    ROOT = ROOT.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
RUN_DIR = Path(os.environ.get("PIPELINE_RUN_DIR", ROOT / "outputs/run2_repro")).resolve()

from ai_spatial.plotting import PROJECT_PALETTE

def load_jsonl(p: Path) -> list[dict]:
    return [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]

gem_sum = json.loads((ROOT / "data/processed/run2_gemini_v1/gemini_test_summary.json").read_text(encoding="utf-8"))
g4_sum = json.loads((ROOT / "data/processed/run2_gemma4_v1/gemma4_test_summary.json").read_text(encoding="utf-8"))
combined_meta = {
    r["paragraph_id"]: r
    for r in load_jsonl(ROOT / "data/processed/nlp_run2_v1/combined_paragraphs_with_splits.jsonl")
    if r.get("split") == "test"
}

tf_preds = {r["paragraph_id"]: r for r in load_jsonl(ROOT / "data/processed/models_tfidf_v3/test_predictions_tfidf_v3.jsonl")}
bge_preds = {r["paragraph_id"]: r for r in load_jsonl(ROOT / "data/processed/run2_bge_m3_v3/test_predictions_bge_m3_v3.jsonl")}
gem_preds = {r["paragraph_id"]: r for r in load_jsonl(ROOT / "data/processed/run2_gemini_v1/test_predictions_gemini.jsonl")}
g4_preds = {r["paragraph_id"]: r for r in load_jsonl(ROOT / "data/processed/run2_gemma4_v1/test_predictions_gemma4.jsonl")}

pids = sorted(gem_preds.keys())
cids_arr = np.array([str(combined_meta[p]["company_id"]) for p in pids])
unique_cids = np.unique(cids_arr)
y_true = np.array([int(gem_preds[p]["label"]) for p in pids])
p_tf = np.array([float(tf_preds[p]["p_rf_gated"]) for p in pids])
p_bge = np.array([float(bge_preds[p]["p_bge_logreg_cal"]) for p in pids])
p_bge_g = np.array([float(bge_preds[p]["p_bge_logreg_gated"]) for p in pids])
p_gem = np.array([float(gem_preds[p]["p_gemini"]) for p in pids])
p_g4 = np.array([float(g4_preds[p]["p_gemma"]) for p in pids])
p_g4_g = np.array([float(g4_preds[p]["p_gemma"]) if g4_preds[p]["has_ai_keyword"] else 0.0 for p in pids])

y_tf = (p_tf >= 0.176246).astype(int)
y_bge = (p_bge >= 0.404352).astype(int)
y_gem = np.array([int(gem_preds[p]["gemini_label"]) for p in pids])
y_g4 = np.array([int(g4_preds[p]["gemma_label"]) for p in pids])
y_g4_g = (p_g4_g >= 0.5).astype(int)

plt.rcParams["figure.dpi"] = 120
plt.rcParams["axes.spines.top"] = False
plt.rcParams["axes.spines.right"] = False
print(f"Aligned {len(pids)} test paragraphs across {len(unique_cids)} unseen companies ({int(y_true.sum())} pos / {int((y_true==0).sum())} neg)")
"""),
        md("## 1. Identical-Row Paragraph Benchmark Table (`272` Test Paragraphs)"),
        code("""
def company_cluster_f1_ci(y_t: np.ndarray, y_p: np.ndarray, cids: np.ndarray, n_boot: int = 1000, seed: int = 42) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    ucids = np.unique(cids)
    cid_to_idx = {c: np.where(cids == c)[0] for c in ucids}
    vals = []
    for _ in range(n_boot):
        sampled_c = rng.choice(ucids, size=len(ucids), replace=True)
        idx = np.concatenate([cid_to_idx[c] for c in sampled_c])
        vals.append(f1_score(y_t[idx], y_p[idx], zero_division=0))
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))

rows = [
    ("tfidf_rf_v3 (kw-gated)", gem_sum["comparison_identical_rows"]["tfidf_rf_v3_gated"], y_tf),
    ("bge_m3__logreg_v3 (raw)", gem_sum["comparison_identical_rows"]["bge_m3_logreg_v3_raw"], y_bge),
    ("bge_m3__logreg_v3 (kw-gated)", gem_sum["comparison_identical_rows"]["bge_m3_logreg_v3_gated"], (p_bge_g >= 0.404352).astype(int)),
    ("gemma4:e4b (prob, raw)", g4_sum["gemma4_by_prob_raw"], (p_g4 >= 0.5).astype(int)),
    ("gemma4:e4b (prob, kw-gated)", g4_sum["gemma4_by_prob_kw_gated"], y_g4_g),
    ("gemini-2.5-flash (raw)", gem_sum["gemini_raw"], (p_gem >= 0.5).astype(int)),
    ("gemini-2.5-flash (kw-gated)", gem_sum["gemini_kw_gated"], ((p_gem >= 0.5) & np.array([bool(gem_preds[p]["has_ai_keyword"]) for p in pids])).astype(int)),
]
table_rows = []
for name, m, yp in rows:
    lo, hi = company_cluster_f1_ci(y_true, yp, cids_arr)
    table_rows.append({
        "Setup": name,
        "Threshold": m["threshold"],
        "Precision": m["precision"],
        "Recall": m["recall"],
        "F1": m["f1"],
        "F1 95% CI (company-clustered)": f"[{lo:.3f}, {hi:.3f}]",
        "f1_lo": lo,
        "f1_hi": hi,
        "PR-AUC": m["pr_auc"],
        "TP/FP/FN/TN": f"{m['tp']}/{m['fp']}/{m['fn']}/{m['tn']}",
    })

for label, yp in [
    ("Two-stage: BGE + Gemma 4", (y_bge & y_g4)),
    ("Two-stage: BGE + Gemini", (y_bge & y_gem)),
]:
    tn, fp, fn, tp = confusion_matrix(y_true, yp).ravel()
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    lo, hi = company_cluster_f1_ci(y_true, yp, cids_arr)
    table_rows.append({
        "Setup": label, "Threshold": np.nan, "Precision": round(prec, 4),
        "Recall": round(rec, 4), "F1": round(f1, 4),
        "F1 95% CI (company-clustered)": f"[{lo:.3f}, {hi:.3f}]",
        "f1_lo": lo, "f1_hi": hi, "PR-AUC": np.nan,
        "TP/FP/FN/TN": f"{tp}/{fp}/{fn}/{tn}",
    })

table = pd.DataFrame(table_rows)
display(table.drop(columns=["f1_lo", "f1_hi"]))
"""),
        md("## 2. Metric Comparison (with Company-Clustered 95% CIs) & Precision–Recall Curves"),
        code("""
fig, axes = plt.subplots(1, 2, figsize=(15.2, 5.0))

plot_df = table[table["Setup"].isin([
    "tfidf_rf_v3 (kw-gated)",
    "bge_m3__logreg_v3 (raw)",
    "gemma4:e4b (prob, kw-gated)",
    "gemini-2.5-flash (raw)",
    "Two-stage: BGE + Gemini",
])].reset_index(drop=True)

x = np.arange(len(plot_df))
w = 0.26
axes[0].bar(x - w, plot_df["Precision"], w, label="Precision", color=PROJECT_PALETTE["urban"])
axes[0].bar(x, plot_df["Recall"], w, label="Recall", color=PROJECT_PALETTE["peripheral"])
f1_err = np.vstack([plot_df["F1"] - plot_df["f1_lo"], plot_df["f1_hi"] - plot_df["F1"]])
bars_f1 = axes[0].bar(
    x + w, plot_df["F1"], w, yerr=f1_err, capsize=3,
    error_kw={"lw": 1.1, "ecolor": "#1E293B"},
    label="F1 (with 95% cluster CI)", color=PROJECT_PALETTE["gemma4"],
)
for i, r in plot_df.iterrows():
    axes[0].text(i + w, r["f1_hi"] + 0.02, f"{r['F1']:.2f}", ha="center", fontsize=8.2, fontweight="bold")
axes[0].set_xticks(x)
axes[0].set_xticklabels(plot_df["Setup"], rotation=16, ha="right", fontsize=8.6)
axes[0].set_ylim(0, 1.10)
axes[0].set_ylabel("Score")
axes[0].set_title("A. Held-Out Precision, Recall & F1 (n = 272)", fontweight="bold")
axes[0].legend(frameon=False, fontsize=8.5, loc="upper left")
axes[0].grid(axis="y", linestyle="--", alpha=0.3)

curves = [
    ("tfidf_rf_v3 (kw-gated)", p_tf, PROJECT_PALETTE["tfidf"], "--"),
    ("bge_m3__logreg_v3 (raw)", p_bge, PROJECT_PALETTE["bge"], "-"),
    ("gemma4:e4b (kw-gated)", p_g4_g, PROJECT_PALETTE["gemma4"], "-."),
    ("gemini-2.5-flash (raw)", p_gem, PROJECT_PALETTE["gemini"], "-"),
]
for label, probs, color, ls in curves:
    prec, rec, _ = precision_recall_curve(y_true, probs)
    ap = average_precision_score(y_true, probs)
    axes[1].plot(rec, prec, label=f"{label} (AP={ap:.3f})", color=color, linestyle=ls, linewidth=2)

# Overlay Two-Stage operating points directly on PR space
for lbl, marker, col in [
    ("Two-stage: BGE + Gemini", "*", "#7C3AED"),
    ("Two-stage: BGE + Gemma 4", "D", "#B45309"),
]:
    row = table.loc[table["Setup"] == lbl].iloc[0]
    axes[1].scatter(
        [row["Recall"]], [row["Precision"]], marker=marker, s=140 if marker == "*" else 70,
        color=col, edgecolor="white", linewidth=0.8, zorder=5,
        label=f"{lbl} (P={row['Precision']:.2f}, R={row['Recall']:.2f})",
    )

axes[1].axhline(y_true.mean(), color="#CBD5E1", linestyle=":", label=f"Prevalence ({y_true.mean():.2f})")
axes[1].set_xlabel("Recall")
axes[1].set_ylabel("Precision")
axes[1].set_title("B. Precision–Recall Curves & Two-Stage Operating Points", fontweight="bold")
axes[1].set_ylim(0.25, 1.04)
axes[1].legend(frameon=False, fontsize=8.0, loc="lower left")
axes[1].grid(linestyle="--", alpha=0.3)

plt.tight_layout()
plt.show()
"""),
        md("## 3. Row-Normalized Paragraph Confusion Matrices (`Count` & `% within True Class`)"),
        code("""
fig, axes = plt.subplots(1, 4, figsize=(16.2, 3.9))
panels = [
    (axes[0], "BGE-M3 + LogReg v3\\n(Stage 1, thr = 0.404)", y_bge, "Blues"),
    (axes[1], "Gemma 4 e4b\\n(by label, think=false)", y_g4, "Oranges"),
    (axes[2], "Gemini 2.5 Flash\\n(by label, raw)", y_gem, "Greens"),
    (axes[3], "Two-Stage Cascade\\n(BGE + Gemini)", (y_bge & y_gem), "Purples"),
]
for ax, title, yp, cmap in panels:
    cm = confusion_matrix(y_true, yp, labels=[0, 1])
    shares = cm / cm.sum(axis=1, keepdims=True)
    ax.imshow(shares, cmap=cmap, vmin=0.0, vmax=1.0)
    ax.set_xticks([0, 1], labels=["Neg (0)", "Pos (1)"])
    ax.set_yticks([0, 1], labels=["Neg (0)", "Pos (1)"])
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Human label")
    ax.set_title(title, fontweight="bold", fontsize=10)
    for r in range(2):
        for c in range(2):
            sh = shares[r, c]
            ax.text(
                c, r, f"{cm[r, c]}\\n({sh*100:.1f}%)",
                ha="center", va="center", fontweight="bold", fontsize=9.5,
                color="white" if sh > 0.55 else "#0F172A",
            )
plt.tight_layout()
plt.show()
"""),
        md("""
## 4. Company-Level Held-Out Evaluation & Regional/Language Fairness (`n = 126` Companies)

Because Spatial LQ (RQ2–RQ3) operates at the **company level**, we aggregate the `272`
held-out paragraphs to `126` unique companies (`52` positive, `74` negative) and test
whether recall or F1 differs systematically between **`urban` vs. `peripheral`** firms
or **`da` vs. `en` vs. `mixed`** websites.
"""),
        code("""
# Resolve location_tier for all 126 held-out companies (Run 2 benchmark rows lacked tier in combined JSONL)
tier_lookup = {}
bge_firms_p = RUN_DIR / "predictions/bge_firms.csv"
if bge_firms_p.exists():
    for r in pd.read_csv(bge_firms_p, dtype=str).itertuples():
        if getattr(r, "location_tier_v1", "") in ("urban", "peripheral"):
            tier_lookup[str(r.company_id)] = str(r.location_tier_v1)

by_comp = defaultdict(list)
for idx, pid in enumerate(pids):
    meta = combined_meta[pid]
    cid_s = str(meta["company_id"])
    raw_tier = str(meta.get("location_tier") or "")
    resolved_tier = raw_tier if raw_tier in ("urban", "peripheral") else tier_lookup.get(cid_s, "unknown")
    by_comp[cid_s].append({
        "pid": pid,
        "y_true": int(y_true[idx]),
        "tier": resolved_tier,
        "lang": str(meta.get("language", "unknown")),
        "p_tf": float(p_tf[idx]),
        "p_bge": float(p_bge[idx]),
        "p_g4": float(p_g4_g[idx]),
        "p_gem": float(p_gem[idx]),
        "y_bge": int(y_bge[idx]),
        "y_gem": int(y_gem[idx]),
        "y_g4": int(y_g4[idx]),
    })

comp_records = []
for cid, items in sorted(by_comp.items()):
    langs = {it["lang"] for it in items}
    comp_records.append({
        "company_id": cid,
        "location_tier": items[0]["tier"],
        "language_mix": "mixed" if len(langs) > 1 else next(iter(langs)),
        "y_true": int(any(it["y_true"] == 1 for it in items)),
        "tf_pred": int(any(it["p_tf"] >= 0.176246 for it in items)),
        "tf_score": max(it["p_tf"] for it in items),
        "bge_pred": int(any(it["y_bge"] == 1 for it in items)),
        "bge_score": max(it["p_bge"] for it in items),
        "g4_pred": int(any(it["y_g4"] == 1 for it in items)),
        "g4_score": max(it["p_g4"] for it in items),
        "gem_pred": int(any(it["y_gem"] == 1 for it in items)),
        "gem_score": max(it["p_gem"] for it in items),
        "twostage_gem_pred": int(any((it["y_bge"] == 1 and it["y_gem"] == 1) for it in items)),
        "twostage_g4_pred": int(any((it["y_bge"] == 1 and it["y_g4"] == 1) for it in items)),
    })
comp_df = pd.DataFrame(comp_records)

def boot_comp_ci(yt: np.ndarray, yp: np.ndarray, metric_fn, n_boot: int = 1000, seed: int = 42):
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(yt), len(yt))
        if yt[idx].sum() == 0:
            continue
        vals.append(metric_fn(yt[idx], yp[idx], zero_division=0))
    return (float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))) if vals else (0.0, 0.0)

comp_rows = []
for name, pcol, scol in [
    ("tfidf_rf_v3 (kw-gated)", "tf_pred", "tf_score"),
    ("bge_m3__logreg_v3 (Stage 1)", "bge_pred", "bge_score"),
    ("gemma4:e4b", "g4_pred", "g4_score"),
    ("gemini-2.5-flash", "gem_pred", "gem_score"),
    ("Two-stage: BGE + Gemma 4", "twostage_g4_pred", None),
    ("Two-stage: BGE + Gemini", "twostage_gem_pred", None),
]:
    yt = comp_df["y_true"].to_numpy()
    yp = comp_df[pcol].to_numpy()
    tn, fp, fn, tp = confusion_matrix(yt, yp, labels=[0, 1]).ravel()
    lo, hi = boot_comp_ci(yt, yp, f1_score)
    comp_rows.append({
        "Company Setup (n=126)": name,
        "Precision": round(precision_score(yt, yp, zero_division=0), 4),
        "Recall": round(recall_score(yt, yp, zero_division=0), 4),
        "F1": round(f1_score(yt, yp, zero_division=0), 4),
        "F1 95% CI": f"[{lo:.3f}, {hi:.3f}]",
        "PR-AUC": round(average_precision_score(yt, comp_df[scol]), 4) if scol else np.nan,
        "TP/FP/FN/TN": f"{tp}/{fp}/{fn}/{tn}",
    })
display(pd.DataFrame(comp_rows))

# Regional & Language Fairness Forest Plot for Stage-1 BGE-M3 and Two-Stage BGE + Gemini
slice_defs = [
    ("Urban firms", comp_df["location_tier"] == "urban"),
    ("Peripheral firms", comp_df["location_tier"] == "peripheral"),
    ("Danish-only (da)", comp_df["language_mix"] == "da"),
    ("English-only (en)", comp_df["language_mix"] == "en"),
    ("Bilingual sampled (mixed)", comp_df["language_mix"] == "mixed"),
]

fig, axes = plt.subplots(1, 2, figsize=(14.5, 4.3), sharey=True)
y_pos = np.arange(len(slice_defs))
for ax, metric_name, metric_fn in [
    (axes[0], "Company Recall (Sensitivity)", recall_score),
    (axes[1], "Company F1-Score", f1_score),
]:
    for offset, pcol, label, color in [
        (-0.14, "bge_pred", "Stage 1: BGE-M3 LogReg v3", PROJECT_PALETTE["bge"]),
        (0.14, "twostage_gem_pred", "Two-Stage: BGE + Gemini", PROJECT_PALETTE["gemini"]),
    ]:
        pts, los, his = [], [], []
        for _, mask in slice_defs:
            sub = comp_df[mask]
            yt_s, yp_s = sub["y_true"].to_numpy(), sub[pcol].to_numpy()
            val = float(metric_fn(yt_s, yp_s, zero_division=0))
            lo, hi = boot_comp_ci(yt_s, yp_s, metric_fn)
            pts.append(val)
            los.append(val - lo)
            his.append(hi - val)
        ax.errorbar(
            pts, y_pos + offset, xerr=[los, his], fmt="o", color=color,
            ecolor=color, elinewidth=1.4, capsize=3, markersize=6.5, label=label,
        )
    ax.set_yticks(y_pos)
    ax.set_yticklabels([f"{lbl} (n={int(m.sum())})" for lbl, m in slice_defs], fontsize=9)
    ax.invert_yaxis()
    ax.set_xlim(0.35, 1.05)
    ax.set_xlabel(f"{metric_name} (with 95% bootstrap CI)")
    ax.set_title(metric_name, fontweight="bold")
    ax.grid(axis="x", linestyle="--", alpha=0.35)
axes[0].legend(frameon=False, loc="lower left", fontsize=8.8)
plt.tight_layout()
plt.show()
"""),
    ])


def build_verification_audit_nb() -> nbf.NotebookNode:
    return new_nb([
        md("""
# Run 2 — Stage-2 Firm Verification, Rule Transitions & Manual Adjudication

**Concern:** Comparing **Gemini** (`1,017` checks) and local **Gemma 4 `gemma4:e4b`** (`1,102` checks) across all **435 BGE-M3-flagged firms** (`1,109` Run 2 companies total), dynamically bound to `PIPELINE_RUN_DIR`, including the **8 × 8 co-evaluated paragraph rule transition matrix** and the **completed manual adjudication of all 36 `>= 1` disagreements**.

> **Model provenance note:** Historical Run 2 `run2_verified_summary.json` records `gemini-3.5-flash-lite`, whereas `gemini_test_summary.json` used `gemini-2.5-flash`. Live runs via `pipeline.run_verifier` enforce per-row `model` + `prompt_sha256` + `codebook_sha256` provenance on resume.
"""),
        code("""
import json
import os
import sys
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(os.environ.get("PIPELINE_REPO_ROOT", Path.cwd())).resolve()
while not (ROOT / "data").exists() and ROOT.parent != ROOT:
    ROOT = ROOT.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
RUN_DIR = Path(os.environ.get("PIPELINE_RUN_DIR", ROOT / "outputs/run2_repro")).resolve()

from ai_spatial.plotting import PROJECT_PALETTE

def load_jsonl(p: Path) -> list[dict]:
    return [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]

def resolve_verifier_files(run_dir: Path, keyword: str, fallback_csv: Path, fallback_jsonl: Path):
    matches = sorted((run_dir / "verifiers").glob(f"*{keyword}*/verified_firms.csv")) if (run_dir / "verifiers").exists() else []
    if matches:
        v_csv = matches[0]
        v_dir = v_csv.parent
        live_jsonl = v_dir / "verify_responses.jsonl"
        if live_jsonl.exists():
            return v_csv, live_jsonl
        meta_p = v_dir / "verifier_metadata.json"
        if meta_p.exists():
            meta = json.loads(meta_p.read_text(encoding="utf-8"))
            for k in meta.get("verifier_inputs_sha256", {}):
                if k.endswith(".jsonl") and (ROOT / k).exists():
                    return v_csv, ROOT / k
    return fallback_csv, fallback_jsonl

gem_csv, gem_jsonl = resolve_verifier_files(
    RUN_DIR, "gemini",
    ROOT / "data/processed/run2_gemini_v1/run2_verified_firms.csv",
    ROOT / "data/processed/run2_gemini_v1/run2_firm_verify_gemini.jsonl",
)
g4_csv, g4_jsonl = resolve_verifier_files(
    RUN_DIR, "gemma",
    ROOT / "data/processed/run2_gemma4_v1/run2_verified_firms_gemma4.csv",
    ROOT / "data/processed/run2_gemma4_v1/run2_firm_verify_gemma4.jsonl",
)

gem_firms = pd.read_csv(gem_csv)
g4_firms = pd.read_csv(g4_csv)
gem_checks = load_jsonl(gem_jsonl)
g4_checks = load_jsonl(g4_jsonl)

comparison_audit = RUN_DIR / "audit/model_comparison_sample.csv"
comparison_metrics_path = RUN_DIR / "audit/model_comparison_metrics.json"
disagree_path = comparison_audit if comparison_audit.exists() else ROOT / "data/processed/run2_gemma4_v1/disagreements_gemini_vs_gemma4_ge1.csv"
disagree = pd.read_csv(disagree_path)

merged = gem_firms[["company_id", "hovedbranche", "bge_ai_ge1", "llm_verified_ai_ge1", "llm_verified_ai_ge2"]].merge(
    g4_firms[["company_id", "llm_verified_ai_ge1", "llm_verified_ai_ge2"]],
    on="company_id", suffixes=("_gem", "_g4"),
)

plt.rcParams["figure.dpi"] = 120
plt.rcParams["axes.spines.top"] = False
plt.rcParams["axes.spines.right"] = False
print(f"Run: {RUN_DIR.name} | Firms: {len(merged):,} | BGE flagged: {int(merged['bge_ai_ge1'].sum())} | Disagreements (>=1): {len(disagree)}")
"""),
        md("## 1. Firm Classification Funnel & Cross-Model Agreement"),
        code("""
summary_tbl = pd.DataFrame([
    {"Stage / Rule": "All Run 2 companies", "Firms": len(merged), "Share of 1,109 (%)": 100.0},
    {"Stage / Rule": "Stage 1: BGE-M3 flagged (p >= 0.404352)", "Firms": int(merged["bge_ai_ge1"].sum()), "Share of 1,109 (%)": round(merged["bge_ai_ge1"].mean()*100, 1)},
    {"Stage / Rule": "Stage 2: Gemini verified (>= 1 confirmed)", "Firms": int(merged["llm_verified_ai_ge1_gem"].sum()), "Share of 1,109 (%)": round(merged["llm_verified_ai_ge1_gem"].mean()*100, 1)},
    {"Stage / Rule": "Stage 2: Gemma 4 verified (>= 1 confirmed)", "Firms": int(merged["llm_verified_ai_ge1_g4"].sum()), "Share of 1,109 (%)": round(merged["llm_verified_ai_ge1_g4"].mean()*100, 1)},
    {"Stage / Rule": "Stage 2: Gemini verified (>= 2 confirmed)", "Firms": int(merged["llm_verified_ai_ge2_gem"].sum()), "Share of 1,109 (%)": round(merged["llm_verified_ai_ge2_gem"].mean()*100, 1)},
    {"Stage / Rule": "Stage 2: Gemma 4 verified (>= 2 confirmed)", "Firms": int(merged["llm_verified_ai_ge2_g4"].sum()), "Share of 1,109 (%)": round(merged["llm_verified_ai_ge2_g4"].mean()*100, 1)},
])
display(summary_tbl)

flagged = merged[merged["bge_ai_ge1"] == 1]
for rule, col_g, col_o in [
    (">= 1", "llm_verified_ai_ge1_gem", "llm_verified_ai_ge1_g4"),
    (">= 2", "llm_verified_ai_ge2_gem", "llm_verified_ai_ge2_g4"),
]:
    both1 = int(((merged[col_g] == 1) & (merged[col_o] == 1)).sum())
    gem_only = int(((merged[col_g] == 1) & (merged[col_o] == 0)).sum())
    g4_only = int(((merged[col_g] == 0) & (merged[col_o] == 1)).sum())
    both0 = int(((merged[col_g] == 0) & (merged[col_o] == 0)).sum())
    agree_all = (both1 + both0) / len(merged) * 100
    agree_flag = (flagged[col_g] == flagged[col_o]).mean() * 100
    print(f"Rule {rule}: both_1={both1}, gem_only={gem_only}, g4_only={g4_only}, both_0={both0} | agree_all={agree_all:.1f}% | agree_flagged435={agree_flag:.1f}%")
"""),
        md("## 2. Codebook Rule Shares (`%`) & Co-Evaluated Paragraph Rule Transition Matrix"),
        code("""
rules_order = ["1A", "1B", "1C", "0A", "0B", "0C", "0D", "0E"]
get_rule = lambda r, k1, k2: r.get(k1) or r.get(k2) or "0A"

gem_rule_by_pid = {r["paragraph_id"]: get_rule(r, "gemini_rule", "codebook_rule") for r in gem_checks}
g4_rule_by_pid = {r["paragraph_id"]: get_rule(r, "gemma_rule", "codebook_rule") for r in g4_checks}
gem_rules = Counter(gem_rule_by_pid.values())
g4_rules = Counter(g4_rule_by_pid.values())

common_pids = sorted(set(gem_rule_by_pid) & set(g4_rule_by_pid))
trans = np.zeros((len(rules_order), len(rules_order)), dtype=int)
r_idx = {r: i for i, r in enumerate(rules_order)}
for pid in common_pids:
    gr, or_ = gem_rule_by_pid[pid], g4_rule_by_pid[pid]
    if gr in r_idx and or_ in r_idx:
        trans[r_idx[gr], r_idx[or_]] += 1

fig, axes = plt.subplots(1, 2, figsize=(15.5, 5.2), gridspec_kw={"width_ratios": [1.15, 1.05]})

x = np.arange(len(rules_order))
w = 0.36
gem_pct = [gem_rules[k] / len(gem_checks) * 100 for k in rules_order]
g4_pct = [g4_rules[k] / len(g4_checks) * 100 for k in rules_order]
axes[0].bar(x - w/2, gem_pct, w, label=f"Gemini ({len(gem_checks):,} checks)", color=PROJECT_PALETTE["gemini"])
axes[0].bar(x + w/2, g4_pct, w, label=f"Gemma 4 e4b ({len(g4_checks):,} checks)", color=PROJECT_PALETTE["gemma4"])
axes[0].set_xticks(x)
axes[0].set_xticklabels(rules_order)
axes[0].set_ylabel("Share of checked paragraphs (%)")
axes[0].set_title("A. Normalized Codebook Rule Distribution (%)", fontweight="bold")
axes[0].axvline(2.5, color="#94A3B8", linestyle="--", linewidth=1)
ymax = max(max(gem_pct), max(g4_pct))
axes[0].set_ylim(0, ymax * 1.15)
axes[0].text(1.0, ymax * 1.05, "Positive (1A–1C)", ha="center", fontsize=9, color="#065F46", fontweight="bold")
axes[0].text(5.0, ymax * 1.05, "Negative (0A–0E)", ha="center", fontsize=9, color="#475569", fontweight="bold")
axes[0].legend(frameon=False)
axes[0].grid(axis="y", linestyle="--", alpha=0.3)

im = axes[1].imshow(trans, cmap="YlGnBu")
axes[1].set_xticks(range(len(rules_order)), labels=rules_order)
axes[1].set_yticks(range(len(rules_order)), labels=rules_order)
axes[1].set_xlabel("Gemma 4 e4b assigned rule")
axes[1].set_ylabel("Gemini assigned rule")
axes[1].set_title(f"B. Co-Evaluated Rule Transitions (n = {len(common_pids):,} paras)", fontweight="bold")
axes[1].axhline(2.5, color="#DC2626", lw=1.1, ls="--")
axes[1].axvline(2.5, color="#DC2626", lw=1.1, ls="--")
for i in range(len(rules_order)):
    for j in range(len(rules_order)):
        v = trans[i, j]
        if v > 0:
            axes[1].text(
                j, i, str(v), ha="center", va="center", fontsize=8.2,
                color="white" if v > trans.max() * 0.5 else "#0F172A",
                fontweight="bold" if (i < 3) != (j < 3) else "normal",
            )
plt.colorbar(im, ax=axes[1], shrink=0.80, label="Co-evaluated paragraphs")

plt.tight_layout()
plt.show()
"""),
        md("## 3. Sector-Level AI-Marketing Rates Across Selected DB07 Codes"),
        code("""
codes = ["621000", "622000", "582900", "702000", "721000", "692000", "782000", "282900"]
sec_rows = []
for c in codes:
    sub = merged[merged["hovedbranche"].astype(str).str.startswith(c)]
    if len(sub) == 0:
        continue
    sec_rows.append({
        "DB07": c,
        "Companies": len(sub),
        "BGE >=1 (%)": round(sub["bge_ai_ge1"].mean() * 100, 1),
        "Gemini >=1 (%)": round(sub["llm_verified_ai_ge1_gem"].mean() * 100, 1),
        "Gemma 4 >=1 (%)": round(sub["llm_verified_ai_ge1_g4"].mean() * 100, 1),
        "Gemini >=2 (%)": round(sub["llm_verified_ai_ge2_gem"].mean() * 100, 1),
        "Gemma 4 >=2 (%)": round(sub["llm_verified_ai_ge2_g4"].mean() * 100, 1),
    })
sec_df = pd.DataFrame(sec_rows)
display(sec_df)

y = np.arange(len(sec_df))[::-1]
h = 0.25
fig, ax = plt.subplots(figsize=(10.8, 4.8))
ax.barh(y + h, sec_df["BGE >=1 (%)"], h, label="Stage 1: BGE-M3 flagged (>=1)", color=PROJECT_PALETTE["bge"], alpha=0.65)
ax.barh(y, sec_df["Gemini >=1 (%)"], h, label="Stage 2: Gemini verified (>=1)", color=PROJECT_PALETTE["gemini"])
ax.barh(y - h, sec_df["Gemma 4 >=1 (%)"], h, label="Stage 2: Gemma 4 verified (>=1)", color=PROJECT_PALETTE["gemma4"])
ax.set_yticks(y)
ax.set_yticklabels([f"{r.DB07} (n={r.Companies})" for r in sec_df.itertuples()])
ax.set_xlabel("Share of companies (%)")
ax.set_title("AI-Marketing Rates by DB07 Sector", fontweight="bold")
ax.legend(frameon=False)
ax.grid(axis="x", linestyle="--", alpha=0.3)
plt.tight_layout()
plt.show()
"""),
        md("## 4. Completed Manual Adjudication of All `36` Verifier Disagreements (`>= 1`)"),
        code("""
if comparison_metrics_path.exists():
    comp_metrics = json.loads(comparison_metrics_path.read_text(encoding="utf-8"))["results"]
    metrics_tbl = pd.DataFrame(comp_metrics)[[
        "verifier_id", "provider", "n_scored", "tp", "fp", "fn", "tn", "precision", "recall", "f1", "accuracy"
    ]]
    display(metrics_tbl)

adj = disagree[disagree["manual_label"].astype(str).str.strip().isin(["0", "1"])].copy()
if len(adj):
    adj["manual_int"] = adj["manual_label"].astype(int)
    by_dir = (
        adj.groupby(["disagreement", "manual_int"])
        .size()
        .unstack(fill_value=0)
        .rename(columns={0: "Manual = 0 (Not AI marketing)", 1: "Manual = 1 (True AI marketing)"})
    )
    display(by_dir)

    fig, ax = plt.subplots(figsize=(8.6, 3.6))
    idx = np.arange(len(by_dir))
    c0 = by_dir.get("Manual = 0 (Not AI marketing)", pd.Series(0, index=by_dir.index))
    c1 = by_dir.get("Manual = 1 (True AI marketing)", pd.Series(0, index=by_dir.index))
    ax.barh(idx, c1, color=PROJECT_PALETTE["gemini"], label="Manual = 1 (True AI marketing)")
    ax.barh(idx, c0, left=c1, color="#94A3B8", label="Manual = 0 (Internal AI / Non-AI)")
    ax.set_yticks(idx)
    ax.set_yticklabels(by_dir.index)
    ax.set_xlabel("Disagreement companies (n = 36)")
    ax.set_title("Manual Adjudication of Gemini vs. Gemma 4 Disagreements", fontweight="bold")
    for i, (v1, v0) in enumerate(zip(c1, c0)):
        ax.text(v1 + v0 + 0.4, i, f"{v1} pos / {v0} neg", va="center", fontsize=9)
    ax.set_xlim(0, max(c1 + c0) * 1.25)
    ax.legend(frameon=False, loc="lower right")
    plt.tight_layout()
    plt.show()

cols = [c for c in ["company_id", "company_name", "kommune_name", "disagreement", "bge_max_p", "gemini_rules", "gemma4_rules", "manual_label", "manual_note"] if c in disagree.columns]
display(disagree[cols].head(20))
"""),
    ])


def build_spatial_lq_nb() -> nbf.NotebookNode:
    return new_nb([
        md("""
# Run 2 — Spatial Distribution & StatBank `GF12` Location Quotient

**Concern:** How representative is the Run 2 sample, and how strongly is verified AI activity concentrated across Denmark's `98` municipalities?

This notebook combines:
1. Sample representativeness with side-by-side tier shares and non-overlapping hub coverage callouts.
2. **Baseline `v1` (`16` urban / `82` peripheral)** stability across all 6 `v3`/LLM specifications (`tfidf_rf_v3_kw_gated`, `bge_ge1`, `gemini_ge1`, `gemini_ge2`, `gemma4_ge1`, `gemma4_ge2`).
3. **Official Statistics Denmark 5-Tier `Kommunegrupper v1:2018–` Sensitivity Layer** (`Hovedstadskommuner`, `Storbykommuner`, `Provinsbykommuner`, `Oplandskommuner`, `Landkommuner`).
4. **Diverging `LQ = 1.0` Choropleths** with **Greater Copenhagen zoom insets**, **Bornholm corner insets**, and **small-count (`1–2` AI firms) hatching**.
"""),
        code("""
import json
import os
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

ROOT = Path(os.environ.get("PIPELINE_REPO_ROOT", Path.cwd())).resolve()
while not (ROOT / "data").exists() and ROOT.parent != ROOT:
    ROOT = ROOT.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
RUN_DIR = Path(os.environ.get("PIPELINE_RUN_DIR", ROOT / "outputs/run2_repro")).resolve()

from ai_spatial.figures import annotate_repelled
from ai_spatial.plotting import PROJECT_PALETTE, plot_denmark_choropleth

GEOJSON_PATH = ROOT / "data/external/github_post_kom.json"
bge_lq_path = RUN_DIR / "spatial_bge/bge_statbank_lq_municipalities.csv"
dst_groups_df = None

if bge_lq_path.exists():
    lq_df = pd.read_csv(bge_lq_path, dtype={"kommune_code": str}).rename(
        columns={"lq_bge_ge1": "lq_bge"}
    )
    lq_df["kommune_code"] = lq_df["kommune_code"].str.zfill(3)
    verifier_specs = []
    tfidf_lq_path = RUN_DIR / "spatial_tfidf/tfidf_statbank_lq_municipalities.csv"
    if tfidf_lq_path.exists():
        tfidf_source = pd.read_csv(tfidf_lq_path, dtype={"kommune_code": str})
        tfidf_source["kommune_code"] = tfidf_source["kommune_code"].str.zfill(3)
        lq_df = lq_df.merge(
            tfidf_source[["kommune_code", "ai_firms_tfidf_ge1", "lq_tfidf_ge1"]],
            on="kommune_code", how="left",
        )
        tfidf_summary = json.loads((tfidf_lq_path.parent / "tfidf_spatial_summary.json").read_text(encoding="utf-8"))
        verifier_specs.append({
            "spec": tfidf_summary.get("classification", "tfidf_rf_v3_kw_gated_ge1"),
            "ai_firms": tfidf_summary.get("ai_firms_tfidf_ge1_mapped"),
            "urban_lq": tfidf_summary["urban_lq"],
            "peripheral_lq": tfidf_summary["peripheral_lq"],
        })
    bge_summary = json.loads((RUN_DIR / "spatial_bge/bge_spatial_summary.json").read_text(encoding="utf-8"))
    verifier_specs.append({
        "spec": "bge_m3_v3_ge1",
        "ai_firms": bge_summary.get("ai_firms_bge_ge1_mapped"),
        "urban_lq": bge_summary["urban_lq"],
        "peripheral_lq": bge_summary["peripheral_lq"],
    })
    for verified_csv in sorted((RUN_DIR / "verifiers").glob("*/spatial_verified/verified_statbank_lq_municipalities.csv")):
        verifier_id = verified_csv.parents[1].name
        prefix = "gemini" if "gemini" in verifier_id else ("gemma4" if "gemma" in verifier_id else verifier_id)
        source = pd.read_csv(verified_csv, dtype={"kommune_code": str})
        source["kommune_code"] = source["kommune_code"].str.zfill(3)
        source = source.rename(columns={
            "ai_firms_verified_ge1": f"ai_firms_{prefix}_ge1",
            "lq_verified_ge1": f"lq_{prefix}_ge1",
            "ai_firms_verified_ge2": f"ai_firms_{prefix}_ge2",
            "lq_verified_ge2": f"lq_{prefix}_ge2",
        })[[
            "kommune_code", f"ai_firms_{prefix}_ge1", f"lq_{prefix}_ge1",
            f"ai_firms_{prefix}_ge2", f"lq_{prefix}_ge2",
        ]]
        lq_df = lq_df.merge(source, on="kommune_code", how="left")
        v_sum = json.loads((verified_csv.parent / "verified_spatial_summary.json").read_text(encoding="utf-8"))
        if prefix == "gemini":
            dst_csv = verified_csv.parent / "verified_dst_kommune_groups.csv"
            if dst_csv.exists():
                dst_groups_df = pd.read_csv(dst_csv)
        verifier_specs.extend([
            {
                "spec": f"{prefix}_ge1",
                "ai_firms": v_sum["ai_firms_verified_ge1"],
                "urban_lq": v_sum["urban_lq_ge1"],
                "peripheral_lq": v_sum["peripheral_lq_ge1"],
            },
            {
                "spec": f"{prefix}_ge2",
                "ai_firms": v_sum["ai_firms_verified_ge2"],
                "urban_lq": v_sum["urban_lq_ge2"],
                "peripheral_lq": v_sum["peripheral_lq_ge2"],
            },
        ])
    summary = bge_summary
    spec_df = pd.DataFrame(verifier_specs)
else:
    lq_df = pd.read_csv(ROOT / "data/processed/spatial_run2_v1/run2_statbank_lq_municipalities.csv", dtype={"kommune_code": str})
    spec_df = pd.read_csv(ROOT / "data/processed/spatial_run2_v1/run2_spec_comparison.csv")
    summary = json.loads((ROOT / "data/processed/spatial_run2_v1/run2_spatial_summary.json").read_text(encoding="utf-8"))

plt.rcParams["figure.dpi"] = 120
plt.rcParams["axes.spines.top"] = False
plt.rcParams["axes.spines.right"] = False
print(f"Sampled municipalities: {int((lq_df['firms_in_sample'] > 0).sum())}/98 | Mapped firms: {int(lq_df['firms_in_sample'].sum()):,} | Run: {RUN_DIR.name}")

if "ai_firms_gemini_ge1" in lq_df:
    lq_df["sample_share_pct"] = lq_df["firms_in_sample"] / lq_df["firms_in_sample"].sum() * 100
    lq_df["enterprise_share_pct"] = lq_df["total_enterprises_dst_2024"] / lq_df["total_enterprises_dst_2024"].sum() * 100
    lq_df["sample_coverage_ratio"] = lq_df["sample_share_pct"] / lq_df["enterprise_share_pct"]
    for prefix in ["tfidf", "bge", "gemini", "gemma4"]:
        count_col = "ai_firms_bge_ge1" if prefix == "bge" else f"ai_firms_{prefix}_ge1"
        if count_col in lq_df.columns:
            lq_df[f"{prefix}_ai_rate_pct"] = np.where(
                lq_df["firms_in_sample"] > 0,
                lq_df[count_col] / lq_df["firms_in_sample"] * 100,
                np.nan,
            )
"""),
        md("## 1. Geographic Coverage and Sample Representativeness"),
        code("""
coverage = (
    lq_df.groupby("location_tier", as_index=False)
    .agg(
        municipalities=("kommune_code", "nunique"),
        municipalities_sampled=("firms_in_sample", lambda s: int((s > 0).sum())),
        sample_firms=("firms_in_sample", "sum"),
        tfidf_v3_ai_firms=("ai_firms_tfidf_ge1", "sum"),
        bge_ai_firms=("ai_firms_bge_ge1", "sum"),
        gemini_ai_firms=("ai_firms_gemini_ge1", "sum"),
        gemma4_ai_firms=("ai_firms_gemma4_ge1", "sum"),
        enterprises=("total_enterprises_dst_2024", "sum"),
    )
    .sort_values("location_tier", ascending=False)
    .reset_index(drop=True)
)
coverage["sample_share_pct"] = coverage["sample_firms"] / coverage["sample_firms"].sum() * 100
coverage["enterprise_share_pct"] = coverage["enterprises"] / coverage["enterprises"].sum() * 100
coverage["sample_coverage_ratio"] = coverage["sample_share_pct"] / coverage["enterprise_share_pct"]
coverage["gemini_ai_rate_pct"] = coverage["gemini_ai_firms"] / coverage["sample_firms"] * 100
display(coverage.round(2))

fig, axes = plt.subplots(1, 2, figsize=(14.5, 4.9))

x = np.arange(len(coverage))
w = 0.34
b1 = axes[0].bar(x - w/2, coverage["sample_share_pct"], w, label="Run 2 sample (%)", color=PROJECT_PALETTE["bge"])
b2 = axes[0].bar(x + w/2, coverage["enterprise_share_pct"], w, label="GF12 enterprise base (%)", color=PROJECT_PALETTE["gemma4"])
axes[0].set_xticks(x)
axes[0].set_xticklabels([f"{t.title()} (v1)" for t in coverage["location_tier"]])
axes[0].set_ylabel("Share of Denmark (%)")
axes[0].set_ylim(0, 76)
axes[0].set_title("A. Sample Composition vs. National Business Base", fontweight="bold")
for i, r in coverage.iterrows():
    axes[0].text(i - w/2, r["sample_share_pct"] + 1.2, f"{r['sample_share_pct']:.1f}%", ha="center", fontsize=8.8, fontweight="bold")
    axes[0].text(i + w/2, r["enterprise_share_pct"] + 1.2, f"{r['enterprise_share_pct']:.1f}%", ha="center", fontsize=8.8)
axes[0].legend(frameon=False)
axes[0].grid(axis="y", linestyle="--", alpha=0.3)

active_cov = lq_df[lq_df["firms_in_sample"] > 0].copy()
axes[1].scatter(
    active_cov["enterprise_share_pct"],
    active_cov["sample_share_pct"],
    s=np.clip(active_cov["firms_in_sample"] * 2.2, 22, 280),
    c=active_cov["location_tier"].map({"urban": PROJECT_PALETTE["urban"], "peripheral": PROJECT_PALETTE["peripheral"]}),
    alpha=0.78, edgecolors="white", linewidth=0.6,
)
max_share = max(active_cov["enterprise_share_pct"].max(), active_cov["sample_share_pct"].max()) * 1.12
axes[1].plot([0, max_share], [0, max_share], "--", color="#DC2626", linewidth=1, label="Proportional parity (1:1)")
axes[1].set_xlim(-0.4, max_share)
axes[1].set_ylim(-0.6, max_share)

# Label largest hubs + top oversampled tech suburbs with automatic vertical repulsion
callout_names = {"Copenhagen", "Aarhus", "Odense", "Aalborg", "Ballerup", "Rudersdal", "Herlev", "Hørsholm"}
callout_pts = [
    (r.kommune_name, float(r.enterprise_share_pct), float(r.sample_share_pct))
    for r in active_cov[active_cov["kommune_name"].isin(callout_names)].itertuples()
]
annotate_repelled(axes[1], callout_pts, min_dy_frac=0.06, fontsize=8.2)
axes[1].set_xlabel("Municipality share of DK enterprises (%, GF12)")
axes[1].set_ylabel("Municipality share of Run 2 sample (%)")
axes[1].set_title("B. Municipality-Level Sampling Coverage", fontweight="bold")
axes[1].legend(frameon=False, loc="lower right")
axes[1].grid(linestyle="--", alpha=0.3)

plt.tight_layout()
plt.show()
"""),
        md("""
## 2. Specification Invariance (`v1` Baseline) & Official Statistics Denmark 5-Tier Sensitivity

1. **Panel A (`v1` baseline across all 6 `v3`/LLM specifications):** Once TF-IDF is upgraded to the retrained `v3` keyword-gated classifier (`tfidf_rf_v3_kw_gated_ge1`, `n = 386`), **every paradigm** (`TF-IDF v3`, `BGE-M3 v3`, `Gemini`, `Gemma 4`) places Urban LQ tightly inside **`1.99–2.09`** and Peripheral LQ inside **`0.38–0.43`**.
2. **Panel B (Official Statistics Denmark `Kommunegrupper v1:2018–` 5-tier gradient):** Breaking the `98` municipalities into Statistics Denmark's official urban–rural hierarchy reveals a **strictly monotonic 5-step gradient** in both `GF12` LQ (`2.07 → 1.72 → 0.49 → 0.28 → 0.03`) and within-sample AI propensity (`38.8% → 30.0% → 20.7% → 13.5% → 2.7%`).
"""),
        code("""
display(spec_df)
if dst_groups_df is not None:
    display(dst_groups_df)

fig, axes = plt.subplots(1, 2 if dst_groups_df is not None else 1, figsize=(15.5 if dst_groups_df is not None else 9.5, 4.6))
ax0 = axes[0] if dst_groups_df is not None else axes

x = np.arange(len(spec_df))
w = 0.36
ax0.bar(x - w/2, spec_df["urban_lq"], w, label="Urban LQ (v1)", color=PROJECT_PALETTE["urban"])
ax0.bar(x + w/2, spec_df["peripheral_lq"], w, label="Peripheral LQ (v1)", color=PROJECT_PALETTE["peripheral"])
ax0.axhline(1.0, color="#DC2626", linestyle="--", linewidth=1.1, label="National parity (LQ = 1.0)")
ax0.set_xticks(x)
ax0.set_xticklabels(spec_df["spec"], rotation=20, ha="right", fontsize=8.5)
ax0.set_ylabel("Location Quotient (LQ)")
ax0.set_title("A. Urban vs. Peripheral LQ Across All v3 & LLM Specs", fontweight="bold")
for i, r in spec_df.iterrows():
    ax0.text(i - w/2, r["urban_lq"] + 0.05, f"{r['urban_lq']:.2f}", ha="center", fontsize=8.2)
    ax0.text(i + w/2, r["peripheral_lq"] + 0.05, f"{r['peripheral_lq']:.2f}", ha="center", fontsize=8.2)
ax0.set_ylim(0, 2.45)
ax0.legend(frameon=False, fontsize=8.5)
ax0.grid(axis="y", linestyle="--", alpha=0.3)

if dst_groups_df is not None:
    ax1 = axes[1]
    y_d = np.arange(len(dst_groups_df))
    dst_cols = [
        PROJECT_PALETTE.get(k, "#64748B") for k in dst_groups_df["dst_group_key"]
    ]
    bars = ax1.barh(y_d, dst_groups_df["lq_gf12"], color=dst_cols, edgecolor="#1E293B", linewidth=0.5)
    ax1.axvline(1.0, color="#DC2626", linestyle="--", linewidth=1.2, label="National parity (LQ = 1.0)")
    ax1.set_yticks(y_d)
    ax1.set_yticklabels(dst_groups_df["dst_group_label"], fontsize=8.8)
    ax1.invert_yaxis()
    ax1.set_xlim(0, dst_groups_df["lq_gf12"].max() * 1.38)
    ax1.set_xlabel("GF12 Location Quotient (Gemini >= 1)")
    ax1.set_title("B. Official DST 5-Tier Kommunegrupper Sensitivity", fontweight="bold")
    for bar, r in zip(bars, dst_groups_df.itertuples()):
        ax1.text(
            r.lq_gf12 + 0.05,
            bar.get_y() + bar.get_height() / 2,
            f"LQ={r.lq_gf12:.2f} | {r.within_sample_ai_share_pct:.1f}% AI (n={r.ai_firms}/{r.firms_in_sample})",
            va="center", fontsize=8.1,
        )
    ax1.legend(frameon=False, loc="lower right", fontsize=8.5)
    ax1.grid(axis="x", linestyle="--", alpha=0.3)

plt.tight_layout()
plt.show()
"""),
        md("""
## 3. Diverging Denmark Municipality LQ Choropleths (`LQ = 1.0` Parity Center + Greater CPH & Bornholm Insets)

Both maps share an identical **diverging color scale centered at `LQ = 1.0`** (`< 1.0` cool blue = below national business share; `1.0` off-white = parity; `> 1.0` warm red = AI specialization). Municipalities with **`1–2` verified AI firms** are overlaid with **diagonal hatching** to flag small-denominator volatility, while `0`-AI / unsampled municipalities appear in neutral light slate.
"""),
        code("""
bge_lq_col = "lq_bge" if "lq_bge" in lq_df.columns else "lq_bge_ge1"
bge_map = {r["kommune_code"]: (r[bge_lq_col] if r["ai_firms_bge_ge1"] > 0 else None) for _, r in lq_df.iterrows()}
gem_map = {r["kommune_code"]: (r["lq_gemini_ge1"] if r["ai_firms_gemini_ge1"] > 0 else None) for _, r in lq_df.iterrows()}
bge_small = set(lq_df.loc[lq_df["ai_firms_bge_ge1"].between(1, 2), "kommune_code"])
gem_small = set(lq_df.loc[lq_df["ai_firms_gemini_ge1"].between(1, 2), "kommune_code"])
vmax = min(
    max([v for v in bge_map.values() if v is not None] + [v for v in gem_map.values() if v is not None]),
    5.5,
)

fig, axes = plt.subplots(1, 2, figsize=(15.6, 6.8))
plot_denmark_choropleth(
    axes[0], GEOJSON_PATH, bge_map,
    cmap="RdBu_r", vmin=0.0, vcenter=1.0, vmax=vmax,
    hatched_codes=bge_small,
    colorbar_label="Location Quotient (parity = 1.0; hatched = 1–2 AI firms)",
    title=f"A. AI-Marketing LQ — BGE-M3 + LogReg (>= 1, n = {int(lq_df['ai_firms_bge_ge1'].sum())})",
)
plot_denmark_choropleth(
    axes[1], GEOJSON_PATH, gem_map,
    cmap="RdBu_r", vmin=0.0, vcenter=1.0, vmax=vmax,
    hatched_codes=gem_small,
    colorbar_label="Location Quotient (parity = 1.0; hatched = 1–2 AI firms)",
    title=f"B. AI-Marketing LQ — Gemini Verification (>= 1, n = {int(lq_df['ai_firms_gemini_ge1'].sum())})",
)
plt.tight_layout()
plt.show()
"""),
        md("## 4. Top Stable Municipalities (`>= 3` AI Firms) & Cross-Model LQ Correlation"),
        code("""
stable = (
    lq_df[lq_df["ai_firms_gemini_ge1"] >= 3]
    .sort_values("lq_gemini_ge1", ascending=False)
    .head(15)
    .copy()
)
low_count = (
    lq_df[lq_df["ai_firms_gemini_ge1"].between(1, 2)]
    .sort_values(["ai_firms_gemini_ge1", "lq_gemini_ge1"], ascending=[True, False])
)
cols_show = [c for c in [
    "kommune_name", "location_tier", "dst_kommune_group", "firms_in_sample",
    "sample_coverage_ratio", "total_enterprises_dst_2024",
    "ai_firms_tfidf_ge1", "ai_firms_bge_ge1",
    "ai_firms_gemini_ge1", "gemini_ai_rate_pct", "lq_gemini_ge1",
    "ai_firms_gemma4_ge1", "lq_gemma4_ge1",
] if c in stable.columns]
display(stable[cols_show].round(3))

fig, axes = plt.subplots(1, 2, figsize=(15.0, 5.2))

t_rev = stable.sort_values("lq_gemini_ge1").copy()
y = np.arange(len(t_rev))
colors = [PROJECT_PALETTE["urban"] if tier == "urban" else PROJECT_PALETTE["peripheral"] for tier in t_rev["location_tier"]]
bars = axes[0].barh(y, t_rev["lq_gemini_ge1"], color=colors)
axes[0].set_yticks(y)
axes[0].set_yticklabels(t_rev["kommune_name"], fontsize=9)
axes[0].axvline(1.0, color="#DC2626", linestyle="--", linewidth=1.4, label="Parity (LQ = 1.00)")
axes[0].set_xlim(0, t_rev["lq_gemini_ge1"].max() * 1.24)
axes[0].set_xlabel("Location Quotient (Gemini >= 1)")
axes[0].set_title("A. Top Municipalities by LQ (AI firms >= 3)", fontweight="bold")
axes[0].legend(frameon=False, fontsize=8.5, loc="lower right")
for bar, row in zip(bars, t_rev.itertuples()):
    axes[0].text(
        row.lq_gemini_ge1 + 0.06,
        bar.get_y() + bar.get_height() / 2,
        f"{row.lq_gemini_ge1:.2f} (n={int(row.ai_firms_gemini_ge1)})",
        va="center", fontsize=8.3,
    )

active = lq_df[lq_df["ai_firms_gemini_ge1"] > 0].copy()
axes[1].scatter(
    active["lq_gemini_ge1"], active["lq_gemma4_ge1"],
    s=np.clip(active["ai_firms_gemini_ge1"] * 9, 25, 380),
    alpha=0.75, color=PROJECT_PALETTE["bge"], edgecolors="white", linewidth=0.6,
)
lim = max(active["lq_gemini_ge1"].max(), active["lq_gemma4_ge1"].max()) * 1.12
axes[1].plot([0, lim], [0, lim], "--", color="#94A3B8", linewidth=1)
axes[1].set_xlim(0, lim)
axes[1].set_ylim(0, lim)

pts_lq = [
    (r.kommune_name, float(r.lq_gemini_ge1), float(r.lq_gemma4_ge1))
    for r in active[active["ai_firms_gemini_ge1"] >= 8].itertuples()
]
annotate_repelled(axes[1], pts_lq, min_dy_frac=0.055, fontsize=8.2)

active_pair = active[["lq_gemini_ge1", "lq_gemma4_ge1"]].dropna()
pearson_r = pearsonr(active_pair.iloc[:, 0], active_pair.iloc[:, 1]).statistic
spearman_rho = spearmanr(active_pair.iloc[:, 0], active_pair.iloc[:, 1]).statistic
axes[1].set_xlabel("Municipality LQ — Gemini (>= 1)")
axes[1].set_ylabel("Municipality LQ — Gemma 4 e4b (>= 1)")
axes[1].set_title(
    f"B. Gemini vs. Gemma 4 Municipality LQ (r={pearson_r:.4f}, ρ={spearman_rho:.4f})",
    fontweight="bold", fontsize=10.5,
)
axes[1].grid(linestyle="--", alpha=0.3)

plt.tight_layout()
plt.show()
print(f"Excluded 1–2 firm municipalities ({len(low_count)}): " + ", ".join(
    f"{r.kommune_name} (n={int(r.ai_firms_gemini_ge1)})" for r in low_count.itertuples()
))
"""),
        md("## 5. Concentration Across All 98 Municipalities (Lorenz Curves & Gini)"),
        code("""
def lorenz_curve(values: pd.Series):
    x = np.sort(np.asarray(values, dtype=float))
    cum = np.r_[0, np.cumsum(x)]
    cum = cum / cum[-1] if cum[-1] else cum
    pop = np.linspace(0, 1, len(cum))
    gini = 1 - 2 * np.trapezoid(cum, pop)
    return pop, cum, gini

series_specs = [
    ("GF12 enterprise base", "total_enterprises_dst_2024", "#94A3B8", "--"),
    ("Run 2 sample (n=1,106)", "firms_in_sample", "#0F172A", ":"),
    ("TF-IDF RF v3 (kw-gated >=1)", "ai_firms_tfidf_ge1", PROJECT_PALETTE["tfidf"], "-."),
    ("BGE-M3 LogReg v3 (>=1)", "ai_firms_bge_ge1", PROJECT_PALETTE["bge"], "-"),
    ("Gemini verified (>=1)", "ai_firms_gemini_ge1", PROJECT_PALETTE["gemini"], "-"),
    ("Gemma 4 verified (>=1)", "ai_firms_gemma4_ge1", PROJECT_PALETTE["gemma4"], "--"),
]
rows = []
for label, col, _, _ in series_specs:
    if col not in lq_df.columns:
        continue
    vals = lq_df[col].fillna(0)
    _, _, gini = lorenz_curve(vals)
    tot = int(vals.sum())
    top5 = int(vals.nlargest(5).sum())
    rows.append({
        "Distribution": label,
        "Total firms": tot,
        "Gini": round(gini, 4),
        "Top 5 municipalities share (%)": round(top5 / tot * 100, 1) if tot else np.nan,
        "Active municipalities": int((vals > 0).sum()),
    })
display(pd.DataFrame(rows))

fig, ax = plt.subplots(figsize=(8.6, 5.4))
for label, col, color, ls in series_specs:
    if col not in lq_df.columns:
        continue
    p, c, g = lorenz_curve(lq_df[col].fillna(0))
    ax.plot(p, c, label=f"{label} (Gini={g:.3f})", linewidth=2, color=color, linestyle=ls)
ax.plot([0, 1], [0, 1], "--", color="#CBD5E1", label="Equal distribution")
ax.set_xlabel("Cumulative share of Denmark's 98 municipalities")
ax.set_ylabel("Cumulative share of firms / enterprises")
ax.set_title("Lorenz Concentration Curves Across All 98 Municipalities", fontweight="bold")
ax.legend(frameon=False, fontsize=8.5, loc="upper left")
ax.grid(alpha=0.2)
plt.tight_layout()
plt.show()
"""),
    ])


def build_spatial_autocorrelation_nb() -> nbf.NotebookNode:
    return new_nb([
        md("""
# Run 2 — Spatial Autocorrelation: EB-Rate Moran's I, LISA, Getis-Ord Gi* & Sub-Question 3

This notebook consumes the checksum-bound `spatial_autocorrelation` pipeline stage
(`python -m pipeline.run_spatial_autocorrelation --config configs/run2_repro.yaml`)
to test spatial dependence in AI-marketing propensity across Danish municipalities and
directly answer **Sub-Question 3** (*to what extent does AI-marketing activity extend
beyond the main urban centres?*).

### Key Methodological Design
1. **Separating AI propensity from CVR seed coverage:** Measuring Location Quotients or
   rates against all Statistics Denmark (`GF12`) active enterprises conflates AI propensity
   with where the targeted CVR seed sampled firms (`r ≈ 0.91`). The primary measure is
   therefore **AI share of sampled firms** (`AI firms / sampled firms`), tested with the
   **Assunção–Reis (1999) Empirical-Bayes Moran's I for rates** (`share_ebi`).
2. **Missing data vs. true zeros:** Municipalities with `0` sampled firms (`8 / 98`) are
   treated as **missing (`NaN`)** and excluded before building spatial weights (`n = 90`),
   never imputed as `0%` AI. Municipalities with `1–2` sampled firms are retained in global
   rate tests (where EB variance weighting accounts for precision) but masked as
   **`Insufficient data`** (hatched) on local cluster maps (`MIN_SAMPLED = 3`).
3. **Projected spatial weights (`EPSG:25832`) + Official DST 5-Tier Sensitivity:** Buffered
   queen contiguity (`100 m` tolerance, resolving enclave borders such as Frederiksberg–Copenhagen)
   is augmented with curated ferry/bridge links (`islands`) and cross-checked against `queen`,
   `knn6`, and `dist40`, with quasi-binomial GLM controls tested under both `v1` and
   **Statistics Denmark's official `Kommunegrupper v1:2018–`** typology.
"""),
        code("""
import json
import os
import sys
from pathlib import Path

import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle

ROOT = Path(os.environ.get("PIPELINE_REPO_ROOT", Path.cwd())).resolve()
while not (ROOT / "data").exists() and ROOT.parent != ROOT:
    ROOT = ROOT.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
RUN_DIR = Path(os.environ.get("PIPELINE_RUN_DIR", ROOT / "outputs/run2_repro")).resolve()

from ai_spatial.figures import (
    BORNHOLM_CODES,
    BORNHOLM_X,
    BORNHOLM_Y,
    CPH_ZOOM_X,
    CPH_ZOOM_Y,
    MAIN_DK_X,
    MAIN_DK_Y,
    annotate_repelled,
    format_perm_p,
    plot_correlogram_with_envelope,
    plot_eb_shrinkage_diagram,
    plot_projected_cluster_map_with_insets,
    plot_projected_continuous_map,
)
from ai_spatial.plotting import PROJECT_PALETTE
from ai_spatial.spatial_autocorrelation import (
    CLUSTER_COLORS,
    MIN_SAMPLED,
    PRIMARY_WEIGHTS,
    STABILITY_THRESHOLD,
    analyze_spatial_autocorrelation,
    resolve_run_inputs,
)
from ai_spatial.spatial_weights import (
    build_weight_sets,
    load_island_links,
    load_municipality_geometries,
)

GEOJSON_PATH = ROOT / "data/external/github_post_kom.json"
ISLAND_LINKS_PATH = ROOT / "data/external/island_links.csv"
DST_YAML_PATH = ROOT / "configs/spatial_classification_dst_v1.yaml"
OUT_DIR = RUN_DIR / "spatial_autocorrelation"
report_path = OUT_DIR / "spatial_autocorrelation_report.json"

# Consume precomputed pipeline stage artefacts; run on demand only if missing
if not (report_path.exists() and (OUT_DIR / "primary_null_sim.npy").exists()):
    mun_csv, company_map_csv = resolve_run_inputs(RUN_DIR, ROOT, OUT_DIR)
    report = analyze_spatial_autocorrelation(
        municipality_csv=mun_csv,
        company_map_csv=company_map_csv,
        geojson_path=GEOJSON_PATH,
        island_links_path=ISLAND_LINKS_PATH,
        dst_classification_yaml=DST_YAML_PATH if DST_YAML_PATH.exists() else None,
        output_dir=OUT_DIR,
    )
else:
    report = json.loads(report_path.read_text(encoding="utf-8"))

PRIMARY_CLF = report["primary_specification"]["classifier"]
mun_df = pd.read_csv(OUT_DIR / "municipality_metrics.csv", dtype={"kommune_code": str})
mun_df["kommune_code"] = mun_df["kommune_code"].str.zfill(3)
global_df = pd.read_csv(OUT_DIR / "global_morans_i.csv")
sens_df = pd.read_csv(OUT_DIR / "sensitivity_matrix.csv")
jc_df = pd.read_csv(OUT_DIR / "join_counts.csv")
lisa_primary = pd.read_csv(OUT_DIR / "lisa_primary.csv", dtype={"kommune_code": str})
lisa_primary["kommune_code"] = lisa_primary["kommune_code"].str.zfill(3)
stability_df = pd.read_csv(OUT_DIR / "cluster_stability.csv", dtype={"kommune_code": str})
stability_df["kommune_code"] = stability_df["kommune_code"].str.zfill(3)
sq3_df = pd.read_csv(OUT_DIR / "sq3_tests.csv")
bv_df = pd.read_csv(OUT_DIR / "bivariate_lisa_share_vs_density.csv", dtype={"kommune_code": str})
bv_df["kommune_code"] = bv_df["kommune_code"].str.zfill(3)
corr_df = pd.read_csv(OUT_DIR / "correlogram.csv")
periph_df = pd.read_csv(OUT_DIR / "peripheral_above_national_share.csv", dtype={"kommune_code": str})
dst_typ_path = OUT_DIR / "dst_typology_summary.csv"
dst_typ_df = pd.read_csv(dst_typ_path) if dst_typ_path.exists() else None
scatter_df = pd.read_csv(OUT_DIR / "primary_moran_scatter.csv", dtype={"kommune_code": str})
null_sim = np.load(OUT_DIR / "primary_null_sim.npy")
geoms_all = load_municipality_geometries(GEOJSON_PATH, mun_df["kommune_code"].tolist())
unsampled_set = set(mun_df.loc[mun_df["firms_in_sample"] == 0, "kommune_code"])

plt.rcParams["figure.dpi"] = 120
pg = report["primary_global"]
print(
    f"Primary spec: {PRIMARY_CLF} | metric={pg['metric']} | weights={pg['weights']} | "
    f"n={pg['n']}/98 analysed | I={pg['i']:.4f} (E[I]={pg['expected_i']:.4f}, "
    f"z={pg['z_sim']:.2f}, {format_perm_p(pg['p_sim'], pg['permutations'])}, {pg['permutations']:,} permutations)"
)
"""),
        md("""
## 1. Data & Seed-Coverage Confounding Diagnostics

Before testing spatial clustering, we audit count sparsity across Denmark's `98`
municipalities and compare raw per-enterprise AI density against smoothed within-sample AI
share on **two separate y-axes (shared x-axis)** to demonstrate how `share_ebi` removes
CVR seed-coverage confounding.
"""),
        code("""
ai_col = f"ai_firms_{PRIMARY_CLF}"
sampled_mask = mun_df["firms_in_sample"] > 0
sub_df = mun_df[sampled_mask].copy()
nat_share = report["analysis_set"]["national_ai_share_primary"] * 100

buckets = pd.Series(
    np.select(
        [
            mun_df["firms_in_sample"] == 0,
            mun_df[ai_col].fillna(0) == 0,
            mun_df[ai_col].between(1, 2),
            mun_df[ai_col] >= 3,
        ],
        [
            "Unsampled (0 sampled -> NaN)",
            "Sampled, 0 AI firms",
            "1–2 AI firms (small count)",
            ">= 3 AI firms",
        ],
        default="Other",
    )
).value_counts().reindex([
    "Unsampled (0 sampled -> NaN)",
    "Sampled, 0 AI firms",
    "1–2 AI firms (small count)",
    ">= 3 AI firms",
])

fig = plt.figure(figsize=(17.0, 5.6))
gs = fig.add_gridspec(2, 3, width_ratios=[0.95, 1.25, 1.15], hspace=0.28, wspace=0.28)
ax_a = fig.add_subplot(gs[:, 0])
ax_b = fig.add_subplot(gs[:, 1])
ax_c1 = fig.add_subplot(gs[0, 2])
ax_c2 = fig.add_subplot(gs[1, 2], sharex=ax_c1)

# Panel A: Sparsity bars
bar_colors = ["#94A3B8", "#CBD5E1", "#F59E0B", PROJECT_PALETTE["bge"]]
bars = ax_a.barh(buckets.index, buckets.values, color=bar_colors, edgecolor="#334155")
for bar, val in zip(bars, buckets.values):
    ax_a.text(val + 0.9, bar.get_y() + bar.get_height() / 2, f"{int(val)}", va="center", fontweight="bold")
ax_a.invert_yaxis()
ax_a.set_xlim(0, buckets.max() * 1.20)
ax_a.set_xlabel("Municipalities (out of 98)")
ax_a.set_title(f"A. Municipality Count Sparsity\\n({PRIMARY_CLF})", fontweight="bold", fontsize=10.8)
ax_a.grid(axis="x", linestyle="--", alpha=0.4)
ax_a.spines["top"].set_visible(False)
ax_a.spines["right"].set_visible(False)

# Panel B: Seed coverage map with Greater CPH & Bornholm insets and clean 2-line title
cov_diag = report["coverage_diagnostic"]
plot_projected_continuous_map(
    geoms_all,
    dict(zip(mun_df["kommune_code"], mun_df["coverage_per_10k"])),
    ax=ax_b,
    unsampled_codes=unsampled_set,
    cmap="YlGnBu",
    colorbar_label="Sampled firms per 10k DST enterprises",
    title=f"B. CVR Seed Coverage\\n(Moran's I = {cov_diag['moran_i_coverage']:.3f}, {format_perm_p(cov_diag['p_sim'])})",
)

# Panel C (stacked top & bottom): Decoupling AI propensity from seed coverage without dual-axis distortion
cov_x = sub_df["coverage_per_10k"].to_numpy(float)
ai_per_10k = (sub_df[ai_col] / sub_df["total_enterprises_dst_2024"] * 10_000).to_numpy(float)
share_pct = (sub_df[f"share_smooth_{PRIMARY_CLF}"] * 100).to_numpy(float)
r_dens = cov_diag[f"corr_coverage_vs_density_{PRIMARY_CLF}"]
r_share = cov_diag[f"corr_coverage_vs_share_{PRIMARY_CLF}"]
xs_line = np.linspace(cov_x.min(), cov_x.max(), 100)

m1, b1 = np.polyfit(cov_x, ai_per_10k, 1)
ax_c1.scatter(cov_x, ai_per_10k, color="#DC2626", alpha=0.75, s=28, edgecolor="white", lw=0.4)
ax_c1.plot(xs_line, m1 * xs_line + b1, color="#991B1B", lw=1.5, label=f"OLS fit (r = {r_dens:.3f})")
ax_c1.set_ylabel("AI / 10k DST ent.")
ax_c1.set_title("C1. Per-Enterprise AI Rate vs. Seed Coverage", fontweight="bold", fontsize=10)
ax_c1.legend(frameon=False, fontsize=8.5, loc="upper left")
ax_c1.grid(linestyle="--", alpha=0.35)
ax_c1.spines["top"].set_visible(False)
ax_c1.spines["right"].set_visible(False)
plt.setp(ax_c1.get_xticklabels(), visible=False)

m2, b2 = np.polyfit(cov_x, share_pct, 1)
ax_c2.scatter(cov_x, share_pct, color=PROJECT_PALETTE["bge"], marker="^", alpha=0.78, s=30, edgecolor="white", lw=0.4)
ax_c2.plot(xs_line, m2 * xs_line + b2, color="#1E3A8A", lw=1.5, label=f"OLS fit (r = {r_share:.3f})")
ax_c2.axhline(nat_share, color="#64748B", ls="--", lw=1.0, label=f"Mean ({nat_share:.1f}%)")
ax_c2.set_xlabel("Seed coverage (sampled firms per 10k DST enterprises)")
ax_c2.set_ylabel("EB AI share (%)")
ax_c2.set_ylim(0, max(45.0, share_pct.max() * 1.12))
ax_c2.set_title("C2. Within-Sample EB AI Share vs. Seed Coverage", fontweight="bold", fontsize=10)
ax_c2.legend(frameon=False, fontsize=8.2, loc="lower right")
ax_c2.grid(linestyle="--", alpha=0.35)
ax_c2.spines["top"].set_visible(False)
ax_c2.spines["right"].set_visible(False)

plt.show()

excluded_tbl = pd.DataFrame(report["analysis_set"]["excluded_no_sampled_firms"])
print(f"Excluded unsampled municipalities ({len(excluded_tbl)}): " + ", ".join(
    f"{r.kommune_name} ({r.kommune_code})" for r in excluded_tbl.itertuples()
))
"""),
        md("""
## 2. Spatial Weights & Island Connectivity (`EPSG:25832`)

Weights are built on the `90` sampled municipalities in projected coordinates
(`ETRS89 / UTM Zone 32N`), combining `100 m` buffered queen contiguity with curated ferry
and fixed-link corridors (`islands`, `1` connected component, `0` nearest-centroid fallbacks).
"""),
        code("""
w_diag = report["weights_diagnostics_analysis_set"]
w_rows = [
    {
        "weights": wname,
        "n_analysed": w_diag[wname]["n"],
        "mean_neighbors": w_diag[wname]["mean_neighbors"],
        "min": w_diag[wname]["min_neighbors"],
        "max": w_diag[wname]["max_neighbors"],
        "single_neighbor_munis": w_diag[wname]["n_single_neighbor"],
        "connected_components": w_diag[wname]["n_components"],
        "nearest_fallbacks": len(w_diag[wname].get("nearest_neighbor_fallbacks", {})),
    }
    for wname in ("queen", "islands", "idw40", "knn6", "dist40")
]
display(pd.DataFrame(w_rows))

sub_geoms = geoms_all[geoms_all["kommune_code"].isin(sub_df["kommune_code"])].reset_index(drop=True)
unsampled_geoms = geoms_all[~geoms_all["kommune_code"].isin(sub_df["kommune_code"])].reset_index(drop=True)
weight_sets, _ = build_weight_sets(sub_geoms, island_links_path=ISLAND_LINKS_PATH)
curated_pairs = {tuple(sorted((a, b))) for a, b, _ in load_island_links(ISLAND_LINKS_PATH)}
centroids = sub_geoms.set_index("kommune_code")[["cx", "cy"]].to_dict("index")

fig, axes = plt.subplots(1, 2, figsize=(15.2, 6.2), gridspec_kw={"width_ratios": [1.35, 1.0]})

# Plot full extent including Bornholm ferry corridors + Greater Copenhagen zoom inset
sub_geoms.plot(ax=axes[0], color="#F1F5F9", edgecolor="#94A3B8", linewidth=0.35)
if len(unsampled_geoms):
    unsampled_geoms.plot(ax=axes[0], color="#94A3B8", edgecolor="#475569", linewidth=0.35)

w_isl = weight_sets["islands"]
def _draw_edges(target_ax, lw_q=0.55, lw_c=1.5):
    drawn = set()
    for src, nbrs in w_isl.neighbors.items():
        for dst in nbrs:
            edge = tuple(sorted((src, dst)))
            if edge in drawn:
                continue
            drawn.add(edge)
            c1, c2 = centroids[src], centroids[dst]
            is_cur = edge in curated_pairs
            target_ax.plot(
                [c1["cx"], c2["cx"]], [c1["cy"], c2["cy"]],
                color="#DC2626" if is_cur else PROJECT_PALETTE["bge"],
                linewidth=lw_c if is_cur else lw_q,
                linestyle="--" if is_cur else "-",
                alpha=0.9 if is_cur else 0.5,
                zorder=4 if is_cur else 2,
            )

_draw_edges(axes[0])
axes[0].add_patch(
    Rectangle(
        (CPH_ZOOM_X[0], CPH_ZOOM_Y[0]),
        CPH_ZOOM_X[1] - CPH_ZOOM_X[0],
        CPH_ZOOM_Y[1] - CPH_ZOOM_Y[0],
        fill=False, edgecolor="#0F172A", lw=0.9, ls="--", zorder=5,
    )
)
ax_cph = axes[0].inset_axes([0.62, 0.54, 0.36, 0.42])
sub_geoms.plot(ax=ax_cph, color="#F1F5F9", edgecolor="#64748B", linewidth=0.5)
_draw_edges(ax_cph, lw_q=0.9, lw_c=1.6)
ax_cph.set_xlim(*CPH_ZOOM_X)
ax_cph.set_ylim(*CPH_ZOOM_Y)
ax_cph.set_xticks([])
ax_cph.set_yticks([])
ax_cph.set_xlabel("")
ax_cph.set_ylabel("")
ax_cph.set_facecolor("#F8FAFC")
ax_cph.set_title("Greater Copenhagen Graph", fontsize=8.2, fontweight="bold", pad=2)

axes[0].legend(
    handles=[
        Line2D([0], [0], color=PROJECT_PALETTE["bge"], lw=1.2, label="Queen contiguity link (100 m buffer)"),
        Line2D([0], [0], color="#DC2626", lw=1.6, ls="--", label="Curated ferry / bridge link"),
        Patch(facecolor="#94A3B8", edgecolor="#475569", label=f"Unsampled excluded ({len(unsampled_geoms)})"),
    ],
    loc="lower left", frameon=True, fontsize=8.3,
)
axes[0].set_title("A. Primary Spatial Graph (`islands`, EPSG:25832)", fontweight="bold")
axes[0].set_axis_off()

bins = np.arange(0.5, 16.5, 1.0)
for wname, col in (("islands", PROJECT_PALETTE["bge"]), ("knn6", PROJECT_PALETTE["gemma4"])):
    cards = list(weight_sets[wname].cardinalities.values())
    axes[1].hist(cards, bins=bins, alpha=0.68, label=f"{wname} (mean={np.mean(cards):.2f})", color=col, edgecolor="#1E293B")
axes[1].set_xlabel("Number of neighbours")
axes[1].set_ylabel("Municipalities")
axes[1].set_title("B. Neighbour Cardinality Distribution", fontweight="bold")
axes[1].legend(frameon=False)
axes[1].grid(axis="y", linestyle="--", alpha=0.4)
axes[1].spines["top"].set_visible(False)
axes[1].spines["right"].set_visible(False)

plt.tight_layout()
plt.show()
"""),
        md("""
## 3. Raw vs. Empirical-Bayes Smoothed AI Share & Shrinkage Diagram

Panel C directly connects each municipality's unadjusted raw AI share (`○`) to its
Marshall Empirical-Bayes smoothed estimate (`●`) across `log(firms_in_sample)`: tiny
denominators (`n = 1–3`) shrink strongly toward the national sampled mean (`29.3%`),
while well-sampled hubs (`Copenhagen` `n = 265`, `Aarhus` `n = 122`) retain precision.
"""),
        code("""
raw_col = f"share_raw_{PRIMARY_CLF}"
eb_col = f"share_eb_{PRIMARY_CLF}"

fig, axes = plt.subplots(1, 3, figsize=(17.5, 6.0), gridspec_kw={"width_ratios": [1.1, 1.1, 1.0]})

raw_pct_map = {
    r.kommune_code: float(getattr(r, raw_col)) * 100.0
    for r in sub_df.itertuples()
}
eb_pct_map = {
    r.kommune_code: float(getattr(r, eb_col)) * 100.0
    for r in sub_df.itertuples()
}

plot_projected_continuous_map(
    geoms_all, raw_pct_map, ax=axes[0],
    unsampled_codes=unsampled_set, cmap="YlOrRd",
    vmin=0.0, vmax=float(np.nanpercentile(list(raw_pct_map.values()), 98)),
    colorbar_label="Raw AI share (%)",
    title=f"A. Raw AI Share of Sampled Firms ({PRIMARY_CLF})",
)
plot_projected_continuous_map(
    geoms_all, eb_pct_map, ax=axes[1],
    unsampled_codes=unsampled_set, cmap="YlOrRd",
    colorbar_label="EB-smoothed AI share (%)",
    title=f"B. Empirical-Bayes Smoothed Share (mean={nat_share:.1f}%)",
)
plot_eb_shrinkage_diagram(
    axes[2], sub_df, raw_col=raw_col, eb_col=eb_col, nat_share_pct=nat_share,
)
axes[2].spines["top"].set_visible(False)
axes[2].spines["right"].set_visible(False)

plt.tight_layout()
plt.show()
"""),
        md("""
## 4. Global Spatial Autocorrelation: Enhanced Moran Scatterplot, Null, Correlogram & Weight/Support Sensitivity
"""),
        code("""
primary_weights_tbl = global_df[
    (global_df["classifier"] == PRIMARY_CLF) & (global_df["metric"] == "share_ebi")
][["metric", "weights", "n", "i", "expected_i", "z_sim", "p_sim", "permutations"]]
display(primary_weights_tbl.round(5))
ms_path = OUT_DIR / "moran_min_sampled_sensitivity.csv"
if ms_path.exists():
    print(f"Well-sampled (n >= {MIN_SAMPLED}) Global Moran's I sensitivity:")
    display(pd.read_csv(ms_path)[["subset", "metric", "classifier", "weights", "n", "i", "z_sim", "p_sim"]].round(5))
display(jc_df.round(5))

from IPython.display import Image as _IPyImage, display as _ipy_display
moran_fig_path = OUT_DIR / "moran_i_diagnostic.png"
if moran_fig_path.exists():
    _ipy_display(_IPyImage(filename=str(moran_fig_path)))
"""),
        md(r"""
## 5. Local Clusters & Hot Spots: Quadrant-Tinted EB-Rate LISA, Commuting Scale (`dist40`), Continuous BGE-M3 & Gi\* z-Score

To overcome the flat-grey sparsity of binary `p < 0.05` maps:
1. **Quadrant tinting** gives every sampled municipality (`n >= 3`) a subtle directional tint (`High-High`, `Low-Low`, `High-Low`, `Low-High`), while `p < 0.05` clusters receive saturated fills and bold dark outlines.
2. **Greater Copenhagen zoom insets** include short municipality codes (`KBH`, `FRB`, `BAL`, `GEN`, `GLA`, `HER`, `HVI`, `TÅR`) and **major hub callouts** (`Aarhus`, `Odense`, `Aalborg`, `Vejle`, `Skanderborg`).
3. **Multi-scale & continuous views** compare contiguity (`islands`), commuting scale (`dist40` = 40 km), **continuous BGE-M3 firm probability** (`sum(bge_max_p)/n`), **Gemini (`>= 1`) verification**, and the **continuous Getis-Ord Gi\* z-score** gradient.
"""),
        code("""
tier_summary = pd.DataFrame({
    "LISA (p < 0.05)": lisa_primary["lisa_cluster_p05"].value_counts(),
    "LISA (BH q <= 0.10)": lisa_primary["lisa_cluster_q10"].value_counts(),
    "LISA (BH q <= 0.05)": lisa_primary["lisa_cluster_q05"].value_counts(),
    "Gi* (p < 0.05)": lisa_primary["gi_cluster_p05"].value_counts(),
    "Gi* (BH q <= 0.10)": lisa_primary["gi_cluster_q10"].value_counts(),
    "Gi* (BH q <= 0.05)": lisa_primary["gi_cluster_q05"].value_counts(),
}).fillna(0).astype(int)
display(tier_summary)

lisa_all = pd.read_csv(OUT_DIR / "lisa_results_all_specs.csv", dtype={"kommune_code": str})
lisa_all["kommune_code"] = lisa_all["kommune_code"].str.zfill(3)
dist40_local = lisa_all[(lisa_all["classifier"] == PRIMARY_CLF) & (lisa_all["weights"] == "dist40")]
alt_clf = "gemini_ge1" if (PRIMARY_CLF != "gemini_ge1" and "gemini_ge1" in set(lisa_all["classifier"])) else "bge_ge1"
alt_local = lisa_all[(lisa_all["classifier"] == alt_clf) & (lisa_all["weights"] == PRIMARY_WEIGHTS)]
bge_cont_path = OUT_DIR / "bge_continuous_lisa.csv"
bge_cont_local = pd.read_csv(bge_cont_path, dtype={"kommune_code": str}) if bge_cont_path.exists() else pd.DataFrame()
if len(bge_cont_local):
    bge_cont_local["kommune_code"] = bge_cont_local["kommune_code"].str.zfill(3)

fig, axes = plt.subplots(2, 2, figsize=(16.5, 15.2))
plot_projected_cluster_map_with_insets(
    geoms_all,
    dict(zip(lisa_primary["kommune_code"], lisa_primary["lisa_cluster_p05"])),
    CLUSTER_COLORS,
    ax=axes[0, 0],
    title=f"A. Primary EB-Rate LISA ({PRIMARY_CLF}, islands, p < 0.05)",
    quadrant_by_code=dict(zip(lisa_primary["kommune_code"], lisa_primary["lisa_quadrant"])),
    label_major_hubs=True,
    legend_ncol=3,
)
plot_projected_cluster_map_with_insets(
    geoms_all,
    dict(zip(dist40_local["kommune_code"], dist40_local["lisa_cluster_p05"])),
    CLUSTER_COLORS,
    ax=axes[0, 1],
    title=f"B. Commuting-Scale LISA ({PRIMARY_CLF}, dist40 = 40 km, p < 0.05)",
    quadrant_by_code=dict(zip(dist40_local["kommune_code"], dist40_local["lisa_quadrant"])),
    label_major_hubs=True,
    legend_ncol=3,
)
if len(bge_cont_local):
    plot_projected_cluster_map_with_insets(
        geoms_all,
        dict(zip(bge_cont_local["kommune_code"], bge_cont_local["cont_lisa_cluster_p05"])),
        CLUSTER_COLORS,
        ax=axes[1, 0],
        title="C. Continuous BGE-M3 Probability LISA (expected rate, islands, p < 0.05)",
        quadrant_by_code=dict(zip(bge_cont_local["kommune_code"], bge_cont_local["cont_lisa_quadrant"])),
        label_major_hubs=True,
        legend_ncol=3,
    )
else:
    gi_sig_codes = set(lisa_primary.loc[lisa_primary["gi_cluster_p05"].isin(["Hot spot", "Cold spot"]), "kommune_code"])
    plot_projected_continuous_map(
        geoms_all,
        dict(zip(lisa_primary["kommune_code"], lisa_primary["gi_z"])),
        ax=axes[1, 0],
        unsampled_codes=unsampled_set,
        outline_codes=gi_sig_codes,
        cmap="RdBu_r", vmin=-3.0, vcenter=0.0, vmax=3.5,
        colorbar_label="Gi* z-score (bold = p < 0.05)",
        title=f"C. Continuous Gi* z-score ({PRIMARY_CLF})",
    )
plot_projected_cluster_map_with_insets(
    geoms_all,
    dict(zip(alt_local["kommune_code"], alt_local["lisa_cluster_p05"])),
    CLUSTER_COLORS,
    ax=axes[1, 1],
    title=f"D. Verification Cross-Check ({alt_clf}, islands, p < 0.05)",
    quadrant_by_code=dict(zip(alt_local["kommune_code"], alt_local["lisa_quadrant"])),
    label_major_hubs=True,
    legend_ncol=3,
)
plt.subplots_adjust(hspace=0.22, wspace=0.08, bottom=0.07)
plt.show()

# Continuous Getis-Ord Gi* z-score + Binary Hot/Cold Spot side-by-side
gi_sig_codes = set(lisa_primary.loc[lisa_primary["gi_cluster_p05"].isin(["Hot spot", "Cold spot"]), "kommune_code"])
fig_gi, axes_gi = plt.subplots(1, 2, figsize=(16.5, 7.2))
plot_projected_continuous_map(
    geoms_all,
    dict(zip(lisa_primary["kommune_code"], lisa_primary["gi_z"])),
    ax=axes_gi[0],
    unsampled_codes=unsampled_set,
    outline_codes=gi_sig_codes,
    cmap="RdBu_r", vmin=-3.0, vcenter=0.0, vmax=3.5,
    colorbar_label="Getis-Ord Gi* z-score (bold outline = p < 0.05)",
    title=f"A. Continuous Getis-Ord Gi* z-score ({PRIMARY_CLF}, all 90 sampled muns)",
)
plot_projected_cluster_map_with_insets(
    geoms_all,
    dict(zip(lisa_primary["kommune_code"], lisa_primary["gi_cluster_p05"])),
    CLUSTER_COLORS,
    ax=axes_gi[1],
    title=f"B. Getis-Ord Gi* Hot/Cold Spots ({PRIMARY_CLF}, p < 0.05)",
    label_major_hubs=True,
)
plt.subplots_adjust(bottom=0.14, wspace=0.10)
plt.show()

if (OUT_DIR / "interactive_spatial_map.html").exists():
    print(f"Interactive multi-layer choropleth exported to: {OUT_DIR / 'interactive_spatial_map.html'}")

sig_munis = lisa_primary[
    (lisa_primary["firms_in_sample"] >= MIN_SAMPLED)
    & ((lisa_primary["lisa_p_sim"] < 0.05) | (lisa_primary["gi_p_sim"] < 0.05))
].copy()
sig_munis["exceeds_national_mean"] = sig_munis[f"share_raw_{PRIMARY_CLF}"] > (nat_share / 100.0)
display(sig_munis[[
    "kommune_name", "region_name", "location_tier", "firms_in_sample",
    f"ai_firms_{PRIMARY_CLF}", f"share_raw_{PRIMARY_CLF}", f"share_eb_{PRIMARY_CLF}",
    "exceeds_national_mean", "lisa_cluster_p05", "lisa_p_sim", "gi_cluster_p05", "gi_z", "gi_p_sim",
]].sort_values(["gi_p_sim", "lisa_p_sim"]).round(4))
"""),
        md("""
## 6. Sub-Question 3 — Controls (`v1` & Official DST 5-Tier Sensitivity), Regional Exclusions & Non-Capital Standouts

We test whether spatial clustering extends beyond Denmark's main metropolitan centres using:
1. **Quasi-binomial GLM residual Moran's I** under both **`v1` (`is_urban`)** and **official Statistics Denmark `Kommunegrupper` (`is_metro_dst`)**, plus `log enterprise density` and `ICT / KIS NACE sector shares`.
2. **Geographic exclusions** omitting the `5` largest cities vs. the entire **Capital Region** (`n = 61`).
3. **Bivariate LISA** (`AI share × surrounding log enterprise density`) and **non-Capital-Region standouts** (`>= 3` sampled firms above the `29.3%` national AI share).
"""),
        code("""
resid_primary = sq3_df[
    (sq3_df["test"] == "residual_moran") & (sq3_df["classifier"] == PRIMARY_CLF)
][["model", "covariates", "n", "i", "z_sim", "p_sim", "dispersion"]].copy()
print("6A. Quasi-Binomial GLM Residual Moran's I (v1 & Official DST Metro Sensitivity):")
display(resid_primary.round(4))

subset_tbl = sq3_df[
    (sq3_df["test"] == "subset_moran") & (sq3_df["classifier"] == PRIMARY_CLF)
][["subset", "n", "i", "expected_i", "z_sim", "p_sim"]].copy()
full_row = pd.DataFrame([{
    "subset": "full_analysis_set",
    "n": pg["n"], "i": pg["i"], "expected_i": pg["expected_i"],
    "z_sim": pg["z_sim"], "p_sim": pg["p_sim"],
}])
print("6B. Subset Moran's I (leaving out major cities vs. entire Capital Region):")
display(pd.concat([full_row, subset_tbl], ignore_index=True).round(4))

if dst_typ_df is not None:
    print("6C. Official Statistics Denmark 5-Tier Kommunegrupper Breakdown:")
    display(dst_typ_df.round(3))

model_labels = {
    "intercept_only": "GLM resid: intercept only",
    "urban_density": "GLM resid: + urban (v1) & density",
    "urban_density_sector": "GLM resid: + v1 & ICT/KIS sector mix",
    "dst_metro_density_sector": "GLM resid: + DST metro & ICT/KIS mix",
}
comp_rows = [("Full EB Rate (baseline)", pg["i"], pg["p_sim"])]
for r in resid_primary.itertuples():
    comp_rows.append((model_labels.get(r.model, r.model), r.i, r.p_sim))
for sub_key, sub_lbl in [
    ("excl_big5_cities", "Subset: excl. Big-5 cities (n=85)"),
    ("excl_capital_region", "Subset: excl. Capital Region (n=61)"),
]:
    sr = subset_tbl.loc[subset_tbl["subset"].eq(sub_key)].iloc[0]
    comp_rows.append((sub_lbl, sr["i"], sr["p_sim"]))

fig, axes = plt.subplots(1, 2, figsize=(16.0, 6.6), gridspec_kw={"width_ratios": [1.05, 1.25]})

labels_c = [r[0] for r in comp_rows]
vals_c = [r[1] for r in comp_rows]
ps_c = [r[2] for r in comp_rows]
cols_c = ["#B91C1C" if p < 0.05 else "#94A3B8" for p in ps_c]
bars = axes[0].barh(labels_c, vals_c, color=cols_c, edgecolor="#1E293B")
axes[0].axvline(0, color="#0F172A", lw=0.9)
for bar, v, p in zip(bars, vals_c, ps_c):
    offset = 0.008 if v >= 0 else -0.008
    ha = "left" if v >= 0 else "right"
    axes[0].text(v + offset, bar.get_y() + bar.get_height() / 2, f"I={v:.3f} (p={p:.3f})", va="center", ha=ha, fontsize=8.3)
axes[0].invert_yaxis()
axes[0].set_xlim(min(vals_c) - 0.14, max(vals_c) + 0.16)
axes[0].set_xlabel("Moran's I (red = p < 0.05, grey = spatial randomness)")
axes[0].set_title("A. Clustering Under Controls & Regional Exclusions", fontweight="bold")
axes[0].grid(axis="x", linestyle="--", alpha=0.4)
axes[0].spines["top"].set_visible(False)
axes[0].spines["right"].set_visible(False)

plot_projected_cluster_map_with_insets(
    geoms_all,
    dict(zip(bv_df["kommune_code"], bv_df["bv_cluster_p05"])),
    CLUSTER_COLORS,
    ax=axes[1],
    title="B. Bivariate LISA: AI Share × Surrounding Enterprise Density",
)

plt.subplots_adjust(bottom=0.14, wspace=0.18)
plt.show()

print(f"6D. Non-Capital-Region peripheral/provincial standouts (>={MIN_SAMPLED} sampled firms) above national AI share ({nat_share:.1f}%):")
display(periph_df.round(4))

mw_path = OUT_DIR / "mann_whitney_tests.csv"
if mw_path.exists():
    print("6E. Mann-Whitney U Tests (Urban vs. Peripheral Municipality Distributions):")
    display(pd.read_csv(mw_path).round(4))

sec_path = OUT_DIR / "sector_restricted_robustness.csv"
if sec_path.exists():
    print("6F. ICT & Knowledge-Intensive Services (KIS) Sector-Restricted Robustness:")
    display(pd.read_csv(sec_path).round(3))

cont_g_path = OUT_DIR / "bge_continuous_global.csv"
if cont_g_path.exists():
    print("6G. Continuous BGE-M3 Firm Probability Global Moran's I:")
    display(pd.read_csv(cont_g_path)[["metric", "weights", "n", "i", "z_sim", "p_sim"]].round(5))
"""),
        md("""
## 7. Sensitivity Matrix (`64` Global Tests) & Hot-Spot Stability Map (`16` Local Specs)
"""),
        code("""
display(sens_df)

piv_i = global_df.pivot_table(index=["metric", "classifier"], columns="weights", values="i")[
    ["queen", "islands", "idw40", "knn6", "dist40"]
]
piv_p = global_df.pivot_table(index=["metric", "classifier"], columns="weights", values="p_sim")[
    ["queen", "islands", "idw40", "knn6", "dist40"]
]

fig, axes = plt.subplots(1, 2, figsize=(16.5, 6.8), gridspec_kw={"width_ratios": [1.1, 1.2]})

mat = piv_i.to_numpy(float)
im = axes[0].imshow(np.nan_to_num(mat, nan=0.0), cmap="RdBu_r", vmin=-0.25, vmax=0.45, aspect="auto")
axes[0].set_xticks(range(piv_i.shape[1]))
axes[0].set_xticklabels(piv_i.columns, fontweight="bold")
axes[0].set_yticks(range(piv_i.shape[0]))
axes[0].set_yticklabels([f"{m} | {c}" for m, c in piv_i.index], fontsize=8.5)
for r_idx in range(piv_i.shape[0]):
    for c_idx in range(piv_i.shape[1]):
        val = mat[r_idx, c_idx]
        if np.isnan(val):
            txt = "degen."
        else:
            pv = piv_p.to_numpy(float)[r_idx, c_idx]
            stars = "**" if pv < 0.01 else ("*" if pv < 0.05 else "")
            txt = f"{val:.2f}{stars}"
        axes[0].text(
            c_idx, r_idx, txt, ha="center", va="center", fontsize=8,
            color="white" if (not np.isnan(val) and abs(val) > 0.24) else "#0F172A",
        )
plt.colorbar(im, ax=axes[0], shrink=0.72, label="Global Moran's I (* p<0.05, ** p<0.01)")
axes[0].set_title("A. Global Moran's I Sensitivity Heatmap (64 Tests)", fontweight="bold")

stab_df = stability_df.copy()
stab_df["max_hot_freq"] = stab_df[["hh_p05", "hot_p05"]].max(axis=1)
freq_map = dict(zip(stab_df["kommune_code"], stab_df["max_hot_freq"]))
plot_projected_continuous_map(
    geoms_all,
    freq_map,
    ax=axes[1],
    unsampled_codes=unsampled_set,
    cmap="OrRd",
    vmin=0.0,
    vmax=1.0,
    colorbar_label="Hot-spot frequency across 16 specs",
    title=f"B. Hot-Spot Stability Map (bold >= {int(STABILITY_THRESHOLD * 100)}% of specs)",
)
# Outline robust hot spots on both mainland and Greater Copenhagen inset
robust_codes = set(stab_df.loc[stab_df["robust_hot_spot"] == 1, "kommune_code"])
robust_g = geoms_all[geoms_all["kommune_code"].isin(robust_codes)]
if len(robust_g):
    robust_g.boundary.plot(ax=axes[1], color="#0F172A", linewidth=1.3, zorder=6)
    for child_ax in axes[1].child_axes:
        if child_ax.get_title() == "Greater Copenhagen":
            robust_g.boundary.plot(ax=child_ax, color="#0F172A", linewidth=1.5, zorder=6)

plt.tight_layout()
plt.show()

display(stability_df.head(12))
"""),
        md("""
## 8. Synthesis & Direct Answer to Sub-Question 3

1. **Metro-scale clustering survives seed-coverage correction:** Testing AI firms against *sampled* firms (`share_ebi`) yields significant positive spatial autocorrelation (`I = 0.229`, `z = 3.24`, `p = 0.0025`, `BB` join counts `p = 0.00004`), whereas raw `GF12` LQs (`I = 0.356`) are inflated by CVR seed sampling intensity (`r = 0.914`).
2. **Clustering scale is strictly metropolitan (`< 30 km`):** The distance correlogram exceeds the `95%` permutation null band only in the **`0–15 km` inner metro ring**, falling back inside spatial randomness from `30 km` to `180 km`.
3. **Greater Copenhagen is the sole multi-municipality AI cluster:** All **`8 / 8` robust hot spots** (`>= 75%` stability across `16` classifier × weights specs: `Gentofte`, `Frederiksberg`, `Tårnby`, `Hvidovre`, `Herlev`, `Gladsaxe`, `Albertslund`, `Copenhagen`) sit inside Greater Copenhagen (`0` outside the Capital Region).
4. **Urban agglomeration & industry structure fully explain spatial autocorrelation:**
   - Controlling for urban/metro status, log enterprise density, and ICT/KIS sector shares collapses residual Moran's I from `0.220` (`p = 0.0029`) to statistical noise under **both** baseline `v1` (`I = 0.048, p = 0.216`) and **official Statistics Denmark `Kommunegrupper`** (`I = 0.053, p = 0.199`).
   - Across Statistics Denmark's 5-tier municipality typology, AI propensity steps monotonically down from `Hovedstadskommuner` (`38.8%`, `LQ = 2.07`) and `Storbykommuner` (`30.0%`, `LQ = 1.72`) to `Provinsbykommuner` (`20.7%`, `LQ = 0.49`), `Oplandskommuner` (`13.5%`, `LQ = 0.28`), and `Landkommuner` (`2.7%`, `LQ = 0.03`).
   - Excluding the **Capital Region** (`n = 61`) eliminates inter-municipal clustering completely (`I = -0.065, p = 0.323`): outside Greater Copenhagen, AI-marketing activity appears in major regional cities (`Aarhus`, `Odense`, `Aalborg`) and standalone provincial/commuter pockets (`Vejle` `42.1%`, `Skanderborg` `36.8%`, `Roskilde` `30.8%`), **not** as contiguous multi-municipality spatial spillovers.
"""),
        code("""
print(json.dumps({
    "primary_specification": report["primary_specification"],
    "analysis_set": {
        "n_total": report["analysis_set"]["n_municipalities_total"],
        "n_analysed": report["analysis_set"]["n_analysed"],
        "min_sampled_for_local_label": report["analysis_set"]["min_sampled_for_local_label"],
        "national_ai_share_primary": report["analysis_set"]["national_ai_share_primary"],
    },
    "sq3_residual_moran_primary": report["sq3_residual_moran_primary"],
    "sq3_subset_moran_primary": report["sq3_subset_moran_primary"],
    "robust_hot_spots": report["robust_hot_spots"],
    "robust_hot_spots_outside_capital": report["robust_hot_spots_outside_capital"],
}, indent=2, ensure_ascii=False))
"""),
    ])


def main() -> None:
    out_dir = Path("notebooks")
    out_dir.mkdir(parents=True, exist_ok=True)
    specs = [
        ("run2_corpus_nlp_audit.ipynb", build_corpus_nlp_nb),
        ("run2_representation_comparison.ipynb", build_representation_comparison_nb),
        ("run2_modeling_and_llm_eval.ipynb", build_modeling_eval_nb),
        ("run2_llm_verification_audit.ipynb", build_verification_audit_nb),
        ("run2_spatial_lq_statbank.ipynb", build_spatial_lq_nb),
        ("run2_spatial_autocorrelation.ipynb", build_spatial_autocorrelation_nb),
    ]
    for fname, builder in specs:
        path = out_dir / fname
        nb = builder()
        nbf.write(nb, path)
        print(f"Wrote {path} ({len(nb.cells)} cells)")


if __name__ == "__main__":
    main()
