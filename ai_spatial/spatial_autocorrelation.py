"""Run 2 spatial autocorrelation: Global Moran's I, LISA, Getis-Ord Gi* and SQ3 tests.

Design (see the revision plan in the project docs):

* **Analysis unit / missing data** – only municipalities with at least one
  sampled firm enter the analysis. Municipalities without sampled firms are
  *missing*, never zero; weights are rebuilt on the analysis subset.
* **Primary metric** – AI share of *sampled* firms (AI firms / sampled firms),
  tested with the Assunção–Reis Empirical-Bayes Moran's I for rates
  (``esda.Moran_Rate`` / ``esda.Moran_Local_Rate``). This removes the CVR seed
  coverage bias that dominates an LQ against all DST enterprises
  (``corr(coverage, AI density) ≈ 0.9``).
* **Other metrics** – EB-smoothed share, raw share, EB density per 10,000 DST
  enterprises (``density_ebi``) and seed coverage (diagnostic only). The old
  LQ and "AI firms per 10,000 enterprises" specifications are linear
  transforms of each other and are no longer both reported.
* **Local statistics** – ``esda.Moran_Local_Rate`` (correct conditional
  randomisation) and Getis-Ord Gi* (focal unit included), each at three
  significance levels (p < 0.05, BH q <= 0.10, BH q <= 0.05). Municipalities
  with fewer than ``MIN_SAMPLED`` sampled firms are labelled
  "Insufficient data".
* **Sub-question 3** – Moran's I on Pearson residuals of a quasi-binomial GLM
  (urban tier, log enterprise density, sector mix), Moran's I with the Capital
  Region / the five largest cities removed, bivariate LISA (AI share × urban
  density) and a distance correlogram.
* **Sensitivity** – 4 metrics × 4 classifiers × 4 weight sets for the global
  statistic, plus cluster-stability counts across 16 local specifications.
"""
from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path
from typing import Any

import esda
import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
from libpysal import weights as lw
from matplotlib.patches import Patch
from scipy.stats import mannwhitneyu

from ai_spatial.figures import (
    export_interactive_spatial_map,
    plot_moran_diagnostic_panel,
    plot_projected_cluster_map_with_insets,
    plot_projected_continuous_map,
)
from ai_spatial.spatial_weights import (
    DEFAULT_ISLAND_LINKS,
    WEIGHT_SETS,
    build_weight_sets,
    distance_ring_weights,
    load_municipality_geometries,
)
from pipeline.common import atomic_write_json, load_spatial_classification

DEFAULT_DST_TYPOLOGY = Path("configs/spatial_classification_dst_v1.yaml")

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

DEFAULT_MUNICIPALITIES = Path(
    "data/processed/spatial_run2_v1/run2_statbank_lq_municipalities.csv"
)
DEFAULT_COMPANY_MAP = Path(
    "data/processed/spatial_run2_v1/run2_company_municipality_map.csv"
)
DEFAULT_GEOJSON = Path("data/external/github_post_kom.json")
DEFAULT_OUTPUT_DIR = Path("data/processed/spatial_run2_v1/autocorrelation")

PRIMARY_CLASSIFIER = "bge_ge1"
PRIMARY_WEIGHTS = "islands"
CLASSIFIERS = ("bge_ge1", "gemini_ge1", "gemini_ge2", "gemma4_ge1", "llm_intersection_ge1")
METRICS = {
    "share_ebi": "AI share of sampled firms — EB Moran (Assunção–Reis)",
    "share_eb": "AI share of sampled firms — EB-smoothed values",
    "share_raw": "AI share of sampled firms — raw",
    "density_ebi": "AI firms per DST enterprise — EB Moran",
}
MIN_SAMPLED = 3
STABILITY_THRESHOLD = 0.75
CAPITAL_REGION_CODES = {
    "101", "147", "151", "153", "155", "157", "159", "161", "163", "165",
    "167", "169", "173", "175", "183", "185", "187", "190", "201", "210",
    "217", "219", "223", "230", "240", "250", "260", "270", "400", "411",
}
BIG_CITY_CODES = {"101", "147", "751", "461", "851"}  # Cph, Frb, Aarhus, Odense, Aalborg
ICT_NACE2 = {"58", "59", "60", "61", "62", "63"}
KIS_NACE2 = {"69", "70", "71", "72", "73", "74", "75"}
QUADRANTS = {1: "High-High", 2: "Low-High", 3: "Low-Low", 4: "High-Low"}
CLUSTER_COLORS = {
    "High-High": "#B91C1C",
    "Low-Low": "#1D4ED8",
    "High-Low": "#F59E0B",
    "Low-High": "#7C3AED",
    "Hot spot": "#B91C1C",
    "Cold spot": "#1D4ED8",
    "Not significant": "#E2E8F0",
    "Insufficient data": "#FFFFFF",
    "No sampled firms": "#94A3B8",
}
SIGNIFICANCE_LEVELS = (("p05", "p_sim", 0.05), ("q10", "q_fdr", 0.10), ("q05", "q_fdr", 0.05))


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def benjamini_hochberg(p_values: np.ndarray) -> np.ndarray:
    p = np.asarray(p_values, dtype=float)
    order = np.argsort(p)
    ranked = p[order] * len(p) / np.arange(1, len(p) + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    out = np.empty_like(ranked)
    out[order] = np.minimum(ranked, 1.0)
    return out


def _subset_weights(
    geoms: gpd.GeoDataFrame, codes: list[str], island_links: Path
) -> tuple[dict[str, lw.W], dict[str, Any]]:
    subset = geoms.set_index("kommune_code").loc[codes].reset_index()
    return build_weight_sets(subset, island_links_path=island_links)


def _global_row(stat: Any, **meta: Any) -> dict[str, Any]:
    return {
        **meta,
        "n": int(len(stat.z)) if hasattr(stat, "z") else None,
        "i": round(float(stat.I), 6),
        "expected_i": round(float(stat.EI), 6),
        "z_sim": round(float(stat.z_sim), 4),
        "p_sim": float(stat.p_sim),
        "p_norm": float(stat.p_norm),
        "permutations": int(stat.permutations),
        "note": "",
    }


def _seeded(seed: int) -> None:
    np.random.seed(seed)


def empirical_bayes(e: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, float, bool]:
    """Global (Marshall) EB rates with the prior variance clipped at 0.

    ``esda.smoothing.Empirical_Bayes`` does not clip a negative method-of-moments
    prior variance, which yields negative shrinkage weights (values flipped
    around the mean). Here a non-positive prior variance means there is no
    extra-binomial variation: every unit is shrunk fully to the global mean and
    the result is flagged as degenerate.
    """
    e = np.asarray(e, dtype=float)
    b = np.asarray(b, dtype=float)
    mean = e.sum() / b.sum()
    rate = e / b
    prior_var = float((b * (rate - mean) ** 2).sum() / b.sum() - mean / b.mean())
    if prior_var <= 0:
        return np.full_like(rate, mean), prior_var, True
    weight = prior_var / (prior_var + mean / b)
    return weight * rate + (1 - weight) * mean, prior_var, False


# --------------------------------------------------------------------------- #
# Data assembly
# --------------------------------------------------------------------------- #
def load_municipality_table(
    municipality_csv: Path,
    company_map_csv: Path | None = None,
    classifiers: tuple[str, ...] = CLASSIFIERS,
    dst_classification_yaml: Path | None = DEFAULT_DST_TYPOLOGY,
) -> pd.DataFrame:
    """Municipality table with counts, sector mix and *missing* (NaN) values where unsampled."""
    df = pd.read_csv(municipality_csv, dtype={"kommune_code": str}, encoding="utf-8-sig")
    df["kommune_code"] = df["kommune_code"].str.zfill(3)
    df["firms_in_sample"] = pd.to_numeric(df["firms_in_sample"], errors="coerce").fillna(0).astype(int)
    df["total_enterprises_dst_2024"] = pd.to_numeric(df["total_enterprises_dst_2024"], errors="coerce")
    sampled = df["firms_in_sample"] > 0
    available = []
    for clf in classifiers:
        col = f"ai_firms_{clf}"
        if col not in df.columns:
            continue
        counts = pd.to_numeric(df[col], errors="coerce")
        # An empty count in a sampled municipality means 0 AI firms found;
        # in an unsampled municipality it is unknown -> NaN.
        df[col] = np.where(sampled, counts.fillna(0), np.nan)
        available.append(clf)
    if not available:
        raise ValueError("No ai_firms_<classifier> columns found in municipality table.")
    df.attrs["classifiers"] = tuple(available)
    if "region_name" not in df.columns:
        df["region_name"] = np.where(
            df["kommune_code"].isin(CAPITAL_REGION_CODES), "Capital Region", "Other"
        )
    df["is_capital_region"] = df["kommune_code"].isin(CAPITAL_REGION_CODES).astype(int)
    df["is_big_city"] = df["kommune_code"].isin(BIG_CITY_CODES).astype(int)
    df["is_urban"] = df.get("location_tier", pd.Series("", index=df.index)).eq("urban").astype(int)

    if dst_classification_yaml is not None and Path(dst_classification_yaml).exists():
        dst_cls = load_spatial_classification(dst_classification_yaml)
        gmap = dst_cls["group_by_kommune"]
        glabels = dst_cls["group_labels"]
        tmap = dst_cls["tier_by_kommune"]
        df["dst_group_key"] = df["kommune_code"].map(gmap).fillna("unknown")
        df["dst_kommune_group"] = df["dst_group_key"].map(lambda k: glabels.get(k, k))
        df["is_metro_dst"] = df["kommune_code"].map(tmap).eq("urban").astype(int)
        df.attrs["dst_cls"] = dst_cls
    else:
        df["dst_group_key"] = "unknown"
        df["dst_kommune_group"] = "unknown"
        df["is_metro_dst"] = df["is_urban"]

    df["ict_share"] = np.nan
    df["kis_share"] = np.nan
    df["bge_prob_mean"] = np.nan
    df["bge_prob_sum"] = np.nan
    if company_map_csv is not None and Path(company_map_csv).exists():
        firms = pd.read_csv(company_map_csv, dtype={"kommune_code": str}, encoding="utf-8-sig")
        firms["kommune_code"] = firms["kommune_code"].astype(str).str.zfill(3)
        if "region_name" in firms.columns and (
            "region_name" not in df.columns or set(df["region_name"].dropna().unique()) <= {"Capital Region", "Other"}
        ):
            reg_map = (
                firms[firms["region_name"].notna() & (firms["region_name"] != "Unknown")]
                .drop_duplicates("kommune_code")
                .set_index("kommune_code")["region_name"]
            )
            fallback_region = pd.Series(
                np.where(df["kommune_code"].isin(CAPITAL_REGION_CODES), "Capital Region", "Other"),
                index=df.index,
            )
            df["region_name"] = df["kommune_code"].map(reg_map).fillna(fallback_region)
        nace2 = firms["hovedbranche"].astype(str).str.extract(r"^(\d{2})")[0]
        firms["is_ict"] = nace2.isin(ICT_NACE2).astype(int)
        firms["is_kis"] = nace2.isin(KIS_NACE2).astype(int)
        mix = firms.groupby("kommune_code")[["is_ict", "is_kis"]].mean()
        df["ict_share"] = df["kommune_code"].map(mix["is_ict"])
        df["kis_share"] = df["kommune_code"].map(mix["is_kis"])
        if "bge_max_p" in firms.columns:
            firms["bge_max_p"] = pd.to_numeric(firms["bge_max_p"], errors="coerce")
            prob_agg = firms.groupby("kommune_code")["bge_max_p"].agg(["mean", "sum"])
            df["bge_prob_mean"] = np.where(sampled, df["kommune_code"].map(prob_agg["mean"]), np.nan)
            df["bge_prob_sum"] = np.where(sampled, df["kommune_code"].map(prob_agg["sum"]), np.nan)
    return df.sort_values("kommune_code").reset_index(drop=True)


def resolve_run_inputs(
    run_dir: Path, root: Path, output_dir: Path
) -> tuple[Path, Path | None]:
    """Assemble combined municipality + firm inputs from a pipeline ``RUN_DIR`` or historical Run 2."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    bge_lq = Path(run_dir) / "spatial_bge/bge_statbank_lq_municipalities.csv"
    if bge_lq.exists():
        merged = pd.read_csv(bge_lq, dtype={"kommune_code": str}, encoding="utf-8-sig")
        merged["kommune_code"] = merged["kommune_code"].str.zfill(3)
        verifiers_root = Path(run_dir) / "verifiers"
        if verifiers_root.exists():
            for verified_csv in sorted(
                verifiers_root.glob("*/spatial_verified/verified_statbank_lq_municipalities.csv")
            ):
                verifier_id = verified_csv.parents[1].name
                prefix = (
                    "gemini" if "gemini" in verifier_id
                    else "gemma4" if "gemma" in verifier_id
                    else verifier_id
                )
                src = pd.read_csv(verified_csv, dtype={"kommune_code": str}, encoding="utf-8-sig")
                src["kommune_code"] = src["kommune_code"].str.zfill(3)
                src = src.rename(columns={
                    "ai_firms_verified_ge1": f"ai_firms_{prefix}_ge1",
                    "lq_verified_ge1": f"lq_{prefix}_ge1",
                    "ai_firms_verified_ge2": f"ai_firms_{prefix}_ge2",
                    "lq_verified_ge2": f"lq_{prefix}_ge2",
                })
                keep_cols = [
                    c for c in (
                        "kommune_code",
                        f"ai_firms_{prefix}_ge1",
                        f"lq_{prefix}_ge1",
                        f"ai_firms_{prefix}_ge2",
                        f"lq_{prefix}_ge2",
                    )
                    if c in src.columns
                ]
                merged = merged.merge(src[keep_cols], on="kommune_code", how="left")
            # Build Gemini ∩ Gemma 4 firm-level intersection when both verifiers exist
            gem_firms_csv = verifiers_root / "gemini_historical/verified_firms.csv"
            g4_firms_csv = verifiers_root / "gemma4_historical/verified_firms.csv"
            if gem_firms_csv.exists() and g4_firms_csv.exists():
                gf = pd.read_csv(gem_firms_csv, dtype={"company_id": str, "kommune_code": str}, encoding="utf-8-sig")
                o4 = pd.read_csv(g4_firms_csv, dtype={"company_id": str, "kommune_code": str}, encoding="utf-8-sig")
                joined = gf[["company_id", "kommune_code", "llm_verified_ai_ge1"]].merge(
                    o4[["company_id", "llm_verified_ai_ge1"]],
                    on="company_id",
                    suffixes=("_gem", "_g4"),
                )
                joined["kommune_code"] = joined["kommune_code"].str.zfill(3)
                joined["inter_ge1"] = (
                    (pd.to_numeric(joined["llm_verified_ai_ge1_gem"], errors="coerce").fillna(0) >= 1)
                    & (pd.to_numeric(joined["llm_verified_ai_ge1_g4"], errors="coerce").fillna(0) >= 1)
                ).astype(int)
                inter_by_kom = joined[joined["kommune_code"] != "999"].groupby("kommune_code")["inter_ge1"].sum()
                merged["ai_firms_llm_intersection_ge1"] = merged["kommune_code"].map(inter_by_kom).fillna(0).astype(int)
                tot_inter = int(merged["ai_firms_llm_intersection_ge1"].sum())
                tot_dst = float(merged["total_enterprises_dst_2024"].sum())
                if tot_inter > 0 and tot_dst > 0:
                    merged["lq_llm_intersection_ge1"] = (
                        (merged["ai_firms_llm_intersection_ge1"] / tot_inter)
                        / (merged["total_enterprises_dst_2024"] / tot_dst)
                    ).round(4)
        combined_path = output_dir / "run_municipalities_combined.csv"
        merged.to_csv(combined_path, index=False, encoding="utf-8-sig")
        firms_csv = Path(run_dir) / "predictions/bge_firms.csv"
        if not firms_csv.exists():
            fallback_firms = Path(root) / DEFAULT_COMPANY_MAP
            firms_csv = fallback_firms if fallback_firms.exists() else None
        return combined_path, firms_csv

    mun_csv = Path(root) / DEFAULT_MUNICIPALITIES
    firms_csv = Path(root) / DEFAULT_COMPANY_MAP
    return mun_csv, (firms_csv if firms_csv.exists() else None)


def add_metrics(df: pd.DataFrame, classifiers: tuple[str, ...]) -> pd.DataFrame:
    df = df.copy()
    sampled = df["firms_in_sample"] > 0
    df["coverage_per_10k"] = df["firms_in_sample"] / df["total_enterprises_dst_2024"] * 10_000
    df["log_enterprise_density"] = np.log(df["total_enterprises_dst_2024"] / df["area_km2"])
    sub = df[sampled]
    eb_info: dict[str, dict[str, Any]] = {}
    for clf in classifiers:
        ai = sub[f"ai_firms_{clf}"].to_numpy(float)
        n = sub["firms_in_sample"].to_numpy(float)
        ent = sub["total_enterprises_dst_2024"].to_numpy(float)
        share_eb, share_prior, share_degenerate = empirical_bayes(ai, n)
        density_eb, density_prior, density_degenerate = empirical_bayes(ai, ent)
        for column in ("share_raw", "share_eb", "share_smooth", "density_eb"):
            df[f"{column}_{clf}"] = np.nan
        df.loc[sampled, f"share_raw_{clf}"] = ai / n
        df.loc[sampled, f"share_eb_{clf}"] = share_eb
        # Input for Gi*, bivariate LISA and correlogram: EB share, or the raw share
        # when EB is degenerate (no extra-binomial variation to smooth).
        df.loc[sampled, f"share_smooth_{clf}"] = ai / n if share_degenerate else share_eb
        df.loc[sampled, f"density_eb_{clf}"] = density_eb * 10_000
        eb_info[clf] = {
            "share_prior_variance": round(share_prior, 6),
            "share_eb_degenerate": share_degenerate,
            "share_binomial_variance": round(float(ai.sum() / n.sum() / n.mean()), 6),
            "density_prior_variance": density_prior,
            "density_eb_degenerate": density_degenerate,
        }
    df.attrs["eb_info"] = eb_info
    return df


# --------------------------------------------------------------------------- #
# Global statistics
# --------------------------------------------------------------------------- #
def global_statistic(
    sub: pd.DataFrame, metric: str, clf: str, w: lw.W, permutations: int, seed: int
) -> Any:
    _seeded(seed)
    ai = sub[f"ai_firms_{clf}"].to_numpy(float)
    if metric == "share_ebi":
        return esda.Moran_Rate(ai, sub["firms_in_sample"].to_numpy(float), w, permutations=permutations)
    if metric == "density_ebi":
        return esda.Moran_Rate(
            ai, sub["total_enterprises_dst_2024"].to_numpy(float), w, permutations=permutations
        )
    column = {"share_eb": f"share_eb_{clf}", "share_raw": f"share_raw_{clf}"}[metric]
    values = sub[column].to_numpy(float)
    if np.allclose(values, values[0]):
        return None  # degenerate EB: constant values, Moran's I undefined
    return esda.Moran(values, w, permutations=permutations)


# --------------------------------------------------------------------------- #
# Local statistics
# --------------------------------------------------------------------------- #
def local_statistics(
    sub: pd.DataFrame, clf: str, w: lw.W, permutations: int, seed: int
) -> pd.DataFrame:
    """EB-rate LISA + Gi* for one classifier / weights on the analysis subset."""
    ai = sub[f"ai_firms_{clf}"].to_numpy(float)
    n = sub["firms_in_sample"].to_numpy(float)
    lisa = esda.Moran_Local_Rate(
        ai, n, w, adjusted=True, permutations=permutations, seed=seed, n_jobs=1,
        keep_simulations=False, alternative="directed",
    )
    wb = lw.W(w.neighbors, id_order=w.id_order, silence_warnings=True)
    wb.transform = "b"
    gi = esda.G_Local(
        sub[f"share_smooth_{clf}"].to_numpy(float), wb, transform="R",
        permutations=permutations, star=True, seed=seed + 1, n_jobs=1,
        keep_simulations=False, alternative="directed",
    )
    out = pd.DataFrame(
        {
            "kommune_code": sub["kommune_code"].to_numpy(),
            "lisa_i": lisa.Is,
            "lisa_quadrant": [QUADRANTS[int(q)] for q in lisa.q],
            "lisa_p_sim": lisa.p_sim,
            "gi_z": gi.Zs,
            "gi_p_sim": gi.p_sim,
        }
    )
    out["lisa_q_fdr"] = benjamini_hochberg(out["lisa_p_sim"].to_numpy())
    out["gi_q_fdr"] = benjamini_hochberg(out["gi_p_sim"].to_numpy())
    support = sub["firms_in_sample"].to_numpy() >= MIN_SAMPLED
    for level, kind, alpha in SIGNIFICANCE_LEVELS:
        lisa_sig = (out["lisa_p_sim"] if kind == "p_sim" else out["lisa_q_fdr"]) < (alpha + 1e-12)
        gi_sig = (out["gi_p_sim"] if kind == "p_sim" else out["gi_q_fdr"]) < (alpha + 1e-12)
        out[f"lisa_cluster_{level}"] = np.where(
            ~support, "Insufficient data",
            np.where(lisa_sig, out["lisa_quadrant"], "Not significant"),
        )
        out[f"gi_cluster_{level}"] = np.where(
            ~support, "Insufficient data",
            np.where(gi_sig, np.where(out["gi_z"] > 0, "Hot spot", "Cold spot"), "Not significant"),
        )
    return out


# --------------------------------------------------------------------------- #
# Sub-question 3 tests
# --------------------------------------------------------------------------- #
def residual_moran(
    sub: pd.DataFrame, clf: str, w: lw.W, permutations: int, seed: int
) -> tuple[list[dict[str, Any]], str]:
    """Moran's I on Pearson residuals of quasi-binomial GLMs with increasing controls."""
    ai = sub[f"ai_firms_{clf}"].to_numpy(float)
    n = sub["firms_in_sample"].to_numpy(float)
    endog = np.column_stack([ai, n - ai])
    specs: dict[str, list[str]] = {
        "intercept_only": [],
        "urban_density": ["is_urban", "log_enterprise_density"],
        "urban_density_sector": ["is_urban", "log_enterprise_density", "ict_share", "kis_share"],
    }
    if "is_metro_dst" in sub.columns and not sub["is_metro_dst"].equals(sub["is_urban"]):
        specs["dst_metro_density_sector"] = [
            "is_metro_dst", "log_enterprise_density", "ict_share", "kis_share",
        ]
    rows: list[dict[str, Any]] = []
    summaries: list[str] = []
    for name, covariates in specs.items():
        covariates = [c for c in covariates if sub[c].notna().all()]
        exog = sm.add_constant(sub[covariates].to_numpy(float), has_constant="add") if covariates else np.ones((len(sub), 1))
        model = sm.GLM(endog, exog, family=sm.families.Binomial()).fit(scale="X2")
        resid = np.asarray(model.resid_pearson, dtype=float)
        _seeded(seed)
        moran = esda.Moran(resid, w, permutations=permutations)
        params = dict(zip(["const", *covariates], np.round(model.params, 4)))
        pvalues = dict(zip(["const", *covariates], np.round(model.pvalues, 4)))
        rows.append(
            _global_row(
                moran, test="residual_moran", model=name, classifier=clf,
                covariates="+".join(covariates) or "none",
                dispersion=round(float(model.scale), 3),
                coefficients=json.dumps(params), coef_pvalues=json.dumps(pvalues),
            )
        )
        summaries.append(f"=== {clf} / {name} ===\n{model.summary().as_text()}\n")
    return rows, "\n".join(summaries)


def subset_moran(
    sub: pd.DataFrame,
    geoms: gpd.GeoDataFrame,
    clf: str,
    *,
    exclude: set[str],
    label: str,
    island_links: Path,
    permutations: int,
    seed: int,
) -> tuple[dict[str, Any], pd.DataFrame, gpd.GeoDataFrame]:
    keep = sub[~sub["kommune_code"].isin(exclude)].reset_index(drop=True)
    weights, _ = _subset_weights(geoms, keep["kommune_code"].tolist(), island_links)
    w = weights[PRIMARY_WEIGHTS]
    _seeded(seed)
    moran = esda.Moran_Rate(
        keep[f"ai_firms_{clf}"].to_numpy(float), keep["firms_in_sample"].to_numpy(float),
        w, permutations=permutations,
    )
    local = local_statistics(keep, clf, w, permutations, seed + 7)
    local["subset"] = label
    return _global_row(moran, test="subset_moran", subset=label, classifier=clf), local, keep


def bivariate_lisa(
    sub: pd.DataFrame, clf: str, w: lw.W, permutations: int, seed: int
) -> pd.DataFrame:
    """Bivariate LISA: EB AI share (focal) vs. spatial lag of log enterprise density."""
    x = sub[f"share_smooth_{clf}"].to_numpy(float)
    y = sub["log_enterprise_density"].to_numpy(float)
    bv = esda.Moran_Local_BV(
        x, y, w, permutations=permutations, seed=seed, n_jobs=1,
        keep_simulations=False, alternative="directed",
    )
    out = pd.DataFrame(
        {
            "kommune_code": sub["kommune_code"].to_numpy(),
            "kommune_name": sub["kommune_name"].to_numpy(),
            "location_tier": sub["location_tier"].to_numpy(),
            "share_smooth": x,
            "log_enterprise_density": y,
            "bv_i": bv.Is,
            "bv_quadrant": [QUADRANTS[int(q)] for q in bv.q],
            "bv_p_sim": bv.p_sim,
        }
    )
    out["bv_q_fdr"] = benjamini_hochberg(out["bv_p_sim"].to_numpy())
    support = sub["firms_in_sample"].to_numpy() >= MIN_SAMPLED
    out["bv_cluster_p05"] = np.where(
        ~support, "Insufficient data",
        np.where(out["bv_p_sim"] < 0.05, out["bv_quadrant"], "Not significant"),
    )
    return out


def correlogram(
    sub: pd.DataFrame, geoms: gpd.GeoDataFrame, clf: str, permutations: int, seed: int,
    bands_km: tuple[float, ...] = (0, 15, 30, 45, 60, 90, 120, 180),
) -> pd.DataFrame:
    keep = geoms.set_index("kommune_code").loc[sub["kommune_code"]].reset_index()
    values = sub[f"share_smooth_{clf}"].to_numpy(float)
    rows = []
    for lower, upper in zip(bands_km[:-1], bands_km[1:]):
        w = distance_ring_weights(keep, lower, upper)
        _seeded(seed)
        moran = esda.Moran(values, w, permutations=permutations)
        sim_arr = np.asarray(moran.sim, dtype=float)
        n_pairs = int(sum(w.cardinalities.values()) // 2)
        rows.append(
            {
                "classifier": clf,
                "band_lower_km": lower,
                "band_upper_km": upper,
                "mean_neighbors": round(float(w.mean_neighbors), 2),
                "n_pairs": n_pairs,
                "n_islands": len(w.islands),
                "i": round(float(moran.I), 6),
                "expected_i": round(float(moran.EI), 6),
                "null_ci95_low": round(float(np.percentile(sim_arr, 2.5)), 6) if len(sim_arr) else np.nan,
                "null_ci95_high": round(float(np.percentile(sim_arr, 97.5)), 6) if len(sim_arr) else np.nan,
                "p_sim": float(moran.p_sim),
            }
        )
    return pd.DataFrame(rows)


def join_counts(sub: pd.DataFrame, clf: str, w: lw.W, permutations: int, seed: int) -> dict[str, Any]:
    """Observed join counts via ``esda.Join_Counts`` + vectorised permutation test."""
    y = (sub[f"ai_firms_{clf}"].to_numpy(float) > 0).astype(float)
    wb = lw.W(w.neighbors, id_order=w.id_order, silence_warnings=True)
    wb.transform = "b"
    jc = esda.Join_Counts(y, wb, permutations=0)
    adj = wb.sparse.tocsr()
    rng = np.random.default_rng(seed)
    sim_bb_parts: list[np.ndarray] = []
    sim_bw_parts: list[np.ndarray] = []
    chunk = 10_000
    for start in range(0, permutations, chunk):
        m = min(chunk, permutations - start)
        idx = np.argsort(rng.random((m, len(y))), axis=1)
        perm = y[idx]
        bb = 0.5 * np.sum(perm * (perm @ adj), axis=1)
        not_perm = 1.0 - perm
        ww = 0.5 * np.sum(not_perm * (not_perm @ adj), axis=1)
        sim_bb_parts.append(bb)
        sim_bw_parts.append(float(jc.J) - bb - ww)
    sim_bb = np.concatenate(sim_bb_parts)
    sim_bw = np.concatenate(sim_bw_parts)
    p_sim_bb = float((np.sum(sim_bb >= float(jc.bb)) + 1.0) / (permutations + 1.0))
    p_sim_bw = float((np.sum(sim_bw >= float(jc.bw)) + 1.0) / (permutations + 1.0))
    return {
        "classifier": clf,
        "n": int(len(y)),
        "n_with_ai": int(y.sum()),
        "bb_joins": float(jc.bb),
        "bb_expected": round(float(sim_bb.mean()), 3),
        "bb_p_sim": round(p_sim_bb, 6),
        "ww_joins": float(jc.ww),
        "bw_joins": float(jc.bw),
        "bw_p_sim": round(p_sim_bw, 6),
        "permutations": permutations,
    }


def bge_continuous_spatial_analysis(
    sub: pd.DataFrame,
    weights: dict[str, lw.W],
    permutations: int,
    sensitivity_permutations: int,
    seed: int,
) -> tuple[list[dict[str, Any]], pd.DataFrame]:
    """Global Moran's I and Local LISA on continuous BGE-M3 calibrated firm probabilities.

    Uses ``bge_prob_mean`` (mean max paragraph probability per municipality) and
    ``bge_prob_sum / firms_in_sample`` (expected AI count EB-rate) so every sampled
    firm contributes continuous signal without hard binary thresholding.
    """
    if "bge_prob_mean" not in sub.columns or sub["bge_prob_mean"].isna().any():
        return [], pd.DataFrame()
    probs_mean = sub["bge_prob_mean"].to_numpy(float)
    probs_sum = sub["bge_prob_sum"].to_numpy(float)
    n_firms = sub["firms_in_sample"].to_numpy(float)

    global_rows: list[dict[str, Any]] = []
    for wname in WEIGHT_SETS:
        perms = permutations if wname == PRIMARY_WEIGHTS else sensitivity_permutations
        _seeded(seed)
        mi_mean = esda.Moran(probs_mean, weights[wname], permutations=perms)
        global_rows.append(
            _global_row(
                mi_mean,
                metric="bge_prob_mean",
                metric_label="Continuous BGE-M3 mean firm probability",
                classifier="bge_continuous",
                weights=wname,
            )
        )
        _seeded(seed)
        mi_rate = esda.Moran_Rate(probs_sum, n_firms, weights[wname], permutations=perms)
        global_rows.append(
            _global_row(
                mi_rate,
                metric="bge_prob_ebi",
                metric_label="Continuous BGE-M3 expected AI rate — EB Moran",
                classifier="bge_continuous",
                weights=wname,
            )
        )

    w_prim = weights[PRIMARY_WEIGHTS]
    lisa_cont = esda.Moran_Local_Rate(
        probs_sum, n_firms, w_prim, adjusted=True,
        permutations=permutations, seed=seed, n_jobs=1,
        keep_simulations=False, alternative="directed",
    )
    wb = lw.W(w_prim.neighbors, id_order=w_prim.id_order, silence_warnings=True)
    wb.transform = "b"
    gi_cont = esda.G_Local(
        probs_mean, wb, transform="R",
        permutations=permutations, star=True, seed=seed + 1, n_jobs=1,
        keep_simulations=False, alternative="directed",
    )
    q_fdr = benjamini_hochberg(lisa_cont.p_sim)
    gi_q_fdr = benjamini_hochberg(gi_cont.p_sim)
    support = sub["firms_in_sample"].to_numpy() >= MIN_SAMPLED
    quads = [QUADRANTS[int(q)] for q in lisa_cont.q]
    local_df = pd.DataFrame(
        {
            "kommune_code": sub["kommune_code"].to_numpy(),
            "kommune_name": sub["kommune_name"].to_numpy(),
            "region_name": sub["region_name"].to_numpy(),
            "location_tier": sub["location_tier"].to_numpy(),
            "firms_in_sample": sub["firms_in_sample"].to_numpy(),
            "bge_prob_mean": np.round(probs_mean, 4),
            "bge_prob_sum": np.round(probs_sum, 3),
            "cont_lisa_i": lisa_cont.Is,
            "cont_lisa_quadrant": quads,
            "cont_lisa_p_sim": lisa_cont.p_sim,
            "cont_lisa_q_fdr": q_fdr,
            "cont_lisa_cluster_p05": np.where(
                ~support, "Insufficient data",
                np.where(lisa_cont.p_sim < 0.05, quads, "Not significant"),
            ),
            "cont_lisa_cluster_q10": np.where(
                ~support, "Insufficient data",
                np.where(q_fdr <= 0.10, quads, "Not significant"),
            ),
            "cont_gi_z": gi_cont.Zs,
            "cont_gi_p_sim": gi_cont.p_sim,
            "cont_gi_q_fdr": gi_q_fdr,
            "cont_gi_cluster_p05": np.where(
                ~support, "Insufficient data",
                np.where(
                    gi_cont.p_sim < 0.05,
                    np.where(gi_cont.Zs > 0, "Hot spot", "Cold spot"),
                    "Not significant",
                ),
            ),
        }
    )
    return global_rows, local_df


def mann_whitney_urban_peripheral(
    sub: pd.DataFrame, classifiers: tuple[str, ...]
) -> pd.DataFrame:
    """Two-sided Mann-Whitney U tests comparing urban vs. peripheral municipality distributions."""
    rows: list[dict[str, Any]] = []
    metric_specs: list[tuple[str, str]] = []
    for clf in classifiers:
        metric_specs.extend([
            (f"share_raw_{clf}", f"Raw AI share ({clf})"),
            (f"share_eb_{clf}", f"EB AI share ({clf})"),
        ])
        if f"lq_{clf}" in sub.columns:
            metric_specs.append((f"lq_{clf}", f"GF12 Location Quotient ({clf})"))
    if "bge_prob_mean" in sub.columns and sub["bge_prob_mean"].notna().any():
        metric_specs.append(("bge_prob_mean", "Continuous BGE-M3 mean probability"))

    for subset_label, frame in (
        ("all_sampled_90", sub),
        (f"min_{MIN_SAMPLED}_sampled", sub[sub["firms_in_sample"] >= MIN_SAMPLED]),
    ):
        urb_mask = frame["is_urban"] == 1
        per_mask = frame["is_urban"] == 0
        for col, label in metric_specs:
            if col not in frame.columns:
                continue
            u_vals = pd.to_numeric(frame.loc[urb_mask, col], errors="coerce").dropna().to_numpy(float)
            p_vals = pd.to_numeric(frame.loc[per_mask, col], errors="coerce").dropna().to_numpy(float)
            if len(u_vals) < 2 or len(p_vals) < 2:
                continue
            stat, pval = mannwhitneyu(u_vals, p_vals, alternative="two-sided")
            # Rank-biserial correlation: r = 2*U / (n1*n2) - 1 in [-1, 1]
            r_rb = 2.0 * float(stat) / (len(u_vals) * len(p_vals)) - 1.0
            rows.append(
                {
                    "subset": subset_label,
                    "metric": col,
                    "metric_label": label,
                    "n_urban": int(len(u_vals)),
                    "n_peripheral": int(len(p_vals)),
                    "urban_median": round(float(np.median(u_vals)), 4),
                    "peripheral_median": round(float(np.median(p_vals)), 4),
                    "urban_mean": round(float(np.mean(u_vals)), 4),
                    "peripheral_mean": round(float(np.mean(p_vals)), 4),
                    "u_statistic": round(float(stat), 2),
                    "p_value": float(pval),
                    "rank_biserial_r": round(r_rb, 4),
                }
            )
    return pd.DataFrame(rows)


def sector_restricted_robustness(
    company_map_csv: Path | None, classifiers: tuple[str, ...]
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """ICT & KIS sector-restricted urban vs. peripheral robustness + peripheral AI champions."""
    if company_map_csv is None or not Path(company_map_csv).exists():
        return pd.DataFrame(), pd.DataFrame()
    firms = pd.read_csv(company_map_csv, dtype={"kommune_code": str}, encoding="utf-8-sig")
    firms["kommune_code"] = firms["kommune_code"].astype(str).str.zfill(3)
    firms = firms[firms["kommune_code"] != "999"].copy()
    if "location_tier" not in firms.columns and "location_tier_v1" in firms.columns:
        firms["location_tier"] = firms["location_tier_v1"]
    if "bge_ge1" not in firms.columns and "bge_ai_ge1" in firms.columns:
        firms["bge_ge1"] = firms["bge_ai_ge1"]

    nace2 = firms["hovedbranche"].astype(str).str.extract(r"^(\d{2})")[0]
    firms["is_ict_kis"] = nace2.isin(ICT_NACE2 | KIS_NACE2).astype(int)

    rows: list[dict[str, Any]] = []
    for sector_label, s_df in (
        ("all_sectors", firms),
        ("ict_kis_only", firms[firms["is_ict_kis"] == 1]),
        ("non_ict_kis", firms[firms["is_ict_kis"] == 0]),
    ):
        n_tot = len(s_df)
        urb = s_df[s_df["location_tier"] == "urban"]
        per = s_df[s_df["location_tier"] != "urban"]
        if n_tot == 0 or len(urb) == 0 or len(per) == 0:
            continue
        urb_share_firms = len(urb) / n_tot
        per_share_firms = len(per) / n_tot
        for clf in classifiers:
            if clf not in s_df.columns:
                continue
            vals = pd.to_numeric(s_df[clf], errors="coerce").fillna(0)
            ai_tot = int(vals.sum())
            ai_urb = int(pd.to_numeric(urb[clf], errors="coerce").fillna(0).sum())
            ai_per = int(pd.to_numeric(per[clf], errors="coerce").fillna(0).sum())
            urb_rate = ai_urb / len(urb) if len(urb) else np.nan
            per_rate = ai_per / len(per) if len(per) else np.nan
            # Sample-relative LQ within this sector slice
            urb_lq_rel = (ai_urb / ai_tot) / urb_share_firms if ai_tot else np.nan
            per_lq_rel = (ai_per / ai_tot) / per_share_firms if ai_tot else np.nan
            rows.append(
                {
                    "sector_slice": sector_label,
                    "classifier": clf,
                    "firms_total": int(n_tot),
                    "firms_urban": int(len(urb)),
                    "firms_peripheral": int(len(per)),
                    "ai_total": ai_tot,
                    "ai_urban": ai_urb,
                    "ai_peripheral": ai_per,
                    "urban_ai_rate_pct": round(urb_rate * 100, 2),
                    "peripheral_ai_rate_pct": round(per_rate * 100, 2),
                    "urban_to_peripheral_rate_ratio": round(urb_rate / per_rate, 3) if per_rate > 0 else np.nan,
                    "urban_sample_lq": round(urb_lq_rel, 3) if pd.notna(urb_lq_rel) else np.nan,
                    "peripheral_sample_lq": round(per_lq_rel, 3) if pd.notna(per_lq_rel) else np.nan,
                }
            )

    # Peripheral AI champions (non-Capital-Region, peripheral, flagged by BGE or Gemini)
    champ_cols = [
        c for c in (
            "company_id", "company_name", "kommune_code", "kommune_name", "region_name",
            "hovedbranche", "derived_domain", "bge_max_p", "bge_flagged_paras",
            "bge_ge1", "gemini_ge1", "gemma4_ge1",
        )
        if c in firms.columns
    ]
    is_non_cap_periph = (firms["location_tier"] != "urban") & (~firms["kommune_code"].isin(CAPITAL_REGION_CODES))
    flag_col = "bge_ge1" if "bge_ge1" in firms.columns else (classifiers[0] if classifiers[0] in firms.columns else None)
    if flag_col is not None:
        champions = firms[is_non_cap_periph & (pd.to_numeric(firms[flag_col], errors="coerce").fillna(0) >= 1)][champ_cols].copy()
        sort_cols = [c for c in ("gemini_ge1", "bge_max_p") if c in champions.columns]
        if sort_cols:
            champions = champions.sort_values(sort_cols, ascending=False)
    else:
        champions = pd.DataFrame()
    return pd.DataFrame(rows), champions


# --------------------------------------------------------------------------- #
# Maps
# --------------------------------------------------------------------------- #
def plot_cluster_map(
    geoms: gpd.GeoDataFrame,
    labels: dict[str, str],
    *,
    title: str,
    path: Path | None = None,
    ax: Any = None,
) -> Any:
    """Categorical cluster map; unsampled municipalities grey, low-support hatched."""
    frame = geoms.copy()
    frame["label"] = frame["kommune_code"].map(labels).fillna("No sampled firms")
    own_figure = ax is None
    if own_figure:
        fig, ax = plt.subplots(figsize=(8.5, 9.5))
    for label, group in frame.groupby("label"):
        group.plot(
            ax=ax,
            color=CLUSTER_COLORS.get(label, "#E2E8F0"),
            edgecolor="#64748B",
            linewidth=0.35,
            hatch="////" if label == "Insufficient data" else None,
        )
    present = [k for k in CLUSTER_COLORS if k in set(frame["label"])]
    ax.legend(
        handles=[
            Patch(
                facecolor=CLUSTER_COLORS[k], edgecolor="#64748B",
                hatch="////" if k == "Insufficient data" else None,
                label=f"{k} ({int((frame['label'] == k).sum())})",
            )
            for k in present
        ],
        loc="upper right", frameon=False, fontsize=9,
    )
    ax.set_title(title, fontweight="bold", fontsize=11)
    ax.set_axis_off()
    if own_figure and path is not None:
        plt.tight_layout()
        plt.savefig(path, dpi=180)
        plt.close()
    return ax


# --------------------------------------------------------------------------- #
# Orchestration
# --------------------------------------------------------------------------- #
def analyze_spatial_autocorrelation(
    *,
    municipality_csv: Path = DEFAULT_MUNICIPALITIES,
    company_map_csv: Path | None = DEFAULT_COMPANY_MAP,
    geojson_path: Path = DEFAULT_GEOJSON,
    island_links_path: Path = DEFAULT_ISLAND_LINKS,
    dst_classification_yaml: Path | None = DEFAULT_DST_TYPOLOGY,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    primary_classifier: str = PRIMARY_CLASSIFIER,
    permutations: int = 99_999,
    sensitivity_permutations: int = 9_999,
    seed: int = 42,
) -> dict[str, Any]:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    table = load_municipality_table(
        municipality_csv, company_map_csv, dst_classification_yaml=dst_classification_yaml
    )
    classifiers = table.attrs["classifiers"]
    geoms_all = load_municipality_geometries(geojson_path, table["kommune_code"].tolist())
    table = table.merge(geoms_all[["kommune_code", "area_km2"]], on="kommune_code", how="left")
    table = add_metrics(table, classifiers)
    primary_clf = primary_classifier if primary_classifier in classifiers else classifiers[0]

    sub = table[table["firms_in_sample"] > 0].reset_index(drop=True)
    excluded_unsampled = table.loc[table["firms_in_sample"] == 0, ["kommune_code", "kommune_name"]]
    weights, weight_diagnostics = _subset_weights(geoms_all, sub["kommune_code"].tolist(), island_links_path)
    _, weight_diagnostics_all = build_weight_sets(geoms_all, island_links_path=island_links_path)

    # ---- Coverage diagnostic (all municipalities; 0 coverage is a true 0) ----
    _seeded(seed)
    coverage_moran = esda.Moran(
        table["coverage_per_10k"].to_numpy(float),
        build_weight_sets(geoms_all, island_links_path=island_links_path)[0][PRIMARY_WEIGHTS],
        permutations=permutations,
    )
    coverage_corr = {
        f"corr_coverage_vs_density_{clf}": round(
            float(np.corrcoef(sub["coverage_per_10k"], sub[f"ai_firms_{clf}"] / sub["total_enterprises_dst_2024"])[0, 1]), 4
        )
        for clf in classifiers
    }
    coverage_corr.update(
        {
            f"corr_coverage_vs_share_{clf}": round(
                float(np.corrcoef(sub["coverage_per_10k"], sub[f"share_smooth_{clf}"])[0, 1]), 4
            )
            for clf in classifiers
        }
    )

    # ---- Global statistics + sensitivity matrix ----
    global_rows: list[dict[str, Any]] = []
    primary_moran_stat: Any = None
    for metric in METRICS:
        for clf in classifiers:
            for wname in WEIGHT_SETS:
                is_primary = clf == primary_clf and wname == PRIMARY_WEIGHTS
                stat = global_statistic(
                    sub, metric, clf, weights[wname],
                    permutations if is_primary else sensitivity_permutations, seed,
                )
                if is_primary and metric == "share_ebi":
                    primary_moran_stat = stat
                if stat is None:
                    global_rows.append(
                        {
                            "metric": metric, "metric_label": METRICS[metric],
                            "classifier": clf, "weights": wname, "is_primary_spec": 0,
                            "n": len(sub), "i": np.nan, "expected_i": np.nan,
                            "z_sim": np.nan, "p_sim": np.nan, "p_norm": np.nan,
                            "permutations": 0,
                            "note": "EB degenerate (no extra-binomial variation)",
                        }
                    )
                    continue
                global_rows.append(
                    _global_row(
                        stat, metric=metric, metric_label=METRICS[metric],
                        classifier=clf, weights=wname, is_primary_spec=int(
                            is_primary and metric == "share_ebi"
                        ),
                    )
                )
    global_df = pd.DataFrame(global_rows)
    global_df.to_csv(output_dir / "global_morans_i.csv", index=False, encoding="utf-8-sig")
    sensitivity = global_df.assign(
        cell=global_df.apply(
            lambda r: "EB degenerate" if pd.isna(r["i"]) else f"{r['i']:.3f} (p={r['p_sim']:.4f})",
            axis=1,
        )
    ).pivot_table(index=["metric", "classifier"], columns="weights", values="cell", aggfunc="first")
    sensitivity = sensitivity[list(WEIGHT_SETS)]
    sensitivity.to_csv(output_dir / "sensitivity_matrix.csv", encoding="utf-8-sig")

    if primary_moran_stat is not None:
        z_ebi = np.asarray(primary_moran_stat.z, dtype=float).ravel()
        lag_z_ebi = np.asarray(lw.lag_spatial(weights[PRIMARY_WEIGHTS], z_ebi), dtype=float).ravel()
        scatter_df = pd.DataFrame({
            "kommune_code": sub["kommune_code"],
            "kommune_name": sub["kommune_name"],
            "location_tier": sub["location_tier"],
            "firms_in_sample": sub["firms_in_sample"],
            f"ai_firms_{primary_clf}": sub[f"ai_firms_{primary_clf}"],
            "z_ebi": np.round(z_ebi, 6),
            "lag_z_ebi": np.round(lag_z_ebi, 6),
        })
        scatter_df.to_csv(output_dir / "primary_moran_scatter.csv", index=False, encoding="utf-8-sig")
        null_sim_arr = np.asarray(primary_moran_stat.sim, dtype=float)
        np.save(output_dir / "primary_null_sim.npy", null_sim_arr)
    else:
        scatter_df = pd.DataFrame()
        null_sim_arr = np.array([], dtype=float)

    # ---- Well-sampled (n >= MIN_SAMPLED) Global Moran's I sensitivity ----
    sub_min = sub[sub["firms_in_sample"] >= MIN_SAMPLED].reset_index(drop=True)
    min_sampled_rows: list[dict[str, Any]] = []
    if len(sub_min) >= 10:
        w_min, _ = _subset_weights(geoms_all, sub_min["kommune_code"].tolist(), island_links_path)
        for wname in ("islands", "idw40", "knn6"):
            for clf in [c for c in (primary_clf, "gemini_ge1") if c in classifiers]:
                stat_m = global_statistic(sub_min, "share_ebi", clf, w_min[wname], sensitivity_permutations, seed)
                if stat_m is not None:
                    min_sampled_rows.append(
                        _global_row(
                            stat_m,
                            subset=f"min_{MIN_SAMPLED}_sampled",
                            metric="share_ebi",
                            classifier=clf,
                            weights=wname,
                        )
                    )
            if "bge_prob_mean" in sub_min.columns and sub_min["bge_prob_mean"].notna().all():
                _seeded(seed)
                stat_p = esda.Moran(sub_min["bge_prob_mean"].to_numpy(float), w_min[wname], permutations=sensitivity_permutations)
                min_sampled_rows.append(
                    _global_row(
                        stat_p,
                        subset=f"min_{MIN_SAMPLED}_sampled",
                        metric="bge_prob_mean",
                        classifier="bge_continuous",
                        weights=wname,
                    )
                )
    min_sampled_df = pd.DataFrame(min_sampled_rows)
    if len(min_sampled_df):
        min_sampled_df.to_csv(output_dir / "moran_min_sampled_sensitivity.csv", index=False, encoding="utf-8-sig")

    # ---- Join counts (presence of any AI firm) ----
    jc_df = pd.DataFrame(
        [join_counts(sub, clf, weights[PRIMARY_WEIGHTS], permutations, seed) for clf in classifiers]
    )
    jc_df.to_csv(output_dir / "join_counts.csv", index=False, encoding="utf-8-sig")

    # ---- Local statistics: primary + stability across classifiers × weights ----
    local_frames = []
    for clf in classifiers:
        for wname in WEIGHT_SETS:
            is_primary = clf == primary_clf and wname == PRIMARY_WEIGHTS
            local = local_statistics(
                sub, clf, weights[wname],
                permutations if is_primary else sensitivity_permutations, seed,
            )
            local.insert(0, "weights", wname)
            local.insert(0, "classifier", clf)
            local_frames.append(local)
    local_all = pd.concat(local_frames, ignore_index=True)
    meta_cols = [
        "kommune_code", "kommune_name", "region_name", "location_tier",
        "firms_in_sample", f"ai_firms_{primary_clf}",
    ]
    local_all = local_all.merge(sub[meta_cols], on="kommune_code", how="left")
    value_cols = []
    for clf in classifiers:
        value_cols += [f"share_raw_{clf}", f"share_eb_{clf}", f"share_smooth_{clf}"]
    local_all = local_all.merge(sub[["kommune_code", *value_cols]], on="kommune_code", how="left")
    local_all.to_csv(output_dir / "lisa_results_all_specs.csv", index=False, encoding="utf-8-sig")

    primary_local = local_all[
        (local_all["classifier"] == primary_clf) & (local_all["weights"] == PRIMARY_WEIGHTS)
    ].copy()
    primary_local.to_csv(output_dir / "lisa_primary.csv", index=False, encoding="utf-8-sig")

    n_specs = len(classifiers) * len(WEIGHT_SETS)
    stability = (
        local_all.assign(
            hh_p05=local_all["lisa_cluster_p05"].eq("High-High"),
            hh_q10=local_all["lisa_cluster_q10"].eq("High-High"),
            ll_p05=local_all["lisa_cluster_p05"].eq("Low-Low"),
            hot_p05=local_all["gi_cluster_p05"].eq("Hot spot"),
            hot_q10=local_all["gi_cluster_q10"].eq("Hot spot"),
            cold_p05=local_all["gi_cluster_p05"].eq("Cold spot"),
        )
        .groupby(["kommune_code", "kommune_name", "region_name", "location_tier", "firms_in_sample"])[
            ["hh_p05", "hh_q10", "ll_p05", "hot_p05", "hot_q10", "cold_p05"]
        ]
        .mean()
        .round(3)
        .reset_index()
    )
    stability["robust_hot_spot"] = (
        (stability[["hh_p05", "hot_p05"]].max(axis=1) >= STABILITY_THRESHOLD)
    ).astype(int)
    stability["robust_cold_spot"] = (
        (stability[["ll_p05", "cold_p05"]].max(axis=1) >= STABILITY_THRESHOLD)
    ).astype(int)
    stability = stability.sort_values(["hot_p05", "hh_p05"], ascending=False)
    stability.to_csv(output_dir / "cluster_stability.csv", index=False, encoding="utf-8-sig")

    # ---- Sub-question 3 ----
    sq3_rows: list[dict[str, Any]] = []
    glm_text: list[str] = []
    for clf in classifiers:
        rows, text = residual_moran(
            sub, clf, weights[PRIMARY_WEIGHTS],
            permutations if clf == primary_clf else sensitivity_permutations, seed,
        )
        sq3_rows += rows
        glm_text.append(text)
    subset_locals = []
    for label, exclude in (
        ("excl_capital_region", CAPITAL_REGION_CODES),
        ("excl_big5_cities", BIG_CITY_CODES),
    ):
        for clf in classifiers:
            row, local, _ = subset_moran(
                sub, geoms_all, clf, exclude=exclude, label=label,
                island_links=island_links_path,
                permutations=permutations if clf == primary_clf else sensitivity_permutations,
                seed=seed,
            )
            sq3_rows.append(row)
            if clf == primary_clf:
                local = local.merge(sub[meta_cols + [f"share_eb_{clf}"]], on="kommune_code", how="left")
                subset_locals.append(local)
    sq3_df = pd.DataFrame(sq3_rows)
    sq3_df.to_csv(output_dir / "sq3_tests.csv", index=False, encoding="utf-8-sig")
    (output_dir / "sq3_glm_summaries.txt").write_text("\n".join(glm_text), encoding="utf-8")
    subset_local_df = pd.concat(subset_locals, ignore_index=True)
    subset_local_df.to_csv(output_dir / "lisa_subsets_primary.csv", index=False, encoding="utf-8-sig")

    bv_df = bivariate_lisa(sub, primary_clf, weights[PRIMARY_WEIGHTS], permutations, seed)
    bv_df.to_csv(output_dir / "bivariate_lisa_share_vs_density.csv", index=False, encoding="utf-8-sig")
    corr_df = pd.concat(
        [correlogram(sub, geoms_all, clf, sensitivity_permutations, seed) for clf in classifiers],
        ignore_index=True,
    )
    corr_df.to_csv(output_dir / "correlogram.csv", index=False, encoding="utf-8-sig")

    # ---- Peripheral evidence: non-Capital-Region non-urban standouts with adequate support ----
    national_share = float(sub[f"ai_firms_{primary_clf}"].sum() / sub["firms_in_sample"].sum())
    periph_cols = [
        "kommune_code", "kommune_name", "region_name", "dst_kommune_group",
        "firms_in_sample", f"ai_firms_{primary_clf}",
        f"share_raw_{primary_clf}", f"share_eb_{primary_clf}",
    ]
    peripheral = sub[
        (sub["location_tier"] != "urban")
        & (sub["is_capital_region"] == 0)
        & (sub["firms_in_sample"] >= MIN_SAMPLED)
        & (sub[f"share_eb_{primary_clf}"] > national_share)
    ][periph_cols]
    peripheral = peripheral.sort_values(f"share_eb_{primary_clf}", ascending=False)
    peripheral.to_csv(output_dir / "peripheral_above_national_share.csv", index=False, encoding="utf-8-sig")

    # ---- Official Statistics Denmark 5-tier Kommunegrupper summary ----
    dst_typology_rows: list[dict[str, Any]] = []
    if "dst_kommune_group" in table.columns and (table["dst_group_key"] != "unknown").any():
        preferred_order = [
            "hovedstadskommuner", "storbykommuner", "provinsbykommuner", "oplandskommuner", "landkommuner",
        ]
        present_keys = [k for k in preferred_order if k in set(table["dst_group_key"])] + [
            k for k in sorted(table["dst_group_key"].unique()) if k not in preferred_order
        ]
        for gkey in present_keys:
            grp_all = table[table["dst_group_key"] == gkey]
            grp_sub = sub[sub["dst_group_key"] == gkey]
            glabel = str(grp_all["dst_kommune_group"].iloc[0]) if len(grp_all) else gkey
            f_sum = int(grp_sub["firms_in_sample"].sum())
            ai_sum = float(grp_sub[f"ai_firms_{primary_clf}"].sum()) if len(grp_sub) else 0.0
            ent_sum = int(grp_all["total_enterprises_dst_2024"].sum())
            tot_ai_all = float(sub[f"ai_firms_{primary_clf}"].sum())
            tot_ent_all = int(table["total_enterprises_dst_2024"].sum())
            lq_dst = (ai_sum / tot_ai_all) / (ent_sum / tot_ent_all) if (tot_ai_all > 0 and ent_sum > 0) else None
            dst_typology_rows.append(
                {
                    "dst_group_key": gkey,
                    "dst_kommune_group": glabel,
                    "municipalities_total": int(len(grp_all)),
                    "municipalities_sampled": int(len(grp_sub)),
                    "firms_in_sample": f_sum,
                    f"ai_firms_{primary_clf}": int(round(ai_sum)),
                    "within_sample_ai_share_pct": round(ai_sum / f_sum * 100, 2) if f_sum else np.nan,
                    "mean_eb_share_pct": round(float(grp_sub[f"share_eb_{primary_clf}"].mean() * 100), 2) if len(grp_sub) else np.nan,
                    "total_enterprises_dst_2024": ent_sum,
                    "lq_gf12_primary": round(float(lq_dst), 3) if lq_dst is not None else np.nan,
                }
            )
        pd.DataFrame(dst_typology_rows).to_csv(
            output_dir / "dst_typology_summary.csv", index=False, encoding="utf-8-sig"
        )

    # ---- Continuous BGE-M3 probability spatial analysis ----
    bge_cont_global, bge_cont_local = bge_continuous_spatial_analysis(
        sub, weights, permutations, sensitivity_permutations, seed
    )
    if bge_cont_global:
        pd.DataFrame(bge_cont_global).to_csv(
            output_dir / "bge_continuous_global.csv", index=False, encoding="utf-8-sig"
        )
    if len(bge_cont_local):
        bge_cont_local.to_csv(
            output_dir / "bge_continuous_lisa.csv", index=False, encoding="utf-8-sig"
        )

    # ---- Mann-Whitney U (urban vs. peripheral) & ICT/KIS sector-restricted robustness ----
    mw_df = mann_whitney_urban_peripheral(sub, classifiers)
    if len(mw_df):
        mw_df.to_csv(output_dir / "mann_whitney_tests.csv", index=False, encoding="utf-8-sig")
    sector_df, champions_df = sector_restricted_robustness(company_map_csv, classifiers)
    if len(sector_df):
        sector_df.to_csv(
            output_dir / "sector_restricted_robustness.csv", index=False, encoding="utf-8-sig"
        )
    if len(champions_df):
        champions_df.to_csv(
            output_dir / "peripheral_ai_champions.csv", index=False, encoding="utf-8-sig"
        )

    # ---- Active-status robustness (excluding bankrupt/liquidation CVR names) ----
    active_status_robustness: dict[str, Any] = {}
    if company_map_csv is not None and Path(company_map_csv).exists():
        f_all = pd.read_csv(company_map_csv, dtype={"kommune_code": str}, encoding="utf-8-sig")
        f_all["kommune_code"] = f_all["kommune_code"].astype(str).str.zfill(3)
        f_mapped = f_all[f_all["kommune_code"] != "999"].copy()
        if "company_name" in f_mapped.columns:
            is_bankrupt = f_mapped["company_name"].astype(str).str.contains(
                r"\b(under\s+konkurs|under\s+tvangsopløsning|under\s+likvidation|konkursbo|opløst)\b",
                case=False, regex=True, na=False,
            )
            f_active = f_mapped[~is_bankrupt].copy()
            flag_col = "bge_ai_ge1" if "bge_ai_ge1" in f_active.columns else ("bge_ge1" if "bge_ge1" in f_active.columns else None)
            if flag_col is not None:
                agg_act = f_active.groupby("kommune_code").agg(
                    n_act=("company_id", "count"),
                    ai_act=(flag_col, lambda s: int(pd.to_numeric(s, errors="coerce").fillna(0).sum())),
                )
                sub_act = sub[["kommune_code"]].merge(agg_act, on="kommune_code", how="inner").reset_index(drop=True)
                w_act, _ = _subset_weights(geoms_all, sub_act["kommune_code"].tolist(), island_links_path)
                _seeded(seed)
                mi_act = esda.Moran_Rate(
                    sub_act["ai_act"].to_numpy(float),
                    sub_act["n_act"].to_numpy(float),
                    w_act[PRIMARY_WEIGHTS],
                    permutations=sensitivity_permutations,
                )
                active_status_robustness = {
                    "bankrupt_or_liquidation_firms_excluded": int(is_bankrupt.sum()),
                    "bankrupt_firms_flagged_bge": int(pd.to_numeric(f_mapped.loc[is_bankrupt, flag_col], errors="coerce").fillna(0).sum()),
                    "active_firms_remaining": int(len(f_active)),
                    "active_municipalities_analysed": int(len(sub_act)),
                    "moran_i_share_ebi_bge_islands": round(float(mi_act.I), 6),
                    "p_sim": float(mi_act.p_sim),
                }

    # ---- Municipality metrics (all 98, NaN = no sampled firms) ----
    table.to_csv(output_dir / "municipality_metrics.csv", index=False, encoding="utf-8-sig")

    # ---- Upgraded Maps (with Greater Copenhagen & Bornholm insets + quadrant tinting) ----
    unsampled_set = set(table.loc[table["firms_in_sample"] == 0, "kommune_code"])
    sample_counts_map = dict(zip(sub["kommune_code"], sub["firms_in_sample"]))

    def _save_inset_cluster_map(
        labels_map: dict[str, str],
        title: str,
        out_path: Path,
        quadrant_map: dict[str, str] | None = None,
        bubbles: dict[str, float] | None = None,
        label_hubs: bool = False,
    ) -> None:
        fig, ax = plt.subplots(figsize=(9.2, 10.2))
        plot_projected_cluster_map_with_insets(
            geoms_all,
            labels_map,
            CLUSTER_COLORS,
            ax=ax,
            title=title,
            quadrant_by_code=quadrant_map,
            bubble_counts_by_code=bubbles,
            label_cph_inset=True,
            label_major_hubs=label_hubs,
            legend_below=True,
            legend_ncol=3,
        )
        plt.subplots_adjust(bottom=0.12, top=0.93, left=0.03, right=0.97)
        plt.savefig(out_path, dpi=200)
        plt.close(fig)

    _save_inset_cluster_map(
        dict(zip(primary_local["kommune_code"], primary_local["lisa_cluster_p05"])),
        title=f"EB-Rate LISA — AI Share of Sampled Firms ({primary_clf}, islands, p < 0.05)",
        out_path=output_dir / "lisa_primary_p05.png",
        quadrant_map=dict(zip(primary_local["kommune_code"], primary_local["lisa_quadrant"])),
        label_hubs=True,
    )
    _save_inset_cluster_map(
        dict(zip(primary_local["kommune_code"], primary_local["lisa_cluster_q10"])),
        title=f"EB-Rate LISA — AI Share of Sampled Firms ({primary_clf}, islands, BH q ≤ 0.10)",
        out_path=output_dir / "lisa_primary_q10.png",
        quadrant_map=dict(zip(primary_local["kommune_code"], primary_local["lisa_quadrant"])),
    )
    _save_inset_cluster_map(
        dict(zip(primary_local["kommune_code"], primary_local["gi_cluster_p05"])),
        title=f"Getis-Ord Gi* Hot/Cold Spots — EB AI Share ({primary_clf}, islands, p < 0.05)",
        out_path=output_dir / "gi_star_primary_p05.png",
        label_hubs=True,
    )

    # Continuous Gi* z-score diverging choropleth (shows full gradient across all 90 sampled muns)
    gi_sig_codes = set(
        primary_local.loc[
            primary_local["gi_cluster_p05"].isin(["Hot spot", "Cold spot"]), "kommune_code"
        ]
    )
    fig_gi, ax_gi = plt.subplots(figsize=(9.5, 9.6))
    plot_projected_continuous_map(
        geoms_all,
        dict(zip(primary_local["kommune_code"], primary_local["gi_z"])),
        ax=ax_gi,
        unsampled_codes=unsampled_set,
        outline_codes=gi_sig_codes,
        cmap="RdBu_r",
        vmin=-3.0,
        vcenter=0.0,
        vmax=3.5,
        colorbar_label="Getis-Ord Gi* z-score (bold outline = p < 0.05)",
        title=f"Continuous Getis-Ord Gi* z-score — {primary_clf} (all 90 sampled municipalities)",
    )
    plt.tight_layout()
    plt.savefig(output_dir / "gi_star_zscore_map.png", dpi=200)
    plt.close(fig_gi)

    # 2x2 LISA Overview Panel: Primary (islands) | Commuting scale (dist40) | Continuous BGE prob | Gemini cross-check
    dist40_local = local_all[
        (local_all["classifier"] == primary_clf) & (local_all["weights"] == "dist40")
    ]
    alt_clf = "gemini_ge1" if (primary_clf != "gemini_ge1" and "gemini_ge1" in classifiers) else classifiers[-1]
    alt_local = local_all[
        (local_all["classifier"] == alt_clf) & (local_all["weights"] == PRIMARY_WEIGHTS)
    ]
    fig_pan, axes_pan = plt.subplots(2, 2, figsize=(16.5, 16.0))
    plot_projected_cluster_map_with_insets(
        geoms_all,
        dict(zip(primary_local["kommune_code"], primary_local["lisa_cluster_p05"])),
        CLUSTER_COLORS,
        ax=axes_pan[0, 0],
        title=f"A. Primary EB-Rate LISA ({primary_clf}, islands, p < 0.05)",
        quadrant_by_code=dict(zip(primary_local["kommune_code"], primary_local["lisa_quadrant"])),
        label_major_hubs=True,
        legend_ncol=3,
    )
    plot_projected_cluster_map_with_insets(
        geoms_all,
        dict(zip(dist40_local["kommune_code"], dist40_local["lisa_cluster_p05"])),
        CLUSTER_COLORS,
        ax=axes_pan[0, 1],
        title=f"B. Commuting-Scale LISA ({primary_clf}, dist40 = 40 km, p < 0.05)",
        quadrant_by_code=dict(zip(dist40_local["kommune_code"], dist40_local["lisa_quadrant"])),
        label_major_hubs=True,
        legend_ncol=3,
    )
    if len(bge_cont_local):
        plot_projected_cluster_map_with_insets(
            geoms_all,
            dict(zip(bge_cont_local["kommune_code"], bge_cont_local["cont_lisa_cluster_p05"])),
            CLUSTER_COLORS,
            ax=axes_pan[1, 0],
            title="C. Continuous BGE-M3 Probability LISA (expected rate, islands, p < 0.05)",
            quadrant_by_code=dict(zip(bge_cont_local["kommune_code"], bge_cont_local["cont_lisa_quadrant"])),
            label_major_hubs=True,
            legend_ncol=3,
        )
    else:
        plot_projected_continuous_map(
            geoms_all,
            dict(zip(primary_local["kommune_code"], primary_local["gi_z"])),
            ax=axes_pan[1, 0],
            unsampled_codes=unsampled_set,
            outline_codes=gi_sig_codes,
            cmap="RdBu_r",
            vmin=-3.0,
            vcenter=0.0,
            vmax=3.5,
            colorbar_label="Gi* z-score",
            title=f"C. Continuous Gi* z-score ({primary_clf})",
        )
    plot_projected_cluster_map_with_insets(
        geoms_all,
        dict(zip(alt_local["kommune_code"], alt_local["lisa_cluster_p05"])),
        CLUSTER_COLORS,
        ax=axes_pan[1, 1],
        title=f"D. Verification Cross-Check ({alt_clf}, islands, p < 0.05)",
        quadrant_by_code=dict(zip(alt_local["kommune_code"], alt_local["lisa_quadrant"])),
        label_major_hubs=True,
        legend_ncol=3,
    )
    plt.subplots_adjust(hspace=0.22, wspace=0.08, bottom=0.07, top=0.95)
    plt.savefig(output_dir / "lisa_overview_panel.png", dpi=180)
    plt.close(fig_pan)

    # Interactive Plotly HTML explorer (layer switcher + rich hover tooltips)
    try:
        export_interactive_spatial_map(
            geoms_all,
            table,
            primary_local,
            primary_clf=primary_clf,
            out_html=output_dir / "interactive_spatial_map.html",
            bge_cont_local=bge_cont_local if len(bge_cont_local) else None,
        )
    except Exception:
        pass

    primary_global = global_df[global_df["is_primary_spec"] == 1].iloc[0].to_dict()

    # Standalone 4-panel Moran's I diagnostic figure
    if len(scatter_df) and len(null_sim_arr):
        spec_compare_rows: list[tuple[str, float, float]] = []
        for wname, wlbl in (
            ("islands", f"{primary_clf} — islands (n=90)"),
            ("queen", f"{primary_clf} — queen (n=90)"),
            ("idw40", f"{primary_clf} — IDW 40 km (n=90)"),
            ("knn6", f"{primary_clf} — knn6 (n=90)"),
            ("dist40", f"{primary_clf} — dist40 binary (n=90)"),
        ):
            match = global_df[
                (global_df["metric"] == "share_ebi")
                & (global_df["classifier"] == primary_clf)
                & (global_df["weights"] == wname)
            ]
            if len(match):
                spec_compare_rows.append((wlbl, float(match["i"].iloc[0]), float(match["p_sim"].iloc[0])))
        if bge_cont_global:
            bc_df = pd.DataFrame(bge_cont_global)
            for wname, wlbl in (
                ("islands", "bge_prob_mean — islands (n=90)"),
                ("idw40", "bge_prob_mean — IDW 40 km (n=90)"),
            ):
                m_bc = bc_df[(bc_df["metric"] == "bge_prob_mean") & (bc_df["weights"] == wname)]
                if len(m_bc):
                    spec_compare_rows.append((wlbl, float(m_bc["i"].iloc[0]), float(m_bc["p_sim"].iloc[0])))
        if "gemini_ge1" in classifiers and primary_clf != "gemini_ge1":
            m_gem = global_df[
                (global_df["metric"] == "share_ebi")
                & (global_df["classifier"] == "gemini_ge1")
                & (global_df["weights"] == "islands")
            ]
            if len(m_gem):
                spec_compare_rows.append(("gemini_ge1 — islands (n=90)", float(m_gem["i"].iloc[0]), float(m_gem["p_sim"].iloc[0])))
        if len(min_sampled_df):
            for wname, wlbl in (
                ("islands", f"{primary_clf} — islands (n≥{MIN_SAMPLED}, {len(sub_min)})"),
                ("idw40", f"{primary_clf} — IDW 40 km (n≥{MIN_SAMPLED}, {len(sub_min)})"),
            ):
                m_ms = min_sampled_df[
                    (min_sampled_df["classifier"] == primary_clf) & (min_sampled_df["weights"] == wname)
                ]
                if len(m_ms):
                    spec_compare_rows.append((wlbl, float(m_ms["i"].iloc[0]), float(m_ms["p_sim"].iloc[0])))
        plot_moran_diagnostic_panel(
            scatter_df=scatter_df,
            primary_local=primary_local,
            null_sim=null_sim_arr,
            primary_global=primary_global,
            corr_sub=corr_df[corr_df["classifier"] == primary_clf].copy(),
            spec_rows=spec_compare_rows,
            cluster_colors=CLUSTER_COLORS,
            primary_clf=primary_clf,
            out_path=output_dir / "moran_i_diagnostic.png",
        )

    residual_primary = sq3_df[
        (sq3_df["test"] == "residual_moran") & (sq3_df["classifier"] == primary_clf)
    ][["model", "i", "p_sim"]].to_dict("records")
    subset_primary = sq3_df[
        (sq3_df["test"] == "subset_moran") & (sq3_df["classifier"] == primary_clf)
    ][["subset", "i", "p_sim"]].to_dict("records")

    report = {
        "primary_specification": {
            "classifier": primary_clf,
            "metric": "share_ebi",
            "metric_label": METRICS["share_ebi"],
            "weights": PRIMARY_WEIGHTS,
            "permutations": permutations,
        },
        "analysis_set": {
            "n_municipalities_total": int(len(table)),
            "n_analysed": int(len(sub)),
            "excluded_no_sampled_firms": excluded_unsampled.to_dict("records"),
            "min_sampled_for_local_label": MIN_SAMPLED,
            "national_ai_share_primary": round(national_share, 4),
        },
        "empirical_bayes": table.attrs.get("eb_info", {}),
        "weights_diagnostics_analysis_set": weight_diagnostics,
        "weights_diagnostics_all_98": weight_diagnostics_all,
        "coverage_diagnostic": {
            "moran_i_coverage": round(float(coverage_moran.I), 4),
            "p_sim": float(coverage_moran.p_sim),
            **coverage_corr,
            "note": (
                "Coverage = sampled firms per 10,000 DST enterprises. A high correlation "
                "between coverage and AI density shows that LQ/density maps mostly "
                "reflect the CVR seed, which is why the primary metric uses sampled "
                "firms as the denominator."
            ),
        },
        "primary_global": primary_global,
        "local_summary_primary": {
            level: primary_local[f"lisa_cluster_{level}"].value_counts().to_dict()
            for level, _, _ in SIGNIFICANCE_LEVELS
        },
        "gi_summary_primary": {
            level: primary_local[f"gi_cluster_{level}"].value_counts().to_dict()
            for level, _, _ in SIGNIFICANCE_LEVELS
        },
        "robust_hot_spots": stability.loc[stability["robust_hot_spot"] == 1, "kommune_name"].tolist(),
        "robust_cold_spots": stability.loc[stability["robust_cold_spot"] == 1, "kommune_name"].tolist(),
        "robust_hot_spots_outside_capital": stability.loc[
            (stability["robust_hot_spot"] == 1) & (stability["region_name"] != "Capital Region"),
            "kommune_name",
        ].tolist(),
        "sq3_residual_moran_primary": residual_primary,
        "sq3_subset_moran_primary": subset_primary,
        "dst_typology_sensitivity": dst_typology_rows,
        "bge_continuous_probability": {
            "global": bge_cont_global,
            "local_p05_counts": (
                bge_cont_local["cont_lisa_cluster_p05"].value_counts().to_dict()
                if len(bge_cont_local)
                else {}
            ),
            "local_q10_counts": (
                bge_cont_local["cont_lisa_cluster_q10"].value_counts().to_dict()
                if len(bge_cont_local)
                else {}
            ),
        },
        "mann_whitney_urban_vs_peripheral": mw_df.to_dict("records") if len(mw_df) else [],
        "sector_restricted_robustness": sector_df.to_dict("records") if len(sector_df) else [],
        "active_status_robustness": active_status_robustness,
        "moran_min_sampled_sensitivity": min_sampled_df.to_dict("records") if len(min_sampled_df) else [],
        "join_counts": jc_df.to_dict("records"),
        "interpretation_note": (
            "Moran's I, LISA and Gi* describe spatial dependence, not causality. "
            "Shares are conditional on the CVR seed; local labels require at least "
            f"{MIN_SAMPLED} sampled firms."
        ),
        "outputs": sorted(p.name for p in output_dir.iterdir() if p.is_file()),
    }
    atomic_write_json(output_dir / "spatial_autocorrelation_report.json", json.loads(json.dumps(report, default=str)))
    return report


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Global Moran's I, LISA, Gi* and SQ3 tests for Run 2 municipalities."
    )
    parser.add_argument("--municipalities", type=Path, default=DEFAULT_MUNICIPALITIES)
    parser.add_argument("--company-map", type=Path, default=DEFAULT_COMPANY_MAP)
    parser.add_argument("--geojson", type=Path, default=DEFAULT_GEOJSON)
    parser.add_argument("--island-links", type=Path, default=DEFAULT_ISLAND_LINKS)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--primary-classifier", type=str, default=PRIMARY_CLASSIFIER)
    parser.add_argument("--permutations", type=int, default=99_999)
    parser.add_argument("--sensitivity-permutations", type=int, default=9_999)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    report = analyze_spatial_autocorrelation(
        municipality_csv=args.municipalities,
        company_map_csv=args.company_map,
        geojson_path=args.geojson,
        island_links_path=args.island_links,
        output_dir=args.output_dir,
        primary_classifier=args.primary_classifier,
        permutations=args.permutations,
        sensitivity_permutations=args.sensitivity_permutations,
        seed=args.seed,
    )
    print(
        json.dumps(
            {
                key: report[key]
                for key in (
                    "primary_global", "coverage_diagnostic", "local_summary_primary",
                    "gi_summary_primary", "robust_hot_spots",
                    "robust_hot_spots_outside_capital", "sq3_residual_moran_primary",
                    "sq3_subset_moran_primary",
                )
            },
            indent=2, ensure_ascii=False, default=str,
        )
    )


if __name__ == "__main__":
    main()
