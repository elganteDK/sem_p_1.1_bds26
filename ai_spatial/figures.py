"""Publication-grade projected spatial maps and analytical figures for Run 2/3 notebooks.

Centralizes projected EPSG:25832 Denmark maps (with automatic Greater Copenhagen
zoom inset and Bornholm corner inset), non-overlapping leader-line scatter
annotations, stacked seed-coverage confounding diagnostics, Empirical-Bayes
shrinkage diagrams, and permutation-envelope spatial correlograms.
"""
from __future__ import annotations

from typing import Any, Sequence

import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import Normalize, TwoSlopeNorm
from matplotlib.patches import Patch, Rectangle

from ai_spatial.plotting import BORNHOLM_CODES, PROJECT_PALETTE

# Subtle directional tints for non-significant LISA quadrants (n >= MIN_SAMPLED)
QUADRANT_TINT_COLORS: dict[str, str] = {
    "High-High": "#FECACA",
    "Low-Low": "#BFDBFE",
    "High-Low": "#FDE68A",
    "Low-High": "#DDD6FE",
}

CPH_SHORT_LABELS: dict[str, str] = {
    "101": "KBH",
    "147": "FRB",
    "151": "BAL",
    "157": "GEN",
    "159": "GLA",
    "161": "GLO",
    "163": "HER",
    "165": "ALB",
    "167": "HVI",
    "173": "LYN",
    "185": "TÅR",
    "230": "RUD",
}

MAJOR_HUB_LABELS: dict[str, tuple[str, tuple[float, float]]] = {
    "751": ("Aarhus", (14, 4)),
    "461": ("Odense", (12, -10)),
    "851": ("Aalborg", (14, 4)),
    "630": ("Vejle", (-32, -8)),
    "746": ("Skanderborg", (-48, 8)),
}

# EPSG:25832 (ETRS89 / UTM Zone 32N) clean framing bounds
MAIN_DK_X = (435_000.0, 815_000.0)
MAIN_DK_Y = (6_042_000.0, 6_410_000.0)
CPH_ZOOM_X = (699_500.0, 737_500.0)
CPH_ZOOM_Y = (6_161_000.0, 6_199_000.0)
BORNHOLM_X = (859_000.0, 896_000.0)
BORNHOLM_Y = (6_107_000.0, 6_146_000.0)


def format_perm_p(p: float, permutations: int = 99_999) -> str:
    """Format Monte Carlo permutation p-values without printing misleading '0.0000'."""
    min_possible = 1.0 / (permutations + 1.0)
    if p <= min_possible * 1.05 or p < 0.0001:
        return f"p = {p:.5f}" if p >= 1e-5 else "p < 0.0001"
    if p < 0.001:
        return f"p = {p:.4f}"
    return f"p = {p:.3f}"


def plot_projected_continuous_map(
    geoms_all: gpd.GeoDataFrame,
    values: pd.Series | dict[str, float],
    *,
    ax: Any,
    unsampled_codes: set[str] | None = None,
    outline_codes: set[str] | None = None,
    cmap: str = "YlOrRd",
    vmin: float | None = None,
    vmax: float | None = None,
    vcenter: float | None = None,
    colorbar_label: str = "",
    title: str = "",
    cph_inset: bool = True,
    bornholm_inset: bool = True,
    unsampled_color: str = "#94A3B8",
) -> Any:
    """Plot a continuous EPSG:25832 municipality map with Greater CPH & Bornholm insets."""
    gdf = geoms_all.copy()
    if isinstance(values, dict):
        gdf["_val"] = gdf["kommune_code"].map(values)
    else:
        gdf["_val"] = values.reindex(gdf.index).to_numpy() if len(values) == len(gdf) else gdf["kommune_code"].map(values)

    unsampled = unsampled_codes or set()
    outlined = outline_codes or set()
    sampled_mask = ~gdf["kommune_code"].isin(unsampled) & gdf["_val"].notna()
    valid_vals = gdf.loc[sampled_mask, "_val"].to_numpy(float)
    lo = float(valid_vals.min()) if vmin is None and len(valid_vals) else (0.0 if vmin is None else float(vmin))
    hi = float(valid_vals.max()) if vmax is None and len(valid_vals) else (1.0 if vmax is None else float(vmax))
    if vcenter is not None and lo < vcenter < hi:
        norm: Normalize = TwoSlopeNorm(vmin=lo, vcenter=float(vcenter), vmax=hi)
    else:
        norm = Normalize(vmin=lo, vmax=max(hi, lo + 1e-6))

    def _draw_panel(target_ax: Any, sub_gdf: gpd.GeoDataFrame, lw: float = 0.32) -> None:
        s_part = sub_gdf[~sub_gdf["kommune_code"].isin(unsampled) & sub_gdf["_val"].notna()]
        u_part = sub_gdf[sub_gdf["kommune_code"].isin(unsampled) | sub_gdf["_val"].isna()]
        if len(s_part):
            s_part.plot(
                column="_val", ax=target_ax, cmap=cmap, norm=norm,
                edgecolor="#64748B", linewidth=lw, legend=False,
            )
        if len(u_part):
            u_part.plot(ax=target_ax, color=unsampled_color, edgecolor="#475569", linewidth=lw)
        if outlined:
            o_part = sub_gdf[sub_gdf["kommune_code"].isin(outlined)]
            if len(o_part):
                o_part.boundary.plot(ax=target_ax, color="#0F172A", linewidth=lw * 3.0, zorder=5)

    main_gdf = gdf[~gdf["kommune_code"].isin(BORNHOLM_CODES)] if bornholm_inset else gdf
    _draw_panel(ax, main_gdf, lw=0.32)
    ax.set_xlim(*MAIN_DK_X)
    ax.set_ylim(*MAIN_DK_Y)
    ax.set_facecolor("#F8FAFC")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_xlabel("")
    ax.set_ylabel("")
    for sp in ax.spines.values():
        sp.set_edgecolor("#CBD5E1")
        sp.set_linewidth(0.8)

    if cph_inset:
        ax.add_patch(
            Rectangle(
                (CPH_ZOOM_X[0], CPH_ZOOM_Y[0]),
                CPH_ZOOM_X[1] - CPH_ZOOM_X[0],
                CPH_ZOOM_Y[1] - CPH_ZOOM_Y[0],
                fill=False, edgecolor="#0F172A", lw=0.9, ls="--", zorder=5,
            )
        )
        ax_cph = ax.inset_axes([0.60, 0.53, 0.38, 0.44])
        _draw_panel(ax_cph, main_gdf, lw=0.5)
        ax_cph.set_xlim(*CPH_ZOOM_X)
        ax_cph.set_ylim(*CPH_ZOOM_Y)
        ax_cph.set_facecolor("#F8FAFC")
        ax_cph.set_xticks([])
        ax_cph.set_yticks([])
        ax_cph.set_xlabel("")
        ax_cph.set_ylabel("")
        ax_cph.set_title("Greater Copenhagen", fontsize=8.2, fontweight="bold", pad=2)
        for sp in ax_cph.spines.values():
            sp.set_edgecolor("#475569")
            sp.set_linewidth(0.9)

    if bornholm_inset:
        bh_gdf = gdf[gdf["kommune_code"].isin(BORNHOLM_CODES)]
        if len(bh_gdf):
            ax_bh = ax.inset_axes([0.78, 0.03, 0.20, 0.23])
            _draw_panel(ax_bh, bh_gdf, lw=0.45)
            ax_bh.set_xlim(*BORNHOLM_X)
            ax_bh.set_ylim(*BORNHOLM_Y)
            ax_bh.set_facecolor("#F8FAFC")
            ax_bh.set_xticks([])
            ax_bh.set_yticks([])
            ax_bh.set_xlabel("")
            ax_bh.set_ylabel("")
            ax_bh.set_title("Bornholm", fontsize=7.5, color="#334155", pad=1.5)
            for sp in ax_bh.spines.values():
                sp.set_edgecolor("#94A3B8")
                sp.set_linewidth(0.8)

    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    cbar = plt.colorbar(sm, ax=ax, fraction=0.036, pad=0.02, shrink=0.82)
    if colorbar_label:
        cbar.set_label(colorbar_label, fontsize=9.5)
    cbar.ax.tick_params(labelsize=8.5)
    if title:
        ax.set_title(title, fontweight="bold", fontsize=10.8, pad=8)
    return ax


def plot_projected_cluster_map_with_insets(
    geoms_all: gpd.GeoDataFrame,
    labels_by_code: dict[str, str],
    cluster_colors: dict[str, str],
    *,
    ax: Any,
    title: str = "",
    cph_inset: bool = True,
    bornholm_inset: bool = True,
    legend_below: bool = True,
    legend_ncol: int = 2,
    quadrant_by_code: dict[str, str] | None = None,
    bubble_counts_by_code: dict[str, float] | None = None,
    label_cph_inset: bool = True,
    label_major_hubs: bool = False,
) -> Any:
    """Plot a categorical LISA / Gi* cluster map with Greater CPH zoom inset and Bornholm inset.

    When ``quadrant_by_code`` is supplied, ``Not significant`` municipalities receive
    a subtle directional tint (pale red/blue/amber/purple) while statistically
    significant clusters get saturated fills and crisp dark outlines so the full
    spatial gradient remains legible instead of collapsing to flat grey.
    """
    frame = geoms_all.copy()
    frame["label"] = frame["kommune_code"].map(labels_by_code).fillna("No sampled firms")
    if quadrant_by_code is not None:
        frame["_quad"] = frame["kommune_code"].map(quadrant_by_code)
    else:
        frame["_quad"] = None

    sig_labels_set = {"High-High", "Low-Low", "High-Low", "Low-High", "Hot spot", "Cold spot"}

    def _draw_cats(target_ax: Any, sub_frame: gpd.GeoDataFrame, lw: float = 0.35) -> None:
        # 1. Draw base polygons (tinted quadrants for non-significant when enabled)
        for lbl, grp in sub_frame.groupby("label"):
            if lbl == "Not significant" and quadrant_by_code is not None:
                for q_lbl, q_grp in grp.groupby("_quad", dropna=False):
                    q_color = QUADRANT_TINT_COLORS.get(str(q_lbl), cluster_colors.get(lbl, "#E2E8F0"))
                    q_grp.plot(
                        ax=target_ax,
                        color=q_color,
                        edgecolor="#94A3B8",
                        linewidth=lw * 0.85,
                    )
            else:
                grp.plot(
                    ax=target_ax,
                    color=cluster_colors.get(lbl, "#E2E8F0"),
                    edgecolor="#0F172A" if lbl in sig_labels_set else "#64748B",
                    linewidth=lw * 2.1 if lbl in sig_labels_set else lw,
                    hatch="////" if lbl == "Insufficient data" else None,
                    zorder=4 if lbl in sig_labels_set else 2,
                )

    main_frame = frame[~frame["kommune_code"].isin(BORNHOLM_CODES)] if bornholm_inset else frame
    _draw_cats(ax, main_frame, lw=0.35)

    if bubble_counts_by_code:
        b_df = main_frame.copy()
        b_df["_cnt"] = b_df["kommune_code"].map(bubble_counts_by_code).fillna(0.0)
        b_df = b_df[b_df["_cnt"] > 0]
        if len(b_df):
            sizes = np.clip(np.sqrt(b_df["_cnt"].to_numpy(float)) * 11.0, 8.0, 150.0)
            ax.scatter(
                b_df["cx"], b_df["cy"], s=sizes,
                facecolors="none", edgecolors="#0F172A", linewidths=0.75, alpha=0.65, zorder=5,
            )

    if label_major_hubs:
        for kcode, (hub_name, (dx, dy)) in MAJOR_HUB_LABELS.items():
            row_m = main_frame[main_frame["kommune_code"] == kcode]
            if len(row_m):
                cx_v, cy_v = float(row_m["cx"].iloc[0]), float(row_m["cy"].iloc[0])
                ax.annotate(
                    hub_name,
                    xy=(cx_v, cy_v),
                    xytext=(dx, dy),
                    textcoords="offset points",
                    fontsize=7.3,
                    fontweight="bold",
                    color="#0F172A",
                    bbox={"boxstyle": "round,pad=0.14", "fc": "white", "ec": "#CBD5E1", "alpha": 0.82},
                    arrowprops={"arrowstyle": "-", "color": "#475569", "lw": 0.65},
                    zorder=6,
                )

    ax.set_xlim(*MAIN_DK_X)
    ax.set_ylim(*MAIN_DK_Y)
    ax.set_facecolor("#F8FAFC")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_xlabel("")
    ax.set_ylabel("")
    for sp in ax.spines.values():
        sp.set_edgecolor("#CBD5E1")
        sp.set_linewidth(0.8)

    if cph_inset:
        ax.add_patch(
            Rectangle(
                (CPH_ZOOM_X[0], CPH_ZOOM_Y[0]),
                CPH_ZOOM_X[1] - CPH_ZOOM_X[0],
                CPH_ZOOM_Y[1] - CPH_ZOOM_Y[0],
                fill=False, edgecolor="#0F172A", lw=0.9, ls="--", zorder=5,
            )
        )
        ax_cph = ax.inset_axes([0.58, 0.52, 0.40, 0.45])
        _draw_cats(ax_cph, main_frame, lw=0.52)
        if label_cph_inset:
            for kcode, short_lbl in CPH_SHORT_LABELS.items():
                row_c = main_frame[main_frame["kommune_code"] == kcode]
                if not len(row_c):
                    continue
                cx_v, cy_v = float(row_c["cx"].iloc[0]), float(row_c["cy"].iloc[0])
                if CPH_ZOOM_X[0] <= cx_v <= CPH_ZOOM_X[1] and CPH_ZOOM_Y[0] <= cy_v <= CPH_ZOOM_Y[1]:
                    is_sig = str(row_c["label"].iloc[0]) in sig_labels_set
                    ax_cph.text(
                        cx_v, cy_v, short_lbl,
                        ha="center", va="center",
                        fontsize=5.8,
                        fontweight="bold" if is_sig else "normal",
                        color="white" if is_sig else "#334155",
                        zorder=6,
                    )
        ax_cph.set_xlim(*CPH_ZOOM_X)
        ax_cph.set_ylim(*CPH_ZOOM_Y)
        ax_cph.set_facecolor("#F8FAFC")
        ax_cph.set_xticks([])
        ax_cph.set_yticks([])
        ax_cph.set_xlabel("")
        ax_cph.set_ylabel("")
        ax_cph.set_title("Greater Copenhagen", fontsize=8.2, fontweight="bold", pad=2)
        for sp in ax_cph.spines.values():
            sp.set_edgecolor("#475569")
            sp.set_linewidth(0.9)

    if bornholm_inset:
        bh_frame = frame[frame["kommune_code"].isin(BORNHOLM_CODES)]
        if len(bh_frame):
            ax_bh = ax.inset_axes([0.78, 0.03, 0.20, 0.23])
            _draw_cats(ax_bh, bh_frame, lw=0.45)
            ax_bh.set_xlim(*BORNHOLM_X)
            ax_bh.set_ylim(*BORNHOLM_Y)
            ax_bh.set_facecolor("#F8FAFC")
            ax_bh.set_xticks([])
            ax_bh.set_yticks([])
            ax_bh.set_xlabel("")
            ax_bh.set_ylabel("")
            ax_bh.set_title("Bornholm", fontsize=7.5, color="#334155", pad=1.5)
            for sp in ax_bh.spines.values():
                sp.set_edgecolor("#94A3B8")
                sp.set_linewidth(0.8)

    present = [k for k in cluster_colors if k in set(frame["label"])]
    handles = [
        Patch(
            facecolor=cluster_colors[k],
            edgecolor="#0F172A" if k in sig_labels_set else "#64748B",
            linewidth=1.1 if k in sig_labels_set else 0.7,
            hatch="////" if k == "Insufficient data" else None,
            label=(
                f"{k} (tinted, {int((frame['label'] == k).sum())})"
                if (k == "Not significant" and quadrant_by_code is not None)
                else f"{k} ({int((frame['label'] == k).sum())})"
            ),
        )
        for k in present
    ]
    if legend_below:
        ax.legend(
            handles=handles,
            loc="upper center",
            bbox_to_anchor=(0.5, -0.02),
            ncol=legend_ncol,
            frameon=False,
            fontsize=8.1,
        )
    else:
        ax.legend(handles=handles, loc="upper left", frameon=True, fontsize=8.0)
    if title:
        ax.set_title(title, fontweight="bold", fontsize=10.4, pad=8)
    return ax


def annotate_repelled(
    ax: Any,
    items: Sequence[tuple[str, float, float]],
    *,
    min_dy_frac: float = 0.055,
    x_offset_pts: float = 10.0,
    fontsize: float = 8.2,
) -> None:
    """Annotate `(label, x, y)` points with deterministic vertical repulsion & leader lines."""
    if not items:
        return
    ymin, ymax = ax.get_ylim()
    xmin, xmax = ax.get_xlim()
    yrange = max(ymax - ymin, 1e-6)
    min_dy = min_dy_frac * yrange

    # Split points into left/right groups only if near right border, otherwise place to right
    ordered = sorted(items, key=lambda t: t[2])
    placed_y: list[float] = []
    for _, _, y in ordered:
        ty = float(y)
        if placed_y and ty - placed_y[-1] < min_dy:
            ty = placed_y[-1] + min_dy
        placed_y.append(ty)

    # Pull back down if top overflowed
    overflow = placed_y[-1] - (ymax - 0.04 * yrange)
    if overflow > 0:
        placed_y = [py - overflow for py in placed_y]
        for idx in range(len(placed_y) - 2, -1, -1):
            if placed_y[idx + 1] - placed_y[idx] < min_dy:
                placed_y[idx] = placed_y[idx + 1] - min_dy

    xrange = max(xmax - xmin, 1e-6)
    dx_data = 0.035 * xrange * (x_offset_pts / 10.0)
    for (label, x, y), ty in zip(ordered, placed_y):
        near_right = (x + dx_data * 3.2) > xmax
        tx = x - dx_data if near_right else x + dx_data
        ha = "right" if near_right else "left"
        need_arrow = abs(ty - y) > 0.015 * yrange or near_right
        ax.annotate(
            label,
            xy=(x, y),
            xytext=(tx, ty),
            ha=ha,
            va="center",
            fontsize=fontsize,
            color="#0F172A",
            arrowprops=(
                {"arrowstyle": "-", "color": "#64748B", "lw": 0.7, "shrinkA": 0, "shrinkB": 3}
                if need_arrow
                else None
            ),
            zorder=6,
        )


def plot_eb_shrinkage_diagram(
    ax: Any,
    sub_df: pd.DataFrame,
    *,
    raw_col: str,
    eb_col: str,
    nat_share_pct: float,
    highlight_names: set[str] | None = None,
) -> Any:
    """Plot raw vs. Empirical-Bayes smoothed AI share (%) against sample size n (log scale)."""
    df = sub_df.sort_values("firms_in_sample").copy()
    n = df["firms_in_sample"].to_numpy(float)
    raw_pct = df[raw_col].to_numpy(float) * 100.0
    eb_pct = df[eb_col].to_numpy(float) * 100.0

    for ni, r0, e0 in zip(n, raw_pct, eb_pct):
        ax.plot([ni, ni], [r0, e0], color="#CBD5E1", lw=0.9, zorder=1)
    ax.scatter(n, raw_pct, s=24, facecolors="white", edgecolors="#94A3B8", lw=1.0, label="Raw share (%)", zorder=2)
    ax.scatter(n, eb_pct, s=30, color=PROJECT_PALETTE["bge"], alpha=0.88, label="EB-smoothed share (%)", zorder=3)
    ax.axhline(nat_share_pct, color="#DC2626", ls="--", lw=1.2, label=f"National mean ({nat_share_pct:.1f}%)")
    ax.set_xscale("log")
    ax.set_xlabel("Sampled firms in municipality (log scale)")
    ax.set_ylabel("AI share of sampled firms (%)")
    ax.set_title("C. Empirical-Bayes Shrinkage by Sample Size", fontweight="bold", fontsize=10.8)
    ax.grid(linestyle="--", alpha=0.35)
    ax.legend(frameon=False, fontsize=8.2, loc="upper right")

    hl = highlight_names or {"Copenhagen", "Aarhus", "Ballerup", "Vejle", "Holbæk"}
    pts = [
        (r.kommune_name, float(r.firms_in_sample), float(getattr(r, eb_col)) * 100.0)
        for r in df[df["kommune_name"].isin(hl)].itertuples()
    ]
    for name, xv, yv in pts:
        ax.annotate(name, (xv, yv), xytext=(4, 3), textcoords="offset points", fontsize=7.8, color="#0F172A")
    return ax


def plot_correlogram_with_envelope(ax: Any, corr_sub: pd.DataFrame) -> Any:
    """Plot spatial distance-ring correlogram with 95% permutation null ribbon."""
    c_sub = corr_sub.copy()
    c_sub["mid_km"] = 0.5 * (c_sub["band_lower_km"] + c_sub["band_upper_km"])
    c_sub["sig"] = c_sub["p_sim"] < 0.05

    if "null_ci95_low" in c_sub.columns and c_sub["null_ci95_low"].notna().any():
        ax.fill_between(
            c_sub["mid_km"],
            c_sub["null_ci95_low"],
            c_sub["null_ci95_high"],
            color="#CBD5E1",
            alpha=0.45,
            label="95% permutation null band",
            zorder=1,
        )
    ax.axhline(c_sub["expected_i"].iloc[0], color="#64748B", ls="--", lw=1.0, label="Expected I")
    ax.plot(c_sub["mid_km"], c_sub["i"], color="#1E293B", lw=1.7, zorder=2)
    ax.scatter(
        c_sub["mid_km"],
        c_sub["i"],
        c=np.where(c_sub["sig"], "#B91C1C", "#94A3B8"),
        s=68,
        edgecolor="#0F172A",
        zorder=3,
    )
    ax.set_xlabel("Distance ring midpoint (km)")
    ax.set_ylabel("Moran's I (smoothed share)")
    ax.set_title("C. Spatial Scale Correlogram (red = p < 0.05)", fontweight="bold")
    ax.grid(linestyle="--", alpha=0.35)
    ax.legend(frameon=False, fontsize=8.2, loc="upper right")
    return ax


def plot_moran_diagnostic_panel(
    *,
    scatter_df: pd.DataFrame,
    primary_local: pd.DataFrame,
    null_sim: np.ndarray,
    primary_global: dict[str, Any],
    corr_sub: pd.DataFrame,
    spec_rows: Sequence[tuple[str, float, float]],
    cluster_colors: dict[str, str],
    primary_clf: str,
    out_path: Any | None = None,
) -> Any:
    """Render a 2x2 publication-grade Moran's I diagnostic figure.

    Panels:
      A. Enhanced Moran scatterplot (sized by sample n, colored by LISA p < 0.05, quadrant shares)
      B. 99,999-permutation null distribution
      C. Distance-ring spatial correlogram with 95% null envelope
      D. Weight-scheme & n >= 3 sensitivity comparison
    """
    fig, axes = plt.subplots(2, 2, figsize=(16.0, 12.2))

    # --- Panel A: Enhanced Moran Scatterplot ---
    ax_a = axes[0, 0]
    sc = scatter_df.merge(
        primary_local[["kommune_code", "lisa_cluster_p05", "lisa_quadrant"]],
        on="kommune_code",
        how="left",
    )
    z = sc["z_ebi"].to_numpy(float)
    wz = sc["lag_z_ebi"].to_numpy(float)
    sizes = np.clip(np.sqrt(sc["firms_in_sample"].to_numpy(float)) * 18.0, 22.0, 320.0)
    sig_cats = {"High-High", "Low-Low", "High-Low", "Low-High"}
    is_sig = sc["lisa_cluster_p05"].isin(sig_cats)

    # Draw non-significant first (soft slate), then significant clusters bold
    ns = sc[~is_sig]
    if len(ns):
        ax_a.scatter(
            ns["z_ebi"], ns["lag_z_ebi"],
            s=sizes[~is_sig.to_numpy()],
            c="#94A3B8", alpha=0.45, edgecolors="white", linewidths=0.5,
            label=f"Not sig. / low n ({len(ns)})", zorder=2,
        )
    for cat in ("High-High", "Low-High", "High-Low", "Low-Low"):
        part = sc[sc["lisa_cluster_p05"] == cat]
        if len(part):
            part_sizes = np.clip(np.sqrt(part["firms_in_sample"].to_numpy(float)) * 18.0, 28.0, 340.0)
            ax_a.scatter(
                part["z_ebi"], part["lag_z_ebi"],
                s=part_sizes,
                c=cluster_colors.get(cat, "#DC2626"),
                alpha=0.90, edgecolors="#0F172A", linewidths=0.85,
                label=f"{cat} p<0.05 ({len(part)})", zorder=4,
            )

    ax_a.axhline(0, color="#64748B", lw=0.85, ls="--")
    ax_a.axvline(0, color="#64748B", lw=0.85, ls="--")
    xs = np.linspace(z.min() - 0.3, z.max() + 0.4, 100)
    ax_a.plot(xs, float(primary_global["i"]) * xs, color="#DC2626", lw=2.0, label=f"Slope I = {primary_global['i']:.3f}")
    xlim = (float(z.min()) - 0.45, float(z.max()) + 0.85)
    ylim = (float(wz.min()) - 0.35, float(wz.max()) + 0.55)
    ax_a.set_xlim(*xlim)
    ax_a.set_ylim(*ylim)

    # Quadrant percentage annotations in corners
    n_tot = len(sc)
    q_counts = {
        "HH": int(((z >= 0) & (wz >= 0)).sum()),
        "LH": int(((z < 0) & (wz >= 0)).sum()),
        "LL": int(((z < 0) & (wz < 0)).sum()),
        "HL": int(((z >= 0) & (wz < 0)).sum()),
    }
    ax_a.text(xlim[1] - 0.08, ylim[1] - 0.06, f"Q1 HH: {q_counts['HH']}/{n_tot} ({q_counts['HH']/n_tot*100:.0f}%)",
              ha="right", va="top", fontsize=7.8, color="#991B1B", fontweight="bold")
    ax_a.text(xlim[0] + 0.08, ylim[1] - 0.06, f"Q2 LH: {q_counts['LH']}/{n_tot} ({q_counts['LH']/n_tot*100:.0f}%)",
              ha="left", va="top", fontsize=7.8, color="#5B21B6", fontweight="bold")
    ax_a.text(xlim[0] + 0.08, ylim[0] + 0.06, f"Q3 LL: {q_counts['LL']}/{n_tot} ({q_counts['LL']/n_tot*100:.0f}%)",
              ha="left", va="bottom", fontsize=7.8, color="#1E40AF", fontweight="bold")
    ax_a.text(xlim[1] - 0.08, ylim[0] + 0.06, f"Q4 HL: {q_counts['HL']}/{n_tot} ({q_counts['HL']/n_tot*100:.0f}%)",
              ha="right", va="bottom", fontsize=7.8, color="#B45309", fontweight="bold")

    highlight = {"Copenhagen", "Frederiksberg", "Ballerup", "Herlev", "Aarhus", "Odense", "Aalborg", "Vejle"}
    hl_pts = [
        (r.kommune_name, float(r.z_ebi), float(r.lag_z_ebi))
        for r in sc[sc["kommune_name"].isin(highlight)].itertuples()
    ]
    annotate_repelled(ax_a, hl_pts, min_dy_frac=0.065, fontsize=8.0)
    ax_a.set_xlabel("EB-standardised AI share (z) — bubble size ∝ √(sampled firms)")
    ax_a.set_ylabel("Spatial lag (W z)")
    ax_a.set_title(f"A. EB-Rate Moran Scatterplot ({primary_clf}, islands)", fontweight="bold", fontsize=10.8)
    ax_a.legend(frameon=True, facecolor="white", framealpha=0.88, fontsize=7.6, loc="lower left", bbox_to_anchor=(0.01, 0.12))
    ax_a.grid(linestyle="--", alpha=0.35)

    # --- Panel B: Permutation Null ---
    ax_b = axes[0, 1]
    ax_b.hist(null_sim, bins=60, color="#93C5FD", edgecolor=PROJECT_PALETTE["bge"], alpha=0.82, density=True)
    ax_b.axvline(float(primary_global["expected_i"]), color="#475569", ls="--", lw=1.4,
                 label=f"E[I] = {primary_global['expected_i']:.4f}")
    ax_b.axvline(
        float(primary_global["i"]), color="#DC2626", lw=2.3,
        label=(
            f"Observed I = {primary_global['i']:.4f}\n"
            f"z = {primary_global['z_sim']:.2f}, {format_perm_p(float(primary_global['p_sim']), int(primary_global['permutations']))}"
        ),
    )
    ax_b.set_xlabel("Permuted Global Moran's I")
    ax_b.set_ylabel("Density")
    ax_b.set_title(f"B. Permutation Null ({int(primary_global['permutations']):,} Permutations)", fontweight="bold", fontsize=10.8)
    ax_b.legend(frameon=False, fontsize=8.8)
    ax_b.grid(linestyle="--", alpha=0.35)

    # --- Panel C: Correlogram ---
    ax_c = axes[1, 0]
    plot_correlogram_with_envelope(ax_c, corr_sub)

    # --- Panel D: Weight-Scheme & Specification Forest Comparison ---
    ax_d = axes[1, 1]
    labels_d = [r[0] for r in spec_rows]
    vals_d = [float(r[1]) for r in spec_rows]
    ps_d = [float(r[2]) for r in spec_rows]
    cols_d = ["#B91C1C" if p < 0.05 else ("#F59E0B" if p < 0.10 else "#94A3B8") for p in ps_d]
    bars = ax_d.barh(labels_d, vals_d, color=cols_d, edgecolor="#1E293B", linewidth=0.6)
    ax_d.axvline(0, color="#0F172A", lw=0.9)
    for bar, v, p in zip(bars, vals_d, ps_d):
        off = 0.007 if v >= 0 else -0.007
        ha = "left" if v >= 0 else "right"
        ax_d.text(v + off, bar.get_y() + bar.get_height() / 2, f"I={v:.3f} (p={p:.4f})", va="center", ha=ha, fontsize=8.1)
    ax_d.invert_yaxis()
    ax_d.set_xlim(min(0.0, min(vals_d)) - 0.05, max(vals_d) + 0.13)
    ax_d.set_xlabel("Global Moran's I (red: p < 0.05 | amber: p < 0.10 | grey: n.s.)")
    ax_d.set_title("D. Weight Schemes, Continuous BGE & n ≥ 3 Sensitivity", fontweight="bold", fontsize=10.8)
    ax_d.grid(axis="x", linestyle="--", alpha=0.35)

    for ax in axes.ravel():
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    plt.tight_layout()
    if out_path is not None:
        plt.savefig(out_path, dpi=200)
        plt.close(fig)
    return fig


def export_interactive_spatial_map(
    geoms_all: gpd.GeoDataFrame,
    mun_df: pd.DataFrame,
    primary_local: pd.DataFrame,
    *,
    primary_clf: str,
    out_html: Any,
    bge_cont_local: pd.DataFrame | None = None,
) -> Any:
    """Export a self-contained interactive Plotly choropleth with layer switcher and hover stats."""
    import json as _json
    from pathlib import Path as _Path
    import plotly.graph_objects as go

    df = mun_df.copy()
    df["kommune_code"] = df["kommune_code"].astype(str).str.zfill(3)
    loc = primary_local[
        ["kommune_code", "lisa_i", "lisa_quadrant", "lisa_p_sim", "lisa_cluster_p05", "gi_z", "gi_p_sim", "gi_cluster_p05"]
    ].copy()
    loc["kommune_code"] = loc["kommune_code"].astype(str).str.zfill(3)
    df = df.merge(loc, on="kommune_code", how="left")

    if bge_cont_local is not None and len(bge_cont_local):
        bc = bge_cont_local[["kommune_code", "cont_lisa_i", "cont_lisa_p_sim", "cont_lisa_cluster_p05"]].copy()
        bc["kommune_code"] = bc["kommune_code"].astype(str).str.zfill(3)
        df = df.merge(bc, on="kommune_code", how="left")

    # Build lightweight WGS84 GeoJSON (simplified for snappy browser rendering)
    g_wgs = geoms_all[["kommune_code", "geometry"]].copy()
    g_wgs["geometry"] = g_wgs.geometry.simplify(250.0, preserve_topology=True)
    g_wgs = g_wgs.to_crs("EPSG:4326")
    geojson = _json.loads(g_wgs.to_json())
    for feat in geojson["features"]:
        feat["id"] = str(feat["properties"]["kommune_code"]).zfill(3)

    # Construct rich hover text per municipality
    hover_texts: list[str] = []
    for r in df.itertuples():
        n_samp = int(getattr(r, "firms_in_sample", 0) or 0)
        bge_n = getattr(r, "ai_firms_bge_ge1", np.nan)
        gem_n = getattr(r, "ai_firms_gemini_ge1", np.nan)
        raw_s = getattr(r, f"share_raw_{primary_clf}", np.nan)
        eb_s = getattr(r, f"share_eb_{primary_clf}", np.nan)
        prob_m = getattr(r, "bge_prob_mean", np.nan)
        lq_p = getattr(r, f"lq_{primary_clf}", np.nan)
        lisa_c = getattr(r, "lisa_cluster_p05", "No sampled firms")
        lisa_q = getattr(r, "lisa_quadrant", "—")
        lisa_p = getattr(r, "lisa_p_sim", np.nan)
        gi_z = getattr(r, "gi_z", np.nan)
        gi_c = getattr(r, "gi_cluster_p05", "No sampled firms")
        dst_g = getattr(r, "dst_kommune_group", "")
        lines = [
            f"<b>{r.kommune_name}</b> ({r.kommune_code}) — {getattr(r, 'region_name', '')}",
            f"Tier: {getattr(r, 'location_tier', '')} | {dst_g}",
            f"Sampled firms: <b>{n_samp}</b> | DST enterprises: {int(getattr(r, 'total_enterprises_dst_2024', 0) or 0):,}",
        ]
        if n_samp > 0:
            lines.append(
                f"AI firms — BGE: <b>{int(bge_n) if pd.notna(bge_n) else 0}</b>"
                + (f" | Gemini: <b>{int(gem_n)}</b>" if pd.notna(gem_n) else "")
            )
            if pd.notna(raw_s):
                lines.append(f"{primary_clf} share: raw <b>{raw_s*100:.1f}%</b> | EB <b>{eb_s*100:.1f}%</b>")
            if pd.notna(prob_m):
                lines.append(f"Mean BGE-M3 probability: <b>{prob_m:.3f}</b>")
            if pd.notna(lq_p):
                lines.append(f"GF12 Location Quotient ({primary_clf}): <b>{lq_p:.2f}</b>")
            if pd.notna(lisa_p):
                lines.append(f"LISA: <b>{lisa_c}</b> (quad={lisa_q}, p={lisa_p:.4f})")
            if pd.notna(gi_z):
                lines.append(f"Getis-Ord Gi*: <b>{gi_c}</b> (z={gi_z:+.2f})")
        else:
            lines.append("<i>No sampled firms in municipality (missing)</i>")
        hover_texts.append("<br>".join(lines))

    layers: list[tuple[str, pd.Series, str, float | None, float | None, float | None, str]] = [
        (
            f"EB AI Share % ({primary_clf})",
            df[f"share_eb_{primary_clf}"] * 100.0,
            "YlOrRd", None, None, None, "EB AI share (%)",
        ),
        (
            f"Getis-Ord Gi* z-score ({primary_clf})",
            df["gi_z"],
            "RdBu_r", -3.0, 3.0, 0.0, "Gi* z-score",
        ),
        (
            f"Local Moran's I ({primary_clf})",
            df["lisa_i"],
            "RdBu_r", -2.0, 2.0, 0.0, "Local Moran's I",
        ),
    ]
    if "bge_prob_mean" in df.columns and df["bge_prob_mean"].notna().any():
        layers.insert(
            1,
            (
                "Continuous Mean BGE-M3 Probability",
                df["bge_prob_mean"],
                "Viridis", 0.0, 0.85, None, "Mean BGE-M3 p",
            ),
        )
    if f"lq_{primary_clf}" in df.columns and df[f"lq_{primary_clf}"].notna().any():
        layers.append(
            (
                f"GF12 Location Quotient ({primary_clf})",
                df[f"lq_{primary_clf}"].clip(upper=5.5),
                "RdBu_r", 0.0, 5.5, 1.0, "LQ (parity = 1.0)",
            )
        )
    if "lq_gemini_ge1" in df.columns and primary_clf != "gemini_ge1":
        layers.append(
            (
                "GF12 Location Quotient (gemini_ge1)",
                df["lq_gemini_ge1"].clip(upper=5.5),
                "RdBu_r", 0.0, 5.5, 1.0, "LQ (parity = 1.0)",
            )
        )

    fig = go.Figure()
    for idx, (lbl, series, cscale, zmin, zmax, zmid, cbar_title) in enumerate(layers):
        fig.add_trace(
            go.Choropleth(
                geojson=geojson,
                locations=df["kommune_code"],
                z=series,
                colorscale=cscale,
                zmin=zmin,
                zmax=zmax,
                zmid=zmid,
                marker_line_color="#475569",
                marker_line_width=0.6,
                colorbar_title=cbar_title,
                text=hover_texts,
                hovertemplate="%{text}<extra></extra>",
                visible=(idx == 0),
                name=lbl,
            )
        )

    buttons = [
        {
            "label": lbl,
            "method": "update",
            "args": [
                {"visible": [i == idx for i in range(len(layers))]},
                {"title": f"Denmark AI-Marketing Spatial Explorer — {lbl}"},
            ],
        }
        for idx, (lbl, *_rest) in enumerate(layers)
    ]
    fig.update_geos(
        fitbounds="locations",
        visible=False,
        projection_type="mercator",
    )
    fig.update_layout(
        title=f"Denmark AI-Marketing Spatial Explorer — {layers[0][0]}",
        updatemenus=[
            {
                "buttons": buttons,
                "direction": "down",
                "x": 0.01,
                "y": 0.99,
                "xanchor": "left",
                "yanchor": "top",
                "bgcolor": "white",
                "bordercolor": "#CBD5E1",
            }
        ],
        margin={"r": 10, "t": 55, "l": 10, "b": 10},
        height=720,
    )
    out_path = _Path(out_html)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.write_html(str(out_path), include_plotlyjs="cdn")
    return out_path
