from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import PatchCollection
from matplotlib.colors import Colormap, Normalize, TwoSlopeNorm
from matplotlib.patches import Polygon, Rectangle


# Unified project-wide color system across all 6 Run 2 notebooks
PROJECT_PALETTE: dict[str, str] = {
    # Models
    "tfidf": "#64748B",
    "bge": "#2563EB",
    "gemini": "#059669",
    "gemma4": "#D97706",
    "cascade": "#7C3AED",
    # Location tiers (v1 & binary metro)
    "urban": "#1E3A8A",
    "peripheral": "#0D9488",
    # Official Statistics Denmark 5-tier Kommunegrupper
    "hovedstadskommuner": "#1E3A8A",
    "storbykommuner": "#2563EB",
    "provinsbykommuner": "#0D9488",
    "oplandskommuner": "#F59E0B",
    "landkommuner": "#94A3B8",
}

BORNHOLM_CODES = {"400", "411"}
# WGS84 bounding boxes for pure-matplotlib GeoJSON renderer
MAIN_DK_LON = (8.00, 13.75)
MAIN_DK_LAT = (54.50, 57.82)
CPH_ZOOM_LON = (12.22, 12.69)
CPH_ZOOM_LAT = (55.56, 55.87)
BORNHOLM_LON = (14.64, 15.20)
BORNHOLM_LAT = (54.96, 55.33)


def _iter_rings(geometry: dict):
    gtype = geometry.get("type")
    coords = geometry.get("coordinates", [])
    if gtype == "Polygon":
        for ring in coords[:1]:
            yield ring
    elif gtype == "MultiPolygon":
        for poly in coords:
            if poly:
                yield poly[0]


def _build_kommune_collection(
    features: list[dict],
    values_by_kommune_code: dict[str, float | None],
    *,
    cm: Colormap,
    norm: Normalize,
    missing_color: str,
    edge_color: str,
    edge_width: float,
    include_codes: set[str] | None = None,
    exclude_codes: set[str] | None = None,
    hatched_codes: set[str] | None = None,
) -> tuple[PatchCollection, list[Polygon]]:
    patches: list[Polygon] = []
    face_colors: list = []
    hatch_patches: list[Polygon] = []
    hatched_set = hatched_codes or set()

    for feat in features:
        props = feat.get("properties", {})
        raw_code = str(props.get("KOMKODE", "")).strip()
        code3 = raw_code.lstrip("0").zfill(3) if raw_code else ""
        if include_codes is not None and code3 not in include_codes:
            continue
        if exclude_codes is not None and code3 in exclude_codes:
            continue
        val = values_by_kommune_code.get(code3)
        color = missing_color if val is None else cm(norm(float(val)))
        for ring in _iter_rings(feat.get("geometry", {})):
            xy = np.asarray(ring, dtype=float)
            if xy.shape[0] >= 3 and xy.shape[1] >= 2:
                poly = Polygon(xy[:, :2], closed=True)
                patches.append(poly)
                face_colors.append(color)
                if code3 in hatched_set and val is not None:
                    hatch_patches.append(Polygon(xy[:, :2], closed=True))

    col = PatchCollection(
        patches,
        facecolors=face_colors,
        edgecolors=edge_color,
        linewidths=edge_width,
        zorder=2,
    )
    return col, hatch_patches


def plot_denmark_choropleth(
    ax,
    geojson_path: str | Path,
    values_by_kommune_code: dict[str, float | None],
    *,
    cmap: str | Colormap = "RdBu_r",
    vmin: float | None = None,
    vmax: float | None = None,
    vcenter: float | None = None,
    missing_color: str = "#E2E8F0",
    edge_color: str = "#64748B",
    edge_width: float = 0.38,
    colorbar_label: str = "",
    title: str = "",
    norm: Normalize | None = None,
    point_overlay: list[tuple[float, float, float, str]] | None = None,
    hatched_codes: Iterable[str] | None = None,
    cph_inset: bool = True,
    bornholm_inset: bool = True,
):
    """Draw an aspect-corrected Denmark municipality choropleth with Greater CPH & Bornholm insets."""
    geo = json.loads(Path(geojson_path).read_text(encoding="utf-8"))
    features = geo.get("features", [])
    cm = plt.get_cmap(cmap) if isinstance(cmap, str) else cmap
    hatch_set = {str(c).zfill(3) for c in (hatched_codes or ())}

    numeric_vals = [float(v) for v in values_by_kommune_code.values() if v is not None]
    if norm is None:
        lo = float(min(numeric_vals)) if vmin is None and numeric_vals else (0.0 if vmin is None else float(vmin))
        hi = float(max(numeric_vals)) if vmax is None and numeric_vals else (1.0 if vmax is None else float(vmax))
        if vcenter is not None and lo < vcenter < hi:
            norm = TwoSlopeNorm(vmin=lo, vcenter=float(vcenter), vmax=hi)
        else:
            norm = Normalize(vmin=lo, vmax=max(hi, lo + 1e-6))

    exclude = BORNHOLM_CODES if bornholm_inset else None
    main_col, main_hatch = _build_kommune_collection(
        features,
        values_by_kommune_code,
        cm=cm,
        norm=norm,
        missing_color=missing_color,
        edge_color=edge_color,
        edge_width=edge_width,
        exclude_codes=exclude,
        hatched_codes=hatch_set,
    )
    ax.add_collection(main_col)
    for hp in main_hatch:
        hp.set_facecolor("none")
        hp.set_edgecolor("#334155")
        hp.set_linewidth(0.2)
        hp.set_hatch("///")
        hp.set_alpha(0.55)
        hp.set_zorder(3)
        ax.add_patch(hp)

    aspect = 1.0 / np.cos(np.radians(56.0))
    if bornholm_inset or cph_inset:
        ax.set_xlim(*MAIN_DK_LON)
        ax.set_ylim(*MAIN_DK_LAT)
    else:
        ax.set_xlim(7.9, 15.35)
        ax.set_ylim(54.45, 57.85)
    ax.set_aspect(aspect)
    ax.set_facecolor("#F8FAFC")
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_color("#CBD5E1")
        spine.set_linewidth(0.8)

    if point_overlay:
        lons = [p[0] for p in point_overlay]
        lats = [p[1] for p in point_overlay]
        sizes = [p[2] for p in point_overlay]
        cols = [p[3] for p in point_overlay]
        ax.scatter(
            lons, lats, s=sizes, c=cols, alpha=0.72,
            edgecolors="white", linewidths=0.6, zorder=4,
        )

    # Greater Copenhagen zoom inset in empty Kattegat quadrant
    if cph_inset:
        rect = Rectangle(
            (CPH_ZOOM_LON[0], CPH_ZOOM_LAT[0]),
            CPH_ZOOM_LON[1] - CPH_ZOOM_LON[0],
            CPH_ZOOM_LAT[1] - CPH_ZOOM_LAT[0],
            fill=False, edgecolor="#0F172A", linewidth=0.9, linestyle="--", zorder=5,
        )
        ax.add_patch(rect)
        ax_cph = ax.inset_axes([0.60, 0.53, 0.38, 0.44])
        cph_col, cph_hatch = _build_kommune_collection(
            features,
            values_by_kommune_code,
            cm=cm,
            norm=norm,
            missing_color=missing_color,
            edge_color="#334155",
            edge_width=0.5,
            exclude_codes=BORNHOLM_CODES,
            hatched_codes=hatch_set,
        )
        ax_cph.add_collection(cph_col)
        for hp in cph_hatch:
            hp.set_facecolor("none")
            hp.set_edgecolor("#334155")
            hp.set_linewidth(0.25)
            hp.set_hatch("///")
            hp.set_zorder(3)
            ax_cph.add_patch(hp)
        ax_cph.set_xlim(*CPH_ZOOM_LON)
        ax_cph.set_ylim(*CPH_ZOOM_LAT)
        ax_cph.set_aspect(aspect)
        ax_cph.set_facecolor("#F8FAFC")
        ax_cph.set_xticks([])
        ax_cph.set_yticks([])
        ax_cph.set_title("Greater Copenhagen", fontsize=8.5, fontweight="bold", pad=2, color="#0F172A")
        for sp in ax_cph.spines.values():
            sp.set_edgecolor("#475569")
            sp.set_linewidth(0.9)

    # Bornholm framed corner inset
    if bornholm_inset:
        ax_bh = ax.inset_axes([0.78, 0.03, 0.20, 0.23])
        bh_col, bh_hatch = _build_kommune_collection(
            features,
            values_by_kommune_code,
            cm=cm,
            norm=norm,
            missing_color=missing_color,
            edge_color=edge_color,
            edge_width=0.45,
            include_codes=BORNHOLM_CODES,
            hatched_codes=hatch_set,
        )
        ax_bh.add_collection(bh_col)
        for hp in bh_hatch:
            hp.set_facecolor("none")
            hp.set_edgecolor("#334155")
            hp.set_linewidth(0.25)
            hp.set_hatch("///")
            hp.set_zorder(3)
            ax_bh.add_patch(hp)
        ax_bh.set_xlim(*BORNHOLM_LON)
        ax_bh.set_ylim(*BORNHOLM_LAT)
        ax_bh.set_aspect(aspect)
        ax_bh.set_facecolor("#F8FAFC")
        ax_bh.set_xticks([])
        ax_bh.set_yticks([])
        ax_bh.set_title("Bornholm", fontsize=7.8, color="#334155", pad=1.5)
        for sp in ax_bh.spines.values():
            sp.set_edgecolor("#94A3B8")
            sp.set_linewidth(0.8)

    sm = plt.cm.ScalarMappable(cmap=cm, norm=norm)
    sm.set_array([])
    cbar = plt.colorbar(sm, ax=ax, fraction=0.036, pad=0.02, shrink=0.84)
    if colorbar_label:
        cbar.set_label(colorbar_label, fontsize=10, color="#1E293B")
    cbar.ax.tick_params(labelsize=9)

    if title:
        ax.set_title(title, fontsize=12, fontweight="bold", pad=10, color="#0F172A")
    return sm
