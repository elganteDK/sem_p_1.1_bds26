"""Spatial weights for Danish municipalities (Run 2 spatial autocorrelation).

All weights are built with ``geopandas`` + ``libpysal`` in a projected CRS
(ETRS89 / UTM 32N, EPSG:25832) so that distances are in metres.

Weight sets
-----------
``queen``    Fuzzy queen contiguity (polygons buffered by ``buffer_m``) so that
             tiny digitisation gaps do not break shared borders. Islands and
             disconnected land masses stay disconnected (isolates are attached
             to their nearest neighbour only as a last resort and reported).
``islands``  Queen contiguity + curated ferry / bridge links from
             ``data/external/island_links.csv`` (Bornholm, Samsø, Læsø, Fanø,
             Ærø, Langeland, Morsø, Great/Little Belt, Falster–Zealand).
``knn6``     6 nearest neighbours by polygon centroid.
``dist40``   Binary distance band (40 km between centroids, about commuting
             scale); isolates beyond 40 km are attached to their nearest
             neighbour.

Weights are always built on the *analysis subset* of municipalities, so
municipalities without data are dropped before contiguity is computed rather
than being entered as zeros.
"""
from __future__ import annotations

import csv
import warnings
from pathlib import Path
from typing import Any

import geopandas as gpd
import numpy as np
from libpysal import weights as lw

PROJECTED_CRS = "EPSG:25832"
DEFAULT_ISLAND_LINKS = Path("data/external/island_links.csv")
WEIGHT_SETS = ("queen", "islands", "idw40", "knn6", "dist40")


def load_municipality_geometries(
    geojson_path: Path, municipality_codes: list[str] | None = None
) -> gpd.GeoDataFrame:
    """Load, repair, dissolve (one row per KOMKODE) and project municipality polygons."""
    gdf = gpd.read_file(geojson_path)
    gdf["kommune_code"] = (
        gdf["KOMKODE"].astype(str).str.strip().str.lstrip("0").str.zfill(3)
    )
    if gdf.crs is None:
        gdf = gdf.set_crs("EPSG:4326")
    gdf = gdf.to_crs(PROJECTED_CRS)
    gdf["geometry"] = gdf.geometry.make_valid()
    gdf = gdf[["kommune_code", "geometry"]].dissolve("kommune_code", as_index=False)
    if municipality_codes is not None:
        codes = [str(code).zfill(3) for code in municipality_codes]
        missing = sorted(set(codes) - set(gdf["kommune_code"]))
        if missing:
            raise ValueError(f"Missing GeoJSON geometry for municipality codes: {missing}")
        gdf = gdf.set_index("kommune_code").loc[codes].reset_index()
    gdf["area_km2"] = gdf.geometry.area / 1e6
    centroids = gdf.geometry.centroid
    gdf["cx"] = centroids.x
    gdf["cy"] = centroids.y
    return gdf.reset_index(drop=True)


def load_island_links(path: Path = DEFAULT_ISLAND_LINKS) -> list[tuple[str, str, str]]:
    if not Path(path).exists():
        return []
    with Path(path).open("r", encoding="utf-8-sig", newline="") as handle:
        return [
            (
                str(row["from_code"]).zfill(3),
                str(row["to_code"]).zfill(3),
                row.get("link_type", ""),
            )
            for row in csv.DictReader(handle)
        ]


def _from_neighbors(neighbors: dict[str, set[str]], ids: list[str]) -> lw.W:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return lw.W(
            {code: sorted(neighbors[code]) for code in ids},
            id_order=ids,
            silence_warnings=True,
        )


def _nearest_neighbor(gdf: gpd.GeoDataFrame, position: int, exclude: set[int]) -> int:
    xy = gdf[["cx", "cy"]].to_numpy()
    distances = np.hypot(*(xy - xy[position]).T)
    distances[list(exclude | {position})] = np.inf
    return int(np.argmin(distances))


def _attach_isolates(
    neighbors: dict[str, set[str]], gdf: gpd.GeoDataFrame, ids: list[str]
) -> dict[str, str]:
    """Attach any remaining isolate to its nearest centroid (symmetric) and report it."""
    fallbacks: dict[str, str] = {}
    for position, code in enumerate(ids):
        if not neighbors[code]:
            nearest = ids[_nearest_neighbor(gdf, position, set())]
            neighbors[code].add(nearest)
            neighbors[nearest].add(code)
            fallbacks[code] = nearest
    return fallbacks


def _queen_neighbors(gdf: gpd.GeoDataFrame, ids: list[str], buffer_m: float) -> dict[str, set[str]]:
    buffered = gdf.geometry.buffer(buffer_m)
    tree = buffered.sindex
    neighbors: dict[str, set[str]] = {code: set() for code in ids}
    left, right = tree.query(buffered, predicate="intersects")
    for i, j in zip(left, right):
        if i != j:
            neighbors[ids[i]].add(ids[j])
            neighbors[ids[j]].add(ids[i])
    return neighbors


def build_weight_sets(
    gdf: gpd.GeoDataFrame,
    *,
    island_links_path: Path = DEFAULT_ISLAND_LINKS,
    buffer_m: float = 100.0,
    knn_k: int = 6,
    distance_km: float = 40.0,
) -> tuple[dict[str, lw.W], dict[str, Any]]:
    """Return row-standardised weight sets and diagnostics for ``gdf`` (row order = id order)."""
    ids = gdf["kommune_code"].tolist()
    id_set = set(ids)
    diagnostics: dict[str, Any] = {}
    result: dict[str, lw.W] = {}

    queen = _queen_neighbors(gdf, ids, buffer_m)
    queen_raw_islands = [code for code in ids if not queen[code]]

    links = [
        (a, b, kind) for a, b, kind in load_island_links(island_links_path)
        if a in id_set and b in id_set
    ]
    islands = {code: set(values) for code, values in queen.items()}
    for a, b, _ in links:
        islands[a].add(b)
        islands[b].add(a)

    queen_fallbacks = _attach_isolates(queen, gdf, ids)
    islands_fallbacks = _attach_isolates(islands, gdf, ids)
    result["queen"] = _from_neighbors(queen, ids)
    result["islands"] = _from_neighbors(islands, ids)

    k = min(knn_k, len(ids) - 1)
    xy = gdf[["cx", "cy"]].to_numpy()
    distance = np.hypot(xy[:, None, 0] - xy[None, :, 0], xy[:, None, 1] - xy[None, :, 1])
    np.fill_diagonal(distance, np.inf)
    knn = {code: set() for code in ids}
    for position, code in enumerate(ids):
        for other in np.argsort(distance[position])[:k]:
            knn[code].add(ids[other])
            knn[ids[other]].add(code)  # symmetrise
    result["knn6"] = _from_neighbors(knn, ids)

    band = {code: set() for code in ids}
    for i, j in zip(*np.where(distance <= distance_km * 1000.0)):
        band[ids[i]].add(ids[j])
    dist_fallbacks = _attach_isolates(band, gdf, ids)
    result["dist40"] = _from_neighbors(band, ids)

    # Inverse-distance decay (1 / d_km) within distance_km, preserving commuting scale
    # while weighting nearby metro neighbours more strongly than distant edges.
    idw_nbrs: dict[str, list[str]] = {}
    idw_wts: dict[str, list[float]] = {}
    idw_fallbacks: dict[str, str] = {}
    dist_km = distance / 1000.0
    for position, code in enumerate(ids):
        nbr_indices = np.flatnonzero(dist_km[position] <= distance_km)
        if len(nbr_indices) == 0:
            nearest_idx = int(np.argmin(dist_km[position]))
            nearest_code = ids[nearest_idx]
            idw_nbrs[code] = [nearest_code]
            idw_wts[code] = [1.0 / max(float(dist_km[position, nearest_idx]), 1.0)]
            idw_fallbacks[code] = nearest_code
        else:
            idw_nbrs[code] = [ids[j] for j in nbr_indices]
            idw_wts[code] = [1.0 / max(float(dist_km[position, j]), 1.0) for j in nbr_indices]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result["idw40"] = lw.W(idw_nbrs, idw_wts, id_order=ids, silence_warnings=True)

    for name, weights in result.items():
        weights.transform = "r"
        cardinalities = np.array([weights.cardinalities[code] for code in ids])
        diagnostics[name] = {
            "n": int(weights.n),
            "mean_neighbors": round(float(cardinalities.mean()), 3),
            "min_neighbors": int(cardinalities.min()),
            "max_neighbors": int(cardinalities.max()),
            "n_single_neighbor": int((cardinalities == 1).sum()),
            "n_components": int(weights.n_components),
        }
    diagnostics["queen"]["raw_islands_before_fallback"] = queen_raw_islands
    diagnostics["queen"]["nearest_neighbor_fallbacks"] = queen_fallbacks
    diagnostics["islands"]["curated_links_used"] = [
        {"from": a, "to": b, "type": kind} for a, b, kind in links
    ]
    diagnostics["islands"]["nearest_neighbor_fallbacks"] = islands_fallbacks
    diagnostics["dist40"]["nearest_neighbor_fallbacks"] = dist_fallbacks
    diagnostics["idw40"]["nearest_neighbor_fallbacks"] = idw_fallbacks
    diagnostics["parameters"] = {
        "crs": PROJECTED_CRS,
        "queen_buffer_m": buffer_m,
        "knn_k": k,
        "distance_band_km": distance_km,
        "transform": "row-standardised",
    }
    return result, diagnostics


def distance_ring_weights(
    gdf: gpd.GeoDataFrame, lower_km: float, upper_km: float
) -> lw.W:
    """Binary ring weights (lower, upper] km for a Moran correlogram (islands allowed)."""
    ids = gdf["kommune_code"].tolist()
    xy = gdf[["cx", "cy"]].to_numpy()
    distance = np.hypot(xy[:, None, 0] - xy[None, :, 0], xy[:, None, 1] - xy[None, :, 1]) / 1000.0
    np.fill_diagonal(distance, np.nan)
    mask = (distance > lower_km) & (distance <= upper_km)
    neighbors = {ids[i]: {ids[j] for j in np.flatnonzero(mask[i])} for i in range(len(ids))}
    weights = _from_neighbors(neighbors, ids)
    weights.transform = "r"
    return weights
