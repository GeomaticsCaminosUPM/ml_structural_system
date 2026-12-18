"""Class prior correction of predicted probabilities.

A model trained on one class distribution can be applied to an area with a
different one. Given the class shares of the area, and optionally of
sub-areas drawn as polygons, the probabilities are corrected with

    p_adj(c) proportional to p(c) * prior_target(c) / prior_train(c)

and renormalised. Without shares, the target prior can be estimated from the
predictions with the EM algorithm of Saerens et al. (2002).

Each building uses the prior of the smallest polygon that contains its
centroid, else the prior of the whole area, else no correction.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import geopandas as gpd
import numpy as np
import shapely
from shapely.geometry import shape

from .exceptions import ConfigError

logger = logging.getLogger(__name__)

PRIOR_FLOOR = 1e-3
SUM_TOLERANCE = 0.02


def load_priors_spec(spec: Any) -> dict[str, Any] | None:
    """Return a priors spec dict from a dict, or a YAML or JSON file path. None stays None."""
    if spec is None or isinstance(spec, dict):
        return spec
    import yaml

    path = Path(spec)
    if not path.exists():
        raise ConfigError(f"Priors file does not exist: {path}")
    data = yaml.safe_load(path.read_text())  # JSON is valid YAML
    if not isinstance(data, dict):
        raise ConfigError(f"Priors file {path} must hold a mapping with 'area' and/or 'polygons'.")
    if isinstance(data.get("polygons"), str) and not Path(data["polygons"]).is_absolute():
        data["polygons"] = str((path.parent / data["polygons"]).resolve())
    return data


def training_shares(y: Any, n_classes: int) -> np.ndarray:
    """Class shares of the training labels (integer codes), as an array over class codes."""
    counts = np.bincount(np.asarray(y, dtype=int), minlength=n_classes).astype(float)
    return counts / counts.sum()


def normalize_shares(
    shares: dict[str, float], class_names: list[str], where: str, floor: float = PRIOR_FLOOR
) -> np.ndarray:
    """Validate class shares and return them as an array in class order.

    Shares must be non-negative class names that exist and must sum to 1
    within 0.02. Classes that are missing or zero get ``floor`` and the
    shares are renormalised, with a warning.

    Raises:
        ConfigError: On unknown class names, negative or non-numeric values, or a
            sum that is not about 1.
    """
    unknown = sorted(set(map(str, shares)) - set(class_names))
    if unknown:
        raise ConfigError(f"Priors for {where}: unknown class(es) {unknown}. Classes are {class_names}.")
    try:
        values = {str(k): float(v) for k, v in shares.items()}
    except (TypeError, ValueError) as exc:
        raise ConfigError(f"Priors for {where}: shares must be numbers.") from exc
    if any(v < 0 or not np.isfinite(v) for v in values.values()):
        raise ConfigError(f"Priors for {where}: shares must be finite and not negative.")
    total = sum(values.values())
    if abs(total - 1.0) > SUM_TOLERANCE:
        raise ConfigError(f"Priors for {where}: shares sum to {total:.3f}, expected about 1.")
    arr = np.array([values.get(c, 0.0) for c in class_names])
    low = [c for c, v in zip(class_names, arr) if v < floor]
    if low:
        logger.warning(
            "Priors for %s: class(es) %s have no share or less than %g. They get a floor of %g and "
            "the shares are renormalised.", where, low, floor, floor,
        )
        arr = np.maximum(arr, floor)
    return arr / arr.sum()


def _polygon_table(spec: Any, polygons_crs: Any, data_crs: Any) -> tuple[list[Any], list[dict[str, float]] | None, gpd.GeoDataFrame | None]:
    """Return a GeoDataFrame of polygons in the data CRS and the per-polygon share dicts."""
    if isinstance(spec, (str, Path)):
        gdf = gpd.read_file(spec)
        source = str(spec)
    elif isinstance(spec, gpd.GeoDataFrame):
        gdf, source = spec.copy(), "polygons"
    else:
        geoms, shares = [], []
        for i, item in enumerate(spec):
            if not isinstance(item, dict) or "geometry" not in item or "shares" not in item:
                raise ConfigError(f"Polygon {i} needs 'geometry' and 'shares'.")
            g = item["geometry"]
            geoms.append(shape(g) if isinstance(g, dict) else g)
            shares.append(item["shares"])
        crs = polygons_crs or data_crs
        if polygons_crs is None:
            logger.warning("Polygons have no CRS, assuming the CRS of the buildings.")
        gdf = gpd.GeoDataFrame({"geometry": geoms}, crs=crs)
        return shares, None, gdf.to_crs(data_crs)
    if gdf.crs is None:
        if polygons_crs is None:
            raise ConfigError(f"{source} has no CRS. Set polygons_crs.")
        gdf = gdf.set_crs(polygons_crs)
    return [], None, gdf.to_crs(data_crs)


def build_targets(
    spec: dict[str, Any], gdf: gpd.GeoDataFrame, class_names: list[str]
) -> np.ndarray:
    """Return the target prior of every building, shape ``(n, n_classes)``.

    Rows of buildings with no prior (outside every polygon, and no whole-area
    prior) are NaN.

    Args:
        spec: Dict with ``area`` (class shares), ``polygons`` (a file path, a
            GeoDataFrame whose columns named after classes hold the shares, or
            a list of ``{"geometry": ..., "shares": {...}}``) and optionally
            ``polygons_crs``.
        gdf: Buildings, with a CRS.
        class_names: Class names in code order.

    Raises:
        ConfigError: On invalid shares or polygons, or a missing CRS.
    """
    n, k = len(gdf), len(class_names)
    targets = np.full((n, k), np.nan)
    if spec.get("area"):
        targets[:] = normalize_shares(spec["area"], class_names, "the whole area")
    polys = spec.get("polygons")
    if polys is None or (not isinstance(polys, gpd.GeoDataFrame) and len(polys) == 0):
        return targets
    if gdf.crs is None:
        raise ConfigError("The buildings have no CRS, so polygons cannot be matched.")
    share_dicts, _, pgdf = _polygon_table(polys, spec.get("polygons_crs"), gdf.crs)
    from_table = not share_dicts
    if from_table:
        cols = [c for c in class_names if c in pgdf.columns]
        if not cols:
            raise ConfigError(f"The polygon table has no column named after a class. Classes are {class_names}.")
        share_dicts = [{c: (0.0 if row[c] != row[c] else row[c]) for c in cols} for _, row in pgdf.iterrows()]
    cx, cy = gdf.geometry.centroid.x.to_numpy(), gdf.geometry.centroid.y.to_numpy()
    geoms = list(pgdf.geometry)
    for i, g in enumerate(geoms):
        if g is None or g.is_empty or not g.is_valid:
            raise ConfigError(f"Polygon {i} is empty or invalid.")
    arrays = [normalize_shares(sd, class_names, f"polygon {i}") for i, sd in enumerate(share_dicts)]
    order = np.argsort([-g.area for g in geoms])  # large first, so smaller polygons overwrite
    for i in order:
        inside = shapely.contains_xy(geoms[i], cx, cy)
        targets[inside] = arrays[i]
    return targets


def adjust(proba: np.ndarray, train_prior: np.ndarray, targets: np.ndarray) -> np.ndarray:
    """Apply ``p * target / train`` and renormalise. Rows with a NaN target are unchanged."""
    out = proba.copy()
    has = ~np.isnan(targets).any(axis=1)
    if has.any():
        w = targets[has] / np.clip(train_prior, 1e-9, None)
        q = proba[has] * w
        out[has] = q / np.clip(q.sum(axis=1, keepdims=True), 1e-12, None)
    return out


def estimate_em(
    proba: np.ndarray, train_prior: np.ndarray, max_iter: int = 200, tol: float = 1e-6
) -> np.ndarray:
    """Estimate the class prior of ``proba``'s population with EM (Saerens et al. 2002)."""
    train_prior = np.clip(train_prior, 1e-9, None)
    prior = train_prior.copy()
    for _ in range(max_iter):
        q = proba * (prior / train_prior)
        q /= np.clip(q.sum(axis=1, keepdims=True), 1e-12, None)
        new = q.mean(axis=0)
        done = np.abs(new - prior).max() < tol
        prior = new
        if done:
            break
    return prior


def correct_proba(
    proba: np.ndarray,
    train_prior: np.ndarray,
    spec: dict[str, Any] | None,
    gdf: gpd.GeoDataFrame,
    class_names: list[str],
) -> np.ndarray:
    """Return prior-corrected probabilities, or ``proba`` itself when ``spec`` asks for nothing.

    With no ``area`` and no ``polygons``, ``em: true`` estimates one prior for
    all buildings. ``em`` is ignored, with a warning, when priors are given.
    """
    if not spec:
        return proba
    has_priors = bool(spec.get("area")) or (
        spec.get("polygons") is not None and len(spec["polygons"]) > 0)
    if has_priors:
        if spec.get("em"):
            logger.warning("Priors are given, so the EM estimate is not used.")
        return adjust(proba, train_prior, build_targets(spec, gdf, class_names))
    if spec.get("em"):
        est = estimate_em(proba, train_prior)
        logger.info("EM class prior estimate: %s", dict(zip(class_names, np.round(est, 4))))
        return adjust(proba, train_prior, np.tile(est, (len(proba), 1)))
    return proba


def save_train_prior(path: Path, class_names: list[str], shares: np.ndarray) -> None:
    """Write the training class shares next to the model."""
    Path(path).write_text(json.dumps({"classes": list(class_names), "shares": [float(v) for v in shares]}, indent=2))


def load_train_prior(path: Path) -> np.ndarray | None:
    """Read the training class shares, or None when the file is missing."""
    path = Path(path)
    return np.asarray(json.loads(path.read_text())["shares"]) if path.exists() else None
