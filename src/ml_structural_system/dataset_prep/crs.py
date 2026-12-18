"""Pick the metric CRS used for geometry repair, blocks and footprint features.

Every file is handled on its own, so far apart cities never share a CRS. The
rule, per file:

* Projected CRS in metres (a national grid or UTM): kept as it is. Web Mercator
  is metric but distorts areas, so it counts as unsuitable.
* Anything else (geographic, or projected in feet and so on): the UTM zone that
  ``estimate_utm_crs()`` gives for that file.
* A file whose building centroids fall in more than one UTM zone (zone number
  or hemisphere) is too large for one zone. A warning is logged and raised with
  ``warnings.warn`` once per file, naming the file, the zones and their share
  of buildings. The zone with the most centroids is used for the whole file.
  Distances and areas are then less accurate away from its central meridian.
  Threshold: more than one zone present, no tolerance.

Give one separate file per city (or area). Distances and areas are computed in
metres in a local UTM CRS and one file gets one CRS, so areas too far apart for
one UTM zone (6 degrees of longitude wide) cannot share a file. The check uses
the longitudes of the building centroids.

Outputs go back to the CRS of the input. Metres are only used internally.
"""

from __future__ import annotations

import logging
import warnings
from collections import Counter

import geopandas as gpd
import numpy as np
from pyproj import CRS

from ..exceptions import DatasetError

logger = logging.getLogger(__name__)


def _is_web_mercator(crs: CRS) -> bool:
    method = crs.coordinate_operation.method_name.lower() if crs.coordinate_operation else ""
    return "popular visualisation" in method or crs.to_epsg() in (3857, 900913)


def _utm_zones(gdf: gpd.GeoDataFrame) -> Counter:
    """Count the centroids per (zone number, northern hemisphere) pair."""
    centroids = gdf.to_crs(3857).geometry.centroid.to_crs(4326)
    lon = np.asarray(centroids.x)
    lat = np.asarray(centroids.y)
    ok = np.isfinite(lon) & np.isfinite(lat)
    zones = np.floor((lon[ok] + 180) / 6).astype(int) % 60 + 1
    return Counter(zip(zones.tolist(), (lat[ok] >= 0).tolist()))


def metric_crs(gdf: gpd.GeoDataFrame, source: str | None = None, warn: bool = False) -> CRS:
    """Return the CRS in metres to work in for this file (see the module text).

    Args:
        gdf: Building footprints with a CRS.
        source: File name used in the warning.
        warn: Emit the multi-zone warning (callers pass True once per file).

    Raises:
        DatasetError: If the data has no CRS.
    """
    if gdf.crs is None:
        raise DatasetError("The data has no CRS. Set one in the file (for example EPSG:4326).")
    crs = CRS.from_user_input(gdf.crs)
    if crs.is_projected and not _is_web_mercator(crs):
        units = {a.unit_name for a in crs.axis_info}
        if units == {"metre"}:
            return crs
    nonempty = gdf[~(gdf.geometry.isna() | gdf.geometry.is_empty)]
    if len(nonempty) == 0:
        return crs
    zones = _utm_zones(nonempty)
    if len(zones) <= 1:
        return CRS.from_user_input(nonempty.estimate_utm_crs())
    (zone, north), _ = zones.most_common(1)[0]
    total = sum(zones.values())
    shares = ", ".join(
        f"{z}{'N' if n else 'S'}: {100 * c / total:.1f}%" for (z, n), c in zones.most_common()
    )
    if warn:
        msg = (
            f"{source or 'The data'} spans {len(zones)} UTM zones (share of buildings: {shares}). "
            f"Zone {zone}{'N' if north else 'S'}, which has most buildings, is used for the whole file. "
            "Distances and areas are less accurate away from its central meridian. "
            "Provide one separate file per city (or area), each with its own CRS."
        )
        logger.warning(msg)
        warnings.warn(msg, stacklevel=3)
    return CRS.from_epsg((32600 if north else 32700) + zone)
