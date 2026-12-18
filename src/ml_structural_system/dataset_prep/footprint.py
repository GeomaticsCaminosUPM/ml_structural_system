"""Compute missing footprint features with ``footprint_attributes.run()``."""

from __future__ import annotations

import geopandas as gpd

from .crs import metric_crs


def compute_missing_columns(gdf: gpd.GeoDataFrame, missing_columns: list[str]) -> gpd.GeoDataFrame:
    """Compute ``missing_columns`` on ``gdf`` with ``footprint_attributes.run()``.

    Data that is not in a metric projected CRS is reprojected to the UTM zone of
    this file for the computation and back to its original CRS afterwards.

    Args:
        gdf: Building footprints.
        missing_columns: Feature columns to compute.

    Returns:
        The footprints with the computed columns added.
    """
    import footprint_attributes

    original_crs = gdf.crs
    working = gdf
    if original_crs is not None:
        work_crs = metric_crs(gdf)
        if work_crs != original_crs:
            working = gdf.to_crs(work_crs)

    result = footprint_attributes.run(working, config={"columns": missing_columns})

    if original_crs is not None and result.crs != original_crs:
        result = result.to_crs(original_crs)
    return result
