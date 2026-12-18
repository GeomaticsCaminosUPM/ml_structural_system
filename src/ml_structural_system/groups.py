"""Group ids for grouped cross-validation folds."""

from __future__ import annotations

import geopandas as gpd
import numpy as np
import pandas as pd


def spatial_cell_groups(gdf: gpd.GeoDataFrame, cell_size: float = 500.0) -> np.ndarray:
    """Return a cell id per row, from the footprint centroid on a square grid.

    Geographic CRS data is projected to its UTM zone first. When the frame has a
    ``dataset`` column, cells of different datasets never share an id.

    Args:
        gdf: Buildings with geometry.
        cell_size: Cell side in metres.

    Returns:
        Array of string group ids, one per row.
    """
    if gdf.crs is not None and gdf.crs.is_geographic:
        gdf = gdf.to_crs(gdf.estimate_utm_crs())
    c = gdf.geometry.centroid
    cell = (c.x // cell_size).astype(int).astype(str) + "_" + (c.y // cell_size).astype(int).astype(str)
    if "dataset" in gdf.columns:
        cell = gdf["dataset"].astype(str) + "/" + cell
    return np.asarray(pd.Series(cell).to_numpy())
