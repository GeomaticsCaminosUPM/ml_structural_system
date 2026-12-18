"""Load and save raw building data, clean geometries and fill in missing features."""

from __future__ import annotations

import logging
from pathlib import Path

import geopandas as gpd
import pandas as pd

from ..exceptions import DatasetError
from . import code_quality as code_quality_mod
from . import footprint
from .blocks import add_block_ids
from .crs import metric_crs

logger = logging.getLogger(__name__)


ROW_ID_COLUMN = "row_id_original"
FID_COLUMN = "fid_original"


def rename_fid_column(gdf: gpd.GeoDataFrame | pd.DataFrame) -> gpd.GeoDataFrame | pd.DataFrame:
    """Rename an existing ``fid`` column to ``fid_original``.

    GeoPackage uses ``fid`` as its feature id, so a ``fid`` column with repeated
    values (after splitting multi-part geometries) makes saving fail.

    Args:
        gdf: Data that may have a ``fid`` column.

    Returns:
        The data with the column renamed, or unchanged if it has no ``fid``.
    """
    if "fid" not in gdf.columns:
        return gdf
    target = FID_COLUMN if FID_COLUMN not in gdf.columns else "fid_original_1"
    logger.warning("Column 'fid' renamed to '%s' because GeoPackage reserves 'fid' for its own feature id.", target)
    return gdf.rename(columns={"fid": target})


def clean_geometries(gdf: gpd.GeoDataFrame, source: str | None = None) -> gpd.GeoDataFrame:
    """Repair geometries so ``footprint_attributes`` can use them.

    Rows with missing or empty geometry are dropped. The repair (``make_valid``,
    splitting multi-part geometries, dropping anything that is not a polygon)
    runs in meters: in the file's own CRS if that is a metric projected CRS,
    otherwise in the UTM zone of this file (see ``dataset_prep.crs``). Each
    file is handled on its own. The result is returned in the input CRS. A ``fid`` column is renamed to ``fid_original``. The column
    ``row_id_original`` keeps the position of each input row, so split parts
    can be traced back.

    Args:
        gdf: Building footprints with a CRS.
        source: File name used in the multi-zone warning.

    Returns:
        A cleaned copy in the input CRS with a fresh index.

    Raises:
        DatasetError: If the data has no CRS.
    """
    gdf = rename_fid_column(gdf.copy())
    if gdf.crs is None:
        raise DatasetError("The data has no CRS. Set one in the file (for example EPSG:4326).")
    if ROW_ID_COLUMN not in gdf.columns:
        gdf[ROW_ID_COLUMN] = range(len(gdf))

    missing_mask = gdf.geometry.isna() | gdf.geometry.is_empty
    n_missing = int(missing_mask.sum())
    if n_missing:
        logger.warning("Dropped %d row(s) with missing/empty geometry.", n_missing)
    gdf = gdf[~missing_mask]
    if gdf.empty:
        return gdf.reset_index(drop=True)

    input_crs = gdf.crs
    work_crs = metric_crs(gdf, source=source, warn=True)
    if work_crs != input_crs:
        gdf = gdf.to_crs(work_crs)

    n_invalid = int((~gdf.geometry.is_valid).sum())
    if n_invalid:
        logger.info("Repaired %d invalid geometry row(s) with make_valid.", n_invalid)
        gdf["geometry"] = gdf.geometry.make_valid()

    n_before = len(gdf)
    gdf = gdf.explode(index_parts=False)
    if len(gdf) > n_before:
        logger.info("Split multi-part geometries into %d single polygons.", len(gdf) - n_before)
    keep = gdf.geometry.geom_type.isin(["Polygon", "MultiPolygon"]) & ~gdf.geometry.is_empty
    if int((~keep).sum()):
        logger.warning("Dropped %d part(s) that are not polygons after repair.", int((~keep).sum()))
    gdf = gdf[keep].reset_index(drop=True)
    return gdf.to_crs(input_crs) if work_crs != input_crs else gdf


def _drop_rows_with_missing_features(
    gdf: gpd.GeoDataFrame | pd.DataFrame,
    feature_columns: list[str],
    source_label: str = "",
    label_col: str | None = None,
) -> gpd.GeoDataFrame | pd.DataFrame:
    """Drop rows with a missing value in any feature column, logging per-column counts."""
    if not feature_columns:
        return gdf

    prefix = f"[{source_label}] " if source_label else ""
    missing_mask = gdf[feature_columns].isna().any(axis=1)
    n_missing = int(missing_mask.sum())
    if n_missing:
        per_col = {
            col: int(gdf.loc[missing_mask, col].isna().sum())
            for col in feature_columns
            if gdf.loc[missing_mask, col].isna().any()
        }
        labeled_note = ""
        if label_col is not None and label_col in gdf.columns:
            n_labeled = int((missing_mask & gdf[label_col].notna()).sum())
            labeled_note = (
                f" {n_labeled} of them have a '{label_col}' label and are "
                "lost as training/evaluation samples"
            )
        logger.warning(
            "%sDropped %d building(s) with a missing value in at least one "
            "feature column: %s.%s",
            prefix, n_missing, per_col, labeled_note,
        )
        gdf = gdf[~missing_mask].reset_index(drop=True)
    return gdf


HEIGHT_PER_FLOOR = 3.0  # meters, used to derive one of height/n_floors from the other


def _apply_height_floors_mapping(
    gdf: gpd.GeoDataFrame | pd.DataFrame,
    feature_columns: list[str],
    source_label: str = "",
) -> gpd.GeoDataFrame | pd.DataFrame:
    """Fill a missing ``height`` from ``n_floors``, or vice versa.

    Uses ``HEIGHT_PER_FLOOR`` meters per floor. Only acts when both columns are
    feature columns and present in the data.
    """
    if "height" not in feature_columns or "n_floors" not in feature_columns:
        return gdf
    if "height" not in gdf.columns or "n_floors" not in gdf.columns:
        return gdf

    height_missing = gdf["height"].isna()
    floors_missing = gdf["n_floors"].isna()
    fill_height_mask = height_missing & ~floors_missing
    fill_floors_mask = floors_missing & ~height_missing

    if not fill_height_mask.any() and not fill_floors_mask.any():
        return gdf

    prefix = f"[{source_label}] " if source_label else ""
    gdf = gdf.copy()
    if fill_height_mask.any():
        n = int(fill_height_mask.sum())
        gdf.loc[fill_height_mask, "height"] = (
            gdf.loc[fill_height_mask, "n_floors"] * HEIGHT_PER_FLOOR
        )
        logger.warning(
            "%sDerived 'height' from 'n_floors' (x%.1f m/floor) for %d building(s) "
            "missing 'height'.",
            prefix, HEIGHT_PER_FLOOR, n,
        )
    if fill_floors_mask.any():
        n = int(fill_floors_mask.sum())
        gdf.loc[fill_floors_mask, "n_floors"] = (
            gdf.loc[fill_floors_mask, "height"] / HEIGHT_PER_FLOOR
        ).round()
        logger.warning(
            "%sDerived 'n_floors' from 'height' (/%.1f m/floor) for %d building(s) "
            "missing 'n_floors'.",
            prefix, HEIGHT_PER_FLOOR, n,
        )
    return gdf


def ensure_feature_columns(
    gdf: gpd.GeoDataFrame,
    feature_columns: list[str],
    code_type: str | None = None,
    source_label: str = "",
    label_col: str | None = None,
    compute_missing_features: bool = True,
) -> gpd.GeoDataFrame:
    """Compute missing feature columns and drop rows with missing values.

    Missing columns are computed with ``footprint_attributes``. Then ``height``
    and ``n_floors`` fill each other, and ``code_quality`` and ``year`` are
    derived from each other.

    Args:
        gdf: Building footprints.
        feature_columns: Feature columns the pipeline needs.
        code_type: Country year table for the ``code_quality`` mapping.
        source_label: Source name used in log and error messages.
        label_col: Label column, used to report how many labeled rows are lost.
        compute_missing_features: Whether missing columns may be computed.

    Returns:
        The data with every feature column present and no missing feature values.

    Raises:
        DatasetError: If a column is missing and ``compute_missing_features`` is
            False, or a column is still missing after computation.
    """
    if not feature_columns:
        return gdf

    missing = [col for col in feature_columns if col not in gdf.columns]
    if missing:
        if not compute_missing_features:
            raise DatasetError(
                f"{source_label + ': ' if source_label else ''}feature column(s) {missing} "
                "are missing and preprocessing.compute_missing_features is False, so "
                "footprint_attributes.run() was not called to compute them. This source was "
                "configured as already-complete data, either fix the source file, or set "
                "compute_missing_features: true to allow computing them."
            )
        gdf = footprint.compute_missing_columns(gdf, missing)

    gdf = _apply_height_floors_mapping(gdf, feature_columns, source_label=source_label)

    gdf = code_quality_mod.apply_code_quality_mapping(
        gdf, feature_columns, code_type, source_label=source_label
    )

    still_missing = [col for col in feature_columns if col not in gdf.columns]
    if still_missing:
        raise DatasetError(
            f"Feature column(s) {still_missing} are not present in the data and "
            "could not be computed by footprint_attributes.run()."
        )

    gdf = _drop_rows_with_missing_features(gdf, feature_columns, source_label, label_col)
    return gdf


# extension -> GDAL drivers that can read it, first available wins.
VECTOR_FORMATS: dict[str, tuple[str, ...]] = {
    ".gpkg": ("GPKG",),
    ".geojson": ("GeoJSON",),
    ".json": ("GeoJSON",),
    ".geojsonl": ("GeoJSONSeq",),
    ".geojsons": ("GeoJSONSeq",),
    ".ndjson": ("GeoJSONSeq",),
    ".shp": ("ESRI Shapefile",),
    ".zip": ("ESRI Shapefile",),
    ".kml": ("LIBKML", "KML"),
    ".kmz": ("LIBKML",),
    ".gml": ("GML",),
    ".fgb": ("FlatGeobuf",),
    ".gdb": ("OpenFileGDB",),
    ".tab": ("MapInfo File",),
    ".mif": ("MapInfo File",),
    ".dxf": ("DXF",),
}
PARQUET_FORMATS = (".parquet", ".geoparquet")
SUPPORTED_EXTENSIONS = sorted([*VECTOR_FORMATS, *PARQUET_FORMATS, ".csv"])

_WKT_COLUMNS = ("geometry", "wkt", "geom", "the_geom")
_LON_LAT_COLUMNS = (("lon", "lat"), ("lng", "lat"), ("longitude", "latitude"), ("x", "y"))


def _require_driver(name_options: tuple[str, ...], path: Path) -> None:
    """Raise DatasetError if none of the GDAL drivers is available for reading."""
    import pyogrio

    try:  # fiona needs KML switched on by hand, pyogrio does not
        import fiona

        fiona.drvsupport.supported_drivers["KML"] = "rw"
    except Exception:  # noqa: BLE001 - fiona is optional
        pass
    drivers = pyogrio.list_drivers(read=True)
    if not any(d in drivers for d in name_options):
        raise DatasetError(
            f"Cannot read {path.name}: the installed GDAL has no {' or '.join(name_options)} driver."
        )


def _csv_to_frame(path: Path) -> gpd.GeoDataFrame | pd.DataFrame:
    """Read a CSV. Build point or WKT geometry (EPSG:4326) when the columns exist."""
    df = pd.read_csv(path)
    lower = {c.lower(): c for c in df.columns}
    for name in _WKT_COLUMNS:
        col = lower.get(name)
        if col is not None and (df[col].dtype == object or pd.api.types.is_string_dtype(df[col])) and df[col].dropna().astype(str).str.match(
            r"^\s*[A-Za-z]+\s*[ZM]?\s*\(").all():
            logger.info("%s: reading column '%s' as WKT in EPSG:4326.", path.name, col)
            geometry = gpd.GeoSeries.from_wkt(df[col], crs="EPSG:4326")
            return gpd.GeoDataFrame(df.drop(columns=[col]), geometry=geometry, crs="EPSG:4326")
    for lon, lat in _LON_LAT_COLUMNS:
        if lon in lower and lat in lower:
            logger.info("%s: building points from '%s' and '%s' in EPSG:4326.", path.name, lower[lon], lower[lat])
            return gpd.GeoDataFrame(
                df, geometry=gpd.points_from_xy(df[lower[lon]], df[lower[lat]]), crs="EPSG:4326",
            )
    return df


def _load_one_tabular_file(path: str | Path) -> gpd.GeoDataFrame | pd.DataFrame:
    """Load one dataset file.

    Reads GeoPackage, GeoJSON, GeoJSONSeq, Shapefile (also zipped), GeoParquet,
    KML/KMZ, GML, FlatGeobuf, FileGDB, MapInfo, DXF and CSV (with WKT or lon/lat
    columns). A CSV without geometry gives a plain DataFrame.

    Raises:
        FileNotFoundError: If the file does not exist.
        DatasetError: If the extension is not supported or the GDAL driver is missing.
    """
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Dataset file not found: {p}")
    suffix = p.suffix.lower()
    if suffix == ".csv":
        return _csv_to_frame(p)
    if suffix in PARQUET_FORMATS:
        return gpd.read_parquet(p)
    if suffix in VECTOR_FORMATS:
        _require_driver(VECTOR_FORMATS[suffix], p)
        return gpd.read_file(f"zip://{p}" if suffix == ".zip" else p)
    raise DatasetError(
        f"Unsupported dataset file extension '{suffix}' ({p}). "
        f"Supported extensions: {', '.join(SUPPORTED_EXTENSIONS)}."
    )


def load_tabular_source(
    source: str | Path | list[str | Path],
    feature_columns: list[str] | None = None,
    code_type: str | dict[str, str] | None = None,
    label_col: str | None = None,
    compute_missing_features: bool = True,
) -> gpd.GeoDataFrame | pd.DataFrame:
    """Load one or more dataset files and concatenate them into a single frame.

    Provide one separate file per city or area. Each file is cleaned in its own
    metric CRS. A file spanning more than one UTM zone gets a warning and is
    processed in its majority zone (see ``dataset_prep.crs``).

    Files with geometry (any supported vector format) get cleaned geometries, block IDs (unless present) and any
    missing feature columns. They are reprojected to the CRS of the first
    file. Every row is tagged with its source file stem in a ``dataset``
    column, unless that column already exists.

    Args:
        source: A file path or a list of them.
        feature_columns: Feature columns the pipeline needs.
        code_type: Country year table for all files, or a map from file path
            to table key.
        label_col: Label column, used to report lost labeled rows.
        compute_missing_features: Whether missing columns may be computed.

    Returns:
        A GeoDataFrame if the data has a geometry column, else a DataFrame.

    Raises:
        DatasetError: If no paths are given or a file cannot be prepared.
        FileNotFoundError: If a file does not exist.
    """
    paths = [source] if isinstance(source, (str, Path)) else list(source)
    if not paths:
        raise DatasetError("load_tabular_source() received no paths.")

    frames = []
    target_crs = None
    for raw_path in paths:
        frame = _load_one_tabular_file(raw_path)
        # The row number of the file is the only internal id. User id columns
        # (id, fid, gid, objectid, block_id...) may repeat or be wrong, so they are
        # kept as ordinary attributes and never used to join or align rows.
        if ROW_ID_COLUMN not in frame.columns:
            frame = frame.copy()
            frame[ROW_ID_COLUMN] = range(len(frame))
        if isinstance(frame, gpd.GeoDataFrame):
            frame = clean_geometries(frame, source=str(raw_path))
            if "block_id" not in frame.columns:
                # Before any row is dropped: blocks need every footprint.
                frame = add_block_ids(frame, prefix=f"{Path(raw_path).stem}_")
            file_code_type = (
                code_type.get(str(raw_path)) if isinstance(code_type, dict) else code_type
            )
            frame = ensure_feature_columns(
                frame, feature_columns or [], code_type=file_code_type,
                source_label=str(raw_path), label_col=label_col,
                compute_missing_features=compute_missing_features,
            )
            if target_crs is None:
                target_crs = frame.crs
            elif frame.crs != target_crs:
                logger.info(
                    "Reprojecting %s from %s to %s to match the combined dataset's CRS.",
                    raw_path, frame.crs, target_crs,
                )
                frame = frame.to_crs(target_crs)
        # Tags every row with the source file's stem (e.g. "district_a"), always,
        # even for a single source, so downstream code can split/report
        # per-dataset without callers having to configure anything extra.
        # Skipped if a "dataset" column already exists: reloading an
        # already-split train_df.gpkg/test_df.gpkg (e.g. mlss preprocess
        # re-reading mlss split's output) must keep each row's *original*
        # source-zone tag, not get overwritten with the split file's own
        # stem ("train_df"/"test_df").
        frame = frame.copy()
        if "dataset" not in frame.columns:
            frame["dataset"] = Path(raw_path).stem
        frames.append(frame)

    combined = pd.concat(frames, ignore_index=True)
    if "geometry" in combined.columns:
        combined = gpd.GeoDataFrame(combined, geometry="geometry", crs=target_crs)
    return combined


def save_tabular(data: gpd.GeoDataFrame | pd.DataFrame, path_without_ext: str | Path) -> Path:
    """Save data as ``.gpkg`` if it has a geometry column, else as ``.csv``.

    Args:
        data: Data to save.
        path_without_ext: Output path without extension. Parent directories are
            created.

    Returns:
        The written file path.
    """
    path_without_ext = Path(path_without_ext)
    path_without_ext.parent.mkdir(parents=True, exist_ok=True)
    if "geometry" in data.columns:
        out_path = path_without_ext.with_suffix(".gpkg")
        gpd.GeoDataFrame(rename_fid_column(data)).to_file(out_path, driver="GPKG")
    else:
        out_path = path_without_ext.with_suffix(".csv")
        pd.DataFrame(data).to_csv(out_path, index=False)
    return out_path


def find_tabular_file(directory: str | Path, stem: str) -> Path:
    """Find a dataset file by stem, preferring ``.gpkg`` over ``.csv``.

    Args:
        directory: Directory to search.
        stem: File name without extension.

    Returns:
        Path of the found file.

    Raises:
        FileNotFoundError: If neither file exists.
    """
    directory = Path(directory)
    for ext in (".gpkg", ".csv"):
        candidate = directory / f"{stem}{ext}"
        if candidate.exists():
            return candidate
    raise FileNotFoundError(f"Neither {stem}.gpkg nor {stem}.csv found in {directory}.")
