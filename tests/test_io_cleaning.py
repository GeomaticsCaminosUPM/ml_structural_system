"""Input formats, geometry repair after projection, fid handling and quiet output."""

import geopandas as gpd
import pandas as pd
import pyogrio
import pytest
from shapely.geometry import Polygon, box

from ml_structural_system import progress
from ml_structural_system.dataset_prep.io import (
    _load_one_tabular_file,
    clean_geometries,
    load_tabular_source,
    save_tabular,
)
from ml_structural_system.exceptions import DatasetError


def small() -> gpd.GeoDataFrame:
    return gpd.GeoDataFrame(
        {"id": [1, 2], "height": [3.0, 6.0]},
        geometry=[box(-3.70, 40.40, -3.699, 40.401), box(-3.69, 40.40, -3.689, 40.401)], crs="EPSG:4326",
    )


def _writers():
    drivers = pyogrio.list_drivers(write=True)
    cases = {
        "a.geojson": "GeoJSON", "a.json": "GeoJSON", "a.geojsonl": "GeoJSONSeq", "a.shp": "ESRI Shapefile",
        "a.kml": "KML", "a.gml": "GML", "a.fgb": "FlatGeobuf", "a.gdb": "OpenFileGDB", "a.tab": "MapInfo File",
        "a.dxf": "DXF", "a.gpkg": "GPKG",
    }
    return [(n, d) for n, d in cases.items() if d in drivers]


@pytest.mark.parametrize("name, driver", _writers())
def test_vector_formats(tmp_path, name, driver):
    path = tmp_path / name
    data = small()[["geometry"]] if driver == "DXF" else small()  # DXF has no attribute fields
    data.to_file(path, driver=driver)
    if driver == "DXF":  # DXF carries no CRS, so the loader must say so
        with pytest.raises(DatasetError, match="no CRS"):
            load_tabular_source(path, [])
        return
    out = load_tabular_source(path, [])
    assert len(out) == 2 and out.crs.to_epsg() == 4326


def test_zipped_shapefile_and_parquet(tmp_path):
    import shutil

    (tmp_path / "shp").mkdir()
    small().to_file(tmp_path / "shp" / "a.shp")
    shutil.make_archive(str(tmp_path / "a"), "zip", tmp_path / "shp")
    assert len(load_tabular_source(tmp_path / "a.zip", [])) == 2
    small().to_parquet(tmp_path / "a.parquet")
    assert len(load_tabular_source(tmp_path / "a.parquet", [])) == 2


def test_csv_wkt_and_lonlat(tmp_path):
    g = small()
    pd.DataFrame({"id": [1, 2], "wkt": g.geometry.to_wkt()}).to_csv(tmp_path / "w.csv", index=False)
    assert load_tabular_source(tmp_path / "w.csv", []).crs.to_epsg() == 4326
    pd.DataFrame({"lon": [-3.7], "lat": [40.4], "h": [1]}).to_csv(tmp_path / "p.csv", index=False)
    points = _load_one_tabular_file(tmp_path / "p.csv")
    assert len(points) == 1 and points.crs.to_epsg() == 4326
    pd.DataFrame({"a": [1]}).to_csv(tmp_path / "plain.csv", index=False)
    assert not isinstance(load_tabular_source(tmp_path / "plain.csv", []), gpd.GeoDataFrame)


def test_unsupported_extension(tmp_path):
    (tmp_path / "a.xyz").write_text("x")
    with pytest.raises(DatasetError, match="Supported extensions"):
        load_tabular_source(tmp_path / "a.xyz", [])


def test_repair_after_projection_keeps_row_id(tmp_path):
    bowtie = Polygon([(-3.70, 40.40), (-3.699, 40.401), (-3.699, 40.40), (-3.70, 40.401)])
    gdf = gpd.GeoDataFrame({"fid": [10, 11]}, geometry=[bowtie, box(-3.69, 40.40, -3.689, 40.401)], crs="EPSG:4326")
    out = clean_geometries(gdf)
    assert out.crs.to_epsg() == 4326
    assert out.geometry.is_valid.all() and out.geometry.geom_type.eq("Polygon").all()
    assert "fid" not in out.columns and out["fid_original"].tolist().count(10) == 2  # bowtie split in two
    assert out["row_id_original"].tolist().count(0) == 2
    path = save_tabular(out, tmp_path / "out")  # duplicated ids must not break the GeoPackage
    assert len(gpd.read_file(path)) == len(out)
    save_tabular(gdf.assign(fid=[1, 1]), tmp_path / "dup")


def test_quiet_when_not_a_terminal(monkeypatch):
    progress.set_verbose(None)
    assert progress.bar_disabled()  # pytest captures output, so no TTY
    progress.set_verbose(True)
    assert not progress.bar_disabled()
    progress.set_verbose(None)
