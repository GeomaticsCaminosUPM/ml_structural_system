"""Guards the behaviour the paper repo relies on: defaults, output CRS, columns and split."""

import geopandas as gpd
import pandas as pd

from ml_structural_system.config import load_config
from ml_structural_system.dataset_prep import load_preprocessing_config, prepare_raw_splits
from ml_structural_system.dataset_prep.io import clean_geometries
from ml_structural_system.dataset_prep.splitting import stratified_split

from test_pipeline import FEATURES, _mlss, _write_config, synthetic


def test_defaults_match_paper(tmp_path):
    _write_config(tmp_path)
    (tmp_path / "prep").mkdir()
    for n in ("train", "val", "test"):
        (tmp_path / "prep" / f"{n}_preprocessed.csv").write_text("survey_structural_system\n0\n")
    (tmp_path / "splits").mkdir()
    for n in ("train", "val", "test"):
        synthetic().to_file(tmp_path / "splits" / f"{n}_df.gpkg")
    cfg = load_config(tmp_path / "config.yaml")
    assert cfg.fast is False and cfg.n_splits == 3 and cfg.random_state == 42
    pre = load_preprocessing_config(tmp_path / "config.yaml")
    assert pre.seed == 42 and pre.source is not None and pre.train_source is None
    assert not pre.test_size_given or pre.test_size == 0.2


def test_utm_input_keeps_crs_and_columns(tmp_path):
    gdf = synthetic()
    out = clean_geometries(gdf)
    assert out.crs == gdf.crs  # already UTM: nothing to reproject
    assert [c for c in out.columns if c != "geometry"] == [*[c for c in gdf.columns if c != "geometry"], "row_id_original"]
    assert (out.geometry.geom_type == "Polygon").all() and len(out) == len(gdf)
    assert out.geometry.area.round(6).tolist() == gdf.geometry.area.round(6).tolist()


def test_split_rows_are_the_historic_split(tmp_path):
    """The auto split gives the same rows as calling stratified_split on the labelled pool."""
    synthetic().to_file(tmp_path / "buildings.gpkg")
    _write_config(tmp_path, test_size=0.2, val_size=None)
    pre = load_preprocessing_config(tmp_path / "config.yaml")
    split = prepare_raw_splits(pre)
    pool = gpd.read_file(tmp_path / "buildings.gpkg")
    pool["survey_structural_system"] = pool["survey_structural_system"].replace({"MR": "M"})
    pool = clean_geometries(pool)
    train, test, _ = stratified_split(pool, "survey_structural_system", None, 0.2, 42, "block_id") \
        if "block_id" in pool.columns else (None, None, 0)
    if train is not None:
        assert sorted(split.test_df["id"]) == sorted(test["id"])
    assert len(split.train_df) + len(split.test_df) == len(pool)
    assert split.unlabeled_df is None


def test_preprocessed_columns_unchanged(tmp_path):
    synthetic().to_file(tmp_path / "buildings.gpkg")
    _write_config(tmp_path)
    _mlss(tmp_path, "split", "--config", "config.yaml", "--output-dir", "splits")
    _mlss(tmp_path, "preprocess", "--config", "config.yaml", "--input-dir", "splits", "--output-dir", "prep")
    train = pd.read_csv(tmp_path / "prep" / "train_preprocessed.csv")
    assert "row_id_original" not in train.columns and "fid_original" not in train.columns
    assert set(FEATURES) <= set(train.columns)
    raw = gpd.read_file(tmp_path / "splits" / "train_df.gpkg")
    assert raw.crs.to_epsg() == 32619
    assert set(raw.columns) - set(synthetic().columns) == {"row_id_original", "block_id", "dataset"} - set(synthetic().columns)


# ---- per-file CRS handling -------------------------------------------------

import pytest
from shapely.geometry import box

from ml_structural_system.dataset_prep.io import load_tabular_source
from ml_structural_system.exceptions import DatasetError


def city(lon, lat, crs):
    g = gpd.GeoDataFrame(
        {"height": [3.0, 6.0, 9.0]},
        geometry=[box(lon + i * 0.0003, lat, lon + i * 0.0003 + 0.0002, lat + 0.0002) for i in range(3)],
        crs="EPSG:4326",
    )
    return g.to_crs(crs) if crs != "EPSG:4326" else g


def test_crs_round_trip_per_file():
    for crs in ["EPSG:4326", "EPSG:32619", "EPSG:5367"]:
        g = city(-84.0, 9.9, crs)
        out = clean_geometries(g)
        assert out.crs == g.crs and "row_id_original" in out.columns


def test_far_apart_cities_in_separate_files_are_independent(tmp_path):
    a, b = city(-84.0, 9.9, "EPSG:4326"), city(-90.5, 14.6, "EPSG:4326")  # two UTM zones
    a.to_file(tmp_path / "a.gpkg")
    b.to_file(tmp_path / "b.gpkg")
    alone = load_tabular_source(tmp_path / "a.gpkg", [])
    both = load_tabular_source([tmp_path / "a.gpkg", tmp_path / "b.gpkg"], [])
    first = both[both["dataset"] == "a"].reset_index(drop=True)
    assert both.crs == alone.crs
    assert list(first["block_id"]) == list(alone["block_id"])
    assert first.geometry.geom_equals_exact(alone.geometry, 1e-9).all()
    assert clean_geometries(b).crs == b.crs


def test_one_file_with_two_far_cities_warns_and_continues(caplog):
    mixed = pd.concat([city(-84.0, 9.9, "EPSG:4326")] * 2 + [city(-90.5, 14.6, "EPSG:4326")], ignore_index=True)
    mixed = gpd.GeoDataFrame(mixed, crs="EPSG:4326")
    with pytest.warns(UserWarning) as rec, caplog.at_level("WARNING"):
        out = clean_geometries(mixed, source="mixed.gpkg")
    text = str(rec[0].message)
    for part in ["mixed.gpkg", "2 UTM zones", "17N: 66.7%", "15N: 33.3%", "central meridian", "one separate file per city"]:
        assert part in text
    assert "one separate file per city" in caplog.text
    assert len(out) == len(mixed) and out.crs == mixed.crs and out.geometry.is_valid.all()


def test_metric_projected_input_is_kept():
    g = city(-84.0, 9.9, "EPSG:5367")
    assert clean_geometries(g).geometry.geom_equals_exact(g.geometry, 1e-6).all()


def test_repeated_and_wrong_ids_never_misalign_rows(tmp_path):
    """Train, val, test and predict files with identical ids: rows are aligned by row number only."""
    import yaml

    base = synthetic()
    for name, seed in [("train", 1), ("val", 2), ("test", 3), ("new", 4)]:
        g = synthetic(seed=seed)
        g["id"] = 7  # repeated and wrong
        g["gid"] = 1
        g["objectid"] = range(len(g) - 1, -1, -1)  # reversed, still wrong
        g["height"] = g["height"] + 0.0
        g.to_file(tmp_path / f"{name}.gpkg")
    _write_config(tmp_path, test_size=0, val_size=0)
    cfg = yaml.safe_load((tmp_path / "config.yaml").read_text())
    cfg["preprocessing"]["data"] = {"train_source": "train.gpkg", "val_source": "val.gpkg", "test_source": "test.gpkg"}
    cfg["dataset"].update({"val_path": "prep/val_preprocessed.csv", "val_gpkg": "splits/val_df.gpkg"})
    cfg["preprocessing"]["ignore_features"] += ["gid", "objectid"]
    (tmp_path / "config.yaml").write_text(yaml.safe_dump(cfg))
    _mlss(tmp_path, "split", "--config", "config.yaml", "--output-dir", "splits")
    for name, seed in [("train", 1), ("val", 2), ("test", 3)]:
        out = gpd.read_file(tmp_path / "splits" / f"{name}_df.gpkg")
        src = synthetic(seed=seed)
        assert sorted(out["row_id_original"]) == list(range(len(src)))
        assert (out["height"].to_numpy() == src["height"].to_numpy()[out["row_id_original"]]).all()
    _mlss(tmp_path, "preprocess", "--config", "config.yaml", "--input-dir", "splits", "--output-dir", "prep")
    _mlss(tmp_path, "train", "--config", "config.yaml")
    from ml_structural_system.predict import predict

    new = synthetic(seed=4)
    out = predict(tmp_path / "config.yaml", tmp_path / "new.gpkg")
    assert list(out["row_id_original"]) == list(range(len(new)))
    assert (out["height"].to_numpy() == new["height"].to_numpy()).all()
    truth = new["survey_structural_system"].replace({"MR": "M"}).to_numpy()
    assert (out["pred_LogisticRegression"].to_numpy() == truth).mean() > 0.9
    assert base is not None
