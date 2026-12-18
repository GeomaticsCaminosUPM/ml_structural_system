"""Data modes A to E: option validation, splits, unlabelled rows and zero-size splits."""

import geopandas as gpd
import pytest
import yaml
from test_pipeline import FEATURES, synthetic

from ml_structural_system.dataset_prep import (
    load_preprocessing_config,
    prepare_raw_splits,
)
from ml_structural_system.exceptions import ConfigError


def _cfg(tmp_path, data, **extra):
    section = {
        "label": "survey_structural_system", "label_values": ["CR", "M"],
        "label_replacements": {"MR": "M"}, "id_col": "block_id",
        "compute_missing_features": False, "feature_columns": FEATURES,
        "ignore_features": ["id", "dataset", "geometry", "block_id"], "data": data, **extra,
    }
    (tmp_path / "config.yaml").write_text(yaml.safe_dump({"preprocessing": section}))
    return load_preprocessing_config(tmp_path / "config.yaml")


@pytest.fixture
def files(tmp_path):
    g = synthetic()
    g.iloc[:80].to_file(tmp_path / "train.gpkg")
    g.iloc[80:160].to_file(tmp_path / "test.gpkg")
    g.iloc[160:].to_file(tmp_path / "val.gpkg")
    g.to_file(tmp_path / "all.gpkg")
    return tmp_path


def test_mode_a_separate_files(files):
    cfg = _cfg(files, {"train_source": "train.gpkg", "test_source": "test.gpkg", "val_source": "val.gpkg"})
    raw = prepare_raw_splits(cfg)
    assert len(raw.train_df) == 80 and len(raw.test_df) == 80 and len(raw.val_df) == 80


def test_mode_b_no_val(files):
    cfg = _cfg(files, {"train_source": "train.gpkg", "test_source": "test.gpkg"})
    raw = prepare_raw_splits(cfg)
    assert raw.val_df is None and len(raw.test_df) == 80


def test_mode_c_fractions_and_zero(files):
    cfg = _cfg(files, {"source": "all.gpkg", "train_size": 70, "val_size": 0.1, "test_size": 0.2})
    raw = prepare_raw_splits(cfg)
    assert len(raw.val_df) > 0 and len(raw.test_df) > 0
    cfg = _cfg(files, {"source": "all.gpkg", "val_size": 0, "test_size": 0})
    raw = prepare_raw_splits(cfg)
    assert len(raw.test_df) == 0 and raw.val_df is None and len(raw.train_df) == 240


def test_mode_d_train_file_split(files):
    cfg = _cfg(files, {"train_source": "all.gpkg", "test_size": 0.25})
    raw = prepare_raw_splits(cfg)
    assert 0 < len(raw.test_df) < len(raw.train_df)
    cfg = _cfg(files, {"train_source": "train.gpkg", "val_source": "val.gpkg", "test_size": 0.25})
    raw = prepare_raw_splits(cfg)
    assert len(raw.val_df) == 80 and len(raw.test_df) > 0


@pytest.mark.parametrize("data, text", [
    ({"source": "a.gpkg", "train_source": "b.gpkg"}, "cannot be combined"),
    ({"train_source": "a.gpkg", "test_source": "b.gpkg", "test_size": 0.2}, "test_size"),
    ({"train_source": "a.gpkg", "val_source": "b.gpkg", "val_size": 0.2}, "val_size"),
    ({"test_source": "b.gpkg"}, "needs train_source"),
    ({"source": "a.gpkg", "train_size": 0.5, "test_size": 0.2, "val_size": 0.1}, "add up to 1"),
    ({"source": "a.gpkg", "test_size": 150}, "between 0 and 1"),
    ({}, "must set"),
])
def test_contradictory_options(tmp_path, data, text):
    from ml_structural_system.dataset_prep.modes import detect_mode

    try:
        cfg = _cfg(tmp_path, data)
    except ConfigError as exc:
        assert text in str(exc)
        return
    with pytest.raises(ConfigError, match=text):
        detect_mode(cfg)


def test_mode_e_unlabelled_rows_held_out(files):
    g = gpd.read_file(files / "all.gpkg")
    g.loc[g.index[:30], "survey_structural_system"] = None
    g.to_file(files / "partial.gpkg")
    cfg = _cfg(files, {"source": "partial.gpkg", "test_size": 0.2})
    raw = prepare_raw_splits(cfg)
    assert len(raw.unlabeled_df) == 30
    assert raw.unlabeled_df["survey_structural_system"].isna().all()
    for part in (raw.train_df, raw.test_df):
        assert part["survey_structural_system"].notna().all()
        assert not set(part["id"]) & set(raw.unlabeled_df["id"])
