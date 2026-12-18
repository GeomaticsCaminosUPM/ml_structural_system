"""Tests of divisors, calibration, reliability, uncertainty, strategies and grouped folds."""

import json

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
import yaml
from shapely.geometry import box

from ml_structural_system.groups import spatial_cell_groups
from ml_structural_system.probability import (
    apply_calibrator,
    choose_calibrator,
    fit_divisors,
    reliability_metrics,
    uncertainty,
)
from test_pipeline import _mlss, _write_config, synthetic


def _overconfident(n=600, seed=0):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 3, n)
    logits = rng.normal(size=(n, 3))
    logits[np.arange(n), y] += 1.0
    p = np.exp(logits * 4)
    return p / p.sum(axis=1, keepdims=True), y


def test_divisors_help_a_biased_model():
    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, 400)
    p1 = np.clip(0.25 + 0.3 * y + rng.normal(0, 0.1, 400), 0.01, 0.99)
    proba = np.c_[1 - p1, p1] * np.array([3.0, 1.0])
    proba /= proba.sum(axis=1, keepdims=True)
    d = fit_divisors(proba, y)
    assert d.shape == (2,) and d.min() >= 0.05 and d.max() <= 5.0
    from sklearn.metrics import f1_score
    assert f1_score(y, (proba / d).argmax(1), average="macro") >= f1_score(y, proba.argmax(1), average="macro")


@pytest.mark.parametrize("method", ["temperature", "temperature_bias", "vector", "auto"])
def test_calibration_lowers_log_loss(method):
    p, y = _overconfident()
    cal = choose_calibrator(p, y, method)
    assert cal["log_loss"] < cal["log_loss_before"]
    q = apply_calibrator(p, cal)
    assert np.allclose(q.sum(axis=1), 1)
    if method == "auto":
        assert cal["kind"] == min(cal["candidates"], key=cal["candidates"].get)
    assert choose_calibrator(p, y, "none") is None
    assert apply_calibrator(p, None) is p


def test_reliability_and_uncertainty():
    p, y = _overconfident()
    m = reliability_metrics(p, y, ["a", "b", "c"])
    assert set(m["ece_per_class"]) == {"a", "b", "c"}
    assert m["log_loss"] > 0 and 0 <= m["ece_top_label"] <= 1
    ent, margin = uncertainty(np.array([[1 / 3, 1 / 3, 1 / 3], [1.0, 0.0, 0.0]]))
    assert ent[0] == pytest.approx(1.0) and ent[1] == pytest.approx(0.0, abs=1e-6)
    assert margin[0] == pytest.approx(0.0) and margin[1] == pytest.approx(1.0)


def test_spatial_cell_groups():
    gdf = gpd.GeoDataFrame(
        {"geometry": [box(0, 0, 10, 10), box(100, 0, 110, 10), box(600, 0, 610, 10)]}, crs="EPSG:32619")
    g = spatial_cell_groups(gdf, 500)
    assert g[0] == g[1] and g[1] != g[2]


def test_config_validation(tmp_path):
    from ml_structural_system.config import load_config
    from ml_structural_system.exceptions import ConfigError

    gdf = synthetic()
    gdf.to_file(tmp_path / "buildings.gpkg")
    _write_config(tmp_path)
    _mlss(tmp_path, "split", "--config", "config.yaml", "--output-dir", "splits")
    _mlss(tmp_path, "preprocess", "--config", "config.yaml", "--input-dir", "splits", "--output-dir", "prep")
    base = yaml.safe_load((tmp_path / "config.yaml").read_text())
    for extra in ({"selection_objective": "x"}, {"imbalance": {"strategies": ["smote2"]}},
                  {"imbalance": {"strategies": ["cost_sensitive"]}},
                  {"probability_calibration": {"method": "x"}}, {"decision_rule": {"fit_on": "x"}}):
        (tmp_path / "bad.yaml").write_text(yaml.safe_dump({**base, **extra}))
        with pytest.raises(ConfigError):
            load_config(tmp_path / "bad.yaml")
    assert load_config(tmp_path / "config.yaml").selection_metric == ("mean_f1_macro", False)


def test_new_options_end_to_end(tmp_path):
    synthetic().to_file(tmp_path / "buildings.gpkg")
    _write_config(tmp_path)
    cfg = yaml.safe_load((tmp_path / "config.yaml").read_text())
    cfg.update({
        "n_splits": 3,
        "imbalance": {"strategies": ["none", "class_weight", "smote", "smote_tomek"]},
        "selection_objective": "log_loss",
        "cv": {"group_by": "spatial_cell", "cell_size": 500},
        "decision_rule": {"fit_on": "out_of_fold"},
        "probability_calibration": {"method": "auto"},
        "evaluation": {"reliability": True},
        "predict": {"uncertainty": True},
    })
    (tmp_path / "config.yaml").write_text(yaml.safe_dump(cfg))
    _mlss(tmp_path, "split", "--config", "config.yaml", "--output-dir", "splits")
    _mlss(tmp_path, "preprocess", "--config", "config.yaml", "--input-dir", "splits", "--output-dir", "prep")
    _mlss(tmp_path, "--quiet", "train", "--fast", "--config", "config.yaml")
    _mlss(tmp_path, "--quiet", "test", "--config", "config.yaml")
    work = tmp_path / "models" / "LogisticRegression"
    cal = json.loads((work / "calibrator_LogisticRegression.json").read_text())
    assert cal["kind"] in ("temperature", "temperature_bias", "vector")
    assert (work / "thresholds_LogisticRegression.npy").exists()
    assert (work / "reliability_test.json").exists()

    from ml_structural_system.predict import predict

    out = predict(tmp_path / "config.yaml", tmp_path / "buildings.gpkg")
    assert out["entropy_LogisticRegression"].between(0, 1).all()
    assert out["margin_LogisticRegression"].between(0, 1).all()
    plain = predict(tmp_path / "config.yaml", tmp_path / "buildings.gpkg", uncertainty=False)
    assert "entropy_LogisticRegression" not in plain.columns
