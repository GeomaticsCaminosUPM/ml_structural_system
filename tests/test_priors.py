"""Tests of class prior correction and of the two-stage search."""

import json
import logging

import geopandas as gpd
import numpy as np
import pytest
import yaml
from shapely.geometry import Point, box

from ml_structural_system.exceptions import ConfigError
from ml_structural_system.priors import (
    adjust,
    build_targets,
    correct_proba,
    estimate_em,
    normalize_shares,
)
from test_pipeline import _mlss, _write_config, synthetic

NAMES = ["A", "B"]
TRAIN = np.array([0.5, 0.5])


def _buildings(points, crs="EPSG:32619"):
    return gpd.GeoDataFrame({"geometry": [Point(p).buffer(1) for p in points]}, crs=crs)


def test_whole_area_prior():
    p = np.array([[0.5, 0.5], [0.8, 0.2]])
    out = correct_proba(p, TRAIN, {"area": {"A": 0.9, "B": 0.1}}, _buildings([(0, 0), (5, 5)]), NAMES)
    assert np.allclose(out.sum(axis=1), 1)
    assert np.allclose(out[0], [0.9, 0.1])
    same = correct_proba(p, TRAIN, {"area": {"A": 0.5, "B": 0.5}}, _buildings([(0, 0), (5, 5)]), NAMES)
    assert np.allclose(same, p)


def test_no_spec_or_no_prior_leaves_probabilities():
    p = np.array([[0.3, 0.7]])
    assert correct_proba(p, TRAIN, None, _buildings([(0, 0)]), NAMES) is p
    assert correct_proba(p, TRAIN, {}, _buildings([(0, 0)]), NAMES) is p
    poly = [{"geometry": box(100, 100, 200, 200), "shares": {"A": 0.9, "B": 0.1}}]
    out = correct_proba(p, TRAIN, {"polygons": poly}, _buildings([(0, 0)]), NAMES)
    assert np.allclose(out, p)  # outside the polygon and no whole-area prior


def test_polygon_beats_area_and_smallest_polygon_wins():
    gdf = _buildings([(5, 5), (50, 50), (500, 500)])
    spec = {
        "area": {"A": 0.5, "B": 0.5},
        "polygons": [
            {"geometry": box(0, 0, 100, 100), "shares": {"A": 0.8, "B": 0.2}},
            {"geometry": box(0, 0, 10, 10), "shares": {"A": 0.1, "B": 0.9}},
        ],
    }
    t = build_targets(spec, gdf, NAMES)
    assert np.allclose(t[0], [0.1, 0.9])   # inside both, the smaller wins
    assert np.allclose(t[1], [0.8, 0.2])   # inside the larger only
    assert np.allclose(t[2], [0.5, 0.5])   # whole area


def test_missing_class_gets_floor_with_warning(caplog):
    with caplog.at_level(logging.WARNING):
        arr = normalize_shares({"A": 1.0}, NAMES, "x")
    assert "floor" in caplog.text
    assert arr.sum() == pytest.approx(1) and arr[1] > 0


@pytest.mark.parametrize("shares", [{"A": 0.5, "B": 0.1}, {"A": 0.5, "C": 0.5}, {"A": -0.2, "B": 1.2}])
def test_invalid_shares(shares):
    with pytest.raises(ConfigError):
        normalize_shares(shares, NAMES, "x")


def test_invalid_polygon():
    bow = [{"geometry": __import__("shapely.geometry").geometry.Polygon([(0, 0), (1, 1), (1, 0), (0, 1)]),
            "shares": {"A": 0.5, "B": 0.5}}]
    with pytest.raises(ConfigError):
        build_targets({"polygons": bow}, _buildings([(0, 0)]), NAMES)


def test_crs_mismatch_is_reprojected(tmp_path):
    gdf = _buildings([(500000.0, 4500000.0), (500500.0, 4500000.0)])
    poly_wgs = gpd.GeoDataFrame(
        {"A": [0.9], "B": [0.1], "geometry": [box(499900, 4499900, 500100, 4500100)]}, crs="EPSG:32619"
    ).to_crs("EPSG:4326")
    path = tmp_path / "p.geojson"
    poly_wgs.to_file(path, driver="GeoJSON")
    t = build_targets({"polygons": str(path)}, gdf, NAMES)
    assert np.allclose(t[0], [0.9, 0.1]) and np.isnan(t[1]).all()
    bare = gpd.GeoDataFrame(poly_wgs[["A", "B"]], geometry=list(poly_wgs.geometry))
    with pytest.raises(ConfigError):
        build_targets({"polygons": bare}, gdf, NAMES)
    t2 = build_targets({"polygons": bare, "polygons_crs": "EPSG:4326"}, gdf, NAMES)
    assert np.allclose(t2[0], [0.9, 0.1])


def test_em_recovers_shifted_prior():
    rng = np.random.default_rng(0)
    n = 4000
    true_prior = np.array([0.85, 0.15])
    y = (rng.random(n) > true_prior[0]).astype(int)
    # class-conditional Gaussians, posterior of a model trained with equal priors
    x = rng.normal(np.where(y == 1, 1.0, -1.0), 1.0)
    z = 2 * x  # log likelihood ratio of unit-variance Gaussians at +-1
    p1 = 1 / (1 + np.exp(-z))
    proba = np.c_[1 - p1, p1]
    est = estimate_em(proba, TRAIN)
    assert abs(est[1] - 0.15) < abs(0.5 - 0.15)
    assert abs(est[1] - 0.15) < 0.06
    out = correct_proba(proba, TRAIN, {"em": True}, _buildings([(0, 0)] * n), NAMES)
    assert out[:, 1].mean() < proba[:, 1].mean()
    off = correct_proba(proba, TRAIN, {"em": False}, _buildings([(0, 0)] * n), NAMES)
    assert off is proba


def _setup(tmp_path, extra):
    synthetic().to_file(tmp_path / "buildings.gpkg")
    _write_config(tmp_path)
    cfg = yaml.safe_load((tmp_path / "config.yaml").read_text())
    cfg.update(extra)
    (tmp_path / "config.yaml").write_text(yaml.safe_dump(cfg))
    _mlss(tmp_path, "split", "--config", "config.yaml", "--output-dir", "splits")
    _mlss(tmp_path, "preprocess", "--config", "config.yaml", "--input-dir", "splits", "--output-dir", "prep")


def test_two_stage_and_priors_end_to_end(tmp_path):
    _setup(tmp_path, {
        "search": {"mode": "two_stage"},
        "imbalance": {"strategies": ["none", "class_weight", "smote"],
                      "per_model": {"LogisticRegression": ["none", "class_weight"]}},
        "probability_calibration": {"method": "temperature"},
    })
    _mlss(tmp_path, "--quiet", "train", "--config", "config.yaml")
    work = tmp_path / "models" / "LogisticRegression"
    assert json.loads((work / "class_prior_LogisticRegression.json").read_text())["shares"]

    import mlflow

    mlflow.set_tracking_uri(f"sqlite:///{tmp_path / 'mlflow.db'}")
    runs = mlflow.search_runs(experiment_names=["multiclass_model_selection"], output_format="pandas")
    runs = runs[runs["tags.stage"].isna()]  # drop the final refit run
    # per_model limits to 2 strategies. 2 at the default point, then 3 more grid points.
    assert len(runs) == 2 + 3
    assert set(runs["params.strategy"]) <= {"baseline", "class_weight"}

    from ml_structural_system.predict import predict

    cfgp = tmp_path / "config.yaml"
    data = tmp_path / "buildings.gpkg"
    base = predict(cfgp, data, probabilities=True)
    cols = [c for c in base.columns if c.startswith("proba_LogisticRegression_")]
    assert len(cols) == 2 and np.allclose(base[cols].sum(axis=1), 1)
    shifted = predict(cfgp, data, priors={"area": {"CR": 0.01, "M": 0.99}}, probabilities=True)
    assert (shifted["pred_LogisticRegression"] == "M").mean() >= (base["pred_LogisticRegression"] == "M").mean()
    assert shifted[cols[0]].mean() < base[cols[0]].mean()
    em = predict(cfgp, data, em_priors=True)
    assert len(em) == len(base)


PAPER_MAIN_YAML = """
random_state: 42
n_splits: 5
label: survey_structural_system
dataset:
  train_path: t.csv
  test_path: t.csv
models:
  enabled: [LogisticRegression, RandomForest, XGBoost, CatBoost, HistGradientBoosting]
  skip_completed: true
cost_matrix:
  fragility_rank: {I: 9, ADO: 8, MUR: 7, M: 6, MR: 5, MCF: 4, CR: 3, S_frame: 2, S: 1, S_light: 0}
  pessimism_factor: 3.0
calibration_objective: f1_macro
"""


def test_paper_config_resolves_to_original_full_search(tmp_path):
    import pandas as pd

    from ml_structural_system.config import load_config
    from ml_structural_system.models import get_pipeline_class
    from ml_structural_system.models.base import PAPER_DEFAULT_POINTS

    pd.DataFrame({"survey_structural_system": [0, 1], "f": [1.0, 2.0]}).to_csv(tmp_path / "t.csv", index=False)
    (tmp_path / "main.yaml").write_text(PAPER_MAIN_YAML)
    cfg = load_config(tmp_path / "main.yaml")
    assert cfg.search_mode == "full"
    assert cfg.search_default_point == "paper"
    assert cfg.imbalance_strategies is None and cfg.imbalance_per_model is None
    assert cfg.selection_objective == "macro_f1" and cfg.cv_group_by == "none"
    assert cfg.divisor_fit_on == "validation" and cfg.calibration_method == "none"
    for name in cfg.enabled_models:
        pipe = get_pipeline_class(name)(cfg, tmp_path / "m" / name)
        grid = [{}]
        plan = list(pipe._search_plan(grid, None, {}))
        # every strategy at every grid point, nothing else
        assert [n for n, _ in plan] == list(pipe.cv_strategies)
        assert pipe.cv_strategies.keys() >= {"baseline", "class_weight", "cost_sensitive"}
        assert name in PAPER_DEFAULT_POINTS
