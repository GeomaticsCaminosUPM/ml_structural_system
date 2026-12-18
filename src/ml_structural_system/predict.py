"""Apply trained models to new buildings, labeled or not."""

from __future__ import annotations

import json
import logging
from collections.abc import Sequence
from pathlib import Path

import geopandas as gpd
import joblib
import numpy as np
import pandas as pd

from .config import load_config
from .priors import correct_proba, load_priors_spec, load_train_prior, training_shares
from .probability import apply_calibrator, load_calibrator
from .probability import uncertainty as uncertainty_of
from .dataset_prep import load_preprocessing_config
from .dataset_prep.blocks import add_block_ids
from .dataset_prep.io import (
    clean_geometries,
    ensure_feature_columns,
    load_tabular_source,
)

logger = logging.getLogger(__name__)


def unlabeled_path(config_path: str | Path) -> Path:
    """Return the file of unlabelled rows that ``mlss split`` wrote next to the train split.

    Raises:
        FileNotFoundError: If the split held out no unlabelled rows.
    """
    cfg = load_config(config_path)
    folder = cfg.train_gpkg.parent if cfg.train_gpkg is not None else Path("splits")
    for ext in (".gpkg", ".csv"):
        if (folder / f"unlabeled_df{ext}").exists():
            return folder / f"unlabeled_df{ext}"
    raise FileNotFoundError(f"No unlabeled_df file in {folder}. The data had no unlabelled rows.")


def predict(
    config_path: str | Path,
    data: str | Path | Sequence[str | Path] | gpd.GeoDataFrame,
    models: Sequence[str] | None = None,
    uncertainty: bool | None = None,
    priors: dict | str | Path | None = None,
    em_priors: bool = False,
    probabilities: bool | None = None,
) -> gpd.GeoDataFrame:
    """Predict the structural system of every building in ``data``.

    The buildings go through the same preparation as the training data:
    missing footprint features are computed with footprint_attributes and
    ``code_quality`` is derived from ``year`` when the config sets a
    ``code_type``. They are then encoded with the preprocessor fitted on the
    training split, and each model applies its tuned class-probability
    divisors. Run ``mlss preprocess`` and ``mlss train`` (or ``mlss report``)
    on the config first.

    Args:
        config_path: The experiment's ``config.yaml``.
        data: A path in any supported format (GeoPackage, GeoJSON, Shapefile,
            GeoParquet, KML, GML, FlatGeobuf, FileGDB, MapInfo, DXF, CSV), a list
            of paths, or a GeoDataFrame. Geometries are projected to UTM and
            repaired in both cases.
            Pass every footprint of the area, since neighbor features depend
            on the buildings around each one.
        models: Models to apply. Defaults to the config's enabled models.
        uncertainty: Add the columns ``entropy_<model>`` and ``margin_<model>``.
            Defaults to ``predict.uncertainty`` in the config, which is False.
        priors: Class prior correction. A dict, or a YAML or JSON file, with
            ``area`` (class shares of the whole area) and ``polygons`` (a
            GeoJSON or GeoPackage file whose columns named after classes hold
            the shares, a GeoDataFrame, or a list of
            ``{"geometry": shape, "shares": {...}}``), and ``polygons_crs`` for
            shapes without a CRS. Defaults to ``predict.priors`` in the config.
            See :mod:`ml_structural_system.priors`.
        em_priors: Estimate the class prior from the predictions with EM when no
            priors are given.
        probabilities: Add one ``proba_<model>_<class>`` column per class.
            Defaults to ``predict.probabilities`` in the config, which is False.

    Returns:
        The buildings that have every feature, with one ``pred_<model>``
        column per model holding the predicted class name, plus the two
        uncertainty columns per model when requested. Buildings with a
        missing feature are left out and logged.
    """
    cfg = load_config(config_path)
    if uncertainty is None:
        uncertainty = cfg.predict_uncertainty
    if probabilities is None:
        probabilities = cfg.predict_probabilities
    spec = load_priors_spec(priors) if priors is not None else cfg.predict_priors
    if em_priors:
        spec = {**(spec or {}), "em": True}
    prep = load_preprocessing_config(config_path)
    features = list(prep.feature_columns)

    if isinstance(data, gpd.GeoDataFrame):
        gdf = clean_geometries(data)
        if "block_id" not in gdf.columns:
            gdf = add_block_ids(gdf)
        gdf = ensure_feature_columns(gdf, features, code_type=prep.code_type, source_label="data",
                                     compute_missing_features=prep.compute_missing_features)
    else:
        paths = [data] if isinstance(data, (str, Path)) else list(data)
        gdf = load_tabular_source([str(p) for p in paths], features, prep.code_type,
                                  compute_missing_features=prep.compute_missing_features)

    x = gdf[features].copy()
    for col in prep.numeric_feature_ranges:  # rounded to whole numbers, as in training
        if col in x.columns:
            x[col] = x[col].round()

    prep_dir = Path(cfg.train_path).parent
    preprocessor = joblib.load(prep_dir / "preprocessor.pkl")
    label_encoder = joblib.load(prep_dir / "label_encoder.pkl")
    meta_path = prep_dir / "preprocessing.json"
    if meta_path.exists():
        columns = json.loads(meta_path.read_text())["feature_names"]
    else:
        columns = [c for c in pd.read_csv(cfg.train_path, nrows=0).columns if c != cfg.label]
    x_enc = pd.DataFrame(preprocessor.transform(x), columns=columns, index=gdf.index)

    class_names = [str(c) for c in label_encoder.classes_]
    out = gdf.copy()
    for name in models or cfg.enabled_models:
        work_dir = Path(cfg.models_dir) / name
        model = joblib.load(work_dir / f"model_final_{name}.pkl")
        thresholds_path = work_dir / f"thresholds_{name}.npy"
        if hasattr(model, "predict_proba"):
            raw = model.predict_proba(x_enc)
            if spec:
                train_prior = load_train_prior(work_dir / f"class_prior_{name}.json")
                if train_prior is None:  # model trained before the prior was stored
                    train_prior = training_shares(cfg.load_data("train")[1], raw.shape[1])
                raw = correct_proba(raw, train_prior, spec, gdf, class_names)
            divisors = np.load(thresholds_path) if thresholds_path.exists() else np.ones(raw.shape[1])
            codes = (raw / divisors).argmax(axis=1)  # the label uses the raw probabilities
            proba = apply_calibrator(raw, load_calibrator(work_dir / f"calibrator_{name}.json"))
        else:
            proba = None
            codes = np.asarray(model.predict(x_enc)).ravel().astype(int)
        if uncertainty and proba is not None:
            out[f"entropy_{name}"], out[f"margin_{name}"] = uncertainty_of(proba)
        if probabilities and proba is not None:
            for j, cname in enumerate(class_names):
                out[f"proba_{name}_{cname}"] = proba[:, j]
        out[f"pred_{name}"] = label_encoder.inverse_transform(codes)
    return out
