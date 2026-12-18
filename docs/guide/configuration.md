# Configuration

Everything is set in one YAML file per experiment. Relative paths are resolved from the file's folder.

!!! tip "Sharing settings"
    A config can start with `extends: ../main.yaml`. It inherits every key of that file and overrides only what it sets itself. Dictionaries are merged key by key. A list can remove items from the inherited one with `{exclude: [...]}`, for example `feature_columns: {exclude: [roof_material, year]}`.

## Top level

| Key | Default | Meaning |
|---|---|---|
| `extends` | | Parent configuration to inherit from |
| `label` | required | Label column of the preprocessed data |
| `random_state` | `42` | Seed of folds, resampling and models |
| `n_splits` | `5` | Cross-validation folds |
| `models_dir` | `trained_models` | Where trained models are saved, one folder per model |
| `calibration_objective` | see meaning | What the decision rule optimizes: `f1_macro` (maximize macro F1) or `expected_cost` (minimize the cost matrix). If unset: `f1_macro`, or `expected_cost` when a `cost_matrix` is configured |

### `dataset`

Where `mlss preprocess` writes, and the other steps read, the data.

| Key | Meaning |
|---|---|
| `train_path`, `test_path` | Preprocessed training and test CSVs (required) |
| `val_path` | Preprocessed validation CSV. When set, the decision rule is tuned on it. Otherwise on a 20% holdout of the training set |
| `train_gpkg`, `val_gpkg`, `test_gpkg` | Raw splits with geometry, used for per-group test scores and maps |

### `models`

| Key | Default | Meaning |
|---|---|---|
| `enabled` | | Any of `LogisticRegression`, `RandomForest`, `HistGradientBoosting`, `XGBoost`, `CatBoost` |
| `skip_completed` | `true` | Skip models that already have a final model on disk |
| `start_from_model` | | Start the run from this model |

### `mlflow`

Every cross-validation run is logged to [MLflow](https://mlflow.org).

| Key | Default | Meaning |
|---|---|---|
| `db_path` | `mlflow.db` | SQLite database of the runs |
| `tracking_uri` | from `db_path` | Use another MLflow server instead |
| `experiment_cv`, `experiment_final` | `multiclass_model_selection`, `final_evaluation` | MLflow experiment names |
| `hyperparam_db_path`, `hyperparam_tracking_uri`, `hyperparam_experiment_cv` | | Take the selected hyperparameters from another experiment's runs |

### `assessment`

| Key | Default | Meaning |
|---|---|---|
| `bootstrap.n_samples` | `1000` | Bootstrap resamples of the confidence intervals |
| `bootstrap.confidence` | `0.95` | Confidence level |
| `bootstrap.models` | all | Models to bootstrap |

### `cost_matrix`

Optional. Adds a cost-sensitive imbalance strategy, and enables `calibration_objective: expected_cost`.

| Key | Default | Meaning |
|---|---|---|
| `fragility_rank` | | Rank of each class by seismic fragility (higher is more fragile) |
| `pessimism_factor` | `3.0` | How much more it costs to predict a class less fragile than the true one |
| `label_encoding` | | Fixed class-to-code mapping, also used to name the classes in reports |

### Probability and search options

All of these are optional. The defaults reproduce the earlier behavior.

```yaml
imbalance:
  strategies: [none, class_weight, smote, smote_tomek, cost_sensitive]
selection_objective: log_loss
cv:
  group_by: spatial_cell
  cell_size: 500
decision_rule:
  fit_on: out_of_fold
probability_calibration:
  method: auto
evaluation:
  reliability: true
predict:
  uncertainty: true
```

| Key | Default | Meaning |
|---|---|---|
| `imbalance.strategies` | each model's own list | Strategies compared in the search, for every model. Choose from `none`, `class_weight` (inverse frequency), `smote`, `smote_tomek`, `cost_sensitive` (needs `cost_matrix`). The strategy is searched like a hyperparameter. Without this key, boosted models try `none`, `class_weight`, `smote` and `smote_tomek`, the balanced random forest only the first two, and `cost_sensitive` is added when a `cost_matrix` exists |
| `imbalance.per_model` | | Strategy list per model, for example `LogisticRegression: [none, class_weight]`. Wins over `imbalance.strategies` for that model |
| `search.mode` | `full` | `full` runs every strategy at every grid point. `two_stage` compares all strategies at one hyperparameter point, then runs the full grid with the winning strategy only |
| `search.default_point` | `paper` | Point where strategies are compared in `two_stage`. `paper` uses built-in points (CatBoost depth 6, learning rate 0.1, l2 1. XGBoost max depth 6, learning rate 0.1, min child weight 1. RandomForest depth 12, min split 2, `sqrt` features. HistGradientBoosting learning rate 0.1, depth 6, min leaf 10. LogisticRegression C 1). `middle` uses the middle grid point. A dict per model, for example `XGBoost: {max_depth: 6, learning_rate: 0.1, min_child_weight: 1}`, sets it explicitly. It has no effect in `full` mode, which is the default and the paper search |
| `selection_objective` | `macro_f1` | What ranks strategies and hyperparameters: `macro_f1` (higher is better) or `log_loss` (lower is better, logged as `mean_log_loss`) |
| `cv.group_by` | `none` | `spatial_cell` keeps buildings of one square cell in the same fold. Any other value is a column of `dataset.train_gpkg`. Needs `train_gpkg` with the same rows as the training split |
| `cv.cell_size` | `500` | Cell side in metres for `spatial_cell` |
| `decision_rule.enabled` | `true` | Set `false` to predict the plain argmax, with all divisors 1 |
| `decision_rule.fit_on` | `validation` | `validation` fits the divisors on the validation split (or a 20 percent holdout of train). `out_of_fold` fits them on out-of-fold predictions of the chosen configuration |
| `probability_calibration.method` | `none` | `temperature`, `temperature_bias`, `vector` or `auto`. The calibrator is fitted on out-of-fold predictions by log loss. `auto` keeps the kind with the lowest out-of-fold log loss |
| `evaluation.reliability` | `false` | The test stage also writes `reliability_test.json` and logs log loss, Brier score and ECE |
| `predict.uncertainty` | `false` | `predict` adds `entropy_<model>` and `margin_<model>` columns |
| `predict.probabilities` | `false` | `predict` adds one `proba_<model>_<class>` column per class (calibrated) |
| `predict.priors` | | Class prior correction, see below |

### Class priors at predict

The training class shares are stored with each model as `class_prior_<Model>.json`. Give the class shares of the area to correct for a different distribution:

```yaml
predict:
  priors:
    area: {RC: 0.2, MRC: 0.5, "SL/W": 0.2, "E/I/MUR": 0.1}   # whole area, shares sum to 1
    polygons: districts.geojson     # optional, columns named after classes hold the shares
    polygons_crs: EPSG:4326         # only for shapes without a CRS
  # em: true                        # no shares given, estimate the prior from the predictions
```

The same structure goes in `mlss predict --priors priors.yaml` (also JSON), `mlss predict --em-priors`, or the `priors` and `em_priors` arguments of `predict`. In Python, `polygons` can also be a GeoDataFrame or a list of `{"geometry": shapely_shape_or_geojson_dict, "shares": {...}}`. Polygons are reprojected to the CRS of the buildings. A file or table without a CRS needs `polygons_crs`. See [Decision rule](../concepts/decision-rule.md).

## `preprocessing`

| Key | Default | Meaning |
|---|---|---|
| `label` | required | Label column of the raw data |
| `seed` | `42` | Seed of the split |
| `label_values` | | Allowed classes after the replacements |
| `label_replacements` | | Survey code to class. `None` drops the building |
| `min_class_fraction` | `0.04` | Classes rarer than this share of labeled buildings are dropped |
| `min_class_size_per_split` | `0` | Classes with fewer buildings in any split are dropped |
| `feature_columns` | | Features used by the models |
| `compute_missing_features` | `true` | Compute missing footprint features with footprint_attributes |
| `ignore_features` | | Columns never used as features |
| `id_col` | | Column whose groups stay in one partition, normally `block_id` |
| `group` | | Columns added to the stratification of the split, e.g. `city` |
| `ordinal_feature_mappings` | | Ordered categories, e.g. `code_quality: [pre_code, low_code, medium_code, high_code]` |
| `categorical_feature_mappings` | | Allowed categories of one-hot features |
| `numeric_feature_ranges` | | Allowed range of numeric features, e.g. `year: [1900, 2050]`. Values are rounded to whole numbers |

### `preprocessing.data`

| Key | Default | Meaning |
|---|---|---|
| `source` | | One file or a list, split automatically into training, validation and test |
| `train_source`, `test_source`, `val_source` | | Alternatively, separate training, test and validation files (transfer to a new area). See [Data modes](data-modes.md) |
| `train_size` | | Optional. If set, train, validation and test sizes must add up to 1 |
| `test_size` | `0.2` | Share of labeled buildings for test. `0` skips the test split |
| `val_size` | | Share of labeled buildings for validation. `0` or empty skips it |
| `code_type` | | `costa_rica`, `guatemala` or `dominican_republic`, to derive `code_quality` from `year`. Can be a mapping from file to country |
| `max_per_group`, `min_per_label` | | Cap the buildings per group and split, keeping at least `min_per_label` (default 5) per class |

Top-level keys also include `fast` (default `false`). Set it to `true` or pass `--fast` to `mlss train` for 3 CV folds and at most 4 grid points per strategy. It is much quicker, but the chosen hyperparameters can differ from the full search used for the paper.

## Complete example

```yaml
--8<-- "examples/ensanche_quisquella/config.yaml"
```

## One file per city

Provide one separate file per city (or area), each with its own CRS. Distances and areas are computed in metres in a local UTM CRS, and one file gets one CRS, so a file must not mix areas too far apart for one UTM zone. Rule: if the building centroids of a file fall in more than one UTM zone (zone number or hemisphere, no tolerance), a warning names the file and the share of buildings per zone, and the whole file is processed in the zone with most centroids. Distances and areas are then less accurate away from that zone's central meridian, so split the file per city. A file already in a metric projected CRS (a national grid, UTM) is kept in it, Web Mercator and non-metric CRSs use the file's UTM zone. Outputs keep the input CRS. Every file is processed alone, so adding another city never changes the result of the first.

```yaml
preprocessing:
  data:
    train_source: [lima.gpkg, quito.gpkg]   # one file per city
    test_source: bogota.gpkg
```

```python
for city in ["lima", "quito"]:
    out = predict("config.yaml", f"{city}_new.gpkg")   # one call per city
```
