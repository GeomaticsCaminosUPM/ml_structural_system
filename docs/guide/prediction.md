# Predicting new buildings

[`predict`][ml_structural_system.predict.predict] applies trained models to any buildings. They go through the same preparation as the training data, the saved encoder, and each model's tuned decision rule.

```python
import geopandas as gpd
from ml_structural_system.predict import predict

buildings = predict("config.yaml", "new_area.geojson")              # a file or a list of files, any supported format
buildings = predict("config.yaml", gpd.read_file("new_area.gpkg"))  # or a GeoDataFrame
buildings = predict("config.yaml", "new_area.gpkg", models=["XGBoost"])
```

The result is a GeoDataFrame with one `pred_<model>` column per model, holding the class name. Buildings missing a feature are left out and logged.

Geometries are repaired in metres (own metric CRS or UTM zone) and returned in the input CRS for both a path and a GeoDataFrame, and `row_id_original` keeps the input row. From the command line, `mlss predict --data new_area.geojson --output predictions.gpkg` does the same. Without `--data`, it predicts the unlabelled rows held out by `mlss split`.

!!! warning "Same features, same meaning"
    New buildings need the same features as the training data. Footprint features are computed when missing, but height, year and roof material must come with the data, from comparable sources.

## Scores and figures

[`ml_structural_system.figures`](../reference/figures.md) turns predictions into tables, confusion matrices and maps:

```python
from ml_structural_system.figures import (
    test_scores, plot_scores, plot_confusion_matrices, plot_prediction_maps,
)

models = ["LogisticRegression", "RandomForest", "XGBoost"]
test = buildings[buildings["id"].isin(test_ids)]       # test buildings, with the true class in "class"
scores = test_scores(test, "class", models)            # macro F1, accuracy, kappa, TSS
plot_scores(scores).savefig("scores.jpg")
plot_confusion_matrices(test, "class", models).savefig("confusion_matrices.jpg")
plot_prediction_maps(buildings, test, "class", "XGBoost").savefig("maps.jpg")
```

The [Ensanche Quisqueya example](../examples/ensanche-quisquella.md) runs all of this end to end.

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

## Uncertainty columns

Set `predict.uncertainty: true` in the config, or pass `uncertainty=True` to `predict`, to add `entropy_<model>` (normalised by the log of the number of classes) and `margin_<model>` (top two probabilities). If the model has a calibrator, it is applied first. See [Decision rule](../concepts/decision-rule.md).
