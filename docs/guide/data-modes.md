# Data modes

`preprocessing.data` selects how the splits are built (modes A to D). Rows with no label are never used for training in any of them. They are held out and can be predicted at the end (mode E).

| Mode | Options | Use it when |
|---|---|---|
| A | `train_source`, `test_source`, `val_source` | You have three separate labelled files |
| B | `train_source`, `test_source`, `val_size: 0` | You have train and test files and no validation split |
| C | `source`, `train_size`, `val_size`, `test_size`, `seed` | You have one labelled file and want random splits by fraction |
| D | `train_source`, `test_size` and/or `val_size` | You have a train file and want test or validation rows taken from it |
| E | Rows with an empty label in any file | You want predictions for the unsurveyed buildings of the same files |
| F | `predict()` or `mlss predict` | You have a new file with no labels |

Sizes are fractions (`0.2`) or percentages (`20`). If you set `train_size`, then train, validation and test must add up to 1. The split is random and stratified by class (and by `preprocessing.group`). With `id_col: block_id`, whole blocks stay together, which is the spatial split. The run prints the chosen mode and the rows of each split at the start.

Contradictory options stop the run before any data is read. Examples are `source` together with `train_source`, `test_source` together with `test_size` above 0, and `val_source` together with `val_size` above 0.

## Mode A

```yaml
preprocessing:
  data:
    train_source: train.gpkg
    test_source: test.gpkg
    val_source: val.gpkg
```

## Mode B

```yaml
preprocessing:
  data:
    train_source: train.gpkg
    test_source: test.gpkg
    val_size: 0
```

Remove `dataset.val_path` and `dataset.val_gpkg` from the config. Without a validation split, the class-probability divisors are tuned on a 20% holdout of train. The run logs this.

## Mode C

```yaml
preprocessing:
  seed: 42
  data:
    source: buildings.gpkg
    train_size: 70
    val_size: 15
    test_size: 15
```

`test_size: 0` gives an empty test split. Training and prediction work, and `mlss test` and `mlss report` skip the evaluation with a message. `val_size: 0` removes the validation split. Both can be 0.

## Mode D

```yaml
preprocessing:
  data:
    train_source: buildings.gpkg
    test_size: 0.2
    val_size: 0.1
```

Add `val_source: val.gpkg` to use a separate validation file and take only the test rows from the train file.

## Mode E

Label the surveyed buildings and leave the label empty for the others, in any of the files above. `mlss split` writes them to `unlabeled_df.gpkg` next to the other splits. After training:

```bash
mlss predict --config config.yaml --output predictions.gpkg
```

## Mode F

```bash
mlss predict --config config.yaml --data new_area.geojson --output predictions.gpkg
```

```python
from ml_structural_system.predict import predict
buildings = predict("config.yaml", "new_area.geojson")
```

Geometries are repaired the same way as in training. See [Preparing data](data.md#file-formats).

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
