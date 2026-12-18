<p align="center"><img src="docs/assets/banner.jpg" alt="ml_structural_system: predict the structural system of buildings from footprints and low-cost attributes" width="100%"></p>

<p align="center">
  <a href="LICENSE"><img alt="License: EUPL-1.2" src="https://img.shields.io/badge/license-EUPL--1.2-111?style=flat-square"></a>
  <a href="https://github.com/GeomaticsCaminosUPM/ml_structural_system/actions/workflows/tests.yml"><img alt="CI" src="https://github.com/GeomaticsCaminosUPM/ml_structural_system/actions/workflows/tests.yml/badge.svg?branch=main"></a>
  <a href="https://geomaticscaminosupm.github.io/ml_structural_system/"><img alt="Docs" src="https://github.com/GeomaticsCaminosUPM/ml_structural_system/actions/workflows/docs.yml/badge.svg?branch=main"></a>
  <img alt="Python 3.12+" src="https://img.shields.io/badge/python-3.12%2B-111?style=flat-square">
</p>

Predict the structural system of individual buildings from their footprint, their neighbors and a few low-cost attributes such as height. You choose the classes (adobe, reinforced concrete, masonry, steel, or any other) in `config.yaml`.

The library is used in the paper *Scaling sparse field surveys of building structural systems to whole cities using footprints and remote sensing*. Its experiments, data and figures are in [ml_structural_system_paper](https://github.com/GeomaticsCaminosUPM/ml_structural_system_paper), and its results can be explored with maps in a [Google Colab notebook](https://colab.research.google.com/github/GeomaticsCaminosUPM/ml_structural_system_paper/blob/main/paper_results.ipynb).

![Maps](examples/ensanche_quisquella/output/maps.jpg)

## What it does

1. **Split**: computes missing footprint features with [footprint_attributes](https://github.com/GeomaticsCaminosUPM/footprint_attributes), groups touching buildings into blocks, maps survey codes to classes and splits the labeled buildings into training, validation and test sets made of whole blocks.
2. **Train**: five models (logistic regression, balanced random forest, histogram gradient boosting, XGBoost, CatBoost). Each one gets a cross-validated search over hyperparameters and imbalance strategies (class weights, Synthetic Minority Over-sampling Technique (SMOTE), SMOTE followed by Tomek-link cleaning), then class-probability divisors tuned on the validation set to maximize macro F1.
3. **Test and assess**: macro F1, accuracy, Cohen's κ and the True Skill Statistic on the test set, agreement between models, bootstrap confidence intervals and feature importance.
4. **Predict**: applies the trained models to any buildings, surveyed or not (`mlss predict`).
5. **Check labels** (optional): flags surveyed buildings that the models contradict, on an interactive map for review.

XGBoost and CatBoost train on the GPU when CUDA is available. Their standard wheels already include GPU support on Linux and Windows.

Without a GPU, 3 models with about 7000 surveyed buildings take around 45 minutes (XGBoost alone runs 160 CV fits). `mlss train --fast` uses 3 CV folds and at most 4 grid points per strategy, which is much quicker but can pick different hyperparameters. The default is unchanged. `--quiet` hides progress bars, and they are off by default when output is not a terminal.

## Data

Buildings can come from GeoPackage, GeoJSON, Shapefile (also zipped), GeoParquet, KML/KMZ, GML, FlatGeobuf, FileGDB, MapInfo, DXF or CSV (WKT or lon/lat). Geometries are repaired in metres (each file in its own metric CRS or UTM zone) and returned in the input CRS. Give one separate file per city (or area): a file whose buildings span more than one UTM zone gets a warning and is processed in the zone with most buildings, since distances and areas are computed in one local UTM CRS per file and are less accurate far from its central meridian. Six modes build the splits: separate train, test and validation files (A), train and test files only (B), one file split by fractions (C), a train file with test or validation rows taken from it (D), prediction of the unlabelled rows of the same files (E) and prediction on a new file (F). `test_size: 0` and `val_size: 0` both work. See [Data modes](docs/guide/data-modes.md) for a config per mode.

```yaml
preprocessing:
  data:
    source: buildings.gpkg
    train_size: 70
    val_size: 15
    test_size: 15
```

Training and prediction must use the same footprint_attributes version.

## Installation

```bash
git clone https://github.com/GeomaticsCaminosUPM/ml_structural_system.git
cd ml_structural_system
uv sync
```

With pip: `pip install git+https://github.com/GeomaticsCaminosUPM/ml_structural_system.git`, or `pip install -r requirements.txt` for the tested versions. Python 3.12 or newer.

## Checking labels

Survey labels can be wrong. `mlss sanity` flags the surveyed buildings for which most models agree on a different class, and writes `sanity_suspects.csv` plus an interactive map (`sanity_check.html`). Each suspect shows every model's vote and a Street View link, and a reviewer can record the right class in the browser and export the corrections as CSV. The map needs the optional `sanity` extra:

```bash
uv sync --extra sanity        # or: pip install "ml-structural-system[sanity]"
mlss sanity --config config.yaml --data survey.gpkg
```

See [Checking labels](docs/guide/sanity.md).

## Quick start

Write a `config.yaml` ([example](examples/ensanche_quisquella/config.yaml)), then:

```bash
mlss split      --config config.yaml --output-dir splits
mlss preprocess --config config.yaml --input-dir splits --output-dir preprocessed_splits
mlss report     --config config.yaml --output-dir report    # train, test and assess
```

```python
from ml_structural_system.predict import predict

buildings = predict("config.yaml", "buildings.gpkg")   # one pred_<model> column per model
```

The input needs footprint polygons and, for training, the surveyed structural system. `height`, `year` and `roof_material` are used only if listed as features.

## Example

> [!WARNING]
> Until the peer-reviewed version of the paper is published, the footprints without a survey label in the example data are not the real ones. Their geometry, height and other attributes have been altered, so they look similar to the buildings of the area but do not match them. The 758 surveyed buildings are real.

`examples/ensanche_quisquella/` trains and tests three models on 758 surveyed buildings in Santo Domingo and draws the maps above. Its data are downloaded from the paper repository on the first run:

```bash
uv run python examples/ensanche_quisquella/run_example.py
```

## Documentation

[geomaticscaminosupm.github.io/ml_structural_system](https://geomaticscaminosupm.github.io/ml_structural_system/) covers the example, the configuration, how the method works and the API, plus a map of the paper's results. To preview it locally, run `uv run mkdocs serve`.

## Tests

```bash
uv run pytest
```

## License

[European Union Public Licence v1.2 (EUPL-1.2)](LICENSE). The example data are the paper's Ensanche Quisqueya survey, downloaded from the paper repository, with the unlabeled footprints altered (see above).
