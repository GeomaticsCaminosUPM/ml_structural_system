# Preparing data

## The footprint file

A vector file with **one row per building**. Include every footprint of the surveyed area, not only the surveyed ones: the neighbor features of a building depend on the buildings around it, and unsurveyed buildings can be predicted afterwards.

| Column | Needed | Notes |
|---|---|---|
| `geometry` | yes | Footprint polygons, any coordinate reference system. The file must have one |
| label column | for training | Surveyed structural system. Empty for unsurveyed buildings |
| `id` | recommended | Unique building identifier, kept in the outputs |
| features | yes | The columns listed in `preprocessing.feature_columns` |
| `block_id` | no | Group of touching buildings. Computed when missing |
| `dataset` | no | Source name. Defaults to the file name, used to split each file separately |

See [Data modes](data-modes.md) for the ways to split the data. Several files can be combined (`preprocessing.data.source` accepts a list). They are reprojected to a common coordinate reference system.

## File formats

| Format | Extensions |
|---|---|
| GeoPackage | `.gpkg` |
| GeoJSON | `.geojson`, `.json` |
| GeoJSONSeq | `.geojsonl`, `.geojsons`, `.ndjson` |
| Shapefile, also zipped | `.shp`, `.zip` |
| GeoParquet | `.parquet`, `.geoparquet` |
| KML and KMZ | `.kml`, `.kmz` |
| GML | `.gml` |
| FlatGeobuf | `.fgb` |
| FileGDB | `.gdb` |
| MapInfo | `.tab`, `.mif` |
| DXF | `.dxf` (has no CRS, so use another format or set one first) |
| CSV | `.csv` with a WKT column (`geometry` or `wkt`) or `lon` and `lat` columns, both read as EPSG:4326 |

The formats are read with pyogrio. If the installed GDAL lacks a driver, the error names it. Any other extension raises an error that lists these.

## Geometry repair

Every file goes through the same cleaning, in training and in `predict()`, for a path and for a GeoDataFrame. Rows with empty geometry are dropped. The repair runs in metres (the file's own CRS if metric, else its UTM zone) with `make_valid`, and the result goes back to the input CRS. Multi-part geometries are split into single polygons, and parts that are not polygons are dropped. The column `row_id_original` keeps the input row of each part.

A column called `fid` is renamed to `fid_original` with a warning, since GeoPackage reserves `fid`. Splitting a polygon repeats the other ids, and saving handles that.

## Features

Any numeric, ordinal or categorical column can be a feature. The paper uses 27:

| Group | Columns | Where they come from |
|---|---|---|
| Height | `height` | Your data (meters) |
| Construction era | `year`, `code_quality` | Your data. `code_quality` is derived from `year` when `preprocessing.data.code_type` is set |
| Roof | `roof_material` | Your data |
| Plan shape (18) | `EC8_eccentricityRatio`, `EC8_radiusRatio`, `EC8_compactness`, `ASCE7_setbackRatio`, `ASCE7_holeRatio`, `ASCE7_parallelityAngle`, `GNDTII_beta1_mainShapeSlenderness`, `GNDTII_beta2_setbackRatio`, `GNDTII_beta4_eccentricityRatio`, `GNDTII_beta6_setbackSlenderness`, `CSCR2010_eccentricityRatio`, `NTC23_setbackRatio`, `NTC23_holeRatio`, `polsby_popper`, `convex_hull_irregularity`, `inertia_circle_ratio`, `slenderness_bbox`, `slenderness_inertia` | Computed from the footprint |
| Neighbors (5) | `contact_force`, `contact_confinementRatio`, `contact_angularAcc`, `contact_angle`, `blockPosition` | Computed from the footprints |

With `preprocessing.compute_missing_features: true` (the default), footprint features listed in `feature_columns` but missing from the file are computed with [footprint_attributes](https://github.com/GeomaticsCaminosUPM/footprint_attributes). Height, year and roof material are never estimated: leave them out of `feature_columns` if your data lacks them.

!!! warning "Use one footprint_attributes version"
    Training and prediction must use the same footprint_attributes version. Column names and values can change between versions.

!!! note "Position in the block"
    Recent footprint_attributes versions call the position column `blockPosition`. Older datasets, like the paper's, call it `relativePosition`. Use whichever name your data has in `feature_columns` and `categorical_feature_mappings`.

## Seismic-code level

`code_quality` places each building in the seismic code in force when it was built. Set `preprocessing.data.code_type` to derive it from `year`:

| `code_type` | `low_code` from | `medium_code` from | `high_code` from |
|---|---|---|---|
| `costa_rica` | 1974 | 1986 | 2003 |
| `guatemala` | 1996 | | |
| `dominican_republic` | 1979 | 2011 | |

Earlier buildings are `pre_code`.

## Labels

The classes are yours: nothing in the library fixes them. Survey codes are mapped to the classes the models learn with `preprocessing.label_replacements`, and checked against `preprocessing.label_values`. A replacement to `None` drops the building. For example, the paper groups its codes into four classes (leave `label_values` empty to accept any class):

```yaml
label_values: [ADO, CR, M, S]   # adobe, reinforced concrete, masonry, steel
label_replacements:
  S_light: S      # light steel
  S_frame: CR     # steel frames grouped with reinforced concrete
  MUR: M
  MCF: M
  MR: M
  I: None         # unknown, dropped
```

Classes rarer than `min_class_fraction` of the labeled buildings are dropped, since they cannot be learned or evaluated reliably.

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

## Row identifiers

The package never uses ids from your files (`id`, `fid`, `gid`, `objectid`, ...), because they can repeat or be wrong. Each file gets its own row number in `row_id_original` when it is read, and splits, unlabelled rows and predictions are aligned by it. Your id columns stay as ordinary attributes. `id_col` (for example `block_id`) is a deliberate grouping option: its values are user supplied and are not assumed to identify rows.
