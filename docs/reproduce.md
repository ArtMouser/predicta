# Reproducing the results

Three checks can be repeated with Python alone. They need PyTorch and NumPy; the second also needs honeybee-core,
honeybee-energy and ladybug-geometry (`python_backend/requirements.txt`); the third needs pandas.

## 1. Test accuracy of the 180 sub-models

Download the 15 archives of the dataset (https://doi.org/10.5281/zenodo.25668994) into one folder and run

```
python examples/evaluate_submodels.py <folder with the archives> accuracy.csv
```

The script reads the test file of every subset from the archives, runs its two sub-models and prints the maximum
absolute error, the mean absolute error, the mean bias error and the coefficient of determination of each. The values
equal those of `models/models.csv`. Expected last lines:

```
EUI: 90 sub-models, MAE 0.0534 to 0.1563
TA: 90 sub-models, MAE 0.2182 to 0.3892
```

## 2. Prediction of one building design

```
python examples/predict_floor_design/predict.py
```

The script runs the prediction engine of the plugin on one design of the floor test building, design 1503 of
`results/floor_test_building/`, at the three context levels, and compares the building values with `expected.json`:

| Context level | EUI (kWh/m²·year) | TA, room mean (%) | TA, area-weighted (%) |
|---|---|---|---|
| No shades and no context | 24.1280 | 72.9387 | 71.0138 |
| No context | 23.6164 | 72.9494 | 71.0219 |
| Shades and context | 22.4430 | 64.9206 | 63.9824 |

The inputs in `examples/predict_floor_design/inputs/` are the objects that the Predicta component receives in
Grasshopper for this design: the Honeybee model, the shading elements and the context, with an insulation thickness of
0.05 m and double glazing.

## 3. The measures reported for the two test buildings

```
python results/analysis/recompute.py
```

The script reads the tables of `results/` and prints the error measures of the predictions and the measures of the
last generations for the floor test building and for Eder 11. `results/README.md` describes every table.

## What these checks do not repeat

- The simulation of the dataset: it needs EnergyPlus, the weather file and a computing cluster (`zone-model.md`).
- The training of the sub-models: no random seed was set in the training scripts, so a new training gives a sub-model of
  similar, not identical, accuracy.
- The optimizations of the two test buildings: they need Rhinoceros, Grasshopper, Ladybug Tools, the optimizer and the
  parametric building models.
