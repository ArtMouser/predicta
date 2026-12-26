# Results of the two test buildings

This folder holds the data behind the results of the two test buildings: the floor test building and Eder 11, a six-story
residential building. Each building was optimized twice at three context levels, once with simulation (the simulation-driven
optimization) and once with the surrogate model (the prediction-driven optimization), and the designs of the prediction-driven
optimization were simulated afterwards. The tables give the design variables of every design with its simulated and predicted
values. The scripts in `analysis/` recompute the reported measures from these tables.

## Conventions

| Item | Meaning |
|---|---|
| Context levels | `no_shades_no_context`: no shading elements and no surroundings; `no_context`: the shading elements of the building, no surroundings; `shades_and_context`: shading elements and surrounding buildings |
| EUI | energy use intensity of the building, kWh/m²·year: the area-weighted mean of the room values |
| TA (room mean) | thermal autonomy of the building, %: the mean of the room values; this is the objective of the optimizations |
| TA (area-weighted) | thermal autonomy of the building, %: the room values weighted by floor area |
| Errors | predicted value minus simulated value; in kWh/m²·year for the EUI and in percentage points (pp) for the TA |
| Glazing area | total glazing area of the building, m² |
| `index`, `generation`, `individual` | position of a design in an optimization run of 50 designs per generation: `index` = (`generation` − 1) × 50 + (`individual` − 1) |
| Design variables | the values set by the optimizer on the sliders of the parametric model: 20 for the floor test building (thesis Table 10.1) and 18 for Eder 11 (thesis Table 11.1) |
| `_simulated`, `_predicted` | value from the EnergyPlus simulation of the design; value predicted by the plugin |

## floor_test_building/

One file per context level (`<level>` in the file name).

| File | Rows | Content | Feeds |
|---|---|---|---|
| `candidates_<level>.csv` | 2,000 | all designs of the prediction-driven optimization (40 generations): `index`, `generation`, `individual`, the 20 design variables, `eui_simulated`, `ta_simulated`, `eui_predicted`, `ta_predicted` (room mean), `ta_area_weighted_predicted`, `rooms` (number of rooms of the model of the design, 10 to 12) | Figure 10.4, Table 10.3, Figure 10.7 |
| `simulation_driven_population_<level>.csv` | 2,000 | all designs of the simulation-driven optimization: `index`, `generation`, `individual`, the 20 design variables, `eui_simulated`, `glazing_area`, `ta_simulated` | Figure 10.7 |
| `last_generation_simulation_driven_<level>.csv` | 50 | last generation of the simulation-driven optimization: `eui`, `ta`, `glazing_area` (simulated) | Figure 10.5, Table 10.4 |
| `last_generation_prediction_driven_<level>.csv` | 50 | last generation of the prediction-driven optimization: `eui_predicted`, `ta_predicted`, `glazing_area`, `eui_simulated`, `ta_simulated` | Figures 10.5 and 10.6, Table 10.4 |
| `perroom_design_1503_<level>.csv` | 10 | the rooms of design 1503 (see below) | Figures 12.2 and 12.3 |
| `building_level_design_1503.csv` | 18 | building values and error terms of design 1503 at the three levels | Figure 12.6 |

## eder11/

| File | Rows | Content | Feeds |
|---|---|---|---|
| `candidates_<level>.csv` | 1,000 | all designs of the prediction-driven optimization (20 generations): `index`, `generation`, `individual`, the 18 design variables, `eui_simulated`, `ta_simulated`, `ta_area_weighted_simulated`, `eui_predicted`, `ta_predicted`, `ta_area_weighted_predicted` | Figure 11.6, Table 11.3, Figure 11.10, Table 12.1 |
| `simulation_driven_population_<level>.csv` | 1,000 | all designs of the simulation-driven optimization: `index`, `generation`, `individual`, the 18 design variables, `eui_simulated`, `glazing_area`, `ta_simulated` | Figure 11.10 |
| `lhs_designs_<level>.csv` | 200 | 200 designs drawn by Latin hypercube sampling from the design space, the same designs at the three levels: `index`, the 18 design variables, simulated and predicted values as above | Figure 11.7, Table 11.3, Table 12.1 |
| `last_generation_simulation_driven_<level>.csv` | 50 | last generation of the simulation-driven optimization: `index`, `eui`, `ta`, `ta_area_weighted`, `glazing_area` (simulated) | Figures 11.8 and 11.11, Tables 11.4 and 11.5 |
| `last_generation_prediction_driven_<level>.csv` | 50 | last generation of the prediction-driven optimization: `index`, `eui_predicted`, `ta_predicted`, `ta_area_weighted_predicted`, `glazing_area`, `eui_simulated`, `ta_simulated`, `ta_area_weighted_simulated`; the design variables are in `candidates_<level>.csv` under the same `index` | Figures 11.8 and 11.9, Tables 11.4 and 11.5 |
| `last_generation_repeat_run_<level>.csv` | 50 | last generation of the repeat run with a second random seed: `index`, the 18 design variables, then the columns of the previous file | Figure 11.11, Tables 11.4 and 11.5 |
| `perroom_analyzed_design_<level>.csv` | 126 | the rooms of the analyzed design, 21 rooms on each of six stories (see below) | Figures 12.4 and 12.5 |
| `building_level_analyzed_design.csv` | 18 | building values and error terms of the analyzed design at the three levels | Figure 12.6, Table 12.1 |

The analyzed design is the design with `index` 954 of the optimization with shades and context.

## Per-room tables

One design of each building was examined room by room: design 1503 of the floor test building (`index` 1503 of the
optimization with shades and context) and the analyzed design of Eder 11. For every room, three values of each indicator are
given: the value of the real room in the simulated building, the value of the rectangle to which the conversion algorithm
simplifies the room, simulated alone with the zone model, and the predicted value. Two error terms follow from them, and their
sum is the total error.

| Column | Meaning |
|---|---|
| `room` | label of the room; for Eder 11 the label of thesis Figure 11.4 (the same on every story) |
| `story` | story of the room, 1 to 6 (Eder 11 only) |
| `area` | floor area of the room, m² |
| `sub_model` | key of the sub-model selected for the room: number of exterior sides, their letters, insulation thickness, glazing type |
| `ta_real_room`, `eui_real_room` | simulated value of the room in the building |
| `ta_rectangle`, `eui_rectangle` | simulated value of the rectangle of the room |
| `ta_predicted`, `eui_predicted` | predicted value of the room |
| `ta_representation_term`, `eui_representation_term` | rectangle minus real room |
| `ta_model_term`, `eui_model_term` | prediction minus rectangle |
| `ta_total`, `eui_total` | prediction minus real room |

TA in %, its terms in pp; EUI and its terms in kWh/m²·year. The building-level files give the same quantities for the whole
building: `ta_room_mean`, `ta_area_weighted` and `eui` (area-weighted) for the real building, the rectangles and the prediction,
and the three terms.

## generation_means/

`floor_test_building.csv` and `eder11.csv`: mean EUI and mean TA (room mean) of every generation at the three levels (column
`Test`), for the simulation-driven optimization (simulated values) and the prediction-driven optimization (predicted and
simulated values). Figures 10.7 and 11.10.

## zone_verification/

`rooms.csv`: the 31 rooms of the two test buildings (10 of the floor test building, 21 of one story of Eder 11), each simulated
alone as the real room and as its rectangle, without shades and context: sub-model key, floor area (m²), EUI of both
(kWh/m²·year) with the deviation of the rectangle in per cent of the real room, TA of both (%) with the deviation in pp.
`summary.csv`: mean and maximum absolute deviations per building. Figure 8.4.

## tables/

The measures as printed in the thesis tables, at full precision.

| File | Content | Thesis |
|---|---|---|
| `accuracy_floor_test_building.csv` | error measures over the 2,000 candidates per level | Table 10.3 |
| `front_metrics_floor_test_building.csv` | hypervolume of the two last generations, their ratio, share of prediction-driven designs not surpassed | Table 10.4 |
| `accuracy_eder11.csv` | error measures over the 1,000 candidates and over the 200 Latin-hypercube designs, per level | Table 11.3 |
| `front_metrics_eder11.csv` | front measures on both TA scales, for the first run (seed 1) and the repeat run (seed 10) | Table 11.4 |
| `last_generation_means_eder11.csv` | means and extremes of the last generations | Table 11.5 |
| `run_times.csv` | duration of the twelve optimizations and the ratio simulation-driven to prediction-driven | Chapters 10 and 11 |

Columns of these tables: `MBE` mean bias error; `SD_err` standard deviation of the error; `MAE` mean absolute error; `MaxAE`
maximum absolute error; `CV_RMSE_%` root mean square error in per cent of the mean simulated value; `r2` squared correlation of
predicted and simulated values; `R2` coefficient of determination; `HV_sim`, `HV_pred_true` hypervolume of the simulation-driven
and of the prediction-driven last generation, both from simulated values; `HV_ratio` their ratio; `nondominated_%` share of the
prediction-driven designs that no simulation-driven design surpasses; `N_sim`, `N_pred` number of designs.

## analysis/

`metrics.py` holds the error measures and the front measures (exact hypervolume in three objectives; the reference point is
shared by the two compared sets: the worst value of both in every objective plus 5 % of their span). `recompute.py` reads the
tables of this folder and prints the error measures, the front measures, the building-level error terms and the zone-level
deviations:

```
python analysis/recompute.py
```

It requires numpy and pandas.
