# Predicta

Predicta is a plugin for Grasshopper that predicts the energy use intensity (EUI) and the thermal autonomy (TA) of the
rooms of a residential building model. It replaces the building performance simulation in a building performance
optimization: every candidate design is evaluated by a zone-based surrogate model, without simulating the building and
without retraining the model for the project.

The plugin, the surrogate model and their validation on two residential buildings are described in a paper by
A. Verkhovskiy, A. Yezioro and I. G. Capeluto. Its reference will be added here when it is published.

This repository holds version 1.0.14, the version with which the results of that study were produced.

Predicta was developed by Artem Verkhovskiy as part of his doctoral research at the Faculty of Architecture and Town
Planning, Technion – Israel Institute of Technology, supervised by Abraham Yezioro and Isaac Guedi Capeluto. The research
is reported by the three authors in the paper named above.

## What the plugin does

1. It divides the building model into thermal zones, one per room, and simplifies each zone to a rectangle
   (the model-to-data conversion algorithm, M2DC).
2. It measures the inputs of the surrogate model for each zone: width, length, height and rotation and, for each exterior
   side, the window-to-wall ratio, the shade size, the context-to-sky ratio, the sky view and the adiabatic share.
3. It selects the sub-model of each zone by its exterior sides, insulation thickness and glazing type, and predicts the
   EUI and the TA of the zone.

The surrogate model consists of 180 sub-models: one for the EUI and one for the TA for each of 90 subsets of the design
space (15 combinations of exterior sides × 3 insulation thicknesses × 2 glazing types).

## Scope

The sub-models were trained on simulated zones of one building type in one climate. Predictions are valid within it:

- rooms of residential buildings, on a floor between other conditioned floors;
- the coastal climate of Israel (weather file of Bet Dagan), with loads, schedules and setpoints based on the Israeli
  standard SI 5282, part 1;
- a heavy masonry exterior wall with 0, 0.025 or 0.05 m of insulation, and single or double glazing;
- zones of 2–16 m in width and length and 2.5–5 m in height, with a shade size of up to 4 m.

A building in another climate or of another type needs a new dataset and new sub-models. See `docs/zone-model.md`.

## Contents

| Folder | Content |
|---|---|
| `Components/`, `PythonBridge/`, `Logging/`, `Icons/`, `Predicta.csproj`, `PredicaInfo.cs` | source of the Grasshopper components (C#) |
| `python_backend/` | the prediction engine (Python): conversion, sub-model selection, prediction |
| `models/` | the 180 sub-models, with their test accuracy in `models.csv` |
| `installer/` | installer script and environment files |
| `zone_model/` | the parametric zone model, the sampling script, the simulation functions that produced the dataset, and the library of constructions, program and schedules |
| `training/` | the scripts that trained the sub-models and searched their hyperparameters |
| `results/` | result tables of the two test buildings and the scripts that compute the reported measures |
| `examples/` | a test of the sub-models on the dataset, and a prediction of one building design without Rhino |
| `docs/` | documentation |

The dataset of 10,422,192 simulated zones is deposited separately: https://doi.org/10.5281/zenodo.25668994.

## Installation

Requirements: Windows; Rhinoceros 7 or later with Grasshopper; Ladybug Tools for Grasshopper, with which the building
model is prepared; a Python environment with PyTorch and the Ladybug Tools libraries listed in
`python_backend/requirements.txt`.

1. Download `Predicta-1.0.14.zip` from the release page of this repository and extract it.
2. Create the Python environment, for a computer without or with an NVIDIA graphics card:
   `conda env create -f installer/predicta_environment_cpu.yml` or `…_gpu.yml`. The environment is named `predicta`.
3. Copy `Predicta.gha`, `Python.Runtime.dll` and `Newtonsoft.Json.dll` into the Grasshopper libraries folder
   (`%APPDATA%\Grasshopper\Libraries`). If Windows has blocked the files, unblock them in their properties.
4. Start Rhinoceros and Grasshopper. The components are in the tab "Predicta".

The plugin looks for a conda environment named `predicta`. Another Python installation is set with the line
`PYTHON_DLL=<path to the Python DLL>` in `%APPDATA%\Predicta\config.txt` (template: `config.txt.template`) or with the
environment variable `PREDICTA_PYTHON`. `installer/install_predicta.bat` performs steps 2 and 3 for `Predicta.gha`.

## Use

In Grasshopper, connect to the component "Predicta ML":

| Input | Content |
|---|---|
| Model | the Honeybee model of the building: rooms with their apertures |
| Shades | the shading elements of the building (balconies, overhangs), as Honeybee shades; optional |
| Context | the surrounding buildings, as Honeybee shades; optional |
| Insulation | insulation thickness in m: 0, 0.025 or 0.05 |
| Glazing Type | 0 for single, 1 for double glazing |

The component returns, per room, the EUI in kWh/m²·year, the TA in % and the floor area in m². Building values are
formed in the Grasshopper definition from these lists; see `docs/plugin.md`. In an optimization, the building values are
connected to the optimizer as objectives, and every candidate design is one solve of the component.

Without Rhino, `examples/predict_floor_design/predict.py` runs the same prediction engine on an exported building model.

## Reproducing the results

`docs/reproduce.md` describes three checks that need no Rhino: the test accuracy of the 180 sub-models on the dataset,
the prediction of one design of the floor test building, and the measures reported for the two test buildings.

## How to cite

- Software: Verkhovskiy, A. Predicta: a Grasshopper plugin for the prediction of building performance with a zone-based
  surrogate model, version 1.0.14 [software]. Zenodo. https://doi.org/10.5281/zenodo.25669229
- Dataset: Verkhovskiy, A. Simulated thermal zones for a zone-based cross-project surrogate model, version 1.0 [dataset].
  Zenodo. https://doi.org/10.5281/zenodo.25668994
- Paper: its reference will be added here when it is published.

The file `CITATION.cff` holds the same information in machine-readable form.

## Acknowledgment

The library of constructions, materials, program and schedules of the zone model was provided by Abraham Yezioro.

## License

- The source code (plugin, prediction engine, zone model, training and analysis scripts) is licensed under the GNU Affero
  General Public License, version 3 (`LICENSE`).
- The sub-models (`models/`), the result tables (`results/`), the example inputs and the documentation are licensed under
  the Creative Commons Attribution-NonCommercial 4.0 International license (`LICENSE-DATA.txt`). The built plugin file
  `Predicta.gha` contains the 180 sub-models, and this license applies to them there as well.

Use of the sub-models for commercial purposes, including paid design work, requires the permission of the author.
See `LICENSES.md`.

## Author and contact

Artem Verkhovskiy (https://orcid.org/0009-0005-0846-3565), Faculty of Architecture and Town Planning, Technion – Israel Institute of
Technology: verkhovskiy@campus.technion.ac.il
