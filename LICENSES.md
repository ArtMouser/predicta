# Licenses

This repository is published under two licenses.

| Part | License | Text |
|---|---|---|
| Source code: `Components/`, `PythonBridge/`, `Logging/`, `python_backend/`, `installer/`, `zone_model/` except `zone_model/resources/`, `training/`, `results/analysis/`, `examples/*.py`, `examples/predict_floor_design/predict.py`, `Predicta.csproj`, `PredicaInfo.cs` | GNU Affero General Public License, version 3 (AGPL-3.0) | `LICENSE` |
| Sub-models: `models/` | Creative Commons Attribution-NonCommercial 4.0 International (CC BY-NC 4.0) | `LICENSE-DATA.txt` |
| Result tables: `results/` except `results/analysis/` | CC BY-NC 4.0 | `LICENSE-DATA.txt` |
| Example inputs: `examples/predict_floor_design/inputs/`, `expected.json` | CC BY-NC 4.0 | `LICENSE-DATA.txt` |
| Library of the zone model: `zone_model/resources/` | CC BY-NC 4.0 | `LICENSE-DATA.txt` |
| Documentation: `README.md`, `docs/`, `Icons/` | CC BY-NC 4.0 | `LICENSE-DATA.txt` |

Copyright © 2026 Artem Verkhovskiy.

## The built plugin

The release file `Predicta.gha` is built from the source code and contains the 180 sub-models as embedded files. The code
in it is under the AGPL-3.0; the sub-models in it are under CC BY-NC 4.0, as in `models/`.

## Commercial use

The CC BY-NC 4.0 license does not permit use for commercial purposes. Use of the sub-models for commercial purposes,
including paid design work, requires the permission of the author: verkhovskiy@campus.technion.ac.il.

## Third-party software

The plugin uses the software listed in `THIRD-PARTY.md`. None of it is included in this repository, with two exceptions
in the release file: `Python.Runtime.dll` (Python.NET) and `Newtonsoft.Json.dll` (Json.NET), both under the MIT license.
