# Third-party software

The software below is used by the plugin, the zone model or the training scripts. It is not part of this repository and
is installed separately, except the two libraries marked "in the release file". Licenses as stated by each project.

| Software | Used by | License |
|---|---|---|
| Rhinoceros and Grasshopper (Robert McNeel & Associates) | plugin | commercial software |
| Ladybug Tools: honeybee-core, honeybee-energy, ladybug-core, ladybug-geometry, ladybug-comfort | prediction engine, zone model | AGPL-3.0 |
| PyTorch | prediction engine, training | BSD-style |
| NumPy | prediction engine, training | BSD-3-Clause |
| Python.NET (pythonnet), `Python.Runtime.dll`, in the release file | plugin | MIT |
| Json.NET (Newtonsoft.Json), `Newtonsoft.Json.dll`, in the release file | plugin | MIT |
| EnergyPlus | zone model | BSD-style |
| SciPy, pandas | sampling, analysis | BSD |
| DEAP | hyperparameter search | LGPL |

The versions used in the study are listed in `docs/software.md`.
