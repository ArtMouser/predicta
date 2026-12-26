# The plugin

## Layers

The plugin has three layers.

1. **Grasshopper.** The architect's definition, in which the parametric building model is built with Ladybug Tools, the
   design parameters are controlled by sliders, the optimizer is connected and the results are read.
2. **Components (C#).** A Predicta component receives the Honeybee model, the shading elements, the context and the
   envelope type from the definition, passes them to the prediction engine and returns its lists as outputs
   (`Components/`, `PythonBridge/`).
3. **Prediction engine (Python).** It performs the model-to-data conversion, the selection of the sub-model of each zone
   and the prediction (`python_backend/`).

The 180 sub-models are loaded once and kept in memory for every later solve. They run on the graphics card when one is
available and on the processor otherwise.

## Components

| Component | Inputs | Outputs |
|---|---|---|
| Predicta ML: conversion, selection and prediction in one solve | Model; Shades (optional); Context (optional); Insulation; Glazing Type | per zone: EUI (kWh/m²·year), TA (%), floor area (m²); messages of the solve |
| M2DC | the same five inputs | Zone Data: one record per zone with width, length, height, rotation and, per side, window-to-wall ratio, shade size, context-to-sky ratio, sky view and adiabatic share, with the insulation and the glazing type; floor area per zone |
| Model Selector | Zone Data | the key of the sub-model of each zone |
| ML Prediction | Zone Data; key | per zone: EUI, TA |

Predicta ML is the form used in an optimization. The three single components perform the same steps one by one and make
the intermediate results visible. Both forms use the same prediction engine and give the same results.

| Input | Content |
|---|---|
| Model | the Honeybee model of the building, with its rooms and their apertures |
| Shades | the shading elements of the building, such as balconies, overhangs and canopies, as Honeybee shades |
| Context | the surrounding buildings, as Honeybee shades |
| Insulation | thickness of the insulation layer in m: 0, 0.025 or 0.05; default 0.05 |
| Glazing Type | 0 for single, 1 for double glazing; default 1 |

## Building values

The component returns values per zone and no building value. The building values are formed in the Grasshopper
definition from the three output lists:

- building EUI: the sum of the zone EUI values multiplied by their floor areas, divided by the sum of the floor areas;
- building TA (room mean): the mean of the zone TA values;
- building TA (area-weighted): the sum of the zone TA values multiplied by their floor areas, divided by the total area.

Which of them is an objective is a decision of the optimization problem and is made in the definition.

## Use in an optimization

1. Build the parametric model of the building with Ladybug Tools: the rooms as Honeybee rooms with their apertures, the
   shading elements as Honeybee shades and the surroundings as context shades, with the design parameters on sliders.
2. Connect the sliders to the optimizer as genes.
3. Connect the model, the shades, the context, the insulation thickness and the glazing type to Predicta ML.
4. Form the building values from the output lists.
5. Connect the building values to the optimizer as objectives and start the run.

Every candidate design is one solve of the component.

## Configuration

`config.txt.template` describes the optional file `%APPDATA%\Predicta\config.txt`: the level of the log, a log file, and
the path of the Python DLL when the plugin should not use the conda environment `predicta`.

## Limitations

- The plugin requires a Honeybee model: geometry that has not been turned into an energy model cannot be evaluated.
- It runs where Grasshopper runs: Rhinoceros 7 or later on Windows.
- It carries one set of sub-models, trained for one climate and one building type (`zone-model.md`).
