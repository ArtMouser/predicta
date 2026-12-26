# The zone model

The surrogate model predicts the performance of one thermal zone: a room as the unit of a building energy model. Its
training data come from a parametric zone model, a single rectangular room described by a short list of parameters. A
script builds an energy model from these parameters and simulates it. This document describes the zone model as it is
implemented in `zone_model/model_gen_function_EUI_TA.py`. The paper gives the reasons for each choice.

## Scope

The zone represents a room of a residential building in the coastal climate of Israel, on a floor between other
conditioned floors. Its floor and ceiling are adiabatic, that is, no heat passes through them. Every simulation uses the
weather file of Bet Dagan near Tel Aviv. Loads, schedules and constructions are based on the Israeli standard SI 5282,
part 1.

## Parameters

Four parameters describe the zone as a whole, two select the envelope type, and five describe each exterior side.

| Parameter | Unit | Range | Definition |
|---|---|---|---|
| Width | m | 2–16 | plan dimension along the east–west axis, before rotation |
| Length | m | 2–16 | plan dimension along the north–south axis, before rotation |
| Height | m | 2.5–5 | floor-to-ceiling height |
| Rotation | ° | −45 to 45 | rotation of the whole zone about the vertical axis through its center |
| Insulation thickness | m | 0, 0.025, 0.05 | thickness of the insulation layer of the exterior wall; 0 means no layer |
| Glazing type | – | 0, 1 | 0 single glazing, 1 double glazing |
| Window-to-wall ratio (WWR), per side | – | 0–1 | window area divided by the area of the exterior part of the wall |
| Shade size, per side | m | 0–4 | horizontal projection of the overhang above the window, at ceiling level |
| Context-to-sky ratio (CSR), per side | – | 0–1 | how much of the sky in front of the side is hidden by the surroundings |
| Sky view, per side | 0–100 | 0–100 | share of the sky that the window sees; computed, not sampled |
| Adiabatic share, per side | – | 0–1 | fraction of the side that adjoins other conditioned rooms instead of the outdoors |

The four sides are named north, west, south and east by their position before the rotation. With a rotation of at most
45° either way, each side keeps its name, and together with the four names this covers every orientation of a
rectangular room.

A side with an adiabatic share of 1 is not exterior: it has no window, no shade and no context, and its WWR, shade size,
CSR and sky view are 0. A zone with n exterior sides therefore has 4 + 5n inputs: 9, 14, 19 or 24.

### How each per-side parameter is built

- **Adiabatic share.** With a share a between 0 and 1, the side is divided into three vertical segments: an exterior
  segment in the middle, of (1 − a) times the side length, and an adiabatic segment of a/2 times the side length at each
  end.
- **WWR.** One rectangular window is placed in the center of the exterior segment, with an area of the WWR times the
  area of the segment. A window is placed only for a WWR strictly between 0 and 1.
- **Shade size.** One horizontal shade at ceiling height projects outward by the shade size along the whole side. Its
  side edges run outward at 45°, so that the overhangs of two adjacent sides meet at the corner.
- **CSR.** The context of a side is a band of opaque faces on a sphere of 45 m radius, centered on the zone at half its
  height. The band covers a sector of 90° in plan, centered on the outward direction of the side, and rises from the
  ground to an elevation angle whose sine equals the CSR. A CSR of 0 is an open horizon; a CSR of 1 is an obstruction
  reaching the zenith. Context is generated for a CSR strictly between 0 and 1.
- **Sky view.** Rays are cast from the center of the window, 0.01 m in front of the glass, toward the 145 directions of
  a Tregenza subdivision of the sky dome. A direction is unobstructed when its ray meets none of the overhangs, none of
  the context faces and none of the zone's own walls. Each unobstructed direction contributes the weight of its sky
  patch multiplied by twice the cosine of its angle from the vertical. The sum is divided by the number of directions,
  multiplied by 100 and remapped from the range 0–50 to the range 0–100. A side without a window is evaluated at the
  center of its exterior segment.
- **Sky exposure** is computed from the same rays without the cosine weighting. It is recorded in the dataset and is not
  an input of the sub-models.

## Constructions

The exterior wall consists, from outside to inside, of 0.02 m of cement mortar, the insulation layer of expanded
polystyrene (conductivity 0.04 W/m·K), 0.20 m of concrete block (0.34 W/m·K) and 0.015 m of lime–cement mortar. The
adiabatic parts of the walls, the floor and the ceiling have the generic interior constructions of Honeybee.

| Glazing type | U-value (W/m²·K) | Solar heat gain coefficient | Visible transmittance |
|---|---|---|---|
| 0, single | 4.0 | 0.63 | 0.61 |
| 1, double, low-emissivity | 2.0 | 0.60 | 0.60 |

Each window carries an exterior roller shutter (solar transmittance 0.15, solar reflectance 0.60), operated by a
schedule: from December to March closed from 18:00 to 06:00; from April to November closed from 06:00 to 18:00.

## Loads, schedules and systems

| Setting | Value |
|---|---|
| Occupancy | 4 people per 100 m², present from 16:00 to 08:00 |
| Lighting | 2 W/m² from 17:00 to 24:00 |
| Equipment | 1 W/m² by day and 9 W/m² from 16:00 to 24:00 |
| Setpoints | heating 20 °C, cooling 24 °C |
| Availability | heating from December to March, cooling from April to November |
| Infiltration | 1 air change per hour |
| Coefficient of performance | 3, for heating and for cooling |

## The two simulations and the two indicators

Every zone is simulated twice with EnergyPlus.

**Energy use intensity (EUI).** The conditioned copy of the zone is served by an ideal air system, which supplies
exactly the heating or cooling needed to hold the setpoints. The annual heating and cooling loads of this system are
each divided by the coefficient of performance of 3 and by the floor area. The dataset records them as `cooling` and
`heating`, in kWh/m²·year, and the EUI of the zone is their sum. Lighting and equipment energy are not part of it.

**Thermal autonomy (TA).** The naturally ventilated copy of the zone has no conditioning system. Its windows are
operable and open when the indoor air temperature is at least 23 °C and the outdoor air temperature at most 30 °C.
Every hour of the year is evaluated with the adaptive comfort model of ASHRAE Standard 55, with a band of ±2.5 °C around
the comfort temperature, and classified as hot, neutral or cold. The dataset records the three shares in percent as
`pct_hot`, `pct_neutral` and `pct_cold`. The TA of the zone is the share of neutral hours, counted over all 8,760 hours
of the year.

## Files

| File | Content |
|---|---|
| `zone_model/sampling.py` | sampling of the zone parameters for the 90 subsets |
| `zone_model/model_gen_function_EUI_TA.py` | builds the two Honeybee models of a zone from one row of parameters and computes the sky exposure and the sky view |
| `zone_model/model_simulation_function.py` | runs EnergyPlus on a model and reads the loads or the comfort shares |
| `zone_model/batch_simulation_function.py` | simulates a batch of rows and returns the rows of the dataset |
| `zone_model/cluster/` | driver script and job file of one subset on a cluster with the SLURM scheduler |
| `zone_model/resources/standards/` | the library of the zone model: `IS_5280_ConstSets.json`, `IS_5280_Constr.json`, `IS_5280_Mats.json`, `IS_5280_Program.json`, `IS_5280_Schedules.json` |
| `zone_model/requirements.txt` | Python packages of the environment in which the functions were run on a workstation |

The functions read a library of construction sets, constructions, materials, the program and the schedules in JSON format
from `zone_model/resources/standards/` (five files), and the weather file `ISR_Tel.Aviv-Bet.Dagan.401790_MSI.epw`. The
library was provided by Abraham Yezioro.

The weather file is one of the weather files distributed for EnergyPlus (https://energyplus.net/weather); its header
names the Israel Meteorological Service as the source of the data. It is not distributed with this repository. MD5
checksum of the file used: `9bdce9a905bb3ffda2fe934d850953b7`.
