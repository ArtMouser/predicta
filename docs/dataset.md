# The dataset

The dataset holds 10,422,192 simulated thermal zones. Each row is one zone of the zone model (`zone-model.md`) with its
inputs and its simulated outputs. The dataset is deposited separately from this repository: https://doi.org/10.5281/zenodo.25668994.

## Subsets

The design space is divided into 90 subsets, and a separate sub-model is trained for each.

- **By the combination of exterior sides: 15 side groups.** One side (`n`, `e`, `s`, `w`), two sides (`en`, `es`, `ew`,
  `ns`, `nw`, `sw`), three sides (`ens`, `enw`, `esw`, `nsw`) or four (`ensw`). A zone without any exterior side is not
  part of the design space.
- **By the envelope type: 6 types.** Insulation thickness of 0, 0.025 or 0.05 m, with single or double glazing.

## Sampling

Each subset has a training file and a test file, sampled separately with `zone_model/sampling.py`.

- **Training file.** 100,000 zones sampled with Latin hypercube sampling, and 10,000 extreme samples. An extreme sample
  is a uniform random point in which between one and all of the per-side parameters of the exterior sides are set to
  their extreme value: 0 for the window-to-wall ratio, the shade size and the context-to-sky ratio, 1 for the adiabatic
  share. The extreme samples make sides without a window, an overhang or an obstruction part of the training data.
- **Test file.** 10,000 zones sampled uniformly at random.

The sampled parameters of a subset are the four zone parameters and, per exterior side, the window-to-wall ratio, the
shade size, the context-to-sky ratio and the adiabatic share. The sky view and the sky exposure are computed when the
zone is built.

## Files

The deposit holds 15 ZIP archives, one per side group: `zones_<n>_<sides>.zip`, where `<n>` is the number of exterior
sides. Each archive holds the 12 files of its side group:

`<ds|ts>_<n>_<sides>_i-<insulation>_g-<glazing>.csv`

- `ds` is the training file and `ts` the test file of the subset;
- `<insulation>` is `0`, `0.025` or `0.05` (m); `<glazing>` is `0` (single) or `1` (double).

For example, `ds_2_ns_i-0.025_g-1.csv` is the training file of the zones with exterior sides to the north and south,
0.025 m of insulation and double glazing.

| | Files | Zones | Zones per file |
|---|---|---|---|
| Training files | 90 | 9,522,860 | 99,744–107,781 |
| Test files | 90 | 899,332 | 9,981–9,998 |
| All | 180 | 10,422,192 | |

The files hold fewer rows than were sampled, because simulations that ended with an error were removed. The files are
comma-separated text with one header line, 2,985,906,761 bytes in all. `manifest.csv` in the deposit lists every file
with its archive, subset, number of rows, size and SHA-256 checksum.

## Columns

Every file has the same 35 columns. `<side>` stands for `north`, `west`, `south` and `east`, in this order. For a side
that is not exterior, the per-side columns are 0, and the adiabatic share is 1.

| Columns | Name | Unit | Range in the dataset | Role |
|---|---|---|---|---|
| 1–2 | `width`, `length` | m | 2–16 | input |
| 3 | `height` | m | 2.5–5 | input |
| 4 | `rotation` | ° | −45 to 45 | input |
| 5–8 | `<side>_wwr` | – | 0–1 | input, exterior sides |
| 9–12 | `<side>_shade_size` | m | 0–4 | input, exterior sides |
| 13–16 | `<side>_csr` | – | 0–1 | input, exterior sides |
| 17–20 | `<side>_sky_exposure` | 0–100 | 0–100 | recorded, not an input |
| 21–24 | `<side>_sky_view` | 0–100 | 0–100 | input, exterior sides |
| 25–28 | `<side>_adiabatic` | – | 0–1 | input, exterior sides |
| 29 | `insulation` | m | 0, 0.025, 0.05 | one value per file; selects the sub-model |
| 30 | `glazing_type` | – | 0, 1 | one value per file; selects the sub-model |
| 31 | `cooling` | kWh/m²·year | 8.04–66.47 | output |
| 32 | `heating` | kWh/m²·year | 0–52.18 | output |
| 33 | `pct_hot` | % | 0.03–100 | recorded |
| 34 | `pct_neutral` | % | 0–97.97 | output: the thermal autonomy (TA) |
| 35 | `pct_cold` | % | 0–75.50 | recorded |

The energy use intensity (EUI) of a zone is `cooling` + `heating`; it lies between 13.24 and 101.64 kWh/m²·year in the
dataset. The three shares `pct_hot`, `pct_neutral` and `pct_cold` add up to 100. The definitions of all parameters are
in `zone-model.md`, and `data_dictionary.csv` in the deposit repeats this table in machine-readable form.

## Reading a file

```python
import io, zipfile
import pandas as pd

with zipfile.ZipFile("zones_2_ns.zip") as z:
    df = pd.read_csv(io.BytesIO(z.read("ds_2_ns_i-0.025_g-1.csv")))
df["eui"] = df["cooling"] + df["heating"]
df["ta"] = df["pct_neutral"]
```
