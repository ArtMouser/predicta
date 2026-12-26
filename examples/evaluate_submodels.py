"""Test accuracy of the 180 sub-models on the test files of the dataset.

Usage:
    python evaluate_submodels.py <folder with the zones_*.zip archives of the dataset> [output.csv]

For every sub-model in ../models the script reads the test file of its subset from the archives,
predicts the EUI or the TA of every zone, and prints the maximum absolute error, the mean absolute
error (MAE), the mean bias error (MBE) and the coefficient of determination (R2).
EUI in kWh/m2.year; TA in percentage points. The result equals ../models/models.csv.

Requires: Python 3, PyTorch, NumPy.
"""
import csv
import io
import re
import sys
import zipfile
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
MODELS = HERE.parent / "models"
NAME = re.compile(r"^ANN_(\d)_([a-z]+)_(\d+)_(\d)_.*_(EUI|TA)_sscsrsv\.pth$")
INSULATION = {"0": "0", "0025": "0.025", "005": "0.05"}
ACTIVATION = {"ReLU": torch.nn.ReLU, "LeakyReLU": torch.nn.LeakyReLU, "PReLU": torch.nn.PReLU,
              "ELU": torch.nn.ELU, "SELU": torch.nn.SELU, "Tanh": torch.nn.Tanh, "Softsign": torch.nn.Softsign}
# column blocks of a dataset file; within a block the sides are in the order north, west, south, east
WWR, SHADE_SIZE, CSR, SKY_VIEW, ADIABATIC = 4, 8, 12, 20, 24
COOLING, HEATING, PCT_NEUTRAL = 30, 31, 33


def input_columns(sides):
    """Columns of a dataset file that are the inputs of a sub-model: the four zone parameters and,
    for every exterior side, the WWR, the shade size, the CSR, the sky view and the adiabatic share."""
    cols = [0, 1, 2, 3]
    for block in (WWR, SHADE_SIZE, CSR, SKY_VIEW, ADIABATIC):
        cols += [block + k for k, s in enumerate("nwse") if s in sides]
    return cols


def read_test_file(data_dir, n, sides, insulation, glazing):
    key = "".join(sorted(sides))
    archive = data_dir / f"zones_{n}_{key}.zip"
    with zipfile.ZipFile(archive) as z:
        with z.open(f"ts_{n}_{key}_i-{insulation}_g-{glazing}.csv") as f:
            return np.loadtxt(io.TextIOWrapper(f), delimiter=",", dtype=np.float32, skiprows=1)


def predict(checkpoint, x):
    """Forward pass of a sub-model: normalize the inputs, apply the layers, de-normalize the output."""
    norm, state = checkpoint["normalization_params"], checkpoint["model_state"]
    act = ACTIVATION[checkpoint["activation_function"]]()
    std = norm["x_std"].clone()
    std[std == 0] = 1
    h = (x - norm["x_mean"]) / std
    for i in range(len(checkpoint["hidden_layer_sizes"])):
        h = act(h @ state[f"hidden_layers.{i}.weight"].T + state[f"hidden_layers.{i}.bias"])
    y = h @ state["output_layer.weight"].T + state["output_layer.bias"]
    return y * norm["y_std"] + norm["y_mean"]


def main():
    data_dir = Path(sys.argv[1])
    rows = []
    for path in sorted(MODELS.glob("*.pth")):
        n, sides, ins, glazing, target = NAME.match(path.name).groups()
        ck = torch.load(path, map_location="cpu", weights_only=True)
        xy = read_test_file(data_dir, n, sides, INSULATION[ins], glazing)
        x = torch.tensor(xy[:, input_columns(sides)])
        if target == "EUI":
            y = torch.tensor(xy[:, [COOLING]]) + torch.tensor(xy[:, [HEATING]])
        else:
            y = torch.tensor(xy[:, [PCT_NEUTRAL]])
        with torch.no_grad():
            p = predict(ck, x)
            # the truth passes through the same 32-bit normalization as in the training scripts
            y = ((y - ck["normalization_params"]["y_mean"]) / ck["normalization_params"]["y_std"]) \
                * ck["normalization_params"]["y_std"] + ck["normalization_params"]["y_mean"]
            err = p - y
            r2 = 1 - torch.sum(err ** 2) / torch.sum((y - torch.mean(y)) ** 2)
        rows.append({
            "file": path.name, "target": target, "exterior_sides": n, "side_group": "".join(sorted(sides)),
            "insulation_m": INSULATION[ins], "glazing_type": glazing, "test_zones": len(xy),
            "max_error": round(float(err.abs().max()), 4), "mae": round(float(err.abs().mean()), 4),
            "mbe": round(float(err.mean()), 4), "r2": round(float(r2), 4),
        })
        print(f"{target:3s} {n}_{''.join(sorted(sides)):4s} i-{INSULATION[ins]:5s} g-{glazing}  "
              f"MAE {rows[-1]['mae']:.4f}  max {rows[-1]['max_error']:.4f}  R2 {rows[-1]['r2']:.4f}")
    if len(sys.argv) > 2:
        with open(sys.argv[2], "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()), lineterminator="\n")
            w.writeheader()
            w.writerows(rows)
    for target in ("EUI", "TA"):
        mae = [r["mae"] for r in rows if r["target"] == target]
        print(f"{target}: {len(mae)} sub-models, MAE {min(mae):.4f} to {max(mae):.4f}")


if __name__ == "__main__":
    main()
