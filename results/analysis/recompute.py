"""Recompute the reported measures of the two test buildings from the tables of this folder.

Usage: python recompute.py            (prints the tables)
The functions return data frames, so the values can also be used from other scripts:
accuracy(), fronts(), decomposition(), zone_verification().
Requires numpy and pandas. Only files under results/ are read.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from metrics import front_summary, metrics  # noqa: E402

RESULTS = Path(__file__).resolve().parent.parent
LEVELS = ["no_shades_no_context", "no_context", "shades_and_context"]
BUILDINGS = {"floor_test_building": "Floor test building", "eder11": "Eder 11"}
TARGETS = [("EUI", "eui"), ("TA (room mean)", "ta"), ("TA (area-weighted)", "ta_area_weighted")]
KEEP = ["N", "MBE", "SD", "MAE", "MaxAE", "CV_RMSE_%", "r2", "R2"]


def _accuracy_of(df, building, set_name, level):
    rows = []
    for label, stem in TARGETS:
        s, p = f"{stem}_simulated", f"{stem}_predicted"
        if s in df.columns and p in df.columns:
            m = metrics(df[s], df[p])
            rows.append({"building": building, "set": set_name, "level": level, "target": label, **{k: m[k] for k in KEEP}})
    return rows


def accuracy():
    """Error measures of the predictions: optimization candidates of both buildings; for Eder 11 also the
    200 Latin-hypercube designs and the last generation of the repeat run."""
    rows = []
    for lev in LEVELS:
        rows += _accuracy_of(pd.read_csv(RESULTS / "floor_test_building" / f"candidates_{lev}.csv"),
                             "Floor test building", "optimization candidates", lev)
    for name, stem in [("optimization candidates", "candidates"), ("Latin-hypercube designs", "lhs_designs"),
                       ("repeat run, last generation", "last_generation_repeat_run")]:
        for lev in LEVELS:
            rows += _accuracy_of(pd.read_csv(RESULTS / "eder11" / f"{stem}_{lev}.csv"), "Eder 11", name, lev)
    return pd.DataFrame(rows)


def fronts():
    """Hypervolume ratio and share of prediction-driven designs not surpassed, last generations, simulated values.
    For Eder 11 on both TA scales, for the first run and the repeat run, and the repeat run against the first run."""
    rows = []
    for lev in LEVELS:
        f = RESULTS / "floor_test_building"
        s = pd.read_csv(f / f"last_generation_simulation_driven_{lev}.csv")[["eui", "ta", "glazing_area"]].to_numpy(float)
        p = pd.read_csv(f / f"last_generation_prediction_driven_{lev}.csv")[["eui_simulated", "ta_simulated", "glazing_area"]].to_numpy(float)
        rows.append({"building": "Floor test building", "level": lev, "TA scale": "room mean",
                     "compared": "prediction-driven", "reference": "simulation-driven", **front_summary(s, p)})
    for lev in LEVELS:
        f = RESULTS / "eder11"
        sim = pd.read_csv(f / f"last_generation_simulation_driven_{lev}.csv")
        first = pd.read_csv(f / f"last_generation_prediction_driven_{lev}.csv")
        rep = pd.read_csv(f / f"last_generation_repeat_run_{lev}.csv")
        for scale, cs, cp in [("room mean", "ta", "ta_simulated"), ("area-weighted", "ta_area_weighted", "ta_area_weighted_simulated")]:
            s = sim[["eui", cs, "glazing_area"]].to_numpy(float)
            a = first[["eui_simulated", cp, "glazing_area"]].to_numpy(float)
            b = rep[["eui_simulated", cp, "glazing_area"]].to_numpy(float)
            for compared, reference, x, y in [("prediction-driven", "simulation-driven", s, a),
                                              ("prediction-driven, repeat run", "simulation-driven", s, b),
                                              ("prediction-driven, repeat run", "prediction-driven", a, b)]:
                rows.append({"building": "Eder 11", "level": lev, "TA scale": scale, "compared": compared,
                             "reference": reference, **front_summary(x, y)})
    return pd.DataFrame(rows)


def decomposition():
    """Building-level error terms of the two designs analyzed per room, formed from the per-room tables:
    TA as the room mean and area-weighted, EUI area-weighted; representation term + model term = total."""
    rows = []
    for folder, stem, name in [("floor_test_building", "perroom_design_1503", "Floor test building, design 1503"),
                               ("eder11", "perroom_analyzed_design", "Eder 11, analyzed design")]:
        for lev in LEVELS:
            d = pd.read_csv(RESULTS / folder / f"{stem}_{lev}.csv")
            w = d["area"] / d["area"].sum()
            for label, col, weights in [("TA (room mean)", "ta", None), ("TA (area-weighted)", "ta", w), ("EUI", "eui", w)]:
                mean = (lambda v: float(v.mean())) if weights is None else (lambda v: float((v * weights).sum()))
                real, rect, pred = mean(d[f"{col}_real_room"]), mean(d[f"{col}_rectangle"]), mean(d[f"{col}_predicted"])
                rows.append({"design": name, "level": lev, "quantity": label, "real building": real, "rectangles": rect,
                             "prediction": pred, "representation term": rect - real, "model term": pred - rect, "total": pred - real})
    return pd.DataFrame(rows)


def zone_verification():
    """Deviation of the simplified zone from the real room, per building, from zone_verification/rooms.csv."""
    z = pd.read_csv(RESULTS / "zone_verification" / "rooms.csv")
    rows = []
    for case, g in z.groupby("Case", sort=False):
        e, t = g["EUI deviation (%)"], g["TA deviation (pp)"]
        rows.append({"case": case, "rooms": len(g), "EUI mean abs. deviation (%)": e.abs().mean(), "EUI max abs. deviation (%)": e.abs().max(),
                     "EUI mean deviation (%)": e.mean(), "rooms within 2 % EUI": int((e.abs() <= 2).sum()),
                     "TA mean abs. deviation (pp)": t.abs().mean(), "TA max abs. deviation (pp)": t.abs().max(),
                     "TA mean deviation (pp)": t.mean(), "TA min deviation (pp)": t.min(), "TA max deviation (pp)": t.max()})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    pd.set_option("display.width", 250, "display.max_columns", 30, "display.max_rows", 200, "display.float_format", "{:.3f}".format)
    for title, table in [("Accuracy of the predictions (prediction - simulation)", accuracy()),
                         ("Last generations: hypervolume ratio and share of designs not surpassed", fronts()),
                         ("Building-level error terms of the designs analyzed per room", decomposition()),
                         ("Zone-level verification of the conversion", zone_verification())]:
        print("\n" + title)
        print(table.to_string(index=False))
