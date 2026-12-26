"""Prediction of one design of the floor test building without Rhino.

Usage:
    python predict.py

The script runs the back end of the plugin (../../python_backend) on the building model of one
design of the floor test building, at the three context levels, and compares the building values
with expected.json. The inputs are the objects that the Predicta component receives in Grasshopper:
the Honeybee model, the shading elements, the context, the insulation thickness and the glazing type.

Building values, formed as in the Grasshopper definition:
    EUI               mean of the zone values weighted by floor area (kWh/m2.year)
    TA (room mean)    mean of the zone values (%)
    TA (area-weighted) mean of the zone values weighted by floor area (%)

Requires: Python 3, PyTorch, NumPy, honeybee-core, honeybee-energy, ladybug-geometry.
"""
import contextlib
import io
import json
import logging
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "python_backend"))

with contextlib.redirect_stdout(io.StringIO()):
    import predicta_backend  # noqa: E402

logging.disable(logging.CRITICAL)

LEVELS = ["no_shades_no_context", "no_context", "shades_and_context"]
INSULATION = 0.05   # m
GLAZING_TYPE = 1    # double glazing


def building_values(zones):
    area = sum(z["area"] for z in zones)
    return {
        "rooms": len(zones),
        "floor_area": area,
        "eui": sum(z["eui"] * z["area"] for z in zones) / area,
        "ta_room_mean": sum(z["ta"] for z in zones) / len(zones),
        "ta_area_weighted": sum(z["ta"] * z["area"] for z in zones) / area,
    }


def main():
    expected = json.loads((HERE / "expected.json").read_text(encoding="utf-8"))
    ok = True
    for level in LEVELS:
        folder = HERE / "inputs" / level
        model_json = (folder / "model.hbjson").read_text(encoding="utf-8")
        sc = json.loads((folder / "shades_context.json").read_text(encoding="utf-8"))
        with contextlib.redirect_stdout(io.StringIO()):   # the back end reports every zone; not shown here
            zones = predicta_backend.process_and_predict(
                model_json, json.dumps(sc["shades"]), json.dumps(sc["context"]),
                INSULATION, GLAZING_TYPE, str(REPO / "models"))
        got = building_values(zones)
        exp = expected[level]
        print(level)
        for key in ("eui", "ta_room_mean", "ta_area_weighted"):
            same = abs(got[key] - exp[key]) < 1e-3
            ok = ok and same
            print(f"  {key:18s} {got[key]:9.4f}   expected {exp[key]:9.4f}   {'equal' if same else 'DIFFERENT'}")
    print("All values equal the expected values." if ok else "Some values differ from the expected values.")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
