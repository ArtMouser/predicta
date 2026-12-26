"""Error measures and front measures used for the results of the two test buildings.

Error measures compare predicted with simulated values of a set of designs (prediction - simulation).
Front measures compare two sets of designs in three objectives: the EUI (to be minimized), the TA and
the glazing area (both to be maximized). A design is surpassed when another design is at least as good
in all three objectives and better in at least one.
"""
import numpy as np


def metrics(simulated, predicted):
    """Error measures of a set of designs.

    MBE   mean bias error, the mean of (predicted - simulated)
    SD    standard deviation of (predicted - simulated), population form
    MAE   mean absolute error
    RMSE  root mean square error
    MaxAE maximum absolute error
    CV(RMSE) RMSE divided by the mean of the simulated values, in per cent
    r2    squared Pearson correlation of predicted and simulated values
    R2    coefficient of determination, 1 - SS_res / SS_tot
    """
    t = np.asarray(simulated, float)
    p = np.asarray(predicted, float)
    e = p - t
    return {
        "N": int(len(t)),
        "mean_simulated": t.mean(),
        "MBE": e.mean(),
        "SD": e.std(ddof=0),
        "MAE": np.abs(e).mean(),
        "RMSE": np.sqrt((e ** 2).mean()),
        "MaxAE": np.abs(e).max(),
        "CV_RMSE_%": 100 * np.sqrt((e ** 2).mean()) / t.mean(),
        "r2": np.corrcoef(t, p)[0, 1] ** 2 if t.std() > 0 and p.std() > 0 else np.nan,
        "R2": 1 - (e ** 2).sum() / ((t - t.mean()) ** 2).sum() if t.std() > 0 else np.nan,
    }


# columns of a set of designs: EUI, TA, glazing area; the sign turns every objective into a minimization
OBJ_SIGN = np.array([1, -1, -1])


def to_min(points):
    return np.asarray(points, float) * OBJ_SIGN


def non_dominated_mask(pts_min):
    """True for the designs of a set that no other design of the set surpasses."""
    n = len(pts_min)
    keep = np.ones(n, bool)
    for i in range(n):
        if not keep[i]:
            continue
        d = pts_min - pts_min[i]
        keep[np.all(d >= 0, axis=1) & np.any(d > 0, axis=1)] = False
    return keep


def dominated_by_set(query_min, ref_min):
    """True for every design of `query_min` that is surpassed by at least one design of `ref_min`."""
    out = np.zeros(len(query_min), bool)
    for i, q in enumerate(query_min):
        d = ref_min - q
        out[i] = np.any(np.all(d <= 0, axis=1) & np.any(d < 0, axis=1))
    return out


def _hv2d(nd, ref):
    if len(nd) == 0:
        return 0.0
    nd = nd[np.argsort(nd[:, 0])]
    hv = 0.0
    for i, p in enumerate(nd):
        x_next = nd[i + 1, 0] if i + 1 < len(nd) else ref[0]
        if x_next <= p[0] or ref[1] <= p[1]:
            continue
        hv += (x_next - p[0]) * (ref[1] - p[1])
    return hv


def hypervolume_3d(pts_min, ref_min):
    """Exact hypervolume of a set of designs in three objectives (minimization), by a sweep along the first objective."""
    nd = pts_min[non_dominated_mask(pts_min)]
    nd = np.minimum(nd, ref_min)
    if len(nd) == 0:
        return 0.0
    nd = nd[np.argsort(nd[:, 0])]
    total = 0.0
    for i, p in enumerate(nd):
        dx = (nd[i + 1, 0] - p[0]) if i + 1 < len(nd) else (ref_min[0] - p[0])
        if dx <= 0:
            continue
        slab = nd[: i + 1, 1:]
        slab = slab[non_dominated_mask(slab)]
        slab = np.minimum(slab, ref_min[1:])
        total += dx * _hv2d(slab, ref_min[1:])
    return total


def front_summary(reference, compared):
    """Hypervolume ratio and share of designs not surpassed.

    `reference` and `compared` are arrays with the columns EUI, TA, glazing area (simulated values).
    The reference point is shared by both sets: the worst value of both sets in every objective plus
    5 % of the span of both sets. Returns the two hypervolumes, their ratio (compared / reference) and
    the share of the designs of `compared` that no design of `reference` surpasses, in per cent.
    """
    ref_m, cmp_m = to_min(reference), to_min(compared)
    allm = np.vstack([ref_m, cmp_m])
    point = allm.max(axis=0) + 0.05 * (allm.max(axis=0) - allm.min(axis=0))
    hv_ref = hypervolume_3d(ref_m, point)
    hv_cmp = hypervolume_3d(cmp_m, point)
    ref_nd = ref_m[non_dominated_mask(ref_m)]
    share = 100 * (1 - dominated_by_set(cmp_m, ref_nd).mean())
    return {"HV_reference": hv_ref, "HV_compared": hv_cmp, "HV_ratio": hv_cmp / hv_ref,
            "not_surpassed_%": share, "N_reference": len(reference), "N_compared": len(compared)}
