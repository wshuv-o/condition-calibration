import json
import sys
import warnings
from pathlib import Path

import numpy as np
from sklearn.metrics import balanced_accuracy_score

import pipeline.common as A
import pipeline.benchmark as C
from pipeline.calibration import calibrate
from analysis.calibration import COND
from pipeline.paths import RESULTS

warnings.filterwarnings("ignore")
ORDER = ("seu_gearbox", "paderborn", "nasa_milling", "denkena", "cwru", "femto", "paderborn_artificial", "hust", "xjtu")
HUST_SETS = ("R1", "basic", "catch22", "tsfel", "seglearn", "minirocket")


def condition_columns(ds):
    if ds == "hust":
        return None
    return np.load(A.OUT / ds / "meta.npz")["r0"][:, COND[ds]]


def encode(cols):
    return np.unique(cols, axis=0, return_inverse=True)[1].ravel()


def unit_mean_ba(y, pred, groups):
    return float(np.mean([balanced_accuracy_score(y[groups == u], pred[groups == u]) for u in np.unique(groups)]))


def run(ds):
    y, groups = A.meta(ds)
    classes = np.unique(y)
    if ds == "hust":
        cond = groups.copy()
        coarse = None
        sets = HUST_SETS
    else:
        cols = condition_columns(ds)
        cond = encode(cols)
        coarse = encode(cols[:, :-1]) if cols.shape[1] > 1 else None
        sets = [s for s in A.SETS7 if not (s == "tsfresh" and not (A.OUT / ds / "features" / "tsfresh.npy").exists())]
    rng = np.random.default_rng(0)
    noisy = cond.copy()
    flip = rng.choice(len(cond), int(round(0.1 * len(cond))), replace=False)
    levels = np.unique(cond)
    if len(levels) > 1:
        for i in flip:
            noisy[i] = rng.choice(levels[levels != cond[i]])
    variants = {"raw": None, "cc": cond, "noisy": noisy}
    if coarse is not None:
        variants["coarse"] = coarse
    out = {"dataset": ds, "units": int(len(np.unique(groups))), "conditions": int(len(levels)),
           "coarse_conditions": None if coarse is None else int(len(np.unique(coarse))), "cells": []}
    path = A.OUT / ds / "unit_sensitivity.json"
    for s in sets:
        X = A.features(ds, s)
        for kind in ("logreg", "rf"):
            cell = {"set": s, "kind": kind}
            for name, c in variants.items():
                Xv = X if c is None else calibrate(X, c)
                P = C._grouped(Xv, y, groups, kind, classes)
                pred = classes[P.argmax(1)]
                cell[name] = {"pooled": float(C._metrics(y, P, classes)[0]), "unit_mean": unit_mean_ba(y, pred, groups)}
            out["cells"].append(cell)
            print(ds, s, kind, {k: round(v["pooled"], 3) for k, v in cell.items() if isinstance(v, dict)}, flush=True)
            path.write_text(json.dumps(out, indent=1), encoding="utf-8")


def summary():
    res = {}
    for ds in ORDER:
        f = A.OUT / ds / "unit_sensitivity.json"
        if not f.exists():
            continue
        d = json.load(open(f, encoding="utf-8"))
        cells = d["cells"]
        r = {"units": d["units"], "conditions": d["conditions"], "coarse_conditions": d["coarse_conditions"],
             "combinations": len(cells)}
        for metric in ("pooled", "unit_mean"):
            g = np.array([c["cc"][metric] - c["raw"][metric] for c in cells])
            r[metric] = {"improved": int((g > 0).sum()), "median_gain": float(np.median(g))}
        for v in ("noisy", "coarse"):
            if v in cells[0]:
                g = np.array([c[v]["pooled"] - c["raw"]["pooled"] for c in cells])
                r[v] = {"improved": int((g > 0).sum()), "median_gain": float(np.median(g))}
        res[ds] = r
    dev = [ds for ds in ORDER[:7] if ds in res]
    for metric in ("pooled", "unit_mean"):
        g = np.concatenate([[c["cc"][metric] - c["raw"][metric] for c in
                             json.load(open(A.OUT / ds / "unit_sensitivity.json", encoding="utf-8"))["cells"]] for ds in dev])
        res.setdefault("development", {"datasets": dev})[metric] = {
            "combinations": int(len(g)), "improved": int((g > 0).sum()), "median_gain": float(np.median(g))}
    (RESULTS / "unit_sensitivity.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    if sys.argv[1] == "--summary":
        summary()
    else:
        for name in sys.argv[1:]:
            run(name)
