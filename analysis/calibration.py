import json
import sys
import warnings

import numpy as np

import pipeline.common as A
import pipeline.benchmark as C
from pipeline.calibration import calibrate

warnings.filterwarnings("ignore")
COND = {"seu_gearbox": [0, 1], "cwru": [0], "paderborn": [0, 1, 2], "paderborn_artificial": [0, 1, 2],
        "femto": [0, 1], "nasa_milling": [0, 1, 2], "denkena": [0], "xjtu": [0, 1]}
COUNTED = tuple(k for k in COND if k != "xjtu")


def conditions(name):
    r0 = np.load(A.OUT / name / "meta.npz")["r0"]
    return np.unique(r0[:, COND[name]], axis=0, return_inverse=True)[1].ravel()


def run(name):
    y, groups = A.meta(name)
    cond = conditions(name)
    classes = np.unique(y)
    sets = [s for s in A.SETS7 if not (s == "tsfresh" and not (A.OUT / name / "features" / "tsfresh.npy").exists())]
    out = {"dataset": name, "conditions": int(cond.max() + 1), "units": int(len(np.unique(groups))), "cells": []}
    path = A.OUT / name / "condcal.json"
    for s in sets:
        X = A.features(name, s)
        Xc = calibrate(X, cond)
        for kind in ("logreg", "rf"):
            raw = C._metrics(y, C._grouped(X, y, groups, kind, classes), classes)[0]
            cc = C._metrics(y, C._grouped(Xc, y, groups, kind, classes), classes)[0]
            out["cells"].append({"set": s, "kind": kind, "raw": float(raw), "cc": float(cc), "gain": float(cc - raw)})
            print(name, s, kind, round(raw, 3), "->", round(cc, 3), flush=True)
            path.write_text(json.dumps(out, indent=1), encoding="utf-8")


if __name__ == "__main__":
    for n in sys.argv[1:]:
        run(n)
