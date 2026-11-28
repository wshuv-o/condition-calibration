import json
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

import pipeline.common as A
import pipeline.benchmark as C
from pipeline.calibration import calibrate
from analysis.calibration import COUNTED, conditions
from pipeline.paths import RESULTS


def boot_gain(name):
    y, groups = A.meta(name)
    cond, classes = conditions(name), np.unique(y)
    units = np.unique(groups)
    index = {u: np.flatnonzero(groups == u) for u in units}
    rng = np.random.default_rng(0)
    draws = []
    while len(draws) < 2000:
        rows = np.concatenate([index[u] for u in rng.choice(units, len(units))])
        if len(np.unique(y[rows])) == len(classes):
            draws.append(rows)
    out = []
    sets = [s for s in A.SETS7 if not (s == "tsfresh" and not (A.OUT / name / "features" / "tsfresh.npy").exists())]
    for s in sets:
        X = A.features(name, s)
        Xc = calibrate(X, cond)
        for kind in ("logreg", "rf"):
            P0 = C._grouped(X, y, groups, kind, classes)
            P1 = C._grouped(Xc, y, groups, kind, classes)
            g = C._metrics(y, P1, classes)[0] - C._metrics(y, P0, classes)[0]
            bs = [C._metrics(y[d], P1[d], classes)[0] - C._metrics(y[d], P0[d], classes)[0] for d in draws]
            out.append({"set": s, "kind": kind, "gain": float(g),
                        "ci": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]})
            print(name, s, kind, round(g, 3), [round(v, 3) for v in out[-1]["ci"]], flush=True)
    return out


def main():
    res = {"paderborn": boot_gain("paderborn"), "nasa_milling": boot_gain("nasa_milling")}
    cells = {n: json.load(open(A.OUT / n / "condcal.json", encoding="utf-8"))["cells"] for n in COUNTED}
    raw = np.array([c["raw"] for n in COUNTED for c in cells[n]])
    cc = np.array([c["cc"] for n in COUNTED for c in cells[n]])
    w = wilcoxon(cc, raw)
    rng, names, med = np.random.default_rng(0), list(COUNTED), []
    for _ in range(2000):
        pick = rng.choice(names, len(names))
        med.append(np.median([c["gain"] for n in pick for c in cells[n]]))
    res["all_cells"] = {"cells": int(len(raw)), "wilcoxon_p": float(w.pvalue), "median_gain": float(np.median(cc - raw)),
                        "median_gain_ci_dataset_bootstrap": [float(np.percentile(med, 2.5)), float(np.percentile(med, 97.5))]}
    (RESULTS / "calibration_ci.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(res["all_cells"])


if __name__ == "__main__":
    main()
