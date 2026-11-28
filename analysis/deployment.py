import json
import sys
import warnings

import numpy as np
from sklearn.model_selection import GroupKFold, LeaveOneGroupOut

import pipeline.common as A
import pipeline.benchmark as C
from analysis.calibration import conditions

warnings.filterwarnings("ignore")
INDUCTIVE = ("paderborn", "paderborn_artificial", "femto", "denkena", "nasa_milling")
NS, DRAWS = (8, 16, 32, 64, 128), 5


def stats(X, rows):
    m, s = X[rows].mean(0), X[rows].std(0)
    return m, np.where(s > 1e-8, s, np.inf)


def fold_predict(X, y, groups, cond, kind, classes, target_rows=None):
    cv = LeaveOneGroupOut() if len(np.unique(groups)) <= 20 else GroupKFold(5)
    P, fallbacks = np.zeros((len(y), len(classes))), 0
    for i, (tr, te) in enumerate(cv.split(X, y, groups)):
        med = np.nanmedian(X[tr], 0)
        Xf = np.where(np.isfinite(X), X, np.where(np.isfinite(med), med, 0.0))
        Z = np.zeros_like(Xf)
        for c in np.unique(cond):
            tr_c, te_c = tr[cond[tr] == c], te[cond[te] == c]
            if len(tr_c):
                m, s = stats(Xf, tr_c)
            else:
                fallbacks += 1
                src = te_c if target_rows is None else np.intersect1d(te_c, target_rows)
                m, s = stats(Xf, src)
            idx = np.concatenate([tr_c, te_c])
            Z[idx] = (Xf[idx] - m) / s
        Z = np.clip(np.nan_to_num(Z, nan=0.0), -1e6, 1e6)
        P[te] = C._proba(C._model(kind, i).fit(Z[tr], y[tr]), Z[te], classes)
    return P, fallbacks


def sets_for(name):
    return [s for s in A.SETS7 if not (s == "tsfresh" and not (A.OUT / name / "features" / "tsfresh.npy").exists())]


def inductive(name):
    y, groups = A.meta(name)
    cond, classes = conditions(name), np.unique(y)
    trans = {(c["set"], c["kind"]): c for c in json.load(open(A.OUT / name / "condcal.json", encoding="utf-8"))["cells"]}
    out = {"dataset": name, "cells": []}
    for s in sets_for(name):
        X = A.features(name, s)
        for kind in ("logreg", "rf"):
            P, fb = fold_predict(X, y, groups, cond, kind, classes)
            ba = C._metrics(y, P, classes)[0]
            t = trans[(s, kind)]
            out["cells"].append({"set": s, "kind": kind, "raw": t["raw"], "transductive": t["cc"], "inductive": float(ba),
                                 "gain_inductive": float(ba - t["raw"]), "gain_transductive": t["gain"],
                                 "fallback_folds": int(fb)})
            print(name, s, kind, "raw", round(t["raw"], 3), "trans", round(t["cc"], 3), "induct", round(ba, 3), flush=True)
            (A.OUT / name / "condcal_inductive.json").write_text(json.dumps(out, indent=1), encoding="utf-8")


def fewshot():
    name = "seu_gearbox"
    y, groups = A.meta(name)
    cond, classes = conditions(name), np.unique(y)
    trans = {(c["set"], c["kind"]): c for c in json.load(open(A.OUT / name / "condcal.json", encoding="utf-8"))["cells"]}
    out = {"dataset": name, "ns": list(NS), "cells": []}
    for s in sets_for(name):
        X = A.features(name, s)
        for kind in ("logreg", "rf"):
            cell = {"set": s, "kind": kind, "raw": trans[(s, kind)]["raw"], "all": trans[(s, kind)]["cc"], "n": {}}
            for n in NS:
                bas = []
                for seed in range(DRAWS):
                    rng = np.random.default_rng(seed)
                    target = np.concatenate([rng.choice(np.flatnonzero(cond == c), n, replace=False)
                                             for c in np.unique(cond)])
                    P, _ = fold_predict(X, y, groups, cond, kind, classes, target_rows=target)
                    bas.append(C._metrics(y, P, classes)[0])
                cell["n"][str(n)] = float(np.mean(bas))
            out["cells"].append(cell)
            print(name, s, kind, cell["raw"], {k: round(v, 3) for k, v in cell["n"].items()}, round(cell["all"], 3), flush=True)
            (A.OUT / name / "condcal_fewshot.json").write_text(json.dumps(out, indent=1), encoding="utf-8")


def summary():
    gi, gt = [], []
    for n in INDUCTIVE:
        f = A.OUT / n / "condcal_inductive.json"
        if f.exists():
            for c in json.load(open(f, encoding="utf-8"))["cells"]:
                gi.append(c["gain_inductive"]); gt.append(c["gain_transductive"])
    res = {"inductive_cells": len(gi), "median_gain_inductive": float(np.median(gi)) if gi else None,
           "median_gain_transductive": float(np.median(gt)) if gt else None}
    f = A.OUT / "seu_gearbox" / "condcal_fewshot.json"
    if f.exists():
        cells = json.load(open(f, encoding="utf-8"))["cells"]
        g32 = np.median([c["n"]["32"] - c["raw"] for c in cells])
        gall = np.median([c["all"] - c["raw"] for c in cells])
        res.update({"fewshot_median_gain_n32": float(g32), "fewshot_median_gain_all": float(gall),
                    "fewshot_curve": {n: float(np.median([c["n"][str(n)] - c["raw"] for c in cells])) for n in NS}})
    (A.OUT / "deploy_summary.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(res)


if __name__ == "__main__":
    if sys.argv[1] == "inductive":
        [inductive(n) for n in sys.argv[2:]]
    elif sys.argv[1] == "fewshot":
        fewshot()
    else:
        summary()
