import json
import sys
import warnings
from pathlib import Path

import numpy as np
from scipy.linalg import eigh
from scipy.stats import wilcoxon
from sklearn.model_selection import GroupKFold, LeaveOneGroupOut

import pipeline.common as A
import pipeline.benchmark as CF
from analysis.calibration import COUNTED
from pipeline.paths import RESULTS

warnings.filterwarnings("ignore")
MAX_PC, SHARE, MU, TCA_DIM = 64, 0.95, 1.0, 30
DATASETS = COUNTED + ("hust",)


def pca_scores(X):
    X = np.array(X, float)
    med = np.nanmedian(X, 0)
    X = np.where(np.isfinite(X), X, np.where(np.isfinite(med), med, 0.0))
    sd = X.std(0)
    X = (X[:, sd > 0] - X[:, sd > 0].mean(0)) / sd[sd > 0]
    w, V = np.linalg.eigh(X @ X.T)
    order = np.argsort(w)[::-1]
    w, V = np.clip(w[order], 0, None), V[:, order]
    k = int(min(MAX_PC, np.searchsorted(np.cumsum(w) / w.sum(), SHARE) + 1))
    return V[:, :k] * np.sqrt(w[:k])


def _msqrt(C, inverse=False):
    e, U = np.linalg.eigh(C)
    e = np.clip(e, 1e-12, None)
    return U @ np.diag(e ** (-0.5 if inverse else 0.5)) @ U.T


def coral(Xs, Xt):
    d = Xs.shape[1]
    Cs, Ct = np.cov(Xs, rowvar=False) + np.eye(d), np.cov(Xt, rowvar=False) + np.eye(d)
    return Xs @ _msqrt(Cs, inverse=True) @ _msqrt(Ct), Xt


def tca(Xs, Xt):
    X = np.vstack([Xs, Xt])
    ns, nt = len(Xs), len(Xt)
    diff = Xs.mean(0) - Xt.mean(0)
    XLX = np.outer(diff, diff)
    Xc = X - X.mean(0)
    XHX = Xc.T @ Xc
    d = X.shape[1]
    m = min(TCA_DIM, d)
    w, W = eigh(XHX, XLX + MU * np.eye(d))
    W = W[:, np.argsort(w)[::-1][:m]]
    return Xs @ W, Xt @ W


METHODS = {"pca": lambda s, t: (s, t), "coral": coral, "tca": tca}


def grouped(Z, y, groups, kind, classes, method):
    cv = LeaveOneGroupOut() if len(np.unique(groups)) <= 20 else GroupKFold(5)
    P = np.zeros((len(y), len(classes)))
    for i, (a, b) in enumerate(cv.split(Z, y, groups)):
        Zs, Zt = METHODS[method](Z[a], Z[b])
        P[b] = CF._proba(CF._model(kind, i).fit(Zs, y[a]), Zt, classes)
    return P


def reference(name):
    if name == "hust":
        cells = json.load(open(A.OUT / "hust" / "a15.json", encoding="utf-8"))["cells"]
        return {(c["set"], c["kind"]): {"raw": c["raw"], "cc": c["cc_all"]} for c in cells}
    cells = json.load(open(A.OUT / name / "condcal.json", encoding="utf-8"))["cells"]
    return {(c["set"], c["kind"]): {"raw": c["raw"], "cc": c["cc"]} for c in cells}


def run(name):
    y, groups = A.meta(name)
    classes = np.unique(y)
    ref = reference(name)
    path = A.OUT / name / "da.json"
    out = {"dataset": name, "cells": []}
    for s in dict.fromkeys(k[0] for k in ref):
        Z = pca_scores(A.features(name, s))
        for kind in ("logreg", "rf"):
            c = {"set": s, "kind": kind, "pcs": int(Z.shape[1]), **ref[(s, kind)]}
            for m in METHODS:
                c[m] = float(CF._metrics(y, grouped(Z, y, groups, kind, classes, m), classes)[0])
            out["cells"].append(c)
            print(name, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in c.items()}, flush=True)
            path.write_text(json.dumps(out, indent=1), encoding="utf-8")


def summary():
    cells = []
    for n in DATASETS:
        f = A.OUT / n / "da.json"
        if f.exists():
            cells += [dict(c, dataset=n) for c in json.load(open(f, encoding="utf-8"))["cells"]]
    res = {"datasets": sorted({c["dataset"] for c in cells}), "cells": len(cells)}
    cc = np.array([c["cc"] for c in cells])
    for m in ("pca", "coral", "tca"):
        v = np.array([c[m] for c in cells])
        d = cc - v
        res[m] = {"median": float(np.median(v)), "median_gain_over_raw": float(np.median(v - [c["raw"] for c in cells])),
                  "cc_at_least_as_good": int((d >= 0).sum()), "median_cc_minus": float(np.median(d)),
                  "wilcoxon_p": float(wilcoxon(d).pvalue) if np.any(d != 0) else 1.0}
    res["cc_median"] = float(np.median(cc))
    best = {}
    for n in res["datasets"]:
        cs = [c for c in cells if c["dataset"] == n]
        best[n] = {m: float(max(c[m] for c in cs)) for m in ("raw", "cc", "coral", "tca")}
    res["best_per_dataset"] = best
    res["cell_list"] = cells
    (RESULTS / "da_summary.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print({k: v for k, v in res.items() if k != "cell_list"})


if __name__ == "__main__":
    summary() if sys.argv[1] == "--summary" else [run(n) for n in sys.argv[1:]]
