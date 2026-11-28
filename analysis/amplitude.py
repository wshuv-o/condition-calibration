import json
import sys
import warnings

import numpy as np
from scipy.stats import rankdata
from sklearn.model_selection import StratifiedShuffleSplit

import pipeline.common as A
import pipeline.benchmark as C

warnings.filterwarnings("ignore")


def cells(name):
    y, groups = A.meta(name)
    classes = np.unique(y)
    splits = list(StratifiedShuffleSplit(200, test_size=0.2, random_state=0).split(y, y))[:50]
    out = []
    for s in A.Z_SETS:
        X, Xz = A.features(name, s), A.features(name, s, z=True)
        for kind in ("logreg", "rf"):
            r = C._random(X, y, kind, splits, classes)[:, 0]
            rz = C._random(Xz, y, kind, splits[:25], classes)[:, 0]
            g = C._metrics(y, C._grouped(X, y, groups, kind, classes), classes)[0]
            gz = C._metrics(y, C._grouped(Xz, y, groups, kind, classes), classes)[0]
            c = {"set": s, "kind": kind, "A": float(r[:25].mean() - rz.mean()),
                 "D": float(r[25:].mean() - g), "ba_random": float(r.mean()), "ba_random_z": float(rz.mean()),
                 "ba_grouped": float(g), "ba_grouped_z": float(gz)}
            out.append(c)
            print(name, s, kind, {k: round(v, 3) for k, v in c.items() if isinstance(v, float)}, flush=True)
    (A.OUT / name / "amplitude.json").write_text(json.dumps(out, indent=1), encoding="utf-8")


def partial_spearman(a, d, b):
    ra, rd, rb = (rankdata(v) for v in (a, d, b))
    r = np.corrcoef([ra, rd, rb])
    return (r[0, 1] - r[0, 2] * r[1, 2]) / np.sqrt((1 - r[0, 2] ** 2) * (1 - r[1, 2] ** 2))


def summary():
    data = {n: json.load(open(A.OUT / n / "amplitude.json", encoding="utf-8"))
            for n in A.DATASETS if (A.OUT / n / "amplitude.json").exists()}
    rows = [(n, c) for n, cs in data.items() for c in cs]
    get = lambda rs, k: np.array([c[k] for _, c in rs])
    est = float(partial_spearman(get(rows, "A"), get(rows, "D"), get(rows, "ba_random")))
    rng, names, bs = np.random.default_rng(0), list(data), []
    for _ in range(2000):
        pick = rng.choice(names, len(names))
        rs = [(n, c) for n in pick for c in data[n]]
        if len({n for n, _ in rs}) < 2:
            continue
        v = partial_spearman(get(rs, "A"), get(rs, "D"), get(rs, "ba_random"))
        if np.isfinite(v):
            bs.append(v)
    ci = [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]
    res = {"datasets": names, "cells": len(rows), "partial_spearman": est, "ci": ci,
           "boot_resamples": len(bs)}
    (A.OUT / "amplitude_summary.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(res)


if __name__ == "__main__":
    if sys.argv[1] == "--summary":
        summary()
    else:
        for n in sys.argv[1:]:
            cells(n)
