import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from sklearn.model_selection import StratifiedShuffleSplit
from statsmodels.stats.anova import anova_lm

import pipeline.common as A
import pipeline.benchmark as CF
from analysis.deployment import fold_predict
from pipeline.paths import RESULTS

warnings.filterwarnings("ignore")
SETS = ("R1", "basic", "catch22", "tsfel", "seglearn", "minirocket")
K = 9


def main(summary_only=False):
    if summary_only:
        cells = json.load(open(A.OUT / "hust" / "a15.json", encoding="utf-8"))
        return finish(cells)
    y, speed = A.meta("hust")
    classes = np.unique(y)
    splits = list(StratifiedShuffleSplit(200, test_size=0.2, random_state=0).split(y, y))[:50]
    cells = []
    for s in SETS:
        X = A.features("hust", s)
        for kind in ("logreg", "rf"):
            rnd = float(CF._random(X, y, kind, splits, classes)[:, 0].mean())
            raw = float(CF._metrics(y, CF._grouped(X, y, speed, kind, classes), classes)[0])
            P, _ = fold_predict(X, y, speed, speed, kind, classes)
            cc_all = float(CF._metrics(y, P, classes)[0])
            few = []
            for seed in range(5):
                rng = np.random.default_rng(seed)
                target = np.concatenate([rng.choice(np.flatnonzero(speed == v), 8, replace=False) for v in np.unique(speed)])
                P8, _ = fold_predict(X, y, speed, speed, kind, classes, target_rows=target)
                few.append(CF._metrics(y, P8, classes)[0])
            c = {"set": s, "kind": kind, "random": rnd, "raw": raw, "cc_all": cc_all, "cc_8": float(np.mean(few))}
            cells.append(c)
            print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in c.items()}, flush=True)
            (A.OUT / "hust" / "a15.json").write_text(json.dumps(cells, indent=1), encoding="utf-8")
    return finish(cells)


def finish(cells):
    g_all = np.array([c["cc_all"] - c["raw"] for c in cells])
    g_8 = np.array([c["cc_8"] - c["raw"] for c in cells])
    res = {"cells": cells, "improved": int((g_all > 0).sum()), "median_gain_all": float(np.median(g_all)),
           "median_gain_8": float(np.median(g_8))}
    rows = [{"block": c["kind"], "set": c["set"], "design": d, "score": (c[k] - 1 / K) / (1 - 1 / K)}
            for c in cells for d, k in (("random", "random"), ("heldout", "raw"))]
    d = pd.DataFrame(rows)
    a = anova_lm(smf.ols("score ~ C(block) + C(design) + C(set) + C(design):C(set) + C(block):C(design)", d).fit(), typ=2)
    eta = {k.replace("C(", "").replace(")", ""): float(v / a["sum_sq"].sum()) for k, v in a["sum_sq"].items()}
    res["eta_squared"] = eta
    (A.OUT / "hust" / "a15.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    (RESULTS / "hust_a15.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print({k: v for k, v in res.items() if k != "cells"})


if __name__ == "__main__":
    import sys
    main("--summary" in sys.argv)
