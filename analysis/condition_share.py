import json
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

import pipeline.common as A
from analysis.calibration import conditions
from pipeline.paths import RESULTS

DATASETS = ("seu_gearbox", "cwru", "paderborn", "paderborn_artificial", "femto", "nasa_milling", "denkena", "hust")


def share(X, cond):
    X = np.array(X, float)
    X[np.abs(X) > 1e30] = np.nan
    X = np.where(np.isfinite(X), X, np.nanmedian(X, 0))
    X = X[:, np.nanstd(X, 0) > 0]
    X = (X - X.mean(0)) / X.std(0)
    units = np.unique(cond)
    n = np.array([np.sum(cond == u) for u in units], float)
    N, k = n.sum(), len(units)
    means = np.vstack([X[cond == u].mean(0) for u in units])
    msb = (n[:, None] * means ** 2).sum(0) / (k - 1)
    msw = sum(((X[cond == u] - means[i]) ** 2).sum(0) for i, u in enumerate(units)) / (N - k)
    n0 = (N - np.sum(n ** 2) / N) / (k - 1)
    with np.errstate(all="ignore"):
        icc = (msb - msw) / (msb + (n0 - 1) * msw)
    return float(np.nanmedian(icc[np.isfinite(icc)]))


def main():
    rows = []
    for ds in DATASETS:
        if ds == "hust":
            _, cond = A.meta("hust")
            cells = json.load(open(A.OUT / "hust" / "a15.json", encoding="utf-8"))["cells"]
            gain = {(c["set"], c["kind"]): c["cc_all"] - c["raw"] for c in cells}
        else:
            cond = conditions(ds)
            cells = json.load(open(A.OUT / ds / "condcal.json", encoding="utf-8"))["cells"]
            gain = {(c["set"], c["kind"]): c["gain"] for c in cells}
        for s in sorted({k[0] for k in gain}):
            sh = share(A.features(ds, s), cond)
            for kind in ("logreg", "rf"):
                if (s, kind) in gain:
                    rows.append({"dataset": ds, "set": s, "kind": kind, "condition_share": sh, "gain": gain[(s, kind)]})
            print(ds, s, round(sh, 3), flush=True)
    sh = np.array([r["condition_share"] for r in rows]); g = np.array([r["gain"] for r in rows])
    rho, p = spearmanr(sh, g)
    per_ds = {ds: {"median_share": float(np.median([r["condition_share"] for r in rows if r["dataset"] == ds])),
                   "median_gain": float(np.median([r["gain"] for r in rows if r["dataset"] == ds]))} for ds in DATASETS}
    rho_ds, p_ds = spearmanr([v["median_share"] for v in per_ds.values()], [v["median_gain"] for v in per_ds.values()])
    out = {"cells": len(rows), "spearman_cells": float(rho), "p_cells": float(p), "per_dataset": per_ds,
           "spearman_datasets": float(rho_ds), "p_datasets": float(p_ds), "label": "exploratory", "rows": rows}
    (RESULTS / "condition_share.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print({k: v for k, v in out.items() if k != "rows"})


if __name__ == "__main__":
    main()
