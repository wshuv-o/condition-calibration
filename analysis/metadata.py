import json
import sys
import warnings

import numpy as np

import pipeline.common as A
import pipeline.benchmark as C

warnings.filterwarnings("ignore")


def holm(p):
    p = np.asarray(p, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(p) - rank) * p[i]))
        adj[i] = running
    return adj


def main(name):
    y, groups = A.meta(name)
    r0 = np.load(A.OUT / name / "meta.npz")["r0"]
    classes = np.unique(y)
    units = np.unique(groups)
    index = {u: np.flatnonzero(groups == u) for u in units}
    rng = np.random.default_rng(0)
    draws = []
    while len(draws) < 2000:
        rows = np.concatenate([index[u] for u in rng.choice(units, len(units))])
        if len(np.unique(y[rows])) == len(classes):
            draws.append(rows)
    out = {"units": int(len(units))}
    for kind in ("logreg", "rf"):
        base = C._grouped(r0, y, groups, kind, classes)
        res = {}
        for s in [s for s in C.SETS if not (s == "tsfresh" and name == "denkena"
                                             and not (A.OUT / name / "features" / "tsfresh.npy").exists())]:
            P = C._grouped(np.hstack([r0, A.features(name, s)]), y, groups, kind, classes)
            est = [C._metrics(y, P, classes)[j] - C._metrics(y, base, classes)[j] for j in (0, 1)]
            bs = np.array([[C._metrics(y[d], P[d], classes)[j] - C._metrics(y[d], base[d], classes)[j]
                            for j in (0, 1)] for d in draws])
            res[s] = {}
            for j, metric in enumerate(("ba", "auc")):
                v = bs[:, j][np.isfinite(bs[:, j])]
                p = float(min(1.0, 2 * min(np.mean(v <= 0), np.mean(v >= 0))))
                res[s][metric] = {"gain": float(est[j]), "ci": [float(np.percentile(v, 2.5)),
                                                                float(np.percentile(v, 97.5))], "p": p}
            print(name, kind, s, {m: round(res[s][m]["gain"], 3) for m in ("ba", "auc")}, flush=True)
        for metric in ("ba", "auc"):
            adj = holm([res[s][metric]["p"] for s in res])
            for s, a in zip(list(res), adj):
                res[s][metric]["p_holm"] = float(a)
        out[kind] = res
        (A.OUT / name / "holm.json").write_text(json.dumps(out, indent=1), encoding="utf-8")


if __name__ == "__main__":
    for n in sys.argv[1:]:
        main(n)
