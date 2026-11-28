import json
import sys
import warnings
from pathlib import Path

import numpy as np
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import LeaveOneGroupOut, StratifiedShuffleSplit

import pipeline.benchmark as C
from data.seu_gearbox import CLASSES, CONDITIONS, FS, WINDOW, load

warnings.filterwarnings("ignore")


def main(folder, res):
    res = Path(res)
    cache = res / "mechanism"
    cache.mkdir(exist_ok=True)
    signals, y, groups = [], [], []
    for label, name in enumerate(CLASSES):
        for cond, (speed, _) in CONDITIONS.items():
            x, _, _ = load(Path(folder) / f"{name}_{cond}.csv")
            for w in range(len(x) // WINDOW):
                s = x[w * WINDOW:(w + 1) * WINDOW].astype(float)
                signals.append((s - s.mean(0)) / s.std(0))
                y.append(label)
                groups.append(speed)
    y, groups = np.array(y), np.array(groups)
    print("windows", len(y), flush=True)
    F = {k: np.load(res / "features" / f"{k}.npy") for k in ("R1", "basic", "catch22", "tsfel")}
    F["basic_z"] = C.extract("basic", signals, FS, cache)
    F["tsfel_z"] = C.extract("tsfel", signals, FS, cache)
    F["catch22+R1"] = np.hstack([F["catch22"], F["R1"]])
    F["tsfel_z+R1"] = np.hstack([F["tsfel_z"], F["R1"]])
    for X in F.values():
        X[~np.isfinite(X)] = np.nan
        X[np.abs(X) > 1e30] = np.nan
    classes = np.unique(y)
    splits = list(StratifiedShuffleSplit(200, test_size=0.2, random_state=0).split(y, y))[:50]
    folds = list(LeaveOneGroupOut().split(y, y, groups))
    out = {}
    for kind in ("logreg", "rf"):
        out[kind] = {}
        for k, X in F.items():
            rnd = [balanced_accuracy_score(y[b], C._model(kind, i).fit(X[a], y[a]).predict(X[b]))
                   for i, (a, b) in enumerate(splits)]
            pred = np.zeros_like(y)
            per = []
            for i, (a, b) in enumerate(folds):
                pred[b] = C._model(kind, i).fit(X[a], y[a]).predict(X[b])
                per.append(balanced_accuracy_score(y[b], pred[b]))
            out[kind][k] = {"random": float(np.mean(rnd)), "grouped": float(balanced_accuracy_score(y, pred)),
                            "per_condition": [float(v) for v in per]}
            print(kind, k, {a: round(v, 3) if isinstance(v, float) else [round(u, 3) for u in v]
                            for a, v in out[kind][k].items()}, flush=True)
    (res / "mechanism.json").write_text(json.dumps(out, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main(*sys.argv[1:3])
