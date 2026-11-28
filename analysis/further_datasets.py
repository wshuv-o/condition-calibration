import json
import sys
import warnings

import numpy as np
from sklearn.model_selection import StratifiedShuffleSplit

import pipeline.common as A
import pipeline.benchmark as C

warnings.filterwarnings("ignore")


def main(name):
    y, groups = A.meta(name)
    r0 = np.load(A.OUT / name / "meta.npz")["r0"]
    classes = np.unique(y)
    n = int(__import__("os").environ.get("CC_SPLITS", "200"))
    splits = list(StratifiedShuffleSplit(200, test_size=0.2, random_state=0).split(y, y))[:n]
    sets = [s for s in A.SETS7 if not (s == "tsfresh" and not (A.OUT / name / "features" / "tsfresh.npy").exists())]
    inputs = {"R0": r0, **{s: A.features(name, s) for s in sets}}
    out = {"rows": int(len(y)), "units": int(len(np.unique(groups))), "classes": np.bincount(y).tolist()}
    for kind in ("logreg", "rf"):
        out[kind] = {}
        for k, X in inputs.items():
            rnd = C._random(X, y, kind, splits, classes)[:, 0]
            grp = C._metrics(y, C._grouped(X, y, groups, kind, classes), classes)[0]
            out[kind][k] = {"random": float(rnd.mean()), "grouped": float(grp)}
            print(name, kind, k, round(rnd.mean(), 3), round(grp, 3), flush=True)
        (A.OUT / name / "explore.json").write_text(json.dumps(out, indent=1), encoding="utf-8")


if __name__ == "__main__":
    for n in sys.argv[1:]:
        main(n)
