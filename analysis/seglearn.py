import json
import warnings
from pathlib import Path

import numpy as np
from sklearn.model_selection import StratifiedShuffleSplit

import pipeline.common as A
import pipeline.benchmark as C
from pipeline.paths import RESULTS

warnings.filterwarnings("ignore")
MAIN = ("nasa_milling", "denkena", "femto", "paderborn", "cwru", "seu_gearbox")


def main():
    out = {}
    for ds in MAIN:
        y, groups = A.meta(ds)
        rows = json.load(open(RESULTS / ds / "result.json", encoding="utf-8"))["rows"]
        assert rows == len(y), (ds, rows, len(y))
        X = A.features(ds, "seglearn")
        classes = np.unique(y)
        splits = list(StratifiedShuffleSplit(C.REPEATS, test_size=0.2, random_state=0).split(X, y))
        out[ds] = {}
        for kind in ("logreg", "rf"):
            rnd = C._random(X, y, kind, splits, classes)
            P = C._grouped(X, y, groups, kind, classes)
            out[ds][kind] = {"random_ba": C._ci(rnd[:, 0]), "random_auc": C._ci(rnd[:, 1]),
                             "grouped": [float(v) for v in C._metrics(y, P, classes)]}
            print(ds, kind, out[ds][kind], flush=True)
        (RESULTS / "seglearn_benchmark.json").write_text(json.dumps(out, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
