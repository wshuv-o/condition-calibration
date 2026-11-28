import json
import sys
import warnings

import numpy as np

import pipeline.common as A
import pipeline.benchmark as C
from pipeline.paths import RESULTS

TOL = {"logreg": 0.005, "rf": 0.01}
warnings.filterwarnings("ignore")


def main(names):
    for name in names:
        pub = json.load(open(A.RESULTS / name / "result.json", encoding="utf-8"))
        data = None
        y, groups = A.meta(name)
        classes = np.unique(y)
        out = {"checks": [], "pass": True}
        for s in C.SETS:
            if s == "tsfresh" and name in ("paderborn", "denkena") and not (A.OUT / name / "features" / "tsfresh.npy").exists():
                out["checks"].append({"set": s, "skipped": "tsfresh cache not available"})
                continue
            X = A.features(name, s, data=data)
            for kind in ("logreg", "rf"):
                P = C._grouped(X, y, groups, kind, classes)
                ba = float(C._metrics(y, P, classes)[0])
                ref = float(pub[kind]["grouped"][s][0])
                ok = abs(ba - ref) <= TOL[kind]
                out["checks"].append({"set": s, "kind": kind, "recomputed": ba, "published": ref, "ok": ok})
                out["pass"] &= ok
                print(name, s, kind, round(ba, 4), "published", round(ref, 4), "ok" if ok else "FAIL", flush=True)
        (A.OUT / name / "reproduce.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
        print(name, "PASS" if out["pass"] else "FAIL", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
