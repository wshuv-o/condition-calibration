import re
import sys
from pathlib import Path

import numpy as np
import scipy.io

from pipeline.benchmark import run

FS = 64000
SPEED, TORQUE, FORCE = {"N15": 1500, "N09": 900}, {"M07": 0.7, "M01": 0.1}, {"F10": 1000, "F04": 400}
NAME = re.compile(r"^(N\d\d)_(M\d\d)_(F\d\d)_(K[AI0]\d\d)_(\d+)\.mat$")


def vibration(path):
    m = scipy.io.loadmat(path, squeeze_me=True, struct_as_record=False)
    rec = m[[k for k in m if not k.startswith("__")][0]]
    for entry in np.atleast_1d(rec.Y):
        if str(entry.Name) == "vibration_1":
            return np.asarray(entry.Data, float).reshape(-1, 1)
    raise ValueError(f"no vibration_1 in {path}")


def main(folder, out):
    signals, r0, y, groups = [], [], [], []
    files = sorted(p for p in Path(folder).rglob("*.mat") if NAME.match(p.name))
    for path in files:
        n, mo, f, bearing, rep = NAME.match(path.name).groups()
        label = 0 if bearing.startswith("K0") else (1 if bearing.startswith("KA") else 2)
        signals.append((vibration, str(path)))
        r0.append([SPEED[n], TORQUE[mo], FORCE[f], int(rep), path.stat().st_size])
        y.append(label)
        groups.append(bearing)
    print("files", len(files), "bearings", len(set(groups)), flush=True)
    _, g = np.unique(groups, return_inverse=True)
    run("Paderborn, real damage", signals, FS, np.array(r0, float), np.array(y), g, out)


if __name__ == "__main__":
    main(*sys.argv[1:3])
