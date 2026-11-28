import sys
from pathlib import Path

import h5py
import numpy as np

from pipeline.benchmark import run

FS, WINDOW = 2000, 20000
MONTHS = "Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec".split()


def first_window(path):
    with h5py.File(path, "r") as f:
        return np.asarray(f["vibration_data"], float)[:WINDOW]


def main(root, out):
    root = Path(root)
    meta = []
    for path in sorted(root.rglob("*.h5")):
        machine, operation, label, _ = path.relative_to(root).parts
        _, month, year, _, _ = path.stem.split("_")
        with h5py.File(path, "r") as f:
            n = f["vibration_data"].shape[0]
        if n < WINDOW:
            continue
        meta.append((int(machine[1:]), int(operation[2:]), int(year) * 12 + MONTHS.index(month), n,
                     int(label == "bad"), str(path)))
    signals = [(first_window, m[-1]) for m in meta]
    r0 = np.array([m[:4] for m in meta], float)
    y = np.array([m[4] for m in meta])
    groups = np.array([m[0] for m in meta])
    print("recordings", len(y), "bad", int(y.sum()), "machines", sorted(set(groups)), flush=True)
    run("Bosch CNC, first 10 s", signals, FS, r0, y, groups, out)


if __name__ == "__main__":
    main(*sys.argv[1:3])
