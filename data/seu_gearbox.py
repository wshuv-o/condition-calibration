import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from pipeline.benchmark import run

WINDOW, FS = 4096, 5120
CLASSES = ("Chipped", "Health", "Miss", "Root", "Surface")
CONDITIONS = {"20_0": (20, 0), "30_2": (30, 2)}
CHANNELS = [1, 2, 3]
NUMBER = re.compile(r"^\s*-?\d+(\.\d+)?([eE][-+]?\d+)?\s*([,\t]|$)")


def load(path):
    with open(path, encoding="latin-1") as f:
        for skip, line in enumerate(f):
            if NUMBER.match(line):
                break
    sep = "," if "," in line else "\t"
    data = pd.read_csv(path, sep=sep, header=None, skiprows=skip, encoding="latin-1", usecols=range(8))
    return data.iloc[:, CHANNELS].to_numpy(np.float32), skip, sep


def main(folder, out):
    signals, r0, y, groups = [], [], [], []
    for label, name in enumerate(CLASSES):
        for cond, (speed, load_) in CONDITIONS.items():
            x, skip, sep = load(Path(folder) / f"{name}_{cond}.csv")
            print(name, cond, x.shape, "header lines", skip, "separator", repr(sep), flush=True)
            for w in range(len(x) // WINDOW):
                signals.append(x[w * WINDOW:(w + 1) * WINDOW])
                r0.append([speed, load_, w, len(x)])
                y.append(label)
                groups.append(speed)
    run("SEU gearbox, gear set", signals, FS, np.array(r0), np.array(y), np.array(groups), out)


if __name__ == "__main__":
    main(*sys.argv[1:3])
