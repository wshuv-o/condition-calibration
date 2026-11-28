import re
import sys
from pathlib import Path

import numpy as np

from pipeline.benchmark import run

FS, WINDOW, PER_FILE = 25600, 4096, 20
STATES = ("H", "0.5X_I", "0.5X_O", "0.5X_B", "0.5X_C", "I", "O", "B", "C")
NAME = re.compile(r"^(.+)_(\d+)[Hh]z\.xls$")


def read(path):
    lines = Path(path).read_text(encoding="latin-1").splitlines()
    start = lines.index("Data") + 1
    data = np.loadtxt(lines[start:start + WINDOW * PER_FILE], dtype=np.float32)
    return data[:, 2:5]


def main(folder, out):
    signals, r0, y, groups = [], [], [], []
    for path in sorted(Path(folder).glob("*.xls")):
        m = NAME.match(path.name)
        if not m or m.group(1) not in STATES:
            continue
        state, speed = m.group(1), int(m.group(2))
        x = read(path)
        for w in range(min(PER_FILE, len(x) // WINDOW)):
            signals.append(x[w * WINDOW:(w + 1) * WINDOW])
            r0.append([speed, w])
            y.append(STATES.index(state))
            groups.append(speed)
    print("windows", len(y), "states", len(set(y)), "speeds", sorted(set(groups)), flush=True)
    run("HUST bearing", signals, FS, np.array(r0, float), np.array(y), np.array(groups), out)


if __name__ == "__main__":
    main(*sys.argv[1:3])
