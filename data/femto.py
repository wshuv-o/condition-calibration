import re
import sys
import zipfile
from pathlib import Path

import numpy as np

from pipeline.benchmark import run

FS, STEP = 25600, 5
CONDITION = {1: (1800, 4000), 2: (1650, 4200), 3: (1500, 5000)}
INNER = ("Training_set.zip", "Validation_Set.zip")
NAME = re.compile(r"Bearing(\d)_(\d+)/acc_(\d+)\.csv$")


def read(path):
    text = Path(path).read_text(encoding="latin-1")
    sep = ";" if ";" in text.splitlines()[0] else ","
    return np.array([[float(v) for v in line.split(sep)] for line in text.splitlines() if line.strip()])


def acc(path):
    return read(path)[:, 4:6]


def main(archive, extract_dir, out):
    root = Path(extract_dir)
    chosen = {}
    with zipfile.ZipFile(archive) as outer:
        for name in INNER:
            with zipfile.ZipFile(outer.open(name)) as inner:
                members = {}
                for m in inner.namelist():
                    hit = NAME.search(m)
                    if hit:
                        members.setdefault((int(hit[1]), int(hit[2])), []).append((int(hit[3]), m))
                for bearing, files in members.items():
                    files.sort()
                    for k, (index, m) in enumerate(files):
                        if k % STEP:
                            continue
                        target = root / f"B{bearing[0]}_{bearing[1]}" / f"acc_{index:05d}.csv"
                        if not target.exists():
                            target.parent.mkdir(parents=True, exist_ok=True)
                            target.write_bytes(inner.read(m))
                        chosen.setdefault(bearing, []).append((index, len(files), target))
    signals, r0, y, groups = [], [], [], []
    for (cond, unit), files in sorted(chosen.items()):
        total = files[0][1]
        for index, _, target in files:
            position = (index - 1) / total
            if 0.5 <= position < 0.9:
                continue
            first = read(target)[0]
            signals.append((acc, str(target)))
            r0.append([*CONDITION[cond], index, first[0] * 3600 + first[1] * 60 + first[2]])
            y.append(int(position >= 0.9))
            groups.append(cond * 10 + unit)
    print("bearings", len(chosen), "rows", len(y), "late-life rows", sum(y), flush=True)
    run("FEMTO / PRONOSTIA", signals, FS, np.array(r0), np.array(y), np.array(groups), out)


if __name__ == "__main__":
    main(*sys.argv[1:4])
