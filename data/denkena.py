import sys
from pathlib import Path

import h5py
import numpy as np

from pipeline.benchmark import run

FS, WORN = 25000, 75
CHANNELS = ("force_sensor_x", "force_sensor_y", "force_sensor_z")


def force(path):
    with h5py.File(path, "r") as f:
        return np.column_stack([np.asarray(f["signals_sensor"][c], float).ravel() for c in CHANNELS])


def label(f, key):
    return float(np.asarray(f["labels"][key]).ravel()[0])


def main(folder, out):
    signals, r0, y, groups = [], [], [], []
    for path in sorted(Path(folder).glob("*.h5")):
        with h5py.File(path, "r") as f:
            n = f["signals_sensor"]["force_sensor_x"].size
            machine, tool = label(f, "machine"), label(f, "tool")
            r0.append([machine, label(f, "run"), label(f, "cumulated_tool_contact_time"), n])
            y.append(int(label(f, "wear") >= WORN))
            groups.append(int(tool))
        signals.append((force, str(path)))
    run("Denkena milling, subsample", signals, FS, np.array(r0), np.array(y), np.array(groups), out)


if __name__ == "__main__":
    main(*sys.argv[1:3])
