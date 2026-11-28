import sys
from pathlib import Path

import numpy as np
import scipy.io

from pipeline.benchmark import run

WINDOW = 4096
RPM = {0: 1797, 1: 1772, 2: 1750, 3: 1730}
FILES = {0.007: (105, 118, 130), 0.014: (169, 185, 197), 0.021: (209, 222, 234)}


def channel(m, fid, suffix):
    keys = [k for k in m if k.endswith(suffix)]
    own = [k for k in keys if k == f"X{fid:03d}{suffix}"]
    return np.asarray(m[(own or keys)[0]], float).ravel()


def main(folder, out):
    signals, r0, y, groups = [], [], [], []
    for size, firsts in FILES.items():
        for location, first in enumerate(firsts):
            for load in range(4):
                fid = first + load
                m = scipy.io.loadmat(Path(folder) / f"{fid}.mat")
                de, fe = channel(m, fid, "_DE_time"), channel(m, fid, "_FE_time")
                n = min(len(de), len(fe))
                for w in range(n // WINDOW):
                    a = w * WINDOW
                    signals.append(np.column_stack([de[a:a + WINDOW], fe[a:a + WINDOW]]))
                    r0.append([load, RPM[load], fid, w, n])
                    y.append(location)
                    groups.append(int(size * 1000))
    run("CWRU 12k drive end, fault location", signals, 12000, np.array(r0), np.array(y), np.array(groups), out)


if __name__ == "__main__":
    main(*sys.argv[1:3])
