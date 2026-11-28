import sys
from pathlib import Path

import numpy as np
import scipy.io

from pipeline.benchmark import run

CHANNELS = ("smcAC", "smcDC", "vib_table", "vib_spindle", "AE_table", "AE_spindle")
R0 = ("DOC", "feed", "material", "run", "time")


def scalar(r, k):
    v = np.asarray(r[k], float).ravel()
    return float(v[0]) if v.size else np.nan


def main(mat, out):
    m = scipy.io.loadmat(mat)["mill"][0]
    rows = [r for r in m if np.isfinite(scalar(r, "VB"))]
    signals = [np.column_stack([np.asarray(r[c], float).ravel() for c in CHANNELS]) for r in rows]
    r0 = np.array([[scalar(r, k) for k in R0] for r in rows])
    y = np.array([scalar(r, "VB") >= 0.3 for r in rows], int)
    groups = np.array([scalar(r, "case") for r in rows], int)
    run("NASA milling", signals, 250, r0, y, groups, out)


if __name__ == "__main__":
    main(*sys.argv[1:3])
