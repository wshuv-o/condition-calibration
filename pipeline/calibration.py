import numpy as np


def calibrate(X, groups):
    X = np.array(X, float)
    med = np.nanmedian(X, 0)
    X = np.where(np.isfinite(X), X, np.where(np.isfinite(med), med, 0.0))
    out = np.zeros_like(X)
    for u in np.unique(groups):
        rows = groups == u
        m, s = X[rows].mean(0), X[rows].std(0)
        out[rows] = np.where(s > 0, (X[rows] - m) / np.where(s > 0, s, 1), 0.0)
    return out
