import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin


class ConditionCalibrator(BaseEstimator, TransformerMixin):

    def __init__(self, min_std=0.0):
        self.min_std = min_std

    @staticmethod
    def _clean(X, median):
        X = np.array(X, dtype=float)
        bad = ~np.isfinite(X)
        if bad.any():
            X[bad] = np.broadcast_to(median, X.shape)[bad]
        return X

    def fit(self, X, conditions, y=None):
        X = np.array(X, dtype=float)
        conditions = np.asarray(conditions)
        med = np.nanmedian(np.where(np.isfinite(X), X, np.nan), axis=0)
        self.median_ = np.where(np.isfinite(med), med, 0.0)
        X = self._clean(X, self.median_)
        self.stats_ = {}
        for c in np.unique(conditions):
            rows = X[conditions == c]
            self.stats_[c] = (rows.mean(0), rows.std(0))
        return self

    def _scale(self, X, mean, std):
        std = np.where(std > self.min_std, std, np.inf)
        return (X - mean) / std

    def transform(self, X, conditions, reference=None):
        X = self._clean(X, self.median_)
        conditions = np.asarray(conditions)
        Z = np.empty_like(X)
        for c in np.unique(conditions):
            rows = conditions == c
            if c in self.stats_:
                mean, std = self.stats_[c]
            else:
                src = X[rows] if reference is None else self._clean(reference, self.median_)
                mean, std = src.mean(0), src.std(0)
            Z[rows] = self._scale(X[rows], mean, std)
        return Z

    def fit_transform(self, X, conditions, y=None):
        return self.fit(X, conditions).transform(X, conditions)


def condition_share(X, conditions):
    X = np.array(X, dtype=float)
    X[np.abs(X) > 1e30] = np.nan
    X = np.where(np.isfinite(X), X, np.nanmedian(X, 0))
    X = X[:, np.nanstd(X, 0) > 0]
    X = (X - X.mean(0)) / X.std(0)
    conditions = np.asarray(conditions)
    groups = np.unique(conditions)
    n = np.array([np.sum(conditions == g) for g in groups], float)
    N, k = n.sum(), len(groups)
    means = np.vstack([X[conditions == g].mean(0) for g in groups])
    msb = (n[:, None] * means ** 2).sum(0) / (k - 1)
    msw = sum(((X[conditions == g] - means[i]) ** 2).sum(0) for i, g in enumerate(groups)) / (N - k)
    n0 = (N - np.sum(n ** 2) / N) / (k - 1)
    with np.errstate(all="ignore"):
        icc = (msb - msw) / (msb + (n0 - 1) * msw)
    return float(np.nanmedian(icc[np.isfinite(icc)]))
