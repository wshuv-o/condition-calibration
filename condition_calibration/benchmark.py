import numpy as np
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import VarianceThreshold
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import GroupKFold, LeaveOneGroupOut, StratifiedShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .calibration import ConditionCalibrator

MODELS = {
    "logreg": make_pipeline(SimpleImputer(strategy="median"), VarianceThreshold(), StandardScaler(),
                            LogisticRegression(C=1.0, max_iter=2000)),
    "rf": make_pipeline(SimpleImputer(strategy="median"), RandomForestClassifier(200, random_state=0, n_jobs=-1)),
}


def _heldout(X, y, units, model, conditions=None):
    cv = LeaveOneGroupOut() if len(np.unique(units)) <= 20 else GroupKFold(5)
    pred = np.empty_like(y)
    for tr, te in cv.split(X, y, units):
        Xtr, Xte = X[tr], X[te]
        if conditions is not None:
            cal = ConditionCalibrator().fit(Xtr, conditions[tr])
            Xtr, Xte = cal.transform(Xtr, conditions[tr]), cal.transform(Xte, conditions[te])
        pred[te] = clone(model).fit(Xtr, y[tr]).predict(Xte)
    return balanced_accuracy_score(y, pred)


def heldout_benchmark(feature_sets, y, units, conditions=None, metadata=None, models=None, random_splits=50, seed=0):
    y, units = np.asarray(y), np.asarray(units)
    conditions = None if conditions is None else np.asarray(conditions)
    models = models or MODELS
    sets = dict(feature_sets)
    if metadata is not None:
        sets = {"R0 (metadata)": np.asarray(metadata, float), **sets}
    splits = list(StratifiedShuffleSplit(random_splits, test_size=0.2, random_state=seed).split(y, y))
    rows = []
    for name, X in sets.items():
        X = np.asarray(X, float)
        for mname, model in models.items():
            rnd = np.mean([balanced_accuracy_score(y[b], clone(model).fit(X[a], y[a]).predict(X[b])) for a, b in splits])
            row = {"set": name, "model": mname, "random_split": float(rnd),
                   "held_out_unit": float(_heldout(X, y, units, model))}
            if conditions is not None and not name.startswith("R0"):
                row["held_out_unit_calibrated"] = float(_heldout(X, y, units, model, conditions))
            rows.append(row)
    return rows
