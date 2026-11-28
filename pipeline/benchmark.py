import json
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.stats import kurtosis, skew
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import VarianceThreshold
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import GroupKFold, LeaveOneGroupOut, StratifiedShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

REPEATS, BOOT = 200, 2000
WORKERS = int(__import__("os").environ.get("CC_WORKERS", "2"))
SETS = ("R1", "basic", "catch22", "tsfel", "tsfresh", "minirocket")
FIT_ROWS, BATCH, FIT_SAMPLES = 512, 64, 64_000_000


def _basic(x):
    d = np.diff(x)
    return [x.mean(), x.std(), x.min(), x.max(), np.median(x), np.ptp(x), np.sqrt(np.mean(x * x)),
            skew(x), kurtosis(x), np.abs(d).mean(), np.mean(np.diff(np.signbit(x - x.mean())) != 0)]


def _row(args):
    name, x, fs = args
    warnings.filterwarnings("ignore")
    if isinstance(x, tuple):
        x = x[0](x[1])
    x = np.asarray(x, float)
    out = []
    for c in range(x.shape[1]):
        s = x[:, c]
        if name == "R1":
            out += [s.mean(), s.std()]
        elif name == "basic":
            out += _basic(s)
        elif name == "catch22":
            import pycatch22
            out += pycatch22.catch22_all(s.tolist())["values"]
        elif name == "tsfel":
            import tsfel
            cfg = {**tsfel.get_features_by_domain("statistical"), **tsfel.get_features_by_domain("temporal")}
            out += tsfel.time_series_features_extractor(cfg, s, fs=fs, verbose=0).to_numpy(float).ravel().tolist()
        elif name == "tsfresh":
            import pandas as pd
            from tsfresh import extract_features
            from tsfresh.feature_extraction import EfficientFCParameters
            frame = pd.DataFrame({"id": 0, "t": np.arange(len(s)), "v": s})
            out += extract_features(frame, column_id="id", column_sort="t", default_fc_parameters=
                                    EfficientFCParameters(), n_jobs=0, disable_progressbar=True
                                    ).to_numpy(float).ravel().tolist()
    return out


def _load(s):
    return np.asarray(s[0](s[1]) if isinstance(s, tuple) else s, np.float32)


def _minirocket(signals, cache):
    path = Path(cache) / "minirocket.npy"
    if path.exists():
        return np.load(path)
    from sktime.transformations.panel.rocket import MiniRocketMultivariate
    first = _load(signals[0])
    length = min(len(_load(s)) for s in signals)
    panel = lambda rows: np.stack([_load(signals[i])[:length].T for i in rows]).astype(np.float32)
    n_fit = int(min(FIT_ROWS, len(signals), max(64, FIT_SAMPLES // (length * first.shape[1]))))
    fit_rows = np.sort(np.random.default_rng(0).choice(len(signals), n_fit, replace=False))
    transform = MiniRocketMultivariate(random_state=0, n_jobs=1).fit(panel(fit_rows))
    X = np.vstack([np.asarray(transform.transform(panel(range(a, min(a + BATCH, len(signals))))), float)
                   for a in range(0, len(signals), BATCH)])
    np.save(path, X)
    return X


def extract(name, signals, fs, cache):
    path = Path(cache) / f"{name}.npy"
    if path.exists():
        return np.load(path)
    parts = Path(cache) / f"{name}.parts"
    parts.mkdir(exist_ok=True)
    rng = __import__("os").environ.get("CC_ROW_RANGE")
    lo, hi = (int(v) for v in rng.split(":")) if rng else (0, len(signals))
    blocks = []
    with ProcessPoolExecutor(WORKERS) as pool:
        for a in range(0, len(signals), 32):
            if not lo <= a < hi:
                continue
            part = parts / f"{a:06d}.npy"
            if part.exists():
                blocks.append(np.load(part))
                continue
            B = np.array(list(pool.map(_row, [(name, s, fs) for s in signals[a:a + 32]], chunksize=4)), float)
            np.save(part, B)
            blocks.append(B)
            print(name, "rows", a + len(B), "of", len(signals), flush=True)
    if rng:
        return None
    X = np.vstack(blocks)
    X[~np.isfinite(X)] = np.nan
    np.save(path, X)
    return X


def _model(kind, seed):
    if kind == "logreg":
        return make_pipeline(SimpleImputer(strategy="median"), VarianceThreshold(), StandardScaler(),
                             LogisticRegression(C=1.0, max_iter=2000))
    return make_pipeline(SimpleImputer(strategy="median"), RandomForestClassifier(200, random_state=seed, n_jobs=6))


def _proba(model, X, classes):
    p, out = model.predict_proba(X), np.zeros((len(X), len(classes)))
    for j, c in enumerate(model.classes_):
        out[:, np.searchsorted(classes, c)] = p[:, j]
    return out


def _metrics(y, P, classes):
    ba = balanced_accuracy_score(y, classes[P.argmax(1)])
    if len(np.unique(y)) < 2:
        return ba, np.nan
    auc = roc_auc_score(y, P[:, 1]) if len(classes) == 2 else \
        roc_auc_score(y, P, multi_class="ovr", average="macro", labels=classes)
    return ba, auc


def _random(X, y, kind, splits, classes):
    res = []
    for i, (a, b) in enumerate(splits):
        m = _model(kind, i).fit(X[a], y[a])
        res.append(_metrics(y[b], _proba(m, X[b], classes), classes))
    return np.array(res)


def _grouped(X, y, groups, kind, classes):
    cv = LeaveOneGroupOut() if len(np.unique(groups)) <= 20 else GroupKFold(5)
    P = np.zeros((len(y), len(classes)))
    for i, (a, b) in enumerate(cv.split(X, y, groups)):
        P[b] = _proba(_model(kind, i).fit(X[a], y[a]), X[b], classes)
    return P


def _boot(y, groups, Ps, classes, seed=0):
    rng, units = np.random.default_rng(seed), np.unique(groups)
    index = {u: np.flatnonzero(groups == u) for u in units}
    out = []
    for _ in range(BOOT):
        rows = np.concatenate([index[u] for u in rng.choice(units, len(units))])
        if len(np.unique(y[rows])) < len(classes):
            continue
        out.append([_metrics(y[rows], P[rows], classes) for P in Ps])
    return np.array(out)


def _ci(v):
    v = v[np.isfinite(v)]
    return [float(np.mean(v)), float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]


def run(name, signals, fs, r0, y, groups, out_dir):
    warnings.filterwarnings("ignore")
    out_dir = Path(out_dir)
    cache = out_dir / "features"
    cache.mkdir(parents=True, exist_ok=True)
    y, groups, r0 = np.asarray(y), np.asarray(groups), np.asarray(r0, float)
    classes = np.unique(y)
    feats = {s: (_minirocket(signals, cache) if s == "minirocket" else extract(s, signals, fs, cache))
             for s in SETS}
    print(name, "features:", {k: v.shape for k, v in feats.items()}, flush=True)
    for X in feats.values():
        X[np.abs(X) > 1e30] = np.nan
    inputs = {"R0": r0, "R0 shuffled": r0}
    inputs.update(feats)
    inputs.update({f"R0+{s}": np.hstack([r0, feats[s]]) for s in SETS})
    shuffled = np.random.default_rng(1).permutation(y)

    splits = list(StratifiedShuffleSplit(REPEATS, test_size=0.2, random_state=0).split(r0, y))
    lines = [f"# {name}", f"rows {len(y)}, classes {dict(zip(*np.unique(y, return_counts=True)))}, "
             f"groups {len(np.unique(groups))}, channels {np.shape(_first(signals))[1]}, fs {fs}",
             f"feature counts: " + ", ".join(f"{k} {v.shape[1]}" for k, v in inputs.items())]
    summary = {"dataset": name, "rows": int(len(y)), "groups": int(len(np.unique(groups)))}

    for kind in ("logreg", "rf"):
        rnd, grp = {}, {}
        for key, X in inputs.items():
            labels = shuffled if key == "R0 shuffled" else y
            rnd[key] = _random(X, labels, kind, splits, classes)
            if key != "R0 shuffled":
                grp[key] = _grouped(X, y, groups, kind, classes)
            print(name, kind, key, "done", flush=True)
        keys = list(grp)
        boot = _boot(y, groups, [grp[k] for k in keys], classes)
        pooled = {k: _metrics(y, grp[k], classes) for k in keys}

        lines.append(f"\n## {kind}")
        lines.append("input | random BA mean [2.5, 97.5 pct of repeats] | random AUC | grouped BA [group bootstrap] | grouped AUC")
        for k in inputs:
            r = rnd[k]
            row = f"{k} | {_fmt(_ci(r[:, 0]))} | {_fmt(_ci(r[:, 1]))}"
            if k in grp:
                j = keys.index(k)
                row += f" | {pooled[k][0]:.3f} [{np.nanpercentile(boot[:, j, 0], 2.5):.3f}, " \
                       f"{np.nanpercentile(boot[:, j, 0], 97.5):.3f}] | {pooled[k][1]:.3f} " \
                       f"[{np.nanpercentile(boot[:, j, 1], 2.5):.3f}, {np.nanpercentile(boot[:, j, 1], 97.5):.3f}]"
            lines.append(row)

        r0j = keys.index("R0")
        gains = {}
        lines.append("gain in AUC of R0+set over R0 | random (spread of repeats) | grouped (group bootstrap)")
        for s in SETS:
            gr = _ci(rnd[f"R0+{s}"][:, 1] - rnd["R0"][:, 1])
            d = boot[:, keys.index(f"R0+{s}"), 1] - boot[:, r0j, 1]
            gg = [float(pooled[f"R0+{s}"][1] - pooled["R0"][1]), float(np.nanpercentile(d, 2.5)),
                  float(np.nanpercentile(d, 97.5))]
            gains[s] = {"random": gr, "grouped": gg}
            lines.append(f"{s} | {_fmt(gr)} | {_fmt(gg)}")

        lines.append(f"control, R0 shuffled labels, random BA: {_fmt(_ci(rnd['R0 shuffled'][:, 0]))}")
        summary[kind] = {"gains": gains,
                         "random_ba": {k: _ci(v[:, 0]) for k, v in rnd.items()},
                         "grouped": {k: [float(v) for v in pooled[k]] for k in keys}}
        (out_dir / "result.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")

    (out_dir / "result.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print("\n".join(lines), flush=True)


def _first(signals):
    s = signals[0]
    return s[0](s[1]) if isinstance(s, tuple) else s


def _fmt(v):
    return f"{v[0]:.3f} [{v[1]:.3f}, {v[2]:.3f}]"
