import importlib
import os
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

import pipeline.benchmark as C
from pipeline.paths import DATA, RESULTS

OUT = RESULTS
WORKERS = int(os.environ.get("CC_WORKERS", "8"))

DATASETS = {
    "nasa_milling": ("data.nasa_milling", ["nasa/mill.mat"]),
    "cwru": ("data.cwru", ["cwru"]),
    "seu_gearbox": ("data.seu_gearbox", ["seu"]),
    "femto": ("data.femto", ["femto/FEMTOBearingDataSet.zip", "femto/extracted"]),
    "denkena": ("data.denkena", ["denkena/subsample"]),
    "paderborn": ("data.paderborn", ["paderborn/extracted"]),
    "bosch": ("data.bosch", ["bosch/data"]),
    "turning": ("data.turning", ["turning/cutting_tests_processed.zip"]),
    "paderborn_artificial": ("data.paderborn", ["paderborn_artificial/extracted"]),
    "hust": ("data.hust", ["hust/raw data"]),
    "xjtu": ("data.xjtu", ["xjtu/cache"]),
}
SETS7 = ("R1", "basic", "catch22", "tsfel", "tsfresh", "minirocket", "seglearn")
Z_SETS = ("basic", "catch22", "tsfel", "seglearn", "minirocket")
_LOADED = {}

if int(os.environ.get("CC_MR_JOBS", "1")) > 1:
    import sktime.transformations.panel.rocket as _rocket

    _transform = _rocket.MiniRocketMultivariate._transform

    def _transform_threads(self, X, y=None):
        self.n_jobs = int(os.environ["CC_MR_JOBS"])
        return _transform(self, X, y)

    _rocket.MiniRocketMultivariate._transform = _transform_threads


def load(name):
    module, args = DATASETS[name]
    mod = importlib.import_module(module)
    box = {}

    def capture(_title, signals, fs, r0, y, groups, _out):
        box.update(signals=signals, fs=fs, r0=np.asarray(r0, float), y=np.asarray(y), groups=np.asarray(groups))

    mod.run = capture
    mod.main(*[str(DATA / a) for a in args], str(OUT / name))
    return box


def _seglearn(x):
    from seglearn.feature_functions import base_features
    funcs = base_features()
    out = []
    for c in range(x.shape[1]):
        seg = x[:, c].reshape(1, -1)
        out += [float(np.ravel(f(seg))[0]) for f in funcs.values()]
    return out


def _z(x):
    x = np.asarray(x, float)
    sd = x.std(0)
    sd[sd == 0] = 1.0
    return (x - x.mean(0)) / sd


def _materialise(s):
    return np.asarray(s[0](s[1]) if isinstance(s, tuple) else s, float)


def zload(s):
    return _z(_materialise(s))


def _row(args):
    name, s, fs, z = args
    warnings.filterwarnings("ignore")
    x = _materialise(s)
    if z:
        x = _z(x)
    if name == "seglearn":
        return _seglearn(x)
    return C._row((name, x, fs))


def extract(set_name, z, signals, fs, cache):
    path = Path(cache) / f"{set_name}{'_z' if z else ''}.npy"
    if path.exists():
        return np.load(path)
    parts = path.with_suffix(".parts")
    parts.mkdir(parents=True, exist_ok=True)
    blocks = []
    with ProcessPoolExecutor(WORKERS) as pool:
        for a in range(0, len(signals), 32):
            part = parts / f"{a:06d}.npy"
            if part.exists():
                blocks.append(np.load(part))
                continue
            B = np.array(list(pool.map(_row, [(set_name, s, fs, z) for s in signals[a:a + 32]], chunksize=2)),
                         float)
            np.save(part, B)
            blocks.append(B)
            print(path.name, "rows", a + len(B), "of", len(signals), flush=True)
    X = np.vstack(blocks)
    X[~np.isfinite(X)] = np.nan
    np.save(path, X)
    return X


def features(name, set_name, z=False, data=None):
    cache = OUT / name / "features"
    cache.mkdir(parents=True, exist_ok=True)
    path = cache / f"{set_name}{'_z' if z else ''}.npy"
    if path.exists():
        X = np.load(path)
    else:
        if data is None:
            if name not in _LOADED:
                _LOADED[name] = load(name)
            data = _LOADED[name]
        sig, fs = data["signals"], data["fs"]
        if set_name == "minirocket":
            sub = cache / ("mr_z" if z else "mr_raw")
            sub.mkdir(exist_ok=True)
            X = C._minirocket([(zload, s) for s in sig] if z else sig, sub)
            np.save(path, X)
        elif set_name in SETS7 and set_name != "seglearn" and not z:
            X = C.extract(set_name, sig, fs, cache)
        else:
            X = extract(set_name, z, sig, fs, cache)
    X = np.array(X, float)
    X[~np.isfinite(X)] = np.nan
    X[np.abs(X) > 1e30] = np.nan
    return X


def meta(name):
    path = OUT / name / "meta.npz"
    if not path.exists():
        d = load(name)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, y=d["y"], groups=d["groups"], r0=d["r0"])
    z = np.load(path)
    return z["y"], z["groups"]
