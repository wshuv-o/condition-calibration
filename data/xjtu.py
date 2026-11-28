import io
import sys
import zipfile
from pathlib import Path

import numpy as np

from pipeline.benchmark import run

FS, STEP = 25600, 5
COND = {1: (35.0, 12.0), 2: (37.5, 11.0), 3: (40.0, 10.0)}


def cache(archive, folder):
    import scipy.io
    out = Path(folder)
    out.mkdir(parents=True, exist_ok=True)
    z = zipfile.ZipFile(archive)
    for k in range(1, 16):
        if (out / f"bearing{k}.npz").exists():
            continue
        m = scipy.io.loadmat(io.BytesIO(z.read(f"mpn45f4gxc-1/originaldata/bearing{k}.mat")), variable_names=["rawnet"])
        raw = m["rawnet"]
        idx = np.arange(0, raw.shape[2], STEP)
        np.savez(out / f"bearing{k}.npz", x=raw[:, :, idx].transpose(2, 0, 1).astype(np.float32), idx=idx,
                 total=raw.shape[2])
        print("bearing", k, "snapshots", raw.shape[2], "kept", len(idx), flush=True)


def main(folder, out):
    signals, r0, y, groups = [], [], [], []
    for k in range(1, 16):
        d = np.load(Path(folder) / f"bearing{k}.npz")
        cond = (k - 1) // 5 + 1
        for x, i in zip(d["x"], d["idx"]):
            pos = i / int(d["total"])
            if 0.5 <= pos < 0.9:
                continue
            signals.append(x)
            r0.append([*COND[cond], i])
            y.append(int(pos >= 0.9))
            groups.append(k)
    print("rows", len(y), "late-life", int(np.sum(y)), "bearings", len(set(groups)), flush=True)
    run("XJTU-SY", signals, FS, np.array(r0, float), np.array(y), np.array(groups), out)


if __name__ == "__main__":
    if sys.argv[1] == "cache":
        cache(sys.argv[2], sys.argv[3])
    else:
        main(*sys.argv[1:3])
