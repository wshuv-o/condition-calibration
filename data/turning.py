import io
import re
import sys
import zipfile
from pathlib import Path

import numpy as np
import scipy.io

from pipeline.benchmark import run

FS = 10000


def main(archive, out):
    signals, r0, y = [], [], []
    with zipfile.ZipFile(archive) as z:
        for member in sorted(n for n in z.namelist() if n.lower().endswith(".mat")):
            data = scipy.io.loadmat(io.BytesIO(z.read(member)))
            if "tsDS" not in data:
                continue
            folder, name = member.split("/")[-2:]
            stickout = float(re.match(r"([\dp.]+)", folder).group(1).rstrip("p.").replace("p", "."))
            speed, depth = re.findall(r"\d+", name)[:2]
            s = data["tsDS"][:, 1].astype(np.float32)
            for start in range(0, len(s) - FS + 1, FS):
                signals.append(s[start:start + FS].reshape(-1, 1))
                r0.append((stickout, float(speed), float(depth)))
                y.append(int(name[0].lower() != "s"))
    r0 = np.array(r0, float)
    groups = np.unique(r0, axis=0, return_inverse=True)[1].ravel()
    print("windows", len(y), "chatter", int(np.sum(y)), "settings", groups.max() + 1, flush=True)
    run("Turning chatter", signals, FS, r0, np.array(y), groups, out)


if __name__ == "__main__":
    main(*sys.argv[1:3])
