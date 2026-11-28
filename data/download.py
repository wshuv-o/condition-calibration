import hashlib
import json
import sys
import time
import urllib.request
from pathlib import Path

PCOE = "https://phm-datasets.s3.amazonaws.com/NASA/"
CWRU = [f for first in (105, 118, 130, 169, 185, 197, 209, 222, 234) for f in range(first, first + 4)]
SEU = "https://raw.githubusercontent.com/cathysiyu/Mechanical-datasets/master/gearbox/gearset/"
SEU_FILES = [f"{c}_{k}.csv" for c in ("Chipped", "Health", "Miss", "Root", "Surface") for k in ("20_0", "30_2")]
PADERBORN = ["K001", "K002", "K003", "K004", "K005", "K006", "KA04", "KA15", "KA16", "KA22", "KA30",
             "KI04", "KI14", "KI16", "KI17", "KI18", "KI21"]


def get(url, target, md5=None, attempts=6):
    target = Path(target)
    if target.exists() and target.stat().st_size > 0 and (md5 is None or _md5(target) == md5):
        return "kept"
    target.parent.mkdir(parents=True, exist_ok=True)
    for k in range(attempts):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "curl/8.4.0"})
            tmp = target.with_suffix(target.suffix + ".part")
            with urllib.request.urlopen(req, timeout=300) as r, open(tmp, "wb") as f:
                while chunk := r.read(1 << 20):
                    f.write(chunk)
            if md5 and _md5(tmp) != md5:
                raise OSError("md5 mismatch")
            tmp.replace(target)
            return "downloaded"
        except OSError as exc:
            print("retry", target.name, repr(exc), flush=True)
            time.sleep(5 * 2 ** k)
    raise SystemExit(f"failed: {url}")


def _md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 22):
            h.update(chunk)
    return h.hexdigest()


def main(root):
    root = Path(root)
    print("nasa", get(PCOE + "3.+Milling.zip", root / "nasa" / "milling.zip"), flush=True)
    for fid in CWRU:
        get(f"https://engineering.case.edu/sites/default/files/{fid}.mat", root / "cwru" / f"{fid}.mat")
    print("cwru", len(CWRU), "files", flush=True)
    for name in SEU_FILES:
        get(SEU + name, root / "seu" / name)
    print("seu", len(SEU_FILES), "files", flush=True)
    rec = json.load(urllib.request.urlopen("https://zenodo.org/api/records/15845309", timeout=60))
    files = {f["key"]: f for f in rec["files"]}
    for b in PADERBORN:
        f = files[f"{b}.rar"]
        print("paderborn", b, get(f"https://zenodo.org/api/records/15845309/files/{b}.rar/content", root / "paderborn" / f"{b}.rar",
                                  f["checksum"].split(":", 1)[1]), flush=True)
    print("femto", get(PCOE + "10.+FEMTO+Bearing.zip", root / "femto" / "femto_pcoe.zip"), flush=True)
    print("all done", flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
