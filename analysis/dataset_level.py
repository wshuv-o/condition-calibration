import json
from pathlib import Path

import numpy as np
from scipy import stats

import pipeline.common as A
from pipeline.paths import RESULTS

ORDER = ("seu_gearbox", "paderborn", "nasa_milling", "denkena", "cwru", "femto", "paderborn_artificial", "hust", "xjtu")
DEVELOPMENT = ORDER[:7]


def gains(ds):
    if ds == "hust":
        cells = json.loads((A.OUT / "hust" / "a15.json").read_text(encoding="utf-8"))["cells"]
        return np.array([c["cc_all"] - c["raw"] for c in cells])
    cells = json.loads((A.OUT / ds / "condcal.json").read_text(encoding="utf-8"))["cells"]
    return np.array([c["cc"] - c["raw"] for c in cells])


def test(names, med):
    m = np.array([med[n] for n in names])
    w = stats.wilcoxon(m, alternative="two-sided", method="exact")
    s = stats.binomtest(int((m > 0).sum()), len(m), 0.5, alternative="two-sided")
    return {"datasets": list(names), "positive": int((m > 0).sum()), "n": len(m),
            "wilcoxon_W": float(w.statistic), "wilcoxon_p": float(w.pvalue), "sign_test_p": float(s.pvalue)}


def main():
    med = {ds: float(np.median(gains(ds))) for ds in ORDER}
    res = {"median_gain_per_dataset": med, "all_nine": test(ORDER, med), "development_seven": test(DEVELOPMENT, med)}
    out = RESULTS / "dataset_level_test.json"
    out.write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
