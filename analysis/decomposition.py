import json
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy.stats import chi2
from statsmodels.stats.anova import anova_lm
from pipeline.paths import RESULTS

CLASSES = {"nasa_milling": 2, "denkena": 2, "femto": 2, "paderborn": 3, "cwru": 3, "seu_gearbox": 5}
from pipeline.results import SETS, result


def table():
    rows = []
    for ds, k in CLASSES.items():
        r = result(ds)
        for kind in ("logreg", "rf"):
            for s in SETS:
                for design, v in (("random", r[kind]["random_ba"][s][0]), ("heldout", r[kind]["grouped"][s][0])):
                    rows.append({"dataset": ds, "kind": kind, "block": f"{ds}:{kind}", "set": s, "design": design,
                                 "ba": v, "score": (v - 1 / k) / (1 - 1 / k)})
    return pd.DataFrame(rows)


def main():
    d = table()
    ols = smf.ols("score ~ C(block) + C(design) + C(set) + C(design):C(set) + C(block):C(design)", d).fit()
    a = anova_lm(ols, typ=2)
    total = a["sum_sq"].sum()
    eta = {k.replace("C(", "").replace(")", ""): float(v / total) for k, v in a["sum_sq"].items()}
    out = {"n": int(len(d)), "eta_squared": eta}
    for design in ("random", "heldout"):
        sub = d[d.design == design]
        full = smf.mixedlm("score ~ C(set)", sub, groups=sub["block"]).fit(reml=False)
        null = smf.mixedlm("score ~ 1", sub, groups=sub["block"]).fit(reml=False)
        lr = 2 * (full.llf - null.llf)
        spread = sub.groupby("set")["score"].mean()
        out[f"package_effect_{design}"] = {"lr": float(lr), "df": len(SETS) - 1, "p": float(chi2.sf(lr, len(SETS) - 1)),
                                           "mean_score_by_set": spread.round(4).to_dict(),
                                           "range_of_set_means": float(spread.max() - spread.min())}
    m = smf.mixedlm("score ~ C(design, Treatment('random')) + C(set)", d, groups=d["block"]).fit(reml=False)
    key = [k for k in m.params.index if "design" in k][0]
    out["design_effect"] = {"estimate": float(m.params[key]), "ci": [float(v) for v in m.conf_int().loc[key]],
                            "p": float(m.pvalues[key])}
    path = RESULTS
    path.mkdir(exist_ok=True)
    (path / "variance_decomposition.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
