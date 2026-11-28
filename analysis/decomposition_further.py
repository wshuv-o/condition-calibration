import json
from pathlib import Path

import pandas as pd
import statsmodels.formula.api as smf
from scipy.stats import chi2
from statsmodels.stats.anova import anova_lm

import pipeline.common as A
from pipeline.paths import RESULTS

CLASSES = {"turning": 2, "bosch": 2, "paderborn_artificial": 3}


def main():
    rows = []
    for ds, k in CLASSES.items():
        r = json.load(open(A.OUT / ds / "explore.json", encoding="utf-8"))
        for kind in ("logreg", "rf"):
            for s, v in r[kind].items():
                if s == "R0":
                    continue
                for design, ba in (("random", v["random"]), ("heldout", v["grouped"])):
                    rows.append({"block": f"{ds}:{kind}", "set": s, "design": design, "ba": ba,
                                 "score": (ba - 1 / k) / (1 - 1 / k)})
    d = pd.DataFrame(rows)
    ols = smf.ols("score ~ C(block) + C(design) + C(set) + C(design):C(set) + C(block):C(design)", d).fit()
    a = anova_lm(ols, typ=2)
    eta = {k.replace("C(", "").replace(")", ""): float(v / a["sum_sq"].sum()) for k, v in a["sum_sq"].items()}
    out = {"datasets": list(CLASSES), "n": int(len(d)), "eta_squared": eta}
    for design in ("random", "heldout"):
        sub = d[d.design == design]
        full = smf.mixedlm("score ~ C(set)", sub, groups=sub["block"]).fit(reml=False)
        null = smf.mixedlm("score ~ 1", sub, groups=sub["block"]).fit(reml=False)
        lr = 2 * (full.llf - null.llf)
        df = sub["set"].nunique() - 1
        out[f"package_effect_{design}"] = {"lr": float(lr), "df": int(df), "p": float(chi2.sf(lr, df)),
                                           "range_of_set_means": float(sub.groupby("set")["score"].mean().agg(
                                               lambda x: x.max() - x.min()))}
    (RESULTS / "decomposition_new_datasets.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
