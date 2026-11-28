import json
import sys
from pathlib import Path

import pipeline.common as A
from pipeline.paths import RESULTS, TABLES

NAMES = {"nasa_milling": "NASA milling", "denkena": "Denkena milling", "femto": "FEMTO", "paderborn": "Paderborn",
         "cwru": "CWRU", "seu_gearbox": "SEU gearbox", "turning": "Turning", "bosch": "Bosch CNC", "paderborn_artificial": "Paderborn artificial"}
SETS = {"R1": "mean+SD", "basic": "basic", "catch22": "catch22", "tsfel": "TSFEL", "tsfresh": "tsfresh",
        "minirocket": "MiniRocket", "seglearn": "seglearn"}
KIND = {"logreg": "LR", "rf": "RF"}


def repro(out):
    rows = []
    for ds in ("nasa_milling", "denkena", "femto", "paderborn", "cwru", "seu_gearbox"):
        f = A.OUT / ds / "reproduce.json"
        if not f.exists():
            continue
        checks = [c for c in json.load(open(f, encoding="utf-8"))["checks"] if "kind" in c]
        worst = max(abs(c["recomputed"] - c["published"]) for c in checks)
        exact = sum(abs(c["recomputed"] - c["published"]) < 5e-5 for c in checks)
        rows.append(f"{NAMES[ds]} & {len(checks)} & {exact} & {worst:.4f} \\\\")
    body = "\n".join(rows)
    (out / "table_repro.tex").write_text(
        "\\begin{tabular}{lrrr}\n\\toprule\nDataset & checks & identical to 4 decimals & largest $|\\Delta\\mathrm{BA}|$\\\\\n"
        f"\\midrule\n{body}\n\\bottomrule\n\\end{{tabular}}\n", encoding="utf-8")


def _sci(p):
    m, e = f"{p:.0e}".split("e")
    return f"${m}\\times10^{{{int(e)}}}$"


def _signed(v):
    s = f"{v:+.3f}"
    return "0.000" if s in ("+0.000", "-0.000") else s


def _pfmt(p):
    if p >= 0.001:
        return f"{p:.2g}"
    m, e = f"{p:.1e}".split("e")
    return f"${m}\\times10^{{{int(e)}}}$"


def _bold_max(vals, fmt="{:.3f}"):
    m = max(vals)
    return [f"\\textbf{{{fmt.format(v)}}}" if v == m else fmt.format(v) for v in vals]


def cnn(out):
    import numpy as np
    rows = []
    for ds, cal, key in (("seu_gearbox", "condcal.json", "cc"), ("hust", "a15.json", "cc_all"),
                         ("paderborn", "condcal.json", "cc")):
        f = A.OUT / ds / "cnn.json"
        if not f.exists():
            continue
        c = json.load(open(f, encoding="utf-8"))
        cells = json.load(open(A.OUT / ds / cal, encoding="utf-8"))
        cells = cells["cells"] if isinstance(cells, dict) else cells
        ada = json.load(open(A.OUT / ds / "cnn_adabn.json", encoding="utf-8"))["adabn"]
        y, g = A.meta(ds)
        best_raw = max(cells, key=lambda x: x["raw"])
        best_cc = max(cells, key=lambda x: x[key])
        name = {"hust": "HUST"}.get(ds, NAMES.get(ds, ds))
        vals = _bold_max([c["raw"], c["calibrated"], ada, best_raw["raw"], best_cc[key]])
        rows.append(f"{name} & {len(np.unique(y))} & {len(np.unique(g))} & {c['windows']:,}".replace(",", "{,}")
                    + " & " + " & ".join(vals) + f" & {SETS[best_cc['set']]}, {KIND[best_cc['kind']]} \\\\")
    (out / "table_cnn.tex").write_text(
        "\\begin{tabular}{lrrrrrrrrl}\n\\toprule\n & & & & \\multicolumn{3}{c}{CNN} & \\multicolumn{3}{c}{Best feature set}\\\\\n"
        "\\cmidrule(lr){5-7}\\cmidrule(lr){8-10}\nDataset & $k$ & Units & Windows & raw & calibrated & AdaBN & raw & "
        "calibrated & (set, classifier)\\\\\n\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n",
        encoding="utf-8")


def da(out):
    import numpy as np
    f = RESULTS / "da_summary.json"
    if not f.exists():
        return
    r = json.load(open(f, encoding="utf-8"))
    order = ("seu_gearbox", "paderborn", "nasa_milling", "hust", "denkena", "femto", "cwru", "paderborn_artificial")
    methods = ("raw", "cc", "coral", "tca")
    rows = []
    for ds in order:
        cs = [c for c in r["cell_list"] if c["dataset"] == ds]
        med = _bold_max([float(np.median([c[m] for c in cs])) for m in methods])
        best = _bold_max([float(max(c[m] for c in cs)) for m in methods])
        k1 = sum(c["cc"] >= c["coral"] for c in cs)
        k2 = sum(c["cc"] >= c["tca"] for c in cs)
        name = {"hust": "HUST", "paderborn_artificial": "Paderborn artificial"}.get(ds, NAMES.get(ds, ds))
        rows.append(f"{name} & {len(cs)} & " + " & ".join(med) + " & " + " & ".join(best) + f" & {k1} & {k2} \\\\")
    cs = r["cell_list"]
    med = [f"{np.median([c[m] for c in cs]):.3f}" for m in methods]
    rows.append("\\midrule\nAll & " + f"{len(cs)} & " + " & ".join(med) + " & & & & & "
                + f"{r['coral']['cc_at_least_as_good']} & {r['tca']['cc_at_least_as_good']} \\\\")
    rows.append("\\multicolumn{6}{l}{Median of CC minus method, over all combinations} & & & & & "
                f"{r['coral']['median_cc_minus']:+.3f} & {r['tca']['median_cc_minus']:+.3f} \\\\")
    rows.append("\\multicolumn{6}{l}{Wilcoxon signed-rank $p$, CC against method} & & & & & "
                f"{_sci(r['coral']['wilcoxon_p'])} & {_sci(r['tca']['wilcoxon_p'])} \\\\")
    (out / "table_da.tex").write_text(
        "\\begin{tabular}{lrrrrrrrrrrr}\n\\toprule\n & & \\multicolumn{4}{c}{Median over combinations} & "
        "\\multicolumn{4}{c}{Best combination} & \\multicolumn{2}{c}{CC $\\ge$ method}\\\\\n"
        "\\cmidrule(lr){3-6}\\cmidrule(lr){7-10}\\cmidrule(lr){11-12}\n"
        "Dataset & Combinations & none & CC & CORAL & TCA & none & CC & CORAL & TCA & CORAL & TCA\\\\\n\\midrule\n"
        + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n", encoding="utf-8")


CONF = ("nasa_milling", "denkena", "femto", "paderborn", "cwru", "seu_gearbox")
SHORT = {"nasa_milling": "NASA", "denkena": "Denkena", "femto": "FEMTO", "paderborn": "Paderborn", "cwru": "CWRU",
         "seu_gearbox": "SEU", "paderborn_artificial": "Pad.\\ artif.", "hust": "HUST", "xjtu": "XJTU-SY",
         "turning": "Turning", "bosch": "Bosch"}
VERSION = {"R1": "--", "basic": "--", "catch22": "pycatch22 1.0.2", "tsfel": "TSFEL 0.1.9 (stat., temp.)",
           "tsfresh": "tsfresh 0.20.3 (Efficient)", "seglearn": "seglearn 1.2.5", "minirocket": "sktime 0.36.0"}


def _load(path):
    return json.load(open(path, encoding="utf-8"))


def _final(ds):
    from pipeline.results import result
    return result(ds)


def sets_table(out):
    order = CONF + ("paderborn_artificial", "hust", "xjtu")
    sets = ("R1", "basic", "catch22", "tsfel", "tsfresh", "seglearn", "minirocket")
    counts = _load(RESULTS / "feature_counts.json")
    rows = []
    for ds in order:
        n = []
        for s in sets:
            c = counts[ds].get(s)
            n.append(f"{c:,}".replace(",", "{,}") if c else "--")
        rows.append({"paderborn_artificial": "Paderborn artificial", "hust": "HUST", "xjtu": "XJTU-SY"}.get(ds, NAMES.get(ds))
                    + " & " + " & ".join(n) + " \\\\")
    (out / "table_sets.tex").write_text(
        "\\begin{tabular}{l" + "r" * len(sets) + "}\n\\toprule\nDataset & "
        + " & ".join(SETS[s] for s in sets) + "\\\\\n\\midrule\n" + "\n".join(rows)
        + "\n\\bottomrule\n\\end{tabular}\n", encoding="utf-8")


def full_table(out):
    sets = ("R0", "R1", "basic", "catch22", "tsfel", "tsfresh", "seglearn", "minirocket")
    label = dict(SETS, R0="R0 (metadata)")
    rows = []
    for ds in CONF:
        r = _final(ds)
        rank = {}
        for k in ("logreg", "rf"):
            order = sorted(sets, key=lambda s: -r[k]["grouped"][s][0])
            rank[k] = {s: order.index(s) + 1 for s in sets}
        best = {k: max(r[k]["grouped"][s][0] for s in sets) for k in ("logreg", "rf")}
        for i, s in enumerate(sets):
            cells = []
            for k in ("logreg", "rf"):
                rnd, (g, auc) = r[k]["random_ba"][s][0], r[k]["grouped"][s][:2]
                cells += [f"{rnd:.3f}", f"\\textbf{{{g:.3f}}}" if g == best[k] else f"{g:.3f}", f"{auc:.3f}",
                          _signed(rnd - g), str(rank[k][s])]
            rows.append(f"{NAMES[ds] if i == 0 else ''} & {label[s]} & " + " & ".join(cells) + " \\\\")
        rows.append("\\addlinespace")
    head = "Random & Held-out & AUC & Drop & Rank"
    (out / "table_full.tex").write_text(
        "\\begin{tabular}{llrrrrrrrrrr}\n\\toprule\n & & \\multicolumn{5}{c}{Logistic regression} & "
        "\\multicolumn{5}{c}{Random forest}\\\\\n\\cmidrule(lr){3-7}\\cmidrule(lr){8-12}\n"
        f"Dataset & Input & {head} & {head}\\\\\n\\midrule\n" + "\n".join(rows[:-1])
        + "\n\\bottomrule\n\\end{tabular}\n", encoding="utf-8")


def decomposition_table(out):
    a = _load(RESULTS / "variance_decomposition.json")
    b = _load(RESULTS / "decomposition_new_datasets.json")
    h = _load(RESULTS / "hust_a15.json")
    terms = (("design", "Design (random vs.\\ held-out)"), ("set", "Feature set"), ("design:set", "Design $\\times$ set"),
             ("block", "Dataset $\\times$ classifier"), ("block:design", "Dataset $\\times$ classifier $\\times$ design"),
             ("Residual", "Residual"))
    rows = [f"{lab} & {a['eta_squared'][t]:.3f} & {b['eta_squared'][t]:.3f} & {h['eta_squared'][t]:.3f} \\\\"
            for t, lab in terms]
    rows.append("\\midrule")
    for d, lab in (("random", "random split"), ("heldout", "held-out units")):
        pa, pb = a[f"package_effect_{d}"], b[f"package_effect_{d}"]
        rows.append(f"Package effect, {lab}: $\\chi^2$ (df) & {pa['lr']:.1f} ({pa['df']}) & {pb['lr']:.1f} ({pb['df']}) & -- \\\\")
        rows.append(f"\\quad $p$ & {_pfmt(pa['p'])} & {_pfmt(pb['p'])} & -- \\\\")
        rows.append(f"\\quad range of set means & {pa['range_of_set_means']:.2f} & {pb['range_of_set_means']:.2f} & -- \\\\")
    n = f"{a['n']} & {b['n']} & {2 * len(h['cells'])}"
    rows.append(f"\\midrule\nScores & {n} \\\\")
    (out / "table_decomp.tex").write_text(
        "\\begin{tabular}{lrrr}\n\\toprule\n & Main datasets & Further datasets & HUST\\\\\n"
        " & (six) & (Turning, Bosch, & \\\\\n & & Pad.\\ artificial) & \\\\\n\\midrule\n\\multicolumn{4}{l}{\\emph{Share of variance} ($\\eta^2$)}\\\\\n"
        + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n", encoding="utf-8")


def condcal_table(out):
    import numpy as np
    order = ("seu_gearbox", "paderborn", "nasa_milling", "denkena", "cwru", "femto", "paderborn_artificial", "hust", "xjtu")
    rows = []
    for ds in order:
        if ds == "hust":
            cells = [{"set": c["set"], "kind": c["kind"], "raw": c["raw"], "cc": c["cc_all"]}
                     for c in _load(A.OUT / "hust" / "a15.json")["cells"]]
            units = conds = 10
        else:
            d = _load(A.OUT / ds / "condcal.json")
            cells, units, conds = d["cells"], d["units"], d["conditions"]
        g = np.array([c["cc"] - c["raw"] for c in cells])
        fi = A.OUT / ds / "condcal_inductive.json"
        ind = _signed(np.median([c['gain_inductive'] for c in _load(fi)['cells']])) if fi.exists() else "--"
        if ds == "hust":
            rows.append("\\midrule\n\\multicolumn{11}{l}{\\emph{Not used to develop the method}}\\\\")
        b = max(cells, key=lambda c: c["cc"])
        name = {"paderborn_artificial": "Paderborn artificial"}.get(ds, SHORT[ds])
        rows.append(f"{name} & {units} & {conds} & {(g > 0).sum()}/{len(g)} & "
                    f"{np.median([c['raw'] for c in cells]):.3f} & {np.median([c['cc'] for c in cells]):.3f} & "
                    f"{_signed(np.median(g))} & {max(c['raw'] for c in cells):.3f} & {b['cc']:.3f} & "
                    f"{SETS[b['set']]} ({KIND[b['kind']]}) & {ind} \\\\")
    (out / "table_condcal.tex").write_text(
        "\\begin{tabular}{lrrrrrrrrlr}\n\\toprule\n"
        " & \\multicolumn{2}{c}{Held-out design} & & \\multicolumn{3}{c}{Median over combinations} & "
        "\\multicolumn{3}{c}{Best combination} & Training\\\\\n"
        "\\cmidrule(lr){2-3}\\cmidrule(lr){5-7}\\cmidrule(lr){8-10}\n"
        "Dataset & Units & Conditions & Improved & Raw & Calibrated & Gain & Raw & Calibrated & Set (classifier) & "
        "statistics only\\\\\n\\midrule\n\\multicolumn{11}{l}{\\emph{Used to develop the method}}\\\\\n"
        + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n", encoding="utf-8")


def metadata_table(out):
    sets = ("R1", "basic", "catch22", "tsfel", "tsfresh", "seglearn", "minirocket")
    rows = []
    for ds in CONF:
        r = _final(ds)
        for k in ("logreg", "rf"):
            g = r[k]["grouped"]
            b = max(sets, key=lambda s: g[s][0])
            r0, r0auc = g["R0"][:2]
            rank = 1 + sum(g[s][0] > r0 for s in sets)
            cell = f"\\textbf{{{r0:.3f}}}" if r0 >= g[b][0] else f"{r0:.3f}"
            rows.append(f"{NAMES[ds] if k == 'logreg' else ''} & {KIND[k]} & {r[k]['random_ba']['R0'][0]:.3f} & {cell} & "
                        f"{r0auc:.3f} & {rank} & {SETS[b]} & {r[k]['random_ba'][b][0]:.3f} & {g[b][0]:.3f} & "
                        f"{g[b][1]:.3f} & {r0 - g[b][0]:+.3f} \\\\")
    (out / "table_metadata.tex").write_text(
        "\\begin{tabular}{llrrrrlrrrr}\n\\toprule\n & & \\multicolumn{4}{c}{R0 (metadata only)} & "
        "\\multicolumn{4}{c}{Best feature set on held-out units} & \\\\\n\\cmidrule(lr){3-6}\\cmidrule(lr){7-10}\n"
        "Dataset & Clf. & random & held-out & AUC & rank & set & random & held-out & AUC & R0 $-$ set\\\\\n\\midrule\n"
        + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n", encoding="utf-8")


if __name__ == "__main__":
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else TABLES
    out.mkdir(parents=True, exist_ok=True)
    repro(out)
    cnn(out)
    da(out)
    sets_table(out)
    full_table(out)
    decomposition_table(out)
    condcal_table(out)
    metadata_table(out)
    print("tables in", out)
