import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle
from scipy.stats import friedmanchisquare, rankdata

import figstyle as S
from pipeline.paths import FIGURES, RESULTS
from pipeline.results import SETS, result

CONF = ("nasa_milling", "denkena", "femto", "paderborn", "cwru", "seu_gearbox")
LABEL = {"R1": "mean+SD", "basic": "basic", "catch22": "catch22", "tsfel": "TSFEL", "tsfresh": "tsfresh",
         "minirocket": "MiniRocket", "seglearn": "seglearn"}
Q05 = {2: 1.960, 3: 2.343, 4: 2.569, 5: 2.728, 6: 2.850, 7: 2.949, 8: 3.031}
LIGHT = "#d9d9d9"

S.update({"font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7.5})


def units(ax, x0, y0, test, title, n_units=4, n_win=8, w=0.16, h=0.14, gap=0.035):
    for u in range(n_units):
        y = y0 - u * (h + gap)
        ax.text(x0 - 0.06, y + h / 2, f"unit {u + 1}", ha="right", va="center", fontsize=7)
        for k in range(n_win):
            ax.add_patch(Rectangle((x0 + k * (w + 0.02), y), w, h, lw=0.6, ec=S.INK,
                                   fc=S.RED if (u, k) in test else LIGHT))
    ax.text(x0 + n_win * (w + 0.02) / 2, y0 + h + 0.08, title, ha="center", va="bottom", fontsize=8)


def fig_protocol(out):
    fig = plt.figure(figsize=(6.0, 1.45))
    rng = np.random.default_rng(3)
    cells = [(u, k) for u in range(4) for k in range(8)]
    rnd = {cells[i] for i in rng.choice(len(cells), 7, replace=False)}
    for i, (test, title) in enumerate(((rnd, "(a) random split"), ({(2, k) for k in range(8)}, "(b) held-out unit"))):
        ax = fig.add_axes([0.02 + 0.40 * i, 0.0, 0.38, 1.0])
        ax.set_xlim(0, 2.2); ax.set_ylim(0.0, 0.95); ax.axis("off")
        units(ax, 0.62, 0.58, test, title)
    ax = fig.add_axes([0.82, 0.0, 0.18, 1.0]); ax.set_xlim(0, 1); ax.set_ylim(0, 0.95); ax.axis("off")
    for y, fc, lab in ((0.52, S.RED, "test window"), (0.32, LIGHT, "training window")):
        ax.add_patch(Rectangle((0.02, y), 0.14, 0.12, lw=0.6, ec=S.INK, fc=fc))
        ax.text(0.22, y + 0.06, lab, va="center", fontsize=7)
    fig.savefig(Path(out) / "fig_protocol.pdf")


def _scores(design):
    rows = []
    for ds in CONF:
        r = result(ds)
        for kind in ("logreg", "rf"):
            src = r[kind]["random_ba"] if design == "random" else r[kind]["grouped"]
            rows.append([src[s][0] for s in SETS])
    return np.array(rows)


def _cliques(avg, cd):
    order = np.argsort(avg)
    r = avg[order]
    cl = []
    for i in range(len(r)):
        j = i
        while j + 1 < len(r) and r[j + 1] - r[i] < cd:
            j += 1
        if j > i and not any(a <= i and j <= b for a, b in cl):
            cl.append((i, j))
    return [(r[a], r[b]) for a, b in cl]


def _cd_panel(ax, scores, title, colour):
    n, k = scores.shape
    ranks = np.array([rankdata(-row) for row in scores])
    avg = ranks.mean(0)
    p = friedmanchisquare(*scores.T).pvalue
    cd = Q05[k] * np.sqrt(k * (k + 1) / (6 * n))
    ax.axis("off")
    ax.set_xlim(-1.3, k + 2.3)
    ax.set_ylim(0.38, 1.45)
    ax.hlines(1.0, 1, k, color=S.INK, lw=0.8)
    for x in range(1, k + 1):
        ax.vlines(x, 1.0, 1.06, color=S.INK, lw=0.8)
        ax.text(x, 1.1, str(x), ha="center", va="bottom", fontsize=7)
    ax.hlines(1.32, 1, 1 + cd, color=S.INK, lw=1.0)
    ax.vlines([1, 1 + cd], 1.29, 1.35, color=S.INK, lw=1.0)
    ax.text(1 + cd / 2, 1.36, f"CD = {cd:.2f}", ha="center", va="bottom", fontsize=6.5)
    order = np.argsort(avg)
    half = (k + 1) // 2
    for i, s in enumerate(order):
        left = i < half
        y = 0.82 - 0.17 * (i if left else k - 1 - i)
        xt = 0.55 if left else k + 0.45
        ax.plot([avg[s], avg[s], xt], [1.0, y, y], color=S.INK, lw=0.7)
        ax.text(xt + (-0.03 if left else 0.03), y, f"{LABEL[SETS[s]]} ({avg[s]:.2f})", ha="right" if left else "left",
                va="center", fontsize=7)
    for j, (a, b) in enumerate(_cliques(avg, cd)):
        yy = 0.94 - 0.05 * j
        ax.hlines(yy, a - 0.03, b + 0.03, color=colour, lw=2.2)
    if p >= 1e-3:
        ptxt = f"$p={p:.2g}$"
    else:
        m, e = f"{p:.1e}".split("e")
        ptxt = f"$p={m}\\times10^{{{int(e)}}}$"
    ax.set_title(f"{title}  (Friedman {ptxt})", fontsize=8)
    return avg, cd, p


def fig_cd(out):
    fig, axes = plt.subplots(2, 1, figsize=(5.6, 2.9))
    res = {}
    for ax, design, title, col in ((axes[0], "random", "(a) Random split", S.YELLOW),
                                   (axes[1], "heldout", "(b) Held-out units", S.RED)):
        avg, cd, p = _cd_panel(ax, _scores(design), title, col)
        res[design] = {"avg_rank": dict(zip(SETS, map(float, avg))), "cd": float(cd), "friedman_p": float(p)}
    fig.subplots_adjust(left=0.02, right=0.98, top=0.93, bottom=0.02, hspace=0.35)
    S.save(fig, out / "fig_cd.pdf")
    (RESULTS / "cd_ranks.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    return res


def fig_gains(out):
    import pipeline.common as A
    order = [("seu_gearbox", "SEU"), ("paderborn", "Paderborn"), ("nasa_milling", "NASA"), ("denkena", "Denkena"),
             ("cwru", "CWRU"), ("femto", "FEMTO"), ("paderborn_artificial", "Pad. artif."), ("hust", "HUST"),
             ("xjtu", "XJTU-SY")]
    data = []
    for ds, _ in order:
        if ds == "hust":
            cells = json.load(open(A.OUT / "hust" / "a15.json", encoding="utf-8"))["cells"]
            data.append([c["cc_all"] - c["raw"] for c in cells])
        else:
            cells = json.load(open(A.OUT / ds / "condcal.json", encoding="utf-8"))["cells"]
            data.append([c["cc"] - c["raw"] for c in cells])
    fig, ax = plt.subplots(figsize=(7.2, 2.6))
    x = np.arange(len(order))
    vp = ax.violinplot(data, positions=x, widths=0.8, showextrema=False)
    for i, b in enumerate(vp["bodies"]):
        col = S.YELLOW if order[i][0] in ("hust", "xjtu") else S.RED
        b.set_facecolor(col)
        b.set_edgecolor(col)
        b.set_alpha(0.25)
    rng = np.random.default_rng(0)
    for i, d in enumerate(data):
        col = S.YELLOW if order[i][0] in ("hust", "xjtu") else S.RED
        ax.plot(i + rng.uniform(-0.12, 0.12, len(d)), d, "o", ms=3.2, mfc="white", mec=col, mew=1.0)
        ax.plot([i - 0.25, i + 0.25], [np.median(d)] * 2, color=S.INK, lw=1.2)
    ax.axhline(0, **S.CHANCE)
    ax.set_xticks(x)
    ax.set_xticklabels([n for _, n in order])
    ax.set_ylabel("Gain in held-out-unit BA")
    ax.set_xlim(-0.6, len(order) - 0.4)
    h = [plt.Line2D([], [], ls="", marker="o", mfc="white", mec=S.RED, label="datasets used to develop the method"),
         plt.Line2D([], [], ls="", marker="o", mfc="white", mec=S.YELLOW, label="datasets not used to develop it"),
         plt.Line2D([], [], color=S.INK, lw=1.2, label="median")]
    fig.legend(handles=h, loc="upper center", ncol=3, frameon=True, bbox_to_anchor=(0.5, 1.0))
    fig.subplots_adjust(left=0.09, right=0.99, top=0.84, bottom=0.12)
    S.save(fig, out / "fig_gains.pdf")


def fig_confusion(out):
    import pipeline.common as A
    import pipeline.benchmark as CF
    from pipeline.calibration import calibrate
    from analysis.calibration import conditions
    from sklearn.metrics import balanced_accuracy_score, confusion_matrix
    X = np.array(A.features("seu_gearbox", "tsfel"), float)
    y, g = A.meta("seu_gearbox")
    cond = conditions("seu_gearbox")
    classes = np.unique(y)
    names = ("Chipped", "Health", "Miss", "Root", "Surface")
    res = {}
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.2))
    for ax, Z, t, key in ((axes[0], X, "(a) Raw features", "raw"),
                          (axes[1], calibrate(X, cond), "(b) Condition-calibrated", "calibrated")):
        pred = classes[CF._grouped(Z, y, g, "rf", classes).argmax(1)]
        cm = confusion_matrix(y, pred, labels=classes, normalize="true")
        ba = balanced_accuracy_score(y, pred)
        res[key] = {"ba": float(ba), "matrix": cm.round(4).tolist()}
        ax._no_box = True
        ax.imshow(cm, cmap=S.CMAP, vmin=0, vmax=1)
        for i in range(len(classes)):
            for j in range(len(classes)):
                ax.text(j, i, f"{cm[i, j]:.2f}", ha="center", va="center", fontsize=7,
                        color=("white" if cm[i, j] < 0.5 else "black") if S.DEFAULT else ("white" if cm[i, j] > 0.6 else S.INK))
        ax.set_xticks(range(5)); ax.set_xticklabels(names, rotation=40, ha="right")
        ax.set_yticks(range(5)); ax.set_yticklabels(names)
        ax.set_xlabel("predicted"); ax.set_ylabel("true")
        ax.set_title(f"{t}, BA {ba:.2f}", fontsize=8)
    fig.subplots_adjust(left=0.1, right=0.99, top=0.92, bottom=0.22, wspace=0.3)
    fig.savefig(out / "fig_confusion.pdf")
    (RESULTS / "seu_confusion.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    return res


def fig_classshare(out):
    import pipeline.common as A
    from pipeline.calibration import calibrate
    from analysis.calibration import conditions

    def eta(Z, g):
        tot = ((Z - Z.mean(0)) ** 2).sum(0)
        return sum((g == k).sum() * (Z[g == k].mean(0) - Z.mean(0)) ** 2 for k in np.unique(g)) / tot

    res = {}
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.2))
    for ax, (ds, title, xl) in zip(axes, (("seu_gearbox", "(a) SEU gearbox", "gear-state share, raw features"),
                                          ("hust", "(b) HUST (not used to develop the method)",
                                           "health-state share, raw features"))):
        X = np.array(A.features(ds, "tsfel"), float)
        y, g = A.meta(ds)
        cond = g if ds == "hust" else conditions(ds)
        med = np.nanmedian(X, 0)
        X = np.where(np.isfinite(X), X, np.where(np.isfinite(med), med, 0.0))
        cal = calibrate(X, cond)
        keep = (X.std(0) > 0) & (cal.std(0) > 0)
        X, cal = X[:, keep], cal[:, keep]
        er, ec, rc = eta(X, y), eta(cal, y), eta(X, cond)
        res[ds] = {"features": int(X.shape[1]), "above_diagonal": int((ec > er).sum()),
                   "median_raw": float(np.median(er)), "median_calibrated": float(np.median(ec))}
        sc = ax.scatter(er, ec, c=rc, cmap=S.CMAP, vmin=0, vmax=1, s=14, edgecolors=S.INK, linewidths=0.3)
        ax.plot([0, 1], [0, 1], **S.CHANCE)
        ax.set_xlim(0, 1); ax.set_ylim(0, 1)
        ax.set_xlabel(xl + r" ($\eta^2$)")
        ax.set_ylabel("share after condition calibration")
        ax.set_title(title, fontsize=8)
    cb = fig.colorbar(sc, ax=list(axes), fraction=0.025, pad=0.02)
    cb.set_label(r"operating-condition share, raw ($\eta^2$)")
    fig.subplots_adjust(left=0.08, right=0.88, top=0.92, bottom=0.15, wspace=0.28)
    S.save(fig, out / "fig_classshare.pdf")
    (RESULTS / "class_share.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    return res


def fig_calibration(out):
    res = RESULTS
    order = [("seu_gearbox", "SEU gearbox"), ("paderborn", "Paderborn"), ("nasa_milling", "NASA"),
             ("denkena", "Denkena"), ("cwru", "CWRU"), ("femto", "FEMTO"),
             ("paderborn_artificial", "Paderborn artificial")]
    fig, (b, cax) = plt.subplots(1, 2, figsize=(7.2, 2.9), gridspec_kw={"width_ratios": [1.2, 1]})
    fs = json.load(open(res / "seu_gearbox" / "condcal_fewshot.json", encoding="utf-8"))
    ns = fs["ns"]
    gains = np.array([[c["n"][str(n)] - c["raw"] for n in ns] for c in fs["cells"]])
    full = np.median([c["all"] - c["raw"] for c in fs["cells"]])
    cax.plot(ns, np.median(gains, 0), "o-", ms=4.5, mfc="white", mec=S.RED, color=S.RED, lw=1.0,
             label="median gain, 14 combinations")
    cax.fill_between(ns, np.percentile(gains, 25, 0), np.percentile(gains, 75, 0), color=S.RED, alpha=0.12, lw=0)
    cax.axhline(full, color=S.INK, lw=0.7, ls=(0, (1, 1.5)), label="all windows")
    cax.set_xscale("log", base=2)
    cax.set_xticks(ns); cax.set_xticklabels([str(n) for n in ns])
    cax.set_xlabel("unlabelled windows")
    cax.set_ylabel("BA gain over raw (SEU)")
    cax.set_ylim(0, 0.6)
    cax.legend(loc="lower right", fontsize=6.5, frameon=True)
    for ax_, lab_ in ((b, "(a)"), (cax, "(b)")):
        ax_.set_title(lab_, loc="left", fontsize=8)
    hust = json.load(open(res / "hust" / "a15.json", encoding="utf-8"))["cells"]
    xj = json.load(open(res / "xjtu" / "condcal.json", encoding="utf-8"))["cells"]
    names, best_raw, best_cc = ["HUST (new)", "XJTU-SY (new)"], [max(x["raw"] for x in hust), max(x["raw"] for x in xj)], \
        [max(x["cc_all"] for x in hust), max(x["cc"] for x in xj)]
    for name, lab in order:
        c = json.load(open(res / name / "condcal.json", encoding="utf-8"))["cells"]
        names.append(lab); best_raw.append(max(x["raw"] for x in c)); best_cc.append(max(x["cc"] for x in c))
    y = np.arange(len(names))[::-1]
    for k in range(len(names)):
        b.plot([best_raw[k], best_cc[k]], [y[k], y[k]], color=S.GREY, lw=0.9, zorder=1)
    b.plot(best_raw, y, "s", ms=4.8, mfc="white", mec=S.YELLOW, label="best raw set", zorder=3)
    b.plot(best_cc, y, "o", ms=4.8, mfc="white", mec=S.RED, label="best calibrated set", zorder=3)
    b.set_yticks(y); b.set_yticklabels(names)
    b.set_xlim(0.45, 1.0)
    b.set_xlabel("best held-out-unit BA")
    b.legend(loc="lower right", fontsize=6.5, frameon=True)
    fig.subplots_adjust(left=0.17, right=0.99, top=0.92, bottom=0.17, wspace=0.35)
    S.save(fig, out / "fig_calibration.pdf")


if __name__ == "__main__":
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else FIGURES
    out.mkdir(parents=True, exist_ok=True)
    fig_protocol(out)
    fig_cd(out)
    fig_gains(out)
    fig_calibration(out)
    fig_confusion(out)
    fig_classshare(out)
