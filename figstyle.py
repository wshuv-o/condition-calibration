import os

import matplotlib
import matplotlib.pyplot as plt

DEFAULT = os.environ.get("FIGSTYLE") != "house"
if DEFAULT:
    RED, YELLOW, NAVY, TEAL, ORANGE = "C0", "C1", "C2", "C3", "C4"
    GREY, INK, MUTED = "C7", "black", "C7"
    CMAP = "viridis"
else:
    RED, YELLOW, NAVY, TEAL, ORANGE = "#e3302f", "#e0a800", "#2b4ea8", "#17a2b8", "#e8742c"
    GREY, INK, MUTED = "#a8a8a8", "#000000", "#4d4d4d"
    CMAP = "YlOrRd"
CHANCE = dict(color=INK, lw=0.8, ls=(0, (4, 3)))

STYLE = {"font.family": ["cmr10", "DejaVu Serif"], "mathtext.fontset": "cm",
         "axes.formatter.use_mathtext": True, "axes.unicode_minus": False,
         "axes.edgecolor": INK, "axes.linewidth": 0.8, "axes.labelcolor": INK,
         "xtick.color": INK, "ytick.color": INK, "xtick.direction": "in", "ytick.direction": "in",
         "legend.edgecolor": INK, "legend.fancybox": False, "lines.markeredgewidth": 1.3}


def update(d=None):
    if d:
        plt.rcParams.update({k: v for k, v in d.items() if k not in ("font.family",)})
    if not DEFAULT:
        plt.rcParams.update(STYLE)


def finish(fig, minor=True):
    if DEFAULT:
        return
    for ax in fig.axes:
        if not ax.axison or getattr(ax, "_no_box", False) or ax.get_label() == "<colorbar>":
            continue
        for sp in ax.spines.values():
            sp.set_visible(True)
            sp.set_color(INK)
            sp.set_linewidth(0.8)
        ax.tick_params(which="both", direction="in", top=True, right=True, colors=INK)
        if minor and ax.get_xscale() == "linear" and ax.get_yscale() == "linear":
            try:
                ax.minorticks_on()
            except Exception:
                pass
        ax.grid(True, which="major", color="#9e9e9e", lw=0.5, ls=(0, (1, 2)))
        ax.grid(True, which="minor", color="#d4d4d4", lw=0.4, ls=(0, (1, 2)))
        ax.set_axisbelow(True)


def save(fig, path, **kw):
    finish(fig)
    fig.savefig(path, **kw)


update()
