import base64
import sys
from pathlib import Path
from xml.sax.saxutils import escape

import numpy as np

from pipeline.paths import FIGURES

OUT = FIGURES / "architecture.drawio"
MATS = FIGURES / "architecture_data"


def make_data():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pipeline.common as A
    from analysis.calibration import conditions

    MATS.mkdir(parents=True, exist_ok=True)
    d = A.load("seu_gearbox")
    s = d["signals"][0]
    w = np.asarray(s[0](s[1]) if isinstance(s, tuple) else s, float)[:4096]
    X = np.array(A.features("seu_gearbox", "tsfel"), float)
    med = np.nanmedian(X, 0)
    X = np.where(np.isfinite(X), X, np.where(np.isfinite(med), med, 0.0))
    cond = conditions("seu_gearbox")
    keep = X.std(0) > 0
    Z = (X[:, keep] - X[:, keep].mean(0)) / X[:, keep].std(0)
    nf = 36
    mu = np.vstack([Z[cond == c, :nf].mean(0) for c in np.unique(cond)])
    sd = np.vstack([Z[cond == c, :nf].std(0) for c in np.unique(cond)])
    for name, M, cmap in (("mu", mu, "coolwarm"), ("sigma", sd, "viridis")):
        f = plt.figure(figsize=(2.4, 0.5), dpi=200)
        ax = f.add_axes([0, 0, 1, 1])
        ax.axis("off")
        lim = np.abs(M).max()
        ax.imshow(M, cmap=cmap, vmin=-lim if name == "mu" else 0, vmax=lim, aspect="auto", interpolation="nearest")
        f.savefig(MATS / f"{name}.png", dpi=200)
        plt.close(f)
    np.save(MATS / "window.npy", w)
    print("window", w.shape, "features", Z.shape, "conditions", np.unique(cond))


INK = "#1A1A1A"
DOTS = ["#1F77B4", "#FF7F0E", "#2CA02C", "#D62728", "#9467BD"]
RED_LOOP = "#8B1E3F"
cells = []
_id = [1]


def nid():
    _id[0] += 1
    return f"c{_id[0]}"


def esc(s):
    return escape(s, {'"': "&quot;", "\n": "&#xa;"})


def vertex(x, y, w, h, value="", style=""):
    i = nid()
    cells.append(f'<mxCell id="{i}" value="{esc(value)}" style="{style}" vertex="1" parent="1">'
                 f'<mxGeometry x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" as="geometry"/></mxCell>')
    return i


def edge(pts, style="", value=""):
    i = nid()
    (sx, sy), (tx, ty), mid = pts[0], pts[-1], pts[1:-1]
    arr = "".join(f'<mxPoint x="{x:.1f}" y="{y:.1f}"/>' for x, y in mid)
    cells.append(f'<mxCell id="{i}" value="{esc(value)}" style="{style}" edge="1" parent="1">'
                 f'<mxGeometry relative="1" as="geometry"><mxPoint x="{sx:.1f}" y="{sy:.1f}" as="sourcePoint"/>'
                 f'<mxPoint x="{tx:.1f}" y="{ty:.1f}" as="targetPoint"/>'
                 + (f'<Array as="points">{arr}</Array>' if mid else "") + '</mxGeometry></mxCell>')
    return i


ARROW = "endArrow=block;endFill=1;endSize=7;strokeWidth=2.2;strokeColor=#111111;rounded=1;arcSize=12;html=1;"
THIN = "endArrow=block;endFill=1;endSize=5;strokeWidth=1.4;strokeColor=#555555;html=1;"
DASH_RED = (f"endArrow=block;endFill=1;endSize=7;strokeWidth=2;strokeColor={RED_LOOP};"
            "dashed=1;dashPattern=6 4;rounded=1;arcSize=10;html=1;")
TXT = ("text;html=1;align=center;verticalAlign=middle;whiteSpace=wrap;"
       f"fontFamily=Helvetica;fontColor={INK};strokeColor=none;fillColor=none;")


def text(x, y, w, h, value, size=18, extra=""):
    return vertex(x, y, w, h, value, TXT + f"fontSize={size};" + extra)


def box(x, y, w, h, value, fill, stroke, size=19, extra=""):
    return vertex(x, y, w, h, value, f"rounded=1;arcSize=12;whiteSpace=wrap;html=1;fillColor={fill};strokeColor={stroke};"
                  f"strokeWidth=1.8;fontSize={size};fontFamily=Helvetica;fontColor={INK};" + extra)


def m(tex):
    return r"\(" + tex + r"\)"


def image_png(x, y, w, h, path):
    b = base64.b64encode(Path(path).read_bytes()).decode()
    v = vertex(x, y, w, h, "", "shape=image;imageAspect=0;html=1;image=data:image/png," + b + ";")
    vertex(x, y, w, h, "", "rounded=0;html=1;fillColor=none;strokeColor=#555555;strokeWidth=1;")
    return v


LAYER = dict(input="#C8CCD2", conv="#2F4FD0", pool="#E34EE0", linear="#3FAE5A", output="#F0A03C", norm="#ECEFF2")
FAN = ["#D92B2B", "#F0821E", "#F5D020", "#3FAE5A"]


def slab(x, y, w, h, fill, depth=12):
    return vertex(x, y, w, h, "", "shape=cube;whiteSpace=wrap;html=1;boundedLbl=1;backgroundOutline=1;"
                  f"darkOpacity=0.06;darkOpacity2=0.12;fillColor={fill};strokeColor=#2B2F33;strokeWidth=1.1;size={depth};")


def layer(cx, cy, kind, h, name, n=1, lw=120, size=16, fan=False):
    W_ = 30
    if fan:
        for k, col in enumerate(FAN):
            slab(cx - W_ / 2 - (4 - k) * 6, cy - h / 2 - (4 - k) * 4, W_, h, col)
        slab(cx - W_ / 2, cy - h / 2, W_, h, LAYER["conv"])
        left, right = cx - W_ / 2 - 24, cx + W_ / 2
    elif n > 1:
        x0 = cx - (W_ + (n - 1) * 8) / 2
        for k in range(n):
            slab(x0 + k * 8, cy - h / 2, W_, h, LAYER[kind])
        left, right = x0, x0 + (n - 1) * 8 + W_
    else:
        slab(cx - W_ / 2, cy - h / 2, W_, h, LAYER[kind])
        left, right = cx - W_ / 2, cx + W_ / 2
    if name:
        text(cx - lw / 2, cy + h / 2 + 4, lw, 40, name, size, "verticalAlign=top;")
    return left, right


def panel(x, y, w, h, title, colour, tint):
    box(x, y, w, h, "", "#FFFFFF", colour, extra="arcSize=3;strokeWidth=1.6;")
    box(x + 16, y - 18, 290, 36, f"<b>{title}</b>", tint, colour, 19,
        f"arcSize=50;gradientColor=#FFFFFF;gradientDirection=east;strokeWidth=1.4;")


def frozen(x, y, w, h, label):
    box(x, y, w, h, label, "#FFFFFF", "#555555", 16, "dashed=1;dashPattern=6 4;arcSize=10;strokeWidth=1.4;")
    text(x + w - 30, y + 2, 28, 28, "❄", 20, "fontColor=#4A7FB5;")


def prob_panel(x, y, w, h, label):
    box(x, y, w, h, "", "#FFFFFF", "#333333", extra="arcSize=18;strokeWidth=1.4;")
    text(x, y + 4, w, 34, f"<b>{m(label)}</b>", 22)
    d, gap = 18, (h - 52) / 5
    for k in range(5):
        vertex(x + (w - d) / 2, y + 46 + k * gap + (gap - d) / 2, d, d, "",
               f"ellipse;html=1;fillColor={DOTS[k]};strokeColor=#333333;strokeWidth=1;")


def real_traces(x0, x1, top, gap, amp):
    w = np.load(MATS / "window.npy")
    cols = ["#1F77B4", "#FF7F0E", "#2CA02C"]
    for ch in range(w.shape[1]):
        v = w[:1200, ch]
        v = (v - v.mean()) / (np.abs(v - v.mean()).max() + 1e-12)
        idx = np.linspace(0, len(v) - 1, 120).astype(int)
        pts = [(x0 + (x1 - x0) * i / (len(v) - 1), top + ch * gap - amp * v[i]) for i in idx]
        edge(pts, f"endArrow=none;html=1;strokeColor={cols[ch]};strokeWidth=1.2;rounded=0;curved=0;")


def build():
    CY = 300
    IX, IY, IW, IH = 24, CY - 125, 200, 250
    box(IX, IY, IW, IH, "", "#FFFFFF", "#888888", extra="arcSize=6;strokeWidth=1.4;")
    text(IX, IY + 8, IW, 30, "<b>" + m(r"\mathbf{s}_i") + "</b>", 22)
    real_traces(IX + 16, IX + IW - 16, IY + 80, 52, 18)
    text(IX, IY + 216, IW, 26, m(r"\vdots"), 20)
    text(IX - 20, IY + IH + 6, IW + 40, 26, "vibration window at condition " + m("c_i"), 16, "fontStyle=2;")

    FX = 280
    frozen(FX, CY - 50, 180, 100, "feature package<br>" + m(r"\mathbf{x}_i = \phi(\mathbf{s}_i)"))
    edge([(IX + IW + 2, CY), (FX - 2, CY)], ARROW)

    CX = 690
    box(CX - 150, CY - 36, 300, 72, m(r"\tilde x_{i,f} = \dfrac{x_{i,f} - \mu_{c_i,f}}{\sigma_{c_i,f}}"),
        "#FDECEC", "#D62728", 20, "arcSize=14;strokeWidth=1.6;")
    edge([(FX + 182, CY), (CX - 152, CY)], ARROW)
    image_png(CX - 165, CY - 150, 150, 32, MATS / "mu.png")
    text(CX - 165, CY - 116, 150, 26, "<b>" + m(r"\boldsymbol{\mu}_c") + "</b>", 18)
    image_png(CX + 15, CY - 150, 150, 32, MATS / "sigma.png")
    text(CX + 15, CY - 116, 150, 26, "<b>" + m(r"\boldsymbol{\sigma}_c") + "</b>", 18)
    edge([(CX, CY - 88), (CX, CY - 38)], DASH_RED)
    UB = (CX - 170, CY + 92, 340, 44)
    box(*UB, m(r"R_c") + ": unlabelled windows at condition " + m("c"), "#FFFFFF", RED_LOOP, 16,
        "dashed=1;dashPattern=6 4;arcSize=20;strokeWidth=1.6;")
    edge([(CX, UB[1] - 2), (CX, CY + 38)], DASH_RED)
    text(CX + 10, CY + 50, 220, 30, m(r"\mu_c,\ \sigma_c \leftarrow R_c"), 19, f"fontColor={RED_LOOP};align=left;")

    l_c, r_c = layer(CX + 250, CY, "linear", 90, "LR / RF", n=2, lw=110)
    edge([(CX + 152, CY), (l_c - 3, CY)], ARROW)
    PP = (CX + 320, CY - 98, 66, 196)
    prob_panel(*PP, r"\mathbf{p}_i")
    edge([(r_c + 3, CY), (PP[0] - 2, CY)], THIN)

    OX, OY, OW, OH = PP[0] + PP[2] + 50, CY - 125, 190, 250
    box(OX, OY, OW, OH, "", "#FFFFFF", "#888888", extra="arcSize=6;strokeWidth=1.4;")
    text(OX, OY + 10, OW, 34, m(r"\hat y_i = \arg\max_j\, p_{i,j}"), 20)
    for k, nm in enumerate(("Chipped", "Health", "Miss", "Root", "Surface")):
        y = OY + 62 + k * 36
        vertex(OX + 26, y + 6, 18, 18, "", f"ellipse;html=1;fillColor={DOTS[k]};strokeColor=#333333;strokeWidth=1;")
        text(OX + 54, y, 120, 30, nm, 17, "align=left;")
    edge([(PP[0] + PP[2] + 2, CY), (OX - 2, CY)], ARROW)

    global PAGE_W, PAGE_H
    PAGE_W, PAGE_H = OX + OW + 20, CY + 170

    xml = ('<mxfile host="drawio" type="device"><diagram id="arch" name="Condition calibration">'
           '<mxGraphModel dx="1420" dy="840" grid="0" gridSize="10" guides="1" tooltips="1" connect="1" arrows="1" '
           'fold="1" page="1" pageScale="1" pageWidth="' + str(PAGE_W) + '" pageHeight="' + str(PAGE_H) + '" math="1" shadow="0" background="#FFFFFF">'
           '<root><mxCell id="0"/><mxCell id="1" parent="0"/>' + "".join(cells) +
           '</root></mxGraphModel></diagram></mxfile>')
    OUT.write_text(xml, encoding="utf-8")
    print(OUT, len(cells), "cells")


if __name__ == "__main__":
    if "--no-data" not in sys.argv or not (MATS / "mu.png").exists():
        make_data()
    build()
