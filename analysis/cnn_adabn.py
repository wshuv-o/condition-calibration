import copy
import json
import sys
import warnings

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import LeaveOneGroupOut

import pipeline.common as A
from analysis.cnn import BATCH, DEV, EPOCHS, SEEDS, WDCNN, standardise, windows

warnings.filterwarnings("ignore")


def train(Xtr, ytr, k, seed):
    torch.manual_seed(seed); np.random.seed(seed)
    net = WDCNN(Xtr.shape[1], k).to(DEV)
    opt = torch.optim.Adam(net.parameters(), 1e-3)
    lossf = nn.CrossEntropyLoss()
    Xt, yt = torch.tensor(Xtr, device=DEV), torch.tensor(ytr, device=DEV)
    g = torch.Generator(device="cpu").manual_seed(seed)
    for _ in range(EPOCHS):
        net.train()
        for idx in torch.randperm(len(Xt), generator=g).split(BATCH):
            opt.zero_grad()
            lossf(net(Xt[idx.to(DEV)]), yt[idx.to(DEV)]).backward()
            opt.step()
    return net


def predict(net, X):
    net.eval()
    with torch.no_grad():
        return torch.cat([torch.softmax(net(torch.tensor(X[a:a + 512], device=DEV)), 1).cpu()
                          for a in range(0, len(X), 512)]).numpy()


def adabn(net, X):
    net = copy.deepcopy(net)
    for m in net.modules():
        if isinstance(m, nn.BatchNorm1d):
            m.reset_running_stats()
            m.momentum = None
    net.train()
    with torch.no_grad():
        for a in range(0, len(X), 512):
            net.f(torch.tensor(X[a:a + 512], device=DEV))
    return net


def run(name):
    W, y, unit, cond, rec = windows(name)
    classes = np.unique(y)
    yi = np.searchsorted(classes, y)
    out = {"dataset": name, "windows": int(len(W)), "device": str(DEV)}
    P = {v: np.zeros((len(W), len(classes))) for v in ("raw_rerun", "adabn")}
    for tr, te in LeaveOneGroupOut().split(W, yi, unit):
        Z = standardise(W, tr, cond, False)
        for seed in SEEDS:
            net = train(Z[tr], yi[tr], len(classes), seed)
            P["raw_rerun"][te] += predict(net, Z[te]) / len(SEEDS)
            P["adabn"][te] += predict(adabn(net, Z[te]), Z[te]) / len(SEEDS)
    recs = np.unique(rec)
    yr = np.array([yi[rec == r][0] for r in recs])
    for v, Pv in P.items():
        Pr = np.array([Pv[rec == r].mean(0) for r in recs])
        out[v] = float(balanced_accuracy_score(yr, Pr.argmax(1)))
        print(name, v, round(out[v], 4), flush=True)
    (A.OUT / name / "cnn_adabn.json").write_text(json.dumps(out, indent=1), encoding="utf-8")


if __name__ == "__main__":
    print("device", DEV, flush=True)
    for n in sys.argv[1:]:
        run(n)
