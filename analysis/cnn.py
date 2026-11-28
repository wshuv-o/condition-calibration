import json
import sys
import warnings

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import LeaveOneGroupOut

import pipeline.common as A

warnings.filterwarnings("ignore")
WIN, PER_REC, EPOCHS, BATCH, SEEDS = 4096, 8, 30, 64, (0, 1, 2)
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class WDCNN(nn.Module):
    def __init__(self, ch, k):
        super().__init__()
        def block(i, o, ks, st=1):
            return [nn.Conv1d(i, o, ks, st, padding=ks // 2), nn.BatchNorm1d(o), nn.ReLU(), nn.MaxPool1d(2)]
        layers = block(ch, 16, 64, 16) + block(16, 32, 3) + block(32, 64, 3) + block(64, 64, 3) + block(64, 64, 3)
        self.f = nn.Sequential(*layers, nn.AdaptiveAvgPool1d(1), nn.Flatten())
        self.out = nn.Linear(64, k)

    def forward(self, x):
        return self.out(self.f(x))


def windows(name):
    d = A.load(name)
    sig = d["signals"]
    r0 = d["r0"]
    if name == "paderborn":
        cond_all = np.unique(r0[:, :3], axis=0, return_inverse=True)[1].ravel()
        unit_all = d["groups"]
    else:
        cond_all = d["groups"]
        unit_all = d["groups"]
    W, y, unit, cond, rec = [], [], [], [], []
    for i, s in enumerate(sig):
        x = np.asarray(s[0](s[1]) if isinstance(s, tuple) else s, np.float32)
        n = PER_REC if name == "paderborn" else 1
        for w in range(min(n, len(x) // WIN)):
            W.append(x[w * WIN:(w + 1) * WIN].T)
            y.append(d["y"][i]); unit.append(unit_all[i]); cond.append(cond_all[i]); rec.append(i)
    return np.stack(W), np.array(y), np.array(unit), np.array(cond), np.array(rec)


def standardise(W, tr, cond, calibrated):
    Z = np.empty_like(W)
    if calibrated:
        for c in np.unique(cond):
            r = cond == c
            m, s = W[r].mean((0, 2), keepdims=True), W[r].std((0, 2), keepdims=True) + 1e-8
            Z[r] = (W[r] - m) / s
    else:
        m, s = W[tr].mean((0, 2), keepdims=True), W[tr].std((0, 2), keepdims=True) + 1e-8
        Z = (W - m) / s
    return Z


def train_predict(Xtr, ytr, Xte, k, seed):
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
    net.eval()
    with torch.no_grad():
        return torch.cat([torch.softmax(net(torch.tensor(Xte[a:a + 512], device=DEV)), 1).cpu()
                          for a in range(0, len(Xte), 512)]).numpy()


def run(name):
    W, y, unit, cond, rec = windows(name)
    classes = np.unique(y)
    yi = np.searchsorted(classes, y)
    out = {"dataset": name, "windows": int(len(W)), "device": str(DEV)}
    for variant in ("raw", "calibrated"):
        P = np.zeros((len(W), len(classes)))
        for tr, te in LeaveOneGroupOut().split(W, yi, unit):
            Z = standardise(W, tr, cond, variant == "calibrated")
            for seed in SEEDS:
                P[te] += train_predict(Z[tr], yi[tr], Z[te], len(classes), seed) / len(SEEDS)
        recs = np.unique(rec)
        Pr = np.array([P[rec == r].mean(0) for r in recs])
        yr = np.array([yi[rec == r][0] for r in recs])
        ba = float(balanced_accuracy_score(yr, Pr.argmax(1)))
        out[variant] = ba
        print(name, variant, round(ba, 4), flush=True)
        (A.OUT / name / "cnn.json").write_text(json.dumps(out, indent=1), encoding="utf-8")


if __name__ == "__main__":
    print("device", DEV, flush=True)
    for n in sys.argv[1:]:
        run(n)
