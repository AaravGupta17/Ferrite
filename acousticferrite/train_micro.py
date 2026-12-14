"""
Train AcousticLeakNet-Micro on the synthetic pipe bank.

READ THIS BEFORE QUOTING ANY NUMBER THIS PRINTS.

Everything here is measured on synthetic data, evaluated against synthetic
data drawn from the same generator. That is the weakest possible form of
validation, and the project this architecture comes from demonstrated exactly
how weak: AUROC 1.000 on its own simulator, 0.501 on real Mendeley
accelerometer recordings. A high number here is evidence that the network can
learn this generator. It is not evidence that it can detect leaks.

The reason to train at all is that an untrained network responds to every
input identically, so "how does the runtime react to different pipe
materials" has no answer until the weights mean something. This makes the
device experiment measurable; it does not make the model useful.

Three heads, as in the reference:
    det  -- BCE on the leak/no-leak logit
    pos  -- Huber on normalised position, leak windows only
    sev  -- Huber on flow rate, leak windows only

Position and severity are undefined for a no-leak window, so they are masked
out of the loss rather than regressed towards zero -- otherwise the model
learns to predict "middle of the pipe, no flow" for silence, which then
contaminates its behaviour on real leaks.

Loss weighting follows Kendall, Gal & Cipolla (2018): each task carries a
learned log-variance and the total is sum(exp(-s_i) * L_i + s_i). Cheaper than
tuning three weights by hand and it is what the reference does.

usage:
    python train_micro.py --bank build/bank --epochs 30 --out build/micro.pt
"""

import argparse
import json
import pathlib

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from model_micro import AcousticLeakNetMicro


class UncertaintyLoss(nn.Module):
    """Learned log-variance weighting over the three tasks."""

    def __init__(self):
        super().__init__()
        self.log_var = nn.Parameter(torch.zeros(3))

    def forward(self, raw, y_det, y_pos, y_sev):
        det_logit, pos_raw, sev_raw = raw[:, 0], raw[:, 1], raw[:, 2]

        l_det = F.binary_cross_entropy_with_logits(det_logit, y_det)

        mask = y_det > 0.5
        if mask.any():
            l_pos = F.huber_loss(torch.sigmoid(pos_raw[mask]), y_pos[mask])
            l_sev = F.huber_loss(F.softplus(sev_raw[mask]), y_sev[mask])
        else:
            l_pos = raw.sum() * 0.0
            l_sev = raw.sum() * 0.0

        losses = torch.stack([l_det, l_pos, l_sev])
        total = (torch.exp(-self.log_var) * losses + self.log_var).sum()
        return total, (l_det.item(), l_pos.item(), l_sev.item())


def load_bank(prefix):
    prefix = pathlib.Path(prefix)
    X = np.load(prefix.with_suffix(".npy"))
    with open(prefix.with_suffix(".json"), encoding="utf-8") as f:
        meta = json.load(f)
    y_det = np.array([1.0 if m["leak"] else 0.0 for m in meta], np.float32)
    y_pos = np.array([m["position"] for m in meta], np.float32)
    y_sev = np.array([m["severity"] for m in meta], np.float32)
    mats = [m["material"] for m in meta]
    return X, y_det, y_pos, y_sev, mats


def auroc(scores, labels):
    """Rank-based AUROC, ties averaged. No sklearn dependency."""
    order = np.argsort(scores, kind="mergesort")
    ranks = np.empty(len(scores), float)
    s = scores[order]
    i = 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and s[j + 1] == s[i]:
            j += 1
        ranks[order[i:j + 1]] = 0.5 * (i + j) + 1.0
        i = j + 1
    pos, neg = labels > 0.5, labels <= 0.5
    n_p, n_n = int(pos.sum()), int(neg.sum())
    if n_p == 0 or n_n == 0:
        return float("nan")
    return (ranks[pos].sum() - n_p * (n_p + 1) / 2.0) / (n_p * n_n)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bank", default="build/bank")
    ap.add_argument("--out", default="build/micro.pt")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--base", type=int, default=6)
    ap.add_argument("--val-frac", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    X, y_det, y_pos, y_sev, mats = load_bank(args.bank)
    n, _, length = X.shape

    n_val = int(n * args.val_frac)
    Xtr, Xva = torch.from_numpy(X[n_val:]), torch.from_numpy(X[:n_val])
    dtr, dva = torch.from_numpy(y_det[n_val:]), torch.from_numpy(y_det[:n_val])
    ptr, pva = torch.from_numpy(y_pos[n_val:]), torch.from_numpy(y_pos[:n_val])
    str_, sva = torch.from_numpy(y_sev[n_val:]), torch.from_numpy(y_sev[:n_val])
    mats_va = mats[:n_val]

    model = AcousticLeakNetMicro(signal_length=length, base=args.base,
                                 residual=False)
    crit = UncertaintyLoss()
    opt = torch.optim.AdamW(
        list(model.parameters()) + list(crit.parameters()), lr=args.lr,
        weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs)

    print(f"train {len(Xtr)}  val {len(Xva)}  window {length}  "
          f"base {args.base}  params "
          f"{sum(p.numel() for p in model.parameters()):,}")
    print(f"{'epoch':>5} {'loss':>9} {'det':>8} {'pos':>8} {'sev':>8} "
          f"{'val AUROC':>10} {'val acc':>8}")

    best = 0.0
    for ep in range(args.epochs):
        model.train()
        perm = torch.randperm(len(Xtr))
        tot = np.zeros(3)
        nb = 0
        for i in range(0, len(Xtr), args.batch):
            idx = perm[i:i + args.batch]
            opt.zero_grad()
            raw = model(Xtr[idx])
            loss, parts = crit(raw, dtr[idx], ptr[idx], str_[idx])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            tot += parts
            nb += 1
        sched.step()

        model.eval()
        with torch.no_grad():
            raw_va = torch.cat([model(Xva[i:i + 256])
                                for i in range(0, len(Xva), 256)])
        scores = torch.sigmoid(raw_va[:, 0]).numpy()
        a = auroc(scores, dva.numpy())
        acc = float(((scores > 0.5) == (dva.numpy() > 0.5)).mean())
        print(f"{ep:>5} {loss.item():>9.4f} {tot[0]/nb:>8.4f} "
              f"{tot[1]/nb:>8.4f} {tot[2]/nb:>8.4f} {a:>10.4f} {acc:>8.4f}")
        if a > best:
            best = a
            torch.save({"model": model.state_dict(), "base": args.base,
                        "signal_length": length, "val_auroc": a},
                       args.out)

    # ---- final report, per material ----
    ck = torch.load(args.out, weights_only=False)
    model.load_state_dict(ck["model"])
    model.eval()
    with torch.no_grad():
        raw_va = torch.cat([model(Xva[i:i + 256])
                            for i in range(0, len(Xva), 256)])
    scores = torch.sigmoid(raw_va[:, 0]).numpy()
    pos_hat = torch.sigmoid(raw_va[:, 1]).numpy()
    sev_hat = F.softplus(raw_va[:, 2]).numpy()
    yd = dva.numpy()

    print(f"\nbest val AUROC {ck['val_auroc']:.4f}  ->  {args.out}")
    print("\nper material (validation split, SYNTHETIC -- see module docstring)")
    print(f"{'material':<16} {'n':>5} {'AUROC':>7} {'acc':>7} "
          f"{'pos MAE':>8} {'sev MAE':>8}")
    for mat in sorted(set(mats_va)):
        sel = np.array([m == mat for m in mats_va])
        leak = sel & (yd > 0.5)
        a = auroc(scores[sel], yd[sel])
        acc = float(((scores[sel] > 0.5) == (yd[sel] > 0.5)).mean())
        pm = float(np.mean(np.abs(pos_hat[leak] - pva.numpy()[leak]))) \
            if leak.any() else float("nan")
        sm = float(np.mean(np.abs(sev_hat[leak] - sva.numpy()[leak]))) \
            if leak.any() else float("nan")
        print(f"{mat:<16} {int(sel.sum()):>5} {a:>7.4f} {acc:>7.4f} "
              f"{pm:>8.4f} {sm:>8.4f}")

    fa = float((scores[yd <= 0.5] > 0.5).mean())
    print(f"\nfalse-alarm rate on no-leak windows: {fa:.4f}")
    print("This is in-domain. The parent project scored 1.000 in-domain and "
          "0.501 on real data.")


if __name__ == "__main__":
    main()
