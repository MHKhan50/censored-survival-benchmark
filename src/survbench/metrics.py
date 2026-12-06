"""Harrell's C, Uno's IPCW C (truncated at tau), and the IPCW integrated Brier score (Graf et al., 1999).
The censoring distribution G is a Kaplan-Meier estimate on the training data."""
from __future__ import annotations

import numpy as np


def km(t, e):
    ut = np.unique(t); s = 1.0; out = []
    for u in ut:
        n = (t >= u).sum(); d = ((t == u) & e).sum(); s *= 1 - d / n; out.append(s)
    return ut, np.array(out)


def step(ut, S, x, left=True):
    """S just before x (left=True) or at x."""
    i = np.searchsorted(ut, x, side="left" if left else "right") - 1
    return np.where(i >= 0, S[np.clip(i, 0, None)], 1.0)


def harrell(t, e, r):
    num = den = 0.0
    for i in np.where(e)[0]:
        later = t > t[i]; den += later.sum()
        num += (r[i] > r[later]).sum() + 0.5 * (r[i] == r[later]).sum()
    return float(num / den)


def uno(t, e, r, t_tr, e_tr, tau):
    gu, gs = km(t_tr, ~e_tr)
    num = den = 0.0
    for i in np.where(e & (t < tau))[0]:
        g = max(step(gu, gs, t[i], left=True), 1e-8); w = 1 / g ** 2
        later = t > t[i]; den += w * later.sum()
        num += w * ((r[i] > r[later]).sum() + 0.5 * (r[i] == r[later]).sum())
    return float(num / den)


def ibs(t, e, S, grid, t_tr, e_tr):
    gu, gs = km(t_tr, ~e_tr)
    Gt = np.maximum(step(gu, gs, t, left=True), 1e-8)
    bs = []
    for k, u in enumerate(grid):
        Gu = max(step(gu, gs, np.array([u]), left=False)[0], 1e-8)
        died = (t <= u) & e; alive = t > u
        bs.append(np.mean(died * S[:, k] ** 2 / Gt + alive * (1 - S[:, k]) ** 2 / Gu))
    bs = np.array(bs)
    return float(float(np.sum((bs[1:] + bs[:-1]) / 2 * np.diff(grid))) / (grid[-1] - grid[0])), bs
