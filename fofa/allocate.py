"""From sleeve targets and fund scores to fund weights.

Two decisions, kept separate so attribution can tell them apart:
1. Selection: for each exposure (e.g. "US large cap"), the highest-scoring available fund
   implements it. Substitutes are never held side by side.
2. Weighting: a mean-variance optimiser spreads each sleeve's target weight across its chosen
   funds, using Grinold alphas (IC x vol x score) and a shrunk covariance matrix, with per-fund
   and per-sector caps, a minimum position size and a maximum number of funds.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize


def representatives(scores: pd.DataFrame, incumbents=(), hysteresis: float = 0.0) -> pd.DataFrame:
    """Best fund per exposure. Funds already held get a score bonus (`hysteresis`), so a
    substitute has to be clearly better before the allocator pays to switch."""
    s = scores.dropna(subset=["score"]).copy()
    s["rank_score"] = s["score"] + s.index.isin(list(incumbents)) * hysteresis
    s = s.sort_values("rank_score", ascending=False)
    return s[~s["exposure"].duplicated()]


def _solve(alpha, S, sleeves, targets, upper, risk_aversion, prev=None, tpen=0.0):
    n = len(alpha)
    cons = [{"type": "eq", "fun": lambda w, m=(sleeves == s), t=t: w[m].sum() - t} for s, t in targets.items() if (sleeves == s).any()]
    x0 = np.zeros(n)
    for s, t in targets.items():
        m = sleeves == s
        if m.any():
            x0[m] = t / m.sum()
    x0 = np.minimum(x0, upper)
    if prev is None:
        prev = np.zeros(n)
    eps = 1e-8  # smooth |x| so the optimiser can use gradients
    res = minimize(lambda w: -(alpha @ w) + risk_aversion * w @ S @ w + tpen * np.sqrt((w - prev) ** 2 + eps).sum(), x0,
                   jac=lambda w: -alpha + 2 * risk_aversion * S @ w + tpen * (w - prev) / np.sqrt((w - prev) ** 2 + eps),
                   bounds=list(zip(np.zeros(n), upper)), constraints=cons, method="SLSQP",
                   options={"maxiter": 500, "ftol": 1e-12})
    return np.clip(res.x, 0, None)


def allocate(scores: pd.DataFrame, cov: pd.DataFrame, targets: dict, cfg: dict, incumbents=(), prev: pd.Series | None = None) -> pd.Series:
    ac = cfg["allocation"]
    reps = representatives(scores, incumbents, ac.get("switch_hysteresis", 0.0))
    reps = reps[reps.index.isin(cov.index)]
    targets = dict(targets)
    # A sleeve with a target but no investable fund hands its weight to cash.
    for s in list(targets):
        if targets[s] > 0 and not (reps["sleeve"] == s).any() and s != "cash":
            targets["cash"] = targets.get("cash", 0) + targets[s]
            targets[s] = 0.0
    targets = {s: t for s, t in targets.items() if t > 1e-9}
    reps = reps[reps["sleeve"].isin(targets)]
    for _ in range(4):
        names = list(reps.index)
        sleeves = reps["sleeve"].to_numpy()
        S = cov.loc[names, names].to_numpy()
        vol = np.sqrt(np.diag(S))
        alpha = ac["ic"] * vol * reps["score"].to_numpy()
        is_sector = reps["exposure"].str.startswith("US sector").to_numpy()
        upper = np.where(is_sector, ac["sector_cap"], ac["max_weight"]).astype(float)
        for s, t in targets.items():  # make every sleeve feasible, and no fund above its sleeve
            m = sleeves == s
            upper[m] = np.minimum(upper[m], t)
            if upper[m].sum() < t - 1e-9:
                upper[m] = np.maximum(upper[m], t / m.sum())
        pv = prev.reindex(names).fillna(0).to_numpy() if prev is not None else None
        w = _solve(alpha, S, sleeves, targets, upper, ac["risk_aversion"], pv, ac.get("turnover_penalty", 0.0))
        ws = pd.Series(w, index=names)
        keep = ws >= ac["min_weight"]
        for s in targets:  # every funded sleeve keeps at least its best fund
            m = reps["sleeve"] == s
            if not (keep & m).any():
                keep[ws[m].idxmax()] = True
        if keep.sum() > ac["max_funds"]:
            ranked = ws[keep].sort_values(ascending=False)
            must = {ws[reps["sleeve"] == s].idxmax() for s in targets}
            chosen = list(must) + [t for t in ranked.index if t not in must]
            keep = ws.index.isin(chosen[: ac["max_funds"]])
            keep = pd.Series(keep, index=ws.index)
        if keep.all():
            break
        reps = reps[keep.reindex(reps.index).fillna(False).to_numpy()]
    ws = ws[ws > 1e-6]
    return (ws / ws.sum()).sort_values(ascending=False)
