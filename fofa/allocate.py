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


def _solve(alpha, S, sleeves, targets, upper, risk_aversion, prev=None, tpen=0.0, bench=None):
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
    b = np.zeros(n) if bench is None else bench
    if bench is not None:
        x0 = np.minimum(np.where(b > 0, b, x0 * 0.01), upper)
        for s, t in targets.items():  # start from the benchmark, rescaled to each sleeve's target
            m = sleeves == s
            if m.any() and x0[m].sum() > 0:
                x0[m] = x0[m] / x0[m].sum() * t
    eps = 1e-8  # smooth |x| so the optimiser can use gradients
    # Risk is active risk: variance of (w - benchmark), i.e. tracking error against the policy proxies.
    res = minimize(lambda w: -(alpha @ w) + risk_aversion * (w - b) @ S @ (w - b) + tpen * np.sqrt((w - prev) ** 2 + eps).sum(), x0,
                   jac=lambda w: -alpha + 2 * risk_aversion * S @ (w - b) + tpen * (w - prev) / np.sqrt((w - prev) ** 2 + eps),
                   bounds=list(zip(np.zeros(n), upper)), constraints=cons, method="SLSQP",
                   options={"maxiter": 500, "ftol": 1e-12})
    return np.clip(res.x, 0, None)


def benchmark_weights(reps: pd.DataFrame, universe_exposure: pd.Series, targets: dict, benchmark: dict) -> pd.Series:
    """The policy proxies (e.g. VTI for US equity) expressed in today's chosen funds: each proxy's
    exposure maps to the fund that currently represents it, scaled by the sleeve's target."""
    rep_of = {e: t for t, e in zip(reps.index, reps["exposure"])}
    b = pd.Series(0.0, index=reps.index)
    for s, comp in benchmark.items():
        t = targets.get(s, 0.0)
        legs = [(rep_of.get(universe_exposure.get(k)), w) for k, w in comp.items()]
        legs = [(r, w) for r, w in legs if r is not None]
        tot = sum(w for _, w in legs)
        for r, w in legs:
            b[r] += t * w / tot
    return b


def allocate(scores: pd.DataFrame, cov: pd.DataFrame, targets: dict, cfg: dict, incumbents=(), prev: pd.Series | None = None,
             universe_exposure: pd.Series | None = None) -> pd.Series:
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
        bench = None
        if universe_exposure is not None and "benchmark" in cfg:
            bench = benchmark_weights(reps, universe_exposure, targets, cfg["benchmark"]).to_numpy()
            upper = np.maximum(upper, bench + ac.get("core_headroom", 0.05))  # the core can hold its full policy weight
        for s, t in targets.items():  # make every sleeve feasible, and no fund above its sleeve
            m = sleeves == s
            upper[m] = np.minimum(upper[m], t)
            if upper[m].sum() < t - 1e-9:
                upper[m] = np.maximum(upper[m], t / m.sum())
        pv = prev.reindex(names).fillna(0).to_numpy() if prev is not None else None
        w = _solve(alpha, S, sleeves, targets, upper, ac["risk_aversion"], pv, ac.get("turnover_penalty", 0.0), bench)
        ws = pd.Series(w, index=names)
        keep = ws >= ac["min_weight"]
        for s in targets:  # every funded sleeve keeps at least its best fund
            m = reps["sleeve"] == s
            if not (keep & m).any():
                keep[ws[m].idxmax()] = True
        if keep.sum() > ac["max_funds"]:
            ranked = ws[keep].sort_values(ascending=False)
            must = {ws[reps["sleeve"] == s].idxmax() for s in targets}
            if bench is not None:
                must |= set(ws.index[bench > 0])
            chosen = list(must) + [t for t in ranked.index if t not in must]
            keep = ws.index.isin(chosen[: ac["max_funds"]])
            keep = pd.Series(keep, index=ws.index)
        if bench is not None:
            keep |= pd.Series(bench > 0, index=ws.index)  # never drop a benchmark leg by trimming
        if keep.all():
            break
        reps = reps[keep.reindex(reps.index).fillna(False).to_numpy()]
    ws = ws[ws >= ac["min_weight"] * 0.5]   # no dust positions, benchmark legs included
    return (ws / ws.sum()).sort_values(ascending=False)
