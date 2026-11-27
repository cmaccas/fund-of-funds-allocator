"""Signals, computed only from data available on the rebalance date."""
from __future__ import annotations

import numpy as np
import pandas as pd

ANN = 252


def fund_metrics(m, date: pd.Timestamp, tickers) -> pd.DataFrame:
    """Per-fund trend, volatility, trailing yield and liquidity as of `date`.

    A fund is available once it has a year of price history (so new funds can't be bought
    before they had a track record, and funds launched mid-test enter when eligible).
    """
    date = pd.Timestamp(date)
    adj = m.adj.loc[:date, [t for t in tickers if t in m.adj.columns]]
    out = pd.DataFrame(index=adj.columns)
    hist = adj.notna().sum()
    out["available"] = hist >= ANN + 1
    a = adj.ffill()
    rets = a.pct_change(fill_method=None)
    out["vol"] = rets.tail(126).std() * np.sqrt(ANN)
    if len(a) > ANN:
        out["mom_12_1"] = a.iloc[-22] / a.iloc[-ANN - 1] - 1
    else:
        out["mom_12_1"] = np.nan
    out["trend"] = (out["mom_12_1"] / out["vol"].clip(lower=0.02)).clip(-3, 3)
    px = m.close.loc[:date, out.index].ffill().iloc[-1]
    div12 = m.dividends.loc[date - pd.Timedelta(days=365):date, out.index].sum()
    out["yield"] = (div12 / px).where(px > 0)
    out["addv"] = (m.close.loc[:date, out.index] * m.volume.loc[:date, out.index]).tail(63).mean()
    return out


def zscore(s: pd.Series) -> pd.Series:
    s = s.astype(float)
    sd = s.std()
    if not np.isfinite(sd) or sd == 0 or s.notna().sum() < 2:
        return s * 0.0
    return ((s - s.mean()) / sd).clip(-3, 3)


def fund_scores(metrics: pd.DataFrame, universe: pd.DataFrame, expense: pd.Series, cash_yield: float,
                lookthrough: dict[str, float], weights: dict) -> pd.DataFrame:
    """Within each sleeve, standardise each signal across that sleeve's available funds and
    combine. Missing signals (e.g. no look-through for bond funds) drop out and the remaining
    weights are rescaled, so funds are compared on what can be measured for them."""
    df = metrics[metrics["available"]].join(universe[["sleeve", "exposure"]], how="inner")
    df["carry"] = df["yield"] - cash_yield
    df["cost"] = -expense.reindex(df.index)
    df["liquidity"] = np.log(df["addv"].clip(lower=1.0))
    df["lookthrough"] = pd.Series(lookthrough, dtype=float).reindex(df.index)
    parts = ["trend", "carry", "cost", "liquidity", "lookthrough"]
    for p in parts:
        df[f"z_{p}"] = df.groupby("sleeve")[p].transform(zscore)
        df.loc[df[p].isna(), f"z_{p}"] = np.nan
    w = pd.Series({p: weights.get(p, 0.0) for p in parts})
    z = df[[f"z_{p}" for p in parts]].set_axis(parts, axis=1)
    have = z.notna().mul(w, axis=1)
    df["score"] = (z.fillna(0) * w).sum(axis=1) / have.sum(axis=1).replace(0, np.nan)
    return df


def sleeve_tilts(m, date, benchmark: dict, policy: dict, band: float, weights: dict, cash_yield: float) -> tuple[dict, dict]:
    """Tactical sleeve weights within policy +/- `band`.

    Each risky sleeve gets a signal in [-1, 1] from its benchmark: trend = clipped
    (12-1 month return / vol) / 2, carry = clipped (yield - T-bill yield) / 3%.
    1. Relative tilt: band x (signal - average signal of the risky sleeves in the policy). Zero-sum,
       so strong sleeves gain at the expense of weak ones.
    2. Risk-off: if the average signal is negative, band x |average| moves from the risky sleeves
       (pro rata) into cash.
    Weights are then clipped to each sleeve's band and to >= 0, with cash taking the remainder.
    Returns (target weights, per-sleeve signal detail).
    """
    detail, sig = {}, {}
    for s, comp in benchmark.items():
        if s == "cash":
            continue
        met = fund_metrics(m, date, list(comp))
        wts = pd.Series(comp).reindex(met.index).fillna(0) * met["available"].astype(float)
        if wts.sum() == 0:
            detail[s] = {"trend": None, "carry": None, "signal": None}
            continue
        wts = wts / wts.sum()
        trend = float((met["trend"].fillna(0) * wts).sum())
        carry = float((met["yield"].fillna(0) * wts).sum() - cash_yield)
        g = weights.get("trend", 0.6) * np.clip(trend, -2, 2) / 2 + weights.get("carry", 0.4) * np.clip(carry / 0.03, -1, 1)
        detail[s] = {"trend": trend, "carry": carry, "signal": float(np.clip(g, -1, 1))}
        if policy.get(s, 0) > 0:
            sig[s] = detail[s]["signal"]
    target = {s: float(policy.get(s, 0.0)) for s in policy}
    if sig:
        avg = float(np.mean(list(sig.values())))
        for s, g in sig.items():
            target[s] += band * (g - avg)
        if avg < 0:
            out = band * -avg
            risky = sum(target[s] for s in sig)
            for s in sig:
                target[s] -= out * target[s] / risky
            target["cash"] = target.get("cash", 0.0) + out
        for s in sig:  # stay inside the permitted band
            target[s] = float(np.clip(target[s], max(policy[s] - band, 0.0), policy[s] + band))
    risky_sum = sum(v for k, v in target.items() if k != "cash")
    if risky_sum > 1:  # clipping can push the total over 1; scale risky sleeves back
        for k in target:
            if k != "cash":
                target[k] /= risky_sum
        risky_sum = 1.0
    target["cash"] = 1.0 - risky_sum
    detail["cash"] = {"trend": None, "carry": None, "signal": None}
    return target, detail
