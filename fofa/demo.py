"""Synthetic ETF market for demos and tests. Returns are simulated, not real.

Uses the real universe file (tickers, sleeves, exposures, approximate launch dates) so the
pipeline runs exactly as in production. Sleeve and exposure returns have slowly drifting means,
so trend has a little genuine (synthetic) signal; fees drag on returns; distributions are
paid quarterly so yields can be measured. A stand-in look-through gives US equity funds a
noisy score that is mildly related to their exposure's drift.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .data.market import Market

SLEEVE_PARAMS = {  # annual mean, vol, distribution yield
    "us_equity": (0.08, 0.16, 0.015), "intl_equity": (0.06, 0.17, 0.028), "bonds": (0.03, 0.05, 0.035),
    "real_assets": (0.04, 0.15, 0.015), "cash": (0.018, 0.003, 0.018),
}
LAUNCH = {"XLRE": "2015-10-08", "XLC": "2018-06-19", "PDBC": "2014-11-07", "BNDX": "2013-06-04", "QUAL": "2013-07-16"}


def make_demo_market(universe: pd.DataFrame, seed: int = 4, start="2013-01-02", end="2026-10-30") -> Market:
    rng = np.random.default_rng(seed)
    days = pd.bdate_range(start, end)
    T = len(days)
    sleeves = list(SLEEVE_PARAMS)
    corr = np.array([[1, .8, -.2, .4, 0], [.8, 1, -.1, .45, 0], [-.2, -.1, 1, .1, .1], [.4, .45, .1, 1, 0], [0, 0, .1, 0, 1]])
    L = np.linalg.cholesky(corr)
    shocks = rng.standard_normal((T, 5)) @ L.T
    drift = np.zeros((T, 5))
    for t in range(1, T):  # slowly wandering expected returns -> some genuine trend
        drift[t] = drift[t - 1] * 0.998 + rng.normal(0, 0.0025, 5)
    fac = {}
    for j, s in enumerate(sleeves):
        mu, vol, _ = SLEEVE_PARAMS[s]
        fac[s] = (mu + drift[:, j] * (vol / 0.16)) / 252 + vol / np.sqrt(252) * shocks[:, j]
    exp_ret = {}
    for e, g in universe.groupby("exposure"):
        s = g["sleeve"].iloc[0]
        own_vol = 0.12 if e.startswith("US sector") else 0.05 if s in ("us_equity", "intl_equity") else 0.02
        if s == "cash":
            own_vol = 0.001
        d = np.cumsum(rng.normal(0, 0.0008, T)) * 0.5
        d = d - pd.Series(d).rolling(500, min_periods=1).mean().to_numpy()
        beta = rng.uniform(0.8, 1.2) if s not in ("cash",) else 1.0
        exp_ret[e] = beta * fac[s] + (d * own_vol / 0.05) / 252 + own_vol / np.sqrt(252) * rng.standard_normal(T)
    adj, close, vol_, div = {}, {}, {}, {}
    for t, row in universe.iterrows():
        mu, _, y = SLEEVE_PARAMS[row["sleeve"]]
        if row["exposure"] == "Gold":
            y = 0.0
        r = exp_ret[row["exposure"]] - row["expense_ratio"] / 100 / 252 + 0.002 / np.sqrt(252) * rng.standard_normal(T)
        tr = 100 * np.cumprod(1 + r)
        pr = np.empty(T)
        d = np.zeros(T)
        pr[0] = 100.0
        for k in range(1, T):
            pr[k] = pr[k - 1] * (1 + r[k] - y / 252)
            if days[k].month in (3, 6, 9, 12) and days[k].day >= 20 and days[k - 1].day < 20 and y > 0:
                d[k] = pr[k] * y / 4 * 0.98
        launch = pd.Timestamp(LAUNCH.get(t, start))
        mask = days < launch
        for arr in (tr, pr):
            arr[mask] = np.nan
        d[mask] = 0
        adj[t], close[t], div[t] = tr, pr, d
        vol_[t] = np.where(mask, np.nan, rng.lognormal(np.log(2e8 / 100 * (2 if row["expense_ratio"] < 0.1 else 1)), 0.4, T))
    f = lambda d: pd.DataFrame(d, index=days)  # noqa: E731
    return Market(adj=f(adj), close=f(close), volume=f(vol_), dividends=f(div))


class DemoLookThrough:
    def __init__(self, market: Market, universe: pd.DataFrame, seed: int = 3):
        self.m, self.u = market, universe
        self.rng = np.random.default_rng(seed)
        self.memo = {}

    def at(self, ticker, date):
        if not self.u.at[ticker, "lookthrough"]:
            return None
        key = (ticker, pd.Timestamp(date).to_period("Q"))
        if key not in self.memo:
            a = self.m.adj[ticker].loc[:date].dropna()
            if len(a) < 260:
                return None
            mom = a.iloc[-1] / a.iloc[-253] - 1
            comp = float(np.clip(1.5 * mom + self.rng.normal(0, 0.4), -2, 2))
            self.memo[key] = {"coverage": float(self.rng.uniform(0.6, 0.95)), "composite": comp,
                              "quality": comp * 0.5 + self.rng.normal(0, .3), "value": -comp * 0.3 + self.rng.normal(0, .3),
                              "momentum": comp * 0.8 + self.rng.normal(0, .3), "top": [], "usable": True,
                              "filing_date": str((pd.Timestamp(date) - pd.Timedelta(days=40)).date()), "score_date": str(pd.Timestamp(date).date())}
        return self.memo[key]
