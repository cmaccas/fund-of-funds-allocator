"""Holdings look-through: score an equity ETF by the stocks it owns.

For a rebalance on date D: take the fund's latest N-PORT holdings filed before D, match each
position to a company the stock screener scored on its latest date on or before D, and average
the scores by portfolio weight over the matched part. `coverage` is the matched share of the
fund's equity weight; below the configured minimum the fund gets no look-through score.
"""
from __future__ import annotations

import pandas as pd

from qscreen.data.tickers import lookup_name, norm_name

PILLARS = ["composite", "quality", "value", "momentum"]


class HoldingsMatcher:
    """Maps N-PORT position names to SEC CIKs: first the screener's own company names, then
    every current and former name on file at the SEC (optional index)."""

    def __init__(self, scores: pd.DataFrame, sec_name_index: dict | None = None):
        known = scores.dropna(subset=["cik"]).drop_duplicates("cik")
        self.by_name = {norm_name(n): int(c) for n, c in zip(known["name"], known["cik"]) if isinstance(n, str)}
        self.ciks = set(known["cik"].astype(int))
        self.sec = sec_name_index or {}
        self.cache: dict[str, int | None] = {}

    def cik(self, name: str) -> int | None:
        if name in self.cache:
            return self.cache[name]
        hit = self.by_name.get(norm_name(name))
        if hit is None and self.sec:
            cands = [c for c in lookup_name(name, self.sec) if c in self.ciks]
            hit = cands[0] if len(cands) == 1 else None
        self.cache[name] = hit
        return hit


def score_holdings(positions: pd.DataFrame, scores_at: pd.DataFrame, matcher: HoldingsMatcher) -> dict:
    """positions: name, pct, asset_cat. scores_at: one date's scores indexed by CIK."""
    eq = positions[(positions["asset_cat"].isin(["EC", ""])) & (positions["pct"] > 0)].copy()
    if eq.empty:
        return {"coverage": 0.0}
    eq["cik"] = eq["name"].map(matcher.cik)
    total = eq["pct"].sum()
    m = eq.dropna(subset=["cik"])
    m = m[m["cik"].astype(int).isin(scores_at.index)]
    out = {"coverage": float(m["pct"].sum() / total) if total else 0.0, "n_positions": int(len(eq)), "n_matched": int(len(m))}
    if m.empty:
        return out
    s = scores_at.loc[m["cik"].astype(int), PILLARS].to_numpy()
    w = m["pct"].to_numpy()[:, None]
    for j, p in enumerate(PILLARS):
        col = s[:, j]
        ok = ~pd.isna(col)
        out[p] = float((col[ok] * w[ok, 0]).sum() / w[ok, 0].sum()) if ok.any() else None
    top = m.nlargest(10, "pct")
    sa = scores_at.loc[top["cik"].astype(int)]
    out["top"] = [{"name": n, "pct": float(p), "ticker": sa.iloc[i]["ticker"], "composite": float(sa.iloc[i]["composite"])}
                  for i, (n, p) in enumerate(zip(top["name"], top["pct"]))]
    return out


class LookThrough:
    """Point-in-time look-through scores for a set of funds.

    filings: {ticker: DataFrame[accession, filing_date, href]}
    load: callable(ticker, row) -> positions DataFrame (cached by the caller)
    """

    def __init__(self, filings: dict, load, scores: pd.DataFrame, matcher: HoldingsMatcher, min_coverage: float):
        self.filings, self.load, self.matcher, self.min_cov = filings, load, matcher, min_coverage
        sc = scores.dropna(subset=["cik"]).copy()
        sc["cik"] = sc["cik"].astype(int)
        self.score_dates = sorted(sc["date"].unique())
        self.by_date = {d: g.drop_duplicates("cik").set_index("cik") for d, g in sc.groupby("date")}
        self.memo: dict = {}

    def at(self, ticker: str, date: pd.Timestamp) -> dict | None:
        f = self.filings.get(ticker)
        if f is None or f.empty:
            return None
        f = f[f["filing_date"] < pd.Timestamp(date)]
        sd = [d for d in self.score_dates if d <= pd.Timestamp(date)]
        if f.empty or not sd:
            return None
        row, sdate = f.iloc[-1], sd[-1]
        key = (ticker, row["accession"], sdate)
        if key not in self.memo:
            try:
                pos = self.load(ticker, row)
                res = score_holdings(pos, self.by_date[sdate], self.matcher)
            except Exception as exc:  # one bad filing shouldn't stop the run
                res = {"coverage": 0.0, "error": str(exc)[:200]}
            res["filing_date"] = str(row["filing_date"].date())
            res["score_date"] = str(pd.Timestamp(sdate).date())
            self.memo[key] = res
        res = self.memo[key]
        usable = res.get("coverage", 0) >= self.min_cov and res.get("composite") is not None
        return {**res, "usable": bool(usable)}
