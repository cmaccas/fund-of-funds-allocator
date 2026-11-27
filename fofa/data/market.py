"""ETF prices, distributions and expense ratios (yfinance)."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd


@dataclass
class Market:
    adj: pd.DataFrame        # total-return adjusted close, date x ticker
    close: pd.DataFrame      # unadjusted close (for yields)
    volume: pd.DataFrame
    dividends: pd.DataFrame  # cash distributions per share on ex-date


def download_market(tickers: list[str], start: str, cache_dir: str | Path = ".cache") -> Market:
    import yfinance as yf

    cache = Path(cache_dir) / "etf_market.pkl"
    if cache.exists():
        m: Market = pd.read_pickle(cache)
        if set(tickers) <= set(m.adj.columns) and (pd.Timestamp.today() - m.adj.index.max()).days <= 3:
            return m
    raw = yf.download(tickers, start=start, auto_adjust=False, actions=True, progress=False, group_by="column", threads=True)
    idx = pd.to_datetime(raw.index).tz_localize(None)
    pick = lambda k: raw[k].set_axis(idx).reindex(columns=tickers)  # noqa: E731
    m = Market(adj=pick("Adj Close"), close=pick("Close"), volume=pick("Volume"),
               dividends=pick("Dividends").fillna(0.0) if "Dividends" in raw.columns.get_level_values(0) else pick("Close") * 0)
    cache.parent.mkdir(parents=True, exist_ok=True)
    pd.to_pickle(m, cache)
    return m


def refresh_expense_ratios(universe: pd.DataFrame) -> tuple[pd.Series, int]:
    """Current net expense ratios (percent a year) from yfinance where available, else the
    universe file's value. A refreshed value is accepted only if it is plausible next to the
    file's (within 3x either way), which guards against unit changes in the data source.
    Using today's expense ratio for the whole history is a small, stated approximation."""
    import yfinance as yf

    out = universe["expense_ratio"].astype(float).copy()
    n = 0
    for t in universe.index:
        try:
            v = yf.Ticker(t).get_info().get("netExpenseRatio")
            v = float(v) if v is not None else None
        except Exception:
            v = None
        ref = out[t]
        if v is not None and v > 0 and ref / 3 <= v <= ref * 3:
            out[t] = v
            n += 1
    return out, n
