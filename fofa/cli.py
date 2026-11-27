"""Command line entry point.

    fofa demo                  # synthetic market, no network
    fofa run                   # live: yfinance prices, SEC N-PORT holdings, stock-screener scores
    fofa probe IVV XLK         # check the SEC N-PORT data path
"""
from __future__ import annotations

import argparse
import os
import sys
import time

import pandas as pd

from .backtest import Engine, current, run_profiles
from .config import load_config, load_universe
from .export import build_payload, write_json


def _finish(engine, cfg, universe, expense, meta, out, no_backtest):
    bt = None if no_backtest else run_profiles(engine, cfg)
    as_of = engine.m.adj.dropna(how="all").index.max()
    cur = current(engine, cfg, as_of)
    payload = build_payload(universe, expense, cur, bt, meta, cfg, as_of)
    path = write_json(payload, out)
    print(f"Wrote {path} ({path.stat().st_size / 1e6:.2f} MB) as of {as_of.date()}")
    if bt:
        for p, b in bt.items():
            s = b["summary"]
            print(f"  {p}: CAGR {s['portfolio']['cagr']:.1%} vs policy {s['benchmark']['cagr']:.1%}, "
                  f"allocation {s['allocation_effect']:+.2%}/yr, selection {s['selection_effect']:+.2%}/yr, "
                  f"no look-through CAGR {s['no_lookthrough']['cagr']:.1%}")


def cmd_demo(args):
    from .demo import DemoLookThrough, make_demo_market

    cfg, universe = load_config(args.config), load_universe(args.universe)
    t0 = time.time()
    m = make_demo_market(universe)
    print(f"Synthetic ETF market: {m.adj.shape[1]} funds, {len(m.adj)} days ({time.time() - t0:.1f}s)")
    engine = Engine(m, universe, universe["expense_ratio"], cfg, DemoLookThrough(m, universe))
    meta = {"mode": "demo", "title": "Fund-of-Funds Allocator", "notes": [
        "DEMO DATA: prices, distributions and look-through scores are simulated. Fund names and tickers are real, their returns here are not.",
        "Run `fofa run` for live data: yfinance prices, SEC N-PORT holdings and the quantamental screener's stock scores."]}
    _finish(engine, cfg, universe, universe["expense_ratio"], meta, args.out, args.no_backtest)


def cmd_run(args):
    from qscreen.data.edgar import EdgarClient
    from qscreen.data.tickers import CIK_LOOKUP_URL, parse_cik_lookup

    from .data.market import download_market, refresh_expense_ratios
    from .data.nport import fetch_holdings, fund_ticker_map, list_filings
    from .data.scores import load_score_history
    from .lookthrough import HoldingsMatcher, LookThrough

    cfg, universe = load_config(args.config), load_universe(args.universe)
    dc = cfg["data"]
    ua = os.environ.get("SEC_USER_AGENT") or dc["sec_user_agent"]
    client = EdgarClient(ua, dc["cache_dir"])
    bench_tickers = {t for comp in cfg["benchmark"].values() for t in comp}
    tickers = sorted(set(universe.index) | bench_tickers)

    print("1/5 prices and distributions")
    m = download_market(tickers, dc["price_history_start"], dc["cache_dir"])
    missing = [t for t in tickers if m.adj[t].dropna().empty]
    if missing:
        print(f"  no price data: {missing}")
    print("2/5 expense ratios")
    expense, n = refresh_expense_ratios(universe)
    print(f"  refreshed {n} of {len(universe)} from yfinance; the rest use data/etf_universe.csv")

    print("3/5 stock scores and fund holdings (SEC N-PORT)")
    scores = load_score_history(cfg["lookthrough"]["scores_url"], dc["cache_dir"])
    print(f"  stock scores: {scores['date'].nunique()} dates, {scores['cik'].nunique()} companies")
    fmap = fund_ticker_map(client).drop_duplicates("ticker").set_index("ticker")
    filings = {}
    for t in universe.index[universe["lookthrough"]]:
        if t not in fmap.index:
            print(f"  {t}: not in SEC fund list, no look-through")
            continue
        try:
            filings[t] = list_filings(client, fmap.at[t, "seriesId"])
        except Exception as exc:
            print(f"  {t}: filing list failed ({exc})")
    print(f"  N-PORT filings found for {len(filings)} funds ({sum(len(f) for f in filings.values())} holdings snapshots)")
    try:
        sec_names = parse_cik_lookup(client.get_text(CIK_LOOKUP_URL, "cik-lookup-data.txt"))
    except Exception as exc:
        print(f"  (SEC name index unavailable: {exc}); matching holdings on screener names only")
        sec_names = {}
    matcher = HoldingsMatcher(scores, sec_names)
    load = lambda t, row: fetch_holdings(client, row["href"], row["accession"]).positions  # noqa: E731
    lt = LookThrough(filings, load, scores, matcher, cfg["lookthrough"]["min_coverage"])

    print("4/5 backtest (three profiles, with and without look-through)")
    engine = Engine(m, universe, expense, cfg, lt)
    meta = {"mode": "live", "title": "Fund-of-Funds Allocator", "notes": [
        "Prices and distributions: yfinance (total-return adjusted). Expense ratios: yfinance where available, else approximate values in data/etf_universe.csv.",
        "Holdings: SEC Form N-PORT public filings, used from the day after filing. Public N-PORT data starts in late 2019, so look-through only affects decisions from 2020.",
        "Stock scores: the quantamental screener's point-in-time scores (S&P 500 members, excluding financials and real estate).",
        "Universe: today's ETF list; all candidates launched before 2019 and are still trading, so fund closures are not a source of bias here, but hindsight in choosing well-known funds is.",
    ]}
    print("5/5 export")
    _finish(engine, cfg, universe, expense, meta, args.out, args.no_backtest)
    used = [v for v in lt.memo.values() if v.get("coverage") is not None]
    if used:
        cov = pd.Series([v["coverage"] for v in used])
        print(f"  look-through: {len(used)} fund-snapshots scored, median coverage {cov.median():.0%}, "
              f"{(cov >= cfg['lookthrough']['min_coverage']).mean():.0%} above the {cfg['lookthrough']['min_coverage']:.0%} minimum")


def cmd_probe(args) -> None:
    from qscreen.data.edgar import EdgarClient

    from .data.nport import fetch_holdings, fund_ticker_map, list_filings

    client = EdgarClient(os.environ.get("SEC_USER_AGENT", ""), ".cache")
    m = fund_ticker_map(client).drop_duplicates("ticker").set_index("ticker")
    print(f"SEC fund ticker list: {len(m)} share classes")
    for t in args.tickers:
        if t not in m.index:
            print(f"{t}: not in SEC fund list (UIT / grantor trust?)")
            continue
        row = m.loc[t]
        f = list_filings(client, row["seriesId"])
        print(f"{t}: CIK {row['cik']} series {row['seriesId']}: {len(f)} NPORT-P filings"
              + (f", {f.filing_date.min().date()} .. {f.filing_date.max().date()}" if len(f) else ""))
        if len(f):
            h = fetch_holdings(client, f.iloc[-1]["href"], f.iloc[-1]["accession"])
            p = h.positions
            print(f"   latest: report {h.report_date.date()}, {len(p)} positions, pct sum {p['pct'].sum():.1f}")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="fofa")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name, fn, help_ in (("demo", cmd_demo, "synthetic market, no network"), ("run", cmd_run, "live data")):
        p = sub.add_parser(name, help=help_)
        p.add_argument("--config", default="config.toml")
        p.add_argument("--universe", default="data/etf_universe.csv")
        p.add_argument("--out", default="web/data/allocator_output.json")
        p.add_argument("--no-backtest", action="store_true")
        p.set_defaults(func=fn)
    p = sub.add_parser("probe", help="check SEC N-PORT access for some ETFs")
    p.add_argument("tickers", nargs="*", default=["IVV", "XLK", "VTI", "SPY", "GLD"])
    p.set_defaults(func=cmd_probe)
    args = ap.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    sys.exit(main())
