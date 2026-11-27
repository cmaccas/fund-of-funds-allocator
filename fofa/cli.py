"""Command line entry point."""
from __future__ import annotations

import argparse
import os
import sys


def cmd_probe(args) -> None:
    """Check the SEC N-PORT data path for a few ETFs (used to verify data access in CI)."""
    from qscreen.data.edgar import EdgarClient

    from .data.nport import fetch_holdings, fund_ticker_map, list_filings

    client = EdgarClient(os.environ.get("SEC_USER_AGENT", ""), ".cache")
    m = fund_ticker_map(client).set_index("ticker")
    print(f"SEC fund ticker list: {len(m)} share classes")
    for t in args.tickers:
        if t not in m.index:
            print(f"{t}: not in SEC fund list (UIT / grantor trust?)")
            continue
        row = m.loc[t] if not isinstance(m.loc[t], type(m)) else m.loc[t].iloc[0]
        f = list_filings(client, row["seriesId"])
        print(f"{t}: CIK {row['cik']} series {row['seriesId']}: {len(f)} NPORT-P filings"
              + (f", {f.filing_date.min().date()} .. {f.filing_date.max().date()}" if len(f) else ""))
        if len(f):
            h = fetch_holdings(client, f.iloc[-1]["href"], f.iloc[-1]["accession"])
            p = h.positions
            print(f"   latest: report {h.report_date.date() if h.report_date is not None else None}, series {h.series_id}, "
                  f"{len(p)} positions, pct sum {p['pct'].sum():.1f}, tickers present {p['ticker'].notna().mean():.0%}")
            print("   top: " + "; ".join(f"{r.name} {r.ticker} {r.pct:.2f}" for r in p.nlargest(5, 'pct').itertuples()))


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="fofa")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("probe", help="check SEC N-PORT access for some ETFs")
    p.add_argument("tickers", nargs="*", default=["IVV", "XLK", "VTI", "SPY", "GLD"])
    p.set_defaults(func=cmd_probe)
    args = ap.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    sys.exit(main())
