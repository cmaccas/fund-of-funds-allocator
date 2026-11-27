# Fund-of-Funds Allocator

A multi-asset ETF allocator that works the way a fund-of-funds or OCIO portfolio manager does: a **policy portfolio**, **tactical tilts** between asset classes, **fund selection** among substitutes, and **Brinson attribution** to show which of those decisions earned the result. US stock funds are scored by **looking through to their holdings**: SEC N-PORT filings matched to the stock scores from the companion project, [quantamental-screener](https://github.com/cmaccas/quantamental-screener).

## How it decides

| Step | What it does |
|---|---|
| Policy | Three profiles (conservative, balanced, growth) set strategic weights for US equity, international equity, bonds, real assets and cash. The benchmark is that mix built from broad, cheap proxies. |
| Tactical tilts | Each sleeve can move up to 10 points from policy, based on its benchmark's trend (12-1 month return ÷ volatility) and carry (yield minus T-bills). Tilts are relative between sleeves; weight moves to cash when risky assets' average signal is negative. |
| Fund selection | 57 candidate ETFs grouped into exposures (e.g. IVV, VOO and SPY compete for "US large cap"). Funds are scored on trend, carry, cost, liquidity and, for US stock funds, look-through. The best fund per exposure is the candidate, with a small bonus for the incumbent to avoid churn. |
| Look-through | The latest N-PORT holdings filed before each rebalance, matched by company name to the screener's point-in-time stock scores and weight-averaged (used if at least half the fund's weight is covered). |
| Weighting | Mean-variance on active risk: starts from the policy proxies and penalises tracking error against them, so deviations from the core must be earned by the signals. Grinold alphas, Ledoit-Wolf covariance, turnover penalty. Caps: 25% per satellite (core may hold its policy weight), 8% per single-sector fund, at most 12 funds, at least 1% each. |
| Evidence | Monthly walk-forward backtest per profile, with and without look-through. Brinson-Fachler attribution splits active return into allocation and selection. |

## Quick start

```bash
pip install -e ".[dev]"
pytest
fofa demo                                  # simulated market, no network
python -m http.server -d web 8000          # open http://localhost:8000
SEC_USER_AGENT="Your Name you@example.com" fofa run   # live data
fofa probe IVV XLK                         # check SEC N-PORT access
```

`.github/workflows/refresh.yml` runs `fofa run` on the 3rd of each month (after the screener refreshes its scores) and commits the output. Netlify publishes `web/`. It needs the repo secret `SEC_USER_AGENT`.

## Limitations, stated plainly

* **Look-through starts in 2020.** Public N-PORT filings begin in late 2019, so the look-through signal only affects decisions from then. Before that, the with and without look-through backtests are identical.
* **Look-through coverage.** The screener scores S&P 500 members excluding financials and real estate, so financial, real estate and small-cap funds can't be looked through, and broad funds are scored on their large-cap, non-financial part.
* **Hindsight in the candidate list.** All 57 candidates still exist today and were picked knowing they became large, liquid funds. Funds launched during the test enter only after a year of price history.
* **Expense ratios are current values**, refreshed from yfinance where possible, and applied historically. ETF returns are already net of fees.
* **Grantor trusts and UITs** (SPY, GLD, IAU, DBC) don't file N-PORT; they're scored on fund-level signals only.
