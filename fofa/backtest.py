"""Monthly walk-forward backtest for each risk profile, with Brinson attribution."""
from __future__ import annotations

import numpy as np
import pandas as pd

from qscreen.backtest import perf_stats
from qscreen.engine import forward_returns, rebalance_dates
from qscreen.risk import daily_returns, risk_contributions, shrunk_cov

from .allocate import allocate, representatives
from .config import SLEEVES
from .signals import fund_metrics, fund_scores, sleeve_tilts


def bench_sleeve_returns(r: pd.Series, benchmark: dict) -> dict:
    out = {}
    for s, comp in benchmark.items():
        w = pd.Series(comp, dtype=float)
        rr = r.reindex(w.index)
        ok = rr.notna()
        out[s] = float((rr[ok] * w[ok]).sum() / w[ok].sum()) if ok.any() else 0.0
    return out


def brinson(wp: dict, rp: dict, wb: dict, rb: dict) -> tuple[dict, dict]:
    """Brinson-Fachler by sleeve. Allocation: (wp - wb)(rb_s - rb). Selection (incl.
    interaction): wp (rp_s - rb_s). The two sum exactly to portfolio minus benchmark return."""
    rb_tot = sum(wb[s] * rb[s] for s in wb)
    alloc = {s: (wp.get(s, 0) - wb.get(s, 0)) * (rb[s] - rb_tot) for s in rb}
    sel = {s: wp.get(s, 0) * (rp.get(s, rb[s]) - rb[s]) for s in rb}
    return alloc, sel


class Engine:
    """Everything that doesn't depend on the profile, computed once per date."""

    def __init__(self, market, universe, expense, cfg, lookthrough=None):
        self.m, self.u, self.exp, self.cfg, self.lt = market, universe, expense, cfg, lookthrough

    def state(self, date, use_lookthrough=True):
        tickers = [t for t in self.u.index if t in self.m.adj.columns]
        met = fund_metrics(self.m, date, tickers)
        cash_yield = float(met.at["BIL", "yield"]) if "BIL" in met.index and pd.notna(met.at["BIL", "yield"]) else 0.0
        lt_detail, lt_scores = {}, {}
        if self.lt is not None:
            for t in self.u.index[self.u["lookthrough"]]:
                d = self.lt.at(t, date)
                if d:
                    lt_detail[t] = d
                    if d.get("usable"):
                        lt_scores[t] = d["composite"]
        w = dict(self.cfg["signals"]["fund"])
        if not use_lookthrough:
            w["lookthrough"] = 0.0
        sc = fund_scores(met, self.u, self.exp, cash_yield, lt_scores, w)
        return sc, cash_yield, lt_detail

    def portfolio(self, date, policy, sc, cash_yield, incumbents=(), prev=None):
        ac = self.cfg["allocation"]
        target, detail = sleeve_tilts(self.m, date, self.cfg["benchmark"], policy, ac["band"],
                                      self.cfg["signals"]["sleeve"], cash_yield)
        reps = representatives(sc, incumbents, ac.get("switch_hysteresis", 0.0))
        rets = daily_returns(self.m.adj, date, 252, list(reps.index))
        cov = shrunk_cov(rets)
        w = allocate(sc, cov, target, self.cfg, incumbents, prev, self.u["exposure"])
        return w, target, detail, cov


def run_profiles(engine: Engine, cfg: dict, progress=True) -> dict:
    m = engine.m
    dates = rebalance_dates(m.adj, cfg["backtest"]["start"], None)
    cost = cfg["backtest"]["cost_bps"] / 1e4
    profiles = cfg["profiles"]
    acc = {p: {"rows": [], "alloc": [], "sel": [], "sleeves": [], "prev": pd.Series(dtype=float), "prev_nl": pd.Series(dtype=float)} for p in profiles}
    sleeve_of = engine.u["sleeve"]
    for i in range(len(dates) - 1):
        d0, d1 = dates[i], dates[i + 1]
        sc, cy, _ = engine.state(d0, True)
        sc_nl, _, _ = engine.state(d0, False) if engine.lt is not None else (sc, cy, None)
        r = forward_returns(m.adj, d0, d1, list(engine.u.index))
        rb = bench_sleeve_returns(r, cfg["benchmark"])
        for p, policy in profiles.items():
            a = acc[p]
            w, target, _, _ = engine.portfolio(d0, policy, sc, cy, a["prev"].index, a["prev"])
            w_nl = w if sc_nl is sc else engine.portfolio(d0, policy, sc_nl, cy, a["prev_nl"].index, a["prev_nl"])[0]
            gross = float((w * r.reindex(w.index).fillna(0)).sum())
            gross_nl = float((w_nl * r.reindex(w_nl.index).fillna(0)).sum())
            to = 0.5 * float((w.reindex(w.index.union(a["prev"].index)).fillna(0) - a["prev"].reindex(w.index.union(a["prev"].index)).fillna(0)).abs().sum())
            to_nl = 0.5 * float((w_nl.reindex(w_nl.index.union(a["prev_nl"].index)).fillna(0) - a["prev_nl"].reindex(w_nl.index.union(a["prev_nl"].index)).fillna(0)).abs().sum())
            bench = sum(policy.get(s, 0) * rb[s] for s in SLEEVES)
            wp = w.groupby(sleeve_of.reindex(w.index)).sum().to_dict()
            rp = {s: float((w[sleeve_of.reindex(w.index) == s] * r.reindex(w.index).fillna(0)).sum() / wp[s]) for s in wp if wp[s] > 0}
            al, se = brinson(wp, rp, {s: policy.get(s, 0) for s in SLEEVES}, rb)
            a["rows"].append({"date": d1, "port": gross - 2 * to * cost, "port_gross": gross, "port_nolt": gross_nl - 2 * to_nl * cost,
                              "bench": bench, "cash": rb["cash"], "turnover": to, "n_funds": len(w)})
            a["alloc"].append({"date": d1, **al})
            a["sel"].append({"date": d1, **se})
            a["sleeves"].append({"date": d0, **{s: wp.get(s, 0.0) for s in SLEEVES}})
            grown = w * (1 + r.reindex(w.index).fillna(0))
            a["prev"] = grown / grown.sum()
            g2 = w_nl * (1 + r.reindex(w_nl.index).fillna(0))
            a["prev_nl"] = g2 / g2.sum()
        if progress and (i + 1) % 12 == 0:
            print(f"  backtest: {d1.date()} ({i + 1}/{len(dates) - 1})")
    out = {}
    for p in profiles:
        a = acc[p]
        res = pd.DataFrame(a["rows"]).set_index("date")
        al = pd.DataFrame(a["alloc"]).set_index("date")
        se = pd.DataFrame(a["sel"]).set_index("date")
        out[p] = {
            "returns": res,
            "alloc": al,
            "sel": se,
            "sleeves": pd.DataFrame(a["sleeves"]).set_index("date"),
            "summary": {
                "portfolio": perf_stats(res["port"], res["bench"], res["cash"]),
                "no_lookthrough": perf_stats(res["port_nolt"], res["bench"], res["cash"]),
                "benchmark": perf_stats(res["bench"], None, res["cash"]),
                "avg_turnover": float(res["turnover"].mean()),
                "avg_funds": float(res["n_funds"].mean()),
                "allocation_effect": float(al.sum(axis=1).mean() * 12),
                "selection_effect": float(se.sum(axis=1).mean() * 12),
                "by_sleeve": {s: {"allocation": float(al[s].mean() * 12), "selection": float(se[s].mean() * 12)} for s in SLEEVES},
            },
        }
    return out


def current(engine: Engine, cfg: dict, date) -> dict:
    """Latest recommended portfolios and the evidence behind them."""
    sc, cy, lt = engine.state(date, True)
    out = {"scores": sc, "cash_yield": cy, "lookthrough": lt, "profiles": {}}
    for p, policy in cfg["profiles"].items():
        w, target, detail, cov = engine.portfolio(date, policy, sc, cy)
        vol, rc = risk_contributions(w, cov.loc[w.index, w.index])
        out["profiles"][p] = {"weights": w, "target": target, "detail": detail, "vol": vol, "rc": rc, "policy": policy}
    return out
