"""Write the JSON the web front end reads."""
from __future__ import annotations

import json
import math
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from .config import SLEEVE_LABELS, SLEEVES


def _clean(x, nd=5):
    if isinstance(x, dict):
        return {str(k): _clean(v, nd) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_clean(v, nd) for v in x]
    if isinstance(x, (np.floating, float)):
        x = float(x)
        return None if not math.isfinite(x) else float(f"{x:.{nd}g}")
    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, (np.bool_,)):
        return bool(x)
    if isinstance(x, pd.Timestamp):
        return str(x.date())
    return x


def build_payload(universe, expense, cur, bt, meta, cfg, as_of) -> dict:
    sc = cur["scores"]
    funds = []
    for t, row in universe.iterrows():
        rec = {"t": t, "n": row["name"], "s": row["sleeve"], "e": row["exposure"], "er": float(expense.get(t, row["expense_ratio"])),
               "lt": bool(row["lookthrough"]), "available": t in sc.index}
        if t in sc.index:
            r = sc.loc[t]
            rec.update({"score": r["score"], "vol": r["vol"], "trend": r["trend"], "yield": r["yield"], "mom": r["mom_12_1"],
                        "addv": r["addv"], "z": {p: r[f"z_{p}"] for p in ("trend", "carry", "cost", "liquidity", "lookthrough")}})
        lt = cur["lookthrough"].get(t)
        if lt:
            rec["look"] = {k: lt.get(k) for k in ("coverage", "composite", "quality", "value", "momentum", "usable", "filing_date",
                                                   "score_date", "n_positions", "n_matched", "top")}
        funds.append(rec)
    profiles = {}
    for p, cp in cur["profiles"].items():
        w = cp["weights"]
        prof = {
            "policy": cp["policy"], "target": cp["target"], "detail": cp["detail"], "vol": cp["vol"],
            "weights": [{"t": t, "w": float(v), "rc": float(cp["rc"].get(t, 0.0))} for t, v in w.items()],
        }
        if bt:
            b = bt[p]
            r = b["returns"]
            prof["backtest"] = {
                "dates": [str(d.date()) for d in r.index],
                "port": r["port"].tolist(), "bench": r["bench"].tolist(), "port_nolt": r["port_nolt"].tolist(),
                "turnover": r["turnover"].tolist(),
                "alloc": b["alloc"][SLEEVES].sum(axis=1).tolist(), "sel": b["sel"][SLEEVES].sum(axis=1).tolist(),
                "sleeves": {s: b["sleeves"][s].tolist() for s in SLEEVES},
                "summary": b["summary"],
            }
        profiles[p] = prof
    return _clean({
        "meta": meta | {"generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"), "as_of": str(pd.Timestamp(as_of).date()),
                        "config": {k: cfg[k] for k in ("allocation", "signals", "lookthrough", "backtest", "benchmark")}},
        "sleeve_labels": SLEEVE_LABELS, "sleeves": SLEEVES, "cash_yield": cur["cash_yield"],
        "funds": funds, "profiles": profiles,
    })


def write_json(payload: dict, path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, separators=(",", ":")))
    return path
