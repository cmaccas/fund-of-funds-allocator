"""Configuration loading."""
from __future__ import annotations

import tomllib
from pathlib import Path

import pandas as pd

SLEEVES = ["us_equity", "intl_equity", "bonds", "real_assets", "cash"]
SLEEVE_LABELS = {"us_equity": "US equity", "intl_equity": "International equity", "bonds": "Bonds",
                 "real_assets": "Real assets", "cash": "Cash"}


def load_config(path: str | Path = "config.toml") -> dict:
    with open(path, "rb") as f:
        cfg = tomllib.load(f)
    for name, w in cfg["profiles"].items():
        tot = sum(w.get(s, 0.0) for s in SLEEVES)
        if abs(tot - 1) > 1e-6:
            raise ValueError(f"profile {name}: sleeve weights sum to {tot}, not 1")
    return cfg


def load_universe(path: str | Path = "data/etf_universe.csv") -> pd.DataFrame:
    u = pd.read_csv(path, comment="#")
    u["ticker"] = u["ticker"].str.upper()
    u["lookthrough"] = u["lookthrough"].astype(bool)
    bad = set(u["sleeve"]) - set(SLEEVES)
    if bad:
        raise ValueError(f"unknown sleeves in universe: {bad}")
    return u.set_index("ticker")
