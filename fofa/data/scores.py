"""Stock scores published by the quantamental screener (point-in-time, monthly, keyed by CIK)."""
from __future__ import annotations

import io
from pathlib import Path

import pandas as pd


def load_score_history(url_or_path: str, cache_dir: str | Path = ".cache") -> pd.DataFrame:
    if url_or_path.startswith("http"):
        import requests

        cache = Path(cache_dir) / "score_history.csv.gz"
        r = requests.get(url_or_path, timeout=60)
        r.raise_for_status()
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_bytes(r.content)
        df = pd.read_csv(io.BytesIO(r.content), compression="gzip")
    else:
        df = pd.read_csv(url_or_path)
    df["date"] = pd.to_datetime(df["date"])
    return df
