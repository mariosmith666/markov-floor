"""Free 1-minute BTC-USD candles from Coinbase Exchange's public API, cached and extended incrementally."""
from __future__ import annotations

import logging
import time
from pathlib import Path

import pandas as pd
import requests

log = logging.getLogger(__name__)
URL = "https://api.exchange.coinbase.com/products/BTC-USD/candles"
_last = [0.0]


def _get(params, tries=6):
    for a in range(tries):
        d = time.time() - _last[0]
        if d < 0.13:
            time.sleep(0.13 - d)
        _last[0] = time.time()
        try:
            r = requests.get(URL, params=params, timeout=30, headers={"User-Agent": "markov-floor/updown"})
            if r.status_code == 429:
                time.sleep(2 * (a + 1))
                continue
            r.raise_for_status()
            return r.json()
        except (requests.ConnectionError, requests.Timeout):
            time.sleep(2 * (a + 1))
    raise RuntimeError("coinbase candles: too many failures")


def fetch_range(start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    rows, cur = [], start
    while cur < end:
        nxt = min(cur + pd.Timedelta(minutes=300), end)
        js = _get({"granularity": 60, "start": cur.isoformat(), "end": nxt.isoformat()})
        rows += js
        cur = nxt
    if not rows:
        return pd.DataFrame(columns=["open", "high", "low", "close", "volume"])
    df = pd.DataFrame(rows, columns=["t", "low", "high", "open", "close", "volume"])
    df["time"] = pd.to_datetime(df["t"], unit="s", utc=True)
    df = df.drop(columns="t").drop_duplicates("time").set_index("time").sort_index()
    df = df[["open", "high", "low", "close", "volume"]].astype(float)
    return df[df.index + pd.Timedelta(minutes=1) <= pd.Timestamp.now(tz="UTC")]   # closed minutes only


def load_btc_1m(path: Path, days: int = 456, refresh: bool = True) -> pd.DataFrame:
    path.parent.mkdir(parents=True, exist_ok=True)
    now = pd.Timestamp.now(tz="UTC").floor("min")
    old = None
    if path.exists():
        old = pd.read_parquet(path) if path.suffix == ".parquet" else pd.read_csv(path, index_col=0, parse_dates=True)
        old.index = pd.to_datetime(old.index, utc=True)
    if old is not None and not refresh:
        return old
    start = now - pd.Timedelta(days=days) if old is None else old.index[-1] - pd.Timedelta(minutes=5)
    new = fetch_range(start, now)
    df = new if old is None else pd.concat([old[~old.index.isin(new.index)], new]).sort_index()
    df.to_csv(path) if path.suffix == ".csv" else df.to_parquet(path)
    return df
