"""v0.3 long-history price sources (all free, no key):

* OKX spot 4H klines   - /api/v5/market/history-candles (100/call, back to listing)
* Coinbase spot 1h     - /products/{id}/candles (300/call), resampled to 4h UTC
* Hyperliquid perp 4h  - candleSnapshot (latest 5000 candles only), fallback; PERP prices (basis vs spot)

Every loader returns a UTC-indexed OHLCV frame in USD(T) with volume in quote currency,
containing CLOSED candles only (the still-forming bar is dropped so reruns are idempotent).
"""
from __future__ import annotations

import logging
import time

import pandas as pd
import requests

log = logging.getLogger(__name__)
_last: dict[str, float] = {}
BAR = pd.Timedelta(hours=4)


def _throttle(host: str, gap: float):
    d = time.time() - _last.get(host, 0)
    if d < gap:
        time.sleep(gap - d)
    _last[host] = time.time()


def _get_json(url, params=None, host="x", gap=0.2, tries=6, method="GET", body=None):
    for a in range(tries):
        _throttle(host, gap)
        try:
            r = (requests.post(url, json=body, timeout=30) if method == "POST"
                 else requests.get(url, params=params, timeout=30, headers={"User-Agent": "markov-floor/0.3"}))
            if r.status_code == 429:
                time.sleep(3 * (a + 1))
                continue
            r.raise_for_status()
            js = r.json()
            if js is None:          # Hyperliquid returns null when throttled
                time.sleep(3 * (a + 1))
                continue
            return js
        except (requests.ConnectionError, requests.Timeout):
            time.sleep(2 * (a + 1))
    raise RuntimeError(f"{host}: too many failures for {url}")


def _frame(rows, cols) -> pd.DataFrame:
    df = pd.DataFrame(rows, columns=cols)
    df["time"] = pd.to_datetime(df["time"].astype("int64"), unit="ms", utc=True)
    df = df.drop_duplicates("time").set_index("time").sort_index()
    df = df[["open", "high", "low", "close", "volume"]].astype(float)
    return df[df.index + BAR <= pd.Timestamp.now(tz="UTC")]       # closed bars only


# ------------------------------------------------------------------ OKX spot
def fetch_okx(inst: str, since: pd.Timestamp | None = None, max_calls: int = 400) -> pd.DataFrame:
    """Walk backwards from now until `since` (or listing). Uses quote-currency volume."""
    url = "https://www.okx.com/api/v5/market/history-candles"
    rows, after = [], None
    stop_ms = int(since.timestamp() * 1000) if since is not None else 0
    for _ in range(max_calls):
        p = {"instId": inst, "bar": "4H", "limit": 100}
        if after:
            p["after"] = after
        js = _get_json(url, p, host="okx", gap=0.12)
        data = js.get("data") or []
        if js.get("code") not in ("0", 0):
            raise RuntimeError(f"OKX {inst}: {js.get('msg')}")
        if not data:
            break
        for d in data:
            if d[8] == "1":                                   # confirmed candles only
                rows.append([int(d[0]), d[1], d[2], d[3], d[4], d[7]])
        after = data[-1][0]
        if int(after) <= stop_ms:
            break
    return _frame(rows, ["time", "open", "high", "low", "close", "volume"])


# ------------------------------------------------------------------ Coinbase spot
def fetch_coinbase(product: str, since: pd.Timestamp | None = None, earliest: str = "2021-01-01") -> pd.DataFrame:
    url = f"https://api.exchange.coinbase.com/products/{product}/candles"
    end = pd.Timestamp.now(tz="UTC").floor("h")
    floor = since if since is not None else pd.Timestamp(earliest, tz="UTC")
    rows, empty = [], 0
    while end > floor:
        start = max(end - pd.Timedelta(hours=300), floor)
        js = _get_json(url, {"granularity": 3600, "start": start.isoformat(), "end": end.isoformat()},
                       host="cb", gap=0.15)
        if isinstance(js, dict):
            raise RuntimeError(f"Coinbase {product}: {js}")
        if not js:
            empty += 1
            if empty >= 3 and since is None:    # ~5 weeks of nothing: before listing
                break
        else:
            empty = 0
            rows += [[t * 1000, o, h, l, c, v * c] for t, l, h, o, c, v in js]
        end = start
    if not rows:
        return pd.DataFrame(columns=["open", "high", "low", "close", "volume"])
    h = pd.DataFrame(rows, columns=["time", "open", "high", "low", "close", "volume"])
    h["time"] = pd.to_datetime(h["time"], unit="ms", utc=True)
    h = h.drop_duplicates("time").set_index("time").sort_index().astype(float)
    agg = h.resample("4h", origin="epoch").agg({"open": "first", "high": "max", "low": "min", "close": "last",
                                                 "volume": "sum"}).dropna(subset=["close"])
    return agg[agg.index + BAR <= pd.Timestamp.now(tz="UTC").floor("h")]


# ------------------------------------------------------------------ Hyperliquid perp
def fetch_hyperliquid(coin: str, since: pd.Timestamp | None = None) -> pd.DataFrame:
    start = int((since or pd.Timestamp("2020-01-01", tz="UTC")).timestamp() * 1000)
    js = _get_json("https://api.hyperliquid.xyz/info", host="hl", gap=1.5, method="POST",
                   body={"type": "candleSnapshot", "req": {"coin": coin, "interval": "4h", "startTime": start,
                                                           "endTime": int(time.time() * 1000)}})
    rows = [[c["t"], c["o"], c["h"], c["l"], c["c"], float(c["v"]) * float(c["c"])] for c in js]
    df = _frame(rows, ["time", "open", "high", "low", "close", "volume"])
    if coin.startswith("k"):        # kBONK/kPEPE are quoted per 1000 tokens
        for c in ("open", "high", "low", "close"):
            df[c] = df[c] / 1000
    return df


FETCHERS = {"okx": fetch_okx, "coinbase": fetch_coinbase, "hyperliquid": fetch_hyperliquid}


def fetch_source(source: str, ticker: str, since: pd.Timestamp | None = None) -> pd.DataFrame:
    return FETCHERS[source](ticker, since)
