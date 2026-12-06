"""Price data: GeckoTerminal OHLCV (primary) and CoinGecko daily (fallback), cached to disk as CSV."""
from __future__ import annotations

import logging
import time
from pathlib import Path

import pandas as pd
import requests

from .config import resolve

log = logging.getLogger(__name__)

GT_BASE = "https://api.geckoterminal.com/api/v2"
CG_BASE = "https://api.coingecko.com/api/v3"
UA = {"Accept": "application/json", "User-Agent": "markov-floor/0.1"}
_last_call: dict[str, float] = {}


def _get(url: str, params: dict | None = None, host: str = "gt", min_gap: float = 2.2, retries: int = 5) -> dict:
    """GET with simple client-side rate limiting and 429 backoff (GT free tier ~30 req/min)."""
    for attempt in range(retries):
        gap = time.time() - _last_call.get(host, 0)
        if gap < min_gap:
            time.sleep(min_gap - gap)
        _last_call[host] = time.time()
        r = requests.get(url, params=params, headers=UA, timeout=30)
        if r.status_code == 429:
            wait = 15 * (attempt + 1)
            log.warning("rate limited by %s, sleeping %ss", host, wait)
            time.sleep(wait)
            continue
        r.raise_for_status()
        return r.json()
    raise RuntimeError(f"rate limited too many times: {url}")


def fetch_geckoterminal(pool: str, timeframe: str = "hour", aggregate: int = 4, max_pages: int = 3,
                        expected_base_mint: str | None = None, token: str = "base") -> pd.DataFrame:
    """OHLCV in USD for one side of a pool. token="quote" prices the pool's quote token (e.g. SOL in WIF/SOL);
    GeckoTerminal then reports the requested token as meta.base, which we check against the expected mint."""
    rows: list[list[float]] = []
    before = None
    for _ in range(max_pages):
        params = {"aggregate": aggregate, "limit": 1000, "currency": "usd", "token": token}
        if before:
            params["before_timestamp"] = before
        try:
            js = _get(f"{GT_BASE}/networks/solana/pools/{pool}/ohlcv/{timeframe}", params)
        except requests.HTTPError as e:
            # free tier refuses deep history (401); keep the pages we already have
            if rows and e.response is not None and e.response.status_code in (401, 403):
                log.warning("GeckoTerminal history limit reached for %s; keeping %d bars", pool, len(rows))
                break
            raise
        if expected_base_mint:
            base = js.get("meta", {}).get("base", {}).get("address")
            if base and base != expected_base_mint:
                raise ValueError(f"pool {pool} base token {base} != expected {expected_base_mint}")
        batch = js["data"]["attributes"]["ohlcv_list"]
        if not batch:
            break
        rows.extend(batch)
        before = min(b[0] for b in batch)
        if len(batch) < 1000:
            break
    df = pd.DataFrame(rows, columns=["ts", "open", "high", "low", "close", "volume"])
    df["time"] = pd.to_datetime(df["ts"], unit="s", utc=True)
    df = df.drop(columns="ts").drop_duplicates("time").set_index("time").sort_index()
    return df.astype(float)


def fetch_coingecko(coin_id: str, days: int = 365) -> pd.DataFrame:
    js = _get(f"{CG_BASE}/coins/{coin_id}/market_chart",
              {"vs_currency": "usd", "days": days, "interval": "daily"}, host="cg", min_gap=6)
    px = pd.DataFrame(js["prices"], columns=["ms", "close"])
    vol = pd.DataFrame(js["total_volumes"], columns=["ms", "volume"])
    df = px.merge(vol, on="ms")
    df["time"] = pd.to_datetime(df["ms"], unit="ms", utc=True)
    df = df.drop(columns="ms").drop_duplicates("time").set_index("time").sort_index()
    for c in ("open", "high", "low"):
        df[c] = df["close"]  # daily close only
    return df[["open", "high", "low", "close", "volume"]].astype(float)


def load_prices(cfg: dict, symbol: str, refresh: bool = False) -> pd.DataFrame:
    """Return cached OHLCV for symbol, fetching if missing/stale. Falls back to CoinGecko on GT errors."""
    dcfg = cfg["data"]
    tok = cfg["tokens"][symbol]
    if tok.get("source") in ("okx", "coinbase", "hyperliquid"):
        return load_prices_v3(cfg, symbol, refresh)
    cache_dir = resolve(cfg, dcfg.get("cache_dir", "data"))
    cache_dir.mkdir(parents=True, exist_ok=True)
    src = dcfg.get("source", "geckoterminal")
    tag = f"{dcfg.get('timeframe','hour')}{dcfg.get('aggregate',4)}" if src == "geckoterminal" else "daily"
    path = cache_dir / f"{symbol}_{src}_{tag}.csv"
    ttl = float(dcfg.get("cache_ttl_hours", 6)) * 3600
    if path.exists() and not refresh and (time.time() - path.stat().st_mtime) < ttl:
        return _read(path)
    try:
        if src == "geckoterminal" and tok.get("pool"):
            df = fetch_geckoterminal(tok["pool"], dcfg.get("timeframe", "hour"), int(dcfg.get("aggregate", 4)),
                                     int(dcfg.get("max_pages", 3)), tok.get("mint"), tok.get("pool_token", "base"))
        else:
            df = fetch_coingecko(tok["coingecko_id"])
    except Exception as e:  # network / rate limit / bad pool
        if path.exists():
            log.warning("%s fetch failed (%s); using stale cache", symbol, e)
            return _read(path)
        if src == "geckoterminal" and tok.get("coingecko_id"):
            log.warning("%s GeckoTerminal failed (%s); falling back to CoinGecko daily", symbol, e)
            df = fetch_coingecko(tok["coingecko_id"])
            path = cache_dir / f"{symbol}_coingecko_daily.csv"
        else:
            raise
    df.to_csv(path)
    return df


def _read(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, index_col=0)
    df.index = pd.to_datetime(df.index, utc=True)
    return df.astype(float)


def bars_per_year(index: pd.DatetimeIndex) -> float:
    step = pd.Series(index).diff().median()
    return pd.Timedelta(days=365) / step if pd.notna(step) and step.total_seconds() > 0 else 365.0


# ---------------------------------------------------------------- v0.2 extras
HL_URL = "https://api.hyperliquid.xyz/info"
HL_GAP_S = 3.0      # seconds between Hyperliquid calls (its per-IP weight budget is small for fundingHistory)


def fetch_hyperliquid_funding(coin: str, start_ms: int) -> pd.DataFrame:
    """Hourly funding history from Hyperliquid's free public info API (no key). Paginates 500 rows per call."""
    rows, cur = [], int(start_ms)
    for _ in range(60):
        for attempt in range(8):
            gap = time.time() - _last_call.get("hl", 0)
            if gap < HL_GAP_S:
                time.sleep(HL_GAP_S - gap)
            _last_call["hl"] = time.time()
            r = requests.post(HL_URL, json={"type": "fundingHistory", "coin": coin, "startTime": cur}, timeout=30)
            js = r.json() if r.status_code == 200 else None
            if isinstance(js, list):
                break
            time.sleep(10 * (attempt + 1))   # HL returns null / 429 when throttled
        else:
            raise RuntimeError(f"hyperliquid funding unavailable for {coin}")
        if not js:
            break
        rows.extend(js)
        last = max(int(x["time"]) for x in js)
        if len(js) < 500 or last <= cur:
            break
        cur = last + 1
    df = pd.DataFrame({"time": pd.to_datetime([int(x["time"]) for x in rows], unit="ms", utc=True),
                       "funding": [float(x["fundingRate"]) for x in rows]})
    return df.drop_duplicates("time").set_index("time").sort_index()


def fetch_kucoin_funding(contract: str, start_ms: int) -> pd.DataFrame:
    """8-hourly funding history from KuCoin Futures' free public API (no key). 100 prints per call, newest first."""
    url = "https://api-futures.kucoin.com/api/v1/contract/funding-rates"
    to, rows = int(time.time() * 1000), []
    for _ in range(200):
        js = _get(url, {"symbol": contract, "from": int(start_ms), "to": to}, host="kucoin", min_gap=0.35)
        data = js.get("data") or []
        if not data:
            break
        rows += [(int(d["timepoint"]), float(d["fundingRate"])) for d in data]
        oldest = min(int(d["timepoint"]) for d in data)
        if len(data) < 100 or oldest <= start_ms:
            break
        to = oldest - 1
    df = pd.DataFrame(rows, columns=["ms", "funding"])
    df["time"] = pd.to_datetime(df["ms"], unit="ms", utc=True)
    return df.drop(columns="ms").drop_duplicates("time").set_index("time").sort_index()


def _funding_spec(cfg: dict, symbol: str):
    tok = cfg["tokens"][symbol]
    if tok.get("funding_symbol"):
        return "kucoin", tok["funding_symbol"]
    if tok.get("hl_coin") and cfg["data"].get("funding_source", "kucoin") == "hyperliquid":
        return "hl", tok["hl_coin"]
    return None, None


def load_funding(cfg: dict, symbol: str, start: pd.Timestamp, refresh: bool = False) -> pd.DataFrame | None:
    """Cached funding for symbol (None if the token has no free funding source configured).
    Source: KuCoin Futures (8h, long free history) or Hyperliquid (1h, heavily rate-limited).
    The cache is extended incrementally from its last print, so routine refreshes cost one or two calls."""
    src, contract = _funding_spec(cfg, symbol)
    if not src:
        return None
    path = resolve(cfg, cfg["data"].get("cache_dir", "data")) / f"{symbol}_funding_{src}.csv"
    ttl = float(cfg["data"].get("cache_ttl_hours", 1)) * 3600
    old = _read(path) if path.exists() else None
    if old is not None and (not refresh or (time.time() - path.stat().st_mtime) < ttl):
        return old
    try:
        since = old.index[-1] + pd.Timedelta(milliseconds=1) if old is not None else start
        fetch = fetch_kucoin_funding if src == "kucoin" else fetch_hyperliquid_funding
        new = fetch(contract, int(since.timestamp() * 1000))
    except Exception as e:
        if old is not None:
            log.warning("%s funding update failed (%s); using cache", symbol, e)
            return old
        log.warning("%s funding unavailable (%s); continuing without it", symbol, e)
        return None
    df = new if old is None else pd.concat([old, new[~new.index.isin(old.index)]]).sort_index()
    df.to_csv(path)
    return df


def load_funding_cached(cfg: dict, symbol: str) -> pd.DataFrame | None:
    """Funding from the local cache only (no network): research runs must not hammer rate-limited APIs."""
    src, _ = _funding_spec(cfg, symbol)
    if not src:
        return None
    path = resolve(cfg, cfg["data"].get("cache_dir", "data")) / f"{symbol}_funding_{src}.csv"
    return _read(path) if path.exists() else None


def fetch_token_liquidity(cfg: dict, symbols: list[str]) -> dict[str, dict]:
    """Token-level on-chain liquidity (sum of pool reserves, 24h volume, price) for many mints in one call."""
    out = {s: {"reserve_usd": float("nan"), "volume_24h_usd": float("nan"), "price_usd": float("nan")} for s in symbols}
    mints = {cfg["tokens"][s]["mint"]: s for s in symbols}
    keys = list(mints)
    for i in range(0, len(keys), 30):
        try:
            js = _get(f"{GT_BASE}/networks/solana/tokens/multi/{','.join(keys[i:i + 30])}")
        except Exception as e:
            log.warning("token liquidity fetch failed: %s", e)
            continue
        for t in js.get("data", []):
            a = t["attributes"]
            s = mints.get(a["address"])
            if s:
                out[s] = {"reserve_usd": float(a.get("total_reserve_in_usd") or "nan"),
                          "volume_24h_usd": float((a.get("volume_usd") or {}).get("h24") or "nan"),
                          "price_usd": float(a.get("price_usd") or "nan")}
    return out


def fetch_pool_info(cfg: dict, symbol: str) -> dict:
    """Current pool liquidity snapshot from GeckoTerminal (reserve USD, 24h volume). No free history exists."""
    pool = cfg["tokens"][symbol].get("trade_pool") or cfg["tokens"][symbol].get("pool")
    try:
        a = _get(f"{GT_BASE}/networks/solana/pools/{pool}")["data"]["attributes"]
        return {"pool": pool, "reserve_usd": float(a.get("reserve_in_usd") or 0),
                "volume_24h_usd": float((a.get("volume_usd") or {}).get("h24") or 0)}
    except Exception as e:
        log.warning("%s pool info failed: %s", symbol, e)
        return {"pool": pool, "reserve_usd": float("nan"), "volume_24h_usd": float("nan")}


# ---------------------------------------------------------------- v0.3 long-history sources
def load_prices_v3(cfg: dict, symbol: str, refresh: bool = False) -> pd.DataFrame:
    """Incrementally cached 4h OHLCV from the token's configured exchange source (closed bars only)."""
    from .sources import fetch_source

    tok = cfg["tokens"][symbol]
    src, ticker = tok["source"], tok["ticker"]
    path = resolve(cfg, cfg["data"].get("cache_dir", "data")) / f"{symbol}_{src}_4h.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    ttl = float(cfg["data"].get("cache_ttl_hours", 1)) * 3600
    old = _read(path) if path.exists() else None
    if old is not None and not refresh and (time.time() - path.stat().st_mtime) < ttl:
        return old
    try:
        since = old.index[-1] - pd.Timedelta(hours=8) if old is not None and len(old) else None
        new = fetch_source(src, ticker, since)
    except Exception as e:
        if old is not None:
            log.warning("%s update failed (%s); using cache", symbol, e)
            return old
        raise
    df = new if old is None else pd.concat([old[~old.index.isin(new.index)], new]).sort_index()
    df.to_csv(path)
    return df
