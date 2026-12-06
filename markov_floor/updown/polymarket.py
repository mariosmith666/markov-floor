"""Read-only Polymarket client (public Gamma + CLOB endpoints). No keys, no signing, no order placement.

BTC Up/Down markets found via Gamma (2026-12-03): slugs `btc-updown-{5m,15m,1h,4h}-{window_start_unix}`.
Resolution: "Up" if the Chainlink BTC/USD 60s-TWAP stream at the end of the window >= the value at the start.
Fees (Gamma feeSchedule, taker only): 5m & 15m rate 0.05, 1h & 4h rate 0.01; fee = C * rate * (p(1-p))^exponent.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass
from datetime import datetime
from zoneinfo import ZoneInfo

import requests

GAMMA = "https://gamma-api.polymarket.com"
CLOB = "https://clob.polymarket.com"
DURATIONS = {"5m": 300, "15m": 900, "1h": 3600, "4h": 14400}
_last: dict[str, float] = {}


def _get(url, params=None, host="pm", gap=0.12, tries=5):
    for a in range(tries):
        d = time.time() - _last.get(host, 0)
        if d < gap:
            time.sleep(gap - d)
        _last[host] = time.time()
        try:
            r = requests.get(url, params=params, timeout=20, headers={"User-Agent": "markov-floor/updown-readonly"})
            if r.status_code == 429:
                time.sleep(2 * (a + 1))
                continue
            r.raise_for_status()
            return r.json()
        except (requests.ConnectionError, requests.Timeout):
            time.sleep(1 + a)
    raise RuntimeError(f"GET failed: {url}")


def fee_per_share(p: float, rate: float, exponent: float = 1.0) -> float:
    """Taker fee in USDC per share bought at price p (Polymarket docs: fee = C * rate * (p(1-p))^exponent)."""
    return rate * (p * (1 - p)) ** exponent


def window_start(duration: str, now: float | None = None) -> int:
    """Unix start of the window currently trading. 5m/15m/1h align to UTC; 4h aligns to US/Eastern midnight."""
    now = time.time() if now is None else now
    step = DURATIONS[duration]
    if duration != "4h":
        return int(now // step * step)
    et = datetime.fromtimestamp(now, ZoneInfo("America/New_York"))
    midnight = et.replace(hour=0, minute=0, second=0, microsecond=0).timestamp()
    return int(midnight + (now - midnight) // step * step)


def slug(duration: str, start: int) -> str:
    return f"btc-updown-{duration}-{start}"


@dataclass
class Market:
    slug: str
    duration: str
    start: int
    end: int
    up_token: str
    down_token: str
    fee_rate: float
    fee_exponent: float
    tick: float
    min_size: float
    restricted: bool
    closed: bool
    outcome: str | None          # "Up" / "Down" once resolved
    resolution_source: str

    @classmethod
    def from_gamma(cls, m: dict) -> "Market":
        dur = m["slug"].split("-")[2]
        toks = json.loads(m["clobTokenIds"])
        outs = json.loads(m["outcomes"])
        prices = json.loads(m.get("outcomePrices") or "[]")
        up_i = outs.index("Up")
        fs = m.get("feeSchedule") or {}
        outcome = None
        if m.get("closed") and prices and max(float(x) for x in prices) >= 0.99:
            outcome = outs[[float(x) for x in prices].index(max(float(x) for x in prices))]
        start = int(m["slug"].split("-")[-1])
        return cls(m["slug"], dur, start, start + DURATIONS[dur], toks[up_i], toks[1 - up_i],
                   float(fs.get("rate", 0.0)) if m.get("feesEnabled") else 0.0, float(fs.get("exponent", 1)),
                   float(m.get("orderPriceMinTickSize") or 0.01), float(m.get("orderMinSize") or 5),
                   bool(m.get("restricted")), bool(m.get("closed")), outcome, m.get("resolutionSource", ""))


def markets_by_slugs(slugs: list[str], closed: bool | None = None) -> list[Market]:
    out = []
    for i in range(0, len(slugs), 40):
        params = [("slug", s) for s in slugs[i:i + 40]] + [("limit", 100)]
        if closed is not None:
            params.append(("closed", str(closed).lower()))
        for m in _get(f"{GAMMA}/markets", params):
            try:
                out.append(Market.from_gamma(m))
            except (KeyError, ValueError):
                continue
    return out


def current_market(duration: str) -> Market | None:
    s = slug(duration, window_start(duration))
    ms = markets_by_slugs([s])
    return ms[0] if ms else None


def book(token_id: str) -> dict:
    """Order book for one outcome token: {'bids': [(price, size)...] desc, 'asks': [(price, size)...] asc}."""
    js = _get(f"{CLOB}/book", {"token_id": token_id}, host="clob", gap=0.05)
    bids = sorted(((float(x["price"]), float(x["size"])) for x in js.get("bids", [])), reverse=True)
    asks = sorted((float(x["price"]), float(x["size"])) for x in js.get("asks", []))
    return {"bids": bids, "asks": asks, "ts": time.time()}


def prices_history(token_id: str, start: int, end: int, fidelity: int = 1) -> list[tuple[int, float]]:
    js = _get(f"{CLOB}/prices-history", {"market": token_id, "startTs": start, "endTs": end, "fidelity": fidelity},
              host="clob", gap=0.08)
    return [(int(h["t"]), float(h["p"])) for h in js.get("history", [])]


def event_meta(slugs: list[str], closed: bool | None = None) -> dict[str, dict]:
    """Gamma event metadata per slug: {'priceToBeat': Chainlink start value, 'finalPrice': Chainlink end value}."""
    out = {}
    for i in range(0, len(slugs), 40):
        params = [("slug", s) for s in slugs[i:i + 40]] + [("limit", 100)]
        if closed is not None:
            params.append(("closed", str(closed).lower()))
        for e in _get(f"{GAMMA}/events", params):
            out[e["slug"]] = e.get("eventMetadata") or {}
    return out
