"""Unattended READ-ONLY recorder for Polymarket BTC Up/Down order books and trade prints.

Public CLOB websocket "market" channel (book / price_change / last_trade_price), REST /book fallback while the socket
is down and a REST resync every 60s. No wallet, no keys, no orders.

Output (data/updown/rec/, gitignored):
  YYYYMMDD/HH.jsonl  (previous hours gzip'd to HH.jsonl.gz)  one JSON object per line:
    {"k":"s","t":ms,"a":asset,"b":[[p,sz]..top30 bids desc],"x":[[p,sz]..top30 asks asc],"src":"ws"|"rest"}  1/s per token
    {"k":"tr","t":ms,"a":asset,"p":price,"s":size,"side":"BUY"|"SELL","h":tx}   every trade print (ws last_trade_price)
    {"k":"rs","t":ms,"a":asset,"drift":n_levels_differing}                        REST resync check
  markets.jsonl  market metadata (slug, duration, start, end, tokens, fee rate, tick, min size, condition id)
  gaps.csv       start_ms,end_ms,reason   (socket down, stalls, box suspends)
  status.json    heartbeat every 5s
"""
from __future__ import annotations

import asyncio
import gzip
import json
import logging
import os
import shutil
import time
from pathlib import Path

import requests
import websockets

from .polymarket import CLOB, DURATIONS, GAMMA, window_start

WS_URL = "wss://ws-subscriptions-clob.polymarket.com/ws/market"
log = logging.getLogger("recorder")
DEPTH = 30


def now_ms() -> int:
    return int(time.time() * 1000)


class Book:
    __slots__ = ("bids", "asks", "t", "src")

    def __init__(self):
        self.bids: dict[float, float] = {}
        self.asks: dict[float, float] = {}
        self.t = 0
        self.src = "ws"

    def replace(self, bids, asks, src="ws"):
        self.bids = {float(x["price"]): float(x["size"]) for x in bids if float(x["size"]) > 0}
        self.asks = {float(x["price"]): float(x["size"]) for x in asks if float(x["size"]) > 0}
        self.t, self.src = now_ms(), src

    def set(self, side: str, price: float, size: float):
        d = self.bids if side == "BUY" else self.asks
        if size <= 0:
            d.pop(price, None)
        else:
            d[price] = size
        self.t = now_ms()

    def top(self):
        b = sorted(self.bids.items(), reverse=True)[:DEPTH]
        a = sorted(self.asks.items())[:DEPTH]
        return [[p, round(s, 2)] for p, s in b], [[p, round(s, 2)] for p, s in a]


class Writer:
    def __init__(self, root: Path):
        self.root = root
        self.cur_key = None
        self.fh = None
        self.n = 0

    def _path(self, key):
        return self.root / key[:8] / f"{key[8:]}.jsonl"

    def write(self, obj: dict):
        key = time.strftime("%Y%m%d%H", time.gmtime())
        if key != self.cur_key:
            old = self._path(self.cur_key) if self.cur_key else None
            if self.fh:
                self.fh.close()
            p = self._path(key)
            p.parent.mkdir(parents=True, exist_ok=True)
            self.fh = open(p, "a", buffering=1 << 16)
            self.cur_key = key
            if old and old.exists():
                with open(old, "rb") as fi, gzip.open(str(old) + ".gz", "wb") as fo:
                    shutil.copyfileobj(fi, fo)
                old.unlink()
        self.fh.write(json.dumps(obj, separators=(",", ":")) + "\n")
        self.n += 1

    def flush(self):
        if self.fh:
            self.fh.flush()


def gamma_markets(slugs):
    r = requests.get(f"{GAMMA}/markets", params=[("slug", s) for s in slugs] + [("limit", 100)], timeout=15)
    r.raise_for_status()
    out = []
    for m in r.json():
        try:
            toks, outs = json.loads(m["clobTokenIds"]), json.loads(m["outcomes"])
            ui = outs.index("Up")
            dur = m["slug"].split("-")[2]
            st = int(m["slug"].split("-")[-1])
            fs = m.get("feeSchedule") or {}
            out.append({"slug": m["slug"], "duration": dur, "start": st, "end": st + DURATIONS[dur],
                        "up": toks[ui], "down": toks[1 - ui], "condition": m.get("conditionId"),
                        "fee_rate": float(fs.get("rate", 0)) if m.get("feesEnabled") else 0.0,
                        "fee_exponent": float(fs.get("exponent", 1)),
                        "tick": float(m.get("orderPriceMinTickSize") or 0.01), "min_size": float(m.get("orderMinSize") or 5)})
        except (KeyError, ValueError):
            continue
    return out


class Recorder:
    def __init__(self, root: Path, durations=("5m", "15m", "1h")):
        self.root = root
        root.mkdir(parents=True, exist_ok=True)
        self.durations = durations
        self.w = Writer(root)
        self.books: dict[str, Book] = {}
        self.markets: dict[str, dict] = {}       # slug -> meta
        self.known_slugs = set()
        mp = root / "markets.jsonl"
        if mp.exists():
            for line in mp.read_text().splitlines():
                try:
                    self.known_slugs.add(json.loads(line)["slug"])
                except Exception:
                    pass
        self.connected = False
        self.last_msg = 0.0
        self.gap_start: int | None = None
        self.n_trades = 0
        self.reconnects = 0
        self.want_resub = asyncio.Event()

    # ---------------- market set
    def wanted_slugs(self, t=None):
        t = t or time.time()
        out = []
        for d in self.durations:
            step = DURATIONS[d]
            ws0 = window_start(d, t)
            for k in (-1, 0, 1, 2):              # previous (for post-fill marks), current, next two
                st = ws0 + k * step
                if k == -1 and t > st + step + 90:
                    continue
                out.append(f"btc-updown-{d}-{st}")
        return out

    def refresh_markets(self):
        want = self.wanted_slugs()
        missing = [s for s in want if s not in self.markets]
        if missing:
            for m in gamma_markets(missing):
                self.markets[m["slug"]] = m
                if m["slug"] not in self.known_slugs:
                    with open(self.root / "markets.jsonl", "a") as f:
                        f.write(json.dumps(m) + "\n")
                    self.known_slugs.add(m["slug"])
        keep = set(want)
        for s in list(self.markets):
            if s not in keep:
                del self.markets[s]

    def assets(self):
        a = []
        for m in self.markets.values():
            a += [m["up"], m["down"]]
        return sorted(a)

    # ---------------- gaps
    def gap_open(self, reason):
        if self.gap_start is None:
            self.gap_start = now_ms()
            self.gap_reason = reason

    def gap_close(self):
        if self.gap_start is not None:
            with open(self.root / "gaps.csv", "a") as f:
                if f.tell() == 0:
                    f.write("start_ms,end_ms,seconds,reason\n")
                e = now_ms()
                f.write(f"{self.gap_start},{e},{(e - self.gap_start) / 1000:.1f},{self.gap_reason}\n")
            self.gap_start = None

    def log_gap(self, s_ms, e_ms, reason):
        with open(self.root / "gaps.csv", "a") as f:
            if f.tell() == 0:
                f.write("start_ms,end_ms,seconds,reason\n")
            f.write(f"{s_ms},{e_ms},{(e_ms - s_ms) / 1000:.1f},{reason}\n")

    # ---------------- websocket
    def handle(self, e: dict):
        et = e.get("event_type")
        if et == "book":
            b = self.books.setdefault(e["asset_id"], Book())
            b.replace(e.get("bids", []), e.get("asks", []), "ws")
        elif et == "price_change":
            for c in e.get("price_changes", []):
                b = self.books.get(c["asset_id"])
                if b is not None:
                    b.set(c["side"], float(c["price"]), float(c["size"]))
        elif et == "last_trade_price":
            self.n_trades += 1
            self.w.write({"k": "tr", "t": int(e.get("timestamp") or now_ms()), "rt": now_ms(), "a": e["asset_id"],
                          "p": float(e["price"]), "s": float(e["size"]), "side": e.get("side"),
                          "h": e.get("transaction_hash")})
        elif et == "tick_size_change":
            self.w.write({"k": "tick", "t": now_ms(), "a": e.get("asset_id"), "new": e.get("new_tick_size")})

    async def ws_loop(self):
        backoff = 1
        while True:
            assets = self.assets()
            if not assets:
                await asyncio.sleep(2)
                continue
            try:
                async with websockets.connect(WS_URL, ping_interval=20, ping_timeout=20, open_timeout=15,
                                              close_timeout=1, max_size=2 ** 24) as ws:
                    await ws.send(json.dumps({"assets_ids": assets, "type": "market"}))
                    subscribed = set(assets)
                    self.books = {}                    # fresh ws 'book' events arrive for every subscribed asset
                    self.connected, backoff = True, 1
                    self.last_msg = time.time()
                    self.gap_close()
                    self.want_resub.clear()
                    log.info("ws connected, %d assets", len(assets))
                    while True:
                        cur = set(self.assets())
                        if cur != subscribed:          # market roll: dynamic (un)subscribe, no reconnect
                            add, rem = sorted(cur - subscribed), sorted(subscribed - cur)
                            if add:
                                await ws.send(json.dumps({"assets_ids": add, "operation": "subscribe"}))
                            if rem:
                                await ws.send(json.dumps({"assets_ids": rem, "operation": "unsubscribe"}))
                            log.info("dynamic subscribe +%d -%d", len(add), len(rem))
                            subscribed = cur
                        try:
                            msg = await asyncio.wait_for(ws.recv(), 5)
                        except asyncio.TimeoutError:
                            if time.time() - self.last_msg > 30:
                                raise ConnectionError("stale socket (30s no messages)")
                            continue
                        self.last_msg = time.time()
                        if msg in ("PONG", "pong"):
                            continue
                        d = json.loads(msg)
                        for e in (d if isinstance(d, list) else [d]):
                            if isinstance(e, dict):
                                self.handle(e)
            except Exception as ex:
                log.warning("ws error: %s", ex)
                self.gap_open(f"ws:{type(ex).__name__}")
            self.connected = False
            self.reconnects += 1
            await asyncio.sleep(backoff)
            backoff = min(backoff * 2, 30)

    # ---------------- periodic tasks
    def rest_book(self, asset):
        r = requests.get(f"{CLOB}/book", params={"token_id": asset}, timeout=10)
        if r.status_code != 200:
            return None
        js = r.json()
        return js.get("bids", []), js.get("asks", [])

    async def snapshot_loop(self):
        last_tick = time.time()
        last_rest = 0.0
        while True:
            t = time.time()
            if t - last_tick > 5:                 # loop stalled (box suspended / overloaded)
                self.log_gap(int(last_tick * 1000), int(t * 1000), "stall_or_suspend")
            last_tick = t
            live = set(self.assets())
            if not self.connected and t - last_rest > 2:      # REST fallback while socket is down
                last_rest = t
                for a in live:
                    try:
                        res = await asyncio.to_thread(self.rest_book, a)
                    except Exception:
                        res = None
                    if res:
                        self.books.setdefault(a, Book()).replace(*res, src="rest")
            ts = now_ms()
            for a in live:
                b = self.books.get(a)
                if b is None or not (b.bids or b.asks):
                    continue
                if self.connected != (b.src == "ws"):  # only ws books while connected, only fresh REST books while down
                    continue
                bb, aa = b.top()
                self.w.write({"k": "s", "t": ts, "a": a, "b": bb, "x": aa, "src": b.src})
            self.w.flush()
            await asyncio.sleep(max(0.05, 1.0 - (time.time() - t)))

    async def resync_loop(self):
        """Every 60s compare the ws-maintained book with REST /book and log drift; adopt REST if they differ a lot."""
        while True:
            await asyncio.sleep(60)
            if not self.connected:
                continue
            for a in list(self.assets()):
                try:
                    res = await asyncio.to_thread(self.rest_book, a)
                except Exception:
                    continue
                b = self.books.get(a)
                if not res or b is None:
                    continue
                rb = {float(x["price"]): float(x["size"]) for x in res[0]}
                top = sorted(rb, reverse=True)[:10]
                drift = sum(1 for p in top if abs(b.bids.get(p, 0) - rb[p]) > 1e-6)
                bb_ws = max(b.bids) if b.bids else None
                self.w.write({"k": "rs", "t": now_ms(), "a": a, "drift": drift, "src": b.src,
                              "bb_ws": bb_ws, "bb_rest": top[0] if top else None})

    async def market_loop(self):
        while True:
            try:
                before = set(self.assets())
                await asyncio.to_thread(self.refresh_markets)
                after = set(self.assets())
                for a in before - after:
                    self.books.pop(a, None)          # ended markets: stop snapshotting (ws_loop unsubscribes)
            except Exception as ex:
                log.warning("gamma refresh failed: %s", ex)
            await asyncio.sleep(10)

    async def status_loop(self):
        while True:
            st = {"pid": os.getpid(), "time_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                  "connected": self.connected, "last_msg_age_s": round(time.time() - self.last_msg, 1),
                  "lines_written": self.w.n, "trades": self.n_trades, "reconnects": self.reconnects,
                  "markets": sorted(self.markets)}
            (self.root / "status.json").write_text(json.dumps(st, indent=1))
            await asyncio.sleep(5)

    async def run(self):
        sp = self.root / "status.json"
        if sp.exists():                      # downtime since the previous process' last heartbeat
            try:
                last = time.mktime(time.strptime(json.loads(sp.read_text())["time_utc"], "%Y-%m-%dT%H:%M:%SZ")) - time.timezone
                if time.time() - last > 6:
                    self.log_gap(int(last * 1000), now_ms(), "recorder_restart_or_box_down")
            except Exception:
                pass
        await asyncio.to_thread(self.refresh_markets)
        await asyncio.gather(self.ws_loop(), self.snapshot_loop(), self.resync_loop(), self.market_loop(),
                             self.status_loop())


def main(root="data/updown/rec"):
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    asyncio.run(Recorder(Path(root)).run())


if __name__ == "__main__":
    main()
