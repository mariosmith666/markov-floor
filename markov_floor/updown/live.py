"""Paper-trading loop against LIVE Polymarket BTC Up/Down order books. Read-only public APIs only:
no wallet, no keys, no signing, no orders. Fills are simulated by walking the displayed ask ladder."""
from __future__ import annotations

import csv
import logging
import pickle
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from .hedge import Position, apply_floor, fill_from_book
from .model import MarkovUpDown, gbm_p_up
from .polymarket import book, current_market, event_meta, fee_per_share, markets_by_slugs
from .strategy import StratParams

log = logging.getLogger(__name__)
CB = "https://api.exchange.coinbase.com/products/BTC-USD"


def btc_spot() -> float:
    r = requests.get(f"{CB}/ticker", timeout=10, headers={"User-Agent": "markov-floor/updown"})
    r.raise_for_status()
    return float(r.json()["price"])


def ref_and_sigma(start: int, lookback: int = 60) -> tuple[float, float] | None:
    """Reference = mid of the Coinbase 1m candle ending at the window start (proxy for the Chainlink 60s TWAP);
    sigma = std of the previous `lookback` 1m log returns. None until that candle is published."""
    s = pd.Timestamp(start, unit="s", tz="UTC")
    r = requests.get(f"{CB}/candles", params={"granularity": 60, "start": (s - pd.Timedelta(minutes=lookback + 2)).isoformat(),
                                               "end": s.isoformat()}, timeout=10)
    r.raise_for_status()
    rows = [x for x in sorted(r.json()) if x[0] <= start - 60]
    if not rows or rows[-1][0] != start - 60:
        return None
    t, lo, hi, op, cl, v = rows[-1]
    closes = np.array([x[4] for x in rows], float)
    sig = float(np.std(np.diff(np.log(closes)), ddof=1)) if len(closes) > 10 else 5e-4
    return (op + cl) / 2, max(sig, 1e-5)


@dataclass
class LiveWindow:
    market: object
    ref: float | None = None
    ptb: float | None = None          # official Chainlink priceToBeat (logged; model uses the Coinbase proxy = constant-basis)
    sig: float | None = None
    pos: Position = field(default_factory=Position)
    spent: float = 0.0
    hedges: int = 0
    settled: bool = False


def run_live(model: MarkovUpDown, durations=("5m", "15m"), minutes: float = 60, poll_s: float = 10,
             prm: StratParams | None = None, out_dir: Path = Path("reports/updown")):
    prm = prm or StratParams()
    out_dir.mkdir(parents=True, exist_ok=True)
    snap_f = open(out_dir / "live_snapshots.csv", "a", newline="")
    snap = csv.writer(snap_f)
    if snap_f.tell() == 0:
        snap.writerow(["ts_utc", "slug", "min_left", "btc", "ref", "x", "p_markov", "p_gbm", "up_bid", "up_ask",
                       "up_ask_sz", "dn_bid", "dn_ask", "dn_ask_sz", "edge_up", "edge_dn", "action", "chainlink_ptb"])
        snap_f.flush()
    windows: dict[str, LiveWindow] = {}
    done: list[dict] = []
    t_end = time.time() + minutes * 60
    while time.time() < t_end or any(not w.settled for w in windows.values()):
        now = time.time()
        trading = now < t_end
        try:
            px = btc_spot()
        except Exception as e:
            log.warning("spot failed: %s", e)
            time.sleep(poll_s)
            continue
        if trading:
            for d in durations:
                try:
                    m = current_market(d)
                except Exception as e:
                    log.warning("gamma failed: %s", e)
                    continue
                if m is None or m.slug in windows:
                    continue
                windows[m.slug] = LiveWindow(m)
        for sl, w in windows.items():
            m = w.market
            if w.settled:
                continue
            if now >= m.end:
                _try_settle(w, done, out_dir, final=now > m.end + 900)
                continue
            if not trading:
                continue
            if w.ref is None:
                try:
                    rs = ref_and_sigma(m.start)
                except Exception:
                    rs = None
                if rs is None:
                    continue
                w.ref, w.sig = rs
            if w.ptb is None:
                try:
                    w.ptb = event_meta([sl]).get(sl, {}).get("priceToBeat")
                except Exception:
                    pass
            try:
                bu, bd = book(m.up_token), book(m.down_token)
            except Exception as e:
                log.warning("book failed: %s", e)
                continue
            n_left = (m.end - now) / 60
            x = np.log(px / w.ref) / w.sig
            p = float(model.p_up(x, n_left, w.sig)[0])
            pg = float(gbm_p_up(x, n_left)[0])
            fee = lambda q, m=m: fee_per_share(q, m.fee_rate, m.fee_exponent)
            ua = bu["asks"][0] if bu["asks"] else (1.0, 0)
            da = bd["asks"][0] if bd["asks"] else (1.0, 0)
            e_up = p - ua[0] - fee(ua[0])
            e_dn = (1 - p) - da[0] - fee(da[0])
            action = ""
            if n_left * 60 > prm.no_trade_last_s:
                action = _decide(w, p, e_up, e_dn, bu, bd, fee, prm, now)
            snap.writerow([pd.Timestamp(now, unit="s", tz="UTC").isoformat(timespec="seconds"), sl, round(n_left, 2),
                           px, round(w.ref, 2), round(x, 3), round(p, 4), round(pg, 4),
                           bu["bids"][0][0] if bu["bids"] else "", ua[0], ua[1],
                           bd["bids"][0][0] if bd["bids"] else "", da[0], da[1], round(e_up, 4), round(e_dn, 4), action, w.ptb])
            snap_f.flush()
        time.sleep(max(1.0, poll_s - (time.time() - now)))
    snap_f.close()
    return done


def _decide(w: LiveWindow, p, e_up, e_dn, bu, bd, fee, prm: StratParams, now) -> str:
    acts = []
    side = w.pos.held_side()
    # settlement floor: held side's model value has fallen below what we paid -> tighten cap and hedge
    if side and w.hedges < prm.max_hedges:
        p_side = p if side == "Up" else 1 - p
        held = w.pos.up if side == "Up" else w.pos.down
        avg = w.pos.cost / max(held, 1e-9)
        if p_side < avg - prm.shrink_margin:
            l_now = w.pos.loss_if("Down" if side == "Up" else "Up")
            l_max = l_now * (1 - prm.tighten)
            opp_book = bd if side == "Up" else bu
            res = apply_floor(w.pos, l_max, opp_book["asks"][: prm.depth_levels], fee, now)
            if res["hedged"]:
                w.hedges += 1
                acts.append(f"FLOOR buy {res['hedged']:.0f} {res['side']} cap {l_now:.2f}->{res['l_now']:.2f}")
    # entries
    for s_, e, b in (("Up", e_up, bu), ("Down", e_dn, bd)):
        if w.hedges:                          # once the floor engaged, no further adds in this window
            break
        if e >= prm.edge_threshold and w.spent < prm.window_cap_usd and (side in (None, s_)):
            if not b["asks"]:
                continue
            budget = min(prm.stake_usd, prm.window_cap_usd - w.spent)
            shares = np.floor(budget / b["asks"][0][0])
            if shares < 5:                     # Polymarket orderMinSize
                continue
            p_lim = (p if s_ == "Up" else 1 - p) - prm.edge_threshold
            f, avg, tot_fee = fill_from_book(b["asks"][: prm.depth_levels], shares, fee, max_price=p_lim)
            if f >= 5:
                w.pos.buy(s_, f, avg, tot_fee / f, now)
                w.spent += f * avg + tot_fee
                acts.append(f"BUY {f:.0f} {s_} @{avg:.3f} edge {e:+.3f}")
    return " | ".join(acts)


def _try_settle(w: LiveWindow, done: list, out_dir: Path, final: bool):
    m = w.market
    try:
        res = markets_by_slugs([m.slug], closed=True) or markets_by_slugs([m.slug])
        outcome = res[0].outcome if res else None
    except Exception:
        outcome = None
    src = "polymarket"
    if outcome is None and not final:
        return
    if outcome is None:
        src = "unresolved"
    w.settled = True
    row = {"slug": m.slug, "duration": m.duration, "start_utc": pd.Timestamp(m.start, unit="s", tz="UTC").isoformat(),
           "outcome": outcome, "outcome_src": src, "up_sh": w.pos.up, "down_sh": w.pos.down,
           "cost": round(w.pos.cost, 4), "fees": round(w.pos.fees, 4), "hedges": w.hedges,
           "pnl": round(w.pos.pnl(outcome), 4) if outcome else None, "n_fills": len(w.pos.fills)}
    done.append(row)
    p = out_dir / "live_windows.csv"
    pd.DataFrame([row]).to_csv(p, mode="a", header=not p.exists(), index=False)
    if w.pos.fills:
        tp = out_dir / "live_fills.csv"
        pd.DataFrame([{"slug": m.slug, "ts": pd.Timestamp(t, unit="s", tz="UTC").isoformat(timespec="seconds"), "side": s,
                       "shares": sh, "price": pr, "fee_per_share": round(fe, 5)} for t, s, sh, pr, fe in w.pos.fills]
                     ).to_csv(tp, mode="a", header=not tp.exists(), index=False)


def load_model(path: Path) -> MarkovUpDown:
    return pickle.loads(path.read_bytes())
