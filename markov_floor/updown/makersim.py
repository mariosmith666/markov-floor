"""Conservative MAKER-fill simulation on recorded Polymarket books + trade prints. PAPER ONLY (no wallet/keys/orders).

Fill rule (spec):
  * a resting BUY at P fills only from trade prints on the same token with taker side SELL at price <= P, printed
    after the order went live (decision + order latency) and before the cancel took effect (request + cancel latency);
    never because the book touched P.
  * back of queue: `ahead` = visible bid size at P in the book snapshot at the moment the order goes live. Qualifying
    prints consume `ahead` first, then fill us, only up to the printed size. Book cancels never reduce `ahead`.
  * post-only: if P would cross the ask when the order goes live it is not posted.
  * partial fills allowed; everything resting is cancelled at the window cutoff (end - 30s, + cancel latency).
  * external BTC price (Coinbase 1m) is delayed by `ext_delay_s` (60s default).
  * maker fee 0, rebate 0; taker fee = shares * rate * p(1-p) with CURRENT rates on any crossing order (floor hedges).
Outputs per duration: fill rate, edge per fill (model, after adverse selection via 10/30/60s markouts, at settlement),
net P&L, max drawdown, opportunity cost of unfilled size and the filled-vs-unfilled selection skew, plus stress tests
(30% fill cut: random over many seeds and worst-case "drop the best fills"; doubled latency 2s/2s + 120s ext delay).
"""
from __future__ import annotations

import bisect
import gzip
import json
import math
from collections import defaultdict
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np
import pandas as pd

from .hedge import Position, apply_floor
from .polymarket import fee_per_share, markets_by_slugs
from .study import CURRENT_FEE

REC = Path("data/updown/rec")
# Records before this time came from early recorder builds (stale REST books could be snapshotted while the socket was
# up, 10s reconnects at market rolls); they are ignored. 1796382525 = 2026-12-04 06:08:45 ET.
VALID_FROM_S = 1796382525


@dataclass(frozen=True)
class MakerParams:
    edge_threshold: float = 0.04       # quote at floor_tick(model_p - threshold)
    stake_usd: float = 10.0            # per order
    window_cap_usd: float = 50.0       # max maker spend (filled + resting) per window
    decision_s: float = 10.0           # re-evaluate every 10s
    order_latency_s: float = 1.0
    cancel_latency_s: float = 1.0
    ext_delay_s: float = 60.0
    cutoff_s: float = 30.0             # stop quoting / cancel all at end - 30s
    floor: bool = True
    shrink_margin: float = 0.05
    tighten: float = 0.3
    max_hedges: int = 2
    min_coverage: float = 0.9          # share of window seconds that must have a book snapshot


# ------------------------------------------------------------------ data loading
def iter_lines(root: Path):
    for f in sorted(root.glob("*/*.jsonl*")):
        op = gzip.open if f.suffix == ".gz" else open
        try:
            with op(f, "rt") as fh:
                for line in fh:
                    try:
                        yield json.loads(line)
                    except json.JSONDecodeError:
                        continue          # torn last line of a live file
        except (EOFError, OSError):
            continue


def load_recording(root: Path = REC):
    snaps = defaultdict(lambda: ([], [], [], []))          # asset -> (t, best_bid, best_ask, book)
    trades = defaultdict(list)                              # asset -> [(t, p, s, side)]
    for e in iter_lines(root):
        if e.get("t", 0) < VALID_FROM_S * 1000:
            continue
        k = e.get("k")
        if k == "s":
            T, BB, BA, BK = snaps[e["a"]]
            T.append(e["t"] / 1000)
            BB.append(e["b"][0][0] if e["b"] else np.nan)
            BA.append(e["x"][0][0] if e["x"] else np.nan)
            BK.append((e["b"], e["x"]))
        elif k == "tr":
            trades[e["a"]].append((e["t"] / 1000, e["p"], e["s"], e.get("side")))
    for a in trades:
        trades[a].sort()
    out = {}
    for a, (T, BB, BA, BK) in snaps.items():
        o = np.argsort(T, kind="stable")
        out[a] = (np.asarray(T)[o], np.asarray(BB)[o], np.asarray(BA)[o], [BK[i] for i in o])
    markets = {}
    mp = root / "markets.jsonl"
    if mp.exists():
        for line in mp.read_text().splitlines():
            m = json.loads(line)
            markets[m["slug"]] = m
    gaps = pd.read_csv(root / "gaps.csv") if (root / "gaps.csv").exists() else pd.DataFrame()
    return out, dict(trades), markets, gaps


def outcomes(slugs: list[str], cache: Path) -> dict[str, str]:
    have = json.loads(cache.read_text()) if cache.exists() else {}
    todo = [s for s in slugs if s not in have]
    if todo:
        for m in markets_by_slugs(todo, closed=True):
            if m.outcome:
                have[m.slug] = m.outcome
        cache.write_text(json.dumps(have))
    return have


class TokenTape:
    def __init__(self, snap, trades):
        self.T, self.BB, self.BA, self.BK = snap
        self.tr = trades or []
        self.tr_t = [x[0] for x in self.tr]

    def at(self, t):
        i = bisect.bisect_right(self.T, t) - 1
        return i if i >= 0 and t - self.T[i] <= 5 else None   # stale >5s = no book

    def mid(self, t):
        i = self.at(t)
        if i is None or not (np.isfinite(self.BB[i]) and np.isfinite(self.BA[i])):
            return np.nan
        return (self.BB[i] + self.BA[i]) / 2

    def bid_size_at(self, t, p):
        i = self.at(t)
        if i is None:
            return None
        return sum(s for q, s in self.BK[i][0] if abs(q - p) < 1e-9)

    def asks(self, t):
        i = self.at(t)
        return [] if i is None else [(q, s) for q, s in self.BK[i][1]]

    def best(self, t):
        i = self.at(t)
        return (np.nan, np.nan) if i is None else (self.BB[i], self.BA[i])

    def prints(self, t0, t1):
        """Prints with t0 < t <= t1."""
        i, j = bisect.bisect_right(self.tr_t, t0), bisect.bisect_right(self.tr_t, t1)
        return self.tr[i:j]


# ------------------------------------------------------------------ model state with external delay
class BtcState:
    def __init__(self, btc: pd.DataFrame, sig: pd.Series):
        self.t = ((btc.index - pd.Timestamp(0, tz="UTC")) // pd.Timedelta(seconds=1)).to_numpy() + 60   # candle close time
        self.close = btc["close"].to_numpy()
        self.mid = ((btc["open"] + btc["close"]) / 2).to_numpy()
        self.sig = sig.to_numpy()
        self.pos = {int(t) - 60: i for i, t in enumerate(self.t)}

    def ref_sig(self, start):
        i = self.pos.get(start - 60)            # candle covering the minute before start
        if i is None or not np.isfinite(self.sig[i]):
            return None
        return self.mid[i], self.sig[i]

    def delayed(self, t, delay):
        """Last candle close known at time t when the feed lags by `delay` seconds -> (close, close_time)."""
        j = np.searchsorted(self.t, t - delay, side="right") - 1
        if j < 0:
            return None
        return self.close[j], self.t[j]


# ------------------------------------------------------------------ simulation of one window
@dataclass
class Order:
    side: str
    price: float
    shares: float
    t_live: float
    ahead: float
    t_cancel: float = math.inf
    filled: float = 0.0
    p_model: float = 0.0
    fills: list = field(default_factory=list)


def sim_window(m, tapes, outcome, model, btc: BtcState, prm: MakerParams, rng=None, drop_p=0.0, drop_keys=frozenset()):
    st, en, d = m["start"], m["end"], m["duration"]
    tick = m.get("tick", 0.01) or 0.01
    rs = btc.ref_sig(st)
    if rs is None:
        return None
    ref, sig = rs
    tape = {"Up": tapes[m["up"]], "Down": tapes[m["down"]]}
    fr = CURRENT_FEE[d]
    tfee = lambda q: fee_per_share(q, fr, 1.0)
    pos = Position()
    orders: list[Order] = []
    active: dict[str, Order | None] = {"Up": None, "Down": None}
    hedges, spent_fill = 0, 0.0
    cutoff = en - prm.cutoff_s
    used_trades = set()                                    # trade prints consumed by our fills (per side)

    def settle_fills(o: Order, t_until: float):
        """Apply qualifying prints in (last_processed, t_until] to order o."""
        nonlocal spent_fill
        t0 = getattr(o, "_t_proc", o.t_live)
        t1 = min(t_until, o.t_cancel)
        if t1 <= t0:
            return
        for (tt, p, s, side) in tape[o.side].prints(t0, t1):
            if side != "SELL" or p > o.price + 1e-9 or tt <= o.t_live:
                continue
            take_ahead = min(o.ahead, s)
            o.ahead -= take_ahead
            rem = s - take_ahead
            q = min(rem, o.shares - o.filled)
            if q <= 0:
                continue
            key = (m["slug"], o.side, round(o.price, 4), round(tt, 3))
            if key in drop_keys or (drop_p and rng.random() < drop_p):
                continue                                   # stress: this fill is dropped
            o.filled += q
            o.fills.append((tt, q, key))
            pos.buy(o.side, q, o.price, 0.0, tt)           # maker: no fee, no rebate
            spent_fill += q * o.price
        o._t_proc = t1

    t = st + prm.ext_delay_s                               # first moment the start-ref candle is known
    first_dec = max(st + 1.0, t)
    t = first_dec
    while t < cutoff:
        for o in orders:
            settle_fills(o, t)
        ds = btc.delayed(t, prm.ext_delay_s)
        if ds is None or ds[1] < st:
            t += prm.decision_s
            continue
        px, t_state = ds
        x = math.log(px / ref) / sig
        n_left = (en - t_state) / 60
        p = float(model.p_up(x, n_left, sig)[0])
        side_held = pos.held_side()
        # settlement floor (taker, pays fee, walks the recorded ask ladder at t + latency)
        if prm.floor and side_held and hedges < prm.max_hedges:
            p_side = p if side_held == "Up" else 1 - p
            held = pos.up if side_held == "Up" else pos.down
            if p_side < pos.cost / held - prm.shrink_margin:
                for o in orders:
                    if o.t_cancel == math.inf:
                        o.t_cancel = t + prm.cancel_latency_s
                active = {"Up": None, "Down": None}
                opp = "Down" if side_held == "Up" else "Up"
                l_max = pos.loss_if(opp) * (1 - prm.tighten)
                r = apply_floor(pos, l_max, tape[opp].asks(t + prm.order_latency_s), tfee, t)
                hedges += bool(r.get("hedged"))
        if hedges == 0:
            resting = sum((o.shares - o.filled) * o.price for o in orders if o.t_cancel == math.inf)
            for s_, ps in (("Up", p), ("Down", 1 - p)):
                tgt = math.floor(round((ps - prm.edge_threshold) / tick, 6)) * tick
                tgt = round(tgt, 4)
                o = active[s_]
                if o is not None and abs(o.price - tgt) < 1e-9 and o.filled < o.shares:
                    continue
                if o is not None and o.t_cancel == math.inf:
                    o.t_cancel = t + prm.cancel_latency_s
                    resting -= (o.shares - o.filled) * o.price
                    active[s_] = None
                if tgt < 0.01 or tgt > 0.99:
                    continue
                budget = prm.window_cap_usd - spent_fill - max(resting, 0)
                sh = math.floor(min(prm.stake_usd, budget) / tgt)
                if sh < m.get("min_size", 5):
                    continue
                t_live = t + prm.order_latency_s
                bb, ba = tape[s_].best(t_live)
                if not np.isfinite(ba) or tgt >= ba - 1e-9:          # post-only: would cross -> not posted
                    continue
                ahead = tape[s_].bid_size_at(t_live, tgt)
                if ahead is None:
                    continue
                o = Order(s_, tgt, sh, t_live, ahead, p_model=ps)
                orders.append(o)
                active[s_] = o
                resting += sh * tgt
        t += prm.decision_s
    for o in orders:
        if o.t_cancel == math.inf:
            o.t_cancel = cutoff + prm.cancel_latency_s
        settle_fills(o, o.t_cancel)
    pay = lambda s_: 1.0 if s_ == outcome else 0.0
    fills = []
    for o in orders:
        for tt, q, key in o.fills:
            mk = {f"mo{k}": tape[o.side].mid(tt + k) - o.price for k in (0, 10, 30, 60)}
            fills.append({"slug": m["slug"], "duration": d, "side": o.side, "price": o.price, "shares": q, "t": tt,
                          "model_edge": o.p_model - o.price, "settle_edge": pay(o.side) - o.price, "key": key, **mk})
    ord_rows = [{"slug": m["slug"], "duration": d, "side": o.side, "price": o.price, "shares": o.shares,
                 "filled": o.filled, "unfilled": o.shares - o.filled, "model_edge": o.p_model - o.price,
                 "settle_edge": pay(o.side) - o.price} for o in orders]
    return {"slug": m["slug"], "duration": d, "end": en, "outcome": outcome, "pnl": pos.pnl(outcome) if (pos.up or pos.down) else 0.0,
            "taker_fees": pos.fees, "cost": pos.cost, "hedges": hedges, "n_orders": len(orders),
            "posted_shares": sum(o.shares for o in orders), "filled_shares": sum(o.filled for o in orders)}, fills, ord_rows


# ------------------------------------------------------------------ driver
def coverage(tapes, m):
    a, b = tapes.get(m["up"]), tapes.get(m["down"])
    if a is None or b is None:
        return 0.0
    secs = np.arange(m["start"], m["end"] - 30)
    ok = 0
    for tp in (a, b):
        idx = np.searchsorted(tp.T, secs, side="right") - 1
        good = (idx >= 0) & ((secs - tp.T[np.clip(idx, 0, None)]) <= 5)
        ok += good.mean()
    return ok / 2


def prepare(root: Path = REC, refresh_btc=True):
    from .btcdata import load_btc_1m
    from .live import load_model
    from .model import trailing_sigma
    snaps, trades, markets, gaps = load_recording(root)
    tapes = {a: TokenTape(snaps[a], trades.get(a, [])) for a in snaps}
    btc = load_btc_1m(Path("data/updown/btc_1m.parquet"), refresh=refresh_btc)
    state = BtcState(btc, trailing_sigma(btc["close"]))
    model = load_model(Path("data/updown/live_model.pkl"))
    now = pd.Timestamp.now(tz="UTC").timestamp()
    ended = [m for m in markets.values() if m["end"] + 60 < now]
    outs = outcomes([m["slug"] for m in ended], root / "outcomes.json")
    wins, excluded = [], []
    for m in sorted(ended, key=lambda m: m["end"]):
        cov = coverage(tapes, m)
        if m["slug"] not in outs:
            excluded.append((m["slug"], "unresolved", cov))
        elif cov < MakerParams.min_coverage:
            excluded.append((m["slug"], f"coverage {cov:.2f}", cov))
        elif m["end"] > btc.index[-1].timestamp() + 60:
            excluded.append((m["slug"], "btc data not yet available", cov))
        else:
            wins.append(m)
    return {"tapes": tapes, "btc": state, "model": model, "wins": wins, "outs": outs, "excluded": excluded, "gaps": gaps}


def run(ctx, prm: MakerParams, rng=None, drop_p=0.0, drop_keys=frozenset()):
    W, F, O = [], [], []
    for m in ctx["wins"]:
        r = sim_window(m, ctx["tapes"], ctx["outs"][m["slug"]], ctx["model"], ctx["btc"], prm, rng, drop_p, drop_keys)
        if r is None:
            continue
        W.append(r[0]); F += r[1]; O += r[2]
    return pd.DataFrame(W), pd.DataFrame(F), pd.DataFrame(O)


def metrics(W: pd.DataFrame, F: pd.DataFrame, O: pd.DataFrame) -> dict:
    if W.empty:
        return {"windows": 0}
    W = W.sort_values("end")
    eq = W.pnl.cumsum().to_numpy()
    dd = float(np.max(np.maximum.accumulate(np.r_[0, eq]) - np.r_[0, eq]))
    out = {"windows": int(len(W)), "windows_with_fills": int((W.filled_shares > 0).sum()), "orders": int(W.n_orders.sum()),
           "fill_rate_shares": round(float(W.filled_shares.sum() / W.posted_shares.sum()), 4) if W.posted_shares.sum() else None,
           "orders_with_any_fill": round(float((O.filled > 0).mean()), 4) if len(O) else None,
           "net_pnl_usd": round(float(W.pnl.sum()), 2), "taker_fees_usd": round(float(W.taker_fees.sum()), 2),
           "hedges": int(W.hedges.sum()), "max_drawdown_usd": round(dd, 2)}
    if len(F):
        wsh = lambda c: float((F[c] * F.shares).sum() / F.shares.sum())
        out.update({"filled_shares": round(float(F.shares.sum()), 1),
                    "avg_model_edge_per_share": round(wsh("model_edge"), 4),
                    "avg_markout_0s": round(np.nanmean(F.mo0), 4), "avg_markout_10s": round(np.nanmean(F.mo10), 4),
                    "avg_markout_30s": round(np.nanmean(F.mo30), 4), "avg_markout_60s": round(np.nanmean(F.mo60), 4),
                    "adverse_selection_60s": round(float(np.nanmean(F.mo0) - np.nanmean(F.mo60)), 4),
                    "avg_settle_edge_per_filled_share": round(wsh("settle_edge"), 4)})
    if len(O):
        un = O[O.unfilled > 0]
        out["unfilled_shares"] = round(float(un.unfilled.sum()), 1)
        out["opportunity_cost_usd"] = round(float((un.unfilled * un.settle_edge).sum()), 2)
        out["settle_edge_per_unfilled_share"] = round(float((un.unfilled * un.settle_edge).sum() / un.unfilled.sum()), 4) if len(un) else None
        f = O[O.filled > 0]
        out["settle_edge_per_filled_share"] = round(float((f.filled * f.settle_edge).sum() / f.filled.sum()), 4) if len(f) else None
        if out.get("settle_edge_per_filled_share") is not None and out.get("settle_edge_per_unfilled_share") is not None:
            out["selection_skew"] = round(out["settle_edge_per_unfilled_share"] - out["settle_edge_per_filled_share"], 4)
    return out


def split(W, F, O):
    res = {"all": metrics(W, F, O)}
    for d in ("5m", "15m", "1h"):
        res[d] = metrics(W[W.duration == d] if len(W) else W, F[F.duration == d] if len(F) else F,
                         O[O.duration == d] if len(O) else O)
    return res


def stress(ctx, base: MakerParams, F_base: pd.DataFrame, seeds: int = 50):
    out = {}
    slow = replace(base, order_latency_s=2.0, cancel_latency_s=2.0, ext_delay_s=120.0)
    best = frozenset()
    if len(F_base):
        fb = F_base.assign(v=F_base.settle_edge * F_base.shares).sort_values("v", ascending=False)
        best = frozenset(fb.key.iloc[: int(math.ceil(0.3 * len(fb)))].tolist())
    for name, prm in (("base_latency", base), ("doubled_latency", slow)):
        W, F, O = run(ctx, prm)
        out[f"{name}_full_fills"] = {"net_pnl_usd": round(float(W.pnl.sum()), 2) if len(W) else 0.0, "windows": len(W)}
        pn = []
        for s in range(seeds):
            Wr, _, _ = run(ctx, prm, rng=np.random.default_rng(1000 + s), drop_p=0.3)
            pn.append(float(Wr.pnl.sum()) if len(Wr) else 0.0)
        pn = np.array(pn)
        out[f"{name}_random_drop30"] = {"seeds": seeds, "mean": round(pn.mean(), 2), "p05": round(np.percentile(pn, 5), 2),
                                        "min": round(pn.min(), 2), "share_positive": round(float((pn > 0).mean()), 3)}
        Ww, _, _ = run(ctx, prm, drop_keys=best)
        out[f"{name}_drop_best30"] = {"net_pnl_usd": round(float(Ww.pnl.sum()), 2) if len(Ww) else 0.0, "dropped_fills": len(best)}
    return out


def verdict(res, st) -> tuple[bool, list[str]]:
    why = []
    n = res["all"].get("windows", 0)
    if n < 300:
        why.append(f"only {n} settled windows (< 300 required)")
    if res["all"].get("net_pnl_usd", 0) <= 0:
        why.append(f"net P&L {res['all'].get('net_pnl_usd')} <= 0")
    for k, v in st.items():
        val = v.get("p05", v.get("net_pnl_usd"))
        if val is None or val <= 0:
            why.append(f"{k}: {val} <= 0")
    return (not why), why


def main(seeds: int = 50, refresh_btc: bool = True, out_dir: Path = Path("reports/updown/maker")):
    out_dir.mkdir(parents=True, exist_ok=True)
    ctx = prepare(refresh_btc=refresh_btc)
    base = MakerParams()
    W, F, O = run(ctx, base)
    res = split(W, F, O)
    st = stress(ctx, base, F, seeds=seeds) if len(W) else {}
    ok, why = verdict(res, st)
    W.to_csv(out_dir / "windows.csv", index=False)
    F.drop(columns=["key"], errors="ignore").to_csv(out_dir / "fills.csv", index=False)
    O.to_csv(out_dir / "orders.csv", index=False)
    gaps = ctx["gaps"]
    summary = {"interim": res["all"].get("windows", 0) < 300, "params": base.__dict__, "results": res, "stress": st,
               "viable": ok, "verdict": "viable" if ok else "no edge", "reasons": why,
               "excluded_windows": len(ctx["excluded"]),
               "excluded_reasons": pd.Series([e[1].split(" ")[0] for e in ctx["excluded"]]).value_counts().to_dict(),
               "recorder_gaps": {"count": int(len(gaps)), "seconds": round(float(gaps.seconds.sum()), 1) if len(gaps) else 0.0}}
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=1, default=str))
    _md(summary, out_dir)
    return summary


def _md(s, out_dir):
    L = [f"# Maker-fill simulation ({'INTERIM, fewer than 300 settled windows' if s['interim'] else 'full'})", "",
         "PAPER ONLY. Conservative fills: taker-SELL prints at <= our bid after we went live, back of queue, post-only, "
         "1s/1s latency, 60s-delayed BTC. Maker fee 0, rebate 0; floor hedges pay the taker fee.", "",
         f"**Verdict: {s['verdict'].upper()}**" + ("" if s["viable"] else " — " + "; ".join(s["reasons"])), "",
         "| | windows | w/ fills | fill rate (shares) | model edge/sh | markout 10s | 30s | 60s | adverse sel. 60s | "
         "settle edge/filled sh | settle edge/unfilled sh | net P&L | taker fees | max DD |", "|" + "---|" * 14]
    for k, r in s["results"].items():
        if not r.get("windows"):
            L.append(f"| {k} | 0 |" + " |" * 12)
            continue
        g = lambda c: r.get(c, "")
        L.append(f"| {k} | {g('windows')} | {g('windows_with_fills')} | {g('fill_rate_shares')} | {g('avg_model_edge_per_share')} | "
                 f"{g('avg_markout_10s')} | {g('avg_markout_30s')} | {g('avg_markout_60s')} | {g('adverse_selection_60s')} | "
                 f"{g('settle_edge_per_filled_share')} | {g('settle_edge_per_unfilled_share')} | ${g('net_pnl_usd')} | "
                 f"${g('taker_fees_usd')} | ${g('max_drawdown_usd')} |")
    L += ["", "Stress tests (30% fill cut, random over seeds / worst-case drop of the best fills; doubled latency 2s/2s + 120s BTC delay):",
          "```", json.dumps(s["stress"], indent=1), "```",
          f"Excluded windows: {s['excluded_windows']} {s['excluded_reasons']}; recorder gaps: {s['recorder_gaps']}"]
    (out_dir / "summary.md").write_text("\n".join(L) + "\n")


if __name__ == "__main__":
    import sys
    print(json.dumps(main(seeds=int(sys.argv[1]) if len(sys.argv) > 1 else 50), indent=1, default=str)[:6000])
