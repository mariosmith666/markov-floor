"""`paper-cycle`: unattended, idempotent DRY-RUN cycle meant for a 4h cron/routine.

* Hard-forces dry run: copies the config with dry_run=true / live_enabled=false and never passes --live.
  It also refuses to start if MARKOV_FLOOR_LIVE_ACK is set, so a live-configured shell can't be reused by accident.
* Single-instance lock (state/paper.lock). A second concurrent run exits immediately.
* Idempotent: trades at most once per closed 4h bar. A rerun on the same bar only rewrites the summary.
* Appends one row per cycle to reports/paper/cycles.csv; trades go to state/trades.csv;
  writes reports/paper/latest.md and prints it.
"""
from __future__ import annotations

import copy
import csv
import fcntl
import json
import os
import time
from datetime import datetime, timezone

from .config import resolve, trade_tokens
from .data import load_prices


def _forced_dry(cfg: dict) -> dict:
    c = copy.deepcopy(cfg)
    c["execution"]["dry_run"] = True
    c["execution"]["live_enabled"] = False
    return c


def paper_cycle(cfg: dict, use_quotes: bool = True, force: bool = False) -> str:
    if os.environ.get("MARKOV_FLOOR_LIVE_ACK"):
        raise SystemExit("paper-cycle refuses to run with MARKOV_FLOOR_LIVE_ACK set (it is dry-run only)")
    cfg = _forced_dry(cfg)
    from .execution.engine import live_allowed, run_cycle
    assert not live_allowed(cfg, cli_live=False)[0]

    state = resolve(cfg, "state")
    state.mkdir(parents=True, exist_ok=True)
    out = resolve(cfg, "reports/paper")
    out.mkdir(parents=True, exist_ok=True)
    lock = open(state / "paper.lock", "w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        return "paper-cycle already running; exiting"

    t0 = time.time()
    # refresh prices (incremental) and find the latest CLOSED bar shared by the market filter
    for s in trade_tokens(cfg):
        load_prices(cfg, s, refresh=True)
    bar = str(load_prices(cfg, "SOL")["close"].index[-1])
    marker = state / "paper_last_bar.txt"
    already = marker.exists() and marker.read_text().strip() == bar and not force
    trades_before = _count_trades(state / "trades.csv")
    views = run_cycle(cfg, cli_live=False, refresh=False, execute=not already, use_quotes=use_quotes)
    if not already:
        marker.write_text(bar)
    new_trades = _tail_trades(state / "trades.csv", trades_before)

    snap = json.loads((state / "floor_snapshot.json").read_text())
    book = json.loads((state / "paper_book.json").read_text())
    equity = sum(snap["equity"].values())
    start = sum(w["start"] for w in book.values())
    gross = sum(v["position_usd"] for v in snap["views"])
    row = {"run_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "bar_utc": bar,
           "traded": not already, "n_trades": len(new_trades), "equity_usd": round(equity, 2),
           "pnl_usd": round(equity - start, 2), "exposure_usd": round(gross, 2),
           "sol_p_bear": round(next(iter(snap["signals"].values())).get("sol_p_bear", float("nan")), 3),
           "runtime_s": round(time.time() - t0, 1)}
    log_path = out / "cycles.csv"
    new = not log_path.exists()
    with open(log_path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(row))
        if new:
            w.writeheader()
        w.writerow(row)

    md = _summary(snap, views, row, start, new_trades, already)
    (out / "latest.md").write_text(md)
    return md


def _count_trades(p) -> int:
    return sum(1 for _ in open(p)) - 1 if p.exists() else 0


def _tail_trades(p, before: int) -> list[list[str]]:
    if not p.exists():
        return []
    rows = list(csv.reader(open(p)))[1:]
    return rows[before:]


def _summary(snap, views, row, start, trades, already) -> str:
    regimes = {"bull": [], "chop": [], "bear": []}
    for v in snap["views"]:
        regimes.setdefault(v["regime"], []).append(v["symbol"])
    L = [f"# Markov Floor paper cycle (DRY RUN, never live)",
         f"run {row['run_utc']} UTC | latest closed 4h bar opened {row['bar_utc'][:16]} UTC | runtime {row['runtime_s']}s",
         "",
         f"**Paper equity ${row['equity_usd']:,.2f}** (start ${start:,.2f}, P&L {row['pnl_usd']:+,.2f}) | "
         f"exposure ${row['exposure_usd']:,.2f} | SOL P(bear) {row['sol_p_bear']:.2f}"
         + (" → market filter blocks new non-SOL longs" if row["sol_p_bear"] > 0.5 else ""),
         "",
         f"Regimes: bull {len(regimes['bull'])} ({', '.join(regimes['bull']) or '-'}) | chop {len(regimes['chop'])} | "
         f"bear {len(regimes['bear'])}", ""]
    if already:
        L.append("No new 4h bar since the last cycle: nothing traded (idempotent rerun).")
    elif trades:
        L.append(f"Trades this cycle ({len(trades)}):")
        L += [f"- {t[2]} {t[3]}: {t[6]}" for t in trades]
    else:
        L.append("No trades this cycle (no token met the entry/exit rules).")
    held = [v for v in snap["views"] if v["position_usd"] > 1]
    if held:
        L += ["", "Positions:"] + [f"- {v['symbol']} ${v['position_usd']:,.2f} (P&L {v['pnl_usd']:+.2f}, {v['regime']})"
                                  for v in held]
    L += ["", "| token | regime | P(bull) | target | pos $ |", "|---|---|---|---|---|"]
    L += [f"| {v['symbol']} | {v['regime']} | {v['probs'][-1]:.2f} | {v['target']:.2f} | {v['position_usd']:.2f} |"
          for v in snap["views"]]
    return "\n".join(L) + "\n"
