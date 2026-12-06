"""Terminal 'floor' dashboard: regime per token, positions and dry-run P&L."""
from __future__ import annotations

import json
from pathlib import Path

from .config import resolve

RESET, BOLD = "\033[0m", "\033[1m"
COL = {"bull": "\033[32m", "bear": "\033[31m", "chop": "\033[33m"}


def render(cfg: dict, color: bool = True) -> str:
    snap_path = resolve(cfg, "state/floor_snapshot.json")
    if not snap_path.exists():
        return "No snapshot yet. Run: python -m markov_floor trade   (dry run)"
    snap = json.loads(Path(snap_path).read_text())
    c = (lambda k: COL.get(k, "")) if color else (lambda k: "")
    r, b = (RESET, BOLD) if color else ("", "")
    lines = [f"{b}QUANT MARKOV FLOOR{r}  mode={snap['mode']}  kill_switch={'ON' if snap['kill_switch'] else 'off'}  "
             f"as of {snap['time']} (UTC)",
             f"day P&L: {snap['risk'].get('day_pnl', 0):+.2f} USD   halted: {snap['risk'].get('halted')}", ""]
    hdr = f"{'wallet':<14}{'token':<6}{'price':>12}  {'regime':<7}{'P(bear,chop,bull)':<22}{'E[r] bps':>9}{'target':>8}{'pos':>7}{'pos $':>10}{'P&L $':>9}  action"
    lines += [b + hdr + r, "-" * len(hdr)]
    for v in snap["views"]:
        probs = ",".join(f"{p:.2f}" for p in v["probs"])
        lines.append(f"{v['wallet']:<14}{v['symbol']:<6}{v['price']:>12.6g}  {c(v['regime'])}{v['regime']:<7}{r}"
                     f"{probs:<22}{v['exp_ret_bps']:>9.1f}{v['target']:>8.2f}{v['current']:>7.2f}"
                     f"{v['position_usd']:>10.2f}{v['pnl_usd']:>9.2f}  {v['action']}")
    sigs = snap.get("signals", {})
    any_sig = next(iter(sigs.values()), {})
    if "sol_p_bear" in any_sig:
        pb = any_sig["sol_p_bear"]
        lines += ["", f"strategy v0.2 | SOL market filter: P(bear)={pb:.2f} -> "
                      f"{'new non-SOL longs BLOCKED' if pb > 0.5 else 'open'}"]
        for sym, sg in sigs.items():
            liq = sg.get("liquidity", {})
            lines.append(f"  {sym:<5} in_trade={str(sg.get('in_trade')):<5} vol(ann)={sg.get('rv_ann', 0):.0%}  "
                         f"pool reserve ${liq.get('reserve_usd', float('nan')):,.0f}  24h vol ${liq.get('volume_24h_usd', float('nan')):,.0f}")
    lines.append("")
    for name, eq in snap["equity"].items():
        lines.append(f"  {name}: equity {eq:,.2f} USD")
    return "\n".join(lines)
