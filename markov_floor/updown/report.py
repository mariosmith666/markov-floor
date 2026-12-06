"""Summary + charts for the live paper loop."""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def live_report(rep: Path) -> str:
    wp, sp, fp = rep / "live_windows.csv", rep / "live_snapshots.csv", rep / "live_fills.csv"
    if not wp.exists():
        return "no settled windows yet"
    w = pd.read_csv(wp)
    s = pd.read_csv(sp) if sp.exists() else pd.DataFrame()
    f = pd.read_csv(fp) if fp.exists() else pd.DataFrame()
    w["traded"] = (w.up_sh + w.down_sh) > 0
    lines = ["# BTC Up/Down live PAPER loop (read-only public APIs, simulated fills, no orders)", "",
             f"Windows settled: {len(w)} ({w.duration.value_counts().to_dict()}); traded: {int(w.traded.sum())}; "
             f"fills: {len(f)}; snapshots: {len(s)}", ""]
    for d, g in w.groupby("duration"):
        t = g[g.traded]
        lines.append(f"- **{d}**: windows {len(g)}, traded {len(t)}, P&L ${g.pnl.fillna(0).sum():+.2f}, fees ${g.fees.sum():.2f}, "
                     f"cost ${g.cost.sum():.2f}, hedges {int(g.hedges.sum())}, wins {int((t.pnl > 0).sum())}/{len(t)}")
    lines.append(f"- **Total** P&L ${w.pnl.fillna(0).sum():+.2f} on ${w.cost.sum():.2f} spent (fees ${w.fees.sum():.2f})")
    unres = int((~w.outcome_src.astype(str).str.startswith("polymarket")).sum())
    if unres:
        lines.append(f"- {unres} window(s) not yet resolved by Polymarket when the loop stopped (P&L counted as 0)")
    if len(s):
        s["mid_up"] = (pd.to_numeric(s.up_bid, errors="coerce") + pd.to_numeric(s.up_ask, errors="coerce")) / 2
        s = s.merge(w[["slug", "outcome"]], on="slug", how="inner")
        s = s[s.outcome.isin(["Up", "Down"])]
        if len(s):
            y = (s.outcome == "Up").astype(float)
            b = lambda p: float(np.mean((p - y) ** 2))
            spread_u = (pd.to_numeric(s.up_ask, errors="coerce") - pd.to_numeric(s.up_bid, errors="coerce"))
            lines += ["", f"Snapshot Brier (resolved windows, {len(s)} snapshots): Markov {b(s.p_markov):.4f}, "
                          f"GBM {b(s.p_gbm):.4f}, Polymarket mid {b(s.mid_up.fillna(0.5)):.4f}",
                      f"Median Up spread {spread_u.median():.3f}; median top-of-book ask size Up {s.up_ask_sz.median():.0f} sh, "
                      f"Down {s.dn_ask_sz.median():.0f} sh; |edge|>=0.04 on {(np.maximum(s.edge_up, s.edge_dn) >= 0.04).mean():.1%} of snapshots"]
        # chart: per window model vs market mid
        slugs = list(dict.fromkeys(s.slug))[-8:]
        if slugs:
            fig, axes = plt.subplots(len(slugs), 1, figsize=(9, 2.0 * len(slugs)), sharex=False)
            axes = np.atleast_1d(axes)
            for ax, sl in zip(axes, slugs):
                g = s[s.slug == sl]
                ax.plot(g.min_left, g.p_markov, label="Markov p_up")
                ax.plot(g.min_left, g.p_gbm, ":", label="GBM p_up")
                ax.plot(g.min_left, g.mid_up, label="Polymarket Up mid")
                ax.invert_xaxis(); ax.set_ylim(0, 1)
                ax.set_title(f"{sl} -> {g.outcome.iloc[0]}", fontsize=8)
            axes[0].legend(fontsize=7)
            axes[-1].set_xlabel("minutes left")
            fig.tight_layout(); fig.savefig(rep / "live_windows.png", dpi=100); plt.close(fig)
            lines.append(f"\nCharts: {rep / 'live_windows.png'}, {rep / 'live_pnl.png'}")
    fig, ax = plt.subplots(figsize=(8, 3))
    ax.plot(np.cumsum(w.pnl.fillna(0).to_numpy()), "o-")
    ax.axhline(0, color="k", lw=0.5); ax.set_title("live paper cumulative P&L ($)"); ax.set_xlabel("settled window #")
    fig.tight_layout(); fig.savefig(rep / "live_pnl.png", dpi=100); plt.close(fig)
    md = "\n".join(lines)
    (rep / "live_summary.md").write_text(md + "\n")
    return md
