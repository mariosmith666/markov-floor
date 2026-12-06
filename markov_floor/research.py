"""v0.2 research pipeline: walk-forward signals, threshold selection on the FIRST half only,
held-out evaluation on the second half, v0.1 vs v0.2 comparison, portfolio result and charts."""
from __future__ import annotations

import itertools
import json
import logging
from dataclasses import replace

import numpy as np
import pandas as pd

from .backtest import compute_metrics, walk_forward
from .strategy import band as _band
from .config import resolve, trade_tokens
from .data import bars_per_year, load_funding, load_prices
from .features import build_features, realized_vol_ann, regularize
from .strategy import (ConvictionParams, SizingParams, conviction_flags, portfolio_weights, raw_weight,
                       simulate, walk_forward_signals)

log = logging.getLogger(__name__)
logging.getLogger("hmmlearn").setLevel(logging.ERROR)   # silence benign EM convergence chatter


def trade_stats(w: pd.Series, r: pd.Series) -> tuple[int, float]:
    """Number of trades (contiguous held runs) and share with a positive gross return."""
    held = w.shift(1).fillna(0.0) > 0
    if not held.any():
        return 0, 0.0
    tid = (held != held.shift()).cumsum()[held]
    tr = (1 + r[held].fillna(0.0)).groupby(tid).prod() - 1
    return int(len(tr)), float((tr > 0).mean())


def metrics_for(ret: pd.Series, weights: pd.DataFrame, rets: pd.DataFrame, ppy: float) -> dict:
    m = compute_metrics(ret, pd.Series(1.0, index=ret.index), ppy)
    n, wins = 0, 0.0
    for c in weights.columns:
        k, wr = trade_stats(weights[c], rets[c])
        n += k
        wins += wr * k
    m["n_trades"], m["win_rate"] = n, (wins / n if n else 0.0)
    return m


class Research:
    def __init__(self, cfg: dict, refresh: bool = False):
        self.cfg = cfg
        self.rcfg = cfg.get("research", {})
        self.tokens = trade_tokens(cfg)
        self.bcfg = cfg["backtest"]
        self.cost_side = (float(self.bcfg["fee_bps"]) + float(self.bcfg["slippage_bps"])) / 1e4
        self.horizon = int(self.rcfg.get("horizon", 6))
        self.data = {s: regularize(load_prices(cfg, s, refresh)) for s in self.tokens}
        self.sol_close = self.data["SOL"]["close"]
        self.funding = {s: load_funding(cfg, s, self.data[s].index[0], refresh) for s in self.tokens}
        self.ppy = bars_per_year(self.data["SOL"].index)
        self.rets = pd.DataFrame({s: self.data[s]["close"].pct_change() for s in self.tokens})

    # ---------------------------------------------------------------- per feature set
    def features_for(self, sym: str, fset: list[str]) -> tuple[pd.DataFrame, list[str]]:
        cols = [c for c in fset if not (c == "sol_ret" and sym == "SOL")
                and not (c == "fund" and self.funding.get(sym) is None)]
        f = build_features(self.data[sym], None if sym == "SOL" else self.sol_close, self.funding.get(sym))
        keep = list(dict.fromkeys(cols + ["rv42"]))
        return f[keep].dropna(), cols

    def signals(self, fset: list[str]) -> dict[str, pd.DataFrame]:
        out = {}
        for s in self.tokens:
            f, cols = self.features_for(s, fset)
            mcfg = {**self.cfg["model"], "features": cols}
            sig = walk_forward_signals(f, mcfg, int(self.bcfg["train_bars"]), int(self.bcfg["refit_every"]), self.horizon)
            sig["rv_ann"] = realized_vol_ann(f, self.ppy).reindex(sig.index)
            out[s] = sig
        return out

    # ---------------------------------------------------------------- strategy
    def run(self, sigs: dict, prm: ConvictionParams, sz: SizingParams):
        n = int(self.cfg["model"]["n_states"])
        sol_bear = sigs["SOL"]["p0"]
        idx = sorted(set().union(*[s.index for s in sigs.values()]))
        idx = pd.DatetimeIndex(idx)
        raw_p, single = {}, {}
        for s, sig in sigs.items():
            flags = conviction_flags(sig, prm, 2 * self.cost_side, None if s == "SOL" else sol_bear)
            pb = sig[f"p{n - 1}"]
            # single-token book: the whole allocation is available to this token
            single[s] = pd.Series(_band(raw_weight(flags, pb, sig["rv_ann"], prm, sz, 1.0).to_numpy(), sz.size_band),
                                  index=sig.index)
            raw_p[s] = raw_weight(flags, pb, sig["rv_ann"], prm, sz, sz.per_token_cap)
        W = portfolio_weights(pd.DataFrame(raw_p).reindex(idx).fillna(0.0), sz)
        rets = self.rets.reindex(idx)
        port = simulate(W, rets, self.cost_side)
        return W, single, port

    def select(self, sig_sets: dict, split: pd.Timestamp, sz: SizingParams) -> pd.DataFrame:
        g = self.rcfg
        grid = itertools.product(g.get("p_enter", [0.6, 0.7, 0.8, 0.9]), g.get("persist_n", [1, 3, 6]),
                                 g.get("min_hold", [0, 6, 12]), g.get("edge_mult", [1.0, 2.0]),
                                 g.get("market_filter", [True, False]))
        rows = []
        for (pe, pn, mh, em, mf) in grid:
            prm = ConvictionParams(p_enter=pe, persist_n=pn, min_hold=mh, edge_mult=em, market_filter=mf)
            for fname, sigs in sig_sets.items():
                W, _, port = self.run(sigs, prm, sz)
                pre = port.loc[port.index < split]
                m = metrics_for(pre["ret"], W.loc[pre.index], self.rets.reindex(pre.index), self.ppy)
                rows.append({"feature_set": fname, **prm.as_dict(), "pre_sharpe": m["sharpe"],
                             "pre_return": m["total_return"], "pre_mdd": m["max_drawdown"], "pre_trades": m["n_trades"]})
        df = pd.DataFrame(rows)
        min_trades = int(g.get("min_trades", 8))
        df["eligible"] = df["pre_trades"] >= min_trades
        return df.sort_values(["eligible", "pre_sharpe"], ascending=False).reset_index(drop=True)


def window_metrics(ret: pd.Series, w: pd.DataFrame, rets: pd.DataFrame, ppy: float, start, end=None) -> dict:
    sl = ret.loc[(ret.index >= start) & ((ret.index <= end) if end is not None else True)]
    if len(sl) < 10:
        return {}
    return metrics_for(sl, w.reindex(sl.index).fillna(0.0), rets.reindex(sl.index), ppy)


def run_research(cfg: dict, refresh: bool = False) -> dict:
    R = Research(cfg, refresh)
    rc = R.rcfg
    sz = SizingParams(**rc.get("sizing", {}))
    fsets = rc.get("feature_sets", {"core": ["ret", "rv6", "rv42", "volz"]})
    log.info("computing walk-forward signals for %d feature sets", len(fsets))
    sig_sets = {name: R.signals(fs) for name, fs in fsets.items()}
    any_sigs = next(iter(sig_sets.values()))
    oos_start = min(s.index[0] for s in any_sigs.values())
    end = max(s.index[-1] for s in any_sigs.values())
    split = oos_start + (end - oos_start) / 2
    grid = R.select(sig_sets, split, sz)
    best = grid.iloc[0]
    prm = ConvictionParams(p_enter=float(best.p_enter), persist_n=int(best.persist_n), min_hold=int(best.min_hold),
                           edge_mult=float(best.edge_mult), market_filter=bool(best.market_filter))
    fname = best.feature_set
    W, single, port = R.run(sig_sets[fname], prm, sz)

    # v0.1 baseline re-run on the same (v0.2) data so the comparison is apples to apples
    v1 = {}
    v1_mcfg = {**cfg["model"], "features": ["ret", "logvol"], "regime_positions": [0.0, 0.0, 1.0],
               "min_edge_bps": 2.0, "rebalance_band": 0.25, "vol_window": 6}
    for s in R.tokens:
        v1[s] = walk_forward(R.data[s]["close"], v1_mcfg, R.bcfg, s).frame

    windows = {"heldout": (split, None), "full": (oos_start, None)}
    table = {}
    for s in R.tokens:
        r = R.rets[s]
        s2 = simulate(single[s].to_frame(s), r.to_frame(s), R.cost_side)
        w2 = single[s].to_frame(s)
        w1 = v1[s]["pos"].to_frame(s)
        r1 = v1[s]["strat_ret"]
        hold = r.reindex(s2.index)
        table[s] = {}
        tok_windows = {"heldout": (split, None), "full": (single[s].index[0], None)}
        for wn, (a, b) in tok_windows.items():
            table[s][wn] = {
                "v0.1": window_metrics(r1, w1, r.to_frame(s), R.ppy, a, b),
                "v0.2": window_metrics(s2["ret"], w2, r.to_frame(s), R.ppy, a, b),
                "hold": window_metrics(hold, pd.DataFrame({s: 1.0}, index=hold.index), r.to_frame(s), R.ppy, a, b),
            }
    # portfolio level: v0.2 allocator vs equal-weight v0.1 sleeves vs equal-weight hold
    idx = port.index
    v1_rets = pd.DataFrame({s: v1[s]["strat_ret"] for s in R.tokens}).reindex(idx)
    v1_port = v1_rets.mean(axis=1, skipna=True).fillna(0.0)
    avail = R.rets.reindex(idx).notna() & pd.DataFrame({s: idx >= any_sigs[s].index[0] for s in R.tokens}, index=idx)
    hold_port = (R.rets.reindex(idx).where(avail)).mean(axis=1, skipna=True).fillna(0.0)
    v1_W = pd.DataFrame({s: v1[s]["pos"] for s in R.tokens}).reindex(idx).fillna(0.0) / len(R.tokens)
    table["PORTFOLIO"] = {}
    for wn, (a, b) in windows.items():
        table["PORTFOLIO"][wn] = {
            "v0.1": window_metrics(v1_port, v1_W, R.rets.reindex(idx), R.ppy, a, b),
            "v0.2": window_metrics(port["ret"], W, R.rets.reindex(idx), R.ppy, a, b),
            "hold": window_metrics(hold_port, avail.astype(float), R.rets.reindex(idx), R.ppy, a, b),
        }
    # Post-hoc overfitting diagnostic (NOT used for selection): how do all grid rows do on the held-out half?
    post = []
    for _, row in grid.iterrows():
        p2 = ConvictionParams(p_enter=float(row.p_enter), persist_n=int(row.persist_n), min_hold=int(row.min_hold),
                              edge_mult=float(row.edge_mult), market_filter=bool(row.market_filter))
        W2, _, port2 = R.run(sig_sets[row.feature_set], p2, sz)
        sl = port2.loc[port2.index >= split, "ret"]
        post.append(compute_metrics(sl, pd.Series(1.0, index=sl.index), R.ppy)["sharpe"])
    grid["post_sharpe_diagnostic"] = post
    elig = grid[grid.eligible]
    diag = {"spearman_pre_vs_post": float(elig["pre_sharpe"].rank().corr(elig["post_sharpe_diagnostic"].rank())),
            "chosen_post_rank_pct": float((elig["post_sharpe_diagnostic"] < grid.loc[0, "post_sharpe_diagnostic"]).mean()),
            "median_post_sharpe_all": float(elig["post_sharpe_diagnostic"].median()),
            "median_post_sharpe_top10_pre": float(elig.head(10)["post_sharpe_diagnostic"].median()),
            "post_sharpe_by_feature_set": elig.groupby("feature_set")["post_sharpe_diagnostic"].median().to_dict(),
            "post_sharpe_by_market_filter": elig.groupby("market_filter")["post_sharpe_diagnostic"].median().to_dict()}
    out = resolve(cfg, "reports/v0.2")
    out.mkdir(parents=True, exist_ok=True)
    grid.to_csv(out / "selection_grid.csv", index=False)
    W.to_csv(out / "portfolio_weights.csv")
    port.to_csv(out / "portfolio_returns.csv")
    result = {"split": str(split), "oos_start": str(oos_start), "end": str(end), "feature_set": fname,
              "features": fsets[fname], "params": prm.as_dict(), "sizing": sz.__dict__,
              "avg_exposure_full": float(port["exposure"].mean()),
              "grid_top5": grid.head(5).to_dict("records"), "overfit_diagnostic": diag, "table": table}
    (out / "metrics.json").write_text(json.dumps(result, indent=2, default=str))
    png = plot_v02(R, single, v1, port, v1_port, hold_port, split, str(out / "equity_v0.2.png"))
    result["chart"] = png
    (out / "comparison.md").write_text(render_table(result))
    return result


def render_table(res: dict) -> str:
    L = [f"# v0.1 vs v0.2  (split {res['split'][:16]} UTC; thresholds chosen before split only)",
         f"feature set: {res['feature_set']} {res['features']}", f"params: {res['params']}",
         f"overfit diagnostic (post-hoc, not used to choose): {res.get('overfit_diagnostic')}", ""]
    for wn, title in (("heldout", "HELD-OUT second half"), ("full", "Full walk-forward OOS")):
        L += [f"## {title}", "", "| token | v0.1 ret | v0.2 ret | hold ret | v0.1 Sharpe | v0.2 Sharpe | hold Sharpe | "
              "v0.1 MDD | v0.2 MDD | hold MDD | v0.1 trades | v0.2 trades |", "|" + "---|" * 12]
        for s, d in res["table"].items():
            a, b, h = d[wn].get("v0.1", {}), d[wn].get("v0.2", {}), d[wn].get("hold", {})
            if not b:
                continue
            f = lambda m, k, p: (f"{m[k]:+.1%}" if p else f"{m[k]:.2f}") if m else "n/a"
            L.append(f"| {s} | {f(a,'total_return',1)} | {f(b,'total_return',1)} | {f(h,'total_return',1)} | "
                     f"{f(a,'sharpe',0)} | {f(b,'sharpe',0)} | {f(h,'sharpe',0)} | {f(a,'max_drawdown',1)} | "
                     f"{f(b,'max_drawdown',1)} | {f(h,'max_drawdown',1)} | {a.get('n_trades','n/a')} | {b.get('n_trades','n/a')} |")
        L.append("")
    return "\n".join(L)


def plot_v02(R, single, v1, port, v1_port, hold_port, split, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.dates as mdates
    import matplotlib.pyplot as plt

    panels = R.tokens + ["PORTFOLIO"]
    fig, axes = plt.subplots(4, 2, figsize=(14, 15), squeeze=False)
    for ax, s in zip(axes.flat, panels):
        if s == "PORTFOLIO":
            series = {"v0.2 allocator": port["ret"], "v0.1 equal-weight": v1_port, "Hold equal-weight": hold_port}
        else:
            r = R.rets[s]
            s2 = simulate(single[s].to_frame(s), r.to_frame(s), R.cost_side)["ret"]
            series = {"v0.2": s2, "v0.1": v1[s]["strat_ret"].reindex(s2.index).fillna(0.0),
                      "Hold": r.reindex(s2.index).fillna(0.0)}
        for (lab, rr), col, ls in zip(series.items(), ["#1f4e79", "#e07b00", "#888"], ["-", "-", "--"]):
            eq = (1 + rr.fillna(0.0)).cumprod()
            ax.plot(eq.index, eq, label=lab, color=col, ls=ls, lw=1.5 if col == "#1f4e79" else 1.0)
        ax.axvline(split, color="k", lw=0.8, ls=":")
        ax.text(split, ax.get_ylim()[1], " held-out →", fontsize=8, va="top")
        ax.set_title(s, fontsize=11, fontweight="bold" if s == "PORTFOLIO" else None)
        ax.set_yscale("log")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8, loc="lower left")
        loc = mdates.AutoDateLocator(maxticks=6)
        ax.xaxis.set_major_locator(loc)
        ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(loc))
    axes.flat[-1].axis("off")
    fig.suptitle("Quant Markov Floor v0.2: walk-forward OOS growth of $1 (dotted line = start of held-out half)", fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path
