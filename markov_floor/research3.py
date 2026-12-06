"""v0.3 research: wide universe, long history, rolling-origin selection with a final untouched held-out period.

Protocol
  * Model fits are walk-forward per token (90d train, weekly refit) -> causal regime signals.
  * DEV period  = [dev_start, holdout_start). HELD-OUT = [holdout_start, end]: never used for any choice.
  * Rolling origin inside DEV: for each validation window k, configs are ranked on everything before it
    (expanding) and the winner's next-window result is recorded (honest estimate of the *procedure*).
  * Rank stability: Spearman correlation of config rankings between validation windows, top-decile overlap.
  * Final config = best on all of DEV; then reported once on HELD-OUT and on the full period.
"""
from __future__ import annotations

import hashlib
import itertools
import json
import logging
import os
import pickle
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from .backtest import compute_metrics, walk_forward
from .config import resolve, trade_tokens
from .data import bars_per_year, load_funding_cached, load_prices
from .features import build_features, realized_vol_ann, regularize
from .research import metrics_for
from .strategy import (ConvictionParams, SizingParams, band, conviction_flags, portfolio_weights, raw_weight,
                       simulate, walk_forward_signals)

log = logging.getLogger(__name__)
logging.getLogger("hmmlearn").setLevel(logging.ERROR)


# ----------------------------------------------------------------------------- workers (top level for pickling)
def _signal_job(args):
    sym, fname, cols, data, sol_close, funding, mcfg, train, step, horizon, ppy = args
    logging.getLogger("hmmlearn").setLevel(logging.ERROR)
    f = build_features(data, sol_close, funding)
    if "fund" in f.columns:
        pass
    keep = list(dict.fromkeys(cols + ["rv42"]))
    f = f[keep].dropna()
    sig = walk_forward_signals(f, {**mcfg, "features": cols}, train, step, horizon)
    sig["rv_ann"] = realized_vol_ann(f, ppy).reindex(sig.index)
    return sym, fname, sig


def _v1_job(args):
    sym, close, mcfg, bcfg = args
    logging.getLogger("hmmlearn").setLevel(logging.ERROR)
    fr = walk_forward(close, mcfg, bcfg, sym).frame
    return sym, fr[["pos", "strat_ret"]]


_G: dict = {}


def _init_grid(sig_sets, rets, cost_side, n_states, sz):
    _G.update(sig_sets=sig_sets, rets=rets, cost=cost_side, n=n_states, sz=sz)


def _grid_job(key):
    fname, prm = key
    W, port = run_portfolio(_G["sig_sets"][fname], prm, _G["sz"], _G["rets"], _G["cost"], _G["n"])
    return key, port["ret"], W


def run_portfolio(sigs: dict, prm: ConvictionParams, sz: SizingParams, rets: pd.DataFrame, cost_side: float,
                  n_states: int):
    sol_bear = sigs["SOL"]["p0"] if "SOL" in sigs else None
    raw = {}
    for s, sig in sigs.items():
        flags = conviction_flags(sig, prm, 2 * cost_side, None if s == "SOL" else sol_bear)
        raw[s] = raw_weight(flags, sig[f"p{n_states - 1}"], sig["rv_ann"], prm, sz, sz.per_token_cap)
    R = pd.DataFrame(raw).reindex(rets.index).fillna(0.0)
    W = portfolio_weights(R, sz)
    return W, simulate(W, rets, cost_side)


# ----------------------------------------------------------------------------- main pipeline
class Study:
    def __init__(self, cfg: dict, refresh: bool = False):
        self.cfg, self.rc = cfg, cfg.get("research3", {})
        self.tokens = trade_tokens(cfg)
        self.bcfg = cfg["backtest"]
        self.n = int(cfg["model"]["n_states"])
        self.cost_side = (float(self.bcfg["fee_bps"]) + float(self.bcfg["slippage_bps"])) / 1e4
        self.horizon = int(cfg["research"].get("horizon", 6))
        self.data = {s: regularize(load_prices(cfg, s, refresh), "4h") for s in self.tokens}
        self.sol = self.data["SOL"]["close"]
        self.funding = {s: load_funding_cached(cfg, s) for s in self.tokens}   # run scripts/prefetch_funding.py first
        self.ppy = bars_per_year(self.sol.index)
        idx = pd.DatetimeIndex(sorted(set().union(*[d.index for d in self.data.values()])))
        self.rets = pd.DataFrame({s: self.data[s]["close"].pct_change() for s in self.tokens}).reindex(idx)
        self.cache = resolve(cfg, "data/signals_v03")
        self.cache.mkdir(parents=True, exist_ok=True)
        self.workers = int(self.rc.get("workers", max(1, (os.cpu_count() or 2) - 1)))

    def _key(self, *parts) -> str:
        return hashlib.md5(json.dumps(parts, default=str, sort_keys=True).encode()).hexdigest()[:12]

    def signals(self, fsets: dict) -> dict:
        train, step = int(self.bcfg["train_bars"]), int(self.bcfg["refit_every"])
        out = {f: {} for f in fsets}
        jobs = []
        for fname, fs in fsets.items():
            for s in self.tokens:
                fund = self.funding.get(s)
                cols = [c for c in fs if not (c == "sol_ret" and s == "SOL") and not (c == "fund" and fund is None)]
                key = self._key(s, cols, str(self.data[s].index[-1]), len(self.data[s]), self.cfg["model"], train, step,
                                self.horizon, None if fund is None else str(fund.index[0]))
                p = self.cache / f"{s}_{fname}_{key}.pkl"
                if p.exists():
                    out[fname][s] = pickle.loads(p.read_bytes())
                    continue
                jobs.append((p, (s, fname, cols, self.data[s], None if s == "SOL" else self.sol, fund,
                                 self.cfg["model"], train, step, self.horizon, self.ppy)))
        log.info("signals: %d cached, %d to compute on %d workers", sum(len(v) for v in out.values()), len(jobs), self.workers)
        if jobs:
            with ProcessPoolExecutor(self.workers) as ex:
                for (p, _), (s, fname, sig) in zip(jobs, ex.map(_signal_job, [j for _, j in jobs])):
                    p.write_bytes(pickle.dumps(sig))
                    out[fname][s] = sig
        return out

    def v1_baseline(self) -> dict:
        mcfg = {**self.cfg["model"], "features": ["ret", "logvol"], "regime_positions": [0.0, 0.0, 1.0],
                "min_edge_bps": 2.0, "rebalance_band": 0.25, "vol_window": 6}
        p = self.cache / f"v1_{self._key([str(self.data[s].index[-1]) for s in self.tokens], mcfg, self.bcfg)}.pkl"
        if p.exists():
            return pickle.loads(p.read_bytes())
        with ProcessPoolExecutor(self.workers) as ex:
            res = dict(ex.map(_v1_job, [(s, self.data[s]["close"], mcfg, self.bcfg) for s in self.tokens]))
        p.write_bytes(pickle.dumps(res))
        return res


def _sharpe(r: pd.Series, ppy: float) -> float:
    r = r.dropna()
    return float(r.mean() / r.std() * np.sqrt(ppy)) if len(r) > 10 and r.std() > 0 else 0.0


def _trades_in(W: pd.DataFrame, a, b) -> int:
    w = W.loc[(W.index >= a) & (W.index < b)]
    held = w > 0
    return int(((held) & (~held.shift(1, fill_value=False))).sum().sum())


def run_study(cfg: dict, refresh: bool = False) -> dict:
    S = Study(cfg, refresh)
    rc = S.rc
    sz = SizingParams(**cfg["research"].get("sizing", {}))
    fsets = rc["feature_sets"]
    sig_sets = S.signals(fsets)
    dev_start = pd.Timestamp(rc.get("dev_start", "2022-01-01"), tz="UTC")
    hold_start = pd.Timestamp(rc.get("holdout_start", "2026-01-01"), tz="UTC")
    end = S.rets.index[-1]
    folds = [(pd.Timestamp(a, tz="UTC"), pd.Timestamp(b, tz="UTC")) for a, b in rc["val_windows"]]
    min_tr = int(rc.get("min_trades_per_year", 10))

    grid = list(itertools.product(rc.get("p_enter", [0.6, 0.7, 0.8, 0.9]), rc.get("persist_n", [1, 3, 6]),
                                  rc.get("min_hold", [0, 6, 12]), rc.get("edge_mult", [1.0, 2.0]),
                                  rc.get("market_filter", [True, False])))
    keys = [(f, ConvictionParams(p_enter=pe, persist_n=pn, min_hold=mh, edge_mult=em, market_filter=mf))
            for f in fsets for (pe, pn, mh, em, mf) in grid]
    log.info("grid: %d configs", len(keys))
    rets_all, Ws = {}, {}
    with ProcessPoolExecutor(S.workers, initializer=_init_grid,
                             initargs=(sig_sets, S.rets, S.cost_side, S.n, sz)) as ex:
        for key, r, W in ex.map(_grid_job, keys, chunksize=4):
            rets_all[key] = r
            Ws[key] = W.astype("float32")

    def score(key, a, b):
        r = rets_all[key]
        r = r.loc[(r.index >= a) & (r.index < b)]
        yrs = max(len(r) / S.ppy, 1e-9)
        ok = _trades_in(Ws[key], a, b) >= min_tr * yrs
        return _sharpe(r, S.ppy), ok

    rows = []
    for k in keys:
        row = {"feature_set": k[0], **k[1].as_dict()}
        row["dev_sharpe"], row["dev_ok"] = score(k, dev_start, hold_start)
        for i, (a, b) in enumerate(folds):
            row[f"val{i}_sharpe"], _ = score(k, a, b)
            row[f"pre{i}_sharpe"], row[f"pre{i}_ok"] = score(k, dev_start, a)
        row["holdout_sharpe_diag"], _ = score(k, hold_start, end + pd.Timedelta(hours=4))
        rows.append(row)
    G = pd.DataFrame(rows)

    # rolling-origin: choose on [dev_start, fold start), record next-window result
    ro = []
    for i, (a, b) in enumerate(folds):
        elig = G[G[f"pre{i}_ok"]]
        best = elig.sort_values(f"pre{i}_sharpe", ascending=False).iloc[0]
        ro.append({"fold": i, "tune": f"{dev_start.date()}..{a.date()}", "validate": f"{a.date()}..{b.date()}",
                   "chosen": f"{best.feature_set} pe={best.p_enter} pn={best.persist_n} mh={best.min_hold} "
                             f"em={best.edge_mult} mf={best.market_filter}",
                   "tune_sharpe": round(best[f"pre{i}_sharpe"], 2), "val_sharpe": round(best[f"val{i}_sharpe"], 2),
                   "val_rank_pct": round(float((G[f"val{i}_sharpe"] < best[f"val{i}_sharpe"]).mean()), 2),
                   "median_val_sharpe_all": round(float(G[f"val{i}_sharpe"].median()), 2)})
    vcols = [f"val{i}_sharpe" for i in range(len(folds))]
    rk = G[vcols].rank()
    spear = rk.corr()
    off = spear.values[np.triu_indices(len(folds), 1)]
    top = [set(G[c].nlargest(max(1, len(G) // 10)).index) for c in vcols]
    overlap = [len(top[i] & top[j]) / len(top[i]) for i in range(len(folds)) for j in range(i + 1, len(folds))]
    stab = {"pairwise_spearman_mean": float(off.mean()), "pairwise_spearman_min": float(off.min()),
            "pairwise_spearman_max": float(off.max()), "top_decile_overlap_mean": float(np.mean(overlap)),
            "spearman_matrix": spear.round(2).values.tolist(),
            "dev_vs_holdout_spearman": float(G["dev_sharpe"].rank().corr(G["holdout_sharpe_diag"].rank())),
            "median_val_sharpe_by_feature_set": G.groupby("feature_set")[vcols].median().mean(axis=1).round(2).to_dict(),
            "median_val_sharpe_by_market_filter": G.groupby("market_filter")[vcols].median().mean(axis=1).round(2).to_dict(),
            "share_of_folds_feature_set_wins": pd.Series([r["chosen"].split()[0] for r in ro]).value_counts().to_dict()}

    elig = G[G["dev_ok"]].sort_values("dev_sharpe", ascending=False)
    best = elig.iloc[0]
    prm = ConvictionParams(p_enter=float(best.p_enter), persist_n=int(best.persist_n), min_hold=int(best.min_hold),
                           edge_mult=float(best.edge_mult), market_filter=bool(best.market_filter))
    key3 = (best.feature_set, prm)
    W3, r3 = Ws[key3], rets_all[key3]

    # v0.2 frozen config on the same data
    p2 = ConvictionParams(p_enter=0.7, persist_n=1, min_hold=12, edge_mult=1.0, market_filter=True)
    key2 = ("core", p2)
    W2, r2 = Ws[key2], rets_all[key2]
    # v0.1 equal-weight sleeves
    v1 = S.v1_baseline()
    idx = S.rets.index
    oos_start = {s: sig_sets["core"][s].index[0] for s in S.tokens}
    avail = pd.DataFrame({s: (idx >= oos_start[s]) & S.rets[s].notna().to_numpy() for s in S.tokens}, index=idx)
    v1r = pd.DataFrame({s: v1[s]["strat_ret"] for s in S.tokens}).reindex(idx).where(avail)
    r1 = v1r.mean(axis=1).fillna(0.0)
    W1 = pd.DataFrame({s: v1[s]["pos"] for s in S.tokens}).reindex(idx).where(avail).fillna(0.0)
    W1 = W1.div(avail.sum(axis=1).replace(0, np.nan), axis=0).fillna(0.0)
    rh = S.rets.where(avail).mean(axis=1).fillna(0.0)

    def m(r, W, a, b):
        sl = r.loc[(r.index >= a) & (r.index < b)]
        mm = metrics_for(sl, W.reindex(sl.index).fillna(0.0), S.rets.reindex(sl.index), S.ppy)
        return {k: mm[k] for k in ("total_return", "cagr", "sharpe", "max_drawdown", "n_trades", "win_rate")}

    windows = {"full_dev+holdout": (dev_start, end + pd.Timedelta(hours=4)), "dev": (dev_start, hold_start),
               "holdout": (hold_start, end + pd.Timedelta(hours=4))}
    table = {w: {"v0.1": m(r1, W1, a, b), "v0.2": m(r2, W2, a, b), "v0.3": m(r3, W3, a, b),
                 "hold_eq": m(rh, avail.astype(float), a, b)} for w, (a, b) in windows.items()}
    # honest stitched rolling-origin result: each validation window traded with the config chosen before it
    stitched = []
    for i, (a, b) in enumerate(folds):
        row = G[G[f"pre{i}_ok"]].sort_values(f"pre{i}_sharpe", ascending=False).iloc[0]
        k = (row.feature_set, ConvictionParams(p_enter=float(row.p_enter), persist_n=int(row.persist_n),
                                               min_hold=int(row.min_hold), edge_mult=float(row.edge_mult),
                                               market_filter=bool(row.market_filter)))
        stitched.append(rets_all[k].loc[(rets_all[k].index >= a) & (rets_all[k].index < b)])
    rs = pd.concat(stitched)
    keep = ("total_return", "cagr", "sharpe", "max_drawdown")
    table["rolling_origin_stitched"] = {
        "v0.3_procedure": {k: v for k, v in compute_metrics(rs, pd.Series(1.0, index=rs.index), S.ppy).items() if k in keep},
        "v0.1": m(r1, W1, folds[0][0], folds[-1][1]), "v0.2": m(r2, W2, folds[0][0], folds[-1][1]),
        "hold_eq": {k: v for k, v in compute_metrics(rh.reindex(rs.index), pd.Series(1.0, index=rs.index), S.ppy).items() if k in keep}}

    out = resolve(cfg, "reports/v0.3")
    out.mkdir(parents=True, exist_ok=True)
    G.to_csv(out / "grid.csv", index=False)
    pd.DataFrame(ro).to_csv(out / "rolling_origin.csv", index=False)
    pd.DataFrame({"v0.1": r1, "v0.2": r2, "v0.3": r3, "hold_eq": rh}).to_csv(out / "portfolio_returns.csv")
    W3.to_csv(out / "v0.3_weights.csv")
    res = {"dev": [str(dev_start), str(hold_start)], "holdout": [str(hold_start), str(end)],
           "chosen": {"feature_set": best.feature_set, "features": fsets[best.feature_set], **prm.as_dict(),
                      "dev_sharpe": float(best.dev_sharpe)},
           "sizing": sz.__dict__, "rolling_origin": ro, "stability": stab, "table": table,
           "avg_exposure_holdout": float(W3.loc[W3.index >= hold_start].sum(axis=1).mean()),
           "n_configs": len(keys)}
    (out / "metrics.json").write_text(json.dumps(res, indent=2, default=str))
    res["chart"] = plot(S, {"v0.3": r3, "v0.2": r2, "v0.1": r1, "Hold equal-weight": rh}, W3, dev_start, hold_start,
                        folds, str(out / "equity_v0.3.png"))
    (out / "report.md").write_text(render(res))
    return res


def render(res: dict) -> str:
    L = [f"# v0.3 study ({res['n_configs']} configs)", "",
         f"DEV {res['dev'][0][:10]} .. {res['dev'][1][:10]} | HELD-OUT {res['holdout'][0][:10]} .. {res['holdout'][1][:16]} UTC", "",
         f"**Chosen (best DEV Sharpe):** {res['chosen']}", ""]
    for w, d in res["table"].items():
        L += [f"## {w}", "", "| strategy | return | CAGR | Sharpe | max DD | trades | win |", "|---|---|---|---|---|---|---|"]
        for k, v in d.items():
            tr = "-" if k.startswith("hold") or "n_trades" not in v else v["n_trades"]
            wr = "-" if k.startswith("hold") or "win_rate" not in v else f"{v['win_rate']:.0%}"
            L.append(f"| {k} | {v['total_return']:+.1%} | {v['cagr']:+.1%} | {v['sharpe']:.2f} | {v['max_drawdown']:.1%} | "
                     f"{tr} | {wr} |")
        L.append("")
    L += ["## Rolling origin", "", pd.DataFrame(res["rolling_origin"]).to_markdown(index=False), "",
          "## Stability", "", "```", json.dumps(res["stability"], indent=1), "```"]
    return "\n".join(L)


def plot(S, series: dict, W3, dev_start, hold_start, folds, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.dates as mdates
    import matplotlib.pyplot as plt

    fig, (ax, ax2) = plt.subplots(2, 1, figsize=(14, 9), gridspec_kw={"height_ratios": [3, 1]}, sharex=True)
    for (lab, r), col in zip(series.items(), ["#1f4e79", "#e07b00", "#2a9d8f", "#888"]):
        r = r.loc[r.index >= dev_start].fillna(0.0)
        ax.plot(r.index, (1 + r).cumprod(), label=lab, color=col, lw=1.8 if lab == "v0.3" else 1.0,
                ls="--" if lab.startswith("Hold") else "-")
    for i, (a, b) in enumerate(folds):
        ax.axvspan(a, b, color="#ddd" if i % 2 else "#eee", alpha=0.6, lw=0)
    ax.axvspan(hold_start, S.rets.index[-1], color="#ffe8cc", alpha=0.7, lw=0, label="held-out")
    ax.set_yscale("log")
    ax.set_title("Quant Markov Floor v0.3: portfolio growth of $1, 23 Solana tokens "
                 "(grey = rolling-origin validation windows, orange = untouched held-out)")
    ax.legend(loc="upper left", fontsize=9)
    ax.grid(alpha=0.3)
    expo = W3.loc[W3.index >= dev_start].sum(axis=1)
    ax2.fill_between(expo.index, expo, color="#1f4e79", alpha=0.5)
    nlong = (W3.loc[W3.index >= dev_start] > 0).sum(axis=1)
    ax2b = ax2.twinx()
    ax2b.plot(nlong.index, nlong, color="#e07b00", lw=0.6)
    ax2.set_ylabel("v0.3 exposure")
    ax2b.set_ylabel("# tokens long", color="#e07b00")
    ax2.grid(alpha=0.3)
    loc = mdates.AutoDateLocator(maxticks=10)
    ax2.xaxis.set_major_locator(loc)
    ax2.xaxis.set_major_formatter(mdates.ConciseDateFormatter(loc))
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path
