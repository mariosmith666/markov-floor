"""Calibration + backtests for the BTC Up/Down Markov edge.

1. Calibration (BTC-only, long history): train the minute-step transition matrix on older Coinbase 1m data, score
   p_up on held-out aligned windows at every minute vs naive base rate and the GBM/normal baseline.
2. Real-quote check (last ~30 days of resolved Polymarket markets): proxy-label agreement with actual resolutions;
   Brier of model vs the Polymarket price itself (market-implied probability).
3. Backtest on REAL Polymarket price history. NOTE: /prices-history gives ~1/min last-trade/mid prints, NOT executable
   asks or depth. We model ask = ceil_tick(price + half_spread) and an assumed depth; label results accordingly.
4. Backtest on SIMULATED quotes (GBM fair value + spread) over the long BTC test period. Clearly labelled simulated.
"""
from __future__ import annotations

import json
import math
import pickle
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .btcdata import load_btc_1m
from .hedge import Position, apply_floor, fill_from_book
from .model import MarkovUpDown, gbm_p_up, trailing_sigma, window_paths
from .polymarket import DURATIONS, fee_per_share
from .strategy import StratParams

CURRENT_FEE = {"5m": 0.05, "15m": 0.05, "1h": 0.01, "4h": 0.01}   # Gamma feeSchedule as of 2026-12-03
NMIN = {d: s // 60 for d, s in DURATIONS.items()}


def brier(p, y):
    return float(np.mean((np.asarray(p) - np.asarray(y)) ** 2))


def logloss(p, y, eps=1e-4):
    p = np.clip(np.asarray(p), eps, 1 - eps)
    y = np.asarray(y)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def aligned_starts(index: pd.DatetimeIndex, duration: str, t0, t1) -> pd.DatetimeIndex:
    step = DURATIONS[duration]
    a = int(math.ceil(pd.Timestamp(t0).timestamp() / step) * step)
    b = int(pd.Timestamp(t1).timestamp())
    if duration == "4h":            # 4h windows align to ET midnight (= 04:00/05:00 UTC); offset 1h from UTC grid in winter
        a += 3600
    return pd.to_datetime(np.arange(a, b, step), unit="s", utc=True)


def fit_model(df: pd.DataFrame, sig: pd.Series, t_end, train_days: int = 365, win: int = 60, stride: int = 10,
              n_vol: int = 3) -> MarkovUpDown:
    t_end = pd.Timestamp(t_end)
    starts = df.index[(df.index >= t_end - pd.Timedelta(days=train_days)) & (df.index < t_end - pd.Timedelta(minutes=win))]
    starts = starts[(starts.minute % stride) == 0]
    _, s, X, _, _ = window_paths(df, starts, win, sig)
    return MarkovUpDown(n_vol_regimes=n_vol).fit(X, s)


def score_windows(model: MarkovUpDown, df, sig, starts, n, base_rate):
    """Evaluate p_up at minute k = 0..n-1 (n-k minutes left). Returns long DataFrame."""
    ref, s, X, up, st = window_paths(df, starts, n, sig)
    rows = []
    for k in range(n):
        x = X[:, k]
        rows.append(pd.DataFrame({"start": st, "k": k, "left": n - k, "x": x, "sig": s, "y": up,
                                  "p_markov": model.p_up(x, n - k, s), "p_gbm": gbm_p_up(x, n - k),
                                  "p_naive": base_rate}))
    return pd.concat(rows, ignore_index=True)


def calib_table(sc: pd.DataFrame, cols=("p_naive", "p_gbm", "p_markov")) -> pd.DataFrame:
    out = []
    for name, g in [("all", sc)] + [(f"left={l}", g) for l, g in sc.groupby("left")]:
        r = {"subset": name, "n": len(g)}
        for c in cols:
            r[f"brier_{c[2:]}"] = brier(g[c], g.y)
            r[f"logloss_{c[2:]}"] = logloss(g[c], g.y)
        out.append(r)
    return pd.DataFrame(out)


def reliability_plot(sc: pd.DataFrame, cols, path: Path, title: str):
    fig, ax = plt.subplots(figsize=(6, 6))
    bins = np.linspace(0, 1, 11)
    for c in cols:
        b = np.clip(np.digitize(sc[c], bins) - 1, 0, 9)
        g = sc.groupby(b).agg(p=(c, "mean"), y=("y", "mean"), n=("y", "size"))
        g = g[g.n >= 30]
        ax.plot(g.p, g.y, "o-", label=f"{c[2:]} (Brier {brier(sc[c], sc.y):.4f})")
    ax.plot([0, 1], [0, 1], "k--", lw=0.8)
    ax.set_xlabel("predicted P(Up)"); ax.set_ylabel("observed frequency"); ax.set_title(title, fontsize=9)
    ax.legend(fontsize=8); fig.tight_layout(); fig.savefig(path, dpi=110); plt.close(fig)


# ---------------------------------------------------------------- real-quote backtest
def load_pm(duration: str, data_dir: Path):
    m = pd.read_csv(data_dir / f"pm_{duration}_markets.csv").drop_duplicates("slug")
    p = pd.read_csv(data_dir / f"pm_{duration}_prices.csv").drop_duplicates(["slug", "t"])
    return m[m.outcome.isin(["Up", "Down"])], p


def ask_from(price: float, half_spread: float, tick: float = 0.01) -> float:
    return float(min(0.99, max(tick, math.ceil(round((price + half_spread) / tick, 6)) * tick)))


def run_window(p_model_path, asks_up, asks_dn, outcome, fee_rate, prm: StratParams, depth: float):
    """Generic per-window simulation. p_model_path[k], asks_*[k] for decision minutes k (NaN = no quote).
    Returns dict with pnl, fees, n_entries, n_hedges, spent."""
    pos, spent, hedges, entries = Position(), 0.0, 0, 0
    fee = lambda q: fee_per_share(q, fee_rate, 1.0)
    for k, p in enumerate(p_model_path):
        au, ad = asks_up[k], asks_dn[k]
        if not (np.isfinite(p) and np.isfinite(au) and np.isfinite(ad)):
            continue
        side = pos.held_side()
        if prm.floor and side and hedges < prm.max_hedges:
            p_side = p if side == "Up" else 1 - p
            held = pos.up if side == "Up" else pos.down
            if p_side < pos.cost / held - prm.shrink_margin:
                opp = "Down" if side == "Up" else "Up"
                l_max = pos.loss_if(opp) * (1 - prm.tighten)
                r = apply_floor(pos, l_max, [(ad if side == "Up" else au, depth)], fee, k)
                hedges += bool(r["hedged"])
        side = pos.held_side()
        for s_, a, q in (("Up", au, p), ("Down", ad, 1 - p)):
            if hedges:                                          # once the floor engaged, no further adds
                break
            e = q - a - fee(a)
            if e >= prm.edge_threshold and spent < prm.window_cap_usd and side in (None, s_):
                sh = math.floor(min(prm.stake_usd, prm.window_cap_usd - spent) / a)
                f, avg, tf = fill_from_book([(a, depth)], sh, fee, max_price=0.99)
                if f >= 5:
                    pos.buy(s_, f, avg, tf / f, k)
                    spent += f * avg + tf
                    entries += 1
                    break
    return {"pnl": pos.pnl(outcome) if (pos.up or pos.down) else 0.0, "fees": pos.fees, "entries": entries,
            "hedges": hedges, "cost": pos.cost, "traded": bool(pos.up or pos.down)}


def summarize(res: pd.DataFrame) -> dict:
    t = res[res.traded]
    pnl = res.pnl.to_numpy()
    eq = np.cumsum(pnl)
    dd = float(np.max(np.maximum.accumulate(np.r_[0, eq]) - np.r_[0, eq])) if len(eq) else 0.0
    return {"windows": int(len(res)), "windows_traded": int(len(t)), "entries": int(res.entries.sum()),
            "hedges": int(res.hedges.sum()), "pnl_usd": round(float(pnl.sum()), 2), "fees_usd": round(float(res.fees.sum()), 2),
            "turnover_usd": round(float(res.cost.sum()), 2),
            "return_on_turnover": round(float(pnl.sum() / res.cost.sum()), 4) if res.cost.sum() else 0.0,
            "hit_rate": round(float((t.pnl > 0).mean()), 3) if len(t) else None,
            "per_window_sharpe": round(float(t.pnl.mean() / t.pnl.std()), 3) if len(t) > 2 and t.pnl.std() > 0 else None,
            "max_drawdown_usd": round(dd, 2)}


def pm_dataset(df, sig, model, duration, data_dir, latency_min=0):
    """Per market: per-minute arrays of model p_up (from Coinbase at minute close) and Polymarket price print."""
    mk, px = load_pm(duration, data_dir)
    n = NMIN[duration]
    starts = pd.to_datetime(mk.start.to_numpy(), unit="s", utc=True)
    ref, s, X, up, st = window_paths(df, starts, n, sig)
    mk = mk.set_index("start").loc[((st - pd.Timestamp(0, tz="UTC")) // pd.Timedelta(seconds=1)).to_numpy()].reset_index()
    pxg = {k: g.sort_values("t") for k, g in px.groupby("slug")}
    out = []
    for i, r in mk.iterrows():
        g = pxg.get(r.slug)
        if g is None or len(g) < 3:
            continue
        P = np.full(n, np.nan)
        tt, pp = g.t.to_numpy(), g.p_up.to_numpy()
        for k in range(n):
            t_dec = r.start + 60 * (k + latency_min)            # quote time (latency shifts quote later than signal)
            j = np.searchsorted(tt, t_dec, side="right") - 1
            if j >= 0 and t_dec - tt[j] <= 120 and k + latency_min < n:
                P[k] = pp[j]
        pm = model.p_up(X[i, :n], n - np.arange(n), s[i])
        out.append({"slug": r.slug, "start": r.start, "outcome": r.outcome, "proxy_up": up[i], "x": X[i, :n],
                    "p_model": pm, "p_gbm": gbm_p_up(X[i, :n], n - np.arange(n)), "pm_price": P,
                    "fee_rate_recorded": r.fee_rate})
    return out


def chainlink_basis(df, duration, data_dir) -> dict | None:
    """Compare the official Chainlink priceToBeat/finalPrice (Gamma eventMetadata) with the Coinbase 1m proxies."""
    p = data_dir / f"pm_{duration}_chainlink.csv"
    if not p.exists():
        return None
    cl = pd.read_csv(p).dropna()
    if cl.empty:
        return None
    cl["start"] = cl.slug.str.split("-").str[-1].astype(int)
    mid = ((df.open + df.close) / 2)
    st = pd.to_datetime(cl.start, unit="s", utc=True)
    n = NMIN[duration]
    ref_px = mid.reindex(st - pd.Timedelta(minutes=1)).to_numpy()
    fin_px = mid.reindex(st + pd.Timedelta(minutes=n - 1)).to_numpy()
    b_ref = 1e4 * (ref_px / cl.price_to_beat.to_numpy() - 1)
    b_fin = 1e4 * (fin_px / cl.final_price.to_numpy() - 1)
    ok = np.isfinite(b_ref) & np.isfinite(b_fin)
    cl_up = cl.final_price.to_numpy() >= cl.price_to_beat.to_numpy()
    cb_up = fin_px >= ref_px
    move = 1e4 * np.abs(cl.final_price.to_numpy() / cl.price_to_beat.to_numpy() - 1)
    return {"markets": int(ok.sum()), "ref_basis_bps_mean": round(float(np.mean(b_ref[ok])), 2),
            "ref_basis_bps_std": round(float(np.std(b_ref[ok])), 2),
            "change_in_basis_bps_std": round(float(np.std((b_fin - b_ref)[ok])), 2),
            "abs_move_bps_median": round(float(np.median(move[ok])), 2),
            "direction_agreement": round(float(np.mean((cl_up == cb_up)[ok])), 4),
            "disagree_when_move_lt_2bps": round(float(np.mean((cl_up != cb_up)[ok & (move < 2)])), 3) if (ok & (move < 2)).any() else None}


def backtest_pm(ds, duration, prm: StratParams, half_spread=0.005, depth=200.0, fee_rate=None, use="p_model"):
    rows = []
    fr = CURRENT_FEE[duration] if fee_rate is None else fee_rate
    for w in ds:
        au = np.array([ask_from(p, half_spread) if np.isfinite(p) else np.nan for p in w["pm_price"]])
        ad = np.array([ask_from(1 - p, half_spread) if np.isfinite(p) else np.nan for p in w["pm_price"]])
        p = w[use].copy()
        p[-1:] = np.nan                                         # no trading in the final minute (latency guard)
        r = run_window(p, au, ad, w["outcome"], fr, prm, depth)
        r.update(slug=w["slug"], start=w["start"])
        rows.append(r)
    return pd.DataFrame(rows)


def backtest_sim(sc_paths, duration, prm: StratParams, half_spread=0.01, mkt_noise=0.0, rng=None):
    """SIMULATED quotes: market fair value = GBM p_up (+ optional noise), asks = fair + half_spread rounded to tick."""
    rng = rng or np.random.default_rng(0)
    rows = []
    fr = CURRENT_FEE[duration]
    for i in range(len(sc_paths["y"])):
        fair = np.clip(sc_paths["p_gbm"][i] + mkt_noise * rng.standard_normal(len(sc_paths["p_gbm"][i])), 0.01, 0.99)
        au = np.array([ask_from(f, half_spread) for f in fair])
        ad = np.array([ask_from(1 - f, half_spread) for f in fair])
        p = sc_paths["p_markov"][i].copy(); p[-1:] = np.nan
        r = run_window(p, au, ad, "Up" if sc_paths["y"][i] else "Down", fr, prm, 200.0)
        rows.append(r)
    return pd.DataFrame(rows)


def run_study(root: Path = Path("."), test_days: int = 90, refresh: bool = False) -> dict:
    data_dir, rep = root / "data/updown", root / "reports/updown"
    rep.mkdir(parents=True, exist_ok=True)
    df = load_btc_1m(data_dir / "btc_1m.parquet", refresh=refresh)
    sig = trailing_sigma(df["close"])
    t_end = df.index[-1]
    t_test = t_end - pd.Timedelta(days=test_days)
    out = {"btc_data": {"source": "Coinbase BTC-USD 1m", "first": str(df.index[0]), "last": str(t_end), "rows": len(df)},
           "test_start": str(t_test)}

    # ---- 1. calibration on long BTC history (train strictly before t_test)
    model = fit_model(df, sig, t_test)
    base = {}
    calib = {}
    scs = {}
    for d in ("5m", "15m", "1h"):
        n = NMIN[d]
        tr = aligned_starts(df.index, d, df.index[0] + pd.Timedelta(hours=2), t_test - pd.Timedelta(minutes=n))
        _, _, _, ytr, _ = window_paths(df, tr, n, sig)
        base[d] = float(ytr.mean())
        te = aligned_starts(df.index, d, t_test, t_end - pd.Timedelta(minutes=n))
        sc = score_windows(model, df, sig, te, n, base[d])
        scs[d] = sc
        tab = calib_table(sc)
        tab.to_csv(rep / f"calibration_{d}.csv", index=False)
        calib[d] = {"test_windows": int(sc.start.nunique()), "base_rate_train": round(base[d], 4),
                    "up_rate_test": round(float(sc.groupby("start").y.first().mean()), 4),
                    **{k: round(v, 5) for k, v in tab.iloc[0].items() if k not in ("subset", "n")}}
        reliability_plot(sc, ["p_naive", "p_gbm", "p_markov"], rep / f"reliability_{d}.png",
                         f"BTC {d} Up/Down, held-out {test_days}d (all minutes), Coinbase proxy labels")
    out["calibration"] = calib
    # model skill vs GBM at minutes where it matters (|p-0.5| region)
    # ---- 2+3. real Polymarket quotes (last ~30d), model refit on everything before the PM period
    pm = {}
    for d in ("15m", "1h", "5m"):
        if not (data_dir / f"pm_{d}_markets.csv").exists():
            continue
        mk, _ = load_pm(d, data_dir)
        if len(mk) < 20:
            continue
        t_pm0 = pd.Timestamp(int(mk.start.min()), unit="s", tz="UTC")
        m_pm = fit_model(df, sig, t_pm0)
        ds = pm_dataset(df, sig, m_pm, d, data_dir)
        if not ds:
            continue
        agree = float(np.mean([(w["proxy_up"] == 1) == (w["outcome"] == "Up") for w in ds]))
        basis = chainlink_basis(df, d, data_dir)
        # calibration vs market price on minutes where a print exists
        P = np.concatenate([w["p_model"] for w in ds]); G = np.concatenate([w["p_gbm"] for w in ds])
        M = np.concatenate([w["pm_price"] for w in ds])
        Y = np.concatenate([np.full(len(w["p_model"]), float(w["outcome"] == "Up")) for w in ds])
        ok = np.isfinite(M)
        blend = 0.5 * (P + M)
        cal = pd.DataFrame({"p_markov": P[ok], "p_gbm": G[ok], "p_polymarket": M[ok], "y": Y[ok]})
        reliability_plot(cal, ["p_gbm", "p_markov", "p_polymarket"], rep / f"reliability_vs_market_{d}.png",
                         f"BTC {d}: model vs Polymarket price, last {len(ds)} resolved markets (actual resolutions)")
        leadlag = {}
        ks = range(1, NMIN[d] - 2)
        for j in (0, 1, 2):
            dsj = ds if j == 0 else pm_dataset(df, sig, m_pm, d, data_dir, latency_min=j)
            Pj = np.array([[w["p_model"][k] for k in ks] for w in dsj]); Mj = np.array([[w["pm_price"][k] for k in ks] for w in dsj])
            Yj = np.array([[float(w["outcome"] == "Up")] * len(ks) for w in dsj])
            okj = np.isfinite(Mj)
            leadlag[f"print_at_k+{j}m"] = {"brier_model_at_k": round(brier(Pj[okj], Yj[okj]), 5),
                                           "brier_print": round(brier(Mj[okj], Yj[okj]), 5)}
        prm0 = StratParams()
        grid = []
        curves = {}
        for thr in (0.02, 0.04, 0.06, 0.08, 0.10):
            for fl in (False, True):
                for lat in (0, 1):
                    dsl = ds if lat == 0 else pm_dataset(df, sig, m_pm, d, data_dir, latency_min=1)
                    prm = StratParams(edge_threshold=thr, floor=fl)
                    res = backtest_pm(dsl, d, prm)
                    s_ = summarize(res)
                    grid.append({"edge_threshold": thr, "floor": fl, "latency_min": lat, **s_})
                    curves[(thr, fl, lat)] = res.pnl.cumsum().to_numpy()
        # sensitivities at default threshold
        sens = []
        for label, kw in [("half_spread=0.01", {"half_spread": 0.01}), ("depth=50sh", {"depth": 50.0}),
                          ("legacy_fee_0.07", {"fee_rate": 0.07}), ("gbm_signal", {"use": "p_gbm"})]:
            sens.append({"variant": label, **summarize(backtest_pm(ds, d, StratParams(), **kw))})
        g = pd.DataFrame(grid); g.to_csv(rep / f"backtest_realquotes_{d}.csv", index=False)
        pd.DataFrame(sens).to_csv(rep / f"backtest_realquotes_{d}_sensitivity.csv", index=False)
        fig, ax = plt.subplots(figsize=(9, 4.5))
        for (thr, fl, lat), c in curves.items():
            if thr in (0.04, 0.08):
                ax.plot(c, label=f"thr {thr:.2f} floor={'on' if fl else 'off'} quote lag {lat}m", lw=1.4 if lat else 0.8,
                        ls="-" if fl else "--", color=("C0" if thr == 0.04 else "C1") if lat == 0 else ("C2" if thr == 0.04 else "C3"))
        ax.axhline(0, color="k", lw=0.5)
        ax.set_title(f"BTC {d}: cum. P&L ($) vs Polymarket price-history prints (+0.5c half-spread), fee rate {CURRENT_FEE[d]}\n"
                     "lag 0 = stale-print artifact (prints lag BTC); lag 1m = quote taken 1 min after the signal",
                     fontsize=9)
        ax.set_xlabel("window #"); ax.legend(fontsize=7); fig.tight_layout()
        fig.savefig(rep / f"equity_realquotes_{d}.png", dpi=110); plt.close(fig)
        pm[d] = {"markets": len(ds), "period_start_utc": str(t_pm0),
                 "proxy_vs_actual_resolution_agreement": round(agree, 4),
                 "chainlink_vs_coinbase_proxy": basis,
                 "brier_markov": round(brier(P[ok], Y[ok]), 5), "brier_gbm": round(brier(G[ok], Y[ok]), 5),
                 "brier_polymarket_price": round(brier(M[ok], Y[ok]), 5),
                 "brier_blend_markov_market": round(brier(blend[ok], Y[ok]), 5),
                 "logloss_markov": round(logloss(P[ok], Y[ok]), 5), "logloss_polymarket_price": round(logloss(M[ok], Y[ok]), 5),
                 "scored_minutes": int(ok.sum()),
                 "lead_lag_check": leadlag,
                 "default_params": prm0.as_dict(),
                 "grid_lat0": g[g.latency_min == 0].drop(columns="latency_min").to_dict("records"),
                 "grid_lat1_floor_on": g[(g.latency_min == 1) & g.floor].drop(columns=["latency_min"]).to_dict("records"),
                 "sensitivity_thr0.04_floor_on": sens}
    out["polymarket_real_quotes"] = pm

    # ---- 4. simulated-quote backtest (long BTC test period; market priced at GBM fair + spread)
    sim = {}
    for d in ("15m", "1h"):
        sc = scs[d]
        n = NMIN[d]
        piv = {c: sc.pivot(index="start", columns="k", values=c).to_numpy() for c in ("p_markov", "p_gbm")}
        piv["y"] = sc.groupby("start").y.first().to_numpy()
        rows = []
        for noise in (0.0, 0.03):
            for fl in (False, True):
                r = backtest_sim(piv, d, StratParams(floor=fl), half_spread=0.01, mkt_noise=noise)
                rows.append({"SIMULATED": True, "mkt_noise": noise, "floor": fl, **summarize(r)})
        sim[d] = rows
        pd.DataFrame(rows).to_csv(rep / f"backtest_SIMULATED_{d}.csv", index=False)
    out["simulated_quotes"] = sim

    # live model: fit on the most recent 365 days
    live_model = fit_model(df, sig, t_end + pd.Timedelta(minutes=61))
    (data_dir / "live_model.pkl").write_bytes(pickle.dumps(live_model))
    (rep / "study.json").write_text(json.dumps(out, indent=1, default=str))
    return out
