"""Walk-forward backtester with fees + slippage, metrics and equity charts."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .data import bars_per_year
from .model import RegimeModel, make_features


def apply_band(target: np.ndarray, band: float) -> np.ndarray:
    """Hysteresis: only move to target when the change is >= band (moves to exactly 0 or 1 always allowed)."""
    pos = np.zeros_like(target)
    cur = 0.0
    for i, t in enumerate(target):
        if abs(t - cur) >= band or (t in (0.0, 1.0) and t != cur):
            cur = t
        pos[i] = cur
    return pos


@dataclass
class BacktestResult:
    symbol: str
    frame: pd.DataFrame       # per-bar: close, ret, target, pos, strat_ret, equity, bh_equity, regime
    metrics: dict


def walk_forward(close: pd.Series, mcfg: dict, bcfg: dict, symbol: str = "") -> BacktestResult:
    feats = make_features(close, int(mcfg.get("vol_window", 6)))
    train, step = int(bcfg.get("train_bars", 540)), int(bcfg.get("refit_every", 42))
    if len(feats) < train + step:
        raise ValueError(f"{symbol}: need >= {train + step} bars, have {len(feats)}")
    sig_parts = []
    for s in range(train, len(feats), step):
        model = RegimeModel.from_config(mcfg).fit(feats.iloc[s - train:s])
        window = feats.iloc[s - train:s + step]
        sig = model.signal(model.filtered_proba(window)).iloc[train:]   # out-of-sample block only
        sig_parts.append(sig)
    sig = pd.concat(sig_parts)
    df = pd.DataFrame({"close": close.reindex(sig.index)})
    df = df.join(sig[["regime", "exp_ret", "target"]])
    df["pos"] = apply_band(df["target"].to_numpy(), float(mcfg.get("rebalance_band", 0.25)))
    simple = df["close"].pct_change().fillna(0.0)
    held = df["pos"].shift(1).fillna(0.0)                   # signal at t is traded at t's close, earns t+1
    cost_rate = (float(bcfg.get("fee_bps", 5)) + float(bcfg.get("slippage_bps", 15))) / 1e4
    turnover = df["pos"].diff().abs().fillna(df["pos"].abs())
    df["ret"] = simple
    df["strat_ret"] = held * simple - turnover.shift(1).fillna(0.0) * cost_rate
    cap = float(bcfg.get("initial_capital", 10000))
    df["equity"] = cap * (1 + df["strat_ret"]).cumprod()
    df["bh_equity"] = cap * (1 + simple).cumprod()
    m = compute_metrics(df["strat_ret"], df["pos"], bars_per_year(df.index))
    bh = compute_metrics(simple, pd.Series(1.0, index=df.index), bars_per_year(df.index))
    m.update({"bh_total_return": bh["total_return"], "bh_cagr": bh["cagr"], "bh_sharpe": bh["sharpe"],
              "bh_max_drawdown": bh["max_drawdown"], "bars": len(df),
              "start": str(df.index[0]), "end": str(df.index[-1]),
              "turnover": float(turnover.sum()), "time_in_market": float((df["pos"] > 0).mean())})
    return BacktestResult(symbol, df, m)


def compute_metrics(rets: pd.Series, pos: pd.Series, periods_per_year: float) -> dict:
    rets = rets.fillna(0.0)
    eq = (1 + rets).cumprod()
    total = float(eq.iloc[-1] - 1)
    years = len(rets) / periods_per_year
    cagr = float(eq.iloc[-1] ** (1 / years) - 1) if years > 0 and eq.iloc[-1] > 0 else -1.0
    sd = rets.std()
    sharpe = float(rets.mean() / sd * np.sqrt(periods_per_year)) if sd > 0 else 0.0
    dd = float((eq / eq.cummax() - 1).min())
    # trade-level win rate: a trade is a contiguous run of non-zero held position
    held = pos.shift(1).fillna(0.0) > 0
    trade_id = (held != held.shift()).cumsum()[held]
    trades = (1 + rets[held]).groupby(trade_id).prod() - 1 if held.any() else pd.Series(dtype=float)
    win = float((trades > 0).mean()) if len(trades) else 0.0
    return {"total_return": total, "cagr": cagr, "sharpe": sharpe, "max_drawdown": dd,
            "win_rate": win, "n_trades": int(len(trades))}


def plot_equity(results: list[BacktestResult], path: str) -> str:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.dates  # noqa: F401
    import matplotlib.pyplot as plt

    n = len(results)
    cols = 2
    rows = (n + 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(14, 3.6 * rows), squeeze=False)
    colors = {0: "#f8d7da", 1: "#fff3cd", 2: "#d4edda"}
    for ax, r in zip(axes.flat, results):
        f = r.frame
        nreg = int(f["regime"].max()) + 1
        # shade regimes (bear red / chop yellow / bull green)
        reg = f["regime"].to_numpy()
        starts = np.r_[0, np.flatnonzero(np.diff(reg)) + 1]
        ends = np.r_[starts[1:], len(reg)]
        for s, e in zip(starts, ends):
            k = int(reg[s]) if nreg == 3 else (0 if reg[s] == 0 else 2)
            ax.axvspan(f.index[s], f.index[min(e, len(f) - 1)], color=colors.get(k, "#eee"), lw=0, alpha=0.6)
        ax.plot(f.index, f["equity"], label="HMM strategy", color="#1f4e79", lw=1.6)
        ax.plot(f.index, f["bh_equity"], label="Buy & hold", color="#888", lw=1.0, ls="--")
        m = r.metrics
        ax.set_title(f"{r.symbol}  ret {m['total_return']:+.1%} (B&H {m['bh_total_return']:+.1%})  "
                     f"Sharpe {m['sharpe']:.2f}  MDD {m['max_drawdown']:.1%}", fontsize=10)
        ax.set_yscale("log")
        ax.legend(fontsize=8, loc="upper left")
        ax.grid(alpha=0.3)
        loc = matplotlib.dates.AutoDateLocator(maxticks=6)
        ax.xaxis.set_major_locator(loc)
        ax.xaxis.set_major_formatter(matplotlib.dates.ConciseDateFormatter(loc))
    for ax in list(axes.flat)[n:]:
        ax.axis("off")
    fig.suptitle("Quant Markov Floor: walk-forward out-of-sample equity (shading = regime: red bear / yellow chop / green bull)",
                 fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path
