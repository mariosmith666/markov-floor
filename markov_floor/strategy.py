"""v0.2 strategy: walk-forward regime signals, high-conviction entry/exit rules, and portfolio sizing."""
from __future__ import annotations

from dataclasses import dataclass, asdict

import numpy as np
import pandas as pd

from .model import RegimeModel


# ----------------------------------------------------------------------------- signals
def walk_forward_signals(feats: pd.DataFrame, mcfg: dict, train: int, step: int, horizon: int) -> pd.DataFrame:
    """Out-of-sample filtered regime probabilities with weekly refits. No row sees its own future.

    Columns: p0..p{n-1} (bear..bull), regime, exp_h (expected log return over `horizon` bars), exp_1.
    """
    if len(feats) < train + step:
        raise ValueError(f"need >= {train + step} feature rows, have {len(feats)}")
    parts = []
    for s in range(train, len(feats), step):
        m = RegimeModel.from_config(mcfg).fit(feats.iloc[s - train:s])
        win = feats.iloc[s - train:s + step]
        pr = m.filtered_proba(win)
        out = pr.copy()
        out["regime"] = pr.to_numpy().argmax(1)
        out["exp_h"] = m.expected_return(pr, horizon)
        out["exp_1"] = m.expected_return(pr, 1)
        parts.append(out.iloc[train:])
    return pd.concat(parts)


# ----------------------------------------------------------------------------- conviction rules
@dataclass(frozen=True)
class ConvictionParams:
    p_enter: float = 0.8          # min filtered P(bull) to enter
    persist_n: int = 3            # bull must be the most likely regime for N consecutive bars
    min_hold: int = 6             # bars to hold before an exit is allowed (except kill/market crash)
    edge_mult: float = 1.0        # expected H-bar return must exceed edge_mult * round-trip cost
    market_filter: bool = True    # no new longs (non-SOL) while SOL's own P(bear) > sol_bear_max
    sol_bear_max: float = 0.5
    exit_gap: float = 0.3         # hysteresis: exit when P(bull) < p_enter - exit_gap

    @property
    def p_exit(self) -> float:
        return max(0.2, self.p_enter - self.exit_gap)

    def as_dict(self) -> dict:
        return asdict(self)


def conviction_flags(sig: pd.DataFrame, prm: ConvictionParams, round_trip_cost: float,
                     sol_bear: pd.Series | None = None) -> pd.Series:
    """1 while in a long, 0 when flat. Pure state machine over causal inputs."""
    n = sum(c.startswith("p") and c[1:].isdigit() for c in sig.columns)
    bull_col = f"p{n - 1}"
    pb = sig[bull_col].to_numpy()
    reg = sig["regime"].to_numpy()
    edge = sig["exp_h"].to_numpy()
    bear_mkt = (sol_bear.reindex(sig.index).fillna(0.0).to_numpy() > prm.sol_bear_max
                if (prm.market_filter and sol_bear is not None) else np.zeros(len(sig), bool))
    hurdle = prm.edge_mult * round_trip_cost
    flags = np.zeros(len(sig))
    inpos, held, run = False, 0, 0
    for i in range(len(sig)):
        run = run + 1 if reg[i] == n - 1 else 0
        if inpos:
            held += 1
            if held >= prm.min_hold and (pb[i] < prm.p_exit or edge[i] < 0 or bear_mkt[i]):
                inpos, held = False, 0
        elif pb[i] >= prm.p_enter and run >= prm.persist_n and edge[i] > hurdle and not bear_mkt[i]:
            inpos, held = True, 0
        flags[i] = 1.0 if inpos else 0.0
    return pd.Series(flags, index=sig.index)


# ----------------------------------------------------------------------------- sizing
@dataclass(frozen=True)
class SizingParams:
    target_vol: float = 0.6       # annualized vol budget per position (vol targeting)
    per_token_cap: float = 0.4    # max weight in any single token (portfolio)
    exposure_cap: float = 1.0     # max total gross weight (portfolio); rest stays in USDC
    min_conf: float = 0.25        # confidence floor once in a position
    size_band: float = 0.1        # skip resizes smaller than this weight


def raw_weight(flags: pd.Series, p_bull: pd.Series, rv_ann: pd.Series, prm: ConvictionParams,
               sz: SizingParams, cap: float) -> pd.Series:
    """Confidence-weighted, vol-targeted weight while flagged long."""
    conf = ((p_bull - prm.p_exit) / (1 - prm.p_exit)).clip(sz.min_conf, 1.0)
    volw = (sz.target_vol / rv_ann.replace(0, np.nan)).clip(upper=10).fillna(0.0)
    return (flags * conf * volw).clip(0.0, cap)


def portfolio_weights(raw: pd.DataFrame, sz: SizingParams) -> pd.DataFrame:
    """Rotate capital to whichever tokens are long; scale down if total exceeds the exposure cap; band resizes."""
    w = raw.clip(upper=sz.per_token_cap).fillna(0.0)
    tot = w.sum(axis=1)
    scale = np.where(tot > sz.exposure_cap, sz.exposure_cap / tot.replace(0, np.nan), 1.0)
    w = w.mul(pd.Series(scale, index=w.index).fillna(1.0), axis=0)
    w = w.apply(lambda c: pd.Series(band(c.to_numpy(), sz.size_band), index=c.index))
    # banding can hold stale (larger) weights while other tokens are added: re-enforce the exposure cap
    tot = w.sum(axis=1)
    over = tot > sz.exposure_cap + 1e-12
    if over.any():
        w.loc[over] = w.loc[over].mul(sz.exposure_cap / tot[over], axis=0)
    return w


def band(w: np.ndarray, size_band: float) -> np.ndarray:
    out = np.zeros_like(w)
    cur = 0.0
    for i, x in enumerate(w):
        if (x == 0.0) != (cur == 0.0) or abs(x - cur) >= size_band:
            cur = x
        out[i] = cur
    return out


# ----------------------------------------------------------------------------- simulation
def simulate(weights: pd.DataFrame, rets: pd.DataFrame, cost_rate: float) -> pd.DataFrame:
    """Weights decided at bar t close earn bar t+1 returns; costs = turnover * cost_rate (per side)."""
    weights = weights.reindex(rets.index).fillna(0.0)
    held = weights.shift(1).fillna(0.0)
    turnover = weights.diff().abs()
    turnover.iloc[0] = weights.iloc[0].abs()
    gross = (held * rets.fillna(0.0)).sum(axis=1)
    cost = turnover.shift(1).fillna(0.0).sum(axis=1) * cost_rate
    out = pd.DataFrame({"ret": gross - cost, "exposure": weights.sum(axis=1), "turnover": turnover.sum(axis=1)})
    return out
