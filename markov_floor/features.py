"""v0.2 regime features. Every column at bar t uses only data up to and including bar t."""
from __future__ import annotations

import numpy as np
import pandas as pd

ALL_FEATURES = ["ret", "rv6", "rv18", "rv42", "volz", "sol_ret", "fund"]


def regularize(df: pd.DataFrame, freq: str | None = None) -> pd.DataFrame:
    """Put OHLCV on a regular grid: missing candles (no trades) get last close and zero volume."""
    if freq is None:
        step = pd.Series(df.index).diff().median()
        freq = pd.tseries.frequencies.to_offset(step)
    idx = pd.date_range(df.index[0], df.index[-1], freq=freq)
    out = df.reindex(idx)
    out["close"] = out["close"].ffill()
    for c in ("open", "high", "low"):
        out[c] = out[c].fillna(out["close"])
    out["volume"] = out["volume"].fillna(0.0)
    return out


def build_features(df: pd.DataFrame, sol_close: pd.Series | None = None, funding: pd.DataFrame | None = None,
                   vol_windows=(6, 18, 42), volz_window: int = 42) -> pd.DataFrame:
    """Return a feature frame (NaN warm-up rows dropped).

    ret      log return
    rvN      log realized vol over N bars
    volz     z-score of log(1+volume) vs. trailing volz_window bars
    sol_ret  SOL's log return on the same bar (market factor; 0 for SOL itself)
    fund     24h mean perp funding rate (Hyperliquid), aligned to bar close
    """
    close = df["close"]
    r = np.log(close).diff()
    out = pd.DataFrame({"ret": r}, index=df.index)
    for w in vol_windows:
        out[f"rv{w}"] = np.log(r.rolling(w).std() + 1e-8)
    lv = np.log1p(df["volume"].clip(lower=0))
    mu, sd = lv.rolling(volz_window).mean(), lv.rolling(volz_window).std()
    z = (lv - mu) / sd.replace(0, np.nan)
    out["volz"] = z.mask(sd.eq(0) & mu.notna(), 0.0).clip(-5, 5)     # flat volume window -> z = 0, not NaN
    if sol_close is not None:
        sr = np.log(sol_close).diff().reindex(df.index)
        out["sol_ret"] = sr.fillna(0.0)
    if funding is not None and len(funding):
        f = funding["funding"].copy()
        # venues switch funding intervals (8h/4h/1h); normalize every print to a per-hour rate
        hours = (pd.Series(f.index, index=f.index).diff().dt.total_seconds() / 3600).bfill().clip(1, 8)
        f = f / hours
        # hourly funding -> 24h trailing mean, sampled at each bar close (only past prints)
        f24 = f.rolling("24h").mean()
        # bars before the first funding print (perp not listed yet) get 0 = neutral, so history isn't truncated
        out["fund"] = f24.reindex(df.index, method="ffill").fillna(0.0)
    return out.replace([np.inf, -np.inf], np.nan).dropna()


def realized_vol_ann(feats: pd.DataFrame, bars_per_year: float, col: str = "rv42") -> pd.Series:
    return np.exp(feats[col]) * np.sqrt(bars_per_year)
