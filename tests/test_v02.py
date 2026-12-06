"""Tests for v0.2: features, conviction rules, sizing/allocator, and the no-peeking selection protocol."""
import numpy as np
import pandas as pd
import pytest

from markov_floor.features import build_features, regularize
from markov_floor.model import RegimeModel
from markov_floor.strategy import (ConvictionParams, SizingParams, band, conviction_flags, portfolio_weights,
                                   raw_weight, simulate, walk_forward_signals)


def ohlcv(close, seed=0):
    rng = np.random.default_rng(seed)
    return pd.DataFrame({"open": close, "high": close, "low": close, "close": close,
                         "volume": rng.lognormal(10, 1, len(close))}, index=close.index)


# ------------------------------------------------------------------ features
def test_features_causal_with_market_and_funding(regime_prices):
    close, _ = regime_prices
    df = ohlcv(close)
    sol = close * 0.5 + 10
    fund = pd.DataFrame({"funding": np.sin(np.arange(len(close) * 4) / 50) * 1e-5},
                        index=pd.date_range(close.index[0], periods=len(close) * 4, freq="1h", tz="UTC"))
    full = build_features(df, sol, fund)
    cut = close.index[700]
    part = build_features(df.loc[:cut], sol.loc[:cut], fund.loc[:cut])
    pd.testing.assert_frame_equal(full.loc[part.index], part)
    assert {"ret", "rv6", "rv18", "rv42", "volz", "sol_ret", "fund"} <= set(full.columns)


def test_volume_zscore_spike():
    idx = pd.date_range("2026-01-01", periods=200, freq="4h", tz="UTC")
    close = pd.Series(np.linspace(1, 2, 200), index=idx) * (1 + 0.01 * np.sin(np.arange(200)))
    df = ohlcv(close)
    df["volume"] = 1000.0 + np.arange(200) % 7
    df.iloc[150, df.columns.get_loc("volume")] = 1e6
    f = build_features(df)
    assert f.loc[idx[150], "volz"] > 3


def test_regularize_fills_gaps():
    idx = pd.DatetimeIndex(["2026-01-01 00:00", "2026-01-01 04:00", "2026-01-01 16:00"], tz="UTC")
    df = pd.DataFrame({"open": [1, 2, 3], "high": [1, 2, 3], "low": [1, 2, 3], "close": [1.0, 2.0, 3.0],
                       "volume": [5, 5, 5]}, index=idx)
    r = regularize(df, "4h")
    assert len(r) == 5 and r["close"].tolist() == [1, 2, 2, 2, 3] and r["volume"].tolist() == [5, 5, 0, 0, 5]


def test_expected_return_horizon(regime_prices, mcfg):
    close, _ = regime_prices
    f = build_features(ohlcv(close))[["ret", "rv6", "rv42", "volz"]]
    m = RegimeModel.from_config({**mcfg, "features": ["ret", "rv6", "rv42", "volz"]}).fit(f)
    pr = m.filtered_proba(f)
    e1, e3 = m.expected_return(pr, 1), m.expected_return(pr, 3)
    P = pr.to_numpy()
    A, mu = m.transmat, m.state_mean_returns
    manual = (P @ A) @ mu + (P @ A @ A) @ mu + (P @ A @ A @ A) @ mu
    np.testing.assert_allclose(e3.to_numpy(), manual, rtol=1e-10)
    np.testing.assert_allclose(e1.to_numpy(), (P @ A) @ mu, rtol=1e-10)


# ------------------------------------------------------------------ conviction
def sig_frame(pbull, exp_h=0.01):
    n = len(pbull)
    idx = pd.date_range("2026-01-01", periods=n, freq="4h", tz="UTC")
    pb = np.asarray(pbull, float)
    return pd.DataFrame({"p0": 1 - pb, "p1": pb, "regime": (pb > 0.5).astype(int),
                         "exp_h": np.full(n, exp_h)}, index=idx)


def test_entry_needs_probability_and_persistence():
    s = sig_frame([0.9, 0.9, 0.4, 0.9, 0.9, 0.9, 0.9])
    f = conviction_flags(s, ConvictionParams(p_enter=0.8, persist_n=3, min_hold=0, market_filter=False), 0.004)
    assert f.tolist() == [0, 0, 0, 0, 0, 1, 1]
    f = conviction_flags(s, ConvictionParams(p_enter=0.95, persist_n=1, min_hold=0, market_filter=False), 0.004)
    assert f.sum() == 0


def test_min_hold_and_hysteresis():
    s = sig_frame([0.9, 0.6, 0.3, 0.3, 0.3, 0.3])
    p = ConvictionParams(p_enter=0.8, persist_n=1, min_hold=0, exit_gap=0.3, market_filter=False)
    assert conviction_flags(s, p, 0.0).tolist() == [1, 1, 0, 0, 0, 0]       # 0.6 > p_exit 0.5 keeps it
    p = ConvictionParams(p_enter=0.8, persist_n=1, min_hold=3, exit_gap=0.3, market_filter=False)
    assert conviction_flags(s, p, 0.0).tolist() == [1, 1, 1, 0, 0, 0]       # held 3 bars despite low P(bull)


def test_edge_must_beat_round_trip_cost():
    s = sig_frame([0.95] * 5, exp_h=0.003)
    p = ConvictionParams(p_enter=0.8, persist_n=1, min_hold=0, edge_mult=1.0, market_filter=False)
    assert conviction_flags(s, p, 0.004).sum() == 0                          # 30 bps edge < 40 bps cost
    assert conviction_flags(s, p, 0.002).sum() == 5


def test_market_filter_blocks_entries():
    s = sig_frame([0.95] * 6)
    sol_bear = pd.Series([0.9, 0.9, 0.9, 0.1, 0.1, 0.9], index=s.index)
    p = ConvictionParams(p_enter=0.8, persist_n=1, min_hold=0, market_filter=True)
    assert conviction_flags(s, p, 0.0, sol_bear).tolist() == [0, 0, 0, 1, 1, 0]


# ------------------------------------------------------------------ sizing / portfolio
def test_vol_target_and_confidence():
    idx = pd.date_range("2026-01-01", periods=3, freq="4h", tz="UTC")
    flags = pd.Series([1.0, 1.0, 0.0], index=idx)
    pb = pd.Series([1.0, 0.5, 1.0], index=idx)
    rv = pd.Series([1.2, 0.6, 0.6], index=idx)
    w = raw_weight(flags, pb, rv, ConvictionParams(p_enter=0.8), SizingParams(target_vol=0.6, min_conf=0.25), 1.0)
    assert w.iloc[0] == pytest.approx(0.5)        # full confidence, vol 2x target -> half size
    assert w.iloc[1] == pytest.approx(0.25)       # confidence floor, vol on target
    assert w.iloc[2] == 0


def test_portfolio_caps_and_rotation():
    idx = pd.date_range("2026-01-01", periods=3, freq="4h", tz="UTC")
    raw = pd.DataFrame({"A": [0.9, 0.9, 0.0], "B": [0.4, 0.4, 0.4], "C": [0.4, 0.0, 0.0]}, index=idx)
    w = portfolio_weights(raw, SizingParams(per_token_cap=0.4, exposure_cap=1.0, size_band=0.0))
    assert (w.max() <= 0.4 + 1e-12).all()
    assert w.sum(axis=1).max() <= 1.0 + 1e-12
    assert w.iloc[0].sum() == pytest.approx(1.0)       # 1.2 scaled to the 1.0 cap
    assert w.loc[idx[2], "A"] == 0 and w.loc[idx[2], "B"] == pytest.approx(0.4)


def test_band_skips_small_resizes():
    assert band(np.array([0.0, 0.3, 0.33, 0.5, 0.0]), 0.1).tolist() == [0.0, 0.3, 0.3, 0.5, 0.0]


def test_simulate_costs_and_timing():
    idx = pd.date_range("2026-01-01", periods=4, freq="4h", tz="UTC")
    rets = pd.DataFrame({"A": [0.0, 0.10, 0.10, 0.10]}, index=idx)
    w = pd.DataFrame({"A": [1.0, 1.0, 0.0, 0.0]}, index=idx)
    out = simulate(w, rets, cost_rate=0.01)
    # bought at bar0 close (cost charged next bar), earns bar1 and bar2, sold at bar2 close
    assert out["ret"].tolist() == pytest.approx([0.0, 0.10 - 0.01, 0.10, -0.01])


def test_walk_forward_signals_out_of_sample(regime_prices, mcfg):
    close, _ = regime_prices
    f = build_features(ohlcv(close))[["ret", "rv6", "rv42", "volz"]]
    cfg = {**mcfg, "features": ["ret", "rv6", "rv42", "volz"]}
    a = walk_forward_signals(f.iloc[:1100], cfg, 480, 60, 6)
    b = walk_forward_signals(f, cfg, 480, 60, 6)
    assert a.index[0] == f.index[480]
    np.testing.assert_allclose(a["p1"].to_numpy()[:-60], b.loc[a.index[:-60], "p1"].to_numpy())


# ------------------------------------------------------------------ selection protocol
def test_selection_ignores_held_out_half(monkeypatch):
    """Changing returns after the split must not change which parameters are selected."""
    from markov_floor import research

    rng = np.random.default_rng(3)
    idx = pd.date_range("2026-01-01", periods=600, freq="4h", tz="UTC")
    sigs = {}
    for s in ("SOL", "AAA"):
        pb = np.clip(0.5 + 0.5 * np.sin(np.arange(600) / 15 + rng.normal()), 0, 1)
        sigs[s] = pd.DataFrame({"p0": 1 - pb, "p1": pb, "regime": (pb > 0.5).astype(int), "exp_h": 0.01,
                                "rv_ann": 0.6}, index=idx)
    rets = pd.DataFrame({s: rng.normal(0, 0.01, 600) for s in ("SOL", "AAA")}, index=idx)
    split = idx[300]

    def make(rets_):
        R = research.Research.__new__(research.Research)
        R.cfg = {"model": {"n_states": 2}}
        R.rcfg = {"p_enter": [0.6, 0.9], "persist_n": [1, 3], "min_hold": [0, 6], "edge_mult": [1.0],
                  "market_filter": [True, False], "min_trades": 1}
        R.tokens, R.cost_side, R.ppy, R.rets = ["SOL", "AAA"], 0.002, 2190, rets_
        return R

    g1 = make(rets).select({"x": sigs}, split, SizingParams())
    r2 = rets.copy()
    r2.loc[r2.index >= split] *= -5          # wreck the second half
    g2 = make(r2).select({"x": sigs}, split, SizingParams())
    cols = ["p_enter", "persist_n", "min_hold", "market_filter"]
    assert g1.loc[0, cols].tolist() == g2.loc[0, cols].tolist()
    pd.testing.assert_series_equal(g1["pre_sharpe"], g2["pre_sharpe"])


def test_exposure_cap_holds_after_banding():
    idx = pd.date_range("2026-01-01", periods=3, freq="4h", tz="UTC")
    # A is banded at 0.4 while B and C arrive: total must still respect the cap
    raw = pd.DataFrame({"A": [0.4, 0.35, 0.35], "B": [0.0, 0.4, 0.4], "C": [0.0, 0.4, 0.4]}, index=idx)
    w = portfolio_weights(raw, SizingParams(per_token_cap=0.4, exposure_cap=1.0, size_band=0.1))
    assert (w.sum(axis=1) <= 1.0 + 1e-9).all()
