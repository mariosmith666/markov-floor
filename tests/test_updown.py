import math

import numpy as np
import pandas as pd
import pytest

from markov_floor.updown.hedge import Position, apply_floor, fill_from_book, hedge_shares
from markov_floor.updown.model import EDGES, MarkovUpDown, bin_of, gbm_p_up, up_vector, window_paths
from markov_floor.updown.polymarket import fee_per_share, window_start


# ------------------------------------------------------------------ the user's example
def test_user_example_hedge():
    pos = Position()
    pos.buy("Up", 100, 0.64)                       # 100 Up for $64 total
    assert pos.loss_if("Down") == pytest.approx(64)
    H = hedge_shares(l_now=64, l_max=44, c_opp=0.50)
    assert H == 40
    pos.buy("Down", H, 0.50)
    assert pos.loss_if("Down") == pytest.approx(44)     # max loss 64 -> 44
    assert pos.pnl("Up") == pytest.approx(16)           # Up wins: 100 - 84
    assert pos.worst_loss() == pytest.approx(44)


def test_hedge_with_fees_and_edge_cases():
    c = 0.50 + fee_per_share(0.50, 0.05)            # 15m fee: 0.05 * 0.25 = 0.0125/share
    assert hedge_shares(64, 44, c) == math.ceil(20 / (1 - c)) == 42
    assert hedge_shares(64, 70, 0.5) == 0           # already within cap
    assert hedge_shares(64, 44, 1.0) == 0           # hedge can't reduce loss


def test_apply_floor_partial_fills_walk_book():
    pos = Position()
    pos.buy("Up", 100, 0.64)
    res = apply_floor(pos, 44, [(0.50, 25), (0.52, 100)])
    # 25 @0.50 reduce loss by 12.5 -> 51.5; then need ceil(7.5/0.48)=16 @0.52
    assert res["hedged"] == 25 + 16
    assert pos.loss_if("Down") <= 44 + 1e-9
    thin = Position()
    thin.buy("Up", 100, 0.64)
    res = apply_floor(thin, 44, [(0.50, 10)])        # not enough depth: partial
    assert res["hedged"] == 10 and thin.loss_if("Down") == pytest.approx(59)


def test_fill_from_book_and_fee_formula():
    f, avg, fee = fill_from_book([(0.4, 10), (0.5, 10)], 15, lambda p: fee_per_share(p, 0.05))
    assert f == 15 and avg == pytest.approx((4 + 2.5) / 15)
    assert fee == pytest.approx(10 * 0.05 * 0.24 + 5 * 0.05 * 0.25)
    assert fee_per_share(0.5, 0.05) * 100 == pytest.approx(1.25)     # docs table: $1.25 per 100 @50c
    assert fee_per_share(0.3, 0.01) * 100 == pytest.approx(0.21)


# ------------------------------------------------------------------ model
def test_bins_and_up_vector():
    u = up_vector()
    assert u[bin_of(0.0)[()]] == 1 and u[bin_of(-0.01)[()]] == 0 and u.sum() == len(EDGES) + 1 - bin_of(0.0)[()]


def _rw(n=200_000, seed=0, drift=0.0):
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2026-01-01", periods=n, freq="1min", tz="UTC")
    r = rng.normal(drift, 1e-3, n)
    c = 50000 * np.exp(np.cumsum(r))
    o = np.r_[50000, c[:-1]]
    return pd.DataFrame({"open": o, "high": np.maximum(o, c), "low": np.minimum(o, c), "close": c}, index=idx)


def test_markov_matches_gbm_on_random_walk():
    df = _rw()
    sig = pd.Series(1e-3, index=df.index)
    starts = df.index[100:-20:3]
    ref, s, X, up, st = window_paths(df, starts, 15, sig)
    m = MarkovUpDown(n_vol_regimes=1).fit(X, s)
    np.testing.assert_allclose(m.P[0].sum(1), 1)
    for x, n in [(0.0, 15), (1.0, 10), (-2.0, 5), (3.0, 2)]:
        assert m.p_up(x, n, 1e-3)[0] == pytest.approx(gbm_p_up(x, n)[0], abs=0.06)
    assert m.p_up(0.6, 10, 1e-3)[0] > m.p_up(0.0, 10, 1e-3)[0] > m.p_up(-0.6, 10, 1e-3)[0]
    assert m.p_up(5.0, 0, 1e-3)[0] == 1.0 and m.p_up(-5.0, 0, 1e-3)[0] == 0.0
    # fractional steps interpolate
    a, b, c = m.p_up(1.0, 3, 1e-3)[0], m.p_up(1.0, 3.5, 1e-3)[0], m.p_up(1.0, 4, 1e-3)[0]
    assert min(a, c) - 1e-12 <= b <= max(a, c) + 1e-12


def test_window_paths_label_and_causality():
    df = _rw(5000)
    sig = pd.Series(1e-3, index=df.index)
    starts = df.index[[100, 200]]
    ref, s, X, up, st = window_paths(df, starts, 15, sig)
    i = df.index.get_loc(starts[0])
    exp_ref = (df["open"].iloc[i - 1] + df["close"].iloc[i - 1]) / 2
    assert ref[0] == pytest.approx(exp_ref)
    final = (df["open"].iloc[i + 14] + df["close"].iloc[i + 14]) / 2
    assert up[0] == float(final >= exp_ref)


def test_window_start_alignment():
    t = 1796356800 + 123          # 2026-12-04 04:02:03Z
    assert window_start("15m", t) == 1796356800 and window_start("5m", t) == 1796356800
    assert window_start("1h", t) == 1796356800
    assert window_start("4h", 1796346000 + 50) == 1796346000      # 8PM ET window (from Gamma)


# ---------------- study / backtest helpers
def test_ask_rounding_and_metrics():
    from markov_floor.updown.study import ask_from, brier, logloss
    assert ask_from(0.495, 0.005) == 0.50
    assert ask_from(0.501, 0.005) == 0.51
    assert ask_from(0.999, 0.005) == 0.99
    assert brier([0.5, 0.5], [0, 1]) == 0.25
    assert abs(logloss([0.5], [1]) - np.log(2)) < 1e-9


def test_run_window_entry_and_floor():
    from markov_floor.updown.study import run_window
    from markov_floor.updown.strategy import StratParams
    # model says Up 0.70 vs ask 0.55 -> buys Up; then model collapses to 0.20 -> floor buys Down
    p = np.array([0.70, 0.70, 0.20, 0.20, np.nan])
    au = np.array([0.55, 0.55, 0.25, 0.25, 0.25])
    ad = np.array([0.46, 0.46, 0.76, 0.76, 0.76])
    on = run_window(p, au, ad, "Down", 0.0, StratParams(edge_threshold=0.04, stake_usd=10, window_cap_usd=10), 1e6)
    off = run_window(p, au, ad, "Down", 0.0, StratParams(edge_threshold=0.04, stake_usd=10, window_cap_usd=10, floor=False), 1e6)
    assert on["entries"] == off["entries"] == 1
    assert on["hedges"] >= 1 and off["hedges"] == 0
    assert off["pnl"] == pytest.approx(-18 * 0.55)          # 18 shares lost
    assert on["pnl"] > off["pnl"]                           # floor capped the loss on the losing side


def test_window_cap_and_min_size():
    from markov_floor.updown.study import run_window
    from markov_floor.updown.strategy import StratParams
    p = np.full(10, 0.9)
    au = np.full(10, 0.5); ad = np.full(10, 0.51)
    r = run_window(p, au, ad, "Up", 0.05, StratParams(stake_usd=10, window_cap_usd=30, floor=False), 1e6)
    assert r["cost"] <= 30 + 1e-6 + 10    # stops adding once the cap is reached
    assert r["entries"] == 3
    tiny = run_window(p, au, ad, "Up", 0.0, StratParams(stake_usd=2, floor=False), 1e6)   # 4 shares < 5 min size
    assert tiny["entries"] == 0


def test_summarize_drawdown():
    import pandas as pd
    from markov_floor.updown.study import summarize
    res = pd.DataFrame({"pnl": [1.0, -3.0, 2.0, 0.0], "fees": [0.1] * 4, "entries": [1, 1, 1, 0], "hedges": [0] * 4,
                        "cost": [5.0, 5.0, 5.0, 0.0], "traded": [True, True, True, False]})
    s = summarize(res)
    assert s["max_drawdown_usd"] == 3.0 and s["windows_traded"] == 3 and s["pnl_usd"] == 0.0
