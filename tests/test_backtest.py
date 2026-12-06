import numpy as np
import pandas as pd

from markov_floor.backtest import apply_band, compute_metrics, walk_forward


def test_metrics_known_values():
    rets = pd.Series([0.1, -0.05, 0.0, 0.1])
    pos = pd.Series([1, 1, 0, 1, ])
    m = compute_metrics(rets, pd.Series([1, 1, 1, 1]), periods_per_year=4)
    assert abs(m["total_return"] - (1.1 * 0.95 * 1.0 * 1.1 - 1)) < 1e-12
    assert abs(m["max_drawdown"] - (-0.05)) < 1e-12
    assert abs(m["cagr"] - m["total_return"]) < 1e-12   # exactly one year


def test_win_rate_counts_trades():
    rets = pd.Series([0.0, 0.02, 0.01, 0.0, -0.03, 0.0])
    pos = pd.Series([1, 1, 0, 1, 0, 0])   # held next bar: trades over bars 1-2 and bar 4
    m = compute_metrics(rets, pos, 365)
    assert m["n_trades"] == 2 and m["win_rate"] == 0.5


def test_band_hysteresis():
    tgt = np.array([0.0, 0.1, 0.6, 0.7, 0.4, 1.0, 0.0])
    assert apply_band(tgt, 0.25).tolist() == [0.0, 0.0, 0.6, 0.6, 0.6, 1.0, 0.0]


def test_walk_forward_out_of_sample_and_costs(regime_prices, mcfg, bcfg):
    close, _ = regime_prices
    res = walk_forward(close, mcfg, bcfg, "SYN")
    f = res.frame
    assert f.index[0] > close.index[bcfg["train_bars"]]          # only out-of-sample bars
    assert res.metrics["sharpe"] > res.metrics["bh_sharpe"]      # regimes are learnable here
    # zero-cost run must do at least as well as the costed run
    free = walk_forward(close, mcfg, {**bcfg, "fee_bps": 0, "slippage_bps": 0}, "SYN")
    assert free.frame["equity"].iloc[-1] >= f["equity"].iloc[-1]


def test_walk_forward_no_lookahead(regime_prices, mcfg, bcfg):
    """Positions up to time T must not change when future data is appended."""
    close, _ = regime_prices
    a = walk_forward(close.iloc[:1000], mcfg, bcfg).frame
    b = walk_forward(close, mcfg, bcfg).frame
    common = a.index[:-1]
    np.testing.assert_allclose(a.loc[common, "pos"], b.loc[common, "pos"])
