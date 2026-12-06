import math

import numpy as np
import pandas as pd
import pytest

from markov_floor.updown.makersim import BtcState, MakerParams, TokenTape, sim_window


class FlatModel:
    """p_up fixed at 0.60 regardless of state."""
    def p_up(self, x, n, sig):
        return np.array([0.60])


def make_btc(start, minutes=30):
    idx = pd.date_range(pd.Timestamp(start - 600, unit="s", tz="UTC"), periods=minutes + 10, freq="1min")
    df = pd.DataFrame({"open": 100.0, "close": 100.0, "high": 100.0, "low": 100.0, "volume": 1.0}, index=idx)
    return BtcState(df, pd.Series(1e-3, index=idx))


def tape(start, end, bid, ask, bid_size_at=None, trades=()):
    T = np.arange(start - 5, end + 70, 1.0)
    book = ([[bid, 100.0]] + ([[k, v] for k, v in (bid_size_at or {}).items()]), [[ask, 100.0]])
    return TokenTape((T, np.full(len(T), bid), np.full(len(T), ask), [book] * len(T)), sorted(trades))


START = 1_800_000_000
M = {"slug": "btc-updown-5m-x", "duration": "5m", "start": START, "end": START + 300, "up": "U", "down": "D",
     "tick": 0.01, "min_size": 5}


def run(up_trades, ahead=50.0, outcome="Up", **kw):
    # Up quote target = floor(0.60 - 0.04) = 0.56; book bid 0.55 / ask 0.58; 'ahead' shares already resting at 0.56
    tapes = {"U": tape(START, START + 300, 0.55, 0.58, {0.56: ahead}, up_trades),
             "D": tape(START, START + 300, 0.30, 0.45)}             # Down target 0.36 < 0.45 ask, nobody trades
    prm = MakerParams(floor=False, **kw)
    return sim_window(M, tapes, outcome, FlatModel(), make_btc(START), prm)


def test_no_fill_without_prints():
    w, fills, orders = run([])
    assert w["filled_shares"] == 0 and fills == [] and len(orders) >= 2


def test_queue_ahead_consumed_first_and_partial():
    t0 = START + 100
    # 50 ahead; prints: 30 then 40 sells at 0.56 -> first 50 go to the queue, we get 20 of our 17-share order? (stake $10 / 0.56 = 17)
    w, fills, _ = run([(t0, 0.56, 30.0, "SELL"), (t0 + 1, 0.56, 40.0, "SELL")])
    assert sum(f["shares"] for f in fills) == 17
    assert all(f["price"] == 0.56 for f in fills)
    w2, fills2, _ = run([(t0, 0.56, 55.0, "SELL")])                 # only 5 beyond the queue
    assert sum(f["shares"] for f in fills2) == 5


def test_buy_prints_and_prints_above_price_do_not_fill():
    t0 = START + 100
    w, fills, _ = run([(t0, 0.58, 500.0, "BUY"), (t0 + 2, 0.57, 500.0, "SELL")], ahead=0.0)
    assert fills == []


def test_latency_and_cutoff():
    # orders first go live at start+60 (ext delay) + 1s; prints before that or after cutoff+cancel latency never fill
    w, fills, _ = run([(START + 30, 0.56, 500.0, "SELL"), (START + 300 - 10, 0.56, 500.0, "SELL")], ahead=0.0)
    assert fills == []
    w, fills, _ = run([(START + 62, 0.56, 500.0, "SELL")], ahead=0.0)
    assert sum(f["shares"] for f in fills) == 17
    assert w["pnl"] == pytest.approx(17 * (1 - 0.56))               # maker: no fee
    w, fills, _ = run([(START + 62, 0.56, 500.0, "SELL")], ahead=0.0, outcome="Down")
    assert w["pnl"] == pytest.approx(-17 * 0.56)


def test_window_cap_counts_resting_orders():
    t0 = START + 70
    prints = [(t0 + 10 * k, 0.56, 500.0, "SELL") for k in range(30)]
    w, fills, _ = run(prints, ahead=0.0, window_cap_usd=30.0)
    assert w["cost"] <= 30.0 + 1e-9


class DropModel:
    """p_up 0.60 for the first 2 minutes of the window, then 0.20 (state time from the delayed feed)."""
    def __init__(self):
        self.calls = 0

    def p_up(self, x, n, sig):
        return np.array([0.60 if n > 3.5 else 0.20])


def test_floor_hedge_pays_taker_fee():
    tapes = {"U": tape(START, START + 300, 0.55, 0.58, {0.56: 0.0}, [(START + 62, 0.56, 500.0, "SELL")]),
             "D": tape(START, START + 300, 0.30, 0.45)}
    w, fills, _ = sim_window(M, tapes, "Down", DropModel(), make_btc(START), MakerParams(floor=True))
    assert w["hedges"] >= 1
    assert w["taker_fees"] > 0                                   # the hedge crossed the spread at the 0.45 ask
    assert w["pnl"] > -17 * 0.56                                 # floor reduced the loss vs unhedged
