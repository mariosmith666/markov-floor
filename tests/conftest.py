import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


@pytest.fixture
def regime_prices():
    """Synthetic series alternating a calm uptrend and a volatile downtrend (known regimes)."""
    rng = np.random.default_rng(0)
    rets, labels = [], []
    for block in range(12):
        bull = block % 2 == 0
        n = 120
        mu, sd = (0.004, 0.006) if bull else (-0.004, 0.03)
        rets.append(rng.normal(mu, sd, n))
        labels += [1 if bull else 0] * n
    r = np.concatenate(rets)
    idx = pd.date_range("2025-01-01", periods=len(r), freq="4h", tz="UTC")
    close = pd.Series(100 * np.exp(np.cumsum(r)), index=idx)
    return close, pd.Series(labels, index=idx)


@pytest.fixture
def mcfg():
    return {"n_states": 2, "vol_window": 6, "covariance_type": "diag", "n_iter": 100, "seed": 1,
            "regime_positions": [0.0, 1.0], "min_edge_bps": 0.0, "rebalance_band": 0.25}


@pytest.fixture
def bcfg():
    return {"train_bars": 480, "refit_every": 60, "fee_bps": 5, "slippage_bps": 15, "initial_capital": 10000}
