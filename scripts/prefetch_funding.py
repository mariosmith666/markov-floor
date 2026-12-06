"""Prefetch/extend funding history for every token with a funding source (KuCoin by default) into data/.
Run before `study` (the study itself never calls rate-limited APIs). Incremental and resumable."""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from markov_floor.config import load_config, trade_tokens  # noqa: E402
from markov_floor.data import load_funding, load_prices  # noqa: E402

cfg = load_config()
for s in trade_tokens(cfg):
    start = max(load_prices(cfg, s).index[0], pd.Timestamp("2021-01-01", tz="UTC"))
    f = load_funding(cfg, s, start, refresh=True)
    print(s, "no funding source" if f is None else f"{len(f)} prints from {f.index[0]:%Y-%m-%d}", flush=True)
