"""Shared strategy parameters for the backtest and the live paper loop."""
from __future__ import annotations

from dataclasses import dataclass, asdict


@dataclass(frozen=True)
class StratParams:
    edge_threshold: float = 0.04     # min (model prob - ask - fee per share) to buy
    stake_usd: float = 10.0          # per entry
    window_cap_usd: float = 50.0     # max spend per window (entries + hedges count toward risk, entries capped here)
    shrink_margin: float = 0.05      # floor trigger: held side's model value < avg cost - margin
    tighten: float = 0.3             # L_max = L_now * (1 - tighten)
    max_hedges: int = 2
    depth_levels: int = 5
    no_trade_last_s: float = 30.0    # latency guard: no new orders in the final seconds
    floor: bool = True

    def as_dict(self):
        return asdict(self)
