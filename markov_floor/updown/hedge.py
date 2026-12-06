"""Settlement-floor management for a binary position (Up/Down shares paying $1 if their side wins)."""
from __future__ import annotations

import math
from dataclasses import dataclass, field


@dataclass
class Position:
    up: float = 0.0            # shares
    down: float = 0.0
    cost: float = 0.0          # USDC spent incl. fees
    fees: float = 0.0
    fills: list = field(default_factory=list)

    def loss_if(self, winner: str) -> float:
        """Loss at settlement if `winner` wins (positive = money lost)."""
        payout = self.up if winner == "Up" else self.down
        return self.cost - payout

    def worst_loss(self) -> float:
        return max(self.loss_if("Up"), self.loss_if("Down"), 0.0)

    def held_side(self) -> str | None:
        if self.up == self.down == 0:
            return None
        return "Up" if self.up >= self.down else "Down"

    def pnl(self, winner: str) -> float:
        return -self.loss_if(winner)

    def buy(self, side: str, shares: float, price: float, fee_per_share: float = 0.0, t=None):
        if shares <= 0:
            return
        if side == "Up":
            self.up += shares
        else:
            self.down += shares
        self.cost += shares * (price + fee_per_share)
        self.fees += shares * fee_per_share
        self.fills.append((t, side, shares, price, fee_per_share))


def hedge_shares(l_now: float, l_max: float, c_opp: float) -> int:
    """H = max(0, ceil((L_now - L_max) / (1 - c_opp))): opposite-side shares that cap the loss at L_max.
    c_opp is the all-in per-share cost of the opposite side (price + fee per share). No hedge if c_opp >= 1."""
    if c_opp >= 1 or l_now <= l_max:
        return 0
    return max(0, math.ceil((l_now - l_max) / (1 - c_opp) - 1e-9))


def fill_from_book(asks: list[tuple[float, float]], shares: float, fee_fn=None, max_price: float = 0.99):
    """Walk the ask ladder for up to `shares`; returns (filled, avg_price, total_fee). Partial fills allowed."""
    filled = cost = fee = 0.0
    for px, sz in asks:
        if px > max_price or filled >= shares:
            break
        take = min(sz, shares - filled)
        filled += take
        cost += take * px
        fee += take * (fee_fn(px) if fee_fn else 0.0)
    return filled, (cost / filled if filled else 0.0), fee


def apply_floor(pos: Position, l_max: float, opp_asks: list[tuple[float, float]], fee_fn=None, t=None) -> dict:
    """Tighten the loss cap to l_max by buying the opposite side, respecting depth (partial fills).
    Uses the all-in cost of the best level for H, then walks the book; re-computes H if price levels worsen."""
    side = pos.held_side()
    if side is None:
        return {"hedged": 0}
    opp = "Down" if side == "Up" else "Up"
    l_now = pos.loss_if(opp)
    bought, remaining_book = 0.0, list(opp_asks)
    for px, sz in remaining_book:
        c = px + (fee_fn(px) if fee_fn else 0.0)
        need = hedge_shares(l_now, l_max, c)
        if need <= 0:
            break
        take = min(need, sz)
        pos.buy(opp, take, px, (fee_fn(px) if fee_fn else 0.0), t)
        bought += take
        l_now = pos.loss_if(opp)
    return {"hedged": bought, "side": opp, "l_now": l_now, "l_max": l_max}
