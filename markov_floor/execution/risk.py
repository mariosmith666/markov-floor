"""Risk controls: kill switch file, per-trade cap, daily loss limit (persisted per UTC day)."""
from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path


@dataclass
class RiskDecision:
    allowed: bool
    usd: float
    reason: str = ""


class RiskManager:
    def __init__(self, kill_switch_file: Path, max_trade_usd: float, daily_loss_limit_usd: float, state_file: Path):
        self.kill_switch_file = Path(kill_switch_file)
        self.max_trade_usd = float(max_trade_usd)
        self.daily_loss_limit_usd = float(daily_loss_limit_usd)
        self.state_file = Path(state_file)

    @staticmethod
    def _today() -> str:
        return datetime.now(timezone.utc).strftime("%Y-%m-%d")

    def _state(self) -> dict:
        if self.state_file.exists():
            s = json.loads(self.state_file.read_text())
            if s.get("day") == self._today():
                return s
        return {"day": self._today(), "start_equity": None, "halted": False}

    def _save(self, s: dict) -> None:
        self.state_file.parent.mkdir(parents=True, exist_ok=True)
        self.state_file.write_text(json.dumps(s, indent=2))

    def killed(self) -> bool:
        return self.kill_switch_file.exists()

    def update_equity(self, equity_usd: float) -> dict:
        """Record equity; halts for the day once loss vs. day-start equity exceeds the limit."""
        s = self._state()
        if s["start_equity"] is None:
            s["start_equity"] = equity_usd
        s["last_equity"] = equity_usd
        s["day_pnl"] = equity_usd - s["start_equity"]
        if s["day_pnl"] <= -self.daily_loss_limit_usd:
            s["halted"] = True
        self._save(s)
        return s

    def check(self, usd: float) -> RiskDecision:
        if self.killed():
            return RiskDecision(False, 0.0, f"kill switch present: {self.kill_switch_file}")
        s = self._state()
        if s.get("halted"):
            return RiskDecision(False, 0.0, f"daily loss limit hit (day pnl {s.get('day_pnl', 0):.2f} USD)")
        if usd <= 0:
            return RiskDecision(False, 0.0, "zero size")
        capped = min(usd, self.max_trade_usd)
        return RiskDecision(True, capped, "capped" if capped < usd else "")
