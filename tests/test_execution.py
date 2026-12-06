import json
import os

import pytest

from markov_floor.execution.engine import LIVE_ACK, PaperBook, live_allowed
from markov_floor.execution.risk import RiskManager
from markov_floor.execution.wallets import KeypairFileSigner, Wallet


def cfg(dry=True, live=False):
    return {"execution": {"dry_run": dry, "live_enabled": live}}


def test_live_requires_every_gate(monkeypatch):
    monkeypatch.delenv("MARKOV_FLOOR_LIVE_ACK", raising=False)
    assert not live_allowed(cfg(), True)[0]
    assert not live_allowed(cfg(False, False), True)[0]
    assert not live_allowed(cfg(False, True), True)[0]          # env ack missing
    monkeypatch.setenv("MARKOV_FLOOR_LIVE_ACK", LIVE_ACK)
    assert not live_allowed(cfg(False, True), False)[0]         # no --live flag
    assert live_allowed(cfg(False, True), True)[0]


def test_risk_kill_cap_and_daily_loss(tmp_path):
    rm = RiskManager(tmp_path / "KILL", 25, 50, tmp_path / "risk.json")
    d = rm.check(100)
    assert d.allowed and d.usd == 25
    (tmp_path / "KILL").write_text("x")
    assert not rm.check(10).allowed
    (tmp_path / "KILL").unlink()
    rm.update_equity(1000)
    rm.update_equity(940)
    assert not rm.check(10).allowed and "daily loss" in rm.check(10).reason


def test_paper_book_roundtrip(tmp_path):
    w = Wallet("w", "keypair_file", tokens=["SOL"], capital_fraction=1.0)
    book = PaperBook(tmp_path / "b.json", [w], 1000)
    book.fill("w", "SOL", 100, 50.0, 20)
    assert book.state["w"]["cash"] == 900
    book.fill("w", "SOL", -1e9, 50.0, 20)          # sell everything
    assert book.state["w"]["qty"]["SOL"] == 0
    assert book.equity("w", {"SOL": 50}) < 1000     # costs paid twice


def test_signer_never_leaks_secret(tmp_path, monkeypatch):
    from solders.keypair import Keypair
    kp = Keypair()
    p = tmp_path / "k.json"
    p.write_text(json.dumps(list(bytes(kp))))
    os.chmod(p, 0o600)
    s = KeypairFileSigner(str(p))
    assert s.pubkey() == str(kp.pubkey())
    assert str(p) not in repr(s) and "redacted" in repr(s)
    os.chmod(p, 0o644)
    with pytest.raises(PermissionError):
        KeypairFileSigner(str(p)).pubkey()


def test_wallet_requires_env(monkeypatch):
    monkeypatch.delenv("NOPE_KEY", raising=False)
    w = Wallet("x", "keypair_file", keypair_path_env="NOPE_KEY")
    with pytest.raises(RuntimeError):
        w.signer()
