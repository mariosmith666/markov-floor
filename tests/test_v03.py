"""v0.3: exchange sources, funding normalization, incremental cache, paper-cycle safety and idempotency."""
import json

import numpy as np
import pandas as pd
import pytest

from markov_floor import sources
from markov_floor.features import build_features


class FakeResp:
    def __init__(self, js, code=200):
        self._js, self.status_code = js, code

    def json(self):
        return self._js

    def raise_for_status(self):
        pass


def test_okx_drops_unconfirmed_and_uses_quote_volume(monkeypatch):
    now = pd.Timestamp.now(tz="UTC").floor("4h")
    t_open = int((now - pd.Timedelta(hours=4)).timestamp() * 1000)      # closed bar
    t_live = int(now.timestamp() * 1000)                                  # still forming
    calls = []

    def fake_get(url, params=None, timeout=None, headers=None):
        calls.append(params)
        if params.get("after"):
            return FakeResp({"code": "0", "data": []})
        return FakeResp({"code": "0", "data": [
            [str(t_live), "2", "2", "2", "2", "10", "20", "20", "0"],
            [str(t_open), "1", "1.5", "0.5", "1.2", "10", "12", "12", "1"]]})

    monkeypatch.setattr(sources.requests, "get", fake_get)
    monkeypatch.setattr(sources, "_throttle", lambda *a: None)
    df = sources.fetch_okx("SOL-USDT")
    assert len(df) == 1 and df["close"].iloc[0] == 1.2 and df["volume"].iloc[0] == 12


def test_hyperliquid_k_prefix_rescaled(monkeypatch):
    t = int((pd.Timestamp.now(tz="UTC").floor("4h") - pd.Timedelta(hours=8)).timestamp() * 1000)
    monkeypatch.setattr(sources, "_get_json", lambda *a, **k: [{"t": t, "o": "20", "h": "21", "l": "19", "c": "20", "v": "5"}])
    df = sources.fetch_hyperliquid("kBONK")
    assert df["close"].iloc[0] == pytest.approx(0.02)


def test_coinbase_hourly_resampled_to_utc_4h(monkeypatch):
    end = pd.Timestamp.now(tz="UTC").floor("4h") - pd.Timedelta(hours=8)
    hours = pd.date_range(end - pd.Timedelta(hours=7), end, freq="1h")
    rows = [[int(h.timestamp()), 1.0, 3.0, 2.0, 2.0 + i, 1.0] for i, h in enumerate(hours)]   # t,l,h,o,c,v
    state = {"n": 0}

    def fake(url, params=None, host=None, gap=None, **k):
        state["n"] += 1
        return rows if state["n"] == 1 else []

    monkeypatch.setattr(sources, "_get_json", fake)
    df = sources.fetch_coinbase("X-USD", since=end - pd.Timedelta(hours=8))
    assert all(t.hour % 4 == 0 for t in df.index)
    assert df["close"].iloc[-1] == 2.0 + 7 and df["open"].iloc[0] == 2.0


def test_funding_normalized_per_hour():
    idx = pd.date_range("2026-01-01", periods=400, freq="4h", tz="UTC")
    close = pd.Series(np.exp(np.cumsum(np.random.default_rng(0).normal(0, 0.01, 400))), index=idx)
    df = pd.DataFrame({"open": close, "high": close, "low": close, "close": close, "volume": 1.0}, index=idx)
    t8 = pd.date_range("2026-01-01", "2026-02-01", freq="8h", tz="UTC")
    t1 = pd.date_range("2026-02-01 01:00", "2026-03-10", freq="1h", tz="UTC")
    fund = pd.DataFrame({"funding": np.r_[np.full(len(t8), 8e-4), np.full(len(t1), 1e-4)]}, index=t8.append(t1))
    f = build_features(df, None, fund)
    assert f["fund"].loc["2026-01-20"].iloc[-1] == pytest.approx(1e-4)       # 8h print of 8e-4 = 1e-4 per hour
    assert f["fund"].loc["2026-03-01"].iloc[-1] == pytest.approx(1e-4)


def test_funding_missing_before_listing_is_neutral_not_dropped():
    idx = pd.date_range("2026-01-01", periods=300, freq="4h", tz="UTC")
    close = pd.Series(np.exp(np.cumsum(np.random.default_rng(1).normal(0, 0.01, 300))), index=idx)
    df = pd.DataFrame({"open": close, "high": close, "low": close, "close": close, "volume": 1.0}, index=idx)
    fund = pd.DataFrame({"funding": [1e-4] * 50}, index=pd.date_range("2026-02-01", periods=50, freq="8h", tz="UTC"))
    full = build_features(df)
    f = build_features(df, None, fund)
    assert len(f) == len(full) and (f["fund"].loc[:"2026-01-31"] == 0).all()


def test_incremental_price_cache(monkeypatch, tmp_path):
    from markov_floor import data
    cfg = {"_root": str(tmp_path), "data": {"cache_dir": "data", "cache_ttl_hours": 0},
           "tokens": {"X": {"source": "okx", "ticker": "X-USDT"}}}
    i1 = pd.date_range("2026-01-01", periods=5, freq="4h", tz="UTC")
    i2 = pd.date_range(i1[3], periods=4, freq="4h", tz="UTC")
    mk = lambda i, v: pd.DataFrame({"open": v, "high": v, "low": v, "close": v, "volume": 1.0}, index=i)
    seen = []

    def fake_fetch(src, ticker, since):
        seen.append(since)
        return mk(i1, 1.0) if since is None else mk(i2, 2.0)

    monkeypatch.setattr("markov_floor.sources.fetch_source", fake_fetch)
    a = data.load_prices(cfg, "X")
    b = data.load_prices(cfg, "X", refresh=True)
    assert seen[0] is None and seen[1] <= i1[-1]          # second call only asks for the tail
    assert len(b) == 7 and b["close"].iloc[-1] == 2.0 and b["close"].iloc[0] == 1.0


# ------------------------------------------------------------------ paper-cycle
@pytest.fixture
def paper_env(monkeypatch, tmp_path):
    from markov_floor import paper
    from markov_floor.execution import engine
    idx = pd.date_range("2026-01-01", periods=10, freq="4h", tz="UTC")
    bar = {"i": 5}
    monkeypatch.setattr(paper, "load_prices", lambda cfg, s, refresh=False: pd.DataFrame({"close": 1.0}, index=idx[:bar["i"]]))
    calls = []

    def fake_cycle(cfg, cli_live=False, refresh=False, execute=True, use_quotes=True):
        calls.append({"cfg_dry": cfg["execution"]["dry_run"], "live": cli_live, "execute": execute})
        st = tmp_path / "state"
        st.mkdir(exist_ok=True)
        if execute:
            with open(st / "trades.csv", "a") as f:
                if f.tell() == 0:
                    f.write("time_utc,mode,wallet,symbol,usd,price,result\n")
                f.write("t,DRY,w,SOL,10,1,DRY BUY $10\n")
        (st / "floor_snapshot.json").write_text(json.dumps({
            "equity": {"w": 1001.0}, "signals": {"SOL": {"sol_p_bear": 0.2}},
            "views": [{"symbol": "SOL", "regime": "bull", "probs": [0, 0, 1], "target": 0.3, "position_usd": 10.0,
                       "pnl_usd": 1.0}]}))
        (st / "paper_book.json").write_text(json.dumps({"w": {"start": 1000.0}}))
        return []

    monkeypatch.setattr(engine, "run_cycle", fake_cycle)
    cfg = {"_root": str(tmp_path), "execution": {"dry_run": False, "live_enabled": True},
           "tokens": {"SOL": {}, "USDC": {}}}
    return paper, cfg, calls, bar, tmp_path


def test_paper_cycle_forces_dry_and_is_idempotent(paper_env, monkeypatch):
    paper, cfg, calls, bar, tmp = paper_env
    monkeypatch.delenv("MARKOV_FLOOR_LIVE_ACK", raising=False)
    out1 = paper.paper_cycle(cfg, use_quotes=False)
    out2 = paper.paper_cycle(cfg, use_quotes=False)            # same bar -> no trading
    assert calls[0] == {"cfg_dry": True, "live": False, "execute": True}
    assert calls[1]["execute"] is False and "idempotent" in out2
    assert "Trades this cycle (1)" in out1
    bar["i"] = 6                                                 # new closed bar -> trades again
    paper.paper_cycle(cfg, use_quotes=False)
    assert calls[2]["execute"] is True
    rows = (tmp / "reports/paper/cycles.csv").read_text().strip().splitlines()
    assert len(rows) == 4                                        # header + 3 cycles appended
    assert (tmp / "reports/paper/latest.md").exists()
    assert cfg["execution"]["dry_run"] is False                  # caller's config is not mutated


def test_paper_cycle_refuses_with_live_ack(paper_env, monkeypatch):
    paper, cfg, calls, *_ = paper_env
    monkeypatch.setenv("MARKOV_FLOOR_LIVE_ACK", "I_ACCEPT_THE_RISK")
    with pytest.raises(SystemExit):
        paper.paper_cycle(cfg)
    assert not calls


def test_paper_cycle_lock(paper_env, monkeypatch):
    import fcntl
    paper, cfg, calls, bar, tmp = paper_env
    monkeypatch.delenv("MARKOV_FLOOR_LIVE_ACK", raising=False)
    (tmp / "state").mkdir(exist_ok=True)
    held = open(tmp / "state" / "paper.lock", "w")
    fcntl.flock(held, fcntl.LOCK_EX | fcntl.LOCK_NB)
    assert "already running" in paper.paper_cycle(cfg)
    assert not calls
