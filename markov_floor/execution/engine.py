"""Trading engine: model -> target -> risk -> paper fill (DRY RUN, default) or live Jupiter swap.

Live trading requires ALL of:
  * config execution.dry_run = false
  * config execution.live_enabled = true
  * env MARKOV_FLOOR_LIVE_ACK = "I_ACCEPT_THE_RISK"
  * the --live CLI flag
  * no kill-switch file, daily loss limit not hit
"""
from __future__ import annotations

import csv
import json
import logging
import math
import os
from dataclasses import dataclass, asdict
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from ..config import resolve
from ..data import load_prices
from ..model import RegimeModel, make_features, regime_name
from .jupiter import JupiterClient, SolanaRPC
from .risk import RiskManager
from .wallets import Wallet, load_wallets

log = logging.getLogger(__name__)
logging.getLogger("hmmlearn").setLevel(logging.ERROR)
LIVE_ACK = "I_ACCEPT_THE_RISK"


@dataclass
class TokenView:
    wallet: str
    symbol: str
    price: float
    regime: str
    probs: list[float]
    exp_ret_bps: float
    target: float
    current: float
    position_usd: float
    pnl_usd: float
    action: str = "hold"


def live_allowed(cfg: dict, cli_live: bool) -> tuple[bool, str]:
    ex = cfg["execution"]
    if not cli_live:
        return False, "--live flag not given"
    if ex.get("dry_run", True):
        return False, "execution.dry_run is true"
    if not ex.get("live_enabled", False):
        return False, "execution.live_enabled is false"
    if os.environ.get("MARKOV_FLOOR_LIVE_ACK") != LIVE_ACK:
        return False, f"env MARKOV_FLOOR_LIVE_ACK != {LIVE_ACK}"
    return True, "live"


class PaperBook:
    """Dry-run portfolio per wallet: cash (USDC) + token quantities + cost basis."""

    def __init__(self, path: Path, wallets: list[Wallet], capital: float):
        self.path = path
        if path.exists():
            self.state = json.loads(path.read_text())
        else:
            self.state = {w.name: {"cash": capital * w.capital_fraction, "start": capital * w.capital_fraction,
                                   "qty": {}, "cost": {}} for w in wallets}
        for w in wallets:
            self.state.setdefault(w.name, {"cash": capital * w.capital_fraction,
                                           "start": capital * w.capital_fraction, "qty": {}, "cost": {}})

    def save(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(self.state, indent=2))

    def equity(self, wallet: str, prices: dict[str, float]) -> float:
        s = self.state[wallet]
        return s["cash"] + sum(q * prices.get(sym, 0.0) for sym, q in s["qty"].items())

    def fill(self, wallet: str, sym: str, usd: float, price: float, cost_bps: float) -> None:
        """usd > 0 buys token with USDC, usd < 0 sells token for USDC. Costs reduce what you receive."""
        s = self.state[wallet]
        q = s["qty"].get(sym, 0.0)
        if usd > 0:
            usd = min(usd, s["cash"])
            got = usd / price * (1 - cost_bps / 1e4)
            s["cash"] -= usd
            s["qty"][sym] = q + got
            s["cost"][sym] = s["cost"].get(sym, 0.0) + usd
        elif usd < 0:
            sell_qty = min(q, -usd / price)
            frac = sell_qty / q if q else 0
            s["cash"] += sell_qty * price * (1 - cost_bps / 1e4)
            s["qty"][sym] = q - sell_qty
            s["cost"][sym] = s["cost"].get(sym, 0.0) * (1 - frac)


def token_signal(cfg: dict, sym: str, refresh: bool) -> tuple[float, dict]:
    df = load_prices(cfg, sym, refresh=refresh)
    mcfg, bcfg = cfg["model"], cfg["backtest"]
    feats = make_features(df["close"], int(mcfg.get("vol_window", 6)))
    train = min(int(bcfg.get("train_bars", 540)), len(feats))
    window = feats.iloc[-train:]
    model = RegimeModel.from_config(mcfg).fit(window)
    sig = model.signal(model.filtered_proba(window))
    last = sig.iloc[-1]
    n = model.n_states
    proba = model.filtered_proba(window).iloc[-1].tolist()
    return float(df["close"].iloc[-1]), {
        "regime": regime_name(int(last["regime"]), n), "probs": [round(p, 3) for p in proba],
        "exp_ret_bps": float(last["exp_ret"] * 1e4), "target": float(last["target"]),
        "bar_time": str(sig.index[-1]), "transmat": model.transmat.round(3).tolist()}


def portfolio_signals_v2(cfg: dict, symbols: list[str], refresh: bool) -> tuple[dict, dict]:
    """v0.2 live/dry signal: same features, conviction rules and allocator as the research backtest,
    evaluated on the most recent training window. Returns (prices, signals) with 'target' = portfolio weight."""
    from ..data import bars_per_year, fetch_token_liquidity, load_funding
    from ..features import build_features, realized_vol_ann, regularize
    from ..strategy import ConvictionParams, SizingParams, conviction_flags, portfolio_weights, raw_weight

    st = cfg["strategy"]
    fset = list(st["features"])
    prm = ConvictionParams(**{k: st[k] for k in ("p_enter", "persist_n", "min_hold", "edge_mult", "market_filter",
                                                 "sol_bear_max", "exit_gap") if k in st})
    sz = SizingParams(**cfg["research"].get("sizing", {}))
    bcfg = cfg["backtest"]
    cost_rt = 2 * (float(bcfg["fee_bps"]) + float(bcfg["slippage_bps"])) / 1e4
    horizon = int(cfg["research"].get("horizon", 6))
    syms = list(dict.fromkeys(["SOL"] + symbols))   # SOL is always needed as the market filter
    data = {x: regularize(load_prices(cfg, x, refresh=refresh), "4h") for x in syms}
    sol_close = data["SOL"]["close"]
    ppy = bars_per_year(sol_close.index)
    train = int(bcfg.get("train_bars", 540))
    sigs, info = {}, {}
    for x in syms:
        fund = load_funding(cfg, x, data[x].index[0], refresh) if "fund" in fset else None
        cols = [c for c in fset if not (c == "sol_ret" and x == "SOL") and not (c == "fund" and fund is None)]
        f = build_features(data[x], None if x == "SOL" else sol_close, fund)
        f = f[list(dict.fromkeys(cols + ["rv42"]))].dropna().iloc[-train:]
        m = RegimeModel.from_config({**cfg["model"], "features": cols}).fit(f)
        pr = m.filtered_proba(f)
        sig = pr.copy()
        sig["regime"] = pr.to_numpy().argmax(1)
        sig["exp_h"] = m.expected_return(pr, horizon)
        sig["rv_ann"] = realized_vol_ann(f, ppy)
        sigs[x] = sig
        info[x] = {"model": m, "proba": pr.iloc[-1].tolist()}
    raw = {}
    n = int(cfg["model"]["n_states"])
    for x in symbols:
        sg = sigs[x]
        flags = conviction_flags(sg, prm, cost_rt, None if x == "SOL" else sigs["SOL"]["p0"])
        raw[x] = raw_weight(flags, sg[f"p{n - 1}"], sg["rv_ann"], prm, sz, sz.per_token_cap)
        info[x]["flag"] = float(flags.iloc[-1])
    W = portfolio_weights(pd.DataFrame(raw).fillna(0.0), sz).iloc[-1]
    prices, signals = {}, {}
    liq = fetch_token_liquidity(cfg, symbols)
    for x in symbols:
        sg, m = sigs[x].iloc[-1], info[x]["model"]
        prices[x] = float(data[x]["close"].iloc[-1])
        signals[x] = {"regime": regime_name(int(sg["regime"]), n), "probs": [round(p, 3) for p in info[x]["proba"]],
                      "exp_ret_bps": float(sg["exp_h"] * 1e4), "target": float(W.get(x, 0.0)),
                      "in_trade": bool(info[x]["flag"]), "rv_ann": float(sg["rv_ann"]),
                      "sol_p_bear": float(sigs["SOL"]["p0"].iloc[-1]), "bar_time": str(sigs[x].index[-1]),
                      "liquidity": liq[x], "transmat": m.transmat.round(3).tolist()}
    return prices, signals


def run_cycle(cfg: dict, cli_live: bool = False, refresh: bool = False, execute: bool = True,
              use_quotes: bool = True) -> list[TokenView]:
    ex = cfg["execution"]
    root_state = resolve(cfg, "state")
    wallets = load_wallets(cfg)
    risk = RiskManager(resolve(cfg, ex.get("kill_switch_file", "state/KILL")), ex.get("max_trade_usd", 25),
                       ex.get("daily_loss_limit_usd", 50), root_state / "risk_state.json")
    is_live, why = live_allowed(cfg, cli_live)
    if cli_live and not is_live:
        raise SystemExit(f"Refusing live mode: {why}")
    book = PaperBook(root_state / "paper_book.json", wallets, float(ex.get("paper_capital_usd", 1000)))
    jup = JupiterClient(ex.get("jupiter_base_url", "https://lite-api.jup.ag/swap/v1"))
    usdc = cfg["tokens"]["USDC"]
    band = float(cfg["model"].get("rebalance_band", 0.25))
    cost_bps = float(cfg["backtest"].get("fee_bps", 5)) + float(cfg["backtest"].get("slippage_bps", 15))

    v2 = cfg.get("strategy", {}).get("version", "v0.1") == "v0.2"
    signals, prices = {}, {}
    if v2:
        band = float(cfg["research"].get("sizing", {}).get("size_band", 0.1))
        prices, signals = portfolio_signals_v2(cfg, [t for w in wallets for t in w.tokens], refresh)
    else:
        for w in wallets:
            for sym in w.tokens:
                if sym not in signals:
                    prices[sym], signals[sym] = token_signal(cfg, sym, refresh)

    if is_live:  # live: positions come from chain, not the paper book
        book.state = _onchain_book(cfg, wallets, prices)
    total_eq = sum(book.equity(w.name, prices) for w in wallets)
    rstate = risk.update_equity(total_eq)
    views: list[TokenView] = []
    for w in wallets:
        weq = book.equity(w.name, prices)
        # v0.1: each token gets an equal slice of its wallet. v0.2: weights are fractions of TOTAL equity
        # (capital rotates to whichever tokens are in a bull trade), capped by the owning wallet's equity.
        alloc = total_eq if v2 else weq / max(len(w.tokens), 1)
        s = book.state[w.name]
        for sym in w.tokens:
            px, sg = prices[sym], signals[sym]
            pos_usd = s["qty"].get(sym, 0.0) * px
            cur = pos_usd / alloc if alloc > 0 else 0.0
            tgt = sg["target"]
            if v2:
                reserve = sg["liquidity"].get("reserve_usd", float("nan"))
                liq_cap = float(ex.get("max_pool_share", 0.002)) * reserve if math.isfinite(reserve) else math.inf
                cap_usd = min(weq, liq_cap)       # never more than the wallet holds or 0.2% of pool reserves
                tgt = min(tgt, cap_usd / alloc) if alloc > 0 else 0.0
            v = TokenView(w.name, sym, px, sg["regime"], sg["probs"], sg["exp_ret_bps"], tgt, cur,
                          pos_usd, pos_usd - s["cost"].get(sym, 0.0))
            delta = tgt - cur
            if execute and (abs(delta) >= band or (tgt == 0 and pos_usd > 1.0)):
                want_usd = delta * alloc
                dec = risk.check(abs(want_usd))
                if not dec.allowed:
                    v.action = f"blocked: {dec.reason}"
                else:
                    usd = dec.usd if want_usd > 0 else -dec.usd
                    v.action = _execute(cfg, w, sym, usd, px, is_live, jup, usdc, book, cost_bps, use_quotes)
                    _log_trade(root_state / "trades.csv", w.name, sym, usd, px, v.action, is_live)
                    if not is_live:  # refresh view with post-trade paper position
                        v.position_usd = s["qty"].get(sym, 0.0) * px
                        v.current = v.position_usd / alloc if alloc > 0 else 0.0
                        v.pnl_usd = v.position_usd - s["cost"].get(sym, 0.0)
            views.append(v)
    book.save()
    snap = {"time": datetime.now(timezone.utc).isoformat(), "mode": "LIVE" if is_live else "DRY_RUN",
            "kill_switch": risk.killed(), "risk": rstate, "signals": signals,
            "views": [asdict(v) for v in views],
            "equity": {w.name: book.equity(w.name, prices) for w in wallets}}
    (root_state / "floor_snapshot.json").write_text(json.dumps(snap, indent=2, default=str))
    return views


def _execute(cfg, w: Wallet, sym: str, usd: float, px: float, is_live: bool, jup: JupiterClient,
             usdc: dict, book: PaperBook, cost_bps: float, use_quotes: bool) -> str:
    tok = cfg["tokens"][sym]
    slip = int(cfg["execution"].get("slippage_bps", 50))
    if usd > 0:
        in_mint, out_mint, amount = usdc["mint"], tok["mint"], int(usd * 10 ** usdc["decimals"])
    else:
        in_mint, out_mint, amount = tok["mint"], usdc["mint"], int(-usd / px * 10 ** tok["decimals"])
    side = "BUY" if usd > 0 else "SELL"
    if not is_live:
        fill_px, note = px, "model px"
        if use_quotes:
            try:
                q = jup.quote(in_mint, out_mint, amount, slip)
                out = int(q["outAmount"])
                fill_px = (usd / (out / 10 ** tok["decimals"])) if usd > 0 else (out / 10 ** usdc["decimals"]) / (-usd / px)
                note = f"jup quote impact {float(q.get('priceImpactPct', 0)):.4%}"
            except Exception as e:
                note = f"quote failed ({type(e).__name__}); model px"
        book.fill(w.name, sym, usd, fill_px, cost_bps if note.startswith("model") else 0.0)
        return f"DRY {side} ${abs(usd):.2f} @ {fill_px:.6g} ({note})"

    # ---------------- LIVE PATH (never exercised by this build) ----------------
    signer = w.signer()
    pub = signer.pubkey()
    rpc = SolanaRPC(os.environ.get(cfg["execution"].get("rpc_url_env", "SOLANA_RPC_URL"), ""))
    if usd < 0:  # never sell more than we hold on-chain
        held = rpc.sol_balance(pub) if sym == "SOL" else rpc.token_balance(pub, tok["mint"])
        if sym == "SOL":
            held = max(0, held - 20_000_000)  # keep 0.02 SOL for fees/rent
        amount = min(amount, held)
        if amount <= 0:
            return "LIVE SELL skipped: nothing held"
    q = jup.quote(in_mint, out_mint, amount, slip)
    tx = jup.build_swap_tx(q, pub)
    sig = rpc.send(signer.sign_transaction(tx))
    ok = rpc.confirm(sig)
    return f"LIVE {side} ${abs(usd):.2f} sig={sig} confirmed={ok}"


def _onchain_book(cfg: dict, wallets: list[Wallet], prices: dict[str, float]) -> dict:
    rpc = SolanaRPC(os.environ.get(cfg["execution"].get("rpc_url_env", "SOLANA_RPC_URL"), ""))
    usdc = cfg["tokens"]["USDC"]
    out = {}
    for w in wallets:
        pub = w.signer().pubkey()
        qty = {}
        for sym in w.tokens:
            tok = cfg["tokens"][sym]
            raw = rpc.sol_balance(pub) if sym == "SOL" else rpc.token_balance(pub, tok["mint"])
            qty[sym] = raw / 10 ** tok["decimals"]
        cash = rpc.token_balance(pub, usdc["mint"]) / 10 ** usdc["decimals"]
        out[w.name] = {"cash": cash, "start": cash, "qty": qty, "cost": {s: qty[s] * prices[s] for s in qty}}
    return out


def _log_trade(path: Path, wallet: str, sym: str, usd: float, px: float, action: str, live: bool) -> None:
    new = not path.exists()
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", newline="") as f:
        wr = csv.writer(f)
        if new:
            wr.writerow(["time_utc", "mode", "wallet", "symbol", "usd", "price", "result"])
        wr.writerow([datetime.now(timezone.utc).isoformat(), "LIVE" if live else "DRY", wallet, sym,
                     round(usd, 2), px, action])
