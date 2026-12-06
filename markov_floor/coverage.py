"""Data coverage + ticker sanity check: exchange close vs. on-chain (GeckoTerminal) price for each mint."""
from __future__ import annotations

import pandas as pd
import requests

from .config import resolve, trade_tokens
from .data import load_funding_cached, load_prices


def onchain_prices(cfg: dict, syms: list[str]) -> dict[str, float]:
    mints = [cfg["tokens"][s]["mint"] for s in syms]
    out = {}
    for i in range(0, len(mints), 30):
        r = requests.get("https://api.geckoterminal.com/api/v2/networks/solana/tokens/multi/" + ",".join(mints[i:i + 30]),
                         timeout=30)
        r.raise_for_status()
        for t in r.json()["data"]:
            out[t["attributes"]["address"]] = float(t["attributes"].get("price_usd") or "nan")
    return {s: out.get(cfg["tokens"][s]["mint"], float("nan")) for s in syms}


def coverage(cfg: dict, refresh: bool = False) -> pd.DataFrame:
    syms = trade_tokens(cfg)
    chain = onchain_prices(cfg, syms)
    rows = []
    for s in syms:
        tok = cfg["tokens"][s]
        df = load_prices(cfg, s, refresh)
        f = load_funding_cached(cfg, s)
        last = float(df["close"].iloc[-1])
        rows.append({"token": s, "source": tok["source"], "ticker": tok["ticker"], "kind": "spot" if tok["source"] != "hyperliquid" else "perp",
                     "funding_src": tok.get("funding_symbol", "none"),
                     "first_bar": df.index[0].strftime("%Y-%m-%d"), "last_bar": df.index[-1].strftime("%Y-%m-%d %H:%M"),
                     "bars": len(df), "years": round(len(df) / 2190, 2),
                     "funding_from": f.index[0].strftime("%Y-%m-%d") if f is not None and len(f) else "none",
                     "exchange_px": last, "onchain_px": chain[s], "px_diff_pct": round(100 * (last / chain[s] - 1), 2)})
    cov = pd.DataFrame(rows)
    out = resolve(cfg, "reports/v0.3")
    out.mkdir(parents=True, exist_ok=True)
    cov.to_csv(out / "data_coverage.csv", index=False)
    (out / "data_coverage.md").write_text(cov.to_markdown(index=False) if hasattr(cov, "to_markdown") else cov.to_string())
    return cov
