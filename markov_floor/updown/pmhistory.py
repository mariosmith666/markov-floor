"""Download resolved BTC Up/Down markets + their CLOB price history (Up token) for a backtest with real quotes."""
from __future__ import annotations

import logging
import time
from pathlib import Path

import pandas as pd

from .polymarket import DURATIONS, markets_by_slugs, prices_history, slug

log = logging.getLogger(__name__)


def fetch_history(duration: str, days: int, out_dir: Path) -> pd.DataFrame:
    """Rows: one per (market, minute) with Up-token price; plus a markets table with outcome and fees."""
    out_dir.mkdir(parents=True, exist_ok=True)
    mk_path, px_path = out_dir / f"pm_{duration}_markets.csv", out_dir / f"pm_{duration}_prices.csv"
    step = DURATIONS[duration]
    now = int(time.time())
    last_closed = (now // step) * step - step
    starts = list(range(last_closed - days * 86400 // step * step, last_closed, step))
    have = set(pd.read_csv(mk_path)["slug"]) if mk_path.exists() else set()
    todo = [slug(duration, s) for s in starts if slug(duration, s) not in have]
    mrows, prows = [], []
    for i in range(0, len(todo), 40):
        for m in markets_by_slugs(todo[i:i + 40], closed=True):
            if not m.outcome:
                continue
            hist = prices_history(m.up_token, m.start - 120, m.end + 60, 1)
            mrows.append({"slug": m.slug, "start": m.start, "end": m.end, "outcome": m.outcome,
                          "fee_rate": m.fee_rate, "fee_exponent": m.fee_exponent, "n_px": len(hist)})
            prows += [{"slug": m.slug, "t": t, "p_up": p} for t, p in hist]
        log.info("%s: %d/%d markets", duration, min(i + 40, len(todo)), len(todo))
        if mrows:
            pd.DataFrame(mrows).to_csv(mk_path, mode="a", header=not mk_path.exists(), index=False)
            pd.DataFrame(prows).to_csv(px_path, mode="a", header=not px_path.exists(), index=False)
            mrows, prows = [], []
    return pd.read_csv(mk_path)


def fetch_chainlink_refs(duration: str, out_dir: Path) -> pd.DataFrame:
    """Official Chainlink priceToBeat / finalPrice for every market in pm_{duration}_markets.csv (resumable)."""
    from .polymarket import event_meta
    mk = pd.read_csv(out_dir / f"pm_{duration}_markets.csv")
    path = out_dir / f"pm_{duration}_chainlink.csv"
    have = pd.read_csv(path) if path.exists() else pd.DataFrame(columns=["slug", "price_to_beat", "final_price"])
    todo = [s for s in mk.slug if s not in set(have.slug)]
    rows = []
    for i in range(0, len(todo), 40):
        meta = event_meta(todo[i:i + 40], closed=True)
        rows += [{"slug": k, "price_to_beat": v.get("priceToBeat"), "final_price": v.get("finalPrice")} for k, v in meta.items()]
    out = pd.concat([have, pd.DataFrame(rows)], ignore_index=True).drop_duplicates("slug")
    out.to_csv(path, index=False)
    return out
