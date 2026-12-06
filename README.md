# Quant Markov Trading Floor (v0.3)

> **Status: research / simulation project. Dry run only: no real money has ever been traded with this code.**
> Backtests so far show **no demonstrated edge** (see "Risks (honest version)" below). Built with AI-assisted
> development (I directed the work and reviewed results; much of the code was written with AI coding tools).
> The repo contains code, config and a few written reports only. Price data caches, logs, paper-book state, CSV/PNG
> outputs and any wallet/key material are deliberately not included; `python -m markov_floor fetch` rebuilds the data.
> The live-trading code path exists but is off by default behind five separate gates (see "Going live"), has never been
> used, and no keys or wallet addresses are in this repository.

Regime-switching trading for Solana tokens. A Gaussian HMM learns market regimes
(bear / chop / bull) from returns and volatility, a transition-matrix signal turns the
current regime probabilities into a target position, and an execution layer routes swaps
through Jupiter. **Everything runs in DRY RUN by default. No live transaction has ever
been sent by this code.**

```
markov_floor/
  config.py            TOML config loader
  data.py              GeckoTerminal 4h OHLCV (+ CoinGecko daily fallback), CSV cache in data/
  model.py             Gaussian HMM, causal forward-filtered probabilities, transition signal, H-bar expected return
  features.py          v0.2 features: multi-window realized vol, volume z-score, SOL market factor, funding
  strategy.py          v0.2 walk-forward signals, conviction rules, vol-targeted portfolio allocator, simulator
  sources.py           v0.3 exchange price sources: OKX spot, Coinbase spot, Hyperliquid perp
  coverage.py          v0.3 data coverage + exchange-vs-onchain price sanity check
  research3.py         v0.3 rolling-origin study over 23 tokens, held-out report, stability
  paper.py             v0.3 idempotent unattended dry-run `paper-cycle`
  research.py          v0.2 first-half selection, held-out + full evaluation, v0.1 vs v0.2, overfit diagnostic
  backtest.py          v0.1 walk-forward backtest, fees+slippage, metrics, equity chart
  dashboard.py         terminal "floor" view
  execution/
    jupiter.py         Jupiter quote + unsigned swap tx builder, Solana RPC send/confirm
    wallets.py         multi-wallet abstraction (keypair file from env path, external signer)
    risk.py            kill switch, per-trade cap, daily loss limit
    engine.py          one trading cycle: signal -> risk -> paper fill or live swap
config.toml            tokens, pools, model, backtest, execution, wallets
tests/                 model, backtest and execution-safety tests
reports/               backtest output: equity_curves.png, metrics.json, <TOKEN>_backtest.csv
state/                 paper book, trades.csv, risk state, floor snapshot, KILL file
```

## Setup

```bash
cd markov-floor
python3 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
python -m pytest -q                      # 56 tests
python -m markov_floor fetch             # download + cache prices
python -m markov_floor backtest          # v0.1 walk-forward backtest -> reports/
python -m markov_floor research          # v0.2 selection + held-out report -> reports/v0.2/ (~2-5 min)
python -m markov_floor coverage          # v0.3 data coverage + exchange-vs-onchain price check
python scripts/prefetch_funding.py       # v0.3 funding history (KuCoin), needed before `study`
python -m markov_floor study             # v0.3 rolling-origin study, 23 tokens -> reports/v0.3/ (~1 min warm, ~5 min cold)
python -m markov_floor paper-cycle       # v0.3 unattended DRY-RUN cycle (safe every 4h) -> reports/paper/latest.md
python -m markov_floor trade             # one DRY RUN cycle (paper fills at real Jupiter quotes)
python -m markov_floor trade --loop 240  # dry run every 4h
python -m markov_floor floor             # dashboard from last snapshot
python -m markov_floor kill | unkill     # kill switch
```

## How the model works

1. **Features** per bar: log return and log rolling volatility (6 bars). Standardised on the training window.
2. **HMM**: `hmmlearn.GaussianHMM`, 3 states, diagonal covariance, best of 3 restarts. States are
   re-sorted by mean return after every fit so labels are stable (0 = bear ... 2 = bull).
3. **Filtering**: probabilities come from our own forward pass (`filtered_proba`), so bar *t* only
   sees data up to *t*. (`hmmlearn.predict_proba` is forward-backward smoothing and leaks the future.)
4. **Transition signal**: `p_next = p_t · A`; expected next return `E = p_next · μ_regime`;
   target `= p_next · regime_positions`, set to 0 when `E < min_edge_bps`. Spot only, long or flat (USDC).
5. **Rebalance band** (0.25) stops churn on small probability wiggles.

Backtest: retrain every 42 bars (1 week) on the previous 540 bars (90 days), trade only the next
out-of-sample block, signal at bar close and earn the next bar, 5 bps fee + 15 bps slippage per side.

## v0.3 changes

### Data: long history from free exchange APIs
Prices are 4h candles from **exchange spot markets**, cached in `data/` and updated incrementally (closed bars only):
OKX spot (`history-candles`, back to listing), Coinbase spot (1h candles resampled to 4h UTC), and the Hyperliquid
**perp** only where spot history is too short (GRASS). Hyperliquid's candle API only serves the latest 5,000 bars
(about Aug 2024 onward at 4h); Binance and Bybit refuse this box's region; Binance.US has fewer tokens.
Funding (feature only) comes from **KuCoin Futures** (free, back to each perp's listing). Hyperliquid funding was too
rate-limited (about 15 s per call). Funding is normalized to a per-hour rate, because venues switch between 8h, 4h and
1h intervals, and set to 0 before a perp existed.

Every mint was checked against GeckoTerminal token metadata (name, decimals, CoinGecko id). `coverage` also checks
that the exchange's last close matches the on-chain price of that mint. All 23 are within ±3.6%, and the gap is
explained by timing (last closed candle vs live price). Dropped for thin on-chain liquidity: TNSR, LAYER, GMT, DRIFT.

**Basis caveats:** exchange spot (USDT/USD) is a proxy for on-chain Jupiter fills. USDT ≠ USD exactly, and CEX
and DEX prices diverge in fast moves. GRASS uses perp prices, which carry a funding/basis gap vs spot.
History lengths differ a lot (SOL 6 years, KMNO/FARTCOIN 1.5 years), so early periods have a small universe.

| token    | source      | ticker       | kind   | funding_src   | first_bar   | last_bar         |   bars |   years | funding_from   |   exchange_px |   onchain_px |   px_diff_pct |
|:---------|:------------|:-------------|:-------|:--------------|:------------|:-----------------|-------:|--------:|:---------------|--------------:|-------------:|--------------:|
| SOL      | okx         | SOL-USDT     | spot   | SOLUSDTM      | 2020-09-30  | 2026-12-03 20:00 |  13534 |    6.18 | 2021-02-23     |    68.77      | 67.9925      |          1.14 |
| JUP      | okx         | JUP-USDT     | spot   | JUPUSDTM      | 2024-01-31  | 2026-12-03 20:00 |   6225 |    2.84 | 2024-01-31     |     0.2372    |  0.237391    |         -0.08 |
| WIF      | okx         | WIF-USDT     | spot   | WIFUSDTM      | 2024-04-15  | 2026-12-03 20:00 |   5776 |    2.64 | 2024-04-15     |     0.1352    |  0.135895    |         -0.51 |
| BONK     | okx         | BONK-USDT    | spot   | 1000BONKUSDTM | 2024-01-08  | 2026-12-03 20:00 |   6365 |    2.91 | 2024-01-08     |     2.056e-06 |  2.04451e-06 |          0.56 |
| RAY      | okx         | RAY-USDT     | spot   | RAYUSDTM      | 2021-12-17  | 2026-12-03 20:00 |  10876 |    4.97 | 2024-03-21     |     1.3072    |  1.28126     |          2.02 |
| JTO      | okx         | JTO-USDT     | spot   | JTOUSDTM      | 2024-01-08  | 2026-12-03 20:00 |   6365 |    2.91 | 2024-01-08     |     0.2115    |  0.207083    |          2.13 |
| PYTH     | okx         | PYTH-USDT    | spot   | PYTHUSDTM     | 2023-11-20  | 2026-12-03 20:00 |   6657 |    3.04 | 2023-11-20     |     0.04624   |  0.0459117   |          0.71 |
| W        | okx         | W-USDT       | spot   | WUSDTM        | 2024-04-03  | 2026-12-03 20:00 |   5847 |    2.67 | 2024-04-03     |     0.008832  |  0.00879799  |          0.39 |
| MEW      | okx         | MEW-USDT     | spot   | MEWUSDTM      | 2024-04-15  | 2026-12-03 20:00 |   5776 |    2.64 | 2024-04-17     |     0.000298  |  0.000294178 |          1.3  |
| RENDER   | okx         | RENDER-USDT  | spot   | RENDERUSDTM   | 2024-07-15  | 2026-12-03 20:00 |   5231 |    2.39 | 2024-08-01     |     1.239     |  1.22899     |          0.81 |
| KMNO     | okx         | KMNO-USDT    | spot   | none          | 2025-05-30  | 2026-12-03 20:00 |   3318 |    1.52 | none           |     0.02199   |  0.0216252   |          1.69 |
| BOME     | okx         | BOME-USDT    | spot   | BOMEUSDTM     | 2024-08-15  | 2026-12-03 20:00 |   5044 |    2.3  | 2024-08-15     |     0.0005107 |  0.000494602 |          3.25 |
| PENGU    | okx         | PENGU-USDT   | spot   | PENGUUSDTM    | 2024-12-17  | 2026-12-03 20:00 |   4299 |    1.96 | 2024-12-17     |     0.004079  |  0.00393634  |          3.62 |
| TRUMP    | okx         | TRUMP-USDT   | spot   | TRUMPUSDTM    | 2025-01-19  | 2026-12-03 20:00 |   4103 |    1.87 | 2025-01-19     |     0.8176    |  0.826202    |         -1.04 |
| GRASS    | hyperliquid | GRASS        | perp   | GRASSUSDTM    | 2024-10-28  | 2026-12-03 20:00 |   4599 |    2.1  | 2024-10-28     |     0.31666   |  0.314979    |          0.53 |
| MOODENG  | okx         | MOODENG-USDT | spot   | MOODENGUSDTM  | 2024-11-15  | 2026-12-03 20:00 |   4491 |    2.05 | 2024-11-15     |     0.02782   |  0.0273832   |          1.6  |
| GOAT     | okx         | GOAT-USDT    | spot   | GOATUSDTM     | 2024-12-12  | 2026-12-03 20:00 |   4330 |    1.98 | 2024-12-12     |     0.01128   |  0.0112166   |          0.57 |
| PNUT     | okx         | PNUT-USDT    | spot   | PNUTUSDTM     | 2024-11-11  | 2026-12-03 20:00 |   4516 |    2.06 | 2024-11-12     |     0.02772   |  0.027486    |          0.85 |
| ACT      | okx         | ACT-USDT     | spot   | none          | 2024-11-14  | 2026-12-03 20:00 |   4498 |    2.05 | none           |     0.006531  |  0.00649607  |          0.54 |
| ORCA     | coinbase    | ORCA-USD     | spot   | ORCAUSDTM     | 2022-01-31  | 2026-12-03 20:00 |  10608 |    4.84 | 2024-12-10     |     1.2133    |  1.21322     |          0.01 |
| POPCAT   | coinbase    | POPCAT-USD   | spot   | POPCATUSDTM   | 2025-02-01  | 2026-12-03 20:00 |   4026 |    1.84 | 2025-02-01     |     0.02793   |  0.0277135   |          0.78 |
| FARTCOIN | coinbase    | FARTCOIN-USD | spot   | FARTCOINUSDTM | 2025-06-01  | 2026-12-03 20:00 |   3306 |    1.51 | 2025-06-01     |     0.08091   |  0.0794653   |          1.82 |
| HNT      | coinbase    | HNT-USD      | spot   | none          | 2023-07-01  | 2026-12-03 20:00 |   7512 |    3.43 | none           |     0.1944    |  0.192069    |          1.21 |

### Selection protocol (rolling origin + untouched held-out)
* 576 configs = 144 entry/exit rules × 4 feature sets (core, +SOL return, +funding, +both), with and without the SOL filter.
* DEV = 2022-01-01 .. 2026-01-01. HELD-OUT = 2026-01-01 .. now, never used for any choice.
* Five 6-month validation windows (2023H2 .. 2025H2). For each one, the config is picked on all DEV data before
  that window and scored on the window ("rolling origin"). Stitching those windows estimates how well the *procedure* works.
* The final config is the best DEV Sharpe (≥ 10 trades/yr). It is reported once on HELD-OUT.
* Signals are cached per token, feature set and data version in `data/signals_v03/`. Study runs use 7 worker processes
  with single-threaded BLAS.

Results: `reports/v0.3/report.md`, `metrics.json`, `grid.csv`, `rolling_origin.csv`, `equity_v0.3.png`.

### Unattended paper trading
`paper-cycle` is dry-run only. It force-overrides `dry_run`, refuses to run if `MARKOV_FLOOR_LIVE_ACK` is set,
and has no `--live` flag. A lock file prevents overlapping runs. It trades at most once per closed 4h bar (reruns
only refresh the summary), appends to `reports/paper/cycles.csv` and `state/trades.csv`, and writes and prints
`reports/paper/latest.md`. Takes about 10 s warm. Suggested schedule: 5 minutes after each 4h UTC close
(00:05, 04:05, ... UTC = 7:05 PM, 11:05 PM, 3:05 AM, 7:05 AM, 11:05 AM, 3:05 PM ET):

```
cd markov-floor && .venv/bin/python -m markov_floor paper-cycle
```

## v0.2 changes

**Data.** SOL is now priced as the quote side of the deep WIF/SOL pool and RAY from an older RAY/USDC pool,
so SOL, JUP, WIF and RAY have free 4h history from 2026-01 (BONK, JTO from 2026-05). Missing candles are
filled onto a regular grid. Funding comes from Hyperliquid's free public API (hourly, no key; RAY has no
HL perp, OKX's free history is ~3 months, so RAY runs without funding). Pool liquidity (reserve, 24h volume)
comes from GeckoTerminal, which has no free history, so it is used as a live position cap
(`max_pool_share`, 0.2% of reserves) and shown on the dashboard, not as a model feature.

**Features** (`features.py`): log return, realized vol over 6/18/42 bars, volume z-score (42 bars),
SOL's return (market factor), 24h mean funding. Three feature sets are fixed up front
(`[research.feature_sets]`); the research step picks one on the first half only.

**Higher-conviction rules** (`strategy.conviction_flags`):
* enter only if P(bull) ≥ `p_enter`, bull has been the top regime for `persist_n` bars,
  and the expected 6-bar return (Σ p·Aʰ·μ) beats `edge_mult` × round-trip cost (edge_mult ≥ 1);
* optional market filter: no new non-SOL longs while SOL's own P(bear) > 0.5;
* exit only after `min_hold` bars, when P(bull) < `p_enter − 0.3` (hysteresis), edge turns negative, or SOL turns bear.

**Portfolio sizing** (`strategy.raw_weight`, `portfolio_weights`): weight = confidence × (60% vol target ÷ realized vol),
max 40% per token, total exposure ≤ 100% (scaled down pro rata), resizes under 10% skipped. Capital rotates to
whichever tokens are in a trade; the rest sits in USDC. Live/dry `trade` uses the same code on the latest window,
with weights as fractions of total equity, capped by the owning wallet's equity and pool liquidity. The $ per-trade
cap, daily loss limit, kill switch and all five live gates are unchanged.

**Overfitting protocol.** Model fits are walk-forward (90-day train, weekly refit). The out-of-sample period is
split in half by date (split 2026-08-07 22:00 UTC). The research step grid-searches 144 rule settings × 3 feature
sets and picks the best **portfolio Sharpe on the first half only** (≥ 8 trades). Those values are frozen into
`[strategy]` in `config.toml` and reported on the held-out second half and on the full period. After choosing,
it also scores every grid row on the held-out half as a diagnostic (never used to choose). The test
`test_selection_ignores_held_out_half` checks that the pick can't see the second half.

Results: `reports/v0.2/comparison.md`, `metrics.json`, `selection_grid.csv`, `equity_v0.2.png`.
v0.1 originals are archived in `reports/v0.1/` and `state/v0.1/`.

## BTC Up/Down module (`markov_floor/updown`): research + paper only

Polymarket lists rolling **"Bitcoin Up or Down"** binaries: slugs `btc-updown-{5m,15m,1h,4h}-{window_start_unix}`
(series e.g. `btc-up-or-down-15m`). "Up" wins if the **Chainlink BTC/USD 60s-TWAP data stream** at the window end is
>= its value at the start (ties go to Up). Gamma exposes the official start/end values as `eventMetadata.priceToBeat` /
`finalPrice`. Markets carry `restricted: true` (not available in restricted regions, incl. the US, on the international
exchange). Tick 0.01 (0.001 near the extremes), minimum order 5 shares.

**Fees** (Gamma `feeSchedule`, takers only, makers pay none and get a rebate share), as of 2026-12-03:
`fee = shares x rate x p(1-p)`; 5m and 15m: rate 0.05 (1.25c/share at 50c); 1h and 4h: rate 0.01 (0.25c/share at 50c).

### Model
- State: `x = ln(P_t / ref) / sigma_1m` (ref = Coinbase 1m TWAP-proxy of the minute before the start, sigma = trailing
  60-min stdev of 1m log returns), discretised into 34 bins (finer near 0).
- Transition matrix `P_ij = N_ij / sum_k N_ik` estimated from 1-min Coinbase klines, conditioned on 3 vol terciles,
  shrunk toward a Gaussian random-walk prior (20 pseudo-counts per row).
- `p_up = [P^n u]_i` with n = minutes remaining (fractional n interpolated); baseline: GBM `Phi(x / sqrt(n))`.
- Edge = p - best ask - fee per share, for each side. Buy (walking the book, partial fills) when edge >= threshold,
  $10 a step and $50 a window cap; never in the final 30s. Re-estimated every step.
- **Settlement floor** (`hedge.py`): when the held side's model value falls below avg cost - margin, tighten
  `L_max = L_now x (1 - tighten)` and buy `H = max(0, ceil((L_now - L_max)/(1 - c_opp)))` opposite shares, with c_opp
  including the fee and walking the depth. Example from the spec: 100 Up for $64, Down at 50c -> H = 40, worst loss
  64 -> 44, P&L if Up wins +16 (unit-tested). After the floor engages there are no further adds in that window.

### Commands (all read-only: no wallet, no keys, no orders)
```bash
python -m markov_floor updown-fetch --days 30 --durations 15m,1h   # Coinbase 1m BTC + resolved Polymarket markets
python -m markov_floor updown-study                                # calibration + backtests -> reports/updown/
python -m markov_floor updown-paper --minutes 80 --durations 5m,15m,1h   # live paper loop on real CLOB books
```
Run `updown-study` first: it writes `data/updown/live_model.pkl`, which `updown-paper` loads.
Chainlink refs: `markov_floor.updown.pmhistory.fetch_chainlink_refs(duration, Path("data/updown"))`.

### What the data says (see `reports/updown/report.md`)
- Calibration: the Markov chain is well calibrated, but it is only **marginally** better than the plain GBM/normal
  baseline (Brier 0.1622 vs 0.1628 on 15m, held-out 90 days). That is "x and time-left explain almost everything".
- Historical Polymarket quotes: `/prices-history` gives about one print a minute, **not executable asks or depth**. The
  model beats those prints at the same timestamp, but the print one minute later already beats the model. So the
  prints lag, and the large zero-latency backtest P&L is a **stale-quote artifact**. With the quote taken one minute
  after the signal, P&L is about zero to negative after fees.
- The floor cuts drawdown and variance at the cost of expected P&L (it pays spread plus fee to buy insurance).

### Maker-fill simulation (conservative, paper only)
Taker edges disappear after fees and latency, so this tests resting **maker** bids instead. The fills are deliberately
pessimistic.
- **Fill rule:** a bid at P fills only from trade prints on that token with **taker side SELL at <= P**, printed after
  the order went live. It fills only up to the printed size, and only after the visible size already resting at P
  (from the snapshot when we went live) has traded through. Book cancels never move us up the queue. A book merely
  touching P never fills us.
- **Order rules:** orders are post-only (never posted if they would cross). Partial fills are allowed. Everything is
  cancelled at end - 30s.
- **Latency:** 1s from decision to live, 1s for cancels. BTC (Coinbase 1m) is delayed 60s.
- **Fees:** maker fee 0 and rebate 0. Floor hedges are taker orders and pay `shares x rate x p(1-p)` at current rates.
- **Reported, split by 5m/15m/1h:**
  - fill rate
  - model edge per fill and mid markouts at 10, 30 and 60s (adverse selection)
  - settlement edge per filled vs unfilled share (opportunity cost, "winners don't fill" skew)
  - net P&L and max drawdown
- **Stress tests:** a 30% fill cut (random, 50 seeds, judged on the 5th percentile; and the worst case of dropping the
  best 30% of fills), each with normal latency and with doubled latency (2s/2s and a 120s BTC delay).
- **Verdict rule:** "viable" only if net P&L > 0 over >= 300 settled windows and every stress case is > 0.
  Otherwise "no edge".

Polymarket's data API v2 (`/v2/trades?condition=`) has historical trades at 1-second resolution, but there is no
history of book depth. That is why there is a recorder.

**Recorder** (`markov_floor/updown/recorder.py`, read-only): CLOB websocket market channel (book, price_change,
last_trade_price) for the previous, current and next two btc-updown 5m/15m/1h markets.
- **Market rolls:** subscribes dynamically as windows roll; no reconnect needed.
- **Reconnects:** auto-reconnects with backoff, and falls back to REST `/book` every 2s while the socket is down.
- **Checks:** compares against REST every 60s.
- **Snapshots:** 1/s top-30 book per token.
- **Files:** hourly files (gzipped when the hour rolls) in `data/updown/rec/YYYYMMDD/HH.jsonl[.gz]`, plus
  `markets.jsonl`, `gaps.csv` and `status.json`.
```bash
setsid nohup scripts/updown_recorder.sh >/dev/null 2>&1 &     # start (supervisor restarts it on crash)
python -m markov_floor updown-recorder-status                  # heartbeat, disk use, gaps
kill $(cat data/updown/rec/supervisor.pid); pkill -f markov_floor.updown.recorder   # stop
python -m markov_floor updown-maker-sim --seeds 50             # rerun the sim over ALL recorded data
```
Results go to `reports/updown/maker/summary.md` and `summary.json`, plus windows/orders/fills CSVs.

### Going live would need (not implemented, on purpose)
An allowed jurisdiction (the markets are geo-restricted), a Polygon wallet with USDC plus CLOB API credentials and
EIP-712 order signing, co-located low-latency infra, and a Chainlink Data Streams feed (or a good proxy of the
aggregate) instead of Coinbase. It would also need evidence of an edge against **live executable books** after fees
and latency, which this module has not shown.

## Wallets (Phantom, Fomo, more)

Each `[[wallets]]` block in `config.toml` is one wallet with its own token list and share of capital.
The config never holds a key. It names an **environment variable that holds the path** to a key file:

```toml
[[wallets]]
name = "phantom-main"
kind = "keypair_file"
keypair_path_env = "PHANTOM_MAIN_KEYPAIR"
tokens = ["SOL", "JUP", "WIF"]
capital_fraction = 0.6
```

* **Phantom**: Settings → Manage accounts → account → Show private key. Paste the base58 string into a
  file (e.g. `~/.keys/phantom-trading.key`), `chmod 600` it, then `export PHANTOM_MAIN_KEYPAIR=~/.keys/phantom-trading.key`.
* **Fomo**: if your Fomo wallet lets you export the private key, do the same with `FOMO_MAIN_KEYPAIR`.
  If not, set `kind = "external_signer"` plus `pubkey`, and implement `ExternalSigner.sign_transaction`.
* Solana CLI JSON keypairs (`[12,34,...]`) also work.
* The loader refuses key files readable by group/others, and never prints or logs key material.

**Use a fresh, dedicated trading wallet holding only what you can afford to lose. Never point this at your main wallet.**

## Going live (read the risks first)

Live mode needs **all five** gates; any one missing keeps you in dry run:

1. `config.toml` → `[execution] dry_run = false`
2. `config.toml` → `[execution] live_enabled = true`
3. `export MARKOV_FLOOR_LIVE_ACK=I_ACCEPT_THE_RISK`
4. `python -m markov_floor trade --live`
5. no `state/KILL` file and the daily loss limit not hit

Also set:

* `export SOLANA_RPC_URL=https://...` (a private RPC such as Helius/Triton/QuickNode; public RPC rate-limits sends)
* key path env vars for each wallet (above)
* the wallets must hold USDC (to buy) and ~0.05 SOL each for fees
* optional `JUPITER_API_KEY` if you move to `api.jup.ag` paid tiers

Risk limits in `[execution]`: `max_trade_usd` (default $25 per order; positions scale in over cycles),
`daily_loss_limit_usd` ($50, halts until next UTC day), `slippage_bps` (50). In live mode, positions come
from on-chain balances, not the paper book. `python -m markov_floor kill` stops everything at the next cycle.

## Risks (honest version)

* **v0.3: still no demonstrated edge.** On the 2026 held-out period the chosen v0.3 config lost 48% (Sharpe -1.23)
  vs -36.6% for equal-weight holding. Rolling-origin rankings are unstable (mean pairwise Spearman 0.07), and one
  small fix (re-enforcing the exposure cap) moved the DEV result from +314% to +250%. Treat every backtest number
  here as fragile.
* **v0.2 (kept for history): there is still no demonstrated edge.** v0.2 beats v0.1 and holding on the full walk-forward
  (portfolio Sharpe 0.45 vs -0.02 vs 0.23), but on the held-out half it trails both (0.18 vs 0.44 vs 0.62).
  The first-half ranking of settings has ~0 correlation with held-out results (Spearman 0.02), so threshold
  choice is mostly noise at this sample size. Do not go live on this config.
* HMM regimes are found after the fact; live regime calls lag turns, and short samples overfit easily.
* Data is short: GeckoTerminal's free API only returns recent history (most pools from 2026-05-01;
  older pages return 401). CoinGecko free is limited to 365 days of daily data.
* On-chain risks: slippage and MEV/sandwiching, failed or dropped transactions, RPC outages, token
  rug/depeg risk, and smart-contract risk in the routed DEXes.
* Key risk: a hot key on disk can be stolen. Dedicated wallet, small balance, `chmod 600`.
* This is not financial advice; you are responsible for every trade it makes.

## Ideas for v0.4

Longer history (paid Birdeye/GeckoTerminal, or Hyperliquid perp candles as a price proxy) so the selection half
has hundreds of trades instead of ~14; pre-register the funding feature set and test it on fresh data;
2- vs 3-state model choice by BIC; a Streamlit view; Jupiter Price API marks instead of the last candle close.
