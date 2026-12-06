# BTC Up/Down (Polymarket) Markov edge — research + paper report (2026-12-03/04, ET)

PAPER ONLY. Read-only public APIs (Gamma, CLOB /book, /prices-history, Coinbase). No wallet, no keys, no orders.

## Markets and fees (Gamma, 2026-12-03)
- `btc-updown-5m-*`, `btc-updown-15m-*`, `btc-updown-1h-*`, `btc-updown-4h-*` (slug suffix = window start, unix). 5m/15m/1h align
  to UTC; 4h aligns to ET midnight. Resolution: Chainlink BTC/USD 60s-TWAP stream, end >= start means Up (ties go to Up).
  `eventMetadata.priceToBeat` / `finalPrice` hold the official values. All markets are flagged `restricted: true`.
- Taker fee = shares x rate x p(1-p), makers 0 (20% rebate share). 5m/15m: rate **0.05** (1.25c/share at 50c). 1h/4h: rate
  **0.01**. Before 2026-11-21, crypto markets used 0.07. Historical markets report rate 0.01 in Gamma. The backtests use
  the current schedule, with 0.07 as a sensitivity.
- Books seen live: spread usually 1c; median top-of-book ask was 104 shares (Up) and 193 shares (Down), so $10-50 clips fit.

## Data
- Coinbase BTC-USD 1m, 2025-09-04 to 2026-12-04 (656k bars). Model trained on 12 months before the test start; test is
  the last 90 days.
- Polymarket resolved markets with ~1/min price history: 15m 2,880 markets (30d), 1h 389 (only 389 of 720 slugs exist
  in that window), 5m 2,016 (7d). Chainlink priceToBeat/finalPrice were pulled for all of them.
- Coinbase proxy vs Chainlink: ref basis mean -0.7 bps (sd 2.3 bps). Direction agreement: 96.2% (15m), 98.5% (1h),
  94.8% (5m). On moves under 2 bps the proxy disagrees about 28% of the time.

## Calibration of p_up (held-out 90d, every minute of every aligned window, Coinbase-proxy labels)
| window | Brier naive | Brier GBM | Brier Markov | logloss GBM | logloss Markov |
|---|---|---|---|---|---|
| 5m (25,919 windows) | 0.2500 | 0.1611 | **0.1592** | 0.4799 | **0.4739** |
| 15m (8,639) | 0.2500 | 0.1628 | **0.1622** | 0.4846 | **0.4816** |
| 1h (2,159) | 0.2500 | **0.1579** | 0.1582 | **0.4699** | 0.4709 |

Reliability plots: `reliability_{5m,15m,1h}.png`. Both models are well calibrated. Markov's gain over GBM is small and
comes from the last few minutes; on 1h it is slightly worse.

Against real Polymarket prices (actual resolutions), at the same timestamps:

| | Markov | GBM | Polymarket print |
|---|---|---|---|
| 15m | 0.1610 | 0.1616 | 0.1712 |
| 1h | 0.1562 | 0.1561 | 0.1577 |
| 5m | 0.1586 | 0.1602 | 0.1853 |

Lead-lag check (15m): the print one minute later scores 0.1691 and two minutes later 0.1562, against 0.1725 for the
model at k. So the price-history prints **lag** the market. Plots: `reliability_vs_market_*.png`.

## Backtest on real Polymarket price history (ask = print + 0.5c, rounded up to tick; current fees; $10/step, $50/window cap)
| set (floor on, thr 0.04) | quote at signal time ("lag 0") | quote 1 min later ("lag 1m") |
|---|---|---|
| 15m, 2,880 windows | +$16,584, 15.3% on turnover, max DD $191 | **-$876**, -0.6%, max DD $1,829 |
| 1h, 389 windows | +$2,294, 10.7% | **-$560**, -1.7% |
| 5m, 2,016 windows | +$10,532, 24.5% | **-$133**, -0.1% |

The lag-0 numbers are a **stale-quote artifact**, because the prints lag BTC. With a 1-minute quote lag, P&L is about
zero or negative at every threshold (0.02 to 0.10), between -$1.4k and +$0.7k. The truth for a real-time taker lies
between the two columns and cannot be measured from prints. The floor roughly halves to thirds the drawdown at lag 0,
but it costs P&L because it buys insurance at the ask plus the fee.
Files: `backtest_realquotes_*.csv`, `*_sensitivity.csv`, `equity_realquotes_*.png`.

## Simulated-quote backtest (SIMULATED: market = GBM fair value + 1c half-spread; 90-day test)
15m: +$1,145 floor off and +$946 floor on (989 of 8,639 windows traded). 1h floor off: +$2,808, but hit rate is 32% and
max DD is $3,564. 1h floor on: -$948. Edge over a GBM-priced market is tiny and tail-driven. `backtest_SIMULATED_*.csv`.

## Live paper loop on real CLOB books (2026-12-03 11:07 PM to 11:50 PM ET, poll 10s)
- 626 snapshots. 12 windows settled by Polymarket (9 x 5m, 3 x 15m). 8 were traded with 40 simulated fills and 14 floor
  hedges.
- Paper P&L **+$15.12** on $398.88 spent, fees $6.82. 5m: +$16.32. 15m: -$1.20. Wins 3 of 8. One +$51 window drives the
  total and most hedged windows lost a few dollars. The sample is far too small to mean anything.
- Snapshot Brier on resolved windows: Markov 0.082, GBM 0.090, Polymarket mid 0.119. An edge of 0.04 or more showed on
  38% of snapshots, which is more likely Coinbase-vs-Chainlink basis or timing than free money.
- The 23:00-00:00 ET 1h window was never traded and was still open when the loop stopped.
- Data gap: about 7.5 minutes (04:12-04:20 UTC, 11:12-11:20 PM ET) of Coinbase/network timeouts.
- Files: `live_snapshots.csv`, `live_fills.csv`, `live_windows.csv`, `live_summary.md`, `live_windows.png`, `live_pnl.png`.

## Caveats
Latency (10s polling; real competitors are market makers re-quoting in milliseconds); depth (top-of-book often ~100
shares); fees (1.25c/share at 50c on 5m/15m eats most of a 4c edge); competition; Chainlink TWAP vs Coinbase basis
(about 4-5% wrong-direction labels); prices-history is not executable; and the live sample is tiny. **Jurisdiction:**
the markets are `restricted`. Polymarket's international exchange blocks some regions, including the US, so trading from
a restricted region is not allowed.

## What going live would need (NOT implemented)
1. An allowed jurisdiction and account.
2. A Polygon wallet with USDC, CLOB API keys and EIP-712 order signing.
3. Low-latency, co-located infrastructure with websocket books.
4. A Chainlink Data Streams (or aggregate) price feed.
5. Maker-side quoting to avoid taker fees.
6. Most importantly, weeks of live paper results against executable books showing a positive edge after fees and
   latency. None of that has been shown.

Recommendation: do not go live.
