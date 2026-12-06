# v0.3 study (576 configs)

DEV 2022-01-01 .. 2026-01-01 | HELD-OUT 2026-01-01 .. 2026-12-03 20:00 UTC

**Chosen (best DEV Sharpe):** {'feature_set': 'core_mkt_fund', 'features': ['ret', 'rv6', 'rv42', 'volz', 'sol_ret', 'fund'], 'p_enter': 0.6, 'persist_n': 3, 'min_hold': 0, 'edge_mult': 2.0, 'market_filter': True, 'sol_bear_max': 0.5, 'exit_gap': 0.3, 'dev_sharpe': 0.8746267327005517}

## full_dev+holdout

| strategy | return | CAGR | Sharpe | max DD | trades | win |
|---|---|---|---|---|---|---|
| v0.1 | -18.2% | -4.0% | 0.06 | -77.7% | 2673 | 47% |
| v0.2 | -65.5% | -19.4% | -0.07 | -90.0% | 1001 | 42% |
| v0.3 | +82.1% | +12.9% | 0.49 | -77.0% | 639 | 45% |
| hold_eq | -71.8% | -22.7% | 0.20 | -93.7% | - | - |

## dev

| strategy | return | CAGR | Sharpe | max DD | trades | win |
|---|---|---|---|---|---|---|
| v0.1 | +11.1% | +2.7% | 0.26 | -77.7% | 1529 | 48% |
| v0.2 | -10.2% | -2.7% | 0.24 | -75.7% | 578 | 41% |
| v0.3 | +250.2% | +36.8% | 0.87 | -53.5% | 382 | 48% |
| hold_eq | -55.5% | -18.3% | 0.29 | -93.7% | - | - |

## holdout

| strategy | return | CAGR | Sharpe | max DD | trades | win |
|---|---|---|---|---|---|---|
| v0.1 | -26.3% | -28.2% | -1.81 | -27.7% | 1145 | 45% |
| v0.2 | -61.6% | -64.5% | -1.29 | -63.5% | 423 | 43% |
| v0.3 | -48.0% | -50.8% | -1.23 | -50.9% | 257 | 41% |
| hold_eq | -36.6% | -38.9% | -0.32 | -55.1% | - | - |

## rolling_origin_stitched

| strategy | return | CAGR | Sharpe | max DD | trades | win |
|---|---|---|---|---|---|---|
| v0.3_procedure | +19.8% | +7.5% | 0.42 | -75.6% | - | - |
| v0.1 | +334.9% | +79.7% | 1.59 | -27.0% | 1384 | 49% |
| v0.2 | +44.7% | +15.9% | 0.56 | -75.7% | 524 | 41% |
| hold_eq | +252.9% | +65.4% | 1.00 | -80.1% | - | - |

## Rolling origin

|   fold | tune                   | validate               | chosen                                        |   tune_sharpe |   val_sharpe |   val_rank_pct |   median_val_sharpe_all |
|-------:|:-----------------------|:-----------------------|:----------------------------------------------|--------------:|-------------:|---------------:|------------------------:|
|      0 | 2022-01-01..2023-07-01 | 2023-07-01..2024-01-01 | core_mkt_fund pe=0.9 pn=6 mh=0 em=1.0 mf=True |          0.34 |         3.43 |           0.32 |                    3.74 |
|      1 | 2022-01-01..2024-01-01 | 2024-01-01..2024-07-01 | core_mkt_fund pe=0.8 pn=6 mh=6 em=1.0 mf=True |          1.92 |         1.95 |           0.9  |                    1.05 |
|      2 | 2022-01-01..2024-07-01 | 2024-07-01..2025-01-01 | core_mkt_fund pe=0.8 pn=6 mh=6 em=1.0 mf=True |          1.91 |         0.23 |           0.15 |                    0.98 |
|      3 | 2022-01-01..2025-01-01 | 2025-01-01..2025-07-01 | core_fund pe=0.8 pn=1 mh=6 em=1.0 mf=True     |          1.67 |        -1.86 |           0.04 |                   -0.81 |
|      4 | 2022-01-01..2025-07-01 | 2025-07-01..2026-01-01 | core_fund pe=0.6 pn=3 mh=0 em=2.0 mf=True     |          1.13 |        -1.52 |           0.43 |                   -1.33 |

## Stability

```
{
 "pairwise_spearman_mean": 0.07461267676387112,
 "pairwise_spearman_min": -0.3758593298671288,
 "pairwise_spearman_max": 0.6010296260015571,
 "top_decile_overlap_mean": 0.1,
 "spearman_matrix": [
  [
   1.0,
   0.6,
   0.29,
   -0.38,
   0.17
  ],
  [
   0.6,
   1.0,
   0.32,
   -0.13,
   -0.2
  ],
  [
   0.29,
   0.32,
   1.0,
   0.18,
   -0.02
  ],
  [
   -0.38,
   -0.13,
   0.18,
   1.0,
   -0.08
  ],
  [
   0.17,
   -0.2,
   -0.02,
   -0.08,
   1.0
  ]
 ],
 "dev_vs_holdout_spearman": 0.27060759048551974,
 "median_val_sharpe_by_feature_set": {
  "core": 0.68,
  "core_fund": 1.04,
  "core_mkt": 0.5,
  "core_mkt_fund": 0.67
 },
 "median_val_sharpe_by_market_filter": {
  "false": 0.84,
  "true": 0.63
 },
 "share_of_folds_feature_set_wins": {
  "core_mkt_fund": 3,
  "core_fund": 2
 }
}
```