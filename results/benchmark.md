# Benchmark (10 seeds x 5000 steps per run, eval seeds 1000+)

PnL in ticks, marked to the hidden fair value. Mean ± s.e.m. across seeds. Sharpe = per-step Sharpe x sqrt(1000). Adverse sel. = ticks lost to the 5-step-ahead fair value moving against fills.


## Scenario: calm

| agent | PnL | Sharpe | max DD | max abs inv | fills | adverse sel. | spread edge |
|---|---|---|---|---|---|---|---|
| baseline | 66.9 ± 64.8 | 0.2 ± 0.2 | 176.0 ± 22.3 | 17 | 62.7 ± 2.6 | 10.7 ± 4.4 | 148.6 ± 6.4 |
| avellaneda_stoikov | 3483.5 ± 30.2 | 12.0 ± 0.1 | 17.2 ± 0.9 | 8 | 2231.9 ± 11.7 | 138.2 ± 25.9 | 3607.1 ± 18.6 |
| defensive | 3522.2 ± 28.6 | 12.6 ± 0.1 | 15.6 ± 0.7 | 8 | 2128.4 ± 12.3 | 133.0 ± 26.6 | 3634.5 ± 18.4 |

Paired defensive - AS: PnL +38.7 (t=4.40, defensive wins 10/10 seeds), max-DD -1.7

## Scenario: toxic

| agent | PnL | Sharpe | max DD | max abs inv | fills | adverse sel. | spread edge |
|---|---|---|---|---|---|---|---|
| baseline | -419.0 ± 127.6 | -1.0 ± 0.3 | 670.8 ± 11.8 | 27 | 82.5 ± 13.5 | 170.2 ± 35.6 | 154.8 ± 39.9 |
| avellaneda_stoikov | 2607.6 ± 64.5 | 8.3 ± 0.2 | 97.2 ± 6.9 | 9 | 2279.9 ± 13.2 | 238.6 ± 27.5 | 3669.5 ± 31.1 |
| defensive | 2924.6 ± 49.9 | 9.9 ± 0.2 | 57.4 ± 8.3 | 9 | 2093.4 ± 15.6 | 135.2 ± 29.1 | 3549.1 ± 22.4 |

Paired defensive - AS: PnL +316.9 (t=7.41, defensive wins 10/10 seeds), max-DD -39.8

## Scenario: jump

| agent | PnL | Sharpe | max DD | max abs inv | fills | adverse sel. | spread edge |
|---|---|---|---|---|---|---|---|
| baseline | 23.9 ± 95.0 | 0.1 ± 0.2 | 276.3 ± 54.9 | 17 | 59.6 ± 4.5 | 22.2 ± 6.5 | 139.1 ± 13.9 |
| avellaneda_stoikov | 2710.7 ± 86.2 | 6.9 ± 0.3 | 54.0 ± 3.4 | 8 | 1963.0 ± 18.8 | 176.8 ± 52.0 | 2875.8 ± 43.8 |
| defensive | 2598.3 ± 112.6 | 7.0 ± 0.4 | 55.4 ± 3.0 | 7 | 1731.3 ± 37.5 | 151.9 ± 45.9 | 2766.9 ± 63.7 |

Paired defensive - AS: PnL -112.4 (t=-2.18, defensive wins 2/10 seeds), max-DD +1.4

## Scenario: stress

| agent | PnL | Sharpe | max DD | max abs inv | fills | adverse sel. | spread edge |
|---|---|---|---|---|---|---|---|
| baseline | -363.6 ± 120.0 | -0.5 ± 0.1 | 682.8 ± 27.7 | 26 | 63.7 ± 9.6 | 167.8 ± 40.3 | 108.0 ± 30.9 |
| avellaneda_stoikov | 1455.1 ± 92.1 | 3.5 ± 0.3 | 106.3 ± 6.8 | 7 | 1809.9 ± 22.6 | 251.0 ± 74.1 | 2301.3 ± 52.5 |
| defensive | 1732.5 ± 71.8 | 4.4 ± 0.2 | 94.0 ± 22.1 | 7 | 1496.3 ± 25.8 | 120.0 ± 55.0 | 2158.1 ± 52.8 |

Paired defensive - AS: PnL +277.5 (t=6.12, defensive wins 10/10 seeds), max-DD -12.2

## Scenario: holdout

| agent | PnL | Sharpe | max DD | max abs inv | fills | adverse sel. | spread edge |
|---|---|---|---|---|---|---|---|
| baseline | 1455.7 ± 754.2 | 0.8 ± 0.4 | 770.6 ± 14.8 | 30 | 793.2 ± 217.2 | 460.1 ± 97.9 | 2425.6 ± 693.4 |
| avellaneda_stoikov | 3408.0 ± 204.4 | 3.7 ± 0.3 | 214.1 ± 17.0 | 11 | 4527.6 ± 29.2 | 822.5 ± 57.8 | 5272.8 ± 172.3 |
| defensive | 4433.7 ± 145.1 | 5.2 ± 0.2 | 185.9 ± 16.5 | 11 | 3892.8 ± 72.1 | 682.0 ± 55.0 | 6040.7 ± 158.0 |

Paired defensive - AS: PnL +1025.7 (t=9.37, defensive wins 10/10 seeds), max-DD -28.2

## Decision latency (agent.quote, all runs)

| agent | p50 us | p99 us | p99.9 us |
|---|---|---|---|
| baseline | 1.1 | 4.3 | 18.7 |
| avellaneda_stoikov | 2.8 | 11.0 | 42.4 |
| defensive | 11.8 | 48.2 | 135.3 |

End-to-end simulator throughput: 16,877 steps/s (whole market incl. book matching, 750,000 steps in 44.4s).

## Invariant audit

* Runs audited: 150 + 15 adversarial 'reckless' runs
* Crossed-book / double-fill / inventory-cap violations (strategy agents): **0**
* Max |inventory| strategy agents: 30 (cap 30)
* Reckless agent (quotes 10^6 lots at crossed prices): violations **0**, max |inventory| **30** (cap 30), quantity clips 26829, price clamps 20483
