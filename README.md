# Yubi Challenge - Problem 3: Adversarial Market-Making Agent

An inventory-aware market-making agent that quotes profitably while staying
resilient to adverse selection and toxic order flow, plus the simulator,
hard risk layer, test suite and benchmark harness around it.

## One-command run

```bash
make run                      # tests + full benchmark (~40 s), no network needed
# or
docker build -t yubi-mm . && docker run --rm yubi-mm
```

Runtime is **stdlib-only Python 3.11** (no third-party runtime dependencies);
`pytest==8.3.3` is the only pinned dev dependency. Results are written to
`results/benchmark.md` and `results/benchmark.json`.

## Layout

```
src/mm/orderbook.py   price-time-priority LOB, post-only quotes, unique fill ids
src/mm/simulator.py   market model: hidden fair value, jumps, toxic regimes, informed traders
src/mm/risk.py        HARD risk layer (inventory cap, no crossing, fat-finger band, drawdown kill-switch)
src/mm/toxicity.py    VPIN + signed-flow imbalance + own-fill markout
src/mm/agents.py      Baseline, Avellaneda-Stoikov, Defensive (AS + toxicity defence), Reckless (test-only)
src/mm/benchmark.py   multi-seed, paired, out-of-sample benchmark
tests/                44 tests: book fuzzing, risk fuzzing, simulator invariants, agent behaviour
```

## How the agent works

1. **Core quoting** - Avellaneda-Stoikov: reservation price `r = mid - q*gamma*sigma^2*tau`,
   half-spread `0.5*(gamma*sigma^2*tau + (2/gamma)*ln(1+gamma/k))`, online EWMA volatility.
2. **Toxic-flow defence** - a score in [0,1] from (a) VPIN, (b) EWMA signed-flow imbalance,
   (c) adverse markout of the agent's own fills, plus a jump detector. When it rises the agent
   widens, leans its reservation price *with* the flow, shrinks size, and pulls the side being
   picked off.
3. **Hard risk layer** - enforced outside the strategy, so even a buggy strategy can't break limits:
   inventory cap (worst-case over any partial fills), no crossed/self-crossed quotes, fat-finger
   price band, NaN/garbage input rejection, drawdown kill-switch with liquidation.

## Plugging in another strategy / tournament adapter

Subclass `mm.core.Agent`, implement `quote(Observation) -> Quote` (and optionally `on_fill`). The
tournament's real API was not specified in the brief; only `quote()` needs to be adapted to it.

## Evaluation honesty

* Defensive-layer thresholds were tuned on seeds 0-5 over `calm/toxic/jump/stress`.
  The benchmark uses seeds 1000+ and a `holdout` scenario never used for tuning.
* The AS core uses the same parameters for the AS and Defensive agents, so the comparison
  isolates the value of the toxicity layer.
* Results are from a *simulator I wrote*; they show relative behaviour, not live-market profit.
