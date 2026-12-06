# Problem 3 – Adversarial Market-Making Agent

**Candidate Name:** [FULL NAME]
**Institution & Roll Identifier:** [COLLEGE | ROLL NUMBER]
**GitHub Repository Link:** [URL]
**Target Commit Hash:** [SHA]

## 1. Problem Definition
Quote a bid and ask continuously so spread capture exceeds losses from inventory risk and adverse selection (counterparties who know the price is about to move). Inventory must always stay inside a hard limit.

## 2. Solution Approach with Use Case
1. The agent sees only public data: book, public trades, own fills.
2. Each step: Avellaneda–Stoikov (AS) reservation price and spread.
3. A toxicity score (0–1) widens, leans with the flow, shrinks size, pulls the exposed side.
4. A hard risk layer sanitises every quote.

**Trade-offs.** Quoting inside competitors wins queue priority but earns ~1 tick/fill. Defence costs fills in calm markets, so a dead-zone ignores the toxicity noise floor. Thresholds are simple and explainable rather than learned (easier to defend, less overfitting).

## 3. User Interface
CLI only; `make run` writes `results/benchmark.md|json`.

## 4. System Architecture & Technical Approach
**Market model.** Hidden fair value F: Brownian motion + jumps + a 2-state toxic regime (drift; informed arrival probability 0.03→0.6). Informed traders know F five steps ahead and trade only where profitable; noise traders arrive Poisson; competing makers quote a stale F. Flow hits resting quotes *before* the agent re-quotes, creating adverse selection.

**AS:** r = m − qγσ²τ; half-spread = ½[γσ²τ + (2/γ)ln(1+γ/k)], σ from an EWMA of mid changes.

**Toxicity:** VPIN (8 buckets × 20 lots), EWMA signed-flow imbalance, EWMA adverse markout of own fills (5-step horizon), jump detector (>6σ move). Score = max(flow score, markout score), dead-zone 0.4.

**Data structures.** Order book: price→deque (FIFO) dicts plus an oid index; integer ticks/lots, so matching is exact. All signals are O(1) per trade.

## 5. Invariants, Concurrency & Edge Conditions
Guaranteed by `risk.py`, outside strategy code:
* |inventory| ≤ 30 under any partial-fill combination (bid ≤ cap−inv, ask ≤ cap+inv).
* No crossed or self-crossed quotes; post-only book rejects crossing orders.
* NaN/inf/negative/oversized inputs neutralised; ±25-tick fat-finger band.
* Drawdown breach → permanent halt + liquidation.
* Unique fill ids → zero double-fills; book checked every 100 steps.

Tests (44): 20 000-op book fuzz; 5 000-case adversarial risk fuzz; every agent × scenario invariant check; a `RecklessAgent` quoting 10⁶ lots at crossed prices; determinism; jump/one-sided-flow reactions. Disabling the inventory cap makes 7 tests fail (mutation check).

## 6. Empirical Benchmarks
Parameters: 10 seeds × 5 000 steps, seeds 1000+ (tuning used seeds 0–5 only), common random numbers, `holdout` scenario never used in tuning. PnL in ticks vs hidden F, mean ± s.e.m.

| Scenario | AS PnL | Defensive PnL | Paired Δ (t) | Max-DD AS→Def |
|---|---|---|---|---|
| calm | 3483 ± 30 | 3522 ± 29 | +39 (4.4) | 17→16 |
| toxic | 2608 ± 65 | 2925 ± 50 | +317 (7.4) | 97→57 |
| jump | 2711 ± 86 | 2598 ± 113 | **−112 (−2.2)** | 54→55 |
| stress | 1455 ± 92 | 1733 ± 72 | +278 (6.1) | 106→94 |
| holdout | 3408 ± 204 | 4434 ± 145 | +1026 (9.4) | 214→186 |

The naive baseline loses in toxic/stress (−419, −364). In `toxic`, defensive cut adverse selection 239→135 ticks. **The defence does not help against pure unannounced jumps** (it is slightly worse), because jump risk is only detectable after the first print.

`quote()` latency (defensive): p50 8.4 µs, p99 23.5 µs; simulator ≈25 000 steps/s. Zero invariant violations in 150 audited runs; the reckless agent's 26 829 oversized quotes were all clipped (max |inv| = 30).

## 7. Trade-Off Analysis & Scalability Limits
* Python favours clarity over speed. At 10× scale the bottlenecks are best-price lookups, `depth()` and per-step cancel/replace. Remedy: array price ladder with cached best pointers, amend-in-place, and a Rust/C++ matching core under the Python strategy.
* Lower γ earned more PnL with larger drawdown in tuning; γ=0.03 is a compromise.
* Results come from my own simulator, not replayed market data.

## 8. AI Assistance Audit Log
**Tools:** Claude (Anthropic) generated the first draft of the code, tests and this document; I reviewed and ran everything.

**Flaws found during the build:**
1. *Rounding bug.* The risk layer first rounded bids down / asks up "to be conservative". With a ~1.1-tick AS half-spread that pushed every quote to the back of the competitors' queue, so the agent got almost no fills (≈60 vs ≈2 000). Diagnosis: fills collapsed while edge/fill was fine. Fix: nearest-tick rounding plus the no-crossing clamp.
2. *Toxic flow was too weak.* Informed traders initially knew only the current F, so adverse selection was negligible and every strategy looked profitable. Fix: five-step look-ahead on a precomputed, agent-independent path.
3. *Unfair comparison.* γ=0.06 for AS made comparisons misleading versus a better-tuned AS. Fix: same core γ=0.03 for both, isolating the toxicity layer.
