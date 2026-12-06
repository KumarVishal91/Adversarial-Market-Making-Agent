"""Benchmark harness: ``python -m mm.benchmark``.

Runs every agent on identical market paths (common random numbers) over the
evaluation scenarios, using seeds >= EVAL_SEED_BASE (parameters were tuned on
seeds 0-5 only, and the ``holdout`` scenario was never used for tuning).
Writes results/benchmark.json and results/benchmark.md.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import statistics as st
import time
from typing import Dict, List

from .agents import ASAgent, BaselineAgent, DefensiveAgent, RecklessAgent
from .risk import RiskManager
from .simulator import SCENARIOS, RunResult, Simulator

EVAL_SEED_BASE = 1000
AGENTS = {
    "baseline": BaselineAgent,
    "avellaneda_stoikov": ASAgent,
    "defensive": DefensiveAgent,
}


def _ms(xs: List[float]) -> str:
    if len(xs) < 2:
        return f"{xs[0]:.1f}"
    return f"{st.mean(xs):.1f} ± {st.stdev(xs) / math.sqrt(len(xs)):.1f}"


def _pct(xs: List[int], p: float) -> float:
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(p * len(xs)))] / 1000.0  # ns -> us


def run_benchmark(seeds: int, steps: int, out_dir: str, scenarios: List[str]) -> dict:
    t_start = time.time()
    results: Dict[str, Dict[str, List[RunResult]]] = {}
    lat: Dict[str, List[int]] = {a: [] for a in AGENTS}
    total_steps = 0
    for sc_name in scenarios:
        sc = SCENARIOS[sc_name]
        sc = type(sc)(**{**sc.__dict__, "steps": steps})
        results[sc_name] = {}
        for a_name, mk in AGENTS.items():
            runs = []
            for k in range(seeds):
                r = Simulator(sc, mk(), RiskManager(), seed=EVAL_SEED_BASE + k,
                              measure_latency=True).run()
                lat[a_name].extend(r.latencies_ns)
                r.latencies_ns = []
                runs.append(r)
                total_steps += steps
            results[sc_name][a_name] = runs

    # adversarial agent: shows the *risk layer* bounds inventory by itself
    reckless = []
    for sc_name in scenarios:
        sc = SCENARIOS[sc_name]
        sc = type(sc)(**{**sc.__dict__, "steps": steps})
        for k in range(min(seeds, 3)):
            reckless.append(Simulator(sc, RecklessAgent(), RiskManager(),
                                      seed=EVAL_SEED_BASE + k).run())

    elapsed = time.time() - t_start
    lines: List[str] = []
    w = lines.append
    w(f"# Benchmark ({seeds} seeds x {steps} steps per run, eval seeds {EVAL_SEED_BASE}+)\n")
    w("PnL in ticks, marked to the hidden fair value. Mean ± s.e.m. across seeds. "
      "Sharpe = per-step Sharpe x sqrt(1000). Adverse sel. = ticks lost to the 5-step-ahead fair value moving "
      "against fills.\n")
    summary = {}
    for sc_name in scenarios:
        w(f"\n## Scenario: {sc_name}\n")
        w("| agent | PnL | Sharpe | max DD | max abs inv | fills | adverse sel. | spread edge |")
        w("|---|---|---|---|---|---|---|---|")
        summary[sc_name] = {}
        for a_name in AGENTS:
            rs = results[sc_name][a_name]
            w(f"| {a_name} | {_ms([r.final_pnl for r in rs])} | {_ms([r.sharpe for r in rs])} | "
              f"{_ms([r.max_drawdown for r in rs])} | {max(r.max_abs_inv for r in rs)} | "
              f"{_ms([float(r.fills) for r in rs])} | {_ms([r.adverse_selection for r in rs])} | "
              f"{_ms([r.edge_vs_mid for r in rs])} |")
            summary[sc_name][a_name] = {
                "pnl_mean": st.mean(r.final_pnl for r in rs),
                "sharpe_mean": st.mean(r.sharpe for r in rs),
                "max_dd_mean": st.mean(r.max_drawdown for r in rs),
                "max_abs_inv": max(r.max_abs_inv for r in rs),
                "fills_mean": st.mean(r.fills for r in rs),
                "adverse_mean": st.mean(r.adverse_selection for r in rs),
                "per_seed_pnl": [r.final_pnl for r in rs],
            }
        d = [x.final_pnl - y.final_pnl for x, y in
             zip(results[sc_name]["defensive"], results[sc_name]["avellaneda_stoikov"])]
        dd = [x.max_drawdown - y.max_drawdown for x, y in
              zip(results[sc_name]["defensive"], results[sc_name]["avellaneda_stoikov"])]
        t_stat = st.mean(d) / (st.stdev(d) / math.sqrt(len(d))) if len(d) > 1 and st.stdev(d) > 0 else float("nan")
        wins = sum(1 for x in d if x > 0)
        w(f"\nPaired defensive - AS: PnL {st.mean(d):+.1f} (t={t_stat:.2f}, defensive wins "
          f"{wins}/{len(d)} seeds), max-DD {st.mean(dd):+.1f}")
        summary[sc_name]["paired_defensive_minus_as"] = {
            "pnl_diff": st.mean(d), "t_stat": t_stat, "wins": wins, "n": len(d),
            "dd_diff": st.mean(dd)}

    w("\n## Decision latency (agent.quote, all runs)\n")
    w("| agent | p50 us | p99 us | p99.9 us |")
    w("|---|---|---|---|")
    latency = {}
    for a_name, xs in lat.items():
        latency[a_name] = {"p50_us": _pct(xs, 0.5), "p99_us": _pct(xs, 0.99), "p999_us": _pct(xs, 0.999)}
        w(f"| {a_name} | {latency[a_name]['p50_us']:.1f} | {latency[a_name]['p99_us']:.1f} | "
          f"{latency[a_name]['p999_us']:.1f} |")
    w(f"\nEnd-to-end simulator throughput: {total_steps / elapsed:,.0f} steps/s "
      f"(whole market incl. book matching, {total_steps:,} steps in {elapsed:.1f}s).")

    all_runs = [r for sc in results.values() for rs in sc.values() for r in rs]
    viol = sum(r.invariant_violations for r in all_runs)
    w("\n## Invariant audit\n")
    w(f"* Runs audited: {len(all_runs)} + {len(reckless)} adversarial 'reckless' runs")
    w(f"* Crossed-book / double-fill / inventory-cap violations (strategy agents): **{viol}**")
    w(f"* Max |inventory| strategy agents: {max(r.max_abs_inv for r in all_runs)} (cap 30)")
    w(f"* Reckless agent (quotes 10^6 lots at crossed prices): violations "
      f"**{sum(r.invariant_violations for r in reckless)}**, max |inventory| "
      f"**{max(r.max_abs_inv for r in reckless)}** (cap 30), "
      f"quantity clips {sum(r.risk_stats['qty_clipped'] for r in reckless)}, "
      f"price clamps {sum(r.risk_stats['price_clamped'] for r in reckless)}")
    md = "\n".join(lines)
    print(md)
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "benchmark.md"), "w") as f:
        f.write(md + "\n")
    payload = {"seeds": seeds, "steps": steps, "eval_seed_base": EVAL_SEED_BASE,
               "summary": summary, "latency": latency,
               "violations": viol, "elapsed_s": elapsed}
    with open(os.path.join(out_dir, "benchmark.json"), "w") as f:
        json.dump(payload, f, indent=2)
    return payload


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--steps", type=int, default=5000)
    ap.add_argument("--out", default="results")
    ap.add_argument("--scenarios", default="calm,toxic,jump,stress,holdout")
    a = ap.parse_args()
    run_benchmark(a.seeds, a.steps, a.out, a.scenarios.split(","))


if __name__ == "__main__":
    main()
