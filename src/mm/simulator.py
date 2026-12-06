"""Event-driven market simulator.

Market model (all prices in integer ticks, hidden fair value F is a float):

* F follows a Brownian motion with optional jumps and optional *toxic regimes*
  (a 2-state Markov chain). In a toxic regime F drifts persistently in one
  direction and informed traders become much more active.
* Background market makers quote a stale reference (F lagged by ``bg_lag``
  steps) at a wide fixed spread, so the agent competes for queue priority.
* Each step, noise traders (Poisson arrivals, random side/size) and informed
  traders (who know F and only trade when it is profitable vs the resting
  price) hit the book *before* the agent can re-quote. This ordering is what
  creates adverse selection: stale quotes get picked off after F moves.
* The agent cancels / replaces its quotes once per step, after seeing the book
  and public trades, but never F.

Common random numbers: the fair-value path and the arrival randomness use
separate RNG streams that never depend on the agent, so different agents are
compared on *identical* market paths for a given seed.
"""
from __future__ import annotations

import math
import random
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional

from .core import Agent, Observation, Quote, Trade
from .orderbook import BUY, SELL, Fill, OrderBook
from .risk import RiskManager

AGENT = "agent"
BG = "bg"


@dataclass(frozen=True)
class Scenario:
    name: str
    steps: int = 5000
    start_price: float = 10000.0
    sigma: float = 0.4  # ticks / step
    jump_prob: float = 0.0
    jump_size: float = 0.0
    toxic_enter: float = 0.0  # P(calm -> toxic) per step
    toxic_exit: float = 0.02  # P(toxic -> calm) per step
    toxic_drift: float = 0.0  # ticks / step during toxic regime
    noise_rate: float = 0.6  # Poisson mean noise orders / step
    noise_max_qty: int = 3
    informed_prob: float = 0.03
    informed_prob_toxic: float = 0.6
    informed_qty: int = 4
    informed_lookahead: int = 5  # informed traders know F this many steps ahead
    bg_half_spread: int = 2
    bg_levels: int = 3
    bg_qty: int = 5
    bg_lag: int = 2


SCENARIOS: Dict[str, Scenario] = {
    "calm": Scenario("calm"),
    "toxic": Scenario("toxic", toxic_enter=0.005, toxic_drift=0.35),
    "jump": Scenario("jump", jump_prob=0.004, jump_size=10.0),
    "stress": Scenario("stress", sigma=0.6, jump_prob=0.004, jump_size=12.0,
                       toxic_enter=0.006, toxic_drift=0.45),
    # hold-out: never used while tuning agent parameters
    "holdout": Scenario("holdout", sigma=1.0, jump_prob=0.002, jump_size=15.0,
                        toxic_enter=0.004, toxic_drift=0.6, noise_rate=1.2,
                        informed_prob=0.06, bg_half_spread=4),
}


@dataclass
class RunResult:
    agent: str
    scenario: str
    seed: int
    steps: int
    final_pnl: float  # mark-to-fair (hidden F) in ticks
    final_pnl_mid: float
    sharpe: float  # per-step Sharpe * sqrt(1000)  ("per 1000-step day")
    max_drawdown: float
    max_abs_inv: int
    avg_abs_inv: float
    fills: int
    volume: int
    quote_steps: int
    edge_vs_mid: float  # spread capture (ticks), vs mid at quote time
    adverse_selection: float  # ticks lost to the fair value moving against fills (5-step look-ahead)
    invariant_violations: int
    halted: bool
    risk_stats: Dict[str, int]
    latencies_ns: List[int] = field(default_factory=list, repr=False)
    pnl_path: List[float] = field(default_factory=list, repr=False)


def _poisson(rng: random.Random, lam: float) -> int:
    limit, k, p = math.exp(-lam), 0, 1.0
    while True:
        p *= rng.random()
        if p <= limit:
            return k
        k += 1


class Simulator:
    def __init__(
        self,
        scenario: Scenario,
        agent: Agent,
        risk: Optional[RiskManager] = None,
        seed: int = 0,
        audit: bool = True,
        record_path: bool = False,
        measure_latency: bool = False,
    ) -> None:
        self.sc = scenario
        self.agent = agent
        self.risk = risk or RiskManager()
        self.seed = seed
        self.audit = audit
        self.record_path = record_path
        self.measure_latency = measure_latency
        self.book = OrderBook()
        self.inventory = 0
        self.cash = 0.0
        self.all_fill_ids: set = set()
        self.violations = 0
        self._agent_oids: List[int] = []
        self._bg_oids: List[int] = []
        self._fill_edge_mid = 0.0
        self._fill_adverse = 0.0
        self._agent_fills_step: List[tuple] = []

    # ----------------------------------------------------------- accounting
    def _apply_fill(self, fill: Fill, mid_ref: float, fair: float) -> None:
        if fill.fill_id in self.all_fill_ids:  # double-fill detector
            self.violations += 1
        self.all_fill_ids.add(fill.fill_id)
        if fill.maker_owner == AGENT:
            s = -fill.taker_side * fill.qty
        elif fill.taker_owner == AGENT:
            s = fill.taker_side * fill.qty
        else:
            return
        self.inventory += s
        self.cash -= fill.price * s
        self._fill_edge_mid += s * (mid_ref - fill.price)
        self._fill_adverse += s * (mid_ref - fair)
        self._agent_fills_step.append((fill.price, s))
        self._volume += abs(s)
        self._nfills += 1

    # ------------------------------------------------------------ bg quotes
    def _refresh_bg(self, ref: int) -> None:
        sc = self.sc
        for oid in self._bg_oids:
            self.book.cancel(oid)
        self._bg_oids = []
        for i in range(sc.bg_levels):
            for side, px in ((BUY, ref - sc.bg_half_spread - i), (SELL, ref + sc.bg_half_spread + i)):
                oid = self.book.add_limit(BG, side, px, sc.bg_qty)
                if oid is not None:
                    self._bg_oids.append(oid)

    # ------------------------------------------------------------------ run
    def run(self) -> RunResult:
        sc = self.sc
        rng_p = random.Random(self.seed * 2 + 1)  # price path (agent independent)
        rng_f = random.Random(self.seed * 2 + 2)  # order arrivals (agent independent)
        look = sc.informed_lookahead
        # Precompute the hidden path (agent independent => common random numbers)
        path_F: List[float] = []
        path_tox: List[bool] = []
        F = sc.start_price
        toxic, drift_sign = False, 1
        for _ in range(sc.steps + look + 1):
            if toxic:
                if rng_p.random() < sc.toxic_exit:
                    toxic = False
            elif sc.toxic_enter > 0 and rng_p.random() < sc.toxic_enter:
                toxic = True
                drift_sign = 1 if rng_p.random() < 0.5 else -1
            F += sc.sigma * rng_p.gauss(0.0, 1.0)
            if toxic:
                F += drift_sign * sc.toxic_drift
            if sc.jump_prob > 0 and rng_p.random() < sc.jump_prob:
                F += sc.jump_size * (1 if rng_p.random() < 0.5 else -1)
            path_F.append(F)
            path_tox.append(toxic)
        F = sc.start_price
        self._volume = 0
        self._nfills = 0
        self._refresh_bg(int(round(F)))
        last_mid = float(self.book.mid())
        trades_since: List[Trade] = []
        pnl_prev, peak, max_dd = 0.0, 0.0, 0.0
        incr: List[float] = []
        inv_abs_sum, max_inv = 0, 0
        quote_steps = 0
        lat: List[int] = []
        path: List[float] = []
        pnl_mid = 0.0

        for t in range(sc.steps):
            # a. hidden fair value (precomputed) ---------------------------
            F = path_F[t]
            toxic = path_tox[t]
            F_inf = path_F[t + look]
            F_ref = path_F[max(0, t - sc.bg_lag)]

            # b. order flow hits the (stale) resting book ------------------
            self._agent_fills_step = []
            n_noise = _poisson(rng_f, sc.noise_rate)
            events = []
            for _ in range(n_noise):
                events.append(("n", BUY if rng_f.random() < 0.5 else SELL,
                               rng_f.randint(1, sc.noise_max_qty)))
            p_inf = sc.informed_prob_toxic if toxic else sc.informed_prob
            if rng_f.random() < p_inf:
                events.append(("i", 0, sc.informed_qty))
            rng_f.shuffle(events)
            for kind, side, qty in events:
                if kind == "n":
                    fills = self.book.market_order("noise", side, qty)
                else:
                    m = self.book.mid()
                    m = last_mid if m is None else m
                    if F_inf >= m:
                        fills = self.book.market_order("informed", BUY, qty, int(math.floor(F_inf)))
                    else:
                        fills = self.book.market_order("informed", SELL, qty, int(math.ceil(F_inf)))
                for f in fills:
                    trades_since.append((f.price, f.qty, f.taker_side))
                    self._apply_fill(f, last_mid, F_inf)

            # c. notify agent of its fills ---------------------------------
            for px, s in self._agent_fills_step:
                self.agent.on_fill(t, px, s)

            # d. refresh competitors, cancel agent's stale quotes -------------
            for oid in self._agent_oids:
                self.book.cancel(oid)
            self._agent_oids = []
            self._refresh_bg(int(round(F_ref)))

            # e. agent quotes (through the hard risk layer) -----------------
            bb, ba = self.book.best_bid(), self.book.best_ask()
            mid = 0.5 * (bb + ba) if bb is not None and ba is not None else last_mid
            bids, asks = self.book.depth(3)
            obs = Observation(t, bb, ba, mid, bids, asks, trades_since,
                              self.inventory, self.cash, self.risk.max_inventory)
            trades_since = []
            if self.measure_latency:
                t0 = time.perf_counter_ns()
                raw = self.agent.quote(obs)
                lat.append(time.perf_counter_ns() - t0)
            else:
                raw = self.agent.quote(obs)
            q = self.risk.sanitize(raw, obs)
            if q.flatten:
                if self.inventory != 0:
                    side = SELL if self.inventory > 0 else BUY
                    for f in self.book.market_order(AGENT, side, abs(self.inventory)):
                        self._apply_fill(f, mid, F_inf)
            else:
                if q.bid_qty > 0:
                    oid = self.book.add_limit(AGENT, BUY, q.bid_px, q.bid_qty)
                    if oid is not None:
                        self._agent_oids.append(oid)
                if q.ask_qty > 0:
                    oid = self.book.add_limit(AGENT, SELL, q.ask_px, q.ask_qty)
                    if oid is not None:
                        self._agent_oids.append(oid)
                if self._agent_oids:
                    quote_steps += 1
            last_mid = mid

            # f. bookkeeping & invariant audit -----------------------------
            pnl_true = self.cash + self.inventory * F
            pnl_mid = self.cash + self.inventory * mid
            self.risk.update_pnl(pnl_mid)
            incr.append(pnl_true - pnl_prev)
            pnl_prev = pnl_true
            peak = max(peak, pnl_true)
            max_dd = max(max_dd, peak - pnl_true)
            inv_abs_sum += abs(self.inventory)
            max_inv = max(max_inv, abs(self.inventory))
            if self.record_path:
                path.append(pnl_true)
            if self.audit:
                if self.book.is_crossed():
                    self.violations += 1
                if abs(self.inventory) > self.risk.max_inventory:
                    self.violations += 1
                if t % 100 == 0:
                    self.book.check_invariants()

        n = len(incr)
        mean = sum(incr) / n
        var = sum((x - mean) ** 2 for x in incr) / max(1, n - 1)
        sharpe = (mean / math.sqrt(var) * math.sqrt(1000.0)) if var > 0 else 0.0
        return RunResult(
            agent=self.agent.name, scenario=sc.name, seed=self.seed, steps=sc.steps,
            final_pnl=pnl_prev, final_pnl_mid=pnl_mid, sharpe=sharpe, max_drawdown=max_dd,
            max_abs_inv=max_inv, avg_abs_inv=inv_abs_sum / n, fills=self._nfills,
            volume=self._volume, quote_steps=quote_steps,
            edge_vs_mid=self._fill_edge_mid, adverse_selection=self._fill_adverse,
            invariant_violations=self.violations, halted=self.risk.halted,
            risk_stats=dict(self.risk.stats), latencies_ns=lat, pnl_path=path,
        )
