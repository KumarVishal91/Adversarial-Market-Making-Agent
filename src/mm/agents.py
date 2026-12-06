"""Market-making strategies.

BaselineAgent   fixed spread around mid, inventory-blind (naive reference).
ASAgent         Avellaneda-Stoikov (2008) inventory-skewed quoting.
DefensiveAgent  AS core + toxic-flow defence (VPIN / imbalance / markout /
                jump detector): widens, skews with the flow, shrinks size and
                pulls the exposed side when flow looks informed.
RecklessAgent   test-only: always quotes huge size at crossed prices, used to
                prove the *risk layer* (not the strategy) enforces limits.
"""
from __future__ import annotations

import math
from typing import Optional

from .core import Agent, Observation, Quote
from .toxicity import FlowToxicity, MarkoutTracker, _clip01


# Flow-signal thresholds chosen by random search on tuning seeds 0-5 (see README).
TUNED_FLOW = dict(vpin_lo=0.3, vpin_hi=0.7, imb_lo=0.45, imb_hi=0.85)


class SigmaEstimator:
    """EWMA estimate of per-step mid-price volatility (ticks)."""

    def __init__(self, alpha: float = 0.03, init: float = 0.5, floor: float = 0.15) -> None:
        self.alpha, self.floor = alpha, floor
        self.var = init * init
        self._prev: Optional[float] = None

    def update(self, mid: float) -> float:
        if self._prev is not None:
            d = mid - self._prev
            self.var = (1 - self.alpha) * self.var + self.alpha * d * d
        self._prev = mid
        return self.sigma

    @property
    def sigma(self) -> float:
        return max(self.floor, math.sqrt(self.var))


def as_quote(mid: float, inv: int, sigma: float, gamma: float, k: float, tau: float):
    """Avellaneda-Stoikov reservation price and optimal half-spread.

    r      = mid - q * gamma * sigma^2 * tau
    delta  = 0.5 * [gamma * sigma^2 * tau + (2/gamma) * ln(1 + gamma/k)]
    """
    reservation = mid - inv * gamma * sigma * sigma * tau
    half = 0.5 * (gamma * sigma * sigma * tau + (2.0 / gamma) * math.log(1.0 + gamma / k))
    return reservation, half


class BaselineAgent(Agent):
    name = "baseline"

    def __init__(self, half_spread: float = 2.0, size: int = 2) -> None:
        self.h, self.size = half_spread, size

    def quote(self, obs: Observation) -> Quote:
        return Quote(obs.mid - self.h, self.size, obs.mid + self.h, self.size)


class ASAgent(Agent):
    name = "avellaneda_stoikov"

    def __init__(self, gamma: float = 0.03, k: float = 1.0, tau: float = 20.0,
                 size: int = 3, min_half: float = 1.0) -> None:
        self.gamma, self.k, self.tau, self.size, self.min_half = gamma, k, tau, size, min_half
        self.sig = SigmaEstimator()

    def quote(self, obs: Observation) -> Quote:
        sigma = self.sig.update(obs.mid)
        r, half = as_quote(obs.mid, obs.inventory, sigma, self.gamma, self.k, self.tau)
        half = max(half, self.min_half)
        return Quote(r - half, self.size, r + half, self.size)


class DefensiveAgent(Agent):
    name = "defensive"

    def __init__(
        self,
        gamma: float = 0.03, k: float = 1.0, tau: float = 20.0, size: int = 3,
        min_half: float = 1.0,
        widen_gain: float = 1.5,      # spread multiplier slope on toxicity
        markout_gain: float = 0.5,    # ticks of extra half-spread per tick of adverse markout
        flow_skew: float = 3.0,       # ticks of reservation shift at imb=1, tox=1
        pull_threshold: float = 0.85, # pull the exposed side above this toxicity
        pull_both: float = 0.95,
        jump_sigmas: float = 6.0,     # |dmid| > jump_sigmas*sigma => jump regime
        jump_cooldown: int = 8,
        inv_taper: float = 0.7,
        deadzone: float = 0.4,        # ignore toxicity below this (noise floor)
        flow_kwargs: Optional[dict] = None,
    ) -> None:
        self.gamma, self.k, self.tau, self.size, self.min_half = gamma, k, tau, size, min_half
        self.widen_gain, self.markout_gain, self.flow_skew = widen_gain, markout_gain, flow_skew
        self.pull_threshold, self.pull_both = pull_threshold, pull_both
        self.jump_sigmas, self.jump_cooldown, self.inv_taper = jump_sigmas, jump_cooldown, inv_taper
        self.sig = SigmaEstimator()
        self.flow = FlowToxicity(**(flow_kwargs if flow_kwargs is not None else TUNED_FLOW))
        self.deadzone = deadzone
        self.mark = MarkoutTracker()
        self._last_mid: Optional[float] = None
        self._cooldown = 0
        self.last_toxicity = 0.0  # exposed for tests / dashboards

    def on_fill(self, t: int, price: int, signed_qty: int) -> None:
        if self._last_mid is not None:
            self.mark.add_fill(t, signed_qty, self._last_mid)

    def quote(self, obs: Observation) -> Quote:
        mid = obs.mid
        # jump detector (uses sigma *before* this move is absorbed)
        if self._last_mid is not None:
            if abs(mid - self._last_mid) > self.jump_sigmas * self.sig.sigma:
                self._cooldown = self.jump_cooldown
        sigma = self.sig.update(mid)
        self.flow.update(obs.trades)
        self.mark.update(obs.t, mid)
        self._last_mid = mid

        markout_term = _clip01(self.mark.adverse / 1.5)
        raw = max(self.flow.flow_score(), markout_term)
        tox = _clip01((raw - self.deadzone) / (1.0 - self.deadzone))
        if self._cooldown > 0:
            tox = max(tox, 0.6)
            self._cooldown -= 1
        self.last_toxicity = tox
        imb = self.flow.imbalance

        r, half = as_quote(mid, obs.inventory, sigma, self.gamma, self.k, self.tau)
        half = max(half, self.min_half)
        half = half * (1.0 + self.widen_gain * tox) + self.markout_gain * max(0.0, self.mark.adverse)
        r += self.flow_skew * imb * tox  # lean with the flow

        size = max(1, round(self.size * (1.0 - 0.5 * tox)))
        inv_frac = abs(obs.inventory) / max(1, obs.max_inventory)
        taper = max(0.0, 1.0 - self.inv_taper * inv_frac)
        bid_qty = ask_qty = size
        if obs.inventory > 0:
            bid_qty = max(1, round(size * taper))
        elif obs.inventory < 0:
            ask_qty = max(1, round(size * taper))

        if tox >= self.pull_both:
            bid_qty = ask_qty = 0
        elif tox >= self.pull_threshold:
            if imb > 0:
                ask_qty = 0  # buyers are lifting: ask side is being picked off
            elif imb < 0:
                bid_qty = 0
        return Quote(r - half, bid_qty, r + half, ask_qty)


class RecklessAgent(Agent):
    """Adversarial test agent: ignores every limit. Used to show that the risk
    layer, not the strategy, bounds inventory."""

    name = "reckless"

    def quote(self, obs: Observation) -> Quote:
        return Quote(obs.mid + 50.0, 10**6, obs.mid - 50.0, 10**6)
