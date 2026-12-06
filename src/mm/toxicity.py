"""Toxic order-flow detection.

Three independent, cheap online signals are combined into a score in [0, 1]:

* VPIN (Easley, Lopez de Prado, O'Hara): mean |buy - sell| / V over the last
  ``n_buckets`` equal-volume buckets. High => one-sided (informed) flow.
* EWMA signed-flow imbalance in [-1, 1]; its sign gives the direction of
  pressure (positive = aggressive buyers).
* Markout: realised adverse price move after our own fills (EWMA, ticks per
  unit). This is the *direct* measurement of being picked off.

All updates are O(1) amortised per trade.
"""
from __future__ import annotations

from collections import deque
from typing import Deque, Iterable, List, Tuple

from .core import Trade


def _clip01(x: float) -> float:
    return 0.0 if x < 0.0 else 1.0 if x > 1.0 else x


class FlowToxicity:
    def __init__(self, bucket_volume: int = 20, n_buckets: int = 8, alpha: float = 0.15,
                 vpin_lo: float = 0.25, vpin_hi: float = 0.65,
                 imb_lo: float = 0.35, imb_hi: float = 0.75) -> None:
        self.bucket_volume = bucket_volume
        self.alpha = alpha
        self._buckets: Deque[float] = deque(maxlen=n_buckets)
        self._buy = 0.0
        self._sell = 0.0
        self._sv = 0.0  # EWMA signed volume
        self._av = 0.0  # EWMA gross volume
        self.vpin_lo, self.vpin_hi = vpin_lo, vpin_hi
        self.imb_lo, self.imb_hi = imb_lo, imb_hi

    def update(self, trades: Iterable[Trade]) -> None:
        net = gross = 0
        for _, qty, side in trades:
            net += side * qty
            gross += qty
            remaining = qty
            while remaining > 0:
                room = self.bucket_volume - (self._buy + self._sell)
                take = min(room, remaining)
                if side > 0:
                    self._buy += take
                else:
                    self._sell += take
                remaining -= take
                if self._buy + self._sell >= self.bucket_volume - 1e-9:
                    self._buckets.append(abs(self._buy - self._sell) / self.bucket_volume)
                    self._buy = self._sell = 0.0
        a = self.alpha
        self._sv = (1 - a) * self._sv + a * net
        self._av = (1 - a) * self._av + a * gross

    @property
    def vpin(self) -> float:
        return sum(self._buckets) / len(self._buckets) if self._buckets else 0.0

    @property
    def imbalance(self) -> float:
        return self._sv / self._av if self._av > 1e-9 else 0.0

    def flow_score(self) -> float:
        v = _clip01((self.vpin - self.vpin_lo) / (self.vpin_hi - self.vpin_lo))
        i = _clip01((abs(self.imbalance) - self.imb_lo) / (self.imb_hi - self.imb_lo))
        return 0.5 * v + 0.5 * i


class MarkoutTracker:
    """Tracks adverse selection of the agent's own fills.

    For a fill of signed qty s at quote-time mid m0, the adverse move after
    ``horizon`` steps is  -s * (mid_{t+h} - m0) / |s|  (ticks per unit; positive
    = price moved against us)."""

    def __init__(self, horizon: int = 5, alpha: float = 0.2, decay: float = 0.99) -> None:
        self.horizon = horizon
        self.alpha = alpha
        self.decay = decay
        self._pending: Deque[Tuple[int, int, float]] = deque()  # (t, signed_qty, mid_ref)
        self.adverse = 0.0

    def add_fill(self, t: int, signed_qty: int, mid_ref: float) -> None:
        self._pending.append((t, signed_qty, mid_ref))

    def update(self, t: int, mid: float) -> None:
        updated = False
        while self._pending and t - self._pending[0][0] >= self.horizon:
            _, s, m0 = self._pending.popleft()
            move = -(1 if s > 0 else -1) * (mid - m0)
            self.adverse = (1 - self.alpha) * self.adverse + self.alpha * move
            updated = True
        if not updated:
            self.adverse *= self.decay
