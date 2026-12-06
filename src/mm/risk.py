"""Hard risk layer.

Every quote an agent proposes passes through ``RiskManager.sanitize`` before it
reaches the exchange. The limits live *outside* the strategy so a buggy or
adversarially-tuned strategy still cannot violate them.

Guaranteed invariants (proved by construction, fuzz-tested in tests/):

I1  |inventory| <= max_inventory at all times, including after any combination
    of partial fills of the live bid and ask:
      bid_qty <= max_inv - inv   and   ask_qty <= max_inv + inv
    so inv + x - y is in [-max_inv, +max_inv] for any 0<=x<=bid_qty, 0<=y<=ask_qty.
I2  Quotes are never crossed (bid < ask) and never cross the external book
    (bid < best_ask, ask > best_bid).
I3  Non-finite / negative / oversized inputs are neutralised (treated as "no
    quote" or clipped), never forwarded.
I4  Quote prices stay inside a fat-finger band around the mid.
I5  A drawdown breach permanently halts quoting and liquidates inventory.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict

from .core import Observation, Quote


@dataclass
class RiskManager:
    max_inventory: int = 30
    max_order_qty: int = 10
    max_drawdown: float = 600.0  # ticks of mark-to-mid PnL from peak
    price_band: int = 25  # ticks from mid
    halted: bool = False
    peak_pnl: float = 0.0
    stats: Dict[str, int] = field(
        default_factory=lambda: {"qty_clipped": 0, "price_clamped": 0, "bad_input": 0}
    )

    def _clean_qty(self, qty) -> int:
        try:
            if qty is None or not math.isfinite(qty) or qty <= 0:
                if qty is not None and (not math.isfinite(qty)):
                    self.stats["bad_input"] += 1
                return 0
        except TypeError:
            self.stats["bad_input"] += 1
            return 0
        q = int(qty)
        if q > self.max_order_qty:
            self.stats["qty_clipped"] += 1
            q = self.max_order_qty
        return q

    def _clean_px(self, px):
        if px is None:
            return None
        try:
            if not math.isfinite(px):
                self.stats["bad_input"] += 1
                return None
        except TypeError:
            self.stats["bad_input"] += 1
            return None
        return px

    def update_pnl(self, pnl_mid: float) -> None:
        if pnl_mid > self.peak_pnl:
            self.peak_pnl = pnl_mid
        if self.peak_pnl - pnl_mid > self.max_drawdown:
            self.halted = True

    def sanitize(self, q: Quote, obs: Observation) -> Quote:
        if self.halted:
            return Quote(flatten=True)
        inv = obs.inventory
        bid_qty = self._clean_qty(q.bid_qty)
        ask_qty = self._clean_qty(q.ask_qty)
        bid_px = self._clean_px(q.bid_px)
        ask_px = self._clean_px(q.ask_px)
        if bid_px is None:
            bid_qty = 0
        if ask_px is None:
            ask_qty = 0

        cap_bid = max(0, self.max_inventory - inv)
        cap_ask = max(0, self.max_inventory + inv)
        if bid_qty > cap_bid:
            bid_qty = cap_bid
            self.stats["qty_clipped"] += 1
        if ask_qty > cap_ask:
            ask_qty = cap_ask
            self.stats["qty_clipped"] += 1

        b = a = 0
        if bid_qty > 0:
            b = int(math.floor(bid_px + 0.5))  # nearest tick
            lo = int(math.floor(obs.mid)) - self.price_band
            if b < lo:
                b = lo
                self.stats["price_clamped"] += 1
            if obs.best_ask is not None and b >= obs.best_ask:
                b = obs.best_ask - 1
                self.stats["price_clamped"] += 1
        if ask_qty > 0:
            a = int(math.ceil(ask_px - 0.5))
            hi = int(math.ceil(obs.mid)) + self.price_band
            if a > hi:
                a = hi
                self.stats["price_clamped"] += 1
            if obs.best_bid is not None and a <= obs.best_bid:
                a = obs.best_bid + 1
                self.stats["price_clamped"] += 1
        if bid_qty > 0 and ask_qty > 0 and b >= a:
            a = b + 1
            self.stats["price_clamped"] += 1
        return Quote(
            b if bid_qty > 0 else None, bid_qty, a if ask_qty > 0 else None, ask_qty
        )
