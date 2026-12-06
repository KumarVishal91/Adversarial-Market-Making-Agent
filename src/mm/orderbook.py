"""Price-time priority limit order book (integer ticks, integer quantities).

Design notes
------------
* Prices are integers (ticks). Quantities are integers. No floating point is
  used anywhere in matching, so fills are exact and reproducible.
* Resting orders are *post-only*: an order that would cross the book is
  rejected rather than executed. Only ``market_order`` takes liquidity.
* Every fill gets a unique, monotonically increasing ``fill_id`` so tests can
  prove that no fill is ever reported twice ("zero double-fills").
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Deque, Dict, List, Optional, Tuple

BUY = 1
SELL = -1


@dataclass(slots=True)
class Order:
    oid: int
    owner: str
    side: int
    price: int
    qty: int  # remaining quantity
    orig_qty: int


@dataclass(frozen=True, slots=True)
class Fill:
    fill_id: int
    price: int
    qty: int
    taker_side: int  # +1 = aggressive buyer, -1 = aggressive seller
    taker_owner: str
    maker_oid: int
    maker_owner: str


class OrderBook:
    def __init__(self) -> None:
        self._bids: Dict[int, Deque[Order]] = {}
        self._asks: Dict[int, Deque[Order]] = {}
        self._orders: Dict[int, Order] = {}
        self._next_oid = 1
        self._next_fill_id = 1

    # ------------------------------------------------------------------ views
    def best_bid(self) -> Optional[int]:
        return max(self._bids) if self._bids else None

    def best_ask(self) -> Optional[int]:
        return min(self._asks) if self._asks else None

    def mid(self) -> Optional[float]:
        bb, ba = self.best_bid(), self.best_ask()
        if bb is None or ba is None:
            return None
        return 0.5 * (bb + ba)

    def depth(self, levels: int = 3) -> Tuple[List[Tuple[int, int]], List[Tuple[int, int]]]:
        bids = sorted(self._bids, reverse=True)[:levels]
        asks = sorted(self._asks)[:levels]
        return (
            [(p, sum(o.qty for o in self._bids[p])) for p in bids],
            [(p, sum(o.qty for o in self._asks[p])) for p in asks],
        )

    def is_crossed(self) -> bool:
        bb, ba = self.best_bid(), self.best_ask()
        return bb is not None and ba is not None and bb >= ba

    def open_order_count(self) -> int:
        return len(self._orders)

    def get(self, oid: int) -> Optional[Order]:
        return self._orders.get(oid)

    # ------------------------------------------------------------- mutations
    def add_limit(self, owner: str, side: int, price: int, qty: int) -> Optional[int]:
        """Rest a post-only limit order. Returns order id, or None if rejected
        because it would cross the opposite side."""
        if side not in (BUY, SELL):
            raise ValueError("side must be +1 or -1")
        if not isinstance(price, int) or not isinstance(qty, int) or qty <= 0:
            raise ValueError("price must be int, qty must be positive int")
        if side == BUY:
            ba = self.best_ask()
            if ba is not None and price >= ba:
                return None
        else:
            bb = self.best_bid()
            if bb is not None and price <= bb:
                return None
        order = Order(self._next_oid, owner, side, price, qty, qty)
        self._next_oid += 1
        book = self._bids if side == BUY else self._asks
        book.setdefault(price, deque()).append(order)
        self._orders[order.oid] = order
        return order.oid

    def cancel(self, oid: int) -> bool:
        order = self._orders.pop(oid, None)
        if order is None:
            return False
        book = self._bids if order.side == BUY else self._asks
        level = book[order.price]
        level.remove(order)
        if not level:
            del book[order.price]
        return True

    def cancel_owner(self, owner: str) -> int:
        oids = [o.oid for o in self._orders.values() if o.owner == owner]
        for oid in oids:
            self.cancel(oid)
        return len(oids)

    def market_order(
        self, owner: str, side: int, qty: int, limit_price: Optional[int] = None
    ) -> List[Fill]:
        """Take liquidity with price-time priority. If ``limit_price`` is given
        the order never trades through it (marketable-limit / IOC semantics);
        any unfilled remainder is discarded."""
        if qty <= 0:
            return []
        fills: List[Fill] = []
        remaining = qty
        book = self._asks if side == BUY else self._bids
        while remaining > 0 and book:
            px = min(book) if side == BUY else max(book)
            if limit_price is not None:
                if (side == BUY and px > limit_price) or (side == SELL and px < limit_price):
                    break
            level = book[px]
            while remaining > 0 and level:
                maker = level[0]
                traded = min(remaining, maker.qty)
                maker.qty -= traded
                remaining -= traded
                fills.append(
                    Fill(self._next_fill_id, px, traded, side, owner, maker.oid, maker.owner)
                )
                self._next_fill_id += 1
                if maker.qty == 0:
                    level.popleft()
                    del self._orders[maker.oid]
            if not level:
                del book[px]
        return fills

    # ------------------------------------------------------------ invariants
    def check_invariants(self) -> None:
        """Raise AssertionError if any structural invariant is broken."""
        assert not self.is_crossed(), "book is crossed"
        seen = 0
        for side, book in ((BUY, self._bids), (SELL, self._asks)):
            for px, level in book.items():
                assert level, "empty price level left in book"
                for o in level:
                    assert o.side == side and o.price == px
                    assert 0 < o.qty <= o.orig_qty
                    assert self._orders.get(o.oid) is o
                    seen += 1
        assert seen == len(self._orders), "order index out of sync with levels"
