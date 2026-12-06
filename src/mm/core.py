"""Shared data types and the Agent interface.

To plug a strategy into the simulator (or an external tournament harness),
subclass ``Agent`` and implement ``quote``. The agent only ever sees public
information (``Observation``); it never sees the hidden fair value.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Tuple

Trade = Tuple[int, int, int]  # (price, qty, taker_side)


@dataclass(frozen=True)
class Observation:
    t: int
    best_bid: Optional[int]
    best_ask: Optional[int]
    mid: float
    bids: List[Tuple[int, int]]  # top-of-book (price, qty), best first
    asks: List[Tuple[int, int]]
    trades: List[Trade]  # public trades printed since the previous observation
    inventory: int
    cash: float
    max_inventory: int


@dataclass(frozen=True)
class Quote:
    """One bid and one ask. Prices may be floats; the risk layer rounds them
    conservatively (bid down, ask up). qty == 0 means "no quote on that side"."""

    bid_px: Optional[float] = None
    bid_qty: int = 0
    ask_px: Optional[float] = None
    ask_qty: int = 0
    flatten: bool = False  # set by the risk layer only: liquidate inventory


class Agent:
    name = "agent"

    def quote(self, obs: Observation) -> Quote:  # pragma: no cover - interface
        raise NotImplementedError

    def on_fill(self, t: int, price: int, signed_qty: int) -> None:
        """signed_qty > 0: the agent bought; < 0: the agent sold."""
        return None
