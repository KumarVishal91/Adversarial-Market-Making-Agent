import random

import pytest

from mm.orderbook import BUY, SELL, OrderBook


def test_price_time_priority():
    b = OrderBook()
    o1 = b.add_limit("a", SELL, 101, 5)
    o2 = b.add_limit("b", SELL, 101, 5)
    o3 = b.add_limit("c", SELL, 100, 5)
    fills = b.market_order("t", BUY, 12)
    # best price first, then FIFO within a level
    assert [(f.maker_oid, f.price, f.qty) for f in fills] == [(o3, 100, 5), (o1, 101, 5), (o2, 101, 2)]
    assert b.get(o2).qty == 3
    b.check_invariants()


def test_limit_price_respected_and_remainder_discarded():
    b = OrderBook()
    b.add_limit("a", SELL, 100, 3)
    b.add_limit("a", SELL, 105, 3)
    fills = b.market_order("t", BUY, 10, limit_price=102)
    assert sum(f.qty for f in fills) == 3
    assert b.best_ask() == 105


def test_post_only_rejects_crossing_orders():
    b = OrderBook()
    b.add_limit("a", SELL, 100, 1)
    assert b.add_limit("x", BUY, 100, 1) is None
    assert b.add_limit("x", BUY, 101, 1) is None
    assert b.add_limit("x", BUY, 99, 1) is not None
    assert not b.is_crossed()


def test_cancel():
    b = OrderBook()
    oid = b.add_limit("a", BUY, 99, 4)
    assert b.cancel(oid) is True
    assert b.cancel(oid) is False
    assert b.best_bid() is None
    b.check_invariants()


@pytest.mark.parametrize("bad", [0, -1])
def test_invalid_qty_raises(bad):
    with pytest.raises(ValueError):
        OrderBook().add_limit("a", BUY, 100, bad)


def test_fuzz_book_invariants_and_no_double_fills():
    """Random order flow: book never crossed, no fill id repeats, no maker is
    ever filled for more than its original quantity, quantity is conserved."""
    rng = random.Random(123)
    b = OrderBook()
    live, filled_by_oid, orig = [], {}, {}
    seen_fill_ids = set()
    for _ in range(20000):
        r = rng.random()
        if r < 0.5:
            side = rng.choice([BUY, SELL])
            px = 1000 + rng.randint(-10, 10)
            qty = rng.randint(1, 6)
            oid = b.add_limit("m", side, px, qty)
            if oid:
                live.append(oid)
                orig[oid] = qty
        elif r < 0.7 and live:
            b.cancel(live.pop(rng.randrange(len(live))))
        else:
            side = rng.choice([BUY, SELL])
            qty = rng.randint(1, 15)
            lim = None if rng.random() < 0.5 else 1000 + rng.randint(-10, 10)
            fills = b.market_order("t", side, qty, lim)
            assert sum(f.qty for f in fills) <= qty
            for f in fills:
                assert f.fill_id not in seen_fill_ids
                seen_fill_ids.add(f.fill_id)
                filled_by_oid[f.maker_oid] = filled_by_oid.get(f.maker_oid, 0) + f.qty
                assert filled_by_oid[f.maker_oid] <= orig[f.maker_oid]
        b.check_invariants()
