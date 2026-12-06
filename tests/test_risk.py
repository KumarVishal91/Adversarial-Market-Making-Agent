import math
import random

from mm.core import Observation, Quote
from mm.risk import RiskManager


def obs(inv=0, bb=9998, ba=10002, mid=10000.0, cap=30):
    return Observation(0, bb, ba, mid, [], [], [], inv, 0.0, cap)


def test_inventory_cap_math_for_any_partial_fill_combination():
    rm = RiskManager(max_inventory=30, max_order_qty=10)
    rng = random.Random(1)
    for _ in range(5000):
        inv = rng.randint(-30, 30)
        q = rm.sanitize(Quote(9990, rng.randint(0, 10**6), 10010, rng.randint(0, 10**6)), obs(inv))
        # worst case: any x in [0,bid_qty] buys and any y in [0,ask_qty] sells
        assert inv + q.bid_qty <= 30
        assert inv - q.ask_qty >= -30


def test_never_crossed_and_never_crosses_book_under_adversarial_input():
    rm = RiskManager()
    rng = random.Random(2)
    for _ in range(5000):
        bid = rng.uniform(9900, 10100)
        ask = rng.uniform(9900, 10100)  # frequently crossed vs itself and vs book
        q = rm.sanitize(Quote(bid, rng.randint(0, 20), ask, rng.randint(0, 20)),
                        obs(rng.randint(-30, 30)))
        if q.bid_qty:
            assert q.bid_px < 10002
        if q.ask_qty:
            assert q.ask_px > 9998
        if q.bid_qty and q.ask_qty:
            assert q.bid_px < q.ask_px


def test_non_finite_and_garbage_inputs_neutralised():
    rm = RiskManager()
    for q in (Quote(float("nan"), 5, 10003, 5), Quote(9997, 5, float("inf"), 5),
              Quote(9997, -5, 10003, float("nan")), Quote(None, 5, None, 5)):
        out = rm.sanitize(q, obs())
        assert out.bid_qty >= 0 and out.ask_qty >= 0
        for px, qty in ((out.bid_px, out.bid_qty), (out.ask_px, out.ask_qty)):
            if qty:
                assert px is not None and math.isfinite(px)


def test_fat_finger_price_band():
    rm = RiskManager(price_band=25)
    q = rm.sanitize(Quote(5000, 3, 20000, 3), obs(bb=None, ba=None))
    assert q.bid_px >= 10000 - 25 and q.ask_px <= 10000 + 25


def test_drawdown_halts_and_requests_flatten_permanently():
    rm = RiskManager(max_drawdown=100)
    rm.update_pnl(50.0)
    rm.update_pnl(-60.0)  # drawdown 110 > 100
    assert rm.halted
    q = rm.sanitize(Quote(9990, 5, 10010, 5), obs(inv=12))
    assert q.flatten and q.bid_qty == 0 and q.ask_qty == 0
    rm.update_pnl(1000.0)  # recovery does not un-halt
    assert rm.halted
