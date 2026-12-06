import random

from mm.agents import ASAgent, DefensiveAgent, as_quote
from mm.core import Observation
from mm.toxicity import FlowToxicity, MarkoutTracker


def obs(t, mid=10000.0, trades=(), inv=0):
    return Observation(t, int(mid) - 2, int(mid) + 2, mid, [], [], list(trades), inv, 0.0, 30)


def test_as_reservation_skews_against_inventory():
    r_long, _ = as_quote(100.0, +10, 0.5, 0.05, 1.0, 20)
    r_short, _ = as_quote(100.0, -10, 0.5, 0.05, 1.0, 20)
    r_flat, _ = as_quote(100.0, 0, 0.5, 0.05, 1.0, 20)
    assert r_long < r_flat < r_short


def test_as_spread_grows_with_volatility():
    _, h_lo = as_quote(100.0, 0, 0.2, 0.05, 1.0, 20)
    _, h_hi = as_quote(100.0, 0, 2.0, 0.05, 1.0, 20)
    assert h_hi > h_lo


def test_vpin_zero_for_balanced_and_high_for_one_sided_flow():
    bal, one = FlowToxicity(bucket_volume=10), FlowToxicity(bucket_volume=10)
    for _ in range(50):
        bal.update([(10000, 5, 1), (10000, 5, -1)])
        one.update([(10000, 5, 1), (10000, 5, 1)])
    assert bal.vpin < 0.05
    assert one.vpin > 0.95
    assert one.imbalance > 0.9 and bal.imbalance < 0.1


def test_markout_positive_when_price_moves_against_fill():
    m = MarkoutTracker(horizon=2)
    m.add_fill(0, +3, 100.0)  # we bought, price then falls
    m.update(1, 99.0)
    m.update(2, 98.0)
    assert m.adverse > 0
    m2 = MarkoutTracker(horizon=2)
    m2.add_fill(0, +3, 100.0)  # we bought, price rises (good for us)
    m2.update(2, 102.0)
    assert m2.adverse < 0


def test_defensive_widens_and_pulls_exposed_side_under_toxic_flow():
    calm, tox = DefensiveAgent(), DefensiveAgent()
    rng = random.Random(0)
    qc = qt = None
    for t in range(60):
        noise = [(10000, rng.randint(1, 2), rng.choice([1, -1]))]
        qc = calm.quote(obs(t, trades=noise))
        qt = tox.quote(obs(t, trades=[(10000, 4, 1), (10000, 3, 1)]))  # relentless buying
    assert tox.last_toxicity > 0.8 > calm.last_toxicity
    calm_spread = qc.ask_px - qc.bid_px
    assert (qt.ask_qty == 0) or (qt.ask_px - qt.bid_px > calm_spread)
    assert qt.ask_qty == 0  # sellers' side (ask) pulled while buyers lift


def test_defensive_reacts_to_price_jump():
    a = DefensiveAgent()
    for t in range(40):
        a.quote(obs(t, mid=10000.0))
    a.quote(obs(40, mid=10015.0))  # 15-tick gap
    assert a.last_toxicity >= 0.6 * 0.99


def test_agents_emit_two_sided_positive_size_when_calm():
    for ag in (ASAgent(), DefensiveAgent()):
        q = ag.quote(obs(0))
        assert q.bid_qty > 0 and q.ask_qty > 0 and q.bid_px < q.ask_px
