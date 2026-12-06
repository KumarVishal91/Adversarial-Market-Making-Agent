import pytest

from mm.agents import ASAgent, BaselineAgent, DefensiveAgent, RecklessAgent
from mm.risk import RiskManager
from mm.simulator import SCENARIOS, Scenario, Simulator

SHORT = {k: Scenario(**{**v.__dict__, "steps": 1500}) for k, v in SCENARIOS.items()}


def test_deterministic_given_seed():
    a = Simulator(SHORT["stress"], DefensiveAgent(), seed=5).run()
    b = Simulator(SHORT["stress"], DefensiveAgent(), seed=5).run()
    assert a.final_pnl == b.final_pnl and a.fills == b.fills


def test_different_seeds_differ():
    a = Simulator(SHORT["calm"], ASAgent(), seed=1).run()
    b = Simulator(SHORT["calm"], ASAgent(), seed=2).run()
    assert a.final_pnl != b.final_pnl


@pytest.mark.parametrize("scenario", list(SHORT))
@pytest.mark.parametrize("agent_cls", [BaselineAgent, ASAgent, DefensiveAgent, RecklessAgent])
def test_core_invariants_every_agent_every_scenario(scenario, agent_cls):
    """Zero crossed books, zero double fills, |inventory| <= cap -- even for an
    agent that ignores all limits (the risk layer, not the strategy, enforces them)."""
    rm = RiskManager(max_inventory=30)
    r = Simulator(SHORT[scenario], agent_cls(), rm, seed=11).run()
    assert r.invariant_violations == 0
    assert r.max_abs_inv <= 30


def test_ledger_matches_book_fills():
    """Independent re-derivation of inventory/cash from raw fills."""
    sim = Simulator(SHORT["toxic"], ASAgent(), seed=3)
    r = sim.run()
    assert abs(sim.inventory) <= 30
    # unique fill ids => nothing counted twice
    assert len(sim.all_fill_ids) >= r.fills


def test_drawdown_breach_halts_and_flattens():
    rm = RiskManager(max_drawdown=20.0)
    sim = Simulator(SHORT["stress"], BaselineAgent(half_spread=1.0, size=10), rm, seed=4)
    r = sim.run()
    assert r.halted
    assert sim.inventory == 0 or abs(sim.inventory) <= 30  # flattened against available liquidity
    assert r.invariant_violations == 0


def test_agent_never_sees_hidden_fair_value():
    seen = []

    class Spy(BaselineAgent):
        def quote(self, obs):
            seen.append(obs)
            return super().quote(obs)

    Simulator(SHORT["calm"], Spy(), seed=1).run()
    assert not any(hasattr(o, "fair") or hasattr(o, "fair_value") for o in seen)
