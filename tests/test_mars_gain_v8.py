from dataclasses import replace
import pytest
from experiments.mars_gain_choice_v8 import decide
from experiments.mars_gain_v8 import PRIOR, SCOPE, QUESTION, crossfit, observe, probe
from experiments.mars_growth_choice_v7 import Option
from src.algorithms.epistemic_gain import Belief, Probe, forecast, predict_access
from src.knowledge.contracts import KnowledgeEvidence


def evidence():
    return KnowledgeEvidence(
        {"wood": 1, "wood_pickaxe": 0},
        {"crafted": False},
        {"action": "make_wood_pickaxe"},
        {"world": SCOPE},
        {"question": QUESTION, "control": True, "paired": True, "retained": 1},
        "valid",
    )


def test_randomness_is_not_information():
    b = Belief("env", "q", (0.5, 0.5))
    assert Probe("env", "q", "p", (0.5, 0.5)).information(b) == 0
    assert Probe("env", "q", "p", (0, 1)).information(b) == 1
    p = Probe("env", "q", "p", (0.1, 0.9))
    assert p.information(b) == pytest.approx(0.531004406)
    assert p.conditional(b, True).mass == pytest.approx((0.1, 0.9))


def test_no_repeated_credit_and_known_noisy_rule():
    h = observe(PRIOR, evidence())
    assert probe(1).information(h) == 0
    assert probe(2).information(h) == 1
    assert observe(h, evidence()) == h
    with pytest.raises(ValueError):
        observe(h, replace(evidence(), after_state={"crafted": True}))
    assert Probe("w", "q", "test", (0.3,)).information(Belief("w", "q", (1.0,))) == 0


def test_invalid_evidence_is_not_refutation():
    for status in ("invalid", "unknown", "confounded"):
        assert observe(PRIOR, replace(evidence(), evidence_validity=status)) == PRIOR
    for change in (
        dict(environment_scope={"world": "other"}),
        dict(before_state={"wood": 0, "wood_pickaxe": 0}),
        dict(
            intervention_metadata={
                "question": QUESTION,
                "paired": True,
                "control": False,
            }
        ),
        dict(after_state={"crafted": None}),
    ):
        with pytest.raises(ValueError):
            observe(PRIOR, replace(evidence(), **change))


def test_group_and_future_leakage():
    rates = {i: [0, 0.2, 0.4, 0.7] for i in range(16)}
    groups = {i: i // 2 for i in rates}
    expected = crossfit(rates, groups)
    rates[0][3] = 0
    rates[1][3] = 0.1
    assert crossfit(rates, groups)[0] == expected[0]
    assert crossfit(rates, groups)[2] != expected[2]


def test_equally_useful_reuse_prevents_unnecessary_practice():
    r = Option("reuse", 0, 0, 0, 5, 10, 1, True)
    new = Option("train", 20, 0, 0.1, 25, 30, 2)

    def pick(h, b=30):
        return decide(
            h, [(r, 0.9), (new, 0.8)], b, info_weight=1, skill_weight=0, step_price=0.01
        )

    decision = pick(PRIOR)
    assert decision.chosen.plan.spi == "reuse" and decision.gain_vs_no_practice == 0
    assert decision.plans[1].information.extra_bits == pytest.approx(-0.1)
    h = observe(PRIOR, evidence())
    assert pick(h).chosen.plan.spi == "train"
    assert pick(h).gain_vs_no_practice == pytest.approx(0.55)
    assert pick(h, 29).chosen is None


def test_reach_and_value_are_separate():
    z = forecast(PRIOR, probe(1), 0.0, baseline_bits=0.4)
    assert z.bits_if_valid == 1 and z.expected_bits == 0 and z.extra_bits == -0.4
    assert predict_access(0.25, [(0.25, 1), (0.9, 0)]) > 0.5
    with pytest.raises(ValueError):
        forecast(PRIOR, probe(1), float("nan"), baseline_bits=0)


def test_malformed_inputs():
    with pytest.raises(ValueError):
        Belief("env", "q", (0.2, 0.3))
    with pytest.raises(ValueError):
        Probe("w", "q", "xx", (0.0, 2.0))
    with pytest.raises(ValueError):
        Probe("wrong", "q", "xx", (1.0,)).information(PRIOR)
    with pytest.raises(ValueError):
        predict_access(0.5, [])
