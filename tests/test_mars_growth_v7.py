from dataclasses import replace
import pytest
from experiments.mars_growth_choice_v7 import Option, choose, information_bits
from experiments.mars_recheck_infer_v6 import refine


def pick(h, options, b=80, price=0.01):
    return choose(h, options, b, info_weight=1, skill_weight=1, step_price=price)


def test_decisions_depend_on_evidence_alone():
    a = Option("north", 8, 0.8, 0.1, 10, 15, 1)
    b = Option("east", 8, 0.7, 0.1, 10, 15, 2)
    h = set(range(4))
    assert pick(h, [b, a]) == a
    after = refine(h, 1, True)
    assert information_bits(after, 1) == 0 and information_bits(after, 2) == 1
    assert pick(after, [b, a]) == b


def test_ability_gain_without_information():
    o = Option("practice", 12, 0, 0.5, 18, 20, 0)
    assert pick({1}, [o]) == o
    assert pick({1}, [replace(o, competence_delta=-0.1)]) is None


def test_budget_length_and_pause():
    short = Option("R", 4, 0.3, 0.15, 6, 12, 1)
    long = Option("R", 32, 0.65, 0.2, 35, 45, 1)
    assert pick({0, 2}, [short, long]) == long
    assert pick({0, 2}, [short, long], 44) == short
    assert pick({0, 2}, [short, long], 11) is None
    assert pick({0, 2}, [short, long], price=0.2) is None
    assert pick({0}, [replace(short, competence_delta=0)]) is None
    assert pick({0, 2}, [replace(short, competence_delta=0)]) is not None


def test_reuse_has_same_evidence_without_retraining():
    frozen = Option("R", 0, 0.8, 0, 3, 5, 1, True)
    train = Option("R", 16, 0.8, 0.01, 22, 26, 1)
    assert pick(set(range(4)), [train, frozen]) == frozen
    with pytest.raises(ValueError):
        replace(frozen, qualified=False)
    with pytest.raises(ValueError):
        replace(frozen, competence_delta=0.2)


def test_bad_metadata():
    with pytest.raises(ValueError):
        Option("R", 5, 1, 0.5, float("nan"), 7, 1)
    with pytest.raises(ValueError):
        information_bits([1, 1, 2], 1)
    with pytest.raises(ValueError):
        information_bits([], 1)
