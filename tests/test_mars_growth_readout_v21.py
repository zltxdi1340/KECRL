import pytest
from experiments.busy_mars_growth_v21 import Filtered, measurements
from experiments.audit_mars_growth_v21 import check_trial, windows


def test_busy_filter_only_masks_qualified_bouts():
    f = Filtered()
    for token in (-1, 2):
        f.discover(token, 3, 0, 0)
        d = dict(
            mode="check", token=token, a=0, span=1, k=3, spi=f.live[token, 3]["spi"]
        )
        f.execute(1, d, True)
        f.execute(2, d, True)
    f.discover(-1, 4, 1, 0)
    assert len(list(f.eligible(7))) == 3
    assert {(s["token"], s["k"]) for s in f.eligible(8)} == {(2, 3), (-1, 4)}


def test_death_step_charged_not_survived():
    trace = dict(
        steps=2,
        records=[
            dict(
                events=[
                    dict(busy=True, terminal=False),
                    dict(busy=False, terminal=True),
                ]
            )
        ],
    )
    assert measurements(trace) == dict(alive=1, forced=1, forced_death=1)
    assert windows([dict(alive=i) for i in range(12)])["growth"] == 8


def test_reject_duplicate_life():
    with pytest.raises(AssertionError):
        check_trial(dict(born=0, checks=[(1, True), (1, True)], module="unearned"))
