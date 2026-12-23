import pytest
from experiments.mars_growth_v21_long import (
    seeds,
    restore,
    ROOTS,
    LIVES,
    PREFIX,
    original_seeds,
    Memory,
    Learner,
)
from experiments.audit_mars_growth_v21_long import period, shadow


def test_same_prefix_no_overlaps():
    assert (
        len({seeds(i, j)[0] for i in range(ROOTS) for j in range(LIVES)})
        == ROOTS * LIVES
    )
    for i in range(ROOTS):
        for j in range(PREFIX):
            assert seeds(i, j) == original_seeds(i, j)
        assert seeds(i, 99)[1] == seeds(i, 0)[1]
    with pytest.raises(ValueError):
        seeds(0, 100)


def test_predeclared_windows_and_sparse_counts():
    r = [dict(steps=i) for i in range(1, 101)]
    r[-1]["only"] = 1
    assert period(r, 12, 32)["steps"] == 22.5
    assert period(r, 80, 100) == {"steps": 90.5, "only": 0.05}


def test_shadow_does_not_change_memory_or_rng():
    m = Memory()
    m.fx.discover(-1, 0, 0, 0)
    m.tried.update({0: 1, 1: 1})
    m.cost.update({0: 40, 1: 1})
    m.drops[0] = 1
    a = Learner(m, 3, 1, [0, 1])
    o = dict(
        pos=(0, 0),
        values=(5,),
        facing=0,
        adjacent=(0, 1, 2, 3),
        busy=False,
        terminal=False,
    )
    a.start(dict(o, values=(9,)))
    before = m.digest(), a.rng.getstate()
    d = {"token": -1, "k": 0}
    assert shadow(a, o, "cost", d)["mode"] == "check"
    assert shadow(a, o, "remove", d)["mode"] == "probe"
    assert before == (m.digest(), a.rng.getstate()) and not a.visits


def test_bad_chain_rejected():
    d = dict(
        i=0,
        j=12,
        arm="continual",
        seeds=seeds(0, 12),
        version="v21-long",
        limit=420,
        begin="bad",
    )
    with pytest.raises(AssertionError):
        restore(d, Memory())
