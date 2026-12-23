import pytest
from src.algorithms.spi_sharing import estimate
from src.algorithms.skill_investment import Record

GOOD = Record(0, 12, 12)
BAD = Record(0, 4, 12)


def test_exact_two_blocks():
    pred, links = estimate({"x": [GOOD], "y": [GOOD]})
    assert links["x"]["y"] == pytest.approx(4 / 7)
    assert pred["adaptive"]["x"].q == pytest.approx(4 / 7 * 0.75 + 3 / 7 * 2 / 3)
    assert pred["independent"]["x"].q == pytest.approx(2 / 3)
    assert pred["pooled"]["x"].q == pytest.approx(0.75)
    assert links["x"]["x"] == 1


def test_relabel_and_separation():
    rows = {"a": [GOOD] * 8, "b": [GOOD] * 8, "c": [BAD] * 8}
    p, l = estimate(rows)
    assert l["a"]["b"] > l["a"]["c"]
    renamed, rl = estimate({"z": rows["a"], "h": rows["c"], "f": rows["b"]})
    assert p["adaptive"]["a"].q == pytest.approx(renamed["adaptive"]["z"].q)
    assert l["a"]["c"] == pytest.approx(rl["z"]["h"])
    assert l["b"]["c"] == pytest.approx(l["c"]["b"])


def test_one_and_invalid():
    p, _ = estimate({"s": [BAD]})
    assert p["adaptive"] == p["independent"] == p["pooled"]
    for x in (
        {},
        {"s": []},
        {"a": [BAD], "b": [Record(1, 1, 2)]},
        {str(i): [GOOD] for i in range(11)},
    ):
        with pytest.raises(ValueError):
            estimate(x)


def test_partial_counts_inform_sharing():
    rows = {"a": [BAD] * 4, "b": [BAD] * 4, "c": [Record(0, 8, 12)] * 4}
    _, l = estimate(rows)
    _, b = estimate(rows, binary=True)
    assert b["a"]["b"] == pytest.approx(b["a"]["c"])
    assert l["a"]["b"] > l["a"]["c"]


def test_disjoint_seeds_and_common_budget():
    from experiments.mars_sharing_v12 import start_seed, schedule, CANDIDATES, decide

    seen = set()
    for role in (False, True):
        for r in range(12):
            for s, (k, t) in enumerate(CANDIDATES):
                for j in range(4):
                    base = start_seed(role, r, s, j)
                    masks = []
                    for offset, n in [(0, 12), (12, 4), (16, 12), (28, 6)]:
                        ids = [schedule(base, k, offset, i) for i in range(n)]
                        assert not seen.intersection(ids)
                        seen.update(ids)
                        assert {x // 4 % 3 for x in ids} == set(range(k))
                        if n == 12:
                            masks.append(sorted(x % 12 for x in ids))
                    assert masks[0] == masks[1]
    options = {"m": dict(module=None, questions=[(str(i), 0.91) for i in range(4)])}
    assert (
        decide(options, "old", {"m": "x"}, {"x": {"q": 0.8, "delta": 0.6}})["selected"]
        == "m"
    )
    assert (
        decide(options, "old", {"m": "x"}, {"x": {"q": 0.1, "delta": 0}})["selected"]
        is None
    )
