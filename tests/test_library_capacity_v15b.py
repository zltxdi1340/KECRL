import pytest
from src.algorithms.library_capacity import TransitionPanel


def test_overlap_and_reliability():
    p = TransitionPanel((("a",), ("b",), ("a", "b")), (0.25, 0.25, 0.5))
    assert p.score({}) == 0
    assert p.score({"a": 0.8, "b": 0.6}) == pytest.approx(0.75)
    assert p.gain({"a": 1}, "b", 1, 0.5) == pytest.approx(0.125)
    assert p.gain({}, "b", 1, 0.5) == pytest.approx(0.375)
    assert p.gain({"a": 1}, "a", 1, 1) == 0
    assert p.gain({"a": 1}, "b", 0.8, 0) == 0
    assert p.gain({"b": 0.5}, "b", 0.75, 1) == pytest.approx(0.1875)


def test_validation():
    for w in ((0.0,), (1.0, 1.0), (float("nan"),)):
        with pytest.raises(ValueError):
            TransitionPanel((("a",),), w)
    p = TransitionPanel((("a",),), (1.0,))
    with pytest.raises(ValueError):
        p.gain({}, "x", 1, 0.5)
    with pytest.raises(ValueError):
        p.score({"a": 1.1})


def test_marginal_choice():
    pytest.importorskip("mars")
    from experiments.mars_capacity_v15b import (
        PANEL,
        bids_for,
        CapacityAgent,
        request_for,
    )

    a = CapacityAgent("library", 100)
    assert not (a.specs or a.modules or a.policies)
    opts, _ = a.menu({})
    assert len(opts) == 6 and all(not z["questions"] for z in opts.values())
    assert all(v["spi"] == request_for(k, a.tpl).spi_id for k, v in opts.items())
    assert PANEL.gain({}, "table", 1, 0.5) == pytest.approx(1 / 8)
    assert PANEL.gain({"tree": 1, "furnace": 1}, "table", 1, 0.5) == pytest.approx(
        1 / 24
    )
    assert PANEL.score({"tree": 1, "furnace": 1}) < PANEL.score({"tree": 1, "wood": 1})
    assert bids_for("library", opts, {}, 36, 0)[0] is None
    assert not bids_for("library", opts, {}, 15, 0)[1]
    for t in ("table", "wood"):
        opts[t]["questions"] = {"x": {"bits": 0.95}, "y": {"bits": 0.95}}
    assert (
        bids_for(
            "library", {t: opts[t] for t in ("table", "wood")}, {"tree": 1}, 36, 0
        )[0]
        == "wood"
    )
