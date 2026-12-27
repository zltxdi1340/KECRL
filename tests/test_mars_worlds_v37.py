from pathlib import Path
import tempfile
import pytest

from experiments import mars_worlds_v37 as m
from experiments import mars_worlds_panel_v37 as p
from experiments.icml_v30_dev import seed_world, life_for
from src.skills import mars_tech_v31 as tech


def test_scopes_and_primitive_space():
    base = tech.SCOPE
    for i, w in enumerate(m.WORLDS):
        with m.scope(i):
            a = m.Fork(1, "persistent")
            assert a.skills.scope["name"] == "native37-" + w
            assert not a.skills.scope["strokes"]
            assert list(a.skills.orders) == ["contact"]
            assert not (a.native.qualified or a.native.pending)
        assert tech.SCOPE is base
    with pytest.raises(ValueError):
        m.native.config("missing")


def test_roles_and_indices():
    seen = set()
    for stage, (n, w, b) in m.STAGES.items():
        for i in range(n):
            first = m.seeds(stage, i, 0, post=False)[0]
            second = m.seeds(stage, i, 0, post=True)[0]
            start = 2144000000 + p.index(stage, i) * 10000
            for s, count in [(first, w), (second, b), (start, 64)]:
                assert s > 2145450000 and s + count < 2**31
                assert not seen.intersection(range(s, s + count))
                seen.update(range(s, s + count))
    with pytest.raises(AssertionError):
        p.index("open", 48)


def test_default_matches_original_and_rejects_strokes():
    with tempfile.TemporaryDirectory(dir="tmp") as f:
        seed = 2145900011
        seed_world(seed)
        old = life_for(False, Path(f) / "original", seed, 4)
        actions = ["move_left", "do", "move_right", "noop"]
        obs = [old.observation()] + [old.act(a) for a in actions]
        seed_world(seed)
        new = m.native.NativeLife("default", Path(f) / "native", seed, 4)
        with pytest.raises(ValueError):
            new.act("paddle_a")
        assert new.initial == old.initial
        assert obs == [new.observation()] + [new.act(a) for a in actions]


def test_panel_order_and_empty_cell_prior():
    labels = p.cases(("preflight", 0))
    x = dict(
        cells=[[0, 0] for _ in range(16)],
        covered=0,
        wood_calls=0,
        metrics=dict(new_minerals=0),
    )
    row = dict(i=0, world="default", scores={k: x for k in m.ARMS})
    assert p.score(row, labels, "preflight")["full"]["brier"] == 0.25
    labels[0]["y"] = 1 - labels[0]["y"]
    with pytest.raises(AssertionError):
        p.score(row, labels, "preflight")


def test_held_and_unheld_coverage():
    a = dict(covered=2, brier=0.2)
    b = dict(covered=3, brier=0.1)
    r = {k: (a if k == "no_reuse" else b) for k in m.ARMS}
    delta = p.summary([r, r])["differences"]["full-no_reuse"]
    assert delta["covered"]["mean"] == 1 and delta["brier"]["mean"] == -0.1
