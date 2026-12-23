"""Synthetic tests only. Never read sealed games or construct native environments."""
from copy import deepcopy
import json
import pytest

from experiments import icml_knowledge_v3 as b
from experiments import icml_custody_v3 as c
from test_crafter_knowledge_formal_v2 import FixtureRoom


@pytest.fixture
def synthetic():
    return c.knowledge(87101, dict(geometry=set(), seed=set()), "synthetic")


def test_independent_roles(synthetic):
    scenes = [s for m in synthetic.values() for s in m["scenes"]]
    for key in ("geometry_sha256", "initial_sha256", "scene_id", "base_world_id", "seed"):
        assert len({s[key] for s in scenes}) == len(scenes) == 52
    assert all(s["partition"] == key for key, m in synthetic.items() for s in m["scenes"])
    assert [len(m["scenes"]) for m in synthetic.values()] == [13, 13, 26]
    assert sum(b.STEP.values()) == 1586
    assert (2 * 1586 + 5088 + 5664) * 48 == 668352


def test_terminal_commitment(tmp_path):
    path = tmp_path/"toy.json"
    payload = dict(terminal_execution=False, ids=[1, 2])
    assert c.emit(path, payload, False) == c.emit(path, payload, True)
    with pytest.raises(ValueError, match="drift"):
        c.emit(path, dict(payload, ids=[1, 3]), True)
    with pytest.raises(FileExistsError):
        c.emit(path, payload, False)


def test_reserved_scene_rejected(monkeypatch):
    row = c.m._base_row(72001, 0, c.p.COMPOSITION, "chain", 0, 17)
    class Frame:
        def tobytes(self):
            return b"synthetic"
    monkeypatch.setattr(c.m.rgb, "frame", lambda *_: Frame())
    used = {key:set() for key in ("seed", "scene_id", "family", "first_rgb_sha256")}
    old = {key:set() for key in ("seed_sha256", "scene_sha256", "family", "first_rgb_sha256")}
    old["family"].add(row["family"])
    assert c.reserve(row, None, used, old) is None
    old["family"].clear()
    assert c.reserve(row, None, used, old)
    assert c.reserve(row, None, used, old) is None


def test_fail_closed(tmp_path, synthetic):
    with pytest.raises(ValueError, match="allocation"):
        b.measure(tmp_path, synthetic, "native", FixtureRoom)
    with pytest.raises(ValueError, match="root"):
        b.admit(87101, "bad")
    with pytest.raises(ValueError, match="synthetic"):
        b.measure(tmp_path, synthetic, "development", FixtureRoom)


@pytest.fixture(scope="module")
def complete(tmp_path_factory):
    folder = tmp_path_factory.mktemp("synthetic-knowledge")
    plan = c.knowledge(87102, dict(geometry=set(), seed=set()), "synthetic")
    b.measure(folder, plan, "synthetic", FixtureRoom)
    return folder, plan


def test_full_recovery(complete):
    folder, plan = complete
    result = b.audit_root(folder, plan, "synthetic")
    assert result["ready"] and result["steps"] == 1378
    assert result["acquisition"] == 26 and result["pairs"] == 78
    assert result["backend"] == "synthetic"


@pytest.mark.parametrize("tamper", ["task", "budget", "view", "snapshot", "wrong_root"])
def test_reject_edits(complete, tmp_path, tamper):
    import shutil
    folder, plan = complete
    shutil.copytree(folder, tmp_path/"case")
    target = tmp_path/"case"
    name = {"task": "tasks", "snapshot": "snapshot"}.get(tamper, "receipt")
    path = target/f"{name}.json"
    data = json.loads(path.read_text())
    if tamper == "task":
        data[0]["actions"][1]["action"] = "noop"
    elif tamper == "budget":
        data["counts"]["confirmation/verified_evolution"]["env_step"] -= 1
    elif tamper == "view":
        data["projection"].pop("wood_pickaxe")
    elif tamper == "snapshot":
        data["budget_remaining"] += 1
    else:
        data["root"] += 1
    path.write_text(json.dumps(data))
    with pytest.raises((ValueError, PermissionError)):
        b.audit_root(target, deepcopy(plan), "synthetic")
