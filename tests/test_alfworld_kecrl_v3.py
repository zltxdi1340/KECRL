from importlib.util import find_spec
import json
from pathlib import Path

import pytest

from experiments.alfworld_kecrl_v1_gates import SceneSplit
from experiments.alfworld_kecrl_v1_smoke import REPLAY, SMOKE_GAME
from experiments.alfworld_kecrl_v3_checkpoint import SlotCheckpoint
from experiments.alfworld_kecrl_v3_workers import eligible_games
from src.environments import alfworld_kecrl_adapter_v3 as cache
from src.environments.alfworld_kecrl_adapter_v1 import InteractionLedger


def test_cached_native_parity_and_reset():
    if not all(find_spec(package) for package in ("alfworld", "fast_downward")):
        pytest.skip("native ALFWorld installation required")
    split = SceneSplit(dict(development=[307], qualification=[309], knowledge_acquisition=[1], final_test=[10]),
                       {"pick_and_place_simple"})
    traces = []
    for method in ("off", "disk", "disk"):
        cache._MEMORY.clear()
        factory = cache.episode_factory(split, cache.INSTALL / "data/json_2.1.1", InteractionLedger(20),
                                        roles={"development"}, limit=10, cache=method)
        adapter = factory(SMOKE_GAME, "development", "training")
        try:
            trace = [adapter.reset("paired"), *(adapter.step(action) for action, _ in REPLAY)]
            assert trace[-1].reward == 1 and trace[0] == adapter.reset("paired")
            traces.append(trace)
        finally:
            adapter.close()
    assert traces[0] == traces[1] == traces[2]


def test_development_factory_rejects_final_before_payload_lookup():
    protocol = json.loads(Path("configs/alfworld_kecrl_v1_formal_freeze.json").read_bytes())["protocol"]
    with pytest.raises(PermissionError, match="sealed"):
        list(eligible_games(protocol, "final_test"))
    with pytest.raises(PermissionError, match="no final"):
        cache.episode_factory(None, cache.INSTALL / "data/json_2.1.1", InteractionLedger(5),
                              roles={"final_test"}, limit=5)


def test_checkpoint_resume_and_crash_fail_closed(tmp_path):
    checkpoint = SlotCheckpoint(tmp_path, {"seed": 2})
    assert checkpoint.restore() is None
    checkpoint.start(0, {"training": 20})
    with pytest.raises(PermissionError, match="unreconciled"):
        checkpoint.restore()
    with pytest.raises(FileExistsError):
        checkpoint.start(0, {"training": 20})
    checkpoint.seal({"slots": 1, "spent": 10})
    assert SlotCheckpoint(tmp_path, {"seed": 2}).restore() == {"slots": 1, "spent": 10}
    with pytest.raises(PermissionError, match="binding"):
        SlotCheckpoint(tmp_path, {"seed": 3}).restore()
    checkpoint.path.write_text(checkpoint.path.read_text().replace('"spent":10', '"spent":11'))
    with pytest.raises(PermissionError, match="integrity"):
        checkpoint.restore()


def test_worker_merge_rebinds_native_episode_indices():
    from experiments.alfworld_kecrl_v3_engine import merge

    ledger = InteractionLedger(3)
    ledger.events.append({"event": "position", "position": 0})
    worker = {"ledger": {"total": 1}, "events": [
        {"event": "reset", "role": "development", "kind": "training", "game": SMOKE_GAME, "key": "task"},
        {"event": "step", "episode": 0, "reward": 0, "terminated": False, "truncated": False},
    ]}
    merge(ledger, worker)
    merge(ledger, worker)
    assert [event["episode"] for event in ledger.events if event["event"] == "step"] == [1, 3]
    assert ledger.total == 2 and ledger.snapshot()["resets"]["development"] == 2


def test_cached_solver_lease_rejects_two_live_states():
    if not all(find_spec(package) for package in ("alfworld", "fast_downward")):
        pytest.skip("native ALFWorld installation required")
    split = SceneSplit(dict(development=[307], qualification=[309], knowledge_acquisition=[1], final_test=[10]),
                       {"pick_and_place_simple"})
    factory = cache.episode_factory(split, cache.INSTALL / "data/json_2.1.1", InteractionLedger(10),
                                    roles={"development"}, limit=6)
    first = factory(SMOKE_GAME, "development", "training")
    try:
        with pytest.raises(RuntimeError, match="one live"):
            factory(SMOKE_GAME, "development", "training")
    finally:
        first.close()
    second = factory(SMOKE_GAME, "development", "training")
    second.close()


def test_production_audit_rejects_final_reset_without_resolving_a_path():
    from experiments.alfworld_kecrl_v3_audit import audit

    protocol = json.loads(Path("configs/alfworld_kecrl_v1_formal_freeze.json").read_bytes())["protocol"]
    run = dict(order="default", events=[dict(event="position", position=0, task="P0"),
                                       dict(event="reset", role="final_test", kind="reuse", game="never-opened")])
    with pytest.raises(PermissionError, match="sealed"):
        audit(run, protocol)
