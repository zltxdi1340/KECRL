import pytest

pytest.importorskip("mars")


def test_snapshot_serialization(tmp_path):
    import json
    from experiments.mars_capacity_v15b import (
        schedule,
        snapshots,
        execute_panel,
        init_lab,
    )

    root = 124
    lab = init_lab(tmp_path / "workshop")
    p, _ = schedule(root)
    waves = snapshots(lab, "library", root, p)
    data = json.loads(json.dumps(waves, sort_keys=True))
    assert any(d["probes"] for w in data for d in w["decisions"])
    panel = execute_panel(lab, root, "library", data)
    for tasks, w in zip(panel, waves, strict=True):
        assert len(tasks) == 12
        for task in tasks:
            if task["target"]:
                assert task["target"] in w["modules"] and len(task["runs"]) == 9
                assert all(z["hit"] for z in task["runs"])
            else:
                assert not task["runs"]
