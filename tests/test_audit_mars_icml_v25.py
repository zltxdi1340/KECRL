import itertools
import json
import numpy as np
import pytest
from experiments.audit_mars_icml_v25 import menu_check
from experiments.mars_icml_v25 import binding, job, traces
from experiments.stats_mars_icml_v25 import holm, flip, contrast, tail, DRAWS


def test_signs_and_ties():
    for xs in ([1, -2, 3, 0], [1] * 9, [0, 0], [-1, 2, -1, 2, 3, 1]):
        brute = sum(
            sum(a * b for a, b in zip(xs, s)) >= sum(xs)
            for s in itertools.product((-1, 1), repeat=len(xs))
        )
        assert flip(np.array(xs)) == brute / 2 ** len(xs)
    assert flip(np.ones(80)) == 1 / (1 + DRAWS)
    assert flip(np.zeros(80)) == 1
    assert contrast([0.25] * 80, True)["lo"] == 0.25
    assert holm({"a": 0.018, "b": 0.010, "c": 0.019}) == {
        "a": 0.036,
        "b": 0.03,
        "c": 0.036,
    }


def test_invalid_inputs():
    with pytest.raises(ValueError):
        tail(np.ones(3), np.array([[1, 2, 3]]))
    with pytest.raises(ValueError):
        contrast([0, float("nan")])
    with pytest.raises(ValueError):
        holm({"bad": -1})


def test_release(tmp_path, monkeypatch):
    monkeypatch.setenv("PYTHONHASHSEED", "0")
    with pytest.raises(FileNotFoundError):
        binding(tmp_path, "batch")
    (tmp_path / "development.json").write_text("{}")
    with pytest.raises(FileNotFoundError):
        job(tmp_path, "smoke", 0, "panel", "run")
    base = tmp_path / "smoke" / "0-joint"
    base.mkdir(parents=True)
    data = dict(
        directory="run-a",
        rows=[["0/trace.json.gz", "x", 1]],
        identity=["smoke", 0, "joint", "run"],
        binding="wrong",
    )
    (base / "run.json").write_text(json.dumps(data))
    (base / "repeat.json").write_text(json.dumps(dict(data, directory="repeat-b")))
    with pytest.raises(AssertionError):
        list(traces(tmp_path, "smoke", 0, "joint"))


def test_invalid_candidate():
    row = dict(
        d=dict(kind="probe", actions=["do"], direction="right", score=0.1),
        events=[{}],
        menu=dict(hard=[["probe", "right", None, 0.1]], keep=[0]),
    )
    menu_check(row, 1)
    with pytest.raises(AssertionError):
        menu_check(row, 0)
    row["menu"]["keep"] = []
    with pytest.raises(AssertionError):
        menu_check(row, 1)


def test_large_release_path(tmp_path, monkeypatch):
    """Synthetic identity and decision regression for the >16-root path."""
    from hashlib import sha256
    from experiments.mars_icml_v25 import ARMS, GROUPS
    from experiments.score_mars_icml_v25 import summary
    from experiments.release_mars_icml_v25 import finish, environment

    monkeypatch.setenv("PYTHONHASHSEED", "0")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")

    def put(p, d):
        p.parent.mkdir(exist_ok=True, parents=True)
        p.write_text(json.dumps(d))

    spec = dict(
        arms=list(ARMS),
        groups=GROUPS,
        version="mars-icml-v25",
        rate=15,
        runtime=environment(),
    )
    put(tmp_path / "freeze.json", spec)
    put(tmp_path / "cal" / "gate.json", dict(rate=15))
    for st in GROUPS:
        put(tmp_path / st / "online.json", dict(maps=[]))
    put(tmp_path / "smoke" / "panels.json", dict(maps=[]))
    bound = sha256((tmp_path / "freeze.json").read_bytes()).hexdigest()
    blank = {
        k: 0
        for k in (
            "auc",
            "exact_auc",
            "autonomous_auc",
            "covered",
            "correct_supported",
            "alive",
            "deaths",
            "stocked",
            "visited",
            "prefix",
            "alive100",
            "reused",
            "registrations",
            "eligible",
            "calls",
            "multi_project",
            "cold",
            "backward",
            "forget",
        )
    }
    blank.update(
        costs=dict(walk=4200),
        curve=[0.25] * 5,
        retention=None,
        call_rate=None,
        receipts=dict(strict=0, site_hits=0, operation_hits=0),
    )
    base = tmp_path / "batch"
    for i in range(80):
        rows = {a: dict(blank, auc=0.1 if a == "joint" else 0.11) for a in ARMS}
        put(
            base / f"scores-{i}.json",
            dict(
                root=i, rows=rows, maps=list(range(i * 80, i * 80 + 80)), binding=bound
            ),
        )
        for arm in (*ARMS, "panel"):
            for m in ("run", "repeat"):
                put(
                    base / f"{i}-{arm}" / (m + ".json"),
                    dict(
                        binding=bound,
                        rows=[["file", "test", 80 if arm == "panel" else 4200]],
                        start=1,
                        end=2,
                        cpu=1,
                    ),
                )
    summary(tmp_path, "batch")
    finish(tmp_path)
    assert json.loads((base / "summary.json").read_text())["gate"]["passed"]
    assert json.loads((base / "receipt.json").read_text())["with_replay"] == 20844800
