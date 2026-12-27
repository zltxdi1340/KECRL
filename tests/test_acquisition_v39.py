from copy import deepcopy
import pytest
from experiments import controlled_acquisition_v39 as x, check_acquisition_v39 as audit


def test_schedule_balanced_and_separated():
    groups = {}
    for i in range(48):
        s = x.plan("open", i)
        assert len(set(s["source"] + [s["goal"]])) == 4
        groups.setdefault((s["world"], s["goal"]), set()).add(s["seed"])
        assert x.plan("pilot", 3)["seed"] + 50000 < s["seed"]
    assert len(groups) == 12 and all(len(g) == 4 for g in groups.values())


@pytest.mark.parametrize("world", x.env.WORLDS)
def test_no_contact_is_not_negative_evidence(world):
    sim = x.env.Workbench(world, 1490000011)
    try:
        events = [
            sim.run(1490000020 + 4 * t + i, "coal", t, i, (i + 1) % 4)
            for t in range(4)
            for i in range(4)
        ]
        bank = x.knowledge.summarize("coal", world, events)
        assert not bank["records"] and bank["counts"] == [[0, 0]] * 4
        assert not bank["confirmed"]
        with pytest.raises(AssertionError):
            x.knowledge.summarize("coal", world, events[:-1] + events[:1])
    finally:
        sim.close()


def test_independent_evidence_and_module_gate():
    s = x.skill
    sim = x.env.Workbench("default", 1490000200)
    try:
        events = [
            sim.run(1490000220 + t * 4 + d, "diamond", t, d, d)
            for t in range(4)
            for d in range(4)
        ]
        k = x.knowledge.summarize("diamond", "default", events)
        assert k["confirmed"] == [3] and k["counts"] == [[4, 0], [4, 0], [4, 0], [4, 4]]
        order = [2, 3, 0, 1]
        assert x.knowledge.preference(order, k, "mask") is None
        assert x.knowledge.preference(order, k, "confirmed") == 3
        net = s.initialize(17)
        old = s.digest(net)
        res = x.assess(sim, x.plan("open", 8), net, k, "confirmed", "hand", True)
        assert res["qualified"] and res["cost"] == 8 and res["terminal"] == 1
        assert s.digest(net) == old
        with pytest.raises(AssertionError):
            audit.validate_bank({**k, "confirmed": [0]}, events, 1490000220, "diamond")
    finally:
        sim.close()


def test_candidates_isolated_and_query_affects_updates():
    s = x.skill
    b = s.PolicyEpisodeBatch(
        s.EYE, x.torch.tensor(range(4)), (1.0, 1.0, 1.0, 1.0), s.ACTIONS
    )
    nope = s.PolicyEpisodeBatch(
        s.EYE, x.torch.tensor(range(4)), (0.0, 0.0, 0.0, 0.0), s.ACTIONS
    )
    for method in ("fo", "fixed", "pool"):
        a = s.Candidate(123, method)
        saved = deepcopy(a.net)
        old = s.digest(saved)
        a.update("coal", nope, nope)
        assert s.digest(a.net) == old
        a.update("coal", b, b)
        assert (s.digest(a.net) == old) == (method == "fixed")
        assert s.digest(saved) == old


def test_deterministic_reconstruction_and_corruption():
    # Synthetic test ledger in the configured project scratch directory.
    import tempfile
    from pathlib import Path

    with tempfile.TemporaryDirectory(dir="tmp") as temp:
        root = Path(temp)
        spec = x.plan("pilot", 0)
        sim = x.env.Workbench(spec["world"], spec["seed"] + 49000)
        try:
            result = x.experiment(sim, spec)
            path = root / "00.json.gz"
            path.write_bytes(
                x.gzip.compress(x.encode(dict(result=result, events=sim.rows)))
            )
            row = dict(i=0, sha=x.hash_file(path), result=result)
            data = audit.readout(root, row, spec)
            assert set(data) == set(audit.NAMES)
            assert data["handK"]["cost"] == 8
            corrupted = deepcopy(row)
            corrupted["result"]["eval"]["fixedK"]["cost"] += 1
            with pytest.raises(AssertionError):
                audit.readout(root, corrupted, spec)
            path.write_bytes(path.read_bytes() + b"x")
            with pytest.raises(AssertionError):
                audit.readout(root, row, spec)
        finally:
            sim.close()
