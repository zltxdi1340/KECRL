"""Synthetic counterexamples to overcounting decisions as discovery."""

from copy import deepcopy
import gzip
from hashlib import sha256
import json
import pytest

from experiments.mars_value_v24 import cycles
from experiments.audit_mars_value_v24 import follow, read, recompute


def sequence():
    def frame(x, z):
        return {"pos": [x, 0], "near": {"right": z}}

    def decision(score, use, after, q=False):
        value = dict(
            pair="skill/bank",
            direction="right",
            score=score,
            ceiling=0.16,
            legacy=0.085,
            need=score / 0.16,
            hidden=1,
            frontier=0.1,
            question="ore" if q else None,
            location=[3, 0] if q else None,
        )
        d = dict(
            kind="reuse" if use else "walk",
            family="skill",
            tile="bank",
            direction="right",
            outside=0.07,
            values=[value],
        )
        return dict(d=d, events=[{"after": after}], result={"success": use})

    return [
        dict(
            j=1,
            offset=0,
            initial=frame(0, "bank"),
            records=[
                decision(0.09, True, frame(1, "bank")),
                decision(0.03, False, frame(2, "ore")),
                decision(0.12, True, frame(2, "ore"), True),
                decision(0.04, False, frame(3, "grass")),
            ],
            evidence=[[4, "move", "ore", "reach", 1, "walk", [1, 3, 0]]],
        )
    ]


def test_pause_resume_and_actual_receipt_are_separate():
    seq = sequence()
    assert cycles(seq)["counts"]["new_question"] == 1
    assert follow(seq)[0]["receipt"][0] == 4
    seq[0]["evidence"][0][-1][-1] = 1
    assert follow(seq)[0]["receipt"] is None
    seq[0]["records"][2]["d"]["values"][0]["frontier"] = 0.9
    assert cycles(seq)["counts"]["resume"] == 1
    assert not cycles(seq)["counts"].get("new_question")
    assert follow(seq) == []


def test_tie_no_pause_and_duplicate_location_not_new():
    seq = sequence()
    alt = deepcopy(seq)
    alt[0]["records"][1]["d"]["values"][0]["score"] = 0.07
    assert not cycles(alt)["counts"].get("resume")
    seq[0]["initial"] = {"pos": [2, 0], "near": {"right": "ore"}}
    assert cycles(seq)["counts"]["resume"] == 1
    assert not cycles(seq)["counts"].get("new_question")
    assert follow(seq) == []


def test_equal_replication_and_inclusive_boundary():
    held = [dict(kind="move", tile="ore", field="reach", y=y) for y in (1, 0)]
    assert recompute(sequence(), held, 4) == pytest.approx((7 * 0.25 + 5 / 18) / 8)


def test_corruption_fails_closed(tmp_path):
    path = tmp_path / "batch" / "0-joint"
    path.mkdir(parents=True)
    r = dict(directory=".", rows=[["trace.gz", sha256(b"good").hexdigest(), 1]])
    for m in ("run", "repeat"):
        (path / (m + ".json")).write_text(json.dumps(r))
    (path / "trace.gz").write_bytes(gzip.compress(b"bad"))
    with pytest.raises(AssertionError):
        list(read(path.parent, 0, "joint"))
