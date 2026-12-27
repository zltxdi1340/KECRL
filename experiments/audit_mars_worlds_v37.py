"""Audit the unchanged v37 trajectories. Make verified, structurally absent counts explicit."""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
from time import monotonic
from experiments import mars_worlds_v37 as m
from experiments import mars_worlds_panel_v37 as p

GATE = "0792c8f649a47413cee285cb032842d0b384f5e3d8a31de82081c70b281abe92"
ROOT = m.OUT / "open"


def verify_empty(metrics, lives, budget):
    if "tech_try" in metrics and "invalid" in metrics:
        return
    assert "tech_try" not in metrics and "invalid" not in metrics
    counts = [len(rec["events"]) for life in lives for rec in life["records"]]
    assert sum(counts) == budget and min(counts) > 0
    assert all(
        rec["d"]["kind"] != "tech_try" for life in lives for rec in life["records"]
    )
    metrics.update(tech_try=0, invalid=0)


def audit(task):
    stage, group = task
    result = m.audit(task)
    for row in group[1:]:
        metrics = result["scores"][row["arm"]]["metrics"]
        if not {"tech_try", "invalid"} <= metrics.keys():
            verify_empty(metrics, m.read(stage, row)["lives"], m.STAGES[stage][2])
    return result


def verify(task):
    families = m.bind(m.families, audit=audit)
    calls = m.bind(m.audit_calls, audit_families=families)
    return m.bind(m.verify, audit_calls=calls)(task)


def run(mode):
    if not __debug__ or mode not in ("finish", "check", "replay"):
        raise ValueError(mode)
    start = monotonic()
    v = m.v
    assert v.digest(ROOT / "gate.json") == GATE
    gate = v.load(ROOT / "gate.json")
    assert gate["design"] == v.digest(ROOT / "design.json")
    cfg = m.design("open")
    assert cfg == v.load(ROOT / "design.json")
    assert gate["maps"] == m.maps_for("open", gate["rows"])
    files = [
        Path(__file__),
        Path("tests/test_audit_mars_worlds_v37.py"),
        Path("docs") / m.ID / "audit-v2.md",
        Path("scripts/audit_mars_worlds_v37.sh"),
    ]
    binding = dict(gate=GATE, files={str(q): v.digest(q) for q in files})
    path = ROOT / "audit-design-v2.json"
    if mode == "finish":
        v.publish(path, binding)
    assert binding == v.load(path)
    if mode == "replay":
        m.run("preflight", "replay")
        p.run("preflight", "replay")
        m.bind(m.run, verify=verify)("open", "replay")
    else:
        k = 1 + len(m.ARMS)
        groups = [
            ("open", gate["rows"][i : i + k]) for i in range(0, len(gate["rows"]), k)
        ]
        with ProcessPoolExecutor(cfg["workers"]) as pool:
            rows = list(pool.map(verify, groups))
        assert len(rows) == cfg["n"]
        report = dict(gate=GATE, rows=rows, effects=m.differences(rows))
        assert v.digest(ROOT / "gate.json") == GATE and cfg == m.design("open")
        if mode == "finish":
            v.publish(ROOT / "audit.json", report)
        assert report == v.load(ROOT / "audit.json")
        empty = [
            (r["i"], a)
            for r in rows
            for a in m.ARMS
            if not r["scores"][a]["metrics"]["tech_try"]
        ]
        print("verified zeros", empty, flush=True)
    print(
        "audited",
        mode,
        v.digest(ROOT / "audit.json"),
        "elapsed_s",
        monotonic() - start,
        flush=True,
    )
    p.run("open", "run" if mode == "finish" else mode)
    assert binding == v.load(path) and all(
        v.digest(Path(k)) == h for k, h in binding["files"].items()
    )
    receipt = dict(
        binding=v.digest(path),
        audit=v.digest(ROOT / "audit.json"),
        panel=v.digest(ROOT / "panel.json"),
    )
    if mode == "finish":
        v.publish(ROOT / "receipt-v2.json", receipt)
    assert receipt == v.load(ROOT / "receipt-v2.json")
    print(
        "verified",
        mode,
        v.digest(ROOT / "receipt-v2.json"),
        "elapsed_s",
        monotonic() - start,
    )


if __name__ == "__main__":
    run(*sys.argv[1:])
