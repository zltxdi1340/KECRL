"""Reconstruct tool evidence, qualification and paired contrasts from paid events."""

import gzip
import json
from hashlib import sha256
import numpy as np
from experiments import controlled_acquisition_v39 as x

NAMES = (
    "fixed0",
    "fixedK",
    "fo0",
    "foK",
    "poolK",
    "mask",
    "one",
    "swap",
    "donate",
    "shared0",
    "sharedK",
    "hand0",
    "handK",
    "fo0_common",
    "pool_common",
    "v1_common",
    "v2_common",
    "v3_common",
)


def validate_bank(bank, rows, base, goal):
    counts = [[0, 0] for _ in range(4)]
    for k, r in enumerate(rows):
        assert (
            r["seed"] == base + k
            and r["tool"] == k // 4
            and r["ray"] == k % 4
            and r["goal"] == goal
        )
        if r["move"] == r["ray"]:
            counts[k // 4][0] += 1
            counts[k // 4][1] += r["after"][goal] - r["before"][goal]
    assert counts == bank["counts"] and len(bank["records"]) == sum(
        n for n, h in counts
    )
    assert bank["confirmed"] == [
        t for t, (n, h) in enumerate(counts) if n == h and n >= 2
    ]
    assert bank["positive"] == [t for t, (n, h) in enumerate(counts) if h > 0]


def readout(root, row, expected):
    i = row["i"]
    path = root / f"{i:02}.json.gz"
    assert x.hash_file(path) == row["sha"]
    raw = json.loads(gzip.decompress(path.read_bytes()))
    data = raw["result"]
    assert data == row["result"] and data["plan"] == expected
    events = raw["events"]
    assert len(events) == 2560 and data["physical_steps"] == 5120
    for e in events:
        assert e["move"] in range(4) and e["ray"] in range(4) and e["tool"] in range(4)
        goal = e["goal"]
        assert e["face"] == (goal if e["move"] == e["ray"] else "grass")
        assert e["before"][goal] == 0 and e["after"][goal] in (0, 1)
        assert e["face"] == goal or e["after"][goal] == 0
        for t, name in enumerate(x.env.TOOLS[1:], 1):
            assert e["before"][name] == e["after"][name] == int(e["tool"] == t)

    def take(n, ledger=None):
        group = events[:n]
        del events[:n]
        assert len(group) == n and len(set(r["seed"] for r in group)) == n
        if ledger is not None:
            assert x.digest(group) == ledger["digest"] and ledger["steps"] == 2 * n
        return group

    assert set(data["train"]) == set(x.SOURCE)
    for a in x.SOURCE:
        chain = data["train"][a]
        assert len(chain) == 3
        for j, record in enumerate(chain):
            base = expected["seed"] + j * 1000
            item = expected["source"][j]
            segment = take(96, record)
            if j:
                assert chain[j - 1]["post"] == record["prior"]
            validate_bank(record["bank"], segment[:16], base, item)
            assert [r["seed"] for r in segment[16:]] == list(
                range(base + 100, base + 180)
            )
            assert all(r["goal"] == item and item != expected["goal"] for r in segment)
            for k, (tool, s, q) in enumerate(record["batches"]):
                pair = segment[16 + 8 * k : 24 + 8 * k]
                assert all(e["tool"] == tool for e in pair)
                assert [
                    sum(e["after"][item] for e in b) for b in (pair[:4], pair[4:])
                ] == [s, q]
    base = expected["seed"] + 6000
    goal = expected["goal"]
    assert goal in ("coal", "iron", "diamond")
    for name in ("base", "fo0", "poolK", "v1", "v2", "v3", "direct"):
        probe = take(16)
        validate_bank(data["banks"][name], probe, base, goal)
        if name == "direct":
            assert all(r["move"] == r["ray"] for r in probe)
    netrefs = {k: data["train"][k][-1]["post"] for k in ("fo0", "poolK")}
    netrefs["base"] = data["train"]["fixed0"][0]["prior"]
    netrefs.update({f"v{k+1}": d["post"] for k, d in enumerate(data["train"]["foK"])})
    assert set(data["eval"]) == set(NAMES)
    metrics = {}
    for label in NAMES:
        arm = data["eval"][label]
        assert arm["template"] == netrefs[arm["net"]]
        observations = take(56, arm)
        assert all(r["goal"] == goal for r in observations)
        order = arm["order"]
        assert sorted(order) == list(range(4))
        bank = data["banks"][arm["source"]]
        pref = next((t for t in order if t in bank.get(arm["mode"], [])), None)
        supports = []
        hits = []
        passed = []
        for j, s in enumerate(arm["checks"]):
            offset = 4 * j
            t = order[j % 4] if pref is None else pref
            assert s["tool"] == t
            for z, role in enumerate((200, 300, 100) if j < 4 else (200, 300)):
                b = observations[j * 12 + 4 * z : j * 12 + 4 * z + 4]
                assert [r["seed"] for r in b] == list(
                    range(base + role + offset, base + role + offset + 4)
                )
                assert [r["ray"] for r in b] == list(range(4)) and all(
                    r["tool"] == t for r in b
                )
                ys = [r["after"][goal] for r in b]
                if z == 0:
                    assert (s["module"] is not None) == (sum(ys) == 4) and sum(ys) == s[
                        "hits"
                    ]
                    if sum(ys) == 4:
                        passed.append(j)
                elif z == 1:
                    assert s["test"] == sum(ys)
                    hits.append(sum(ys) / 4)
                else:
                    assert arm["support"][j] == ys
                    supports += ys
                    if any(ys):
                        pref = t
        assert len(hits) == 5 and len(supports) == 16
        cost = 8 + 16 * min(passed or [4])
        assert arm["cost"] == cost and arm["qualified"] == bool(passed)
        assert arm["terminal"] == hits[-1] and arm["auc"] == sum(hits) / 5
        metrics[label] = dict(
            cost=cost,
            passed=int(bool(passed)),
            initial=hits[0],
            terminal=hits[-1],
            gain=hits[-1] - hits[0],
            auc=sum(hits) / 5,
            support=sum(supports),
            curve=hits,
            known=len(bank["confirmed"]),
        )
    assert not events
    return metrics


def effects(m):
    c = lambda a: m[a]["cost"]
    return {
        "knowledge_same_template": c("mask") - c("foK"),
        "knowledge_from_direct": c("shared0") - c("sharedK"),
        "replicated_vs_one": c("one") - c("foK"),
        "spt_given_common": c("sharedK") - c("v3_common"),
        "spt_1": c("sharedK") - c("v1_common"),
        "spt_2": c("v1_common") - c("v2_common"),
        "spt_3": c("v2_common") - c("v3_common"),
        "fo_vs_pool": c("pool_common") - c("v3_common"),
        "source_knowledge_to_spt": c("fo0_common") - c("v3_common"),
        "spt_to_knowledge": m["foK"]["known"] - m["fixedK"]["known"],
        "via_donor": c("swap") - c("foK"),
        "donor_to_fixed": c("fixedK") - c("donate"),
        "joint_vs_fixed": c("fixed0") - c("foK"),
        "interaction": c("fixedK") + c("fo0") - c("fixed0") - c("foK"),
        "joint_vs_pooled": c("poolK") - c("foK"),
        "joint_vs_manual": c("hand0") - c("foK"),
        "initial_gain": m["v3_common"]["initial"] - m["sharedK"]["initial"],
        "adaptation_gain": m["v3_common"]["gain"] - m["sharedK"]["gain"],
        "terminal_gain": m["v3_common"]["terminal"] - m["sharedK"]["terminal"],
    }


def summary(rows):
    columns = [effects(r) for r in rows]
    assert len(rows) in (4, 48)
    n = len(rows)
    rng = np.random.default_rng(390312)
    groups = np.arange(n).reshape((-1, 12)).T if n == 48 else np.arange(n)[:, None]
    indices = groups[
        np.arange(len(groups))[None, :, None],
        rng.integers(0, groups.shape[1], size=(20000, *groups.shape)),
    ].reshape(20000, n)
    intervals = {}
    for k in columns[0]:
        v = np.array([z[k] for z in columns], dtype=float)
        lo, hi = np.quantile(v[indices].mean(1), [0.025, 0.975])
        intervals[k] = dict(
            mean=float(v.mean()),
            lo=float(lo),
            hi=float(hi),
            wins=int((v > 0).sum()),
            ties=int((v == 0).sum()),
            losses=int((v < 0).sum()),
        )
    means = {
        a: {k: np.mean([r[a][k] for r in rows], axis=0).tolist() for k in rows[0][a]}
        for a in NAMES
    }
    return dict(means=means, effects=intervals)


def audit(root, report):
    assert __debug__
    assert report["design"] == x.hash_file(root / "design.json")
    cfg = json.loads((root / "design.json").read_text())
    assert len(report["rows"]) == cfg["n"]
    data = [
        readout(root, r, p) for r, p in zip(report["rows"], cfg["plans"], strict=True)
    ]
    return dict(report=x.hash_file(root / "report.json"), rows=data, **summary(data))
