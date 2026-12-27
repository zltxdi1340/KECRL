"""Verify the two trajectories used as an illustration and export a short trace."""

import gzip
from hashlib import sha256
import json
from pathlib import Path


HEAD = [
    "branch",
    "life",
    "step",
    "action",
    "source",
    "facing",
    "wood",
    "pick",
    "stone",
    "wood_after",
    "pick_after",
    "stone_after",
    "score",
    "probe_score",
    "eligible",
]
ITEMS = ("wood", "wood_pickaxe", "stone")
DELTA = {"up": (0, -1), "right": (1, 0), "down": (0, 1), "left": (-1, 0)}


def trace(raw):
    for life in raw["lives"]:
        o = life["initial"]
        step = life["offset"]
        placed = set()
        assert not any(o["inventory"][k] for k in ITEMS)
        for r in life["records"]:
            for event in r["events"]:
                b = event["after"]
                action = event["request"]
                step += 1
                d = o["facing"]
                z = o["near"][d]
                pos = tuple(i + j for i, j in zip(o["pos"], DELTA[d]))
                if action == "place_stone" and z != "stone" and b["near"][d] == "stone":
                    placed.add(pos)
                probe = [
                    a[-1]
                    for a in r["menu"].get("hard", [])
                    if a[0] == "probe" and a[1] == d
                ]
                valid = (
                    action == "do"
                    and z == "stone"
                    and pos not in placed
                    and not o["sleeping"]
                    and not o["dead"]
                    and not b["dead"]
                    and o["pos"] == b["pos"]
                    and d == b["facing"]
                    and not o["inventory"]["iron_pickaxe"]
                    and not o["inventory"]["stone_pickaxe"]
                    and o["inventory"]["stone"] < 9
                )
                entry = [
                    life["j"],
                    step,
                    action,
                    r["d"]["kind"],
                    z,
                    *[s["inventory"][k] for s in (o, b) for k in ITEMS],
                    r["d"].get("score", ""),
                    probe[0] if len(probe) == 1 else "",
                    int(valid),
                ]
                yield (o, action, b), entry
                o = b
        assert step == life["offset"] + life["steps"]


def extract(folder, gate, audit):
    fields = []
    before = []
    for arm in ("prefix", "full", "other"):
        (record,) = (r for r in gate["rows"] if r["arm"] == arm and r["i"] == 3)
        payload = (folder / f"3-{arm}.gz").read_bytes()
        assert sha256(payload).hexdigest() == record["sha"]
        raw = json.loads(gzip.decompress(payload))
        assert record["maps"] == [l["map_sha"] for l in raw["lives"]]
        events = list(trace(raw))
        assert len(events) == (1260 if arm == "prefix" else 3360)
        if arm != "prefix":
            before.append([e for e, _ in events[:46]])
            hit_lives = {
                row[0]
                for e, row in events
                if row[-1] and row[6] == 1 and row[10] > row[7]
            }
            assert hit_lives == ({"full": {0, 1}, "other": {0}}[arm])
            assert ("stone" in audit["rows"][3]["scores"][arm]["new"]) == (
                arm == "full"
            )
        for _, row in events:
            if arm == "prefix":
                if row[1] in (23, 449):
                    fields.append([arm, *row])
            elif (
                row[1] <= 1330
                or (row[-1] and row[10] > row[7])
                or row[1] in (1651, 1660, 1661, 1663, 1664)
            ):
                fields.append([arm, *row])
    first, second = before
    assert first[:-1] == second[:-1] and first[-1][0] == second[-1][0]
    assert (first[-1][1], second[-1][1]) == ("do", "place_furnace")
    return HEAD, fields


def first_actions(folder, gate):
    """First primitive disagreement. The same primitive can have distinct sources."""
    header = [
        "stream",
        "step",
        "facing",
        "full",
        "other",
        "full_source",
        "other_source",
        "full_score",
        "other_score",
        "other_probe",
    ]
    rows = []
    for i in range(32):
        streams = []
        for arm in ("full", "other"):
            (record,) = (r for r in gate["rows"] if r["arm"] == arm and r["i"] == i)
            payload = (folder / f"{i}-{arm}.gz").read_bytes()
            assert sha256(payload).hexdigest() == record["sha"]
            raw = json.loads(gzip.decompress(payload))
            assert record["maps"] == [l["map_sha"] for l in raw["lives"]]
            streams.append(raw)
        for (a, l), (b, r) in zip(*(trace(x) for x in streams), strict=True):
            assert a[0] == b[0] and l[:2] == r[:2]
            if a[1] != b[1]:
                rows.append(
                    [i, l[1], l[4], l[2], r[2], l[3], r[3], l[11], r[11], r[12]]
                )
                break
            assert a[2] == b[2]
        else:
            rows.append([i, 0] + [""] * 8)
    return header, rows


if __name__ == "__main__":
    from export import bound, BATCHES, RESULTS

    name, sha = BATCHES["wood"]
    base = RESULTS / name / "open"
    audit = bound(base / "audit.json", sha)
    gate = bound(base / "gate.json", audit["gate"])
    for row in first_actions(base, gate)[1]:
        print(*row)
    for row in extract(base, gate, audit)[1]:
        if row[2] in (23, 449, 1299, 1304, 1306, 1309, 1324, 1325, 1738) or (
            row[-1] and row[11] > row[8]
        ):
            print(*row)
