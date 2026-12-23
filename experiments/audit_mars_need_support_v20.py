"""Post hoc support audit only. Never return damage provenance to a learner."""

from collections import Counter, defaultdict
from pathlib import Path
import json, sys
from experiments.mars_life_v19 import ARMS, ROOTS, LIMIT, seeds


def missing(observation, actual):
    inv = observation["inventory"]
    return tuple(
        k
        for k in ("food", "drink", "energy")
        if inv[k] == 0 and not (k == "energy" and actual == "sleep")
    )


def inspect_life(data, damage):
    losses = defaultdict(list)
    for event in damage["losses"]:
        if not 1 <= event["step"] <= data["steps"]:
            raise ValueError("loss outside life")
        losses[event["step"]].append(event)
    obs = data["initial"]
    counts = Counter()
    previous = ()
    consecutive = 0
    t = 0
    for row in data["records"]:
        assert t == row["t"] and row["events"]
        for j, e in enumerate(row["events"]):
            assert not obs["dead"]
            t += 1
            after = e["after"]
            gap = missing(after, e["action"])
            consecutive = consecutive + 1 if gap and gap == previous else int(bool(gap))
            previous = gap
            label = "only_" + gap[0] if len(gap) == 1 else ("mixed" if gap else "none")
            counts["steps_" + label] += 1
            for loss in losses[t]:
                actor = loss["actor"]
                if loss["operation"] == "_degen_or_regen_health":
                    assert actor == "Player"
                    counts["decay"] += 1
                    counts["decay_" + label] += 1
                    if consecutive >= 31:
                        counts["sustained_" + label] += 1
                    if (
                        after["inventory"]["health"] < obs["inventory"]["health"]
                        and len(losses[t]) == 1
                    ):
                        counts["visible_" + label] += 1
                if actor in ("Zombie", "Arrow"):
                    counts["hits"] += 1
                    if actor.lower() in obs["objects"].values():
                        counts["near_before"] += 1
                        if j == 0:
                            counts["decision_before"] += 1
            if e["action"] == "do":
                target = obs["objects"].get(obs["facing"], obs["near"][obs["facing"]])
                if target in ("ripe-plant", "cow", "water"):
                    counts["touch_" + target] += 1
                    for channel in ("food", "drink"):
                        if after["inventory"][channel] > obs["inventory"][channel]:
                            counts["gain_" + target] += 1
            obs = after
    assert t == data["steps"] <= LIMIT and (obs["dead"] or t == LIMIT)
    assert damage["inventory"] == obs["inventory"]
    return dict(counts)


def main(root, out):
    if not __debug__:
        raise RuntimeError("audit requires assertions")
    rows = {a: [] for a in ARMS}
    maps = set()
    for i in range(ROOTS):
        group = set()
        for a in ARMS:
            path = Path(str(i)) / a
            d = json.loads((root / "run" / path / "life.json").read_text())
            loss = json.loads((root / "damage" / path / "damage.json").read_text())
            assert (d["version"], d["index"], d["arm"], d["limit"]) == (
                "v19",
                i,
                a,
                LIMIT,
            )
            assert (d["world_seed"], d["agent_seed"]) == seeds(i)
            group.add(d["map_sha"])
            rows[a].append(inspect_life(d, loss))
        assert len(group) == 1
        maps.update(group)
    assert len(maps) == ROOTS
    total = Counter()
    lives = Counter()
    roots = Counter()
    for i in range(ROOTS):
        seen = set()
        for a in ARMS:
            c = rows[a][i]
            total.update(c)
            lives.update(c.keys())
            seen.update(c)
        roots.update(seen)
    for key in sorted(total):
        print(key, total[key], lives[key], roots[key])
    with out.open("x") as f:
        json.dump(dict(rows=rows, total=total, lives=lives, roots=roots), f, indent=2)


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
