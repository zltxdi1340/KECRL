"""Post hoc controls; no retraining. Invoke with the dev1 folder and a fresh path."""

import json
from collections import Counter
from pathlib import Path
import sys


def paired_sand(out):
    from experiments.mars_preflight_v1 import SOURCE, build, install, step

    records = []
    for j, name in enumerate(
        sorted(p.name for p in SOURCE.iterdir() if (p / "world.yaml").is_file())
    ):
        env = build(name, out, 210000)
        for i in range(4):
            seed = 710000 + j * 10 + i
            delta = {}
            for tool in (None, "wood_pickaxe", "iron_pickaxe"):
                _, start = install(env, seed, {(0, 1): "sand"}, tool)
                try:
                    _, end = step(env, "do")
                except AttributeError as exc:
                    # This specific upstream string sentinel is not a measured zero.
                    if (name, tool, str(exc)) != (
                        "world_terr_ach",
                        "iron_pickaxe",
                        "'str' object has no attribute 'keys'",
                    ):
                        raise
                    delta[tool] = {"invalid": str(exc)}
                    continue
                delta[tool or "none"] = {
                    k: v - start[k] for k, v in end.items() if start[k] != v
                }
            records.append(dict(seed=seed, world=name, delta=delta))
    assert len(records) == 32
    return records


def replay(src):
    cases = json.loads((src / "evaluation.json").read_text())
    train = json.loads((src / "train.json").read_text())
    d = Counter()
    unique = {}
    for row in train:
        k = row["skill"]
        for role in ("support", "qualification"):
            d[f"{k}-{role}"] += sum(len(x["actions"]) for x in row[role])
        d[f"{k}-qualification-hits"] += sum(x["valid"] for x in row["qualification"])
    for c in cases:
        ops = list(map(c["options"].get, ("coal", "iron")))
        truth = int(c["truth"].get("sapling", 0) == 1)
        route = 0 if c["history"].get("diamond", 0) == 1 else 1
        d["history-pick-" + str(route)] += 1
        d["two-rule-steps"] += 1 + sum(len(op["rule"]["actions"]) for op in ops)
        d["two-rule-wrong"] += int(
            any(bool(op["rule"]["delta"]) for op in ops) != truth
        )
        d["two-rule-reachable"] += int(all(op["rule"]["valid"] for op in ops))
        for k, op in enumerate(ops):
            for tag, run in op.items():
                key = (c["root"], c["index"], k, tag)
                trace = run["actions"], run["valid"]
                assert unique.setdefault(key, trace) == trace
        for name, tag in [
            ("only-coal", "trained" if route == 0 else "transfer"),
            ("only-iron", "trained" if route == 1 else "transfer"),
            ("choice", "trained"),
            ("rule", "rule"),
            ("cold", "cold"),
        ]:
            run = ops[route][tag]
            d[name + "-hits"] += int(run["valid"])
            d[name + "-steps"] += 2 + len(run["actions"])
            d[name + "-brier-sum"] += (
                truth - (bool(run["delta"]) if run["valid"] else 0.5)
            ) ** 2
    for (r, i, k, tag), (_, hit) in unique.items():
        d[tag + "-dedup"] += int(hit)
    assert len(unique) == 4 * 24 * 2 * 4
    report = json.loads((src / "summary.json").read_text())
    assert d["choice-hits"] == report["core"]["choice"]["valid"]
    assert d["choice-brier-sum"] / len(cases) == report["core"]["choice"]["brier"]
    assert d["rule-steps"] == report["core"]["rule"]["steps"]
    assert (
        d["choice-steps"] + 2 * report["costs"]["train"]
        == report["core"]["choice"]["steps"]
    )
    return d


if __name__ == "__main__":
    src, out = map(Path, sys.argv[1:])
    out.mkdir()
    (out / "replay.json").write_text(json.dumps(replay(src), indent=2))
    (out / "sand.json").write_text(json.dumps(paired_sand(out), indent=2))
