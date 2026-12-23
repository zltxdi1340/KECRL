"""Read-only replay checks with independent geometry, binding and inventory checks."""

import json, sys
from pathlib import Path
from collections import Counter
from src.capabilities import Capability, condition
from src.environments.mars_schema_v10 import SCOPE, INPUTS, MATERIALS


def read(path):
    return json.loads(path.read_text())


def movement_delta(seed, action):
    delta = {
        "move_left": (-1, 0),
        "move_right": (1, 0),
        "move_up": (0, -1),
        "move_down": (0, 1),
    }
    dx, dy = delta[action]
    lost = []
    for i, (x, y) in enumerate(((-1, -1), (-1, 1), (1, 0))):
        rotated = ((x, y), (-y, x), (-x, -y), (y, -x))[seed % 4]
        if max(abs(rotated[0] - dx), abs(rotated[1] - dy)) > 1:
            lost.append(MATERIALS[(i + seed // 4) % 3])
    assert len(lost) == 1
    return Capability("nearby", lost[0])


def verify(folder):
    setup = read(folder / "qualification.json")
    runtime = read(folder / "runtime.json")
    modules = {}
    catalog = read(folder / "candidates.json")
    counts = Counter()
    outcomes = Counter()
    seen = {994000000}
    anchor = {x.key: True for x in INPUTS}
    assert setup["control"]["before_state"] == anchor
    for q in setup["qualification"]:
        x = Capability.parse(q["target"])
        assert len(q["checks"]) == 8
        spi = q["spi"]
        assert spi["parameter_binding"]["goal"] == x.fact(False)
        assert spi["spi_id"] in catalog
        for trial in q["checks"]:
            assert trial["seed"] not in seen
            seen.add(trial["seed"])
            (action,) = trial["log"]
            assert trial["observed"] == {**anchor, x.key: False}
            assert (
                trial["success"]
                and movement_delta(trial["seed"], action["action"]) == x
            )
            counts["qualification"] += 1
        module = q["module"]
        assert module["spi_id"] == spi["spi_id"] and module["experience_summary"] == {
            "samples": 8,
            "successes": 8,
        }
        assert module["implementation_contract"] == spi["implementation_contract"]
        assert module["statistics"] == {"success_rate": 1.0, "contract_rate": 1.0}
        modules[x.key] = module
    assert len(modules) == len(catalog) == 3
    for i in range(8):
        rows = read(folder / f"cases-{i}.json")
        assert len(rows) == 6
        for j, case in enumerate(rows):
            counts["cases"] += 1
            action = runtime["actions"][j]
            tool = action.removeprefix("make_")
            target = Capability("inventory_at_least", tool)
            assert case["action"] == action
            seed = case["seed"]
            assert seed not in seen and seed == 994100000 + 100 * i + j
            seen.add(seed)
            ctrl = case["control"]
            assert ctrl["before_state"] == anchor and ctrl["after_state"] == {
                target.key: True
            }
            assert ctrl["environment_scope"] == {"scope": SCOPE}
            for arm, initial in case["initial"].items():
                assert set(initial) == set(anchor)
                for key, p in initial.items():
                    counts[arm + "_" + p["status"]] += 1
                    if key not in modules:
                        assert (
                            p["status"] == "deferred"
                            and not p["modules"]
                            and not p["proposals"]
                        )
                    elif arm == "full" or (
                        arm == "partial" and key == next(iter(modules))
                    ):
                        assert (
                            p["status"] == "reuse"
                            and p["modules"] == [modules[key]["module_id"]]
                            and not p["proposals"]
                        )
                    else:
                        assert (
                            p["status"] == "candidate"
                            and p["proposals"] == [modules[key]["spi_id"]]
                            and not p["modules"]
                        )
            queried = set()
            for k, row in enumerate(case["path"]):
                key = row["selected"]
                assert set(row["menu"]) == set(anchor) - queried and key not in queried
                queried.add(key)
                assert row["module"] == modules[key]["module_id"]
                assert row["outcome"] == "local_update" and row["control"] == ctrl
                assert row["remaining"] == 9 - 3 * (k + 1)
                counts["pairs"] += 1
                trial = row["trial"]
                assert trial["before_state"] == {**anchor, key: False}
                assert trial["environment_scope"] == ctrl["environment_scope"]
                assert trial["intervention_metadata"] == dict(
                    ctrl["intervention_metadata"], removed=key
                )
                assert (
                    trial["evidence_validity"] == ctrl["evidence_validity"] == "valid"
                )
                (a,) = row["control_steps"]
                move, b = row["trial_steps"]
                assert (
                    a["action"] == b["action"] == action and a["inventory"][tool] == 1
                )
                assert move["inventory"][tool] == 0
                assert all(
                    move["inventory"][p.subject] == 1
                    for p in INPUTS
                    if p.name == "inventory_at_least"
                )
                changed = movement_delta(seed, move["action"])
                assert changed.key == key
                hit = b["inventory"][tool] > 0
                assert trial["after_state"] == {target.key: hit}
                outcomes[action + "/" + changed.subject] += int(hit)
                req = row["request"]
                assert req["target_capability"] == changed.fact(False)
                assert req["environment_scope"] == {"scope": SCOPE}
                ctx = req["execution_context"]
                assert ctx["outcome"] == target.spec()
                assert {p.key: v for p, v in map(condition, ctx["preserve"])} == {
                    x: y for x, y in anchor.items() if x != key
                }
            assert (
                queried == set(modules)
                and set(case["pending"]) == set(anchor) - queried
            )
    counts["steps"] = (
        1 + counts["qualification"] + counts["cases"] + 3 * counts["pairs"]
    )
    assert counts["steps"] == runtime["steps"]
    return dict(counts=counts, observed_target_hits=outcomes, unique_seeds=len(seen))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    result = verify(Path(sys.argv[1]))
    dest = Path(sys.argv[2])
    if dest.exists():
        assert read(dest) == result
    else:
        with dest.open("x") as f:
            json.dump(result, f, sort_keys=True)
    print(result)
