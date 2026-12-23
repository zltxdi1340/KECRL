"""Read-only review of the two development lines. No effect tests or formal roles."""
from collections import Counter
from hashlib import sha256
import json
from re import fullmatch
from pathlib import Path
from statistics import mean
import sys

from experiments.icml_claims_v1 import A_ARMS, B_ROOTS, check_roles, matrix, require


BINDINGS = "f9eba150ee1dd84da20065e03161b5143cb8bab839ed544c01e6c7e425d438af"
GATES = {"move/fixed_surface", "go/navigable", "take/fixed_surface",
         "open/openable_container", "take/openable_container"}


def digest(value):
    return isinstance(value, str) and fullmatch("[0-9a-f]{64}", value) is not None


def review_alf(lines):
    header, *rows, end = lines
    seeds = list(range(2026121912, 2026121916))
    require(header["stage"] == "development-v2.1" and header["seeds"] == seeds and
            header["probe"] == [True, True] and header["adam_lr"] == .003, "development inputs")
    by = matrix([dict(r, root=r["seed"]) for r in rows], seeds, A_ARMS)
    groups = {f: [] for f in (411, 412, 418, 422, 426, 407, 405)}
    for path, binding in header["bindings"].items():
        parts = path.split("/")
        require(len(parts) == 4 and parts[0] == "train" and parts[-1] == "game.tw-pddl"
                and digest(binding), "unexpected corpus")
        floor = int(parts[1].split("-")[-1])
        require(floor in groups, "unknown floor")
        groups[floor].append(binding)
    check_roles(groups)
    require(all(len(values) == 1 + (f == 412) for f, values in groups.items()), "roster")
    require(sha256(json.dumps(header["bindings"], sort_keys=True).encode()).hexdigest() == BINDINGS,
            "development roster drift")
    prep = header["preparation"]
    steps = Counter(prep["steps"])
    require(set(steps) == {"reuse", "training", "probe", "qualification"} and
            all(type(n) is int and n >= 0 for n in steps.values()) and steps["reuse"] == 0 and
            sum(steps.values()) == prep["total"] and prep["resets"]["final_test"] == 0, "preparation")
    target = "move/fixed_surface"
    wins, qualified, blocked = Counter(), Counter(), Counter()
    effects, joint = [], []
    for seed in seeds:
        paired = by[seed, "Static"]["scores"]
        require([q["floor"] for q in paired] == [407, 405], "paired development floors")
        for i, a in enumerate(A_ARMS):
            row = by[seed, a]
            knowledge, evolve = bool(i % 2), i >= 2
            twin = by[seed, A_ARMS[i ^ 1]]
            skill = row["skill"]
            gates = skill["gates"]
            require(set(gates) == GATES and type(row["qualification_charge"]) is int
                    and row["qualification_charge"] > 0 and skill == twin["skill"] and row["qualification_charge"] == twin["qualification_charge"]
                    and skill["updates"] == dict(source=int(evolve), source_gradients=2*int(evolve),
                                                target=12*(len(gates)-1))
                    and skill["version"] == int(evolve), "shared fit drift")
            require(all(g["coverage"] == 3 and type(g["passed"]) is bool
                        and (digest(g["sha"]) if g["passed"] else g["sha"] is None) for g in gates.values()), "qualification binding")
            require(row["withdrawn"] == (["countertop"] if knowledge else []), "knowledge intervention")
            qualified[a] += int(gates[target]["passed"])
            if not knowledge:
                steps["qualification"] += row["qualification_charge"]
            for reference, trial in zip(paired, row["scores"], strict=True):
                success = trial["success"]
                require(trial["game"] == reference["game"] and trial["floor"] == reference["floor"]
                        and header["bindings"][trial["game"]] in groups[trial["floor"]]
                        and type(success) is bool and success == ("native_task_complete" in trial["trace"]["milestones"])
                        and digest(trial["trace"]["trace_sha256"])
                        and type(trial["blocked"]) is int and trial["blocked"] >= 0
                        and type(trial["charged"]) is int and 0 < trial["charged"] <= 60
                        and trial["trace"]["steps"] == trial["charged"],
                        "outcome or scene drift")
                if success:
                    require(gates[target]["passed"] and (knowledge or trial["floor"] != 407),
                            "success without required qualification or rule")
                steps["reuse"] += trial["charged"]
                wins[a] += success
                blocked[a] += trial["blocked"]
        b, k, s, f = [by[seed, a] for a in A_ARMS]
        effects.append(sum(sign*sum(q["success"] for q in row["scores"])
                           for row, sign in ((f, 1), (k, -1), (s, -1), (b, 1))) / 2)
        joint.append(f["scores"][0]["success"] and s["scores"][0]["blocked"] > 0
                     and not k["skill"]["gates"][target]["passed"])
    book = end["physical"]
    require(dict(steps) == book["steps"] and sum(steps.values()) == book["total"] <= book["limit"] == prep["limit"] == 12000
            and book["resets"]["final_test"] == 0, "physical ledger mismatch")
    return dict(wins=dict(wins), qualification=dict(qualified), blocked_proposals=dict(blocked),
                joint_seeds=sum(joint), contrasts=effects, descriptive_mean=mean(effects),
                physical=book, seconds=end["seconds"], stage="development_only")


def review_design(plan, probe):
    roots = {str(r) for r in B_ROOTS}
    require(plan["schema"] == "icml-b-v2-candidate" and plan["stage"] == probe["role"] == "design_only"
            and plan["probes_per_root"] == 78
            and all(set(v) == {"probe", "nonterminal"} and all(map(digest, v.values()))
                    for v in plan["roots"].values())
            and plan["executable"] is False and plan["frozen"] is False and probe["executable"] is False
            and plan["composition_count"] == 0 and plan["checks_per_root"] == 416
            and plan["probe_cap"] == probe["steps_cap"] == 1560
            and plan["arm_caps"] == {"C": 6648, "D": 7224}
            and set(plan["roots"]) == set(probe["roots"]) == roots, "candidate only")
    check_roles({k: list(v.values()) for k, v in plan["roots"].items()})
    require(all(plan["roots"][r]["probe"] == probe["roots"][r] for r in roots), "knowledge lineage")
    return dict(roots=len(roots), probe_worlds=len(roots)*39, nonterminal=len(roots)*416,
                step_cap=sum(plan["arm_caps"].values())*len(roots))


def bridge_cost(unit, probe):
    """Derive charged costs directly from traces, independent of the budget implementation."""
    costs = Counter(probe=probe)
    phases = unit["stages"]
    for phase, trials in phases.items():
        channel = {"before": "retention", "after": "retention", "development_support": "support",
                   "independent_qualification": "qualification", "reuse": "reuse",
                   "fallback": "fallback", "composition": "composition"}[phase.split("/")[0]]
        count = {"support": 12, "retention": 8, "composition": 24}.get(channel, 48)
        lengths = [len(trial["trace"]) for trial in trials]
        require(len(trials) == count and max(lengths) <= (24 if channel == "composition" else 12),
                "missing trials or overrun")
        costs[channel] += sum(lengths)
    if "fallback" in phases:
        require("reuse" in phases and unit["assessments"]["reuse"]["status"] == "failed"
                and not unit["summary"]["extended"], "unexpected fallback")
        check_roles({k: [t["scene_id"] for t in phases[k]] for k in ("reuse", "fallback")})
    result = unit["summary"]
    require(dict(costs) == result["channels"] and sum(costs.values()) == result["total"]
            and result["wins"] == sum(t["success"] for t in phases["composition"])
            and result["updates"] == 48 * len(unit["fits"]) <= 288, "charge mismatch")
    return result


def review_bridge(folder, backend):
    raw = json.loads((folder/f"pair-{backend}.json").read_text())
    audit = json.loads((folder/f"pair-{backend}.audit").read_text())
    header = raw["header"]
    probe = header["probe"]
    require(header == audit["header"] and header["backend"] == backend
            and header["root"] == probe["root"] == 2026121911
            and header["stage"] == probe["role"] == "development_only" and probe["confirmed"] == 0
            and probe == json.loads((folder/"probes-audit.log").read_text())["data"], "probe pairing")
    arms = ("D",) if backend == "fault" else ("C", "D")
    results = {a: bridge_cost(raw["units"][a], probe["counts"]["env_step"]) for a in arms}
    require(set(raw["units"]) == set(arms) and results == audit["units"], "replay drift")
    if backend == "fault":
        require(results["D"]["checks"]["fallback"] == "passed" and results["D"]["calls"] == 0,
                "failure injection missed")
    else:
        require(raw["units"]["C"]["support_digest"] == raw["units"]["D"]["support_digest"],
                "unpaired support")
    return dict(units=results, seconds={a: raw["units"][a]["seconds"] for a in arms})


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    with (folder/"alf-v21.jsonl").open() as f:
        alf = review_alf([json.loads(line) for line in f])
    design = review_design(json.loads((folder/"candidate-v2.json").read_text()),
                           json.loads((folder/"probe-plan.json").read_text())["data"])
    bridge = {mode: review_bridge(folder, mode) for mode in ("virtual", "fault", "native")}
    print(json.dumps(dict(alf=alf, design=design, bridge=bridge), sort_keys=True, allow_nan=False))
