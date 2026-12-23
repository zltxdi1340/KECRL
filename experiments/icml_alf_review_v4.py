"""Recompute each A qualification from frozen weights and recorded public feedback."""
from collections import Counter
from experiments.alfworld_kecrl_v4_control import FAMILY
import json
from pathlib import Path
import sys

from experiments.icml_alf_stream_v4 import (
    GATES, ROOTS, a, allocate, check, replay_gate, schedule, sha, v,
)


def audit_stream(row, plan, games, pool):
    check(row["stage"] == "development-v4" and row["plan"] == plan and row["pool"] == pool
          and row["probe"] == [True, True] and len(row["fits"]) == 2, "stream lineage")
    expected = {str(f): paths for f, paths in games.items()}
    expected["412"] = plan["sources"]
    bindings = row["bindings"]
    check(row["games"] == expected and set(bindings) == set(sum(expected.values(), []))
          and len(set(bindings.values())) == len(bindings) == 8
          and all(sha(a.local_train(g).read_bytes()) == h for g,h in bindings.items()), "role identity")
    prep = row["preparation"]
    steps, resets = Counter(prep["steps"]), Counter(prep["resets"])
    check(sum(steps.values()) == prep["total"] and resets["final_test"] == steps["reuse"] == 0, "preparation")
    v.cpu(plan["policy_seed"])
    skills = v.BoundSkills(a.torch.device("cpu"), evolve=False)
    initial = sha(skills.priors[FAMILY["move"]].frozen())
    votes = []
    for evolve, fit in enumerate(row["fits"]):
        check(fit["initial"] == initial and fit["version"] == evolve and fit["adam"] == .003
              and fit["updates"] == dict(source=evolve, source_gradients=evolve*2, target=48)
              and set(fit["gates"]) == GATES, "fit configuration")
        counts = {}
        for name, gate in fit["gates"].items():
            check(name == gate["key"]["operation"]+"/"+gate["key"]["scope"], "gate key")
            cost, n = replay_gate(gate, expected)
            steps["qualification"] += cost
            resets["qualification"] += 3
            counts[name] = n
        votes.append(counts)
    wins = {}
    check(set(row["scores"]) == set(a.ARMS), "arm set")
    for i, arm in enumerate(a.ARMS):
        result = row["scores"][arm]
        check(result["fit"] == i//2 and result["withdrawn"] == (["countertop"] if i%2 else []), "treatment")
        wins[arm] = []
        for floor, trial in zip(a.SCORE, result["trials"], strict=True):
            trace = trial["trace"]
            check(trial["game"] == expected[str(floor)][0] and trial["floor"] == floor
                  and type(trial["success"]) is bool and trial["success"] == ("native_task_complete" in trace["milestones"])
                  and type(trace["steps"]) is int and 0 <= trace["steps"] <= 60, "development composition")
            if trial["success"]:
                check(votes[i//2]["move/fixed_surface"] >= 2 and (i%2 or floor != 407), "unqualified call")
            wins[arm].append(int(trial["success"]))
            steps["reuse"] += trace["steps"]
            resets["development"] += 1
    check(row["physical"] == dict(steps=dict(steps), resets=dict(resets), total=sum(steps.values()), limit=12000)
          and sum(steps.values()) <= 12000, "physical replay")
    return dict(root=plan["root"], init=initial, votes=votes, wins=wins, steps=dict(steps),
                source_indices=[pool.index(g) for g in plan["sources"]], seconds=row["seconds"])


def review(folder):
    games, pool = allocate()
    plans = [schedule(root,pool) for root in ROOTS]
    streams = [audit_stream(json.loads((folder/f"a-{plan['root']}.json").read_text()), plan, games, pool)
               for plan in plans]
    check(len({s["init"] for s in streams}) == len(ROOTS), "repeated initialization")
    return dict(stage="development_only", streams=streams, qualifications=30*len(streams),
                passed=[sum(s["votes"][i]["move/fixed_surface"] >= 2 for s in streams) for i in (0,1)],
                physical=sum(sum(s["steps"].values()) for s in streams),
                wins={a1:sum(sum(s["wins"][a1]) for s in streams) for a1 in a.ARMS})


if __name__ == "__main__":
    print(json.dumps(review(Path(sys.argv[1])), sort_keys=True))
