"""Recompute candidate support, pair costs, ordering and held-back response error."""

from collections import Counter, defaultdict
from hashlib import sha256
from itertools import combinations
from math import fsum, log2, isclose
from pathlib import Path
import json, random, sys
from statistics import mean

from src.environments.mars_interventions_v9 import SCHEMA, SCOPE


def read(f):
    return json.loads(f.read_text())


def features(seed):
    rng = random.Random(seed + 199)
    return {k: rng.random() < 0.7 for k in SCHEMA}


def receipt(row, action, seed, context, key=None):
    assert (
        row["environment_scope"] == {"scope": SCOPE}
        and row["evidence_validity"] == "valid"
    )
    assert row["before_state"] == context
    assert row["intervention_metadata"] == dict(
        target=action, window=1, removed=key, base_id=f"{seed}/{action}"
    )
    obs = row["public_observation"]
    assert obs["executed"] is True
    item = action.removeprefix("make_")
    for node, flag in context.items():
        if node.startswith("has."):
            assert obs["inventory_before"][node[4:]] == int(flag)
    assert obs["inventory_before"][item] == 0
    y = obs["inventory_after"][item] > 0
    assert row["after_state"] == {action: y}
    return frozenset(k for k, v in context.items() if v), y


def prior(history):
    # Independently enumerate the local binary model before observing any examples.
    possible = []
    for size in range(len(SCHEMA) + 1):
        for parents in combinations(sorted(SCHEMA), size):
            h = frozenset(parents)
            if all((h <= x) == y for x, y in history):
                possible.append(h)
    return possible


def weights(hyps):
    w = [0.5 ** len(h) for h in hyps]
    return [p / sum(w) for p in w]


def check_graph(graph, hyps):
    assert hyps
    for entry, h, p in zip(graph, hyps, weights(hyps), strict=True):
        assert entry["parents"] == sorted(h) and isclose(
            entry["weight"], p, abs_tol=1e-12
        )


def get_scores(hyps):
    w = weights(hyps)
    scores = {}
    for k in SCHEMA:
        if any(k in h for h in hyps) and any(k not in h for h in hyps):
            p = fsum(v for h, v in zip(hyps, w) if k in h)
            scores[k] = -p * log2(p) - (1 - p) * log2(1 - p)
    return scores


def cost_error(hyps, validation):
    w = weights(hyps)
    return mean(
        (fsum(v for h, v in zip(hyps, w) if h <= x) - y) ** 2 for x, y in validation
    )


def summarize(folder):
    learn = read(folder / "learn-runtime.json")
    score = read(folder / "score-runtime.json")
    cases = read(folder / "decisions.json")
    labels = read(folder / "responses.json")
    assert len(cases) == len(labels["cases"]) == 72 and len(learn["actions"]) == 6
    assert (
        labels["digest"] == sha256((folder / "decisions.json").read_bytes()).hexdigest()
    )
    n = 0
    groups = defaultdict(lambda: defaultdict(list))
    traces = []
    for j, (row, targets) in enumerate(zip(cases, labels["cases"])):
        group = j // 6
        task = learn["actions"][j % 6]
        seed = 993100000 + group * 100000 + j % 6 * 1000
        assert row["seed"] == seed and row["target"] == task and row["group"] == group
        base = dict.fromkeys(SCHEMA, True)
        assert receipt(row["control"], task, seed, base)[1]
        history = [
            receipt(r, task, seed + i, features(seed + i))
            for i, r in enumerate(row["history"], 1)
        ]
        assert len(history) == 4
        n += 5
        initial = prior(history)
        check_graph(row["initial"], initial)
        validation = [
            receipt(r, task, seed + i, features(seed + i))
            for i, r in enumerate(targets, 100)
        ]
        assert len(validation) == 16
        order = list(SCHEMA)
        random.Random(seed + 300).shuffle(order)
        assert order == row["order"]
        arms = {}
        first = get_scores(initial)
        for name in ("adaptive", "fixed", "random", "scan"):
            arm = row["arms"][name]
            hs = initial
            path = []
            for rec in arm["path"]:
                node = rec["chosen"]
                assert (
                    node not in path
                    and rec["control"] == row["control"]
                    and rec["updated"]
                )
                context = {**base, node: False}
                states, hit = receipt(rec["trial"], task, seed, context, node)
                scores = get_scores(hs)
                assert {opt["remove"] for opt in rec["options"]} == set(scores)
                for opt in rec["options"]:
                    assert isclose(
                        opt["score"] * 2, scores[opt["remove"]], abs_tol=1e-12
                    )
                if name == "scan":
                    assert node == order[len(path)]
                elif name == "random":
                    assert node == next(k for k in order if k in scores)
                else:
                    priorities = first if name == "fixed" else scores
                    assert (
                        node in scores
                        and abs(priorities[node] - max(priorities[x] for x in scores))
                        < 1e-12
                    )
                hs = [h for h in hs if (h <= states) == hit]
                path.append(node)
                n += 2
                if len(path) == 4:
                    fourth = hs
            if len(path) < 4:
                fourth = hs
            check_graph(arm["at4"], fourth)
            check_graph(arm["final"], hs)
            assert len(hs) == 1 or arm["reason"] != "identified"
            if name == "scan":
                assert len(path) == len(SCHEMA)
            arms[name] = dict(
                pairs=len(path),
                brier4=cost_error(fourth, validation),
                final=cost_error(hs, validation),
                unresolved=int(len(hs) != 1),
            )
            groups[group][name].append(arms[name])
        paths = {m: [e["chosen"] for e in v["path"]] for m, v in row["arms"].items()}
        traces.append(
            dict(
                group=group,
                action=task,
                changed=paths["adaptive"] != paths["fixed"],
                initial=len(initial),
                arms=arms,
            )
        )
    assert n == learn["steps"] and len(cases) * 16 == score["steps"]
    totals = {}
    for m in arms:
        stats = [t["arms"][m] for t in traces]
        totals[m] = dict(
            pairs=sum(t["pairs"] for t in stats),
            brier4=mean(t["brier4"] for t in stats),
            final=mean(t["final"] for t in stats),
            unresolved=sum(t["unresolved"] for t in stats),
        )
    delta = {}
    for base in ("fixed", "random", "scan"):
        delta[base] = {
            metric: [
                mean(t[metric] for t in v[base])
                - mean(t[metric] for t in v["adaptive"])
                for v in groups.values()
            ]
            for metric in ("pairs", "brier4")
        }
    return dict(
        totals=totals,
        changed=sum(t["changed"] for t in traces),
        deltas=delta,
        steps=n + score["steps"],
        rows=traces,
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    result = summarize(Path(sys.argv[1]))
    dest = Path(sys.argv[2])
    if dest.exists():
        assert result == read(dest)
    else:
        with dest.open("x") as fp:
            json.dump(result, fp, sort_keys=True)
    print(result["totals"], result["changed"], result["steps"])
