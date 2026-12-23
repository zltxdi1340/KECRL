"""Read-only post hoc order, one-success memory, and shuffled-axis controls."""

from collections import defaultdict
from pathlib import Path
from statistics import mean
import json
import random
import sys

from experiments.mars_blind_selector_v4 import Selector
from experiments.mars_hidden_records_v4 import ROOTS, Stream, validate
from experiments.mars_hidden_analysis_v4 import dependency


def replay(learn, test, root, kind, seed):
    agent = Selector("joint", seed + 1)
    rng = random.Random(seed)
    memory = {}
    for phase, rows in [("learn", learn), ("transfer", test)]:
        stream = Stream(root, "variable", phase, rows)
        if phase == "learn":
            rng.shuffle(stream.events)
        else:
            agent.freeze()
        context = [axis for axis, _ in stream.events]
        if kind == "shuffle":
            random.Random(seed + len(rows)).shuffle(context)
        miss = rescued = steps = valid = 0
        for axis in context:
            _, a = stream.observe()
            if kind == "first":
                if a == 1:
                    k = None
                elif axis not in memory:
                    k = rng.choice(("B", "C"))
                else:
                    choice = memory[axis]
                    k = choice if a is None else ("C" if choice == "B" else "B")
            else:
                k = agent.choose(axis, a)
            feedback = stream.advance(k)
            if a is None:
                miss += 1
                rescued += int(feedback.valid)
            if feedback:
                steps += feedback.steps
                valid += int(feedback.valid)
                if phase == "learn":
                    if kind == "first":
                        if a is None and feedback.valid:
                            memory.setdefault(axis, k)
                    else:
                        agent.update(k, feedback)
        if phase == "learn":
            early = rescued / miss
    if kind == "first":
        score = mean(
            (
                0.5
                if axis not in memory
                else int(memory[axis] != ("B" if axis == root["binding"] else "C"))
            )
            for axis in (0, 1)
        )
    else:
        score = mean(dependency(agent, root, a)["score"] for a in (0, 1))
    return dict(
        early=early, miss_rate=rescued / miss, dependency=score, steps=steps, hits=valid
    )


def analyze(folder):
    ids, learn = validate(folder, "learn")
    _, test = validate(folder, "transfer")
    results = defaultdict(list)
    for i in range(100):
        for r in ROOTS:
            for kind in ["joint", "first", "shuffle"]:
                results[kind].append(
                    dict(
                        r=r,
                        i=i,
                        **replay(
                            learn[r], test[r], ids[r], kind, 1000000 + int(r) * 100 + i
                        ),
                    )
                )
    means = {
        k: {
            n: mean(x[n] for x in group)
            for n in ["early", "miss_rate", "dependency", "steps", "hits"]
        }
        for k, group in results.items()
    }
    return dict(means=means, results=results)


if __name__ == "__main__":
    print(json.dumps(analyze(Path(sys.argv[1])), indent=2))
