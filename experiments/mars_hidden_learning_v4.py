"""Fit via one action and one opaque feedback per episode. Freeze before transfer."""

import json
from pathlib import Path
import sys
from experiments.mars_blind_selector_v4 import Selector, METHODS, LEARNERS
from experiments.mars_hidden_records_v4 import (
    ROOTS,
    MODES,
    Stream,
    validate,
    qualification,
)


def snapshot(agent):
    return dict(
        history=[[a, c, k, list(obs)] for ((a, c), k), obs in agent.history.items()],
        last=[[a, c, k] for (a, c), k in agent.last.items()],
    )


def restore(name, snap, seed):
    obj = Selector(name, seed)
    obj.history = {((a, c), k): tuple(obs) for a, c, k, obs in snap["history"]}
    obj.last = {(a, c): k for a, c, k in snap["last"]}
    obj.freeze()
    return obj


def interact(agent, stream, n, price=None):
    trace = []
    checkpoints = []
    for i in range(n):
        axis, a = stream.observe()
        k = agent.choose(axis, a, price)
        feedback = stream.advance(k)
        if k and not agent.frozen and agent.method in LEARNERS:
            agent.update(k, feedback)
        trace.append(
            [
                axis,
                a,
                k,
                feedback.valid if feedback else None,
                feedback.steps if feedback else 0,
            ]
        )
        if not agent.frozen and (i + 1) % 12 == 0:
            checkpoints.append(snapshot(agent))
    return dict(trace=trace, checkpoints=checkpoints, final=snapshot(agent))


def run(src):
    q = qualification(src)
    if not all(ok >= 18 for ok, c in q.values()):
        raise ValueError("Open qualification failed")
    ids, data = validate(src, "learn")
    results = {}
    for r in ROOTS:
        for mode in MODES:
            for name in METHODS:
                agent = Selector(name, 44000 + int(r))
                stream = Stream(ids[r], mode, "learn", data[r])
                results[f"{r}/{mode}/{name}"] = interact(agent, stream, 96)
    return results


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    results = run(Path(sys.argv[1]))
    with Path(sys.argv[2]).open("x") as fp:
        json.dump(results, fp, sort_keys=True)
