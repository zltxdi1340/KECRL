"""Generate, select and test local interventions without per-action menus."""

from dataclasses import asdict
from hashlib import sha256
import random, sys, time
from pathlib import Path
import numpy as np
import torch
from src.knowledge.contracts import InMemoryKnowledgeBank
from src.knowledge.adaptive_intervention import LocalGraph
from src.environments.mars_interventions_v9 import SCHEMA, SCOPE, CraftLab
from experiments.mars_evolve_v5 import (
    WORLD,
    create,
    engine,
    constants,
    step,
    install,
    dump,
)
from experiments.mars_evolve_analysis_v5 import read

METHODS = ("adaptive", "fixed", "random", "scan")


def context(seed):
    rng = random.Random(seed + 199)
    return {k: rng.random() < 0.70 for k in SCHEMA}


def make_graph(anchor, history):
    g = LocalGraph(
        InMemoryKnowledgeBank(),
        anchor,
        target=anchor.intervention_metadata["target"],
        scope=SCOPE,
    )
    for e in history:
        g.ingest(e)
    return g


def snapshot(g):
    return [
        dict(parents=[x["capability"] for x in m.p_start], weight=w)
        for m, w in zip(
            g.candidates(), (p for p in g.belief.mass if p > 0), strict=True
        )
    ]


def select(method, graph, access, order, initial, remaining):
    rank = {x: i for i, x in enumerate(order)}
    current = graph.propose(access, remaining)
    if method == "scan":
        chosen = next(
            (k for k in order if k in access and access[k].cap <= remaining), None
        )
    else:
        priorities = (
            initial if method == "fixed" else {z.remove: z.score for z in current}
        )
        chosen = min(
            (z.remove for z in current),
            default=None,
            key=lambda k: (0 if method == "random" else -priorities[k], rank[k]),
        )
    return chosen, current


def play(lab, control, history, order, method):
    g = make_graph(control, history)
    access = lab.access(control)
    remaining = 2 * len(SCHEMA)
    initial = {z.remove: z.score for z in g.propose(access, remaining)}
    path = []
    first = None
    while remaining:
        key, options = select(method, g, access, order, initial, remaining)
        if key is None:
            break
        before = g.edges()
        a, b = lab.pair(control, key)
        remaining -= 2
        used = g.update(key, a, b)
        access.pop(key)
        path.append(
            dict(
                edges=before,
                chosen=key,
                options=[asdict(o) for o in options],
                control=asdict(a),
                trial=asdict(b),
                updated=used,
            )
        )
        if len(path) == 4:
            first = snapshot(g)
    last = snapshot(g)
    reason = (
        "identified"
        if len(last) == 1
        else ("budget" if not remaining else "unresolved")
    )
    return dict(path=path, at4=first or last, final=last, reason=reason)


def generate(lab, out):
    cases = []
    for r in range(12):
        for j, target in enumerate(lab.actions):
            seed = 993100000 + r * 100000 + j * 1000
            control = lab.run(target, seed, dict.fromkeys(SCHEMA, True))
            history = [
                lab.run(target, seed + i, context(seed + i)) for i in range(1, 5)
            ]
            order = list(SCHEMA)
            random.Random(seed + 300).shuffle(order)
            g = make_graph(control, history)
            records = {m: play(lab, control, history, order, m) for m in METHODS}
            cases.append(
                dict(
                    group=r,
                    target=target,
                    seed=seed,
                    order=order,
                    control=asdict(control),
                    history=[asdict(e) for e in history],
                    initial=snapshot(g),
                    arms=records,
                )
            )
        print("history", r, "calls", lab.calls, flush=True)
    dump(out / "decisions.json", cases)


def score(lab, out, expected):
    path = out / "decisions.json"
    if sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError("unbound decisions")
    cases = read(path)
    results = []
    for entry in cases:
        data = []
        for i in range(16):
            seed = entry["seed"] + 100 + i
            data.append(asdict(lab.run(entry["target"], seed, context(seed))))
        results.append(data)
    dump(out / "responses.json", dict(digest=expected, cases=results))


def main(mode, out, *args):
    begin = time.monotonic()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if mode == "learn":
        out.mkdir()
    elif mode != "score" or len(args) != 1:
        raise ValueError("invalid stage")
    lab = CraftLab(
        create(out, WORLD), install, step, engine.Textures(constants.root / "assets")
    )
    if mode == "learn":
        generate(lab, out)
    else:
        score(lab, out, *args)
    dump(
        out / (mode + "-runtime.json"),
        dict(
            seconds=time.monotonic() - begin,
            steps=lab.calls,
            python=sys.version,
            torch=torch.__version__,
            numpy=np.__version__,
            device="cpu",
            world=WORLD,
            actions=lab.actions,
        ),
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    main(sys.argv[1], Path(sys.argv[2]), *sys.argv[3:])
