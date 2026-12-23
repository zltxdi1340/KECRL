"""Post-hoc diagnostic for exchangeable tasks, using locked decisions only."""

import json, sys
from collections import Counter
from pathlib import Path
from math import fsum, log2
from itertools import permutations
from src.environments.mars_schema_v10 import MOVES, MATERIALS, layout
from src.skills.mars_position_v11 import Position


def check_symmetry():
    # Exhaust all four-action rankings for each local context and orientation.
    for t in MATERIALS:
        for s in range(12):
            board = layout(s)
            first = after = 0
            for seq in permutations(MOVES):
                p = Position(0)
                p.order = {key: list(seq) for key in p.order}
                for i in range(3):
                    key, act = p.choose(board, t)
                    x, y = MOVES[act]
                    removed = (
                        []
                        if (x, y) in board
                        else [
                            v
                            for (a, b), v in board.items()
                            if max(abs(a - x), abs(b - y)) > 1
                        ]
                    )
                    success = removed == [t]
                    if i == 0:
                        first += success
                    if i == 2:
                        after += success
                    p.update(key, success)
            assert (first, after) == (6, 18)


def evaluate(choices):
    check_symmetry()
    h = log2(3) - 2 / 3

    def value(n, q, d):
        return q * n * (h - 0.045 * 3) + 0.4 * d - 0.045 * 18

    pools = []
    for batch in choices["panels"]:
        runs = [run for records in batch.values() for run in records]
        pools.append(
            (
                (1 + sum(bool(r["module"]) for r in runs)) / (2 + len(runs)),
                fsum(
                    sum(x["hit"] for x in r["checks"]) - sum(x["hit"] for x in r["pre"])
                    for r in runs
                )
                / (12 * len(runs)),
            )
        )
    modes = ("separate", "pooled", "ideal", "reuse_only")
    stats = {k: Counter() for k in modes}
    direction = Counter()
    for root in choices["roots"]:
        old = root["roles"][0]
        for row in root["rows"]:
            a, b = row["choices"]

            def options(k, q, d):
                scores = {None: 0.0}
                for t, opt in row["options"].items():
                    n = len(opt["questions"])
                    if old == t:
                        scores[t] = n * (h - 3 * 0.045)
                    elif k != "reuse_only":
                        scores[t] = value(n, q, d)
                return scores

            exact = options("ideal", (3 / 4) ** 3, 0.5)
            if a["mode"] != b["mode"]:
                gap = exact[a["target"]] - exact[b["target"]]
                direction["first" if gap > 0 else "second" if gap < 0 else "equal"] += 1
            for k in modes:
                targets = []
                for i, choice in enumerate((a, b)):
                    scores = exact if k == "ideal" else options(k, *pools[i])
                    t = (
                        choice["target"]
                        if k == "separate"
                        else max(scores, key=scores.get)
                    )
                    targets.append(t)
                    stats[k]["expected_value"] += exact[t]
                    stats[k]["suboptimal"] += int(exact[t] < max(exact.values()) - 1e-9)
                    stats[k]["develop"] += int(t is not None and t != old)
                stats[k]["switches"] += int(targets[0] != targets[1])
    for x in stats.values():
        x["mean_expected_value"] = x.pop("expected_value") / 192
    return dict(pooled=pools, stats=stats, direction=direction)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    out = evaluate(json.loads(Path(sys.argv[1]).read_bytes()))
    dest = Path(sys.argv[2])
    if dest.exists():
        assert json.loads(dest.read_bytes()) == json.loads(json.dumps(out))
    else:
        with dest.open("x") as f:
            json.dump(out, f, sort_keys=True)
    print(json.dumps(out, indent=2))
