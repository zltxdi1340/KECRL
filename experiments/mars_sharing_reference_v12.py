"""Post-hoc expectations under uniform initial rankings in the controlled workshop."""

from itertools import permutations
from math import prod
from statistics import mean
from pathlib import Path
import json, sys
from src.environments.mars_schema_v10 import layout, MOVES, MATERIALS
from src.skills.mars_position_v11 import Position
from experiments.mars_decision_audit_v11 import H, read
from experiments.mars_sharing_v12 import load_checked, PRIOR, METHODS


def rates():
    # Each local row has an independent uniform random ranking.
    p = {}
    for s in range(12):
        for t in MATERIALS:
            by_attempt = [0] * 5
            for permutation in permutations(MOVES):
                policy = Position(0)
                policy.order = {key: list(permutation) for key in policy.order}
                for i in range(5):
                    key, action = policy.choose(layout(s), t)
                    x, y = MOVES[action]
                    lost = (
                        []
                        if (x, y) in layout(s)
                        else [
                            v
                            for (a, b), v in layout(s).items()
                            if max(abs(a - x), abs(b - y)) > 1
                        ]
                    )
                    hit = lost == [t]
                    by_attempt[i] += int(hit)
                    policy.update(key, hit)
            assert by_attempt == [6, 12, 18, 24, 24]
    for k in (1, 2, 3):
        row_prob = [
            by_attempt[sum(j % k == i for j in range(4))] / 24 for i in range(k)
        ]
        p[k] = (prod(row_prob), mean(row_prob) - by_attempt[0] / 24)
    return p


def compare(source, prev):
    truth = rates()
    ref = []
    summary = {}
    for m in METHODS:
        values = []
        brier = []
        mismatches = 0
        for r, root in enumerate(source["roots"]):
            for entry in source["bindings"]:
                q, _ = truth[entry["k"]]
                predicted = root["predictions"][m][entry["spi"]["spi_id"]]["q"]
                brier.append(q * (1 - q) + (q - predicted) ** 2)
            prior = prev["roots"][r]
            old = prior["roles"][0]
            for k, (q, d) in truth.items():
                for j, item in enumerate(prior["rows"]):
                    scores = {None: 0.0}
                    for t, o in item["options"].items():
                        gain = len(o["questions"]) * (H - 3 * 0.045)
                        scores[t] = (
                            gain if t == old else gain * q + 0.4 * d - 0.045 * 16
                        )
                    selected = root["choices"][k - 1][j][m]["selected"]
                    values.append(scores[selected])
                    best = max(scores.values())
                    mismatches += int(scores[selected] < best - 1e-9)
                    if m == METHODS[0]:
                        ref.append(best)
        summary[m] = dict(
            expected_value=mean(values),
            expected_brier=mean(brier),
            suboptimal=mismatches,
        )
    return dict(reference=truth, best=mean(ref), summary=summary)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    folder = Path(sys.argv[1])
    result = compare(
        read(folder / "history/records.json"), load_checked(Path(sys.argv[2]), PRIOR)
    )
    path = folder / "reference.json"
    if path.exists():
        assert read(path) == json.loads(json.dumps(result))
    else:
        with path.open("x") as f:
            json.dump(result, f, sort_keys=True)
    print(json.dumps(result, indent=2))
