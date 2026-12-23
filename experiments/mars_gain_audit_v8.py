"""Reconstruct local information and paired forecast errors from the receipts."""

from collections import Counter, defaultdict
from hashlib import sha256
import json, sys
from math import log2
from pathlib import Path
from statistics import mean
from experiments.mars_gain_v8 import STAGES, crossfit, predict_tests, PRIOR, probe


def read(path):
    return json.loads(path.read_text())


def audit(pair, seed, m, given, ledger):
    assert pair["seed"] == seed and pair["retained"] == m
    a, b = pair["control"], pair["trial"]
    assert a["actions"] == b["actions"]
    for r in (a, b):
        actions = r["actions"]
        stocks = r["stocks"]
        assert 1 <= len(actions) == len(stocks) <= 5
        ledger["steps"] += len(actions)
        ledger["episodes"] += 1
        ready = given or any(x[0] for x in stocks)
        assert r["attempted"] == ready
        assert r["crafted"] == bool(stocks[-1][2])
        if ready:
            assert actions[-1] == "make_wood_pickaxe"
            assert len(actions) == 1 if given else stocks[-2][0] == 1
        else:
            assert len(actions) == 4 and not r["crafted"]
    assert a["attempted"] == b["attempted"] == a["crafted"]
    if not a["attempted"]:
        assert a["stocks"] == b["stocks"]
        return None
    assert a["stocks"][:-1] == b["stocks"][:-1]
    return b["crafted"]


def support(hypotheses, m, y):
    if y is None:
        return hypotheses
    kept = [h for h in hypotheses if ((h | m) == m) == y]
    assert kept
    return kept


def analyze(folder, pilot):
    f = folder / "forecasts.json"
    digest = sha256(f.read_bytes()).hexdigest()
    pred = read(f)
    groups = {k: v["group"] for k, v in read(pilot / "records.json").items()}
    expected = crossfit(read(pilot / "summary.json")["rates"], groups)
    counts = Counter()
    errors = defaultdict(lambda: defaultdict(list))
    per = {}
    preferences = Counter()
    for j, k in enumerate(sorted(pred)):
        row = pred[k]
        assert row["access"] == expected[k] and row["group"] == groups[k]
        panel = read(folder / f"pairs-{k}.json")
        assert digest == panel["forecast_digest"]
        beliefs = {}
        for m in (1, 2):
            h = row["history"][str(m)]
            y = audit(h["raw"], 992100000 + 10 * j + m, m, True, counts)
            hyps = support(range(4), m, y)
            beliefs[m] = hyps
            assert len(hyps) == 2 and h["posterior"] == [
                0.5 * int(i in hyps) for i in range(4)
            ]
            for s, access in row["access"].items():
                scores = h["forecasts"][s]
                assert scores == predict_tests(probe(m).conditional(PRIOR, y), access)
                repeat = scores[str(m)]["conditional"]["expected_bits"]
                fresh = scores[str(3 - m)]["conditional"]["expected_bits"]
                assert repeat == 0 and fresh == access["conditional"]
                preferences["strict" if fresh > repeat else "tie"] += 1
        gains = {}
        for stage in ["0", "4", "16", "64", "manual"]:
            rows = panel["rows"][stage]
            assert len(rows) == 16
            samples = []
            for i, arms in enumerate(rows):
                assert len(arms) == 2
                outcomes = [
                    audit(arm, 992000000 + 1000 * j + i, m, False, counts)
                    for m, arm in enumerate(arms, 1)
                ]
                realized = []
                for m, history in beliefs.items():
                    same = support(history, m, outcomes[m - 1])
                    assert same == history
                    updated = support(history, 3 - m, outcomes[2 - m])
                    realized.append(log2(len(history) / len(updated)))
                assert realized[0] == realized[1]
                samples.append(realized[0])
            gains[stage] = samples
        per[k] = dict(
            group=groups[k], means={a: mean(v) for a, v in gains.items()}, error={}
        )
        for stage in ("0", "4", "16"):
            delta = mean(gains["64"]) - mean(gains[stage])
            table = row["history"]["1"]["forecasts"][stage]["2"]
            for model, score in table.items():
                err = abs(score["extra_bits"] - delta)
                group = errors[stage + "/" + model]
                group["mae"].append(err)
                group["brier"].append(
                    mean((score["valid"] - y) ** 2 for y in gains["64"])
                )
                group["predicted"].append(score["extra_bits"])
                group["observed"].append(delta)
                per[k]["error"][stage + "/" + model] = err
    assert len(per) == 16 and counts["episodes"] == 5184
    metrics = {n: {a: mean(v) for a, v in z.items()} for n, z in errors.items()}
    by_group = {}
    for g in sorted(set(groups.values())):
        by_group[g] = {
            m: mean(
                row["error"]["16/" + m] for row in per.values() if row["group"] == g
            )
            for m in ("conditional", "pooled", "hold")
        }
    return dict(
        ledger=counts,
        preferences=preferences,
        metrics=metrics,
        groups=by_group,
        streams=per,
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    result = analyze(*map(Path, sys.argv[1:3]))
    path = Path(sys.argv[3])
    if path.exists():
        assert result == read(path)
    else:
        with path.open("x") as output:
            json.dump(result, output, sort_keys=True)
    print(result["ledger"], result["preferences"])
    for k, v in result["metrics"].items():
        print(
            k, *[round(v[key], 5) for key in ("mae", "brier", "predicted", "observed")]
        )
