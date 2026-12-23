"""Post-hoc paired replay. Only early feedback is exposed to the decision rule."""

import sys, json
from collections import Counter
from pathlib import Path
from hashlib import sha256


def read(p):
    return json.loads(p.read_bytes())


def pick(old, counts, feedback):
    scores = {"pause": 0.0}
    for t, n in counts.items():
        assert 1 <= n <= 5
        if t == old:
            q, d, base = 1.0, 0.0, 0
        else:
            base = 15
            if feedback is None:
                q, d = (3 / 4) ** 3, 0.25
            else:
                first = feedback[t]
                assert len(first) == 3 and all(type(x) is bool for x in first)
                f = first.count(False)
                q, d = (2 / 3) ** f, f / 9
        assert base + 3 * n <= 30
        scores[t] = q * n * (0.9182958340544896 - 0.045 * 3) + 0.4 * d - 0.045 * base
    win = min(scores, key=lambda t: (-scores[t], t != "pause", t))
    return win, scores


def extract(folder):
    c = read(folder / "choice/records.json")
    e = read(folder / "execution/records.json")
    rows = []
    for r, root in enumerate(c["roots"]):
        early = {
            t: [x["hit"] for x in s["learning"]["practice"][:3]]
            for t, s in e[r].items()
            if s["learning"]
        }
        assert len(early) == 2
        old = root["roles"][0]
        for j, row in enumerate(root["rows"]):
            sizes = {t: len(opt["questions"]) for t, opt in row["options"].items()}
            blind, _ = pick(old, sizes, None)
            aware, expected = pick(old, sizes, early)
            rows.append(
                dict(
                    root=r,
                    case=j,
                    early=early,
                    old=old,
                    sizes=sizes,
                    blind=blind,
                    aware=aware,
                    expected=expected,
                )
            )
    return rows


def outcome(target, row, record):
    old = row["old"]
    steps = 6
    pairs = passed = trained = 0
    d = 0.0
    if target != "pause":
        branch = record[target]
        if target != old:
            trained = 1
            steps += 15
            run = branch["learning"]
            checks = run["checks"]
            practice = run["practice"]
            assert [x["context"] for x in practice[:3]] == [
                x["context"] for x in practice[3:]
            ]
            assert len(set(x["context"] for x in practice[:3])) == 3
            after = sum(x["hit"] for x in checks) / 12
            d = after - sum(x["hit"] for x in practice[3:]) / 3
            passed = int(after == 1)
            assert passed == int(run["module"] is not None)
        if target == old or passed:
            assert len(branch["probes"]) == 6 and all(
                p["trial"] and len(p["trial_steps"]) == 2
                for p in branch["probes"].values()
            )
            pairs = row["sizes"][target]
            steps += 3 * pairs
    assert steps <= 36
    return dict(
        steps=steps,
        pairs=pairs,
        trained=trained,
        passed=passed,
        expected=row["expected"][target] - 0.045 * 6,
        value=pairs * 0.9182958340544896 + 0.4 * d - 0.045 * steps,
    )


def score(folder, rows):
    assert len(rows) == 96 and rows == extract(folder)
    actual = read(folder / "execution/records.json")
    total = {"aware": Counter(), "blind": Counter()}
    roots = Counter()
    changes = Counter()
    results = []
    for row in rows:
        r = row["root"]
        outcomes = {}

        def mode(t):
            return (
                "pause" if t == "pause" else "reuse" if t == row["old"] else "develop"
            )

        for tag in total:
            result = outcome(row[tag], row, actual[r])
            total[tag].update(result)
            total[tag][mode(row[tag])] += 1
            outcomes[tag] = result
        if row["aware"] != row["blind"]:
            changes[mode(row["blind"]) + " to " + mode(row["aware"])] += 1
        roots[str(r)] += outcomes["aware"]["value"] - outcomes["blind"]["value"]
        results.append(outcomes)
    return dict(
        summary=dict(total=total, changes=changes, root_difference=roots),
        results=results,
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    folder = Path(sys.argv[1])
    if len(sys.argv) == 3:
        obj = extract(folder)
    elif len(sys.argv) == 5:
        raw = Path(sys.argv[3]).read_bytes()
        if sha256(raw).hexdigest() != sys.argv[4]:
            raise ValueError("unbound choices")
        obj = score(folder, json.loads(raw))
        print(json.dumps(obj["summary"], indent=2))
    else:
        raise ValueError("folder dest [locked_choices digest]")
    dest = Path(sys.argv[2])
    if dest.exists():
        assert read(dest) == json.loads(json.dumps(obj))
    else:
        with dest.open("x") as f:
            json.dump(obj, f, sort_keys=True)
