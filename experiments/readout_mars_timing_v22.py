"""Post-hoc diagnostic. No extra environment actions or input to the policy."""

from collections import Counter
from pathlib import Path
from statistics import mean
import sys, json
from experiments.audit_mars_timing_v22_aligned import ticks
from experiments.audit_mars_timing_v22 import ROOTS, TRAIN, LIVES, H, compare


def read(f):
    return json.loads(f.read_bytes())


def obs(d):
    return [d["initial"]] + [o for r in d["records"] for o in r["events"]]


def readout(root):
    count = Counter()
    training = Counter()
    forks = []
    changes = []
    for i in range(ROOTS):
        key = read(root / "replay" / str(i) / "key.json")
        h, e, f, w = [
            key["channels"].index(n) for n in ("health", "energy", "food", "drink")
        ]
        for j in range(TRAIN):
            lesson = read(root / "run" / str(i) / f"{j}-trial" / "trace.json")
            states = obs(lesson)
            for gate in lesson["gates"]:
                readings = states[gate["t"]]["values"]
                training[readings[e]] += 1
                training["full_health"] += int(readings[h] == 9)
            for o in states:
                if not o["terminal"] and not o["busy"] and o["values"][e] == 0:
                    training["zero"] += 1
                    training["sole"] += int(min(o["values"][f], o["values"][w]) > 0)
        for j in range(TRAIN, LIVES):
            a = read(root / "aligned" / str(i) / str(j) / "trace.json")
            b = read(root / "run" / str(i) / f"{j}-context" / "trace.json")
            p = read(root / "run" / str(i) / f"{j}-pooled" / "trace.json")
            x, y = obs(a), obs(b)
            assert ticks(p) == ticks(a) and obs(p) == x
            assert x[0]["values"][e] == 9
            count["alive_at_279"] += int(len(x) > 279 and not x[279]["terminal"])
            low = [o for o in x if o["values"][e] == 0 and not o["terminal"]]
            count["ever_empty"] += int(bool(low))
            count["empty_ticks"] += len(low)
            count["only_empty"] += sum(
                min(o["values"][f], o["values"][w]) > 0 and not o["busy"] for o in low
            )
            count["food_empty"] += int(
                any(not o["terminal"] and o["values"][f] == 0 for o in x)
            )
            count["drink_empty"] += int(
                any(not o["terminal"] and o["values"][w] == 0 for o in x)
            )
            for g in b["gates"]:
                if g["now"]:
                    v = y[g["t"]]["values"]
                    count["executed"] += 1
                    count["used_at_full_health"] += int(v[h] == y[0]["values"][h])
                    count["used_at_low_energy"] += int(v[e] <= 1)
            first = next((g for g in b["gates"] if g["now"]), None)
            if first is None:
                assert x == y and ticks(a) == ticks(b)
                continue
            t = first["t"]
            assert ticks(a)[:t] == ticks(b)[:t] and x[: t + 1] == y[: t + 1]
            assert any(g["t"] == t and g["spi"] == first["spi"] for g in a["gates"])
            later = compare(x[t], x[t + 1 : t + H + 1], first)
            now = first["result"]
            forks.append({k: now[k] - later[k] for k in now})
            changes.append(
                len(y) - len(x) - int(y[-1]["terminal"]) + int(x[-1]["terminal"])
            )
    print("training", dict(training))
    print(dict(count))
    print("first divergence", len(forks))
    if forks:
        for k in forks[0]:
            vals = [row[k] for row in forks]
            print(k, mean(vals), sum(v > 0 for v in vals), sum(v < 0 for v in vals))
        print("subsequent policy survival difference", mean(changes))


if __name__ == "__main__":
    readout(Path(sys.argv[1]))
