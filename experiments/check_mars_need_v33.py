"""Recover the v33 readouts directly from version-bound public event records."""

from collections import Counter
from pathlib import Path
import json
from hashlib import sha256

ROOT = Path("results/mars-need-v33-20261225")


def read(name, expected):
    data = (ROOT / name).read_bytes()
    assert sha256(data).hexdigest() == expected
    return json.loads(data)


def report():
    assert __debug__
    a = read(
        "audit.json", "f314e9721492b211af34e74df31d4832ff87375de6760dd2c4b4aa00aa9e0509"
    )
    q = read(
        "qualified.json",
        "9f5caa915de46db9555dcffa9375b1333d89d947d024dab25c0e20ef032bf8c0",
    )
    r = read(
        "rollout.json",
        "2d391d376dc851dcea5c10f07c00e108487f0bd9a91eb7cf8796bbd4ec3c8564",
    )
    selected = [x for x in a["rows"] if x["snapshot"]]
    assert len(a["rows"]) == 24 and len(selected) == 9
    cnt = Counter()
    for x, y, z in zip(selected, q["rows"], r["rows"], strict=True):
        assert x["i"] == y["i"] == z["i"]
        for panel in (x["experiment"], y):
            gaps = []
            for group in ("iron", "stone"):
                for case in ("iron", "stone"):
                    prices = panel["scores"][group][case]["menu"]
                    gaps.append(
                        prices["manufacture/stone_pickaxe"][-1]
                        - prices["manufacture/stone_sword"][-1]
                    )
            cnt["scores_unchanged"] += len(set(gaps)) == 1
        control = x["experiment"]["control"]
        cnt["responsive"] += (
            control["manufacture/stone_pickaxe"]["gap"]
            < control["manufacture/stone_sword"]["gap"]
        )
        calls = y["calls"]
        assert len({e["event"]["j"] for e in calls}) == 3
        for e in calls:
            assert e["event"]["ok"]
            matched = (
                e["free"].get("tech") == "acquire/iron"
                and e["free"]["kind"] == e["issued"]["kind"]
            )
            cnt["voluntary_" + e["issued"]["kind"]] += int(matched)
        for trial in y["trials"]:
            if "after" in trial:
                b = trial["b"]["inventory"]
                assert b["stone_pickaxe"] + b["stone_sword"] == 1
                kind = "pick" if b["stone_pickaxe"] else "sword"
                cnt[kind + "_iron"] += trial["after"]["inventory"]["iron"] > b["iron"]
        for case in ("iron", "stone"):
            histories = []
            for group in ("iron", "stone"):
                trace = z["groups"][group][case]
                before = trace["initial"]
                events = []
                first = None
                for record in trace["records"]:
                    for e in record["events"]:
                        obs = e["after"]
                        events.append((e["request"], obs))
                        if not first:
                            for k in ("stone_pickaxe", "stone_sword"):
                                if obs["inventory"][k] > before["inventory"][k]:
                                    first = k
                        if obs["inventory"]["iron"] > before["inventory"]["iron"]:
                            cnt[case + "_" + group + "_" + record["d"]["kind"]] += 1
                        before = obs
                cnt[case + "_" + group + "_" + str(first)] += 1
                assert len(events) == 32
                histories.append(events)
            cnt["matched_" + case] += histories[0] == histories[1]

        def first_tool(face):
            return min(
                z["groups"]["iron"][face]["made"],
                key=z["groups"]["iron"][face]["made"].get,
            )

        if first_tool("iron") != first_tool("stone"):
            cnt["changed_to_" + first_tool("iron")] += 1
    return dict(cnt)


if __name__ == "__main__":
    print(json.dumps(report(), sort_keys=True))
