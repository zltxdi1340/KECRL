"""Read-only receipt checks for the 2026-12-21 development run. Standard library only."""

from collections import Counter
from hashlib import sha256
from pathlib import Path
import json
import sys

from experiments.mars_choice_analysis_v1 import analyze
from experiments.mars_choice_boundary_v1 import replay


def read(p):
    return json.loads(p.read_text())


def verify(root):
    if not __debug__:
        raise RuntimeError("Run without optimization to enable receipt checks")
    warp = read(root / "warp-final.json")
    assert warp == read(root / "warp.json")
    assert warp["trials"][0] == warp["trials"][1] and warp["steps"] == 256
    assert len(warp["displacement"]) == 8
    for i, (x, y, z) in enumerate(warp["displacement"]):
        assert x == z == 0 and (abs(y - 4 / 3) < 0.001 if i < 4 else y == 0)
    native = read(root / "preflight" / "records.json")
    assert len(native) == 8
    dev = root / "dev1"
    for name, (x, y) in native.items():
        assert x == y
        for folder in ("dev1", "preflight", "boundary2"):
            assert (
                sha256((root / folder / name / "world.yaml").read_bytes()).hexdigest()
                == x["config"]
            )
    summary = analyze(dev)
    assert json.loads(json.dumps(summary)) == read(dev / "summary.json")
    assert replay(dev) == read(root / "boundary2" / "replay.json")
    tr = read(dev / "train.json")
    roots = set(range(2101, 2105))
    assert {(r["root"], r["skill"]) for r in tr} == {
        (r, k) for r in roots for k in range(2)
    }
    seeds = []
    for r in tr:
        fn = dev / f"{r['root']}-{r['skill']}.pt"
        assert r["sha"] == sha256(fn.read_bytes()).hexdigest()
        for phase in ["support", "qualification"]:
            seeds.extend(s["seed"] for s in r[phase])
    waves = read(dev / "evaluation.json")
    expected = set(native) - set(read(dev / "extra.json"))
    assert len(expected) == 4 and len(read(dev / "calibration.json")) == 32
    assert Counter((w["root"], w["world"]) for w in waves) == Counter(
        {(r, n): 24 for n in expected for r in roots}
    )
    assert len({w["options"]["coal"]["trained"]["frame"] for w in waves}) == 96
    for w in waves:
        seeds.extend(range(w["seed"], w["seed"] + 5))
        for options in w["options"].values():
            assert all(run["seed"] == w["seed"] + 1 for run in options.values())
    assert len(seeds) == len(set(seeds)) == 2624
    sand = read(root / "boundary2" / "sand.json")
    assert len(sand) == 32 and len({s["seed"] for s in sand}) == 32
    assert Counter(s["world"] for s in sand) == Counter({n: 4 for n in native})
    counts = Counter()
    for s in sand:
        for tool, delta in s["delta"].items():
            if "invalid" in delta:
                assert (s["world"], tool) == ("world_terr_ach", "iron_pickaxe")
                counts["invalid"] += 1
            else:
                counts["valid"] += 1
                counts[tool] += delta.get("sapling", 0)
    assert counts == Counter(
        invalid=4, valid=92, wood_pickaxe=8, iron_pickaxe=4, none=4
    )
    steps = sum(summary["costs"].values()) + sum(
        len(x) * 4 for x in read(dev / "extra.json").values()
    )
    print(
        "Receipt verified. Mars dev1 env steps:",
        steps,
        "Adam updates:",
        sum(r["updates"] for r in tr),
    )
    print("Post hoc controls:", dict(counts))


if __name__ == "__main__":
    verify(Path(sys.argv[1]))
