"""Paired post-hoc probe interface check, separately versioned storage and replay."""

from pathlib import Path
from hashlib import sha256
from statistics import mean
import json, gzip, os, tempfile, time, sys
from src.algorithms.mars_probe_v231 import aligned, BoundOpen
from experiments.mars_ab_v23 import (
    B_ARMS,
    GROUPS,
    seeds,
    seed_world,
    LifeMars,
    LIMIT,
    SOURCE,
    effective,
    encode,
)
from experiments.audit_mars_ab_v23 import load, panels, exploration, publish, contrast
from experiments.diagnose_mars_ab_v23 import exact


def execute(folder, stage, i, arm):
    agent = BoundOpen(seeds(stage, i, "B", 0)[1], arm)
    budget = GROUPS[stage][2]
    j = 0
    while agent.steps < budget:
        ws, cs, ps = seeds(stage, i, "B", j)
        seed_world(ws)
        life = LifeMars(folder / str(j), ws, min(LIMIT, budget - agent.steps), True)
        agent.reset(j)
        agent.rng.seed(ps)
        obs = initial = life.observation()
        records = []
        offset = agent.steps
        while not life.done:
            before = obs
            d = agent.choose(obs, min(LIMIT - life.steps, budget - agent.steps))
            events = []
            while len(events) < len(d["actions"]) or obs["sleeping"]:
                a = "noop" if obs["sleeping"] else d["actions"][len(events)]
                if d["kind"] == "probe" and a == "do" and not aligned(j, obs, d):
                    assert events
                    d["aborted"] = True
                    break
                actual = effective(obs, a)
                obs = life.act(a)
                events.append(dict(request=a, action=actual, after=obs))
                if life.done:
                    break
            result = agent.update(before, d, events)
            records.append(dict(d=d, events=events, result=result))
        assert life.steps == agent.steps - offset and agent.steps <= budget
        yield dict(
            j=j,
            seeds=[ws, cs, ps],
            steps=life.steps,
            initial=initial,
            records=records,
            map_sha=life.initial,
            offset=offset,
            evidence=agent.evidence.history,
        )
        agent.evidence.history = []
        j += 1


def job(root, stage, i, arm, mode):
    assert __debug__ and os.environ["PYTHONHASHSEED"] == "0"
    assert arm in B_ARMS and mode in ("run", "repeat")
    base = root / "probe-v231" / stage / f"{i}-{arm}"
    base.mkdir(parents=True, exist_ok=True)
    marker = base / (mode + ".json")
    if marker.exists():
        return
    start = time.time()
    cpu = time.process_time()
    folder = Path(tempfile.mkdtemp(dir=base, prefix=mode + "-"))
    config = sha256(SOURCE.read_bytes()).hexdigest()
    rows = []
    old = load(base / "run.json") if mode == "repeat" else None
    for x in execute(folder, stage, i, arm):
        x.update(version="v23.1", root=i, arm=arm, stage=stage, config=config)
        raw = encode(x)
        f = str(x["j"]) + "/trace.json.gz"
        assert (
            sha256((folder / f).with_name("world.yaml").read_bytes()).hexdigest()
            == config
        )
        if old:
            data = base / old["directory"] / f
            assert gzip.decompress(data.read_bytes()) == raw
            assert (
                sha256(data.with_name("world.yaml").read_bytes()).hexdigest() == config
            )
        else:
            with (folder / f).open("xb") as w:
                w.write(gzip.compress(raw, compresslevel=1, mtime=0))
        rows.append([f, sha256(raw).hexdigest(), x["steps"]])
    assert not old or old["rows"] == rows
    publish(
        marker,
        dict(
            rows=rows,
            directory=folder.name,
            start=start,
            end=time.time(),
            cpu=time.process_time() - cpu,
        ),
    )
    print(mode, i, arm, len(rows), flush=True)


def score(root, stage, i):
    base = root / "probe-v231" / stage
    held = panels(root, stage, i, "B")
    out = {}
    maps = {}
    for arm in B_ARMS:
        path = base / f"{i}-{arm}"
        r = load(path / "run.json")
        assert r["rows"] == load(path / "repeat.json")["rows"]
        seq = []
        issued = aborted = 0
        for j, (f, sha, t) in enumerate(r["rows"]):
            raw = gzip.decompress((path / r["directory"] / f).read_bytes())
            assert sha256(raw).hexdigest() == sha
            d = json.loads(raw)
            assert (
                d["version"],
                d["stage"],
                d["root"],
                d["arm"],
                d["j"],
                d["steps"],
            ) == ("v23.1", stage, i, arm, j, t)
            assert d["seeds"] == list(seeds(stage, i, "B", j))
            assert maps.setdefault(j, d["map_sha"]) == d["map_sha"]
            o = d["initial"]
            for row in d["records"]:
                dec = row["d"]
                if dec["kind"] == "probe":
                    aborted += int(dec.get("aborted", False))
                for e in row["events"]:
                    if dec["kind"] == "probe" and e["request"] == "do":
                        assert aligned(j, o, dec)
                        issued += 1
                    o = e["after"]
            seq.append(d)
        budget = GROUPS[stage][2]
        out[arm] = dict(
            **exploration(seq, held, budget),
            **exact(seq, held, budget),
            issued=issued,
            aborted=aborted,
        )
    assert len(set(maps.values())) == len(maps)
    publish(base / f"audit-{i}.json", out)


def report(root, stage):
    base = root / "probe-v231" / stage
    docs = [load(base / f"audit-{i}.json") for i in range(GROUPS[stage][0])]
    stats = {}
    for arm in B_ARMS:
        stats[arm] = {
            k: mean(d[arm][k] for d in docs)
            for k in (
                "auc",
                "exact_auc",
                "visited",
                "deaths",
                "reused",
                "issued",
                "aborted",
                "stocked",
            )
        }
        stats[arm]["diff"] = contrast([d[arm]["auc"] - d["kecrl"]["auc"] for d in docs])
    publish(base / "summary.json", stats)
    print(
        "VERIFIED",
        stage,
        stats["kecrl"]["auc"],
        stats["reuse"]["auc"],
        stats["eer"]["auc"],
    )


if __name__ == "__main__":
    assert __debug__
    p, s, m = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
    if m == "score":
        score(p, s, int(sys.argv[4]))
    elif m == "report":
        report(p, s)
    else:
        job(p, s, int(sys.argv[4]), sys.argv[5], m)
