"""Integration harness: eligible qualified native actions in an open four-cell menu."""

from concurrent.futures import ProcessPoolExecutor
from collections import Counter, defaultdict
from pathlib import Path
import gzip, os, tempfile, time, types, sys
from experiments import mars_tech_v31 as lab
from experiments.icml_v30 import encode, load, publish, digest
from experiments.icml_v30_dev import execute as original_execute
from src.algorithms.mars_marginal_v30 import Marginal, VALUE
from src.algorithms.mars_ab_v23 import Evidence, site, shift
from src.knowledge.mars_tech_v31 import ConditionalEvidence, context
from src.skills.mars_tech_v31 import TOOLS, STATIONS, change
from src.skills.mars_open_v17 import Skills

OUT = lab.OUT / "stream"
N = 12
BUDGET = 4200


def seeds(stage, i, j):
    assert stage == "open" and 0 <= i < N and 0 <= j < 4200
    return 2136500000 + i * 10000 + j, 310000000 + i, 320000000 + i * 10000 + j


execute = types.FunctionType(
    original_execute.__code__,
    dict(original_execute.__globals__, seeds=seeds),
    "execute",
    original_execute.__defaults__,
)


def restored():
    summary = load(lab.OUT / "lab.json")
    assert all(digest(lab.OUT / k) == v for k, v in summary["files"].items())
    assert load(lab.OUT / "design.json")["files"] == lab.control()
    s, _ = lab.fit(load(lab.OUT / "discover.json")["rows"])
    assert encode(lab.inventory(s)) == encode(load(lab.OUT / "frozen.json")["rules"])
    modules = lab.register(s, load(lab.OUT / "qualify.json")["rows"])
    assert encode(modules) == encode(load(lab.OUT / "modules.json")["modules"])
    return s


class Slices(Evidence):
    """Project do observations to their current tool/station context only."""

    def __init__(self):
        super().__init__()
        self.active = None
        self.snapshots = {}

    def select(self, o):
        key = (
            tuple(k for k in TOOLS if o["inventory"][k] > 0),
            tuple(sorted(set(o["near"].values()) & set(STATIONS))),
        )
        if key == self.active:
            return
        if self.active is not None:
            self.snapshots[self.active] = (
                {k: n for k, n in self.count.items() if k[0] == "do"},
                {k: n for k, n in self.hits.items() if k[0] == "do"},
                {k for k in self.seen if k[0] == "do"},
            )
        n, h, s = self.snapshots.get(key, ({}, {}, set()))
        self.count = Counter(
            {k: v for k, v in self.count.items() if k[0] == "move"} | n
        )
        self.hits = Counter({k: v for k, v in self.hits.items() if k[0] == "move"} | h)
        self.seen = {k for k in self.seen if k[0] == "move"} | s
        self.active = key


class OpenMenu(Marginal):
    def __init__(self, seed, tech):
        super().__init__(seed)
        self.tech = tech
        self.tech.movement = self.skills
        self.evidence = Slices()
        self.responses = ConditionalEvidence()

    def choose(self, o, left):
        self.evidence.select(o)
        return super().choose(o, left)

    def rank(self, hard, left):
        o = self._observation
        dr = o["facing"]
        z = o["near"][dr]
        dst = site(self.j, shift(tuple(o["pos"]), dr))
        for key, action in self.tech.offers(o).items():
            r = self.tech.rules[key]
            if r.family == "manufacture" and o["inventory"][r.item]:
                continue
            if r.family == "place" and r.item in o["near"].values():
                continue
            if action == "do" and ("do", dst, z) in self.evidence.seen:
                continue
            measure = "place/" + r.item if r.family == "place" else r.item
            n = self.responses.count[context(o, action), measure]
            hard[:] = [
                x
                for x in hard
                if not (x["kind"] == "probe" and x["actions"] == [action])
            ]
            hard.append(
                dict(
                    kind="tech",
                    tech=key,
                    ref=r.ref,
                    actions=[action],
                    score=VALUE * 2 / (2 + n),
                    direction=dr,
                    tile=z,
                    dst=list(dst),
                )
            )
        return super().rank(hard, left)

    def update(self, before, d, events):
        o = before
        for j, e in enumerate(events, 1):
            a = e["request"]
            if a == "do" or a.startswith(("make_", "place_")):
                self.responses.add(f"{self.j}/{self.steps+j}", o, a, e["after"])
            o = e["after"]
        return super().update(before, d, events)


def check_stream(ds, tech, i):
    tally = Counter()
    passed = Counter()
    positive = Counter()
    other = Counter()
    costs = Counter()
    lives = []
    paid = 0
    for j, l in enumerate(ds):
        o = l["initial"]
        assert (
            l["j"] == j
            and l["seeds"] == list(seeds("open", i, j))
            and l["offset"] == paid
        )
        assert not any(o["inventory"][k] for k in (*lab.TOOLS, *lab.RESOURCES))
        successes = []
        for r in l["records"]:
            d = r["d"]
            for e in r["events"]:
                a, b = e["request"], e["after"]
                paid += 1
                costs[d["kind"]] += 1
                if d["kind"] == "tech":
                    key = d["tech"]
                    rule = tech.rules[key]
                    assert (
                        len(r["events"]) == 1
                        and tech.resolve(key, o).policy_ref == rule.ref == d["ref"]
                    )
                    assert rule.action == a and d["actions"] == [a]
                    tally[key] += 1
                    if rule.passes(o, b):
                        passed[key] += 1
                        successes.append([paid, key])
                for item, n in change(o, b).items():
                    if n > 0:
                        positive[item] += n
                        if d["kind"] != "tech":
                            other[item] += n
                o = b
        assert paid - l["offset"] == l["steps"] <= 420
        lives.append(successes)
    assert paid == BUDGET == sum(costs.values())
    return dict(
        steps=paid,
        lives=len(ds),
        costs=costs,
        uses=tally,
        passed=passed,
        positive=positive,
        other=other,
        chains=lives,
    )


def job(i):
    start = time.monotonic()
    tech = restored()
    actor = OpenMenu(seeds("open", i, 0)[1], tech)
    with tempfile.TemporaryDirectory(dir="tmp") as folder:
        ds = list(execute(Path(folder), "open", i, actor, BUDGET))
        stats = check_stream(ds, tech, i)
        stats["responses"] = len(actor.responses.rows)
        p = OUT / f"{i}.gz"
        raw = encode(ds)
        if not p.exists():
            with tempfile.NamedTemporaryFile(dir=OUT) as f:
                f.write(gzip.compress(raw, mtime=0, compresslevel=2))
                f.flush()
                os.link(f.name, p)
        assert gzip.decompress(p.read_bytes()) == raw
        print(i, round(time.monotonic() - start, 2), flush=True)
        return dict(maps=[l["map_sha"] for l in ds], sha=digest(p), **stats)


def bindings():
    return {
        str(p): digest(p)
        for p in (
            Path(__file__),
            Path("docs") / lab.ID / "stream.md",
            lab.OUT / "lab.json",
        )
    }


def run():
    OUT.mkdir(parents=True, exist_ok=True)
    files = bindings()
    publish(
        OUT / "design.json",
        dict(
            files=files,
            python=sys.executable,
            version=sys.version,
            workers=N,
            steps=BUDGET,
            device="CPU",
            optimizer=None,
        ),
    )
    with ProcessPoolExecutor(N) as pool:
        rows = list(pool.map(job, range(N)))
    known = lab.excluded()
    for name in ("discover", "qualify", "transfer"):
        lab.audit_maps(load(lab.OUT / (name + ".json"))["rows"], known)
    maps = [m for r in rows for m in r["maps"]]
    assert len(set(maps)) == len(maps) and known.isdisjoint(maps)
    assert files == bindings()
    publish(OUT / "rows.json", dict(rows=rows, design=digest(OUT / "design.json")))
    print("OK", len(maps))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("assertions required")
    run()
