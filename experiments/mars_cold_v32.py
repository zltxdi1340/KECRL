"""Independent diagnostic, no loaded rules, donor actors or prepared inventories."""

import gzip, json, os, platform, random, sys, tempfile, time, types
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from experiments import icml_v30 as v
from experiments.icml_v30 import digest, load, publish, encode
from experiments.icml_v30_dev import execute as loop
from experiments.check_icml_v30 import LOCK
from experiments.mars_tech_stream_v31 import Slices
from src.algorithms.mars_marginal_v30 import Marginal, VALUE
from src.algorithms.mars_ab_v23 import site, shift
from src.skills.mars_cold_v32 import ColdSkills, RESOURCES, TOOLS
from src.knowledge.mars_tech_v31 import context
from src.environments.mars_open_v17 import SOURCE

ID = "mars-cold-v32-20261225"
OUT = Path("results") / ID
N = 24
BUDGET = 4200
ARMS = ("persistent", "random_target", "recent")
WORKERS = 24


def seeds(stage, i, j):
    assert 0 <= i < N and 0 <= j < 4200
    b = ("pilot", "open").index(stage) * 1000000 + i * 10000
    return 2138000000 + b + j, 350000000 + b, 360000000 + b + j


execute = types.FunctionType(
    loop.__code__, dict(loop.__globals__, seeds=seeds), "execute", loop.__defaults__
)


class Learner(Marginal):
    def __init__(self, seed, mode):
        if mode not in ARMS:
            raise ValueError("unknown policy")
        super().__init__(seed)
        self.mode = mode
        self.evidence = Slices()
        self.native = ColdSkills(seed, self.skills)
        assert len(self.native.templates.libraries) == 5
        assert all(
            not x.modules and not x.spis
            for x in self.native.templates.libraries.values()
        )

    def reset(self, j):
        super().reset(j)
        self.native.begin(j)

    def choose(self, o, left):
        self.evidence.select(o)
        return super().choose(o, left)

    def rank(self, hard, left):
        o = self._observation
        dr = o["facing"]
        z = o["near"][dr]
        dst = site(self.j, shift(tuple(o["pos"]), dr))
        base = dict(direction=dr, tile=z, dst=list(dst))
        options = []
        for k, act, h, r in self.native.menu(o):
            rank = r if self.mode == "recent" else h
            choice = dict(
                **base, kind="tech_try", tech=k, actions=[act], score=rank[-1]
            )
            options.append(choice)
            hard.append(choice)
            self.menu.setdefault("technology", []).append([k, *h, *r])
        for kind, k, r in self.native.executable(o):
            if r.action == "do" and ("do", dst, z) in self.evidence.seen:
                continue
            field = "place/" + r.item if r.family == "place" else r.item
            n = self.native.responses.count[context(o, r.action), field]
            score = 2.0 if kind == "tech_check" else VALUE * 2 / (2 + n)
            hard[:] = [
                x
                for x in hard
                if not (x["kind"] == "probe" and x["actions"] == [r.action])
            ]
            offer = dict(
                **base, kind=kind, tech=k, actions=[r.action], ref=r.ref, score=score
            )
            if kind == "tech_use":
                offer["module"] = self.native.qualified[k].resolve(k, o).module_id
            hard.append(offer)
        state = self.rng.getstate()
        winner = super().rank(hard, left)
        if winner["kind"] == "tech_try":
            self.menu["proposed"] = winner["tech"]
            # Same state, same options and same random tie draw, erase only
            # previous lives' scoring evidence on named technology attempts.
            other = {row[0]: row[-1] for row in self.menu["technology"]}
            scores = [
                other[x["tech"]] if x["kind"] == "tech_try" else x["score"]
                for x in hard
            ]
            alt = random.Random(0)
            alt.setstate(state)
            best = max(scores)
            shadow = alt.choice([x for x, u in zip(hard, scores) if u == best])
            self.menu["shadow"] = shadow.get("tech", shadow["kind"])
            if self.mode == "random_target":
                winner = random.Random(f"cold/{self.coin_seed}/{self.steps}").choice(
                    options
                )
        return winner

    def update(self, before, d, events):
        a = before
        for j, e in enumerate(events, 1):
            self.native.observe(self.steps + j, d, a, e["request"], e["after"])
            a = e["after"]
        return super().update(before, d, events)


def collect(stage, i, m):
    a = Learner(seeds(stage, i, 0)[1], m)
    budget = 840 if stage == "pilot" else BUDGET
    with tempfile.TemporaryDirectory(dir="tmp") as tmp:
        ds = list(execute(Path(tmp), stage, i, a, budget))
    assert a.steps == sum(x["steps"] for x in ds) == budget
    assert all(
        not any(d["initial"]["inventory"][k] for k in (*RESOURCES, *TOOLS)) for d in ds
    )
    return dict(
        lives=ds, skills=a.native.events, observations=len(a.native.responses.rows)
    )


def files():
    assert __debug__ and v.confirm() == LOCK
    paths = [
        Path(__file__),
        Path("src/skills/mars_cold_v32.py"),
        Path("src/skills/mars_tech_v31.py"),
        Path("src/knowledge/mars_tech_v31.py"),
        Path("experiments/mars_tech_stream_v31.py"),
        Path("experiments/icml_v30_dev.py"),
        Path("src/skills/models.py"),
        SOURCE,
    ]
    return {str(p): digest(p) for p in paths}


def job(task):
    stage, i, m = task
    start = time.monotonic()
    data = collect(stage, i, m)
    raw = encode(data)
    path = OUT / stage / f"{i}-{m}.gz"
    if not path.exists():
        with tempfile.NamedTemporaryFile(dir=path.parent) as fp:
            fp.write(gzip.compress(raw, mtime=0, compresslevel=2))
            fp.flush()
            os.link(fp.name, path)
    assert gzip.decompress(path.read_bytes()) == raw
    print(stage, i, m, round(time.monotonic() - start, 2), flush=True)
    return dict(
        sha=digest(path), maps=[l["map_sha"] for l in data["lives"]], i=i, arm=m
    )


def excluded():
    old = v.exclusions()
    for r in load(v.OUT / "pilot.json")["rows"]:
        old.update(r["maps"])
    for p in [v.OUT, Path("results/mars-v30-causal-20261225")]:
        for f in ("online.json", "panel.json"):
            old.update(load(p / f)["maps"])
    # This metadata-only exclusion check runs in the parent after all workers exit.
    root = Path("results/mars-tech-v31-20261225")
    for d in ("stream", "scoped"):
        for row in load(root / d / "rows.json")["rows"]:
            old.update(row["maps"])
    for f in ["discover", "qualify", "transfer", "scoped/pairs"]:
        old.update(row["map_sha"] for row in load(root / (f + ".json"))["rows"])
    return old


def run(stage):
    if stage not in ("pilot", "open"):
        raise ValueError(stage)
    n = 2 if stage == "pilot" else N
    folder = OUT / stage
    folder.mkdir(exist_ok=True, parents=True)
    f = files()
    if stage == "open":
        assert load(OUT / "pilot" / "design.json")["files"] == f
        for p in (
            Path("docs") / ID / "protocol.md",
            Path("experiments/check_mars_cold_v32.py"),
            OUT / "pilot" / "gate.json",
            Path("tests/test_mars_cold_v32.py"),
        ):
            f[str(p)] = digest(p)
    publish(
        folder / "design.json",
        dict(
            files=f,
            n=n,
            arms=list(ARMS),
            budget=840 if stage == "pilot" else BUDGET,
            python=sys.executable,
            version=sys.version,
            workers=WORKERS,
            device="cpu",
            optimizer=None,
            host=platform.node(),
        ),
    )
    with ProcessPoolExecutor(min(WORKERS, n * len(ARMS))) as pool:
        rows = list(pool.map(job, [(stage, i, m) for i in range(n) for m in ARMS]))
    known = excluded()
    if stage == "open":
        known.update(load(OUT / "pilot" / "gate.json")["maps"])
    maps = {}
    for r in rows:
        for j, h in enumerate(r["maps"]):
            assert maps.setdefault((r["i"], j), h) == h
    assert len(maps) == len(set(maps.values())) and known.isdisjoint(maps.values())
    assert all(digest(Path(p)) == h for p, h in f.items())
    publish(
        folder / "gate.json",
        dict(
            design=digest(folder / "design.json"), rows=rows, maps=sorted(maps.values())
        ),
    )
    print("OK", stage, len(maps))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("assertions required")
    run(sys.argv[1])
