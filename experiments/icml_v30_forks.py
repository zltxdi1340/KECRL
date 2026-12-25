"""Counterfactual prefixes from development only. No panel access."""

from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import tempfile
from experiments import icml_v30_dev as dev
from experiments.icml_v30_dev import (
    Inspect,
    execute,
    validate,
    audit_moves,
    digest,
    encode,
    publish,
    OUT,
    N,
    read,
    save,
    v,
)

H = 420
FORKS = ("now", "defer", "alternative", "direct")
STRATA = ("accepted", "declined")


def records(ds):
    t = 0
    for l in ds:
        before = l["initial"]
        for r in l["records"]:
            yield t, l, before, r
            before = r["events"][-1]["after"]
            t += len(r["events"])


def anchors(ds):
    res = {}
    for t, _, o, r in records(ds):
        h = r["menu"]["hard"]
        d = r["d"]
        if t + H > 4200 or d["kind"] in ("care", "check"):
            continue
        opts = [x for x in h if x[0] == "practice"]
        if not opts:
            continue
        if d["kind"] == "practice":
            key = "accepted"
            dr, f = d["direction"], d["family"]
        else:
            key = "declined"
            _, dr, f, _ = max(opts, key=lambda x: x[3])
        pair = {x[2]: x[3] for x in opts if x[1] == dr}
        if len(pair) != 2:
            continue
        res.setdefault(
            key,
            dict(
                t=t,
                tile=o["near"][dr],
                direction=dr,
                family=f,
                score=pair[f],
                other=next(a for b, a in pair.items() if b != f),
                outside=max([0.0] + [x[3] for x in h if x[0] != "practice"]),
            ),
        )
    return res


def prefix(ds, t):
    h = sha256()
    for s, l, o, r in records(ds):
        if s > t:
            break
        if s == l["offset"]:
            h.update(encode([l["map_sha"], l["seeds"], l["initial"]]))
        if s == t:
            h.update(encode([s, o, r["menu"]]))
            return h.hexdigest()
        h.update(encode(r))
    raise ValueError("anchor absent")


class Branch(Inspect):
    def __init__(self, i, a, m):
        super().__init__(i, "u")
        self.a, self.m = a, m

    def rank(self, hard, left):
        a, m = self.a, self.m
        if self.steps < a["t"]:
            return super().rank(hard, left)
        if self.steps > a["t"] and m in ("defer", "direct"):
            hard[:] = [x for x in hard if not self.block(x)]
        chosen = super().rank(hard, left)
        if self.steps == a["t"]:
            if m in ("now", "alternative"):
                return next(
                    x
                    for x in hard
                    if x["kind"] == "practice"
                    and x["direction"] == a["direction"]
                    and (x["family"] == a["family"]) == (m == "now")
                )
            if self.block(chosen):
                pool = [x for x in hard if not self.block(x) and x["score"] > 0]
                if not pool:
                    return dict(kind="wait", actions=["noop"])
                high = max(x["score"] for x in pool)
                return self.rng.choice([x for x in pool if x["score"] == high])
        return chosen

    def block(self, x):
        if self.m == "direct":
            return x["kind"] in ("practice", "reuse", "check")
        return (
            x["kind"] == "practice"
            and x["tile"] == self.a["tile"]
            and x["family"] == self.a["family"]
        )


def fork(task):
    i, key, m = task
    base = read(i, "u")
    a = anchors(base).get(key)
    if a is None:
        return
    t = a["t"]
    ds = []
    with tempfile.TemporaryDirectory(dir="tmp") as folder:
        for l in execute(Path(folder), "diagnosis", i, Branch(i, a, m)):
            ds.append(l)
            end = l["offset"] + l["steps"]
            if end >= t + H:
                break
    assert prefix(ds, t) == prefix(base, t)
    if key == "accepted" and m == "now":
        assert encode(ds) == encode(base[: len(ds)])
    validate(ds, {}, end)
    audit_moves(ds, {}, "full")
    name = key + "-" + m
    save(i, name, ds)
    publish(OUT / f"{i}-{name}.anchor", dict(**a, prefix=prefix(ds, t)))
    print(i, name, t, end, flush=True)


if __name__ == "__main__":
    v.check_lock()
    assert dev.load(OUT / "design.json")["code"] == digest(Path(dev.__file__))
    publish(
        OUT / "branch.json",
        dict(h=H, code=digest(Path(__file__)), forks=FORKS, strata=STRATA),
    )
    with ProcessPoolExecutor(24) as pool:
        list(
            pool.map(fork, [(i, k, m) for k in STRATA for m in FORKS for i in range(N)])
        )
