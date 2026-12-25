"""First conditional responses and same-life chains, from released events only."""

from collections import Counter, defaultdict
from pathlib import Path
import gzip, json
from experiments import mars_tech_stream_v31 as st, mars_edge_v31 as edge
from experiments.mars_tech_v31 import digest, load, publish, OUT, RESOURCES, TOOLS
from src.environments.mars_open_v17 import DIRECTIONS
from src.skills.mars_tech_v31 import change


def paths(ds, rules):
    trials = Counter()
    invalid = Counter()
    hits = Counter()
    first = defaultdict(dict)
    chains = []
    for life in ds:
        o = life["initial"]
        steps = life["offset"]
        human = set()
        route = []
        mine = []
        for record in life["records"]:
            d = record["d"]
            for ev in record["events"]:
                steps += 1
                a = ev["request"]
                b = ev["after"]
                dr = o["facing"]
                z = o["near"][dr]
                x, y = o["pos"]
                dx, dy = DIRECTIONS[dr]
                site = x + dx, y + dy
                if a == "place_stone" and b["near"][dr] == "stone" and z != "stone":
                    human.add(site)
                changes = change(o, b)
                if d["kind"] == "tech" and rules[d["tech"]].passes(o, b):
                    route.append([steps, d["tech"]])
                if a == "do":
                    for k, r in rules.items():
                        if r.family != "acquire" or z not in r.faces:
                            continue
                        if (
                            b["dead"]
                            or o["inventory"][r.item] >= 9
                            or b["pos"] != o["pos"]
                        ):
                            invalid[k] += 1
                            continue
                        status = (
                            "placed"
                            if site in human
                            else "ready" if r.applicable(o) else "missing"
                        )
                        label = r.item + "/" + status
                        trials[label] += 1
                        hit = changes.get(r.item, 0) > 0
                        hits[label] += int(hit)
                        first[r.item].setdefault(status, steps)
                        if hit and status == "ready":
                            mine.append([steps, r.item, d["kind"]])
                if b["near"][dr] != "stone":
                    human.discard(site)
                o = b
        assert steps == life["offset"] + life["steps"]
        chains.append(dict(life=life["j"], qualified=route, resources=mine))
    return dict(trials=trials, hits=hits, excluded=invalid, first=first, chains=chains)


def summaries(batch):
    meta = load(batch.OUT / "rows.json")
    skills = batch.restored()
    roots = []
    for i, x in enumerate(meta["rows"]):
        p = batch.OUT / f"{i}.gz"
        assert x["sha"] == digest(p)
        ds = json.loads(gzip.decompress(p.read_bytes()))
        r = paths(ds, skills.rules)
        assert [q["qualified"] for q in r["chains"]] == x["chains"]
        roots.append(r)
    result = {}
    for item in RESOURCES:
        result[item] = dict(
            both=sum(set(("missing", "ready")) <= set(r["first"][item]) for r in roots),
            earlier=sum(
                r["first"][item].get("missing", 99999)
                < r["first"][item].get("ready", -1)
                for r in roots
            ),
        )
        for label in ("missing", "ready", "placed"):
            key = item + "/" + label
            result[item][label] = [
                sum(r["hits"][key] for r in roots),
                sum(r["trials"][key] for r in roots),
                sum(r["hits"][key] > 0 for r in roots),
            ]
    return dict(sha=digest(batch.OUT / "rows.json"), roots=roots, table=result)


def analyze():
    return dict(
        source=digest(Path(__file__)), stream=summaries(st), scoped=summaries(edge)
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("assertions required")
    publish(OUT / "paths.json", analyze())
