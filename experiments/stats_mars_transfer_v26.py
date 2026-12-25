"""Paired root inference with separate action and inherited-readout effects."""

from collections import Counter, defaultdict
from statistics import mean
import sys
from experiments.stats_mars_icml_v25 import contrast, holm
from experiments.audit_mars_transfer_v26 import (
    ROOT,
    MARS,
    CRAFT,
    ARMS,
    STAGES,
    Transfer,
    base,
    load,
    publish,
    digest,
    seeds,
    verify,
    b_score,
    shift,
    KEY,
    PANELS,
    LIMIT,
)
from src.algorithms.mars_transfer_v26 import normalized
from src.algorithms.mars_ab_v23 import Evidence


def score(events, panel, prior):
    groups = defaultdict(list)
    for p in panel:
        groups[p["kind"], p["tile"], p["field"]].append(p["y"])
    assert len(groups) == 20 and all(len(v) == 4 for v in groups.values())
    n = Counter()
    y = Counter()
    for a, z, f, count, hit in prior:
        n[a, z, f] = count
        y[a, z, f] = hit
    cursor = 0
    curve = []
    for t in range(0, 4201, 1050):
        while cursor < len(events) and events[cursor][0] <= t:
            _, a, z, f, hit, _, _ = events[cursor]
            n[a, z, f] += 1
            y[a, z, f] += hit
            cursor += 1
        curve.append(
            mean(((1 + y[k]) / (2 + n[k]) - v) ** 2 for k in groups for v in groups[k])
        )
    assert cursor == len(events)
    return dict(
        auc=sum((a + b) / 8 for a, b in zip(curve, curve[1:])),
        initial=curve[0],
        early=curve[1],
        mid=curve[2],
        late=curve[3],
        end=curve[-1],
    )


def matched(ds, i, prior):
    # Teacher forcing on the actual cold trajectory. Perturb posterior only.
    a = Transfer(seeds("target", i, 0)[1], "cold", None, {})
    enriched = Evidence()
    for op, z, f, n, h in prior:
        enriched.count[op, z, f] = n
        enriched.hits[op, z, f] = h
    deltas = []
    for d in ds:
        a.reset(d["j"])
        a.rng.seed(d["seeds"][2])
        o = d["initial"]
        for r in d["records"]:
            decision = a.choose(o, min(LIMIT - (a.steps - d["offset"]), 4200 - a.steps))
            assert decision["kind"] == r["d"]["kind"] and decision.get("values") == r[
                "d"
            ].get("values")
            orig = a.evidence
            if decision.get("values"):
                values = decision["values"]
                enriched.seen = orig.seen
                a.evidence = enriched
                new = max(
                    v["ceiling"]
                    * a.demand(
                        v["pair"].split("/")[1],
                        {shift(tuple(o["pos"]), v["direction"])},
                    )["need"]
                    for v in values
                )
                a.evidence = orig
                old = max(v["score"] for v in values)
                deltas.append((old, new, decision["outside"]))
            pos = len(orig.history)
            a.update(o, r["d"], r["events"])
            for _, op, z, f, h, _, _ in orig.history[pos:]:
                enriched.count[op, z, f] += 1
                enriched.hits[op, z, f] += h
            o = r["events"][-1]["after"]
    return dict(
        n=len(deltas),
        old=sum(x for x, y, w in deltas),
        new=sum(y for x, y, w in deltas),
        down=sum(x > y + 1e-12 for x, y, w in deltas),
        up=sum(y > x + 1e-12 for x, y, w in deltas),
        lost=sum(x > w >= y for x, y, w in deltas),
        gained=sum(y > w >= x for x, y, w in deltas),
    )


def analyze(stage, i):
    panelstage = {"target": "panel", "craft": "cpanel"}[stage]
    _, panel = verify(panelstage, i, "panel")
    assert len(panel) == 80
    for n, p in enumerate(panel):
        rep, k = divmod(n, 20)
        j = rep * 100 + k
        z = PANELS["B"][k // 2]
        op = ("move", "do")[k % 2]
        f = KEY[z][0] if k % 2 else "reach"
        o = p["before"]
        a = p["after"]
        assert (p["seed"], p["j"], p["tile"], p["kind"], p["field"]) == (
            seeds(panelstage, i, j)[0],
            j,
            z,
            op,
            f,
        )
        assert o["near"][o["facing"]] == z
        assert p["y"] == int(
            a["inventory"][f] > o["inventory"][f]
            if k % 2
            else a["pos"] != o["pos"] and not a["dead"]
        )
    prior = (
        load(base("donor", i, "cold").with_suffix(".json"))["bank"]["K"]["rows"]
        if stage == "target"
        else []
    )
    metrics = load(ROOT / stage / f"audit-{i}.json")["stats"]
    paired = None
    for a in ARMS[stage]:
        _, ds = verify(stage, i, a)
        events = [e for d in ds for e in d["evidence"]]
        fresh = score(events, panel, [])
        enriched = score(events, panel, prior)
        check = b_score(events, panel, 4200)
        assert abs(fresh["auc"] - check["auc"]) < 1e-12
        if prior:
            pseudo = [
                [0, op, z, f, int(j < h), "prior", None]
                for op, z, f, n, h in prior
                for j in range(n)
            ]
            assert (
                abs(enriched["auc"] - b_score(pseudo + events, panel, 4200)["auc"])
                < 1e-12
            )
        metrics[a].update(enriched if a in ("K", "KS", "KP") else fresh)
        metrics[a].update(
            fresh=fresh["auc"],
            passive=enriched["auc"],
            fresh_end=fresh["end"],
            covered=check["covered"],
            supported=check["correct_supported"],
        )
        if stage == "target" and a == "cold":
            paired = matched(ds, i, prior)
            assert paired["n"] == metrics[a]["opportunities"]
    publish(
        ROOT / stage / f"score-{i}.json",
        dict(metrics=metrics, paired=paired, maps=[p["map_sha"] for p in panel]),
    )


def family(rows, tests):
    results = {
        k: contrast([r[b][metric] - r[a][metric] for r in rows], True)
        for k, (a, b, metric) in tests.items()
    }
    ps = holm({k: d["p"] for k, d in results.items()})
    for k, d in results.items():
        d.update(
            holm=ps[k],
            passed=bool(
                ps[k] < 0.05
                and d["lo"] > 0
                and d["mean"] >= (0.005 if tests[k][2] in ("auc", "passive") else 0)
            ),
        )
    return results


def summarize():
    release = load(ROOT / "release.json")
    seen = set(release["maps"])
    out = {}
    for stage in ("target", "craft"):
        docs = [load(ROOT / stage / f"score-{i}.json") for i in range(STAGES[stage])]
        for d in docs:
            for v in d["maps"]:
                assert v not in seen
                seen.add(v)
        rows = [d["metrics"] for d in docs]
        means = {
            a: {k: mean(r[a][k] for r in rows) for k in rows[0][a]} for a in ARMS[stage]
        }
        matches = {
            a: abs(means[a]["reuse"] - means["cold"]["reuse"])
            <= max(5, 0.25 * means["cold"]["reuse"])
            for a in means
            if a in ("rate", "period")
        }
        out[stage] = dict(means=means, matches=matches)
        if stage == "target":
            out["transfer"] = family(
                rows,
                dict(
                    K=("K", "cold", "auc"),
                    S=("S", "cold", "auc"),
                    K_given_S=("KS", "S", "auc"),
                    S_given_K=("KS", "K", "auc"),
                    active_K=("K", "cold", "passive"),
                    active_K_given_S=("KS", "S", "passive"),
                    S_development=("S", "cold", "development"),
                    S_development_given_K=("KS", "K", "development"),
                ),
            )
            out["frequency"] = family(
                rows,
                dict(
                    rate=("cold", "rate", "auc"),
                    period=("cold", "period", "auc"),
                    cap=("dyn24", "first24", "auc"),
                    no_use=("cold", "no_use", "auc"),
                ),
            )
            out["diagnostics"] = {
                k: contrast([r[b][m] - r[a][m] for r in rows])
                for k, (a, b, m) in dict(
                    K_fresh=("K", "cold", "fresh"),
                    KS_fresh=("KS", "S", "fresh"),
                    S_early=("S", "cold", "early"),
                    S_end=("S", "cold", "end"),
                    P=("P", "cold", "auc"),
                    KP=("KP", "K", "auc"),
                    K_calls=("K", "cold", "reuse"),
                    KS_calls=("KS", "S", "reuse"),
                    S_first=("S", "cold", "first_use"),
                    KS_first=("KS", "K", "first_use"),
                    K_end=("K", "cold", "end"),
                    both=("KS", "cold", "auc"),
                    KS_end=("KS", "K", "end"),
                    S_total=("S", "cold", "fresh"),
                ).items()
            }
            out["diagnostics"]["interaction"] = contrast(
                [
                    r["K"]["auc"] - r["KS"]["auc"] - r["cold"]["auc"] + r["S"]["auc"]
                    for r in rows
                ]
            )
            sub = [d["paired"] for d in docs if d["paired"]["n"]]
            out["matched"] = (
                dict(
                    roots=len(sub),
                    points=sum(d["n"] for d in sub),
                    **{
                        k: mean(d[k] / d["n"] for d in sub)
                        for k in ("old", "new", "down", "up", "lost", "gained")
                    },
                )
                if sub
                else None
            )
        else:
            out["replication"] = family(
                rows, {a: ("cold", a, "auc") for a in CRAFT[1:]}
            )
    out["maps"] = len(seen)
    publish(ROOT / "summary.json", out)


if __name__ == "__main__":
    assert __debug__
    if sys.argv[1] == "summary":
        summarize()
    else:
        analyze(sys.argv[1], int(sys.argv[2]))
