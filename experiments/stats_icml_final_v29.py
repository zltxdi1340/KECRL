"""Precommitted scoring of new v29 roots, one value per paired stream."""

import json
from statistics import mean
from concurrent.futures import ProcessPoolExecutor
from experiments.icml_final_v29 import (
    ROOT,
    N,
    BUDGET,
    ARMS,
    load,
    publish,
    path,
    get,
    digest,
    seeds,
    check_lock,
    KEY,
    PANELS,
    COMP,
    ABLATE,
    select,
    encode,
    sha256,
)
from experiments.mars_cognition_v27 import (
    KEYS,
    build_panel,
    prior_state,
    decision_log,
    replay,
    errors,
    measure,
    contrast,
)
from experiments.stats_mars_transfer_v26 import score

EXTRA = (
    "seen_as_new",
    "checks",
    "check_blocked",
    "check_dead",
    "blocked_walk",
    "repeat_blocked",
    "repeat_any",
    "repeat_any_died",
    "repeat_walk",
    "repeat_walk_died",
    "donor_risk_walk",
    "lava_moves",
    "lava_deaths",
    "lava_repeat",
    "lava_repeat_deaths",
)
PAIRED = (
    "live",
    "common",
    "sparse",
    "solid",
    "weak",
    "strong",
    "c80_gained",
    "checks",
    "check_blocked",
    "blocked_walk",
    "repeat_blocked",
    "lava_repeat",
    "lava_repeat_deaths",
    "lava_deaths",
    "repeat_walk_died",
    "repeat_any_died",
    "deaths",
    "stocked",
    "visited",
    "development",
    "practice",
    "check",
    "reuse",
    "new",
    "success",
    "probe",
    "wait",
    "qualified_propulsion",
    "qualified_contact",
)


def read(s, i, a, m):
    p = path(s, i, a, m)
    gate = load(ROOT / (s + ".json"))
    assert gate["lock"] == digest(ROOT / "lock.json")
    assert (
        gate["hashes"][str(p)]
        == digest(p.with_suffix(".json"))
        == load(p.with_suffix(".repeat"))["meta"]
    )
    meta, raw = get(p)
    return meta, json.loads(raw)


def analyze(i):
    m, pan = read("panel", i, "panel", "held")
    assert m["parent"] == digest(ROOT / "target.json")
    for t, p in enumerate(pan):
        rep, k = divmod(t, 20)
        z = PANELS["B"][k // 2]
        op = ("move", "do")[k % 2]
        j = rep * 100 + k
        f = KEY[z][0] if k % 2 else "reach"
        assert (p["seed"], p["j"], p["tile"], p["kind"], p["field"]) == (
            seeds("panel", i, j)[0],
            j,
            z,
            op,
            f,
        )
        o, a = p["before"], p["after"]
        assert o["near"][o["facing"]] == z
        assert p["y"] == int(
            a["inventory"][f] > o["inventory"][f]
            if k % 2
            else a["pos"] != o["pos"] and not a["dead"]
        )
    assert len(pan) == 80
    panel = build_panel(pan)
    donor, _ = read("donor", i, "cold", "full")
    prior = donor["bank"]["K"]["rows"]
    init = prior_state(prior)
    thin = [k for k in KEYS if 1 <= init[k][0] <= 2]
    solid = [
        k
        for k in thin
        if k[0] == "move" and k[1] in ("coal", "stone", "iron", "diamond")
    ]
    out = {}
    for a, mode in ARMS:
        meta, ds = read("target", i, a, mode)
        assert meta["parent"] == digest(
            path("donor", i, "cold", "full").with_suffix(".json")
        )
        bank = select(donor["bank"], a, i)
        exposure = donor["motion"] if "K" in a else {}
        assert meta["start"] == sha256(encode([bank, exposure])).hexdigest()
        events = [e for d in ds for e in d["evidence"]]
        common = score(events, pan, prior)["auc"]
        live = common if "K" in a else score(events, pan, [])["auc"]
        log = decision_log(ds)
        shots, _ = replay(init, *log[:2])
        c = measure(init, log, panel, common)
        fresh = score(events, pan, [])
        empty = errors(replay(prior_state([]), *log[:2])[0], panel, KEYS)
        assert abs(empty["auc"] - fresh["auc"]) < 1e-12
        original = score(events, pan, prior if "K" in a else [])
        stats = {k: 0 for k in EXTRA}
        stats.update(
            fresh=fresh["auc"],
            initial=original["initial"],
            end=original["end"],
            coverage=c["covered"],
            lost=c["c80_lost"],
            retained=c["c80_kept"],
            new_coverage=c["newly_seen"],
            imported_used=int(meta["metrics"]["import_success"] > 0),
            any_use=int(meta["metrics"]["success"] > 0),
            probe_thin=c["probe_thin"],
            probe_strong=c["probe_strong"],
            live_progress=original["initial"] - original["end"],
        )
        stats.update(meta["metrics"])
        stats.update(
            live=live,
            common=common,
            sparse=errors(shots, panel, thin)["auc"],
            solid=errors(shots, panel, solid)["auc"],
            weak=c["weak_auc"],
            strong=c["strong_auc"],
            c80_gained=c["c80_gained"],
            sparse_n=len(thin),
            solid_n=len(solid),
        )
        out[a + "_" + mode] = stats
    return out


def compare(rows, a, b):
    result = {}
    for k in PAIRED:
        xs = [
            r[a][k] - r[b][k]
            for r in rows
            if r[a][k] is not None and r[b][k] is not None
        ]
        result[k] = dict(roots=len(xs), **(contrast(xs) if xs else {}))
    return result


from experiments.stats_mars_icml_v25 import holm
from experiments.icml_final_v29 import validate_inputs, Path


def families(r):
    def gain(control, method, key="live"):
        c = r[control][key]
        m = r[method][key]
        return None if c is None or m is None else c - m

    def averaged(pairs, key):
        vals = [gain(x, y, key) for x, y in pairs]
        return None if None in vals else mean(vals)

    knowledge = [("cold_full", "K_full"), ("S_full", "KS_full")]
    skills = [("cold_full", "S_full"), ("K_full", "KS_full")]

    def toggle(c, m, k):
        return averaged([(a + "_" + c, a + "_" + m) for a in ("K", "KS")], k)

    return dict(
        competitors={m: gain("cold_" + m, "cold_full") for m in COMP},
        transfer=dict(
            knowledge=averaged(knowledge, "live"),
            skill=averaged(skills, "live"),
            practice=averaged(skills, "development"),
            online=averaged(knowledge, "common"),
            weak=averaged(knowledge, "weak"),
            use=gain("S_full", "KS_full", "reuse"),
        ),
        mechanism=dict(
            risk=toggle("legacy", "risk", "repeat_walk_died"),
            recheck=toggle("risk", "full", "sparse"),
            total_deaths=toggle("legacy", "full", "deaths"),
            total_error=toggle("legacy", "full", "common"),
            count_skill=gain("cold_count_base", "cold_count_joint"),
            **{m: gain("cold_" + m, "cold_full") for m in ABLATE},
        ),
    )


def infer(rows):
    fs = [families(r) for r in rows]
    out = {}
    for family, tests in fs[0].items():
        results = {}
        for k in tests:
            xs = [f[family][k] for f in fs if f[family][k] is not None]
            record = contrast(xs, True) if xs else dict(p=1.0)
            record.update(n=len(xs))
            results[k] = record
        adjusted = holm({k: d["p"] for k, d in results.items()})
        for k, d in results.items():
            margin = 0.0 if k in ("practice", "use", "risk", "total_deaths") else 0.005
            d.update(
                holm=adjusted[k],
                threshold=margin,
                passed=bool(
                    d["n"] >= 32
                    and d["lo"] > 0
                    and adjusted[k] < 0.05
                    and d["mean"] >= margin
                ),
            )
        out[family] = results
    return out


def main():
    check_lock()
    validate_inputs()
    assert load(ROOT / "online-audit.json")["target"] == digest(ROOT / "target.json")
    assert (ROOT / "panel.json").is_file()
    with ProcessPoolExecutor(max_workers=18) as pool:
        rows = list(pool.map(analyze, range(N)))
    assert len(rows) == N
    means = {}
    for a in rows[0]:
        means[a] = {}
        for k in rows[0][a]:
            vals = [r[a][k] for r in rows if r[a][k] is not None]
            means[a][k] = mean(vals) if vals else None
    pairs = [
        (a + "_" + m, a + "_" + b)
        for a in ("K", "KS")
        for m, b in [("full", "legacy"), ("full", "risk"), ("risk", "legacy")]
    ]
    pairs += [
        ("K_full", "cold_full"),
        ("KS_full", "S_full"),
        ("S_full", "cold_full"),
        ("KS_full", "K_full"),
        ("cold_full", "cold_count_joint"),
    ]
    comparisons = {a + "-" + b: compare(rows, a, b) for a, b in pairs}
    f = infer(rows)
    publish(ROOT / "roots.json", dict(rows=rows))
    publish(
        ROOT / "summary.json",
        dict(
            means=means,
            comparisons=comparisons,
            tests=f,
            overall=all(d["passed"] for d in f["competitors"].values()),
        ),
    )
    check_lock()
    files = {
        str(p.relative_to(ROOT)): digest(p)
        for p in sorted(ROOT.rglob("*"))
        if p.is_file() and p.name != "receipt.json"
    }
    publish(
        ROOT / "receipt.json",
        dict(
            files=files,
            steps=N * ((1 + len(ARMS)) * BUDGET + 80),
            maps=sum(
                load(ROOT / (s + ".json"))["unique"]
                for s in ("donor", "target", "panel")
            ),
        ),
    )
    print("validated", len(rows), len(ARMS), len(files))


if __name__ == "__main__":
    main()
