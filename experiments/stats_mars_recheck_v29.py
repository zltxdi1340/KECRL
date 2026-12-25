"""Paired, descriptive v29 development readout. Opens panels only after replay."""

import json
from statistics import mean
from concurrent.futures import ProcessPoolExecutor
from experiments.mars_recheck_v29 import (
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
    ARCHIVE,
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
    panel = build_panel(pan)
    donor, _ = read("donor", i, "cold", "old")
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
            path("donor", i, "cold", "old").with_suffix(".json")
        )
        events = [e for d in ds for e in d["evidence"]]
        common = score(events, pan, prior)["auc"]
        live = common if "K" in a else score(events, pan, [])["auc"]
        log = decision_log(ds)
        shots, _ = replay(init, *log[:2])
        c = measure(init, log, panel, common)
        stats = {k: 0 for k in EXTRA}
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


def main():
    check_lock()
    assert (ROOT / "panel.json").is_file()
    with ProcessPoolExecutor(max_workers=8) as pool:
        rows = list(pool.map(analyze, range(N)))
    means = {}
    for a in rows[0]:
        means[a] = {}
        for k in rows[0][a]:
            vals = [r[a][k] for r in rows if r[a][k] is not None]
            means[a][k] = mean(vals) if vals else None
    pairs = []
    for a in ("cold", "K", "S", "KS"):
        pairs.append((a + "_full", a + "_old"))
        if "K" in a:
            pairs.extend([(a + "_full", a + "_risk"), (a + "_risk", a + "_old")])
    for a, b in [("K", "cold"), ("KS", "S")]:
        for mode in ("old", "full"):
            pairs.append((a + "_" + mode, b + "_" + mode))
    comparisons = {a + "-" + b: compare(rows, a, b) for a, b in pairs}
    publish(ROOT / "roots.json", dict(rows=rows))
    publish(ROOT / "summary.json", dict(means=means, comparisons=comparisons))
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
