"""Paid targeted evidence. Cold start without a wood endowment."""

import sys, time
from pathlib import Path
from hashlib import sha256
from collections import Counter
import torch
from experiments.mars_recheck_facility_v6 import atlas, create, WORLD, read, dump
from experiments.mars_recheck_infer_v6 import refine, allowed

from experiments.mars_evolve_v5 import install, step, policy_state, chooser, OPTIONS
from experiments.mars_recheck_resource_v6 import KEYS


def probe(env, refs, q, seed, t, m):
    install(
        env,
        seed,
        {
            (1, -1 if m & 1 else 1): "table",
            (-1, -1 if m & 2 else 1): "furnace",
            (0, 1): "stone",
            (0, -3): ("sand", "diamond")[t],
        },
    )
    env._player.inventory.update(wood=0, stone=2)
    rec = dict(stocks=[], actions=[], craft=None, location=None)

    def act(name):
        frame, inv = step(env, name)
        rec["stocks"].append([int(inv[k]) for k in KEYS])
        rec["actions"].append(name)
        return frame, inv

    frame, inv = act("move_up")
    for _ in range(4):
        aligned = frame.copy()
        aligned[35:42, 28:35] = frame[21:28, 28:35]
        frame, inv = act(OPTIONS[chooser(q, policy_state(aligned, inv, refs))])
        if inv["wood"]:
            assert inv["stone"] >= 1 and tuple(env._player.pos) == (12, 11)
            near, _ = env._world.nearby(env._player.pos, 1)
            rec["location"] = int("table" in near) + 2 * int("furnace" in near)
            _, inv = act(("make_wood_pickaxe", "make_stone_pickaxe")[t])
            rec["craft"] = bool(inv[KEYS[2 + t]])
            break
    return rec


def generate(base, ck, dest):
    start = time.monotonic()
    torch.set_num_threads(1)
    dest.mkdir()
    env = create(dest, WORLD)
    refs = atlas()
    for k, d in read(base / "dev/train.json").items():
        file = ck / f"{k}-64.json"
        assert sha256(file.read_bytes()).hexdigest() == d["saves"]["64"]
        assert (
            sum(
                r["reason"] == "wood"
                for r in read(base / "resource" / f"{k}.json")["qualification"]
            )
            >= 16
        )
        q = read(file)
        data = []
        for t in (0, 1):
            for m in (1, 2):
                for j in range(4):
                    seed = 980000000 + 100000 * (int(k) - 5111) + t * 1000 + 100 * m + j
                    r = probe(env, refs, q, seed, t, m)
                    data.append(dict(t=t, m=m, seed=seed, rec=r))
                    if r["craft"] is not None:
                        break
        dump(dest / f"{k}.json", data)
    dump(
        dest / "runtime.json",
        dict(
            seconds=time.monotonic() - start,
            device="cpu",
            python=sys.version,
            torch=torch.__version__,
        ),
    )


def assess(base, dest):
    totals = Counter()
    deltas = []
    curves = Counter()
    for i in range(16):
        key = str(5111 + i)
        data = read(dest / f"{key}.json")
        task = read(base / "facility" / f"{key}.json")
        models = [set(range(4)) for _ in range(2)]
        c = Counter()
        seen = set()
        trials = Counter()
        for v in data:
            t, m, r = v["t"], v["m"], v["rec"]
            assert (t, m) not in seen and trials[t, m] < 4
            assert (
                v["seed"] == 980000000 + i * 100000 + t * 1000 + 100 * m + trials[t, m]
            )
            trials[t, m] += 1
            c["trials"] += 1
            assert (
                r["actions"][0] == "move_up"
                and len(r["actions"]) == len(r["stocks"]) <= 6
            )
            c["probe_steps"] += len(r["actions"])
            if r["craft"] is not None:
                assert r["location"] == m and bool(r["stocks"][-1][2 + t]) == r["craft"]
                models[t] = refine(models[t], m, r["craft"])
                seen.add((t, m))
                c["resolved"] += 1
        assert len(trials) == 4 and all(k in seen or n == 4 for k, n in trials.items())
        naive = [set(range(4)) for _ in range(2)]
        for j, row in enumerate(task["rows"]):
            t, m = row["task"], row["mask"]
            for name, h in (("paid", models), ("online", naive)):
                use = any(allowed(p, m) for p in h[t])
                r = row["records"]["rescue" if use else "old"]
                c[name + "_steps"] += len(r["actions"])
                c[name + "_wins"] += int(r["success"])
                if r["craft"] is not None:
                    h[t] = refine(h[t], r["location"], r["craft"])
            if j % 8 == 7:
                curves[j + 1] += c["online_steps"] - c["paid_steps"] - c["probe_steps"]
        totals.update(c)
        deltas.append(c["online_steps"] - c["paid_steps"] - c["probe_steps"])
    return dict(
        totals=totals,
        delta=deltas,
        savings=dict(sorted((str(k), v) for k, v in curves.items())),
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    base, ck, dest = map(Path, sys.argv[1:4])
    if len(sys.argv) == 4:
        generate(base, ck, dest)
    result = assess(base, dest)
    if len(sys.argv) == 4:
        dump(dest / "summary.json", result)
    else:
        assert result == read(dest / "summary.json")
