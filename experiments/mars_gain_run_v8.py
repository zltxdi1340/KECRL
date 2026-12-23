"""Freeze development forecasts before generating paired, fresh observations."""

from hashlib import sha256
from pathlib import Path
import sys, time
import numpy as np
import torch
from src.knowledge.contracts import KnowledgeEvidence
from experiments.mars_evolve_analysis_v5 import read
from experiments.mars_evolve_v5 import (
    WORLD,
    OPTIONS,
    policy_state,
    step,
    chooser,
    create,
    atlas,
    install,
    dump,
)
from experiments.mars_gain_v8 import (
    SCOPE,
    QUESTION,
    STAGES,
    PRIOR,
    observe,
    crossfit,
    predict_tests,
)


def execute(env, refs, seed, mask, q, given):
    sign = 1 if seed % 2 else -1
    tiles = {}
    if mask & 1:
        tiles[sign, 1] = "table"
    if mask & 2:
        tiles[-sign, 1] = "furnace"
    install(env, seed, tiles)
    env._player.inventory.update(wood=int(given), stone=1)
    inv = env._player.inventory.copy()
    rgb = env._obs()
    near, _ = env._world.nearby(env._player.pos, 1)
    assert mask == int("table" in near) + 2 * int("furnace" in near)
    actions = []
    stocks = []

    def act(name):
        nonlocal inv, rgb
        rgb, inv = step(env, name)
        actions.append(name)
        stocks.append([int(inv[x]) for x in ("wood", "stone", "wood_pickaxe")])
        assert tuple(env._player.pos) == (12, 12)

    if not given:
        for _ in range(4):
            z = policy_state(rgb, inv, refs)
            a = chooser(q, z) if q is not None else (1 if z // 2 == 2 else 2)
            act(OPTIONS[a])
            if inv["wood"]:
                break
    attempted = bool(inv["wood"])
    if attempted:
        assert inv["wood"] == 1 and not inv["wood_pickaxe"]
        act("make_wood_pickaxe")
    assert len(actions) <= 5
    return dict(
        actions=actions,
        stocks=stocks,
        attempted=attempted,
        crafted=bool(inv["wood_pickaxe"]),
    )


def pair(env, refs, seed, mask, q, given=False):
    base, trial = [execute(env, refs, seed, m, q, given) for m in (3, mask)]
    assert (
        base["attempted"] == trial["attempted"] and base["actions"] == trial["actions"]
    )
    if base["attempted"]:
        assert base["crafted"] and base["stocks"][:-1] == trial["stocks"][:-1]
    else:
        assert (
            base["stocks"] == trial["stocks"]
            and not base["crafted"]
            and not trial["crafted"]
        )
    rec = dict(seed=seed, retained=mask, control=base, trial=trial)
    return rec


def to_evidence(rec):
    if not rec["control"]["attempted"] or not rec["trial"]["attempted"]:
        return None
    return KnowledgeEvidence(
        before_state={"wood": 1, "wood_pickaxe": 0},
        after_state={"crafted": rec["trial"]["crafted"]},
        public_observation={"action": "make_wood_pickaxe"},
        environment_scope={"world": SCOPE},
        intervention_metadata={
            "question": QUESTION,
            "retained": rec["retained"],
            "paired": True,
            "control": rec["control"]["crafted"],
            "seed": rec["seed"],
        },
        evidence_validity="valid",
    )


def main(stage, out, pilot, dev, ck):
    start = time.monotonic()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    assert WORLD == SCOPE and stage in ("predict", "score")
    if stage == "predict":
        out.mkdir()
    env = create(out, WORLD)
    refs = atlas()
    ids = read(dev / "ids.json")
    if stage == "predict":
        groups = {k: v["root"] for k, v in ids.items()}
        access = crossfit(read(pilot / "summary.json")["rates"], groups)
        records = {}
        for j, k in enumerate(sorted(ids)):
            history = {}
            for m in (1, 2):
                row = pair(env, refs, 992100000 + 10 * j + m, m, None, True)
                belief = observe(PRIOR, to_evidence(row))
                history[str(m)] = dict(
                    raw=row,
                    posterior=belief.mass,
                    forecasts={
                        s: predict_tests(belief, a) for s, a in access[k].items()
                    },
                )
            records[k] = dict(group=groups[k], access=access[k], history=history)
        dump(out / "forecasts.json", records)
    else:
        digest = sha256((out / "forecasts.json").read_bytes()).hexdigest()
        training = read(dev / "train.json")
        for j, k in enumerate(sorted(ids)):
            qs = {"manual": None}
            for s in STAGES:
                file = ck / f"{k}-{s}.json"
                assert (
                    sha256(file.read_bytes()).hexdigest()
                    == training[k]["saves"][str(s)]
                )
                qs[str(s)] = read(file)
            data = {
                name: [
                    [pair(env, refs, 992000000 + 1000 * j + i, m, q) for m in (1, 2)]
                    for i in range(16)
                ]
                for name, q in qs.items()
            }
            dump(out / f"pairs-{k}.json", dict(forecast_digest=digest, rows=data))
            print(k, flush=True)
    dump(
        out / f"{stage}-runtime.json",
        dict(
            seconds=time.monotonic() - start,
            device="cpu",
            world=WORLD,
            torch=torch.__version__,
            numpy=np.__version__,
            python=sys.version,
        ),
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    main(sys.argv[1], *map(Path, sys.argv[2:]))
