"""Controlled within-world acquisition. Training first, then frozen, matched readouts."""

from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from dataclasses import asdict
import gzip
from hashlib import sha256
import itertools
import json
import os
from pathlib import Path
import platform
from random import Random
import sys
import time

import numpy as np
import torch

from src.environments import controlled_acquisition_v39 as env
from src.knowledge import controlled_acquisition_v39 as knowledge
from src.skills import controlled_acquisition_v39 as skill

ID = "acquisition-v39-20261226"
BASE = Path("results") / ID
STAGES = {"pilot": 4, "open": 48}
ROUNDS = 10
SOURCE = ("fixed0", "fixedK", "fo0", "foK", "poolK")
CHECKPOINTS = (0, 4, 8, 12, 16)


# Each assignment has the same number of episodes, separated by world/root/role.
def plan(stage, i):
    assert 0 <= i < STAGES[stage]
    w = i % 4
    j = i // 4
    goal = env.MINERALS[1 + j % 3]
    rest = [x for x in env.MINERALS if x != goal]
    order = list(itertools.permutations(rest))[(j // 3 + 2 * w + j % 3) % 6]
    seed = 1510000000 + (stage == "open") * 10000000 + 100000 * i
    return dict(i=i, world=env.WORLDS[w], goal=goal, source=list(order), seed=seed)


def hash_file(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def encode(x):
    return json.dumps(
        x, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode()


def digest(x):
    return sha256(encode(x)).hexdigest()


def batch(sim, base, item, tool, policy, stochastic):
    """Four resets, one per direction. Same sampling uniforms across paired branches."""
    assert stochastic is False or policy is not None
    with torch.no_grad():
        probs = (
            None if policy is None else policy.network(skill.EYE).softmax(-1).tolist()
        )
    rows = []
    for d in range(4):
        if policy is None:
            a = d
        elif not stochastic:
            a = int(np.argmax(probs[d]))
        else:
            a = Random(base + d + 200000000).choices(range(4), probs[d])[0]
        rows.append(sim.run(base + d, item, int(tool), d, int(a)))
    return rows


def survey(sim, base, item, policy):
    rows = []
    for t in range(4):
        rows.extend(batch(sim, base + 4 * t, item, t, policy, False))
    return knowledge.summarize(item, sim.world, rows)


def tool_choice(order, prior, block):
    return prior if prior is not None else order[block % 4]


def observed_success(events):
    return any(e["after"][e["goal"]] > e["before"][e["goal"]] for e in events)


def train(sim, layout, arm):
    method = arm[:-1]
    candidate = skill.Candidate(layout["seed"] + 41000, method)
    versions = [deepcopy(candidate.net)]
    records = []
    for j, item in enumerate(layout["source"]):
        base = layout["seed"] + j * 1000
        order = Random(base + 920).sample(range(4), 4)
        version, spi = skill.specification(
            candidate.net, item, sim.world, f"{arm}-{j}", f"train-{j}"
        )
        before = skill.digest(candidate.net)
        start = len(sim.rows)
        bank = survey(sim, base, item, candidate.net.initialize(skill.context(item)))
        preferred = knowledge.preference(
            order, bank, "confirmed" if arm.endswith("K") else "mask"
        )
        history = []
        for r in range(ROUNDS):
            cur = tool_choice(order, preferred, r)
            k = base + 100 + 8 * r
            policy = candidate.net.initialize(skill.context(item))
            support = batch(sim, k, item, cur, policy, True)
            sb = skill.feedback(support)
            query_policy = policy if method == "pool" else skill.adapt(policy, sb)
            query = batch(sim, k + 4, item, cur, query_policy, True)
            candidate.update(item, sb, skill.feedback(query))
            history.append([cur, sum(sb.rewards), sum(skill.feedback(query).rewards)])
            if observed_success(support):
                preferred = cur
        after = skill.digest(candidate.net)
        if method == "fixed":
            assert after == before
        versions.append(deepcopy(candidate.net))
        records.append(
            dict(
                spi=spi.spi_id,
                version=version.version,
                prior=before,
                post=after,
                bank=bank,
                batches=history,
                order=order,
                **sim.ledger(start),
            )
        )
    return versions, records


def assess(sim, layout, net, bank, mode, tag, hand=False):
    """Qualification can only report a result. Fixed checkpoints never alter learning."""
    name = layout["goal"]
    base = layout["seed"] + 6000
    order = Random(base + 920).sample(range(4), 4)
    prior = knowledge.preference(order, bank, mode)
    spt, spi = skill.specification(net, name, sim.world, skill.digest(net)[:16], tag)
    policy = net.initialize(skill.context(name))
    if hand:
        with torch.no_grad():
            for p in policy.parameters():
                p.zero_()
            # Direct bearing-to-move map, no learning. Same four actions and budget.
            for d in range(4):
                policy.network[0].weight[d, d] = 1.0
                policy.network[2].weight[d, d] = 1.0
    digest_before = skill.digest(net)
    start = len(sim.rows)
    checks = []
    outcomes = []
    for n, offset in enumerate(CHECKPOINTS):
        t = tool_choice(order, prior, n)
        policy_ref = skill.digest(policy)
        check = batch(sim, base + 200 + offset, name, t, policy, False)
        qualification = skill.qualify(spt, spi, policy, t, check)
        held = batch(sim, base + 300 + offset, name, t, policy, False)
        assert skill.digest(policy) == policy_ref
        checks.append(
            dict(**qualification, tool=t, test=sum(e["after"][name] for e in held))
        )
        if n + 1 == len(CHECKPOINTS):
            break
        observations = batch(sim, base + 100 + offset, name, t, policy, not hand)
        outcomes.append([e["after"][name] for e in observations])
        if observed_success(observations):
            prior = t
        if not hand:
            policy = skill.adapt(policy, skill.feedback(observations))
    assert skill.digest(net) == digest_before
    passed = [i for i, c in enumerate(checks) if c["module"]]
    return dict(
        mode=mode,
        order=order,
        spi=spi.spi_id,
        template=digest_before,
        checks=checks,
        support=outcomes,
        cost=8 + 16 * (passed[0] if passed else 4),
        qualified=bool(passed),
        terminal=checks[-1]["test"] / 4,
        auc=sum(q["test"] for q in checks) / 20,
        **sim.ledger(start),
    )


def experiment(sim, layout):
    versions = {}
    learned = {}
    # No held-out work starts until every source history is closed.
    for arm in SOURCE:
        versions[arm], learned[arm] = train(sim, layout, arm)
    assert len({skill.digest(v[0]) for v in versions.values()}) == 1
    bank = {}
    nets = {
        "base": versions["fixed0"][-1],
        "fo0": versions["fo0"][-1],
        "poolK": versions["poolK"][-1],
        **{f"v{i}": versions["foK"][i] for i in (1, 2, 3)},
    }
    assert skill.digest(nets["base"]) == skill.digest(versions["fixedK"][-1])
    for key in list(nets) + ["direct"]:
        p = (
            None
            if key == "direct"
            else nets[key].initialize(skill.context(layout["goal"]))
        )
        bank[key] = survey(sim, layout["seed"] + 6000, layout["goal"], p)
    # An arm can swap its probe donor without changing policy state or the budget.
    # Only sealed donor banks enter downstream assessment. The same probe counts once per comparison.
    arms = {
        "fixed0": ("base", "base", "mask"),
        "fixedK": ("base", "base", "confirmed"),
        "fo0": ("fo0", "fo0", "mask"),
        "foK": ("v3", "v3", "confirmed"),
        "poolK": ("poolK", "poolK", "confirmed"),
        "mask": ("v3", "v3", "mask"),
        "one": ("v3", "v3", "positive"),
        "swap": ("v3", "base", "confirmed"),
        "donate": ("base", "v3", "confirmed"),
        "shared0": ("base", "direct", "mask"),
        "sharedK": ("base", "direct", "confirmed"),
        "hand0": ("base", "direct", "mask"),
        "handK": ("base", "direct", "confirmed"),
        "fo0_common": ("fo0", "direct", "confirmed"),
        "pool_common": ("poolK", "direct", "confirmed"),
        **{f"v{k}_common": (f"v{k}", "direct", "confirmed") for k in (1, 2, 3)},
    }
    trials = {}
    for label, (net, origin, mode) in arms.items():
        trials[label] = dict(
            net=net,
            source=origin,
            **assess(
                sim,
                layout,
                nets[net],
                bank[origin],
                mode,
                label,
                label.startswith("hand"),
            ),
        )
    assert trials["fixed0"]["checks"] == trials["shared0"]["checks"] or all(
        (x["hits"], x["policy"]) == (y["hits"], y["policy"])
        for x, y in zip(trials["fixed0"]["checks"], trials["shared0"]["checks"])
    )
    return dict(
        plan=layout,
        train=learned,
        banks=bank,
        eval=trials,
        schedule={k: list(v) for k, v in arms.items()},
        physical_steps=2 * len(sim.rows),
    )


def worker(arg):
    stage, i, mode = arg
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    spec = plan(stage, i)
    sim = env.Workbench(spec["world"], spec["seed"] + 49000)
    try:
        result = experiment(sim, spec)
        blob = encode(dict(result=result, events=sim.rows))
    finally:
        sim.close()
    path = BASE / stage / f"{i:02}.json.gz"
    if mode == "run":
        with path.open("xb") as fp:
            fp.write(gzip.compress(blob, compresslevel=2, mtime=0))
    assert gzip.decompress(path.read_bytes()) == blob
    print("verified", stage, i, mode, len(blob), flush=True)
    return dict(i=i, sha=hash_file(path), result=result)


def design(stage):
    paths = [
        Path(__file__),
        Path("experiments/check_acquisition_v39.py"),
        Path("docs") / ID / "protocol.md",
        Path("tests/test_acquisition_v39.py"),
        Path("scripts/acquisition_v39.sh"),
        Path(env.fixture.__file__),
        Path("src/environments/mars_transfer_v26.py"),
        *[Path(z.__file__) for z in (env, knowledge, skill)],
        *[
            Path("src/skills") / (f + ".py")
            for f in (
                "context_fomaml",
                "context_policy",
                "models",
                "contracts",
                "torch_fomaml",
                "torch_policy",
            )
        ],
        Path("src/knowledge/contracts.py"),
        *[env.fixture.SOURCE / w / "world.yaml" for w in env.WORLDS],
        *sorted(Path(env.fixture.mars.__file__).parent.glob("*.py")),
    ]
    if stage == "open":
        paths.extend(
            BASE / "pilot" / (name + ".json") for name in ("design", "report", "audit")
        )
    cfg = dict(
        n=STAGES[stage],
        workers=min(8, STAGES[stage]),
        stage=stage,
        source=SOURCE,
        rounds=ROUNDS,
        checks=CHECKPOINTS,
        device="cpu",
        threads=1,
        optimizer="Adam default outer, SGD inner",
        inner=asdict(skill.CFG),
        net=asdict(skill.POLICY),
        gate=asdict(skill.GATE),
        plans=[plan(stage, i) for i in range(STAGES[stage])],
        exe=sys.executable,
        host=platform.node(),
        python=sys.version,
        torch=str(torch.__version__),
        numpy=np.__version__,
        files={str(q): hash_file(q) for q in paths},
    )
    if stage == "open":
        frozen = json.loads((BASE / "pilot/design.json").read_text())
        assert frozen["files"].items() <= cfg["files"].items()
    return cfg


def record(path, data, mode):
    raw = encode(data)
    if mode == "run":
        with path.open("xb") as fp:
            fp.write(raw)
    assert path.read_bytes() == raw


def run(stage, mode):
    if (
        not __debug__
        or mode not in ("run", "replay", "check")
        or os.environ.get("CUDA_VISIBLE_DEVICES") != ""
    ):
        raise ValueError("requires assertions, CPU and explicit mode")
    start = time.monotonic()
    cfg = design(stage)
    root = BASE / stage
    if mode == "run":
        root.mkdir(parents=True, exist_ok=False)
    record(root / "design.json", cfg, mode)
    if mode == "check":
        report = json.loads((root / "report.json").read_text())
        rows = report["rows"]
    else:
        with ProcessPoolExecutor(cfg["workers"]) as pool:
            rows = list(pool.map(worker, [(stage, i, mode) for i in range(cfg["n"])]))
    assert design(stage) == cfg and [x["i"] for x in rows] == list(range(cfg["n"]))
    report = dict(design=hash_file(root / "design.json"), rows=rows)
    record(root / "report.json", report, mode)
    from experiments.check_acquisition_v39 import audit

    output = audit(root, report)
    record(root / "audit.json", output, mode)
    print(
        "verified",
        stage,
        mode,
        hash_file(root / "audit.json"),
        "seconds",
        time.monotonic() - start,
    )


if __name__ == "__main__":
    run(*sys.argv[1:])
