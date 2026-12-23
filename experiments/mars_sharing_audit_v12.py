"""Independently enumerate partitions and score decisions on bound Mars records."""

from collections import Counter, defaultdict
from itertools import combinations
from math import factorial, prod, isclose
from statistics import mean
from pathlib import Path
import random, sys, json
from hashlib import sha256

from src.environments.mars_schema_v10 import MOVES, MATERIALS
from src.capabilities import Capability
from experiments.mars_decision_audit_v11 import (
    check_pair,
    identify,
    lost,
    ANCHOR,
    read,
    verify_training,
    H,
)
from experiments.mars_sharing_v12 import PRIOR, load_checked, METHODS, CANDIDATES
from experiments.mars_decision_v11 import digest, ROLES, HISTORIES


def partitions(n):
    if n == 0:
        yield ()
        return
    bit = 1 << (n - 1)
    for p in partitions(n - 1):
        yield p + (bit,)
        for i in range(len(p)):
            yield p[:i] + (p[i] | bit,) + p[i + 1 :]


def validate_model(data, preds, links, parts, binary):
    ids = sorted(data)
    blocks = {}
    for mask in range(1, 512):
        seq = [s for i, k in enumerate(ids) if mask >> i & 1 for s in data[k]]
        factor = factorial(mask.bit_count() - 1)
        counts = Counter()
        for _, post in seq:
            key = post if not binary or post == 12 else 0
            factor *= (counts[key] + (1 if key == 12 or binary else 1 / 12)) / (
                2 + counts.total()
            )
            counts[key] += 1
        blocks[mask] = (
            factor,
            (1 + counts[12]) / (2 + len(seq)),
            mean((b - a) / 12 for a, b in seq),
        )
    mass = Counter()
    total = 0
    for p in parts:
        w = prod(blocks[b][0] for b in p)
        total += w
        for b in p:
            mass[b] += w
    for i, key in enumerate(ids):
        sub = [b for b in blocks if b >> i & 1]
        for idx, metric in enumerate(("q", "delta"), 1):
            value = sum(mass[b] * blocks[b][idx] for b in sub) / total
            assert isclose(
                preds["binary" if binary else "adaptive"][key][metric],
                value,
                abs_tol=1e-9,
            )
            for name, mask in [("independent", 1 << i), ("pooled", 511)]:
                assert isclose(
                    preds[name][key][metric], blocks[mask][idx], abs_tol=1e-9
                )
        if not binary:
            for j, k in enumerate(ids):
                assert isclose(
                    links[key][k],
                    sum(mass[b] for b in sub if b >> j & 1) / total,
                    abs_tol=1e-9,
                )


def check_trial(run, spi, base, k, t, used):
    assert run["start"] == base and run["spi"] == spi["spi_id"]
    rng = random.Random(base)
    order = {str(c): rng.sample(list(MOVES), 4) for c in ((1, 0), (-1, -1), (-1, 1))}
    hits = {}
    for stage, offset, n in (("pre", 0, 12), ("practice", 12, 4), ("checks", 16, 12)):
        hits[stage] = 0
        assert len(run[stage]) == n
        for j, row in enumerate(run[stage]):
            seed = row["seed"]
            assert (
                seed // 12 == base // 12 + offset + j
                and seed // 4 % 3 == j % k
                and seed % 4 == j // k % 4
            )
            assert seed not in used
            used.add(seed)
            ctx, act = identify(seed, t, order)
            assert (row["context"], row["step"]["action"]) == (ctx, act)
            removed = lost(seed, row["step"])
            obs = (
                ANCHOR
                if removed is None
                else {**ANCHOR, Capability("nearby", removed).key: False}
            )
            assert row["observed"] == obs and row["hit"] is (removed == t)
            hits[stage] += int(removed == t)
            if stage == "practice" and removed != t:
                order[ctx] = order[ctx][1:] + order[ctx][:1]
    assert order == run["order"]
    m = run["module"]
    assert (m is not None) == (hits["checks"] == 12)
    if m:
        assert m["policy_ref"] == digest(order) and m["spi_id"] == spi["spi_id"]
        assert m["implementation_contract"] == spi["implementation_contract"]
        assert m["statistics"] == {"success_rate": 1.0, "contract_rate": 1.0}
    return hits["pre"], hits["checks"]


def probes(p, t, k, order, base, actions, used):
    assert set(p) == set(actions)
    for j, a in enumerate(actions):
        seed = base + 12 * (28 + j) + 4 * (j % k) + (j // k) % 4
        assert seed not in used
        used.add(seed)
        assert check_pair(p[a], t, a, seed, order)
        assert p[a]["trial"]["evidence_validity"] == "valid"
        assert (
            p[a]["trial"]["environment_scope"] == p[a]["control"]["environment_scope"]
        )


def verify_choice(choice, old, options, ids, model):
    assert set(choice["bids"]) == set(options)
    order = []
    for t, o in options.items():
        assert (t == old) == bool(o["module"])
        assert all(isclose(b, H) for a, b in o["questions"])
        n = len(o["questions"])
        key = o["spi"] if t == old else ids[t]
        q, d = (1, 0) if t == old else (model[key]["q"], model[key]["delta"])
        fixed = 0 if t == old else 16
        value = q * n * (H - 0.135) + 0.4 * d - 0.045 * fixed
        cost = 3 * q * n + fixed
        b = choice["bids"][t]
        assert (
            key == b["key"]
            and isclose(b["cost"], cost)
            and isclose(b["value"], value, abs_tol=1e-10)
        )
        assert b["cap"] == 3 * n + fixed <= 36
        if value > 0:
            order.append((-b["value"], cost, key, t))
    assert choice["selected"] == (min(order)[3] if order else None)


def realize(t, old, menu, samples, prior):
    if t is None:
        return dict(mode="pause", steps=0, pairs=0, value=0.0, delta=0.0, failed=0)
    steps = 0
    d = 0.0
    failed = 0
    if t == old:
        p = prior
    else:
        run = samples[t]
        p = run["probes"]
        failed = int(run["module"] is None)
        steps = 16
        d = (
            sum(x["hit"] for x in run["checks"]) - sum(x["hit"] for x in run["pre"])
        ) / 12
    n = 0
    if not failed:
        for a, _ in menu[t]["questions"]:
            steps += len(p[a]["trial_steps"]) + len(p[a]["control_steps"])
            n += 1
    assert steps <= 36
    return dict(
        mode="reuse" if t == old else "develop",
        steps=steps,
        pairs=n,
        failed=failed,
        delta=d,
        value=n * H + 0.4 * d - 0.045 * steps,
    )


def summarize(errors, rows):
    counts = Counter(x["mode"] for x in rows)
    return dict(
        brier=mean(x["brier"] for x in errors),
        mae=mean(x["mae"] for x in errors),
        mean_value=mean(x["value"] for x in rows),
        mean_q=mean(x["q"] for x in errors),
        mean_delta=mean(x["delta"] for x in rows),
        **{k: counts[k] for k in ("reuse", "pause", "develop")},
        **{k: sum(x[k] for x in rows) for k in ("failed", "steps", "pairs")},
    )


def audit(folder, previous):
    prev = load_checked(previous, PRIOR)
    h = folder / "history"
    e = folder / "future"
    data = read(h / "records.json")
    future = read(e / "records.json")
    assert future["bound"] == sha256((h / "records.json").read_bytes()).hexdigest()
    assert data["bound"] is None and data["previous"] == future["previous"] == PRIOR
    assert len(data["roots"]) == len(future["roots"]) == len(prev["roots"]) == 12
    assert data["bindings"] == future["bindings"] and len(data["bindings"]) == 9
    skills = {(s["k"], s["t"]): s["spi"] for s in data["bindings"]}
    ids = {pair: spi["spi_id"] for pair, spi in skills.items()}
    assert len(set(ids.values())) == 9 and set(ids) == set(CANDIDATES)
    for (k, t), spi in skills.items():
        assert spi["parameter_binding"]["allowed_permutations"] == list(range(k))
        assert spi["parameter_binding"]["goal"] == Capability("nearby", t).fact(False)
        assert spi["implementation_contract"]["implementation_constraints"] == dict(
            allowed_permutations=list(range(k))
        )
    hr, er = read(h / "runtime.json"), read(e / "runtime.json")
    assert (h / hr["world"] / "world.yaml").read_bytes() == (
        e / er["world"] / "world.yaml"
    ).read_bytes()
    actions = hr["actions"]
    assert actions == er["actions"] and len(actions) == len(set(actions)) == 6
    parts = list(partitions(9))
    assert len(parts) == 21147
    used = set()
    profiles = Counter()
    link = defaultdict(list)
    errors = defaultdict(list)
    decisions = defaultdict(list)
    roots = []
    for r, (past, out, prior) in enumerate(
        zip(data["roots"], future["roots"], prev["roots"])
    ):
        roles = ROLES[r]
        old = roles[0]
        assert verify_training(
            prior["old"], old, prev["spis"][old], 995100000 + 1000 * r, True
        )[0]
        train = {}
        assert set(past["history"]) == set(out["samples"]) == set(ids.values())
        assert len(out["old"]) == len(past["choices"]) == 3
        for slot, (k, t) in enumerate(CANDIDATES):
            key = ids[k, t]
            train[key] = []
            for ix, records in enumerate((past["history"][key], out["samples"][key])):
                assert len(records) == 4
                for rep, run in enumerate(records):
                    base = (
                        (996000000 if not ix else 997200000)
                        + 24000 * r
                        + 1920 * slot
                        + 480 * rep
                    )
                    pre, post = check_trial(run, skills[k, t], base, k, t, used)
                    if not ix:
                        train[key].append((pre, post))
                        continue
                    if post == 12:
                        profiles[k] += 1
                        probes(run["probes"], t, k, run["order"], base, actions, used)
                    else:
                        assert not run["probes"]
                    for name in METHODS:
                        z = past["predictions"][name][key]
                        errors[name].append(
                            dict(
                                k=k,
                                q=z["q"],
                                brier=(z["q"] - int(post == 12)) ** 2,
                                mae=abs(z["delta"] - (post - pre) / 12),
                            )
                        )
        for binary in (False, True):
            validate_model(train, past["predictions"], past["links"], parts, binary)
        for a, b in combinations(CANDIDATES, 2):
            link["-".join(map(str, sorted((a[0], b[0]))))].append(
                past["links"][ids[a]][ids[b]]
            )
        for k in range(1, 4):
            prior_probes = out["old"][k - 1]
            probes(
                prior_probes,
                old,
                k,
                prior["old"]["order"],
                997200000 + 24000 * r + 480 * (35 + k),
                actions,
                used,
            )
            by_t = {t: ids[k, t] for t in MATERIALS}
            assert len(past["choices"][k - 1]) == len(prior["rows"]) == 8
            for j, row in enumerate(prior["rows"]):
                menu = row["options"]
                assert (
                    tuple(len(menu.get(t, {}).get("questions", [])) for t in roles)
                    == HISTORIES[j]
                )
                for name in METHODS:
                    choice = past["choices"][k - 1][j][name]
                    verify_choice(choice, old, menu, by_t, past["predictions"][name])
                    for rep in range(4):
                        samples = {t: out["samples"][by_t[t]][rep] for t in MATERIALS}
                        result = realize(
                            choice["selected"], old, menu, samples, prior_probes
                        )
                        decisions[name].append(
                            dict(
                                k=k,
                                case=j,
                                rep=rep,
                                root=r,
                                target=choice["selected"],
                                **result,
                            )
                        )
        roots.append(
            {m: summarize(errors[m][-36:], decisions[m][-96:]) for m in METHODS}
        )
    assert (
        hr["steps"] == 432 * 28
        and er["steps"] == 432 * 28 + (sum(profiles.values()) + 36) * 18
    )
    assert len(used) == 864 * 28 + (sum(profiles.values()) + 36) * 6
    totals = {m: summarize(errors[m], decisions[m]) for m in METHODS}
    by_range = {
        k: {
            m: summarize(
                [x for x in errors[m] if x["k"] == k],
                [x for x in decisions[m] if x["k"] == k],
            )
            for m in METHODS
        }
        for k in range(1, 4)
    }
    paired = {}
    for other in ("independent", "pooled", "binary"):
        paired[other] = {}
        for metric in ("brier", "mean_value"):
            diffs = [root["adaptive"][metric] - root[other][metric] for root in roots]
            paired[other][metric] = dict(
                diff=mean(diffs),
                pos=sum(x > 1e-10 for x in diffs),
                neg=sum(x < -1e-10 for x in diffs),
            )
        paired[other]["changed"] = (
            sum(
                a["target"] != b["target"]
                for a, b in zip(decisions["adaptive"], decisions[other])
            )
            // 4
        )
    return dict(
        totals=totals,
        by_range=by_range,
        paired=paired,
        links={k: mean(v) for k, v in link.items()},
        passes=profiles,
        roots=roots,
        executed=[hr["steps"], er["steps"]],
        decisions=decisions,
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    path = Path(sys.argv[1])
    report = audit(path, Path(sys.argv[2]))
    dest = path / "analysis.json"
    if dest.exists():
        assert read(dest) == json.loads(json.dumps(report))
    else:
        with dest.open("x") as f:
            json.dump(report, f, sort_keys=True)
    print(
        json.dumps(
            {
                k: v
                for k, v in report.items()
                if k not in ("decisions", "roots", "by_range")
            },
            indent=2,
        )
    )
