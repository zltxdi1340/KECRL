"""Bounded one-root development pair. No formal inputs, treatment selection or releases."""
from collections import Counter
from functools import partial
import json
import multiprocessing as mp
import os
import sys
import tempfile
from time import monotonic

from experiments import crafter_knowledge_skill_bridge_v2_dev4_development_v2 as dev
from experiments import crafter_knowledge_skill_bridge_v2_dev4_kernel as kernel
from experiments import crafter_knowledge_skill_bridge_v2_formal_dev4_manifests_v1 as m
from experiments import crafter_knowledge_skill_bridge_v2_dev3_synthetic as synth
from experiments.crafter_knowledge_skill_bridge_v2_audit import Readback, audit_frames, counts
from experiments.crafter_knowledge_skill_bridge_v2_formal_dev4_fallback_fixture_v1 import NoTreeOutput
from experiments.icml_dev_preflight_v1 import ARCHIVE, SEED, isolate
from experiments.icml_probe_dev_v2 import DEV, FOLDER, k, readback

p, e, x = dev.p, dev.e, dev.x
override = kernel.base.dev2.override
PROBE_SHA = "4ce4ba044bb4cd1987e500a9ea892f7cc4a7ca2fe45b34fd4658c61dc0343da6"


def roster(root, start, label):
    groups = {}
    for i, (role, slots) in enumerate(m.ROSTER.items()):
        for j, (slot, size) in enumerate(slots.items()):
            if slot == "chain" and role != p.COMPOSITION:
                continue
            group = f"{role}/{slot}"
            groups[group] = [dict(m._base_row(root, 0, role, slot, n, start+i*10000+j*100+n),
                                  scene_id=f"{label}/{group}/{n}") for n in range(size)]
    groups["fallback"] = [dict(m._base_row(root, 0, p.QUALIFICATION, "wood_refill", n, start+40000+n),
                               scene_id=f"{label}/fallback/{n}") for n in range(48)]
    return groups


def partition():
    layouts = m.layouts
    prior, frames, assets = m.development_inputs()
    old = p.read(ARCHIVE/p.MANIFEST.name, layouts.OLD_MANIFEST_SHA)["rows"]
    rgb = p.read(ARCHIVE/layouts.OLD_RGB.name, layouts.OLD_RGB_SHA)["initial_rgb_sha256"]
    original = p.read(m.OUTPUT/"nonterminal-manifest.json",
                      "fd49d4e88b484022c623eb7104336f291098705bd66a6b2ccaa0f4fdf627920d")
    opaque = p.read(layouts.OPAQUE, layouts.OPAQUE_SHA)
    previous = sum(roster(SEED, 910000000, "dev19").values(), [])
    p.require(p.digest(p.canonical(previous)) == "d19ada27ec08c3e37c41bf903069d459d7cdbaae228e0a85331984a0672a70b3",
              "previous development identity")
    groups = roster(DEV, 920000000, "dev-b2")
    current = sum(groups.values(), [])
    for row in current:
        m._validate_row(row)
    smoke = layouts.build_smoke()["rows"]
    history = old + prior + original["rows"] + smoke + previous
    first = m.rgb.fingerprints(current, assets)
    all_frames = {**frames, **rgb, **original["first_rgb"], **m.rgb.fingerprints(smoke+previous, assets), **first}
    p.require(len(current) == 440 and all(r["root"] != DEV for r in history), "root or roster")
    proof = p.verify_formal_identity_isolation(history+current, opaque["identities"], list(all_frames.values()))
    p.require(dict(proof, identities=opaque["identities"]) == opaque, "historical conflict")
    return groups, first, assets, m._partition_ids(history + current, all_frames), opaque


def prepare():
    groups, first, assets, _, _ = partition()
    return groups, first, assets


def support_start(row, budget, factory, ground, actors, limit):
    """Use a public demonstration for the prefix in both arms, never during qualification."""
    p.require(row["role"] == p.SUPPORT and not actors and limit == 12, "support only")
    episode = x.Episode.open(row, budget, factory, ground, limit)
    prev = row["upstream"]
    if prev is None:
        return episode, None
    episode.limit = limit - 1
    status, _, _ = x.demonstration(episode, p.GOALS[prev], support_labels=False)
    episode.limit = limit
    return episode, dict(slot=prev, offset=0, steps=len(episode.steps), status=status)


def evaluate(slot, weights, upstream, rows, mode, assets, first):
    ground = e.public.Ground(assets)
    if mode == "native":
        factory = e.public.Native
    else:
        factory = lambda r, role, ledger, limit: (NoTreeOutput if mode == "fault" else e.public.Virtual)(
            r, role, ledger, limit, ground)
    with override(p, {"DEV_ROOTS": (DEV,)}), kernel.scope(first):
        events = []
        value = dev.qualification(rows, slot, e.FrozenPolicy(weights),
                                  {s: e.FrozenPolicy(w) for s, w in upstream.items()}, factory, ground, events.append)
        return value, events


def validate_events(events, totals, trials, fits=()):
    """Check atomic begin/finish, scene order, actions and optimizer seeds."""
    expected = []
    for trial in trials:
        role, sid = trial["role"], trial["scene_id"]
        expected.extend((role, sid, op, None) for op in ("trial", "construct", "reset", "rebuild"))
        expected.extend((role, sid, "step", step["action"]) for step in trial["trace"])
    actual, updates = [], []
    p.require(len(events) % 2 == 0, "incomplete event")
    for i in range(0, len(events), 2):
        begin, end = events[i:i+2]
        p.require(begin["event"] == "begin" and type(begin["sequence"]) is int
                  and begin["sequence"] == i//2 + 1 and dict(begin, event="finish") == end,
                  "incomplete or repeated operation")
        if begin["kind"] == "update":
            p.require(begin["role"] == p.SUPPORT, "training outside support")
            updates.append(begin["scene"])
        else:
            actual.append((begin["role"], begin["scene"], begin["kind"], begin.get("action")))
    p.require(actual == expected and updates == [str(f["seed"]) for f in fits for _ in range(48)]
              and Counter((r["role"], r["kind"]) for r in events[::2]) == totals,
              "physical event mismatch")


def unit(arm, backend, groups, first, assets, probe, pool=None, saved=None):
    start = monotonic()
    ground = e.public.Ground(assets)
    bank, actors, fits, stages, events = e.SkillBank(), {}, {}, {}, []
    budget = e.Budget(events.append)
    totals, channels = Counter(), Counter(probe=probe["counts"]["env_step"])
    first_seen, pairs = {}, {}
    support_digest, qualifications, assessments = {}, {}, {}

    def source(name):
        if saved is not None:
            return Readback(saved["stages"][name])
        return e.public.Native if backend == "native" else partial(synth.factory, ground)

    def record(name, channel, roster, trials):
        p.require(name not in stages, "repeated phase")
        for row, case in zip(roster, trials, strict=True):
            p.require(row["scene_id"] == case["scene_id"] and len(case["trace"]) <=
                      (24 if channel == "composition" else 12), "trial binding or cap")
            if saved is not None:
                audit_frames(case, row, ground, first_seen, pairs)
            channels[channel] += len(case["trace"])
        stages[name] = trials

    def retention(name):
        rows = groups[f"{p.RETENTION}/wood_open"]
        trials = dev.old.retention(rows, bank.entries.get("wood_open", (None, None))[1],
                                   budget, source(name), ground)
        record(name, "retention", rows, trials)

    for index, slot in enumerate(p.SLOTS):
        name = f"{p.SUPPORT}/{slot}"
        rows = groups[name]
        with override(x, {"start_case": support_start}):
            batch, trials = dev.support(rows, budget, source(name), ground, {})
        record(name, "support", rows, trials)
        support_digest[slot] = p.digest(p.canonical([(list(v), v.turn, a) for v, a in batch]))

        def fit():
            seed = DEV+701+index
            if saved is None:
                actor = e.fit(batch, seed, budget, "cpu", steps=48)
            else:
                actor = e.FrozenPolicy(bytes.fromhex(saved["fits"][slot]["bytes"]))
                budget.add(p.SUPPORT, "update", 48)
            fits[slot] = dict(seed=seed, sha=actor.sha256, bytes=actor.data.hex(), adam_lr=kernel.RATE, updates=48)
            return actor

        def certify(candidate, attempt):
            phase = ("reuse" if attempt == "reuse" else "fallback" if slot == "wood_refill" and
                     "reuse" in stages else f"{p.QUALIFICATION}/{slot}")
            rows = groups["fallback" if phase == "fallback" else f"{p.QUALIFICATION}/{slot}"]
            upstream = {r["upstream"]: actors[r["upstream"]] for r in rows if r["upstream"] in actors}
            if saved is None:
                mode = "fault" if backend == "fault" and phase == "reuse" else (
                    "native" if backend == "native" else "virtual")
                result, log = pool.apply(evaluate, (slot, candidate.data, {s: a.data for s, a in upstream.items()},
                                                    rows, mode, assets, first))
                p.require(result["producer_pid"] != os.getpid(), "qualification process")
                qualifications[phase] = dict(pid=result["producer_pid"], events=log)
            else:
                result = dev.qualification(rows, slot, candidate, upstream, source(phase), ground)
                log = saved["qualifications"][phase]["events"]
                p.require(saved["qualifications"][phase]["pid"] != saved["pid"], "self-qualification")
            validate_events(log, counts(result["counts"]), result["trials"])
            totals.update(counts(result["counts"]))
            record(phase, phase if phase in ("fallback", "reuse") else "qualification", rows, result["trials"])
            assessments[phase] = result["assessment"]
            return result

        if slot == "wood_refill" and arm == "D" and "wood_open" in bank.entries:
            actor, _, _ = dev.qualify_or_adapt(bank.entries["wood_open"][1], batch, fit, certify, bank)
        elif batch:
            actor = fit()
            bank.register(slot, actor, certify(actor, "final"))
        else:
            actor = None
        if actor is not None:
            actors[slot] = actor
        if slot == "wood_open":
            retention("before")
    retention("after")
    rows = groups[f"{p.COMPOSITION}/chain"]
    factory = source("composition")
    trials = [e.composition(row, arm, probe["diagnostic_view"], bank, None, budget, factory, ground) for row in rows]
    record("composition", "composition", rows, trials)
    main_trials = [t for phase, cases in stages.items()
                   if phase.startswith(p.SUPPORT) or phase in ("before", "after", "composition") for t in cases]
    validate_events(events if saved is None else saved["events"], counts(budget.rows()), main_trials, fits.values())
    totals.update(counts(budget.rows()))
    physical = sum(v for (_, op), v in totals.items() if op == "step")
    p.require(physical == sum(channels.values())-channels["probe"] and physical <= (5088 if arm == "C" else 5664)
              and totals[p.SUPPORT, "update"] == 48*len(fits) and all(a.unchanged() for a in actors.values()),
              "trace, optimizer or weight mismatch")
    summary = dict(channels=dict(channels), total=sum(channels.values()), wins=sum(t["success"] for t in trials),
                   updates=totals[p.SUPPORT, "update"], registered=sorted(bank.entries), extended=bool(bank.extensions),
                   checks={s: a["status"] for s, a in assessments.items()},
                   retention=[sum(t["success"] for t in stages[q]) for q in ("before", "after")],
                   calls=sum(r["selected_spi"] == "wood_open" and r["slot"] == "wood_refill"
                             for t in trials for r in t["requests"]))
    result = dict(summary=summary, stages=stages, fits=fits, support_digest=support_digest, assessments=assessments)
    if saved is not None:
        p.require(set(saved["qualifications"]) == set(assessments) and all(
            saved[key] == value for key, value in result.items()), "independent replay mismatch")
        return summary
    return dict(result, qualifications=qualifications, pid=os.getpid(), events=events, seconds=monotonic()-start)


def run(backend, saved=None):
    p.require(backend in ("virtual", "fault", "native"), "development backend")
    synth.cpu()
    groups, first, assets = prepare()
    for name, expected in (
        ("manifest.json", "94be49b90492ea30c4024809b466d3ae542622e5dbe4e970e2f1ba189be98523"),
        ("execution-ledger.jsonl", "de6515f195eb2cda803e474ac04b1378ea71373ac73aeb9cc18bb93918f3310f"),
        ("receipts.json", PROBE_SHA),
    ):
        p.require(k.file_sha256(FOLDER/name) == expected, "probe input drift")
    probe = readback()
    p.require(probe["receipts_sha256"] == PROBE_SHA and probe["confirmed"] == 0, "development probe binding")
    isolate([], tempfile.mkdtemp(dir=os.environ["TMPDIR"]))
    if backend != "native":
        first = synth.first_frames(sum(groups.values(), []), e.public.Ground(assets))
    header = dict(root=DEV, backend=backend, stage="development_only", roster=p.digest(p.canonical(groups)),
                  probe=probe, device="cpu", threads=1)
    arms = ("D",) if backend == "fault" else ("C", "D")
    if saved is not None:
        p.require(saved["header"] == header and set(saved["units"]) == set(arms), "input provenance")
        units = saved["units"]
    else:
        units = {}
    if backend != "fault" and saved is not None:
        p.require(units["C"]["support_digest"] == units["D"]["support_digest"] and
                  all(units["C"]["stages"][n] == units["D"]["stages"][n] for n in groups if n.startswith(p.SUPPORT)),
                  "unpaired support")
    pool = None if saved is not None else mp.get_context("fork").Pool(1)
    try:
        with override(p, {"DEV_ROOTS": (DEV,)}), kernel.scope(first, support=True):
            results = {a: unit(a, backend, groups, first, assets, probe, pool, units.get(a)) for a in arms}
    finally:
        if pool is not None:
            pool.close()
            pool.join()
    if backend == "fault":
        p.require("fallback" in results["D"].get("checks", results["D"].get("assessments", {})), "fault missed")
    return dict(header=header, units=results)


if __name__ == "__main__":
    saved = json.load(sys.stdin) if sys.argv[1] == "audit" else None
    print(json.dumps(run(saved["header"]["backend"] if saved else sys.argv[1], saved), allow_nan=False))
