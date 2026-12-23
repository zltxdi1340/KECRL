"""B4 phase kernels. No manifest access. The supervisor controls input admission."""
from collections import Counter
from functools import partial
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
from time import monotonic

from experiments.icml_bridge_dev_v2 import (
    NoTreeOutput, Readback, audit_frames, counts, dev, e, kernel, override, p,
    support_start, synth, validate_events, x,
)
from experiments.icml_claims_v1 import B_ROOTS, require

DEV = 2026121911
ARM_CAPS = {"C": 6674, "D": 7250}
MAX_SECONDS = 600
TRAIN_CAPS = {a: limit-1586-576 for a, limit in ARM_CAPS.items()}


def fit_seed(root, slot):
    # No root-to-root optimizer seed overlap. Common initialization across C/D.
    idx = B_ROOTS.index(root) if root in B_ROOTS else -1
    return 2026122612 + 10 * idx + p.SLOTS.index(slot)


class Journal:
    """Append before every physical operation, including child qualification and failed attempts."""
    def __init__(self, file, phase):
        self.file, self.phase = file, phase
        self.events = []

    def __call__(self, event):
        record = dict(event, phase=self.phase, pid=os.getpid())
        line = p.canonical(record) + b"\n"
        # Only a single operation is active per unit. The parent waits for each child.
        with open(self.file, "ab", buffering=0) as stream:
            require(stream.write(line) == len(line), "short journal write")
        self.events.append(event)


def inspect_journal(path, *, complete=False):
    """Unfinished begins are upper-bound charges, never certified physical completions."""
    rows, pending, sequence = [], None, Counter()
    with Path(path).open("rb") as stream:
        for line in stream:
            require(line.endswith(b"\n"), "torn journal line")
            row = json.loads(line)
            key = row["phase"]
            if pending is None:
                sequence[key] += 1
                require(row["event"] == "begin" and type(row["sequence"]) is int
                        and row["sequence"] == sequence[key], "operation order")
                pending = row
            else:
                require(row == dict(pending, event="finish"), "operation mismatch")
                rows.append(pending)
                pending = None
    require(not complete or (rows and pending is None), "empty or interrupted journal")
    return dict(completed=dict(Counter(r["kind"] for r in rows)), pending=pending,
                attempted=dict(Counter(r["kind"] for r in rows + ([pending] if pending else []))))


def ordered_operations(saved):
    """Expected cross-process order, including reuse before any fallback optimizer step."""
    def trials(name, cases):
        for case in cases:
            yield from [(name, kind, case["scene_id"]) for kind in ("trial","construct","reset","rebuild")]
            yield from [(name, "step", case["scene_id"])] * len(case["trace"])

    if "trials" in saved:
        yield from trials("main", saved["trials"])
        return
    stages = saved["stages"]
    for slot in p.SLOTS:
        yield from trials("main", stages[p.SUPPORT+"/"+slot])
        reuse = slot == "wood_refill" and "reuse" in stages
        if reuse:
            yield from trials("reuse", stages["reuse"])
        if slot in saved["fits"]:
            yield from [("main","update",str(saved["fits"][slot]["seed"]))]*48
            phase = "fallback" if reuse else p.QUALIFICATION+"/"+slot
            yield from trials(phase, stages[phase])
        if slot == "wood_open":
            yield from trials("main", stages["before"])
    yield from trials("main", stages["after"])


def check_journal(path, saved):
    inspect_journal(path, complete=True)
    main = dict(pid=saved["pid"], events=saved["events"])
    parts = {"main": main, **saved.get("qualifications", {})}
    actual = {name: [] for name in parts}
    operations = []
    for line in Path(path).read_bytes().splitlines():
        row = json.loads(line)
        phase = row.pop("phase")
        require(phase in actual and row.pop("pid") == parts[phase]["pid"], "journal author")
        actual[phase].append(row)
        if row["event"] == "begin":
            operations.append((phase, row["kind"], row["scene"]))
    require(operations == list(ordered_operations(saved)), "cross-process operation order")
    require(all(actual[k] == v["events"] for k, v in parts.items()), "journal drift")


def evaluate(slot, weights, upstream, rows, mode, assets, first, roots, file, phase):
    ground = e.public.Ground(assets)
    if mode == "native":
        factory = e.public.Native
    else:
        factory = lambda r, role, ledger, limit: (NoTreeOutput if mode == "fault" else e.public.Virtual)(
            r, role, ledger, limit, ground)
    with override(p, {"DEV_ROOTS": roots}), kernel.scope(first):
        journal = Journal(file, phase)
        result = dev.qualification(rows, slot, e.FrozenPolicy(weights),
                                   {s: e.FrozenPolicy(w) for s, w in upstream.items()}, factory, ground, journal)
        return result, journal.events


def source_for(mode, ground):
    return e.public.Native if mode == "native" else partial(synth.factory, ground)


def check_runtime(saved):
    require(type(saved["pid"]) is int and saved["pid"] > 0 and type(saved["seconds"]) is float
            and math.isfinite(saved["seconds"]) and 0 < saved["seconds"] <= MAX_SECONDS, "unit metadata")


def train(root, arm, backend, groups, first, assets, journal_path, pool, roots, saved=None):
    start = monotonic()
    ground = e.public.Ground(assets)
    bank, actors, fits, stages = e.SkillBank(), {}, {}, {}
    events = Journal(journal_path, "main")
    budget = e.Budget(events if saved is None else None)
    totals, channels = Counter(), Counter()
    first_seen, pairs = {}, {}
    support_digest, qualifications, assessments = {}, {}, {}

    def source(name):
        if saved is not None:
            return Readback(saved["stages"][name])
        return source_for(backend, ground)

    def record(name, channel, roster, trials):
        p.require(name not in stages, "repeated phase")
        for row, case in zip(roster, trials, strict=True):
            p.require(row["scene_id"] == case["scene_id"] and len(case["trace"]) <=
                      (24 if channel == "composition" else 12), "trial binding or cap")
            require(case["observations"][0]["rgb_sha256"] == first[row["scene_id"]], "first frame")
            if saved is not None:
                audit_frames(case, row, ground, first_seen, pairs)
            channels[channel] += len(case["trace"])
        stages[name] = trials

    def retention(name):
        rows = groups[f"{p.RETENTION}/wood_open"]
        trials = dev.old.retention(rows, bank.entries.get("wood_open", (None, None))[1],
                                   budget, source(name), ground)
        record(name, "retention", rows, trials)

    for slot in p.SLOTS:
        name = f"{p.SUPPORT}/{slot}"
        rows = groups[name]
        with override(x, {"start_case": support_start}):
            batch, trials = dev.support(rows, budget, source(name), ground, {})
        record(name, "support", rows, trials)
        support_digest[slot] = p.digest(p.canonical([(list(v), v.turn, a) for v, a in batch]))

        def fit():
            seed = fit_seed(root, slot)
            if saved is None:
                import torch
                actual = []
                original = torch.optim.Adam.step
                def step(optimizer, *args, **kwargs):
                    rates = [g["lr"] for g in optimizer.param_groups]
                    require(rates == [kernel.RATE], "Adam learning rate drift")
                    actual.append(rates[0])
                    return original(optimizer, *args, **kwargs)
                with override(torch.optim.Adam, {"step": step}):
                    actor = e.fit(batch, seed, budget, "cpu", steps=48)
                require(len(actual) == 48, "Adam update count")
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
                                                    rows, mode, assets, first, roots, journal_path, phase))
                p.require(result["producer_pid"] != os.getpid(), "qualification process")
                qualifications[phase] = dict(pid=result["producer_pid"], events=log)
            else:
                result = dev.qualification(rows, slot, candidate, upstream, source(phase), ground)
                log = saved["qualifications"][phase]["events"]
                child = saved["qualifications"][phase]["pid"]
                p.require(type(child) is int and child > 0 and child != saved["pid"], "self-qualification")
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
        if slot in bank.entries or ("wood_open", slot) in bank.extensions:
            actors[slot] = actor
        if slot == "wood_open":
            retention("before")
    retention("after")
    main_trials = [t for name, trials in stages.items()
                   if name.startswith(p.SUPPORT) or name in ("before", "after") for t in trials]
    validate_events(events.events if saved is None else saved["events"], counts(budget.rows()), main_trials, fits.values())
    totals.update(counts(budget.rows()))
    physical = sum(v for (_, op), v in totals.items() if op == "step")
    require(physical == sum(channels.values()) <= TRAIN_CAPS[arm]
            and totals[p.SUPPORT, "update"] == 48*len(fits) <= 288
            and all(a.unchanged() for a in actors.values()), "training cost or frozen weights")
    summary = dict(channels=dict(channels), steps=physical, updates=48*len(fits), registered=sorted(bank.entries),
                   extended=bool(bank.extensions), checks={s: a["status"] for s, a in assessments.items()},
                   retention=[sum(t["success"] for t in stages[q]) for q in ("before", "after")],
                   support=support_digest)
    result = dict(summary=summary, stages=stages, fits=fits, assessments=assessments)
    if saved is not None:
        require(set(saved["qualifications"]) == set(assessments)
                and all(saved[key] == val for key, val in result.items()), "training replay mismatch")
        return saved
    return dict(result, qualifications=qualifications, pid=os.getpid(), events=events.events,
                seconds=monotonic()-start)


def restore(saved):
    """Re-run the Module registration gate, including the independent reuse attempt."""
    bank = e.SkillBank()
    for phase, assessment in saved["assessments"].items():
        # Do not rely on serialized mapping order. Replay below in task order.
        require(assessment == e.verdict(saved["stages"][phase]), "assessment drift")
    for slot in p.SLOTS:
        phases = ["reuse", "fallback"] if slot == "wood_refill" and "reuse" in saved["assessments"] else [
            f"{p.QUALIFICATION}/{slot}"]
        for phase in phases:
            if phase not in saved["assessments"]:
                continue
            reuse = phase == "reuse"
            source = "wood_open" if reuse else slot
            actor = e.FrozenPolicy(bytes.fromhex(saved["fits"][source]["bytes"]))
            require(actor.sha256 == saved["fits"][source]["sha"], "saved policy")
            result = dict(slot=slot, trials=saved["stages"][phase], assessment=saved["assessments"][phase],
                          before=actor.parameter_sha256, after=actor.parameter_sha256, weights=actor.sha256)
            bank.register(slot, actor, result, old_slot="wood_open" if reuse else None)
    require(sorted(bank.entries) == saved["summary"]["registered"]
            and bool(bank.extensions) == saved["summary"]["extended"], "bank restore")
    return bank


def score(arm, backend, rows, first, assets, view, training, journal_path, saved=None):
    start = monotonic()
    bank, ground = restore(training), e.public.Ground(assets)
    journal = Journal(journal_path, "main")
    budget = e.Budget(journal if saved is None else None)
    factory = Readback(saved["trials"]) if saved is not None else source_for(backend, ground)
    trials = [e.composition(row, arm, view, bank, None, budget, factory, ground) for row in rows]
    first_seen, pairs = {}, {}
    for row, case in zip(rows, trials, strict=True):
        require(row["scene_id"] == case["scene_id"] and len(case["trace"]) <= 24
                and case["observations"][0]["rgb_sha256"] == first[row["scene_id"]], "composition trial")
        if saved is not None:
            audit_frames(case, row, ground, first_seen, pairs)
    validate_events(saved["events"] if saved is not None else journal.events, counts(budget.rows()), trials)
    require(len(trials) == 24 and all(actor.unchanged() for _, actor in bank.entries.values()), "terminal freeze")
    calls = sum(q["selected_spi"] == "wood_open" and q["slot"] == "wood_refill"
                for t in trials for q in t["requests"])
    summary = dict(steps=sum(len(t["trace"]) for t in trials), calls=calls,
                   outcomes=[dict(scene_id=row["scene_id"], layer=row["kind"], success=t["success"])
                             for row,t in zip(rows,trials,strict=True)])
    if saved is not None:
        require(saved["trials"] == trials and saved["summary"] == summary, "terminal replay mismatch")
        return saved
    return dict(trials=trials, summary=summary, seconds=monotonic()-start, pid=os.getpid(), events=journal.events)


def phase_run(phase, root, arm, backend, groups, first, assets, journal, *, saved=None, view=None, training=None):
    require(arm in ARM_CAPS and phase in ("train", "score"), "arm or phase")
    require(backend in ("native", "virtual", "fault") and (root == DEV or
            (root in B_ROOTS and backend == "native")), "cohort")
    roots = B_ROOTS if root in B_ROOTS else (DEV,)
    if saved is not None:
        check_runtime(saved)
        check_journal(journal, saved)
    else:
        Path(journal).touch(exist_ok=False)
    if phase == "train":
        require(all(not key.startswith(p.COMPOSITION) for key in groups)
                and view is None and training is None, "training payload isolation")
    else:
        require(set(groups) == {f"{p.COMPOSITION}/chain"} and training and view, "terminal payload isolation")
    pool = mp.get_context("fork").Pool(1) if phase == "train" and saved is None else None
    try:
        with override(p, {"DEV_ROOTS": roots}), kernel.scope(first, support=phase=="train"):
            if phase == "train":
                result = train(root, arm, backend, groups, first, assets, journal, pool, roots, saved)
            else:
                result = score(arm, backend, groups[f"{p.COMPOSITION}/chain"], first, assets, view,
                               training, journal, saved)
    finally:
        if pool is not None:
            pool.terminate()
            pool.join()
    check_runtime(result)
    check_journal(journal, result)
    return result
