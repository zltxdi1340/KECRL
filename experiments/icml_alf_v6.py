"""A6 stage supervisor. Grants are separate from the immutable declaration."""
from importlib.metadata import version
import json
import multiprocessing as mp
import os
from pathlib import Path
import sys
import tempfile
from time import monotonic

from experiments import icml_alf_analysis_v6 as stats
from experiments import icml_alf_core_v6 as core

a, c, v, check, same = core.a, core.c, core.v, core.check, core.same
ROOT, ROOTS = c.ROOT, c.ROOTS
PANEL_PIN = "4ba1487baf866ee62ff492d1041b3133705bbf0ea3cdc2938689d2c2e283fc75"
OUT = c.DATA/"results/icml-alf-v6-20261219"
FREEZE = ROOT/"configs/icml_alf_freeze_v6.json"
PHASES = ("train", "score")
LIMIT = 600
WORKERS = 10


def write(path, obj):
    check(path.resolve() == path, "physical path")
    with path.open("xb") as handle:
        handle.write(c.encode(obj))
        handle.flush()
        os.fsync(handle.fileno())
    path.chmod(0o444)
    return c.digest(path)


def nonterminal():
    frozen = c.read(c.FREEZE, PANEL_PIN)
    plan = c.read(c.PLAN, frozen["reservation"])
    receipt = c.read(c.READY, frozen["prefixes"])
    c.validate_prefixes(plan, receipt)
    check(frozen["releases"] == c.RELEASE and frozen["roots"] == list(ROOTS) and
          frozen["streams"] == plan["streams"] and plan["arms"] == list(stats.ARMS) and
          core.ARMS == stats.ARMS and ROOTS == stats.ROOTS and set(core.ORDER) == set(plan["spis"]),
          "A5 lineage")
    return frozen, plan, receipt["prefixes"]


def declaration():
    frozen, plan, _ = nonterminal()
    check(OUT.resolve() == OUT and ROOT.resolve() == ROOT and
          os.environ.get("CUDA_VISIBLE_DEVICES") == "" and os.environ.get("PYTHONHASHSEED") == "0" and
          all(os.environ.get(k) == "1" for k in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS")),
          "runtime boundary")
    v.cpu()
    runtime = plan["runtime"]
    check(sys.executable == runtime["executable"] and sys.version == runtime["python"] and
          runtime["checkout"] == str(ROOT) and all(version(k) == value for k,value in runtime["packages"].items()),
          "A5 runtime")
    for path, pin in plan["dependencies"].items():
        check(c.digest(Path(path)) == pin, "A5 code or asset drift")
    files = [Path(__file__), Path(core.__file__), Path(stats.__file__),
             ROOT/"docs/icml-alf-protocol-v6-2026-12-19.md", ROOT/"tests/test_icml_alf_v6.py",
             ROOT/"experiments/icml_alf_fixture_v6.py", Path(sys.executable).resolve()]
    deps = {str(p):c.digest(p) for p in files}
    for name in ("torch","alfworld","numpy","textworld"):
        folder = Path(sys.prefix)/f"lib/python{sys.version_info.major}.{sys.version_info.minor}/site-packages"/name
        check(folder.is_dir(), "runtime package")
        deps[str(folder)] = core.sha({str(p.relative_to(folder)):c.digest(p) for p in folder.rglob("*.py")})
    return dict(schema="icml-a6-execution", panel_freeze=PANEL_PIN, subjects=list(ROOTS), arms=list(stats.ARMS),
                identity=frozen["panel"], reservation=frozen["reservation"], prefixes=frozen["prefixes"],
                dependencies=deps, output=str(OUT), checkout=str(ROOT), runtime=runtime, threads=1, workers=WORKERS,
                worker_seconds=LIMIT, budget=frozen["budget"], phases=list(PHASES), restart=False,
                released=False, gate="lower975 > 0", critical_t39=stats.CRITICAL, material=stats.MATERIAL,
                alpha=.025, zero_variance="estimate_only", cross_spi=False, order=list(core.ORDER))


def verify(freeze):
    same(c.read(FREEZE, freeze), declaration(), "A6 dependency drift")


def grant_path(phase):
    check(phase in PHASES, "unknown phase")
    return ROOT/f"configs/icml_alf_v6_{phase}_release.json"


def grant_data(freeze, phase, prior):
    check(phase in PHASES and (prior is None if phase == "train" else
          isinstance(prior,str) and len(prior) == 64 and len(bytes.fromhex(prior)) == 32), "training prerequisite")
    return dict(schema="icml-a6-release", phase=phase, freeze=freeze, prerequisite=prior, subjects=list(ROOTS),
                output=str(OUT/phase), authorized=True, terminal_access=phase=="score")


def grant(freeze, phase, pin, prior):
    same(c.read(grant_path(phase), pin), grant_data(freeze, phase, prior), "invalid stage admission")


def specs(root):
    _, plan, prefix = nonterminal()
    stream = plan["streams"][ROOTS.index(root)]
    games = plan["games"]
    same(stream, c.schedule(root, games), "wrong stream")
    probe, = games["406"]
    support = [*stream["sources"],stream["support"]]
    binding = core.sha(dict(recipe=prefix["probe"]["recipe"],support={g:prefix["support"][g] for g in support}))
    train = dict(stream=stream, probe=probe, binding=binding)
    # A5 found the first game on each reserved floor sufficient for every SPI.
    floors = [(f,games[str(f)][0]) for f in core.QUAL]
    qual = dict(games=floors, prefix={k:core.sha(x) for k,x in prefix["qualification"].items()})
    return train, qual, plan["bindings"]


def score_spec(root, freeze, release, train_pin):
    grant(freeze,"score",release,train_pin)
    audited("train",freeze,train_pin)
    frozen = c.read(c.FREEZE,PANEL_PIN)
    panel = c.read(c.PANEL, frozen["panel"])
    games = [g for f in c.FOLDS["panel"] for g in panel["scenes"][str(f)]]
    check(len(games) == len(set(games)) == 8 and set(games) == set(panel["bindings"]) and
          [v.floor_of(g) for g in games] == [f for f in c.FOLDS["panel"] for _ in range(2)], "wrong panel")
    return dict(root=root, games=games, floors=list(core.QUAL), probe_floor=406), panel["bindings"]


def paths(role, root):
    check(root in ROOTS and role in ("fit","qualification","score"), "unit key")
    folder = OUT/("score" if role == "score" else "train")/str(root)
    check(folder.resolve() == folder, "output drift")
    return folder/f"{role}.json", folder/f"{role}.jsonl"


def load_unit(role, root, ref):
    raw, events = paths(role,root)
    check(c.digest(events) == ref["events"], "journal SHA")
    row = c.read(raw,ref["unit"])
    check(row["role"] == role and row["root"] == root and 0 < row["seconds"] <= LIMIT, "unit receipt")
    return row


def read_seal(phase, freeze, seal_pin, prior):
    seal = c.read(OUT/phase/"seal.json", seal_pin)
    check(seal["phase"] == phase and seal["freeze"] == freeze and seal["prior"] == prior
          and [r["root"] for r in seal["rows"]] == list(ROOTS), "phase seal")
    grant(freeze,phase,seal["release"],prior)
    return seal


def audited(phase, freeze, pin):
    audit = c.read(OUT/phase/"audit.json",pin)
    check(audit["phase"] == phase and audit["freeze"] == freeze and
          [r["root"] for r in audit["rows"]] == list(ROOTS), "audit cohort")
    seal = read_seal(phase,freeze,audit["seal"],audit["prior"])
    for ref, summary in zip(seal["rows"],audit["rows"],strict=True):
        check(core.sha(ref) == summary["snapshot"], "unpaired audit")
    if phase == "train":
        check(len({r["initial"] for r in audit["rows"]}) == 40 and
              all(set(r["arms"]) == set(core.ARMS) and r["votes"] == 30 for r in audit["rows"]),
              "incomplete qualification")
    return seal, audit


def training_pair(root, ref):
    fit = load_unit("fit",root,ref["fit"])
    qual = load_unit("qualification",root,ref["qualification"])
    check(qual["parent"] == ref["fit"]["unit"] and fit["pid"] != qual["pid"] and
          fit["parent"] is None and fit["access"] == qual["access"], "qualification provenance")
    return fit, qual


def train_summary(root, ref, fit, qual):
    t, q = fit["data"], qual["data"]
    check(t["stream"]["root"] == root and t["prep"]["pair"] == [True,True] and
          not t["cost"]["resets"]["final_test"] and not q["cost"]["resets"]["final_test"] and
          t["operations"]["updated"] == 97 and q["cost"]["total"] == sum(q["steps"])+q["preparation"],
          "fit or charges")
    arms = {}
    for i, arm in enumerate(core.ARMS):
        idx = i//2
        models = core.restore(t,q,idx,core.QUAL)
        registered = [k for k in models if f"{k.operation}/{k.scope}" == c.TARGET]
        steps = t["cost"]["total"]+q["preparation"]+q["steps"][idx]
        check(0 < steps <= 47520, "terminal reserve")
        counts = t["fits"][idx]["counts"]
        arms[arm] = dict(s=idx,k=i%2,steps=steps,ordinary_updates=counts["target"],target_updates=0,
                         source_updates=counts["source"],source_gradients=counts["source_gradients"],
                         target_registered=bool(registered),registrations=len(models))
    same(t["fits"][0]["initial"], t["fits"][1]["initial"], "initialization mismatch")
    return dict(root=root, snapshot=core.sha(ref), arms=arms, initial=core.sha(t["fits"][0]["initial"]),
                physical=t["cost"]["total"]+q["cost"]["total"], votes=sum(len(g["votes"]) for gate in
                q["gates"] for g in gate.values()), fit=t["cost"], qualification=q["cost"])


def score_summary(root, ref, trained, scored):
    data = scored["data"]
    check(scored["parent"] == core.sha(trained) and data["cost"]["resets"]["final_test"] == 32,
          "terminal snapshot or coverage")
    arms = {}
    for i,arm in enumerate(core.ARMS):
        rows = data["arms"][arm]
        check(rows["withdrawn"] == (["countertop"] if i%2 else []), "K switch")
        trials = []
        for item in rows["trials"]:
            calls = item["decisions"]
            executed = sum(r["chosen"] == r["requested"] for r in calls)
            check(executed == item["trace"]["steps"], "dispatch cost")
            trials.append(dict(scene=core.dev.sha(item["game"].encode()),success=item["success"],
                               steps=executed,calls=len(calls),executed=executed))
        arms[arm] = trials
    return dict(root=root,snapshot=core.sha(ref),train=core.sha(trained),arms=arms,physical=data["cost"]["total"])


def isolated(games, pins):
    os.environ["ALFWORLD_DATA"] = str(v.V5)
    files = [a.local_train(g) for g in games]
    a.isolate([a.NATIVE_RUNTIME, *files], tempfile.mkdtemp(dir=c.DATA/"tmp"))
    for g, path in zip(games,files,strict=True):
        check(c.digest(path) == pins[g], "scene bytes")


def worker(mode, role, root, access, seal_pin, parent, pipe):
    start = monotonic()
    phase = "score" if role == "score" else "train"
    freeze,release,prior = access
    grant(freeze,phase,release,prior)
    doc = c.read(FREEZE,freeze)
    check(doc["panel_freeze"] == PANEL_PIN and doc["output"] == str(OUT), "worker scope")
    for path,stamp in doc["dependencies"].items():
        if not Path(path).is_dir():
            check(c.digest(Path(path)) == stamp, "worker code")
    idx = ROOTS.index(root)
    audit = mode == "audit"
    check(audit == (seal_pin is not None) and mode in ("run","audit"), "mode")
    ref = None
    if audit:
        seal = read_seal(phase,freeze,seal_pin,prior)
        check(release == seal["release"], "replay release")
        ref = seal["rows"][idx]
    fit = qual = None
    parent_pin = None
    if phase == "train":
        train, qualification, pins = specs(root)
        allowed = {g:["training","probe"] for g in [*train["stream"]["sources"],train["stream"]["support"]]}
        allowed[train["probe"]] = ["probe"]
        if audit:
            fit,qual = training_pair(root,ref)
            same(fit["access"],access,"training access")
        elif role == "qualification":
            fit = load_unit("fit",root,parent)
            same(fit["access"],access,"fit grant")
            check(fit["pid"] != os.getpid(), "self-qualification")
            parent_pin = parent["unit"]
            allowed = {g:["qualification"] for _,g in qualification["games"]}
    else:
        trained, _ = audited("train",freeze,prior)
        train_ref = trained["rows"][idx]
        fit,qual = training_pair(root,train_ref)
        parent_pin = core.sha(train_ref)
        panel,pins = score_spec(root,freeze,release,prior)
        allowed = {g:["reuse"] for g in panel["games"]}

    if audit:
        roles = ("fit","qualification") if phase == "train" else ("score",)
        journals = {}
        for name in roles:
            path = paths(name,root)[1]
            raw = path.read_bytes()
            check(core.dev.sha(raw) == ref[name]["events"] and raw.endswith(b"\n"), "audit journal")
            journals[name] = [json.loads(line) for line in raw.splitlines()]
        if phase == "score":
            scored = load_unit("score",root,ref["score"])
            same(scored["access"],access,"score access")
            allowed = {}  # No games needed to replay terminals.
        else:
            # make_recipe verifies the three acquisition files by hash. The observations come from tape.
            allowed = {g:k for g,k in allowed.items() if g != train["stream"]["support"]}
        isolated(allowed,pins)
        v.cpu(root)
        if phase == "train":
            replay = core.Journal(allowed,47520,replay=journals["fit"])
            # Support is tape-only on replay.
            replay.allowed[train["stream"]["support"]] = ["training","probe"]
            same(core.train(train,replay,fit["data"]),fit["data"],"fit replay")
            q = core.Journal({g:["qualification"] for _,g in qualification["games"]},
                             47520-fit["data"]["cost"]["total"],replay=journals["qualification"])
            same(core.qualify(qualification,q,fit["data"]),qual["data"],"vote replay")
            result = train_summary(root,ref,fit,qual)
        else:
            replay = core.Journal({g:["reuse"] for g in panel["games"]},1920,replay=journals["score"])
            same(core.score(panel,replay,fit["data"],qual["data"]),scored["data"],"terminal replay")
            result = score_summary(root,ref,train_ref,scored)
        pipe.send(c.encode(result))
    else:
        raw, events = paths(role,root)
        with raw.open("xb") as output, events.open("xb") as stream:
            isolated(allowed,pins)
            v.cpu(root)
            if role == "fit":
                data = core.train(train,core.Journal(allowed,47520,output=stream))
            elif role == "qualification":
                book = core.Journal(allowed,47520-fit["data"]["cost"]["total"],output=stream)
                data = core.qualify(qualification,book,fit["data"])
            else:
                data = core.score(panel,core.Journal(allowed,1920,output=stream),fit["data"],qual["data"])
            row = dict(root=root, role=role, access=access, parent=parent_pin, pid=os.getpid(),
                       data=data, seconds=monotonic()-start)
            output.write(c.encode(row))
            for file in (stream,output):
                file.flush()
                os.fsync(file.fileno())
                os.fchmod(file.fileno(),0o400)
        pipe.send(c.encode(dict(root=root)))
    pipe.close()


def wave(mode, role, access, seal_pin, fit_refs=None):
    ctx = mp.get_context("spawn")
    results = []
    for offset in range(0,len(ROOTS),WORKERS):
        running = []
        try:
            for root in ROOTS[offset:offset+WORKERS]:
                receiver,sender = ctx.Pipe(duplex=False)
                parent = fit_refs[ROOTS.index(root)] if fit_refs else None
                args = (mode,role,root,access,seal_pin,parent,sender)
                process = ctx.Process(target=worker,args=args)
                process.start()
                sender.close()
                running.append((root,process,receiver,monotonic()))
            while running:
                for entry in running.copy():
                    root,process,receiver,started = entry
                    check(monotonic()-started <= LIMIT+15,"worker timeout")
                    if not receiver.poll(.05):
                        check(process.exitcode in (None,0), "worker failed")
                        continue
                    row = json.loads(receiver.recv())
                    process.join(15)
                    check(process.exitcode == 0 and row["root"] == root,"worker receipt")
                    receiver.close()
                    running.remove(entry)
                    if mode == "run":
                        raw,events = paths(role,root)
                        row = dict(root=root, unit=c.digest(raw),events=c.digest(events))
                    results.append(row)
        finally:
            for _,process,receiver,_ in running:
                if process.is_alive():
                    process.terminate()
                process.join(15)
                receiver.close()
        print(f"{mode} {role} {len(results)}/40",file=sys.stderr,flush=True)
    results.sort(key=lambda r:r["root"])
    check([r["root"] for r in results] == list(ROOTS), "missing root")
    return results


def stage(mode,freeze,phase,pin,prior):
    check(phase in PHASES and mode in ("run","audit") and os.path.ismount("/data")
          and os.access(OUT.parent,os.W_OK), "phase or storage")
    area = OUT/phase
    check(area.resolve() == area,"storage")
    started = monotonic()
    if phase == "score":
        audited("train",freeze,prior)
    if mode == "run":
        grant(freeze,phase,pin,prior)
        if phase == "train":
            OUT.mkdir(mode=0o700)
        area.mkdir(mode=0o700)
        for root in ROOTS:
            (area/str(root)).mkdir(mode=0o700)
        access = [freeze,pin,prior]
        if phase == "train":
            trained = wave(mode,"fit",access,None)
            write(area/"candidates.json",trained)
            qualified = wave(mode,"qualification",access,None,trained)
            rows = [dict(root=r,fit=t,qualification=q) for r,t,q in zip(ROOTS,trained,qualified,strict=True)]
        else:
            rows = [dict(root=t["root"],score=t) for t in wave(mode,"score",access,None)]
        extra = dict(release=pin)
    else:
        seal = read_seal(phase,freeze,pin,prior)
        write(area/"audit-start.json",dict(seal=pin))
        access = [freeze,seal["release"],prior]
        role = "fit" if phase == "train" else "score"
        rows = wave(mode,role,access,pin)
        check([r["snapshot"] for r in rows] == [core.sha(r) for r in seal["rows"]],"audit binding")
        if phase == "train":
            check(len({r["initial"] for r in rows}) == len(ROOTS) and
                  all(r["votes"] == 30 and len(r["arms"]) == 4 for r in rows),"audit incomplete")
        extra = dict(seal=pin)
    verify(freeze)
    doc = dict(phase=phase,freeze=freeze,prior=prior,rows=rows,elapsed=monotonic()-started,**extra)
    return dict(sha256=write(area/("seal.json" if mode == "run" else "audit.json"),doc))


def admission(freeze,phase,prior):
    check(not (OUT/phase).exists(), "phase already used")
    if phase == "score":
        seal,audit = audited("train",freeze,prior)
        for r,ref,expected in zip(ROOTS,seal["rows"],audit["rows"],strict=True):
            fit,qual = training_pair(r,ref)
            same(fit["access"],[freeze,seal["release"],None],"training binding")
            same(train_summary(r,ref,fit,qual),expected,"training summary drift")
    pin = write(grant_path(phase),grant_data(freeze,phase,prior))
    grant(freeze,phase,pin,prior)
    return dict(phase=phase,sha256=pin,prerequisite=prior)


def analysis(freeze,pin):
    seal,score = audited("score",freeze,pin)
    train_seal,train = audited("train",freeze,seal["prior"])
    panel,_ = score_spec(ROOTS[0],freeze,seal["release"],seal["prior"])
    for root,pre,post,t,s in zip(ROOTS,train_seal["rows"],seal["rows"],train["rows"],score["rows"],strict=True):
        fit,qual = training_pair(root,pre)
        terminal = load_unit("score",root,post["score"])
        same(train_summary(root,pre,fit,qual),t,"training summary")
        same(score_summary(root,post,pre,terminal),s,"score summary")
    ids = [core.dev.sha(g.encode()) for g in panel["games"]]
    return dict(stats.analyze(train["rows"],score["rows"],ids),freeze=freeze,train_audit=seal["prior"],
                score_audit=pin,seconds=dict(train=train_seal["elapsed"],train_audit=train["elapsed"],
                                             score=seal["elapsed"],score_audit=score["elapsed"]))


def interrupted(phase):
    check(phase in PHASES, "phase")
    counts = core.Counter()
    for p in (OUT/phase).glob("*/*.jsonl"):
        for line in p.read_bytes().splitlines(keepends=True):
            counts[json.loads(line)["op"] if line.endswith(b"\n") else "torn"] += 1
    return dict(phase=phase,events=dict(counts),resumable=False)


def main(args):
    os.umask(0o077)
    if args == ["freeze"]:
        return dict(sha256=write(FREEZE,declaration()))
    cmd,freeze,*extra = args
    verify(freeze)
    if cmd == "verify" and not extra:
        return dict(verified=freeze,streams=len(ROOTS),cells=160,episodes=1280)
    if cmd in ("analysis","interruption") and len(extra) == 1:
        return analysis(freeze,extra[0]) if cmd == "analysis" else interrupted(extra[0])
    phase,*pins = extra
    check(phase in PHASES and len(pins) == int(phase=="score")+int(cmd!="issue"),"stage arguments")
    earlier = pins[-1] if phase == "score" else None
    if cmd == "issue":
        return admission(freeze,phase,earlier)
    return stage(cmd,freeze,phase,pins[0],earlier)


if __name__ == "__main__":
    print(json.dumps(main(sys.argv[1:]),sort_keys=True,allow_nan=False))
