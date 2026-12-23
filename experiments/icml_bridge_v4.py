"""Single-launch B4 supervisor. Freeze validation grants no execution or terminal access."""
from collections import Counter
from hashlib import sha256
from importlib.metadata import version
import json
import multiprocessing as mp
import os
from pathlib import Path
import signal
import sys
import tempfile
from time import monotonic

from experiments import icml_analysis_v4 as stats
from experiments import icml_bridge_core_v4 as core
from experiments import icml_review_v3 as evidence
from experiments.alfworld_kecrl_v36_custody import landlock
from experiments.icml_bridge_dev_v2 import m, p
from experiments.icml_claims_v1 import B_ROOTS, require
from experiments.icml_custody_v3 import ALLOC, k

ROOT = k.ROOT
OUT = evidence.STORAGE/"results/icml-bridge-v4-20261219"
FREEZE = ROOT/"configs/icml_bridge_freeze_v4.json"
PAIRS = "a2b73098ca22a9778367a94a497a4b1f8bc2efd16a25093abf65bc3842429164"
AUDIT = "7b659e9f3c615d5785c40a260753b6bc907aa3148bb2b3931439d34e4e5e3e5b"
ORDER = [(r, a) for i, r in enumerate(B_ROOTS) for a in ("CD" if i%2 == 0 else "DC")]
ASSETS = Path(sys.prefix)/"lib/python3.10/site-packages/crafter/assets"
STAGES = ("train", "score")
PLAN = dict(schema="icml-b4", roots=list(B_ROOTS), phases=list(STAGES), order=[list(t) for t in ORDER],
            release=False, pairs=PAIRS, knowledge_audit=AUDIT, identities=evidence.INDEX,
            probe_cap=1586, arm_caps=core.ARM_CAPS, trial_cap=12, composition_cap=24,
            slots=list(p.SLOTS), support=12, qualification=48, retention_each=8, reserve=48,
            reuse="wood_open->wood_refill", one_fallback=True, optimizer="Adam", lr=.018, updates=48,
            seed_base=2026122612, seed_stride=10, score_per_stratum=12, layers=list(p.STRATA),
            max_seconds_per_unit_phase=core.MAX_SECONDS, stop_on_fault=True, restart=False,
            delta=1/24, alpha=.025, critical_t47=2.0117405137297655, zero_variance="estimate_only",
            gates=["lower975(D-C success)>-1/24","lower975(C-D steps)>0"], output=str(OUT))


def hashfile(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def put(path, value):
    encoded = p.canonical(value)
    with path.open("xb") as f:
        f.write(encoded)
        f.flush()
        os.fsync(f.fileno())
    return p.digest(encoded)


def runtime():
    require(os.environ.get("CUDA_VISIBLE_DEVICES") == "" and all(os.environ.get(x) == "1"
            for x in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS")), "CPU single thread")
    return dict(executable=sys.executable, interpreter=hashfile(sys.executable), python=sys.version,
                packages={k:version(k) for k in ("torch","numpy","Pillow","crafter","opensimplex","imageio")},
                assets=str(ASSETS), device="cpu", threads=1)


def declaration():
    sources = k.native_source_hashes()
    files = [ROOT/"docs/icml-bridge-protocol-v4-2026-12-19.md", ROOT/"tests/test_icml_bridge_v4.py",
             ROOT/"experiments/icml_bridge_fixture_v4.py", ROOT/"experiments/icml_bridge_v4.py"]
    for module in tuple(sys.modules.values()):
        path = getattr(module, "__file__", "")
        if path and str(path).endswith(".py") and any(
                Path(path).resolve().is_relative_to(ROOT/d) for d in ("experiments","src")):
            files.append(Path(path).resolve())
    sources.update({str(f): hashfile(f) for f in files})
    return dict(protocol=PLAN, runtime=runtime(), sources=sources)


def verify(fingerprint):
    require(FREEZE.resolve() == FREEZE and OUT.resolve() == OUT, "storage drift")
    document = p.read(FREEZE, fingerprint)
    require(document == declaration() and stats.LIMITS == core.ARM_CAPS
            and p.read_pin(m.DEVELOPMENT_BINDING)["assets"] == str(ASSETS), "frozen inputs changed")
    pairs = p.read(evidence.LOG/"pairs.json", PAIRS)
    require(pairs == evidence.bridge(AUDIT) and pairs["bridge_released"] is False, "knowledge lineage")
    return {row["root"]: row for row in pairs["rows"]}, pairs["projections"]


def check_grant(data, phase, freeze, prerequisite):
    require(phase in STAGES and (prerequisite is None if phase == "train" else evidence.digest(prerequisite)),
            "missing prior audit")
    expected = dict(schema="icml-b4-grant", phase=phase, freeze=freeze, prerequisite=prerequisite,
                    output=str(OUT/phase), authorized=True, terminal_access=phase=="score", roots=list(B_ROOTS))
    require(evidence.digest(freeze) and p.canonical(data) == p.canonical(expected),
            "wrong stage, cohort, freeze, or release")


def grant(phase, digest, freeze, prerequisite):
    path = ROOT/f"configs/icml_bridge_v4_{phase}_release.json"
    require(path.resolve() == path and path.is_file() and evidence.digest(digest), "separate release required")
    check_grant(p.read(path,digest), phase, freeze, prerequisite)


def unpack(data, phase, root):
    groups, frames, seeds, families = {}, {}, set(), set()
    if phase == "train":
        require(len(data) == 416, "training roster size")
        records = data
    else:
        require(phase == "score" and set(data) == {"rows","first_rgb"} and len(data["first_rgb"]) == 24,
                "composition only")
        m.check_coverage(data["rows"], [root], [p.COMPOSITION])
        records = [dict(group=p.COMPOSITION,row=t,first_rgb=data["first_rgb"][t["scene_id"]]) for t in data["rows"]]
    for item in records:
        row, role, first = item["row"], item["group"], item["first_rgb"]
        m._validate_row(row)
        name = row["scene_id"]
        require(row["root"] == root and name not in frames and evidence.digest(first)
                and row["seed"] not in seeds and row["family"] not in families, "scene provenance")
        if phase == "train":
            require(role in (*m.NONTERMINAL,"fallback") and row["slot"] in p.SLOTS and
                    row["role"] == (p.QUALIFICATION if role == "fallback" else role)
                    and (role != "fallback" or row["slot"] == "wood_refill"), "training role")
        key = "fallback" if role == "fallback" else role+"/"+row["slot"]
        group = groups.setdefault(key, [])
        require(row["number"] == len(group), "trial order")
        group.append(row)
        seeds.add(row["seed"])
        families.add(row["family"])
        frames[name] = first
    require(len(set(frames.values())) == len(records), "RGB collision")
    if phase == "train":
        expected = {f"{role}/{slot}": count for role in m.NONTERMINAL
                    for slot,count in m.ROSTER[role].items() if slot != "chain"}
        require({key:len(g) for key,g in groups.items()} == dict(expected, fallback=48), "role counts")
    return groups, frames


def paths(phase, root, arm):
    folder = OUT/phase/f"{root}-{arm}"
    require(folder.resolve() == folder, "output symlink")
    return folder, folder/"unit.json", folder/"events.jsonl"


def read_unit(phase, key, ref):
    folder, path, journal = paths(phase,*key)
    require(ref["key"] == list(key) and ref["journal"] == hashfile(journal)
            and path.resolve() == path and journal.resolve() == journal, "unit chain")
    return p.read(path, ref["raw"])


def boundary(folder, writing):
    scratch = Path(tempfile.mkdtemp(dir=os.environ["TMPDIR"]))
    require(scratch.resolve().is_relative_to(Path(os.environ["TMPDIR"]).resolve()), "scratch")
    os.environ.update(TMPDIR=str(scratch), TEMP=str(scratch), TMP=str(scratch))
    tempfile.tempdir = str(scratch)
    landlock([ROOT/"src",ROOT/"experiments",Path(sys.prefix),Path("/usr"),Path("/etc"),
              Path("/proc"),Path("/sys"),Path("/dev/urandom"),Path("/dev/random"),folder],
             [scratch,Path("/dev/null"),Path("/dev/shm")] + ([folder] if writing else []))


def audit_receipt(phase, key, value):
    response = dict(key=list(key), summary=value["summary"], seconds=value["seconds"])
    if phase == "train":
        support = {k:v for k,v in value["stages"].items() if k.startswith(p.SUPPORT+"/")}
        require(set(support) == {p.SUPPORT+"/"+s for s in p.SLOTS}, "missing support")
        response["support_trials"] = p.digest(p.canonical(support))
    return response


def worker(phase, key, binding, projection, train_ref, replay_ref, access, pipe):
    os.setsid()
    freeze, release, prerequisite, seal = access
    require(phase in STAGES and key in ORDER, "unit identity")
    grant(phase,release,freeze,prerequisite)
    require(hashfile(FREEZE) == freeze and (seal is None) == (replay_ref is None), "worker binding")
    index = ORDER.index(key)
    if seal is not None:
        reference = p.read(OUT/phase/"seal.json", seal)
        require(reference["rows"][index] == replay_ref and reference["release"] == release
                and reference["prerequisite"] == prerequisite, "replay scope")
    if phase == "score":
        raw, _ = prior("train",freeze,prerequisite)
        require(raw["rows"][index] == train_ref, "unverified training output")
    else:
        require(train_ref is None and projection is None, "training data scope")
    pairs = p.read(evidence.LOG/"pairs.json", PAIRS)
    require(binding == pairs["rows"][B_ROOTS.index(key[0])] and (phase == "train" or
            projection == pairs["projections"][binding["knowledge"]]), "worker knowledge")
    root, arm = key
    role = "nonterminal" if phase == "train" else "terminal"
    path = ALLOC/role/f"{root}.json"
    require(path.resolve() == path and binding["root"] == root, "role path")
    groups, frames = unpack(p.read(path, binding["identities"][role]), phase, root)
    folder, raw, journal = paths(phase,*key)
    kw = {}
    if phase == "score":
        kw = dict(training=read_unit("train", key, train_ref), view=projection)
    if replay_ref is None:
        folder.mkdir()
    else:
        kw["saved"] = read_unit(phase, key, replay_ref)
    core.synth.cpu()
    boundary(folder, replay_ref is None)
    value = core.phase_run(phase, root, arm, "native", groups, frames, ASSETS, journal, **kw)
    if replay_ref is None:
        with journal.open("rb") as f:
            os.fsync(f.fileno())
        response = dict(key=list(key), raw=put(raw,value), journal=hashfile(journal))
    else:
        response = audit_receipt(phase, key, value)
    pipe.send(response)
    pipe.close()


def supervise(*args):
    ctx = mp.get_context("fork")
    receiver, sender = ctx.Pipe(duplex=False)
    process = ctx.Process(target=worker, args=(*args,sender))
    process.start()
    sender.close()
    try:
        require(receiver.poll(core.MAX_SECONDS), "unit deadline")
        result = receiver.recv()
        process.join(15)
        require(process.exitcode == 0, "unit failure")
        return result
    finally:
        receiver.close()
        if process.is_alive():
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                process.kill()
            process.join()


def paired_train(rows):
    paired = stats.matrix([dict(row, root=row["key"][0],arm=row["key"][1]) for row in rows], B_ROOTS,"CD")
    for root in B_ROOTS:
        for arm in "CD":
            stats.validate_training(arm, paired[root,arm]["summary"])
        require(evidence.digest(paired[root,"C"]["support_trials"]) and
                paired[root,"C"]["support_trials"] == paired[root,"D"]["support_trials"] and
                paired[root,"C"]["summary"]["support"] == paired[root,"D"]["summary"]["support"],
                "support mismatch")


def prior(phase, freeze, digest):
    path = OUT/phase/"audit.json"
    require(path.resolve() == path and evidence.digest(digest), "missing audit seal")
    audit = p.read(path,digest)
    raw = p.read(path.parent/"seal.json", audit["seal"])
    require(audit["freeze"] == raw["freeze"] == freeze and audit["phase"] == raw["phase"] == phase
            and [r["key"] for r in audit["rows"]] == [r["key"] for r in raw["rows"]] ==
            [list(t) for t in ORDER], "seal drift")
    grant(phase,raw["release"],freeze,raw["prerequisite"])
    return raw, audit


def stage(phase, freeze, admission, earlier, bindings, views, replay):
    require(phase in STAGES and evidence.digest(admission), "unknown phase or admission")
    area = OUT/phase
    require(area.resolve() == area and os.path.ismount("/data") and os.access(OUT.parent,os.W_OK),
            "mounted writable phase directory")
    if replay:
        sealed = p.read(area/"seal.json", admission)
        require(sealed["phase"] == phase and sealed["freeze"] == freeze and sealed["prerequisite"] == earlier
                and [r["key"] for r in sealed["rows"]] == [list(t) for t in ORDER], "execution seal")
        grant(phase, sealed["release"], freeze, earlier)
    else:
        grant(phase, admission, freeze, earlier)
    training = prior("train", freeze, earlier)[0] if phase == "score" else None
    if not replay:
        if phase == "train":
            OUT.mkdir(mode=0o700)
        area.mkdir(mode=0o700)
    else:
        require(not (area/"audit.json").exists(), "already audited")
    started = monotonic()
    rows = []
    for index, key in enumerate(ORDER):
        root, arm = key
        binding = bindings[root]
        view = views[binding["knowledge"]] if training else None
        train_ref = training["rows"][index] if training else None
        replay_ref = sealed["rows"][index] if replay else None
        if not replay:
            put(area/f"claim-{root}-{arm}.json", dict(phase=phase, key=list(key), freeze=freeze,
                                                     release=admission, prerequisite=earlier))
        access = (freeze, sealed["release"] if replay else admission, earlier, admission if replay else None)
        row = supervise(phase,key,binding,view,train_ref,replay_ref,access)
        require(row["key"] == list(key), "unit order")
        rows.append(row)
    doc = dict(phase=phase, freeze=freeze, rows=rows, elapsed=monotonic()-started)
    if replay:
        if phase == "train":
            paired_train(rows)
        return put(area/"audit.json", dict(doc, seal=admission))
    return put(area/"seal.json",dict(doc,release=admission,prerequisite=earlier))


def analyze(freeze, score_audit, bindings):
    sealed, scored = prior("score", freeze, score_audit)
    _, trained = prior("train", freeze, sealed["prerequisite"])
    paired_train(trained["rows"])
    rows = []
    for (root, arm), train, score in zip(ORDER, trained["rows"], scored["rows"], strict=True):
        b = bindings[root]
        rows.append(dict(root=root,arm=arm,train=train["summary"],score=score["summary"],
                         train_seconds=train["seconds"],score_seconds=score["seconds"],
                         snapshot=b["snapshot"],knowledge=b["knowledge"],probe=b["charge_each"]))
    return dict(stats.analyze(rows,list(bindings.values())), freeze=freeze, score_audit=score_audit,
                train_audit=sealed["prerequisite"], pairs=PAIRS)


def interruption(phase):
    require(phase in STAGES, "phase")
    result = Counter()
    for root, arm in ORDER:
        folder, raw, journal = paths(phase, root, arm)
        if journal.exists():
            state = core.inspect_journal(journal)
            result.update(state["attempted"])
            result["incomplete"] += int(state["pending"] is not None)
            result["unsealed"] += int(not raw.exists())
    return dict(phase=phase, attempts=dict(result), resumable=False)


def main(args):
    os.umask(0o077)
    command, freeze, *extra = args
    bindings, views = verify(freeze)
    if command == "verify" and not extra:
        return dict(roots=len(bindings), frozen=True, released=False)
    if command == "interruption" and len(extra) == 1:
        return interruption(extra[0])
    if command == "analysis" and len(extra) == 1:
        return analyze(freeze, extra[0], bindings)
    require(command in ("run","audit") and len(extra) in (2,3), "mode")
    phase, admission, *prior_digest = extra
    require(len(prior_digest) == (phase == "score"), "prior phase")
    return dict(sha256=stage(phase,freeze,admission,prior_digest[0] if prior_digest else None,
                            bindings,views,command=="audit"))


if __name__ == "__main__":
    print(json.dumps(main(sys.argv[1:]), allow_nan=False, sort_keys=True))
