"""B4 offline gates. No access to real identities, training, or native evaluation."""
import pytest

from experiments import icml_bridge_v4 as run
from experiments import icml_bridge_dev_v2 as old
from experiments import icml_analysis_v4 as analysis
from experiments.icml_bridge_v4 import B_ROOTS, core, p


def summary(arm):
    extended = arm == "D"
    slots = [s for s in p.SLOTS if s != "wood_refill" or not extended]
    checks = {p.QUALIFICATION+"/"+s: "passed" for s in slots}
    charges = dict(support=200, qualification=1200 if extended else 1500, retention=50)
    if extended:
        checks["reuse"] = "passed"
        charges["reuse"] = 300
    return dict(registered=sorted(slots), extended=extended, checks=checks, retention=[8,8],
                channels=charges, steps=sum(charges.values()), updates=len(slots)*48,
                support={s:p.digest(p.canonical(s)) for s in p.SLOTS})


def score(root, arm, delta=0):
    wins = 20 + (delta if arm == "D" else 0)
    outcomes = [dict(scene_id=f"icml-b3/{root}/composition/{i}", layer=p.STRATA[i//12],
                     success=i<wins) for i in range(24)]
    return dict(steps=240 if arm=="C" else 200+root%3, calls=24 if arm=="D" else 0, outcomes=outcomes)


@pytest.fixture
def matrix():
    bindings, rows = [], []
    for root in B_ROOTS:
        prefix = dict(root=root, knowledge="a"*64, snapshot=f"{root:064x}")
        bindings.append(dict(prefix, charge_each=1378))
        for arm in "CD":
            rows.append(dict(prefix,arm=arm,probe=1378,train=summary(arm),
                             score=score(root,arm,root%3-1),train_seconds=14.,score_seconds=2.))
    return rows,bindings


def test_paired_t_and_costs(matrix):
    rows, bindings = matrix
    result = analysis.analyze(rows[::-1], bindings)
    assert result["noninferior"] and result["saves_steps"]
    assert result["arms"]["D"]["extended"] == 48 and result["arms"]["D"]["calls"] == 1152
    assert result["updates_C_D"] == 2304 and result["total_steps_C_D"] == 48*39
    assert result["arms"]["C"]["channels"]["probe"] == 66144
    assert result["unique_physical_steps"] == sum(v["steps"] for v in result["arms"].values())-66144
    half = 2.0117405137297655*(32/(47*48))**.5
    assert result["success_D_C"]["lower975"] == pytest.approx(-half/24)
    assert result["total_ci95"] == pytest.approx([(39-half)*48,(39+half)*48])


def test_gate_blocks_saving(matrix):
    rows, bindings = matrix
    for r in rows:
        r["score"] = score(r["root"],r["arm"],-1-r["root"]%2)
    data = analysis.analyze(rows,bindings)
    assert data["steps_C_D"]["lower975"] > 0 and not data["step_test_open"] and not data["saves_steps"]


def test_exact_boundary_and_zero_variance(matrix):
    rows, bindings = matrix
    for row in rows:
        row["score"] = dict(score(row["root"],row["arm"],-1),steps=240)
    result = analysis.analyze(rows,bindings)
    assert result["success_D_C"]["ci95"] is None and not result["noninferior"]
    assert result["total_ci95"] is None and not result["saves_steps"]
    assert not analysis.passes({"lower975":-1/24},-1/24)


@pytest.mark.parametrize("fault",["missing","duplicate","wrong_probe","double","arm","layer","support",
                                  "calls","leak","partial","extension","unknown","optimizer","duration"])
def test_wrong_results_are_rejected(matrix, fault):
    rows, bindings = matrix
    a,b = rows[:2]
    if fault == "missing":
        rows.pop()
    elif fault == "duplicate":
        rows.append(a)
    elif fault == "wrong_probe":
        a["probe"] = 1200
    elif fault == "double":
        a["train"]["steps"] += 1
    elif fault == "arm":
        b["arm"] = "C"
    elif fault == "layer":
        a["score"]["outcomes"][0]["layer"] = p.STRATA[1]
    elif fault == "support":
        a["train"]["support"]["forge_stone"] = "b"*64
    elif fault == "calls":
        a["score"]["calls"] = 1
    elif fault == "leak":
        a["score"]["outcomes"][1]["scene_id"] = "support"
    elif fault == "partial":
        a["score"]["outcomes"].pop()
    elif fault == "extension":
        b["train"]["extended"] = False
    elif fault == "unknown":
        a["train"]["checks"]["extra"] = "passed"
    elif fault == "optimizer":
        b["train"]["updates"] = 288
    elif fault == "duration":
        a["train_seconds"] = float("nan")
    with pytest.raises(ValueError):
        analysis.analyze(rows,bindings)


def test_reserve_only_after_reuse():
    train = summary("C")
    slot = p.QUALIFICATION+"/wood_refill"
    train["checks"].pop(slot)
    train["checks"].update(reuse="failed", fallback="passed")
    train["channels"].update(qualification=1200, reuse=576, fallback=352)
    train["steps"] = sum(train["channels"].values())
    analysis.validate_training("D",train)
    train["checks"]["reuse"] = "passed"
    with pytest.raises(ValueError):
        analysis.validate_training("D",train)


def test_journal_failure_counts_and_rejects_replay(tmp_path):
    path = tmp_path/"events"
    journal = core.Journal(path, "fallback")
    def fail():
        raise RuntimeError("interrupted")
    budget = core.e.Budget(journal)
    with pytest.raises(RuntimeError):
        budget.call(p.QUALIFICATION,"step","case",fail,action=0)
    state = core.inspect_journal(path)
    assert state["completed"] == {} and state["attempted"] == {"step":1}
    assert state["pending"]["phase"] == "fallback"
    with pytest.raises(ValueError):
        core.inspect_journal(path,complete=True)


def test_journal_drift(tmp_path):
    path = tmp_path/"events"
    journal = core.Journal(path,"main")
    budget = core.e.Budget(journal)
    for kind in ("trial","construct","reset","rebuild"):
        budget.call(p.COMPOSITION,kind,"case")
    budget.call(p.COMPOSITION,"step","case",action=1)
    doc = dict(events=journal.events,pid=core.os.getpid(),trials=[dict(scene_id="case",trace=[1])])
    core.check_journal(path,doc)
    path.write_bytes(path.read_bytes()*2)
    with pytest.raises(ValueError):
        core.check_journal(path,doc)


def test_role_roster():
    groups = old.roster(core.DEV, 920000000, "dev-b2")
    terminal = groups.pop(f"{p.COMPOSITION}/chain")
    rows = [dict(group=key.split("/")[0],row=row,first_rgb=p.digest(p.canonical(row)))
            for key,group in groups.items() for row in group]
    assert run.unpack(rows,"train",core.DEV)[0] == groups
    end = dict(rows=terminal, first_rgb={r["scene_id"]:p.digest(p.canonical(r)) for r in terminal})
    assert len(run.unpack(end,"score",core.DEV)[1]) == 24
    rows[-1]["row"] = terminal[0]
    with pytest.raises(ValueError):
        run.unpack(rows,"train",core.DEV)


def test_stage_admission(tmp_path,monkeypatch):
    monkeypatch.setattr(run.os.path,"ismount",lambda _:True)
    monkeypatch.setattr(run,"ROOT",tmp_path)
    monkeypatch.setattr(run,"OUT",tmp_path/"out")
    pin = "1"*64
    data = dict(schema="icml-b4-grant",phase="train",freeze=pin,prerequisite=None,
                output=str(run.OUT/"train"),authorized=True,terminal_access=False,roots=list(B_ROOTS))
    run.check_grant(data,"train",pin,None)
    for bad in (dict(data,terminal_access=True),dict(data,authorized=1),dict(data,freeze="a"*64)):
        with pytest.raises(ValueError):
            run.check_grant(bad,"train",pin,None)
    with pytest.raises(ValueError):
        run.check_grant(data,"score",pin,None)
    with pytest.raises(ValueError,match="release"):
        run.stage("score",pin,pin,pin,{}, {},False)
    assert not run.OUT.exists()


def test_full_offline_supervisor(tmp_path,monkeypatch,matrix):
    # Only fake per-unit summaries. Grants and all files are scoped to the pytest directory.
    monkeypatch.setattr(run.os.path,"ismount",lambda _:True)
    monkeypatch.setattr(run,"ROOT",tmp_path)
    monkeypatch.setattr(run,"OUT",tmp_path/"fake")
    monkeypatch.setattr(run,"grant",lambda *args: None)
    _, data = matrix
    bindings = {r["root"]:r for r in data}
    freeze = "b"*64
    release = "c"*64
    views = {"a"*64:{}}
    def fixture(phase,key,binding,view,train_ref,replay_ref,access):
        root,arm = key
        if replay_ref is None:
            return dict(key=list(key), raw="a"*64, journal="b"*64)
        return dict(key=list(key),support_trials="d"*64,summary=summary(arm) if phase=="train" else score(root,arm,root%3-1),seconds=1.)
    monkeypatch.setattr(run,"supervise",fixture)
    before = None
    for phase in run.STAGES:
        raw = run.stage(phase,freeze,release,before,bindings,views,False)
        with pytest.raises(FileExistsError):
            run.stage(phase,freeze,release,before,bindings,views,False)
        before = run.stage(phase,freeze,raw,before,bindings,views,True)
    assert run.analyze(freeze,before,bindings)["saves_steps"]
    (run.OUT/"train"/"audit.json").write_text("{}")
    with pytest.raises(ValueError):
        run.analyze(freeze,before,bindings)


def test_seeds_are_disjoint():
    assert len({core.fit_seed(r,s) for r in B_ROOTS for s in p.SLOTS}) == 288
