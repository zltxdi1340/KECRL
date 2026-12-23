"""Synthetic regressions. No formal grants or game access."""
import copy

import pytest

from experiments import icml_alf_v6 as run

core, stats = run.core, run.stats


def design():
    train, scores = [], []
    for j,r in enumerate(stats.ROOTS):
        t = dict(root=r, initial=str(r), snapshot=str(r), arms={}, physical=60)
        score = dict(root=r,train=str(r),arms={},physical=32)
        for i,arm in enumerate(stats.ARMS):
            t["arms"][arm] = dict(k=i%2,s=i//2,target_updates=0,ordinary_updates=48,source_updates=i//2,
                                  source_gradients=2*(i//2),steps=40,target_registered=bool(i//2),registrations=4+i//2)
            score["arms"][arm] = [dict(scene=k,steps=1,success=i==3 and j<20,calls=1,executed=1) for k in range(8)]
        train.append(t)
        scores.append(score)
    return train,scores,list(range(8))


def test_interaction():
    result = stats.analyze(*design())
    effect = result["interaction"]
    assert effect["synergy"] and effect["mean"] == .5
    assert effect["lower975"] == pytest.approx(.5-2.0226909200367604*.5/(39**.5))
    assert result["physical"] == 92*40 and result["charged"] == 192*40
    assert result["arms"]["Full"]["rate"] == .5
    assert stats.interval([.5]*40)["ci95"] is None and not stats.interval([.5]*40)["synergy"]
    assert not stats.interval([-.125,.125]*20)["synergy"]
    with pytest.raises(ValueError):
        stats.interval([.5]*1280)


def test_no_substitution_or_exclusions():
    for change in (
        lambda t,s,p:t.pop(),
        lambda t,s,p:s[1].update(root=t[0]["root"]),
        lambda t,s,p:s[0].update(train="bad"),
        lambda t,s,p:t[1].update(initial=t[0]["initial"]),
        lambda t,s,p:p.reverse(),
        lambda t,s,p:s[0]["arms"]["Static"].pop(),
        lambda t,s,p:s[0]["arms"]["Static"][0].update(steps=61),
        lambda t,s,p:s[0]["arms"]["Full"][1].update(success=1),
        lambda t,s,p:t[0]["arms"]["Full"].update(target_updates=1),
        lambda t,s,p:t[0]["arms"]["K-only"].update(steps=101),
    ):
        data = design()
        change(*data)
        with pytest.raises(ValueError):
            stats.analyze(*data)


def test_grant_order_and_first_write(tmp_path,monkeypatch):
    monkeypatch.setattr(run,"OUT",tmp_path)
    monkeypatch.setattr(run,"grant_path",lambda phase:tmp_path/f"{phase}.json")
    freeze, prior = "a"*64,"b"*64
    with pytest.raises(ValueError):
        run.grant_data(freeze,"score",None)
    with pytest.raises(ValueError):
        run.grant_data(freeze,"train",prior)
    with pytest.raises(FileNotFoundError):
        run.admission(freeze,"score",prior)
    assert not run.grant_path("score").exists()
    release = run.admission(freeze,"train",None)
    with pytest.raises(FileExistsError):
        run.admission(freeze,"train",None)
    run.grant(freeze,"train",release["sha256"],None)
    with pytest.raises(ValueError):
        run.grant(prior,"train",release["sha256"],None)


def test_journal_boundaries():
    rows = [dict(op="enter",game="g",kind="reuse"),dict(op="reset",key="s"),
            dict(op="initial",text=""),dict(op="step",action="inventory"),
            dict(op="feedback",reward=0,terminated=False,truncated=False,text=""),dict(op="exit")]
    def play(entries,kind="reuse"):
        j = core.Journal({"g":["reuse"]},60,replay=entries)
        with j.open(j.book,"g",kind) as env:
            env.reset("s")
            env.step("inventory")
        return j.finish()
    assert play(rows)["cost"]["total"] == 1
    with pytest.raises(ValueError):
        play(rows,"training")
    with pytest.raises(ValueError):
        play(rows+rows)
    with pytest.raises(ValueError):
        play(rows[:3]+[dict(op="step",action="look")]+rows[4:])
    with pytest.raises((ValueError,RuntimeError)):
        play(rows[:-1])


def test_three_floors_and_weight_substitution():
    from dataclasses import asdict
    from experiments.alfworld_kecrl_v4_control import request
    key = request("go","drawer 1").key
    blob = core.a.BoundPolicy().frozen()
    stamp = core.dev.sha(blob)
    train = dict(keys={n:asdict(key) for n in core.ORDER},
                 fits=[dict(weights={n:blob.hex() for n in core.ORDER})])
    row = dict(sha=stamp,registered=stamp,votes=[dict(floor=f,result="success") for f in core.QUAL])
    qual = dict(gates=[{n:copy.deepcopy(row) for n in core.ORDER}])
    for field in ("sha","registered","floor"):
        bad = copy.deepcopy(qual)
        target = bad["gates"][0][core.ORDER[0]]
        if field == "floor":
            target["votes"][0]["floor"] = core.QUAL[1]
        else:
            target[field] = "0"*64
        with pytest.raises(ValueError):
            core.restore(train,bad,0,core.QUAL)


def test_interruption_without_restart(monkeypatch,tmp_path):
    monkeypatch.setattr(run,"OUT",tmp_path)
    folder = tmp_path/"train"/"unit"
    folder.mkdir(parents=True)
    (folder/"fit.jsonl").write_bytes(b'{"op":"step"}\n{')
    assert run.interrupted("train") == dict(phase="train",events={"step":1,"torn":1},resumable=False)


def test_incomplete_audit_and_score_release(tmp_path, monkeypatch):
    monkeypatch.setattr(run,"OUT",tmp_path)
    monkeypatch.setattr(run,"grant_path",lambda phase:tmp_path/f"{phase}.json")
    folder = tmp_path/"train"
    folder.mkdir()
    freeze = "0"*64
    audit = dict(freeze=freeze,phase="train",rows=[dict(root=r) for r in run.ROOTS[:-1]])
    pin = run.write(folder/"audit.json",audit)
    with pytest.raises(ValueError):
        run.admission(freeze,"score",pin)
    assert not run.grant_path("score").exists()


def test_actual_controlled_inits():
    _, a = core.init(123,False)
    _, b = core.init(123,True)
    _, other = core.init(124,True)
    assert a == b != other
