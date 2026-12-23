"""No native construction or previous run output required."""
import json
from functools import partial

import pytest
from experiments import dual_crafter_analysis_v1 as a
from experiments import dual_crafter_dev_v1 as d

W, S = a.SKILLS


def test_selective_learning_and_free_access():
    gains = {W:.6,S:.8}
    rates = {None:.1,W:.9,S:.1}
    assert a.choose(gains,rates,'coupled') == [W,'test']
    assert a.choose(gains,rates,'coupled',budget=1) == [S]
    assert a.choose(gains,rates,'coupled',budget=0) == []
    assert a.choose(gains,{k:1 for k in rates},'coupled') == ['test',S]
    assert a.choose(gains,rates,'knowledge_only',False) == []
    assert a.choose(gains,rates,'coupled',False) == [W,S]
    assert a.choose({W:0,S:-1},{None:0,W:0,S:0},'coupled') == []


def test_stop_and_bad_provenance(tmp_path):
    with pytest.raises(ValueError):
        a.choose({W:0,S:0},{None:1,W:2,S:0},'coupled')
    (tmp_path/'plan').mkdir()
    (tmp_path/'plan/records.json').write_text('{}')
    (tmp_path/'plan/done.json').write_text(json.dumps(dict(sha='wrong')))
    with pytest.raises(ValueError,match='unbound'):
        a.read(tmp_path,'plan')
    path=tmp_path/'journal'
    path.write_text('{"event":"begin"}\n')
    with pytest.raises(ValueError,match='torn'):
        d.audit_counts(path, {}, {}, {}, None)


def test_distinct_fixtures_and_matched_access():
    rows = []
    for root in d.ROOTS:
        groups = d.groups(root)
        rows.extend(r for k,g in groups.items() if not k.startswith('provided/') for r in g)
        for q,(slot,_,_) in d.QUESTIONS.items():
            for lo,hi in zip(groups['probe/'+q],groups['provided/'+q],strict=True):
                assert lo['tiles']==hi['tiles'] and lo['seed']==hi['seed']
                assert [y-x for x,y in zip(lo['start'],hi['start'],strict=True)] == [
                    int(slot==W),int(slot==S),0,0]
    assert len(rows)==732
    for key in ('seed','family','scene_id'):
        assert len(set(r[key] for r in rows))==len(rows)


@pytest.mark.parametrize('q',list(d.QUESTIONS))
def test_missing_probe_is_not_evidence_without_preparation(q):
    ground = d.public.Ground(d.ASSETS)
    factory = lambda r,role,budget,limit:d.public.Virtual(r,role,budget,limit,ground)
    row = d.groups(d.ROOTS[0])['probe/'+q][0]
    item = d.QUESTIONS[q][1]
    class Idle:
        sha256='idle'
        def act(self,features):
            return 5
    with d.override(d.p,{'DEV_ROOTS':d.ROOTS}), d.kernel.scope(None):
        failed = d.episode(row,Idle(),item,ground,factory,d.e.Budget())
        assert failed['status']=='action_contract' and failed['outcome'] is None
        assert len(failed['trace'])==1
        passed = d.episode(row,'rule',item,ground,factory,d.e.Budget())
        assert passed['outcome']==1 and passed['acquired']
        assert passed['trace'][0]['goal']==passed['trace'][-1]['goal']=='experimental_submit'
        assert any(t['action']==4 for t in passed['trace'])


def test_no_visibility_of_withheld_combination_or_own_root():
    panel={}
    for r in a.ROOTS:
        obs={f'ability/{s}/{m}':dict(ok=int(m=='licensed'),n=1) for s in (W,S) for m in ('licensed','cold')}
        for q in a.NEEDS:
            obs['provided/'+q]=dict(ok=1,n=1,steps=2)
            for m in ('cold','licensed'):
                obs['probe/'+q+'/'+m]=dict(ok=int(m=='licensed'),n=1,steps=2)
        panel[r]=dict(observed=obs,practice={s:dict(cost=1) for s in (W,S)})
    def actions():
        return [r['actions'] for r in a.decisions(panel) if r['root']==a.ROOTS[0]]
    before=actions()
    for r in a.ROOTS:
        panel[r]['observed']['probe/sw/licensed']['ok']=0
    panel[a.ROOTS[0]]['observed']['probe/ww/licensed']['ok']=0
    assert before==actions()
