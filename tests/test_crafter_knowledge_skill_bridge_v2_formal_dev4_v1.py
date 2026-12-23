from collections import Counter
from pathlib import Path
from types import SimpleNamespace
import pytest

from experiments import crafter_knowledge_skill_bridge_v2_formal_dev4_contract_v1 as c
from experiments import crafter_knowledge_skill_bridge_v2_formal_dev4_runner_v1 as run
from experiments import crafter_knowledge_skill_bridge_v2_formal_dev4_analysis_v1 as statistics
from experiments import crafter_knowledge_skill_bridge_v2_formal_dev4_synthetic_v1 as fixture

m,p,files=c.manifest,c.p,c.files


@pytest.fixture(scope='module')
def plans():
    dev,first,assets=m.development_inputs()
    official=m.generate_nonterminal()
    nontern=m._generate(m.SYNTHETIC_ROOTS,dev,first,assets)
    comp=[]
    for i,r in enumerate(m.SYNTHETIC_ROOTS):
        for n in range(24):
            comp.append(m._base_row(r,i,p.COMPOSITION,'chain',n,809000000+1000*i+n))
    rgb=m.rgb.fingerprints(comp,assets)
    digest=p.digest(p.canonical(m.composition_identity(comp,rgb)))
    return official,nontern,comp,rgb,digest,dev,first,assets


def make_header(*,native=False):
    roots=m.FORMAL_ROOTS if native else m.SYNTHETIC_ROOTS
    return dict(schema='crafter-bridge-v2-formal-dev4-cpu-v1',status='central_signed_formal_execution' if
        native else 'synthetic_test_only',backend='native' if native else 'synthetic',execution_allowed=True,
        roots=list(roots),device='cpu',threads=1,dev4=c.DEV4_BINDING,policy=c.POLICY,sources=[],
        analysis=c.ANALYSIS,nonterminal=c.NONTERM,manifest={},composition_identity_sha256='0'*64,
        knowledge_seal={},knowledge={str(r):{} for r in roots},unit_order=list(c.order(roots)),
        unit_caps={k:c.unitcap(k) for k in c.order(roots)},caps=c.initial(roots),
        max_attempts_per_unit=2,max_workers=4,max_unit_seconds=900,max_audit_seconds=1800,rss_limit_bytes=1<<30)


def test_formal_generator_only_three_roles(plans):
    official,*_=plans
    assert tuple(official['roots'])==m.FORMAL_ROOTS
    assert len(official['rows'])==5376 and len(set(official['first_rgb'].values()))==5376
    assert p.COMPOSITION not in {r['role'] for r in official['rows']}
    d=m._partition_ids(official['rows'],official['first_rgb'])
    old=m._partition_ids(plans[-3],plans[-2])
    assert all(not (d[k]&old[k]) for k in d)
    assert official==m.generate_nonterminal()


def test_merge_requires_independent_commitment_and_rejects_collision(plans):
    _official,nontern,comp,rgb,digest,dev,first,assets=plans
    args=dict(roots=m.SYNTHETIC_ROOTS,dev_rows=dev,dev_first=first,assets=assets)
    valid=m._merge(nontern,comp,rgb,digest,**args)
    assert len(valid['rows'])==5664 and set(row['role'] for row in valid['rows'])==set(p.ROLES)
    with pytest.raises(ValueError,match='commitment'):
        m._merge(nontern,comp,rgb,'a'*64,**args)
    overlap=[dict(comp[0],seed=nontern['rows'][0]['seed']),*comp[1:]]
    new_digest=p.digest(p.canonical(m.composition_identity(overlap,rgb)))
    with pytest.raises(ValueError,match='duplicate'):
        m._merge(nontern,overlap,rgb,new_digest,**args)


def test_48_units_and_budget_require_exact_central_header():
    data=make_header()
    assert c.validate_header(data,native=False)==m.SYNTHETIC_ROOTS
    assert c.initial(m.FORMAL_ROOTS)['trial']==16416
    assert c.initial(m.FORMAL_ROOTS)['step']==222336
    assert c.initial(m.FORMAL_ROOTS)['total_updates']==12672
    with pytest.raises(ValueError,match='central freeze'):
        c.validate_header(dict(data,unit_order=data['unit_order'][:-1]),native=False)
    with pytest.raises(ValueError,match='central freeze'):
        c.validate_header(dict(data,policy=dict(data['policy'],extra_prior_updates=64)),native=False)
    with pytest.raises(ValueError,match='caps'):
        c.validate_header(dict(data,caps=dict(data['caps'],step=222335)),native=False)


def test_wrong_sha_and_wrong_authority_fail_before_formal_payload(tmp_path,monkeypatch):
    path=tmp_path/'central.json'
    val=make_header()
    sha=files.commit(path,val)
    monkeypatch.setattr(c,'BINDING_PATH',path)
    requests=[]
    monkeypatch.setattr(c,'read_ref',lambda *args:requests.append(args))
    c.load_authority.cache_clear()
    with pytest.raises(ValueError,match='SHA256'):
        c.load_authority(path,'0'*64)
    with pytest.raises(ValueError,match='central freeze'):
        c.load_authority(path,sha)
    assert requests==[]


def reserved(tmp_path,monkeypatch):
    assert tmp_path.is_relative_to(c.ROOT)
    for name in ('OUT','LOG','WEIGHTS'):
        folder=tmp_path/name
        folder.mkdir()
        monkeypatch.setattr(run,name,folder)


def create_attempt(data,key,num,digest):
    out,log,weights=run.attempt_paths(num)
    folder=run.unit_path(out,key)
    folder.mkdir(parents=True)
    log.mkdir(parents=True)
    files.commit(log/'launch.json',dict(binding_sha256=digest,key=key,device='cpu',attempt=num,
                reservation=data['unit_caps'][key]))
    return folder,log


def test_resume_retains_verified_unit_and_bills_interrupted_attempt_once(tmp_path,monkeypatch):
    reserved(tmp_path,monkeypatch)
    data=make_header()
    data['caps']={k:min(c.CREDIT[k],n+50) for k,n in data['caps'].items()}
    key1,key2=data['unit_order'][:2]
    digest='2'*64
    complete,log=create_attempt(data,key1,1,digest)
    files.commit(complete/'receipt.json',dict(cost='from replay'))
    partial,_=create_attempt(data,key2,2,digest)
    journal=files.journal(partial/'physical.jsonl')
    event=dict(role=p.SUPPORT,kind='step',scene='test',sequence=1)
    journal(dict(event,event='begin'))
    journal(dict(event,event='finish'))

    def verify(n,k,claim,sha,roots):
        assert n==1 and k==key1 and roots==data['roots']
        return dict(counts={x:int(x=='step')*5 for x in c.initial(roots)},
                    receipt=c.pindoc(complete/'receipt.json'),key=k)

    done,h,count,bill=run.stocktake(data,digest,recover=True,validate=verify)
    assert set(done)=={key1}
    assert count==Counter({key1:1,key2:1})
    assert bill['lower']['step']==bill['upper']['step']==6
    assert run.stocktake(data,digest,recover=False,validate=verify)==(done,h,count,bill)
    assert key1 not in run.next_wave(data,done,4) and key2 in run.next_wave(data,done,4)
    (complete/'receipt.json').write_bytes(b'tampered\n')
    with pytest.raises(ValueError,match='readback SHA'):
        run.stocktake(data,digest,recover=True,validate=verify)


def test_recovery_reservation_includes_started_unknown_attempt(tmp_path,monkeypatch):
    reserved(tmp_path,monkeypatch)
    data=make_header()
    folder,_=create_attempt(data,data['unit_order'][0],1,'9'*64)
    put=files.journal(folder/'physical.jsonl')
    put(dict(event='begin',role=p.SUPPORT,kind='step',scene='test',sequence=1))
    _,_,_,cost=run.stocktake(data,'9'*64,recover=True)
    assert cost['lower']['step']==0 and cost['upper']['step']==1
    assert not cost['within_cap']


def test_fixed_sign_inference_and_bootstrap():
    assert statistics.sign_test([1]*12)['p_value']==2/4096
    assert statistics.sign_test([0]*12)==dict(positive=0,negative=0,ties=12,p_value=1.)
    units=[]
    for root in m.SYNTHETIC_ROOTS:
        for arm in p.ARMS:
            amount={'A':0,'B':4,'C':8,'D':8}[arm]
            term=[dict(root=root,arm=arm,scene_id=str(i),kind=p.STRATA[i//12],success=i%12<amount,
                       requests=[],fallback_calls=0) for i in range(24)]
            ret=[dict(scene_id=str(i),success=True) for i in range(8)]
            units.append(dict(root=root,arm=arm,terminal=term,reuse_probe=None,qualifications={},optimizer=[],
                retention=dict(before=ret,after=ret),costs=[dict(kind='update',count=240 if arm=='D' else 288)]))
    cover={f"{u['root']}/{u['arm']}":dict(passed=True) for u in units}
    out=statistics.summarize(units,m.SYNTHETIC_ROOTS,cost={},coverage=cover)
    assert out['episodes']==1152 and out['paired']['C-B']['bootstrap_ci95']==[1/3,1/3]
    assert out['paired']['D-C']['bootstrap_ci95']==[0,0] and out['saved_updates_C_minus_D']==576
    assert out['arm']['D']['retention']['fully_retained']
    with pytest.raises(ValueError,match='complete'):
        statistics.summarize(units[:-1],m.SYNTHETIC_ROOTS,cost={},coverage=cover)


def test_binding_candidate_is_not_execution_authority():
    spec=p.framework()['knowledge']
    def pin(name,sha):
        return dict(path=(c.INPUT/name).relative_to(c.ROOT).as_posix(),sha256=sha)
    draft=c.binding_candidate(merged_pin=pin('four-roles.json','9'*64),composition_identity_sha256='3'*64,
        knowledge_seal_pin=pin('original-seal.json',spec['seal']['sha256']),
        primary_pins={str(r['seed']):pin(f"{r['seed']}-primary.json",r['primary']['sha256'])
                      for r in spec['formal_roots']})
    assert draft['execution_allowed'] is False
    assert len(draft['unit_order'])==48
    with pytest.raises(ValueError,match='central freeze'):
        c.validate_header(draft)
    # Schema only: the matching centralized status must still be supplied with
    # a trusted SHA. Neither invocation opens any primary, seal or terminal.
    valid=c.validate_header(dict(draft,status='central_signed_formal_execution',execution_allowed=True))
    assert valid==m.FORMAL_ROOTS


def test_full_supervisor_resume_and_audit_trigger(tmp_path,monkeypatch):
    reserved(tmp_path,monkeypatch)
    data=make_header()
    digest='7'*64
    launches=Counter()
    audit_calls=[]
    monkeypatch.setattr(c,'load_authority',lambda *_:(data,{},{}))
    monkeypatch.setattr(c,'validate_inputs',lambda *_:True)

    def verify(n,k,claim,sha,roots):
        out,log,_=run.attempt_paths(n)
        receipt=c.pindoc(run.unit_path(out,k)/'receipt.json')
        assert sha==digest
        return dict(counts={key:int(key=='step') for key in data['caps']},
                    receipt=receipt,key=k,launch=claim,attempt=n)

    def start(bound,sha,n,key,path):
        launches[key]+=1
        out,log,_=run.attempt_paths(n)
        unit=run.unit_path(out,key); unit.mkdir(parents=True,exist_ok=False)
        claim=log/'launch.json'
        files.commit(claim,dict(binding_sha256=sha,key=key,device='cpu',attempt=n,reservation=bound['unit_caps'][key]))
        files.commit(unit/'receipt.json',dict(complete=True))
        files.commit(log/'unit-seal.json',verify(n,key,c.pindoc(claim),sha,bound['roots']))
        if n==1:
            raise RuntimeError('intentional supervisor interruption after durable seal')

    def fake_audit(command,console,env,**kwargs):
        path=run.OUT/'seal.json'
        seal=files.read(path)
        assert len(seal['units'])==48 and seal['cost']['upper']['step']==48
        files.commit(console.parent/'audit.json',dict(units=48,episodes=1152,
            seal_sha256=c.pindoc(path)['sha256'],binding_sha256=digest,audit_native_operations=0))
        audit_calls.append(command)
        return dict(exit_code=0)

    monkeypatch.setattr(run,'unit_seal',verify)
    monkeypatch.setattr(run,'_start',start)
    monkeypatch.setattr(run,'spawn',fake_audit)
    with pytest.raises(RuntimeError,match='intentional'):
        run.execute(tmp_path/'fixture.json',digest,4)
    assert len(launches)==4 and not audit_calls
    complete=run.execute(tmp_path/'fixture.json',digest,4)
    assert len(launches)==48 and set(launches.values())=={1} and len(audit_calls)==1
    assert run.execute(tmp_path/'fixture.json',digest,4)==complete
    assert set(launches.values())=={1} and len(audit_calls)==1
