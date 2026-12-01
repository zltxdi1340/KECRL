"""Invented scalar/vector identities only; no research data or model reads."""
from copy import deepcopy
import hashlib
import json
import math
import sys

import pytest

from experiments import analyze_libero_v3_outer200_telemetry as a


def norm(v):return math.sqrt(sum(x*x for x in v))


@pytest.mark.parametrize('vectors,cosine,resultant',[
    ([[1,0]]*4,1.,1.),
    ([[1,0],[2,0],[3,0],[4,0]],1.,1.),
    ([[1,0,0,0],[0,1,0,0],[0,0,1,0],[0,0,0,1]],0.,.5),
    ([[1,0],[-1,0],[0,1],[0,-1]],-1/3,0.),
    ([[1,0],[1,0],[1,0],[-.2,0]],2/3,2.8/3.2),
])
@pytest.mark.parametrize('scale',[1e-12,1.,1e8])
def test_norm_identity_matches_explicit_vectors_without_querying_any_gradient(vectors,cosine,resultant,scale):
    vectors=[[x*scale for x in v] for v in vectors]
    mean=[sum(x)/4 for x in zip(*vectors)]
    result=a.gradient_geometry([norm(v) for v in vectors],norm(mean))
    assert result['weighted_cosine']==pytest.approx(cosine,abs=1e-12)
    assert result['resultant_fraction']==pytest.approx(resultant,abs=1e-12)
    dot=sum(sum(x*y for x,y in zip(vectors[i],vectors[j])) for i in range(4) for j in range(i+1,4))/6
    assert result['mean_pair_dot']==pytest.approx(dot,rel=1e-12,abs=1e-30)


def test_unequal_parallel_gradients_can_have_large_dispersion_without_conflict():
    norms=[100.,200.,300.,400.];mean=250.
    dispersion=math.sqrt(sum(x*x for x in norms)/4-mean*mean)
    assert dispersion>100 and a.gradient_geometry(norms,mean)['weighted_cosine']==pytest.approx(1)


def test_positive_aggregate_cannot_rule_out_a_negative_pair():
    r=a.gradient_geometry([1,1,1,.2],.7)
    assert r['weighted_cosine']>0  # Explicit vectors above contain three opposing pairs.


def test_zero_and_single_nonzero_norms_do_not_invent_cosines():
    assert a.gradient_geometry([0,0,0,0],0)['weighted_cosine'] is None
    assert a.gradient_geometry([1,0,0,0],.25)['weighted_cosine'] is None
    assert a.support_query_cosine(0,1,.5) is None


@pytest.mark.parametrize('s,q',[([1,0],[1,0]),([1,0],[-1,0]),([1,0],[0,2]),([2,1],[1,-3])])
def test_C_support_query_identity_matches_direct_cosine(s,q):
    mean=[(x+y)/2 for x,y in zip(s,q)]
    expected=sum(x*y for x,y in zip(s,q))/(norm(s)*norm(q))
    assert a.support_query_cosine(norm(s),norm(q),norm(mean))==pytest.approx(expected,abs=1e-12)


@pytest.mark.parametrize('norms,mean',[([1,1,1],1),([1,1,1,1],2),([1,0,0,0],0),([1,-1,1,1],0),([0,0,0,0],.1)])
def test_impossible_geometry_rejected(norms,mean):
    with pytest.raises(ValueError):a.gradient_geometry(norms,mean)


@pytest.mark.parametrize('value',[True,float('inf'),float('nan'),'1'])
def test_invalid_numbers_rejected(value):
    with pytest.raises(ValueError):a.finite(value)


def invented():
    sources=[];targets=[];trace=[];eval_rows=[]
    for probe in (0,1):
        for seed in a.SEEDS:
            for arm in a.ARMS:
                history=[];plan=[];B=arm==a.ARMS[0]
                for update in range(200):
                    ts=[dict(task_id=t,support_loss=float(1-update/400),query_loss=float(2-update/400),
                        support_gradient_norm=2. if B else 1.,query_gradient_norm=1.,task_gradient_norm=1.,
                        support_clip_applied=B,support_clip_scale=.5 if B else None,support_clip_triggered=B)
                        for t in a.SOURCES if t!=probe]
                    history.append(dict(arm=arm,source_spi_count=4,outer_gradient_norm=1.,generator_optimizer_updates=1,
                        data_gradient_calls=8,generator_vjp_calls=0,identity_pullbacks=4,disposable_policy_sgd_updates=4*int(B),
                        telemetry=dict(tasks=ts,preclip_mean_gradient_norm=1.,outer_clip_scale=.9,outer_clip_triggered=True,
                            task_gradient_rms_dispersion=0.,extra_gradient_norm_reductions=4 if B else 12,
                            cumulative_clipping=dict(support_events=4*(update+1)*int(B),support_clipped=4*(update+1)*int(B),outer_events=update+1,outer_clipped=update+1),
                            support_clipping_frequency=1. if B else None,outer_clipping_frequency=1.)))
                    plan.append({f'{t}:{role}':[0]*8 for t in a.SOURCES if t!=probe for role in ['meta_support','meta_query']})
                    identity=dict(kind='source',probe=probe,seed=seed,arm=arm,update=update)
                    for t in a.SOURCES:
                        if t==probe:continue
                        trace.extend(dict(**identity,operation='source_data_gradients',task=t,coordinates=a.P) for _ in range(2))
                        trace.append(dict(**identity,operation='identity_pullback',task=t,coordinates=a.P))
                    trace.append(dict(**identity,operation='source_outer',coordinates=a.P))
                sources.append(dict(probe=probe,seed=seed,arm=arm,updates=200,history=history,batch_plan=plan,batch_hash=a.json_hash(plan)))
        for seed in a.SEEDS:
            for arm in a.ALL_ARMS:
                targets.append(dict(probe=probe,seed=seed,arm=arm,updates=500,losses=[1.]*500))
                for update in range(500):trace.append(dict(kind='target',probe=probe,seed=seed,arm=arm,update=update,operation='target_updates',coordinates=a.P))
                for i in range(20):eval_rows.append(dict(probe_task=probe,seed=seed,arm=arm,initial_state_index=i,episode_id=f'{probe}-{seed}-{arm}-{i:02d}',success=False))
    return dict(policy_parameters=a.P,generator_parameters=a.P,probe_query_allowed=False,denied_payloads=[],sources=sources,targets=targets,autograd_trace=trace),dict(rows=eval_rows)


@pytest.fixture(scope='module')
def data():return invented()


def test_full_scalar_counts_windows_and_B_C_semantics(data):
    updates,tasks,contexts=a.extract(*data)
    assert len(updates)==2400 and len(tasks)==9600 and len(contexts)==18
    assert all(r['C_support_query_cosine'] is None for r in tasks if r['arm']==a.ARMS[0])
    assert all(r['C_support_query_cosine']==1. for r in tasks if r['arm']==a.ARMS[1])
    result=a.summarize(updates,tasks,contexts)
    assert len(result['runs'])==12 and len(result['task_windows'])==96
    for r in result['runs']:
        assert r['objective_late20']<r['objective_early20']
        assert r['all_block_transitions_decreasing'] is True
        assert r['windows']['early20']['source_objective']['n']==20
        assert r['windows']['block4']['source_objective']['n']==50
    assert len(data[0]['autograd_trace'])==40200


@pytest.mark.parametrize('case',['missing_source','duplicate_source','bool_probe','missing_trace','bool_update','nonfinite_loss','bad_dispersion','wrong_clip','wrong_task','wrong_batch','missing_target_loss','nonbool_success'])
def test_incomplete_or_corrupt_archive_rejected_before_statistics(data,case):
    raw,ev=deepcopy(data)
    if case=='missing_source':raw['sources'].pop()
    elif case=='duplicate_source':raw['sources'][-1]=raw['sources'][0]
    elif case=='bool_probe':raw['sources'][0]['probe']=False
    elif case=='missing_trace':raw['autograd_trace'].pop()
    elif case=='bool_update':raw['autograd_trace'][0]['update']=False
    elif case=='nonfinite_loss':raw['sources'][0]['history'][0]['telemetry']['tasks'][0]['query_loss']=float('nan')
    elif case=='bad_dispersion':raw['sources'][0]['history'][0]['telemetry']['task_gradient_rms_dispersion']=1.
    elif case=='wrong_clip':raw['sources'][1]['history'][0]['telemetry']['tasks'][0]['support_clip_scale']=1.
    elif case=='wrong_task':raw['sources'][0]['history'][0]['telemetry']['tasks'][0]['task_id']=0
    elif case=='wrong_batch':raw['sources'][1]['batch_plan'][0]['1:meta_support'][0]=1
    elif case=='missing_target_loss':raw['targets'][0]['losses'].pop()
    else:ev['rows'][0]['success']=0
    with pytest.raises(ValueError):a.extract(raw,ev)


def test_reader_hash_path_and_one_read_contract(tmp_path):
    path=tmp_path/'metadata.json';path.write_text('{"value": 1}')
    sha=hashlib.sha256(path.read_bytes()).hexdigest()
    reader=a.MetadataReader({'m':path})
    with pytest.raises(ValueError):reader.reference('m',dict(path=str(tmp_path/'other.json'),sha256=sha))
    assert reader.read('m',sha)=={'value':1}
    with pytest.raises(ValueError):reader.read('m',sha)
    with pytest.raises(ValueError):a.MetadataReader({'m':path}).read('m','0'*64)
    binary=tmp_path/'forbidden.pt'
    with pytest.raises(ValueError):a.MetadataReader({'m':binary}).read('m','0'*64)


def test_analysis_module_itself_has_no_Torch_or_environment_imports():
    import ast
    from pathlib import Path
    tree=ast.parse(Path(a.__file__).read_text())
    imports=[n.module if isinstance(n,ast.ImportFrom) else x.name for n in ast.walk(tree)
        if isinstance(n,(ast.Import,ast.ImportFrom)) for x in (n.names if isinstance(n,ast.Import) else [None])]
    assert not any(x and ('torch' in x or 'environments' in x or 'h5py' in x) for x in imports)
