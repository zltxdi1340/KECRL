"""Invented vectors/windows, analytic NumPy gradients and one blank policy.

No research checkpoint, public weights, RGB, HDF5 or feature packet is read.
"""
from copy import deepcopy
import json
import math
import numpy as np
import pytest
import torch
from torch import nn
from src.algorithms import libero_action_component_audit as a
from experiments import libero_task7_action_component_audit_protocol as p

torch.set_num_threads(1)


def cfg():return json.loads(p.CONFIG.read_text())


def tiny():
    r=np.random.default_rng(137)
    x=torch.tensor(r.normal(size=(4,10,2)),dtype=torch.float64)
    target=torch.tensor(r.normal(size=(4,10,7)),dtype=torch.float64)
    readout=nn.Linear(2,2,bias=False,dtype=torch.float64)
    fusion=nn.Linear(2,7,dtype=torch.float64)
    with torch.no_grad():
        readout.weight.copy_(torch.tensor(r.normal(size=(2,2))))
        fusion.weight.copy_(torch.tensor(r.normal(size=(7,2))))
        fusion.bias.copy_(torch.tensor(r.normal(size=(7,))))
    starts=torch.tensor([1,11,21,31]);lengths=torch.tensor([12,20,28,37])
    valid=starts[:,None]+torch.arange(10)<lengths[:,None]
    masks=a.scope_masks(valid,starts,lengths)
    return x,target,readout,fusion,masks


def blocks(readout,fusion):return dict(readout=list(readout.parameters()),fusion=list(fusion.parameters()))


def test_functional_gradients_against_independent_numpy_and_unchanged_state():
    x,y,r,f,masks=tiny();pred=f(r(x));b=blocks(r,f)
    totals={k:int(v.sum()) for k,v in masks.items()};queries=[]
    before=[q.detach().clone() for vs in b.values() for q in vs]
    got=a.component_gradients(pred,y,masks,totals,b,on_query=lambda *v:queries.append(v))
    xn,yn=x.numpy(),y.numpy();wr=r.weight.detach().numpy();wf=f.weight.detach().numpy();bias=f.bias.detach().numpy()
    z=xn@wr.T;expected=z@wf.T+bias
    for scope in a.SCOPES:
        losses=[]
        for group,lo,hi in a.GROUPS:
            delta=np.zeros_like(expected);mask=masks[scope].numpy()
            delta[:,:,lo:hi]=2*(expected[:,:,lo:hi]-yn[:,:,lo:hi])*mask[:,:,None]/(7*totals[scope])
            dwf=delta.reshape(-1,7).T@z.reshape(-1,2);db=delta.sum(axis=(0,1))
            dwr=(delta@wf).reshape(-1,2).T@xn.reshape(-1,2)
            value=got[scope,group]
            np.testing.assert_allclose(value['vectors']['readout'].numpy(),dwr.reshape(-1),atol=1e-13,rtol=1e-12)
            np.testing.assert_allclose(value['vectors']['fusion'].numpy(),np.r_[dwf.reshape(-1),db],atol=1e-13,rtol=1e-12)
            loss=float((np.square(expected[:,:,lo:hi]-yn[:,:,lo:hi])*mask[:,:,None]).sum()/(7*totals[scope]))
            assert value['loss_contribution']==pytest.approx(loss,abs=1e-13);losses.append(loss)
        assert sum(losses)==pytest.approx(float((np.square(expected-yn)*masks[scope].numpy()[:,:,None]).sum()/(7*totals[scope])))
    assert len(queries)==6 and all(v[2]==25 for v in queries)
    assert all(q.grad is None and torch.equal(q,old) for q,old in zip([q for vs in b.values() for q in vs],before))


def test_sum_batches_equals_full_scope_gradient_despite_different_row_counts():
    x,y,r,f,masks=tiny();totals={k:int(v.sum()) for k,v in masks.items()};b=blocks(r,f)
    full=a.component_gradients(f(r(x)),y,masks,totals,b)
    partial=[]
    for sl in [slice(0,2),slice(2,4)]:
        partial.append(a.component_gradients(f(r(x[sl])),y[sl],{k:v[sl] for k,v in masks.items()},totals,b))
    for key,value in full.items():
        assert sum(t[key]['loss_contribution'] for t in partial)==pytest.approx(value['loss_contribution'])
        for block,vec in value['vectors'].items():
            torch.testing.assert_close(sum(t[key]['vectors'][block] for t in partial),vec,rtol=1e-12,atol=1e-13)


def test_empty_late_scope_costs_no_extra_queries_and_padding_never_contributes():
    x,y,r,f,m=tiny();m['late_half']=torch.zeros_like(m['global']);y[~m['global']]=999.
    totals={k:int(v.sum()) for k,v in m.items()};calls=[]
    got=a.component_gradients(f(r(x)),y,m,totals,blocks(r,f),on_query=lambda *v:calls.append(v))
    assert len(got)==len(calls)==3 and all(k[0]=='global' for k in got)
    stats=a.component_statistics(f(r(x)).detach().numpy()[m['global']],y.numpy()[m['global']])
    assert sum(v['loss_contribution'] for v in got.values())==pytest.approx(stats['original_seven_dimensional_mse'])
    assert stats['original_seven_dimensional_mse']==pytest.approx(sum(stats['group_original_loss_contribution'].values()))


@pytest.mark.parametrize('start,length,late',[(1,20,1),(11,20,9),(91,200,1),(101,201,10),(1,2,1),(1,3,1)])
def test_time_scope_boundaries_are_row_level(start,length,late):
    s=torch.tensor([start]);n=torch.tensor([length]);mask=s[:,None]+torch.arange(10)<n[:,None]
    got=a.scope_masks(mask,s,n)
    assert int(got['late_half'].sum())==late
    assert torch.equal(got['global'],mask) and not (got['late_half']&~mask).any()


@pytest.mark.parametrize('bad',['t0','stride','hole','shape','start_float','length_float','start_at_end'])
def test_source_time_mask_rejects_invalid_metadata(bad):
    s=torch.tensor([1]);n=torch.tensor([8]);v=s[:,None]+torch.arange(10)<n[:,None]
    if bad=='t0':s[0]=0
    elif bad=='stride':s[0]=2
    elif bad=='hole':v[0,0]=False
    elif bad=='shape':v=v[:,:9]
    elif bad=='start_float':s=s.float()
    elif bad=='length_float':n=n.float()
    else:s[0]=8
    with pytest.raises(ValueError):a.scope_masks(v,s,n)


@pytest.mark.parametrize('bad',['target_grad','nonfinite','wrong_dtype','mask','denominator','overlap','existing_grad','late_outside'])
def test_gradient_queries_fail_closed(bad):
    x,y,r,f,m=tiny();pred=f(r(x));b=blocks(r,f);totals={k:int(v.sum()) for k,v in m.items()}
    if bad=='target_grad':y.requires_grad_(True)
    elif bad=='nonfinite':y[0,0,0]=float('nan')
    elif bad=='wrong_dtype':y=y.float()
    elif bad=='mask':m['global']=m['global'].float()
    elif bad=='denominator':totals['global']=1
    elif bad=='overlap':b['fusion'].append(b['readout'][0])
    elif bad=='existing_grad':r.weight.grad=torch.zeros_like(r.weight)
    else:m['late_half'][0,-1]=True;m['global'][0,-1]=False
    with pytest.raises(ValueError):a.component_gradients(pred,y,m,totals,b)


def test_raw_gradient_geometry_parallel_opposed_orthogonal_and_cancellation():
    g=a.gradient_geometry(dict(translation=[1.,0.],rotation=[-2.,0.],gripper=[0.,3.]))
    assert g['norm_shares']==pytest.approx(dict(translation=1/6,rotation=2/6,gripper=3/6))
    assert g['cosines']==dict(translation__rotation=-1.,translation__gripper=0.,rotation__gripper=0.)
    assert g['combined_norm']==pytest.approx(math.sqrt(10)) and g['translation_dot_total']==-1
    assert a.cancellation_ratio([0.,0.],[1.,1.])==0.
    assert a.cancellation_ratio([2.,0.],[1.,1.])==1.
    assert a.cancellation_ratio([0.,0.],[0.,0.]) is None
    with pytest.raises(ValueError):a.cancellation_ratio([3.,0.],[1.,1.])


def test_block_combination_adds_gram_without_averaging_cosines():
    r=a.gradient_geometry(dict(translation=[1.],rotation=[2.],gripper=[3.]))
    f=a.gradient_geometry(dict(translation=[1.],rotation=[-2.],gripper=[0.]))
    together=a.gradient_geometry(dict(translation=[1.,1.],rotation=[2.,-2.],gripper=[3.,0.]))
    np.testing.assert_array_equal(np.asarray(r['gram'])+np.asarray(f['gram']),together['gram'])
    assert together['cosines']['translation__rotation']==0.
    assert f['cosines']['translation__gripper'] is None
    zero=a.gradient_geometry({g[0]:[0.,0.] for g in a.GROUPS})
    assert all(v is None for v in zero['norm_shares'].values())
    assert all(v is None for v in zero['cosines'].values())


@pytest.mark.parametrize('vectors',[dict(translation=[1.],rotation=[2.,3.],gripper=[0.]),dict(translation=[float('nan')],rotation=[0.],gripper=[0.]),dict(translation=[1.],rotation=[0.]),{g[0]:[] for g in a.GROUPS}])
def test_bad_gradient_vectors_rejected(vectors):
    with pytest.raises(ValueError):a.gradient_geometry(vectors)


@pytest.mark.parametrize('scale',[0.,.3,.5,1.,-1.])
def test_translation_shrinkage_and_direction_defined_separately(scale):
    target=np.tile([.04,0.,0.],(200,1));stats=a.translation_statistics(scale*target,target)
    assert stats['eligible_rms_ratio']==pytest.approx(abs(scale))
    assert stats['eligible_relative_rmse']==pytest.approx(abs(1-scale))
    assert stats['ratio_quantiles']==pytest.approx([abs(scale)]*3)
    if scale==0:
        assert stats['direction_rows']==0 and stats['direction_cosine_median'] is None
        assert stats['predicted_near_zero_fraction']==1.
    else:assert stats['direction_cosine_median']==pytest.approx(1. if scale>0 else -1.)


def test_target_floor_and_rms_ratio_do_not_divide_by_near_zero_targets():
    t=np.array([[.009,0.,0.],[.01,0.,0.],[0.,0.,0.]])
    s=a.translation_statistics(t/2,t)
    assert s['eligible_rows']==1 and s['eligible_rms_ratio']==pytest.approx(.5)
    zero=a.translation_statistics(np.zeros((2,3)),np.zeros((2,3)))
    assert zero['eligible_rows']==0 and zero['all_rows_rms_ratio'] is None and zero['ratio_quantiles'] is None


@pytest.mark.parametrize('pval,tval',[(np.ones((2,2)),np.ones((2,2))),(np.ones((0,3)),np.ones((0,3))),(np.full((2,3),np.nan),np.ones((2,3)))])
def test_bad_translation_vectors_rejected(pval,tval):
    with pytest.raises(ValueError):a.translation_statistics(pval,tval)


def geometry_rows(share=.3,cos=.2,n=8):
    row=dict(norms=dict(translation=1.,rotation=1.,gripper=1.),norm_shares=dict(translation=share,rotation=.3,gripper=.4),
        cosines=dict(translation__rotation=cos,translation__gripper=.2,rotation__gripper=.2))
    return {b:[deepcopy(row) for _ in range(n)] for b in ['readout','fusion']}


def translation(scale=.25):
    t=np.tile([.04,0.,0.],(200,1));return a.translation_statistics(scale*t,t)


@pytest.mark.parametrize('share,cos,signal',[(.1,.2,False),(np.nextafter(.1,0.),.2,True),(.3,-.2,True),(.3,np.nextafter(-.2,0.),False)])
def test_gradient_signal_exact_thresholds(share,cos,signal):
    s=a.seed_signal(translation(),geometry_rows(share,cos))
    assert s['joint_weighting_signal'] is signal


def test_underfit_gradient_both_blocks_and_multiple_seeds_are_required():
    yes=a.seed_signal(translation(),geometry_rows(.05));normal=a.seed_signal(translation(1.),geometry_rows())
    no_grad=a.seed_signal(translation(),geometry_rows());no_fit=a.seed_signal(translation(1.),geometry_rows(.05))
    one_block=geometry_rows(.05);one_block['fusion']=geometry_rows()['fusion']
    assert not a.seed_signal(translation(),one_block)['joint_weighting_signal']
    assert yes['joint_weighting_signal'] and not no_grad['joint_weighting_signal'] and not no_fit['joint_weighting_signal']
    def decision(rows):return a.audit_decision(dict(zip(map(str,p.SEEDS),rows)))
    assert decision([yes,yes,normal])['status']=='support_designing_one_weighted_candidate'
    assert decision([yes,normal,normal])['status']=='mixed_or_insufficient_evidence'
    result=decision([normal]*3)
    assert result['status']=='no_prespecified_anomaly_on_fixed_source_probes'
    assert not result['global_causal_exclusion'] and not result['v7_training_authorized'] and not result['automatic_weight_selection']


@pytest.mark.parametrize('scale,yes',[(.5,True),(np.nextafter(.5,1.),False)])
def test_shrinkage_and_relative_rmse_boundary(scale,yes):
    assert a.seed_signal(translation(scale),geometry_rows(.05))['joint_weighting_signal'] is yes


def test_target_and_batch_coverage_boundaries_and_exact_zero_gradients():
    t=translation();t['eligible_rows']=100;t['eligible_fraction']=.1
    assert a.seed_signal(t,geometry_rows(.05))['joint_weighting_signal']
    for field,value in [('eligible_rows',99),('eligible_fraction',np.nextafter(.1,0.))]:
        q=deepcopy(t);q[field]=value
        assert not a.seed_signal(q,geometry_rows(.05))['joint_weighting_signal']
    assert not a.seed_signal(t,geometry_rows(.05,n=7))['coverage_sufficient']
    geo=geometry_rows(.05,n=16)
    for values in geo.values():
        for r in values[8:]:
            r['norms']['translation']=0.;r['norm_shares']['translation']=0.
            r['cosines']['translation__rotation']=r['cosines']['translation__gripper']=None
    assert a.seed_signal(t,geo)['joint_weighting_signal']
    for values in geo.values():values[0]['norms']['translation']=0.
    assert not a.seed_signal(t,geo)['coverage_sufficient']
    all_zero=geometry_rows(.0)
    for values in all_zero.values():
        for r in values:r['norms']['translation']=0.
    assert not a.seed_signal(translation(0.),all_zero)['joint_weighting_signal']


def test_direction_anomaly_requires_coverage_and_strict_median_threshold():
    t=translation(1.);t.update(eligible_relative_rmse=.8,direction_cosine_median=.5)
    assert not a.seed_signal(t,geometry_rows(.05))['joint_weighting_signal']
    t['direction_cosine_median']=np.nextafter(.5,0.)
    assert a.seed_signal(t,geometry_rows(.05))['joint_weighting_signal']
    t['direction_rows']=99
    assert not a.seed_signal(t,geometry_rows(.05))['joint_weighting_signal']


@pytest.mark.parametrize('bad',['bool','coverage','seeds'])
def test_malformed_decisions_rejected(bad):
    one=a.seed_signal(translation(),geometry_rows(.05));rows={str(s):deepcopy(one) for s in p.SEEDS}
    if bad=='bool':rows['20261106']['joint_weighting_signal']=1
    elif bad=='coverage':rows['20261106']['coverage_sufficient']=False
    else:rows.pop('20261108')
    with pytest.raises(ValueError):a.audit_decision(rows)


def test_blank_v3_policy_exact_blocks_no_backbone_forward_no_updates(monkeypatch):
    from src.algorithms.libero_bc_policy import LiberoBCPolicyConfig
    from src.algorithms.libero_spatial_readout_policy_v3 import make_visual_readout_policy_v3
    def forbidden(*args,**kwargs):pytest.fail('no research payload, image forward, download or optimizer')
    monkeypatch.setattr(torch,'load',forbidden);monkeypatch.setattr(torch.hub,'load_state_dict_from_url',forbidden)
    monkeypatch.setattr(torch.optim.Adam,'__init__',forbidden)
    model=make_visual_readout_policy_v3(LiberoBCPolicyConfig(memory_mode='cnn_only'),arm='spatial_coordinates_zero_xyz',seed=1).eval()
    monkeypatch.setattr(model.visual_encoder,'encode_frozen',forbidden);monkeypatch.setattr(model,'entropy_summary',forbidden)
    named=dict(model.named_parameters());c=cfg()
    b={name:[named[k] for k in shapes] for name,shapes in c['shared_blocks'].items()}
    assert sum(v.numel() for v in model.parameters() if v.requires_grad)==1499144
    assert {k:sum(v.numel() for v in values) for k,values in b.items()}==dict(readout=1033728,fusion=68864)
    assert all(list(named[k].shape)==shape for group in c['shared_blocks'].values() for k,shape in group.items())
    before={k:v.clone() for k,v in model.state_dict().items()}
    g=torch.Generator().manual_seed(144);features=[torch.randn(1,10,512,4,4,generator=g) for _ in range(2)]
    pred,_=model.forward_feature_sequence(*features,torch.randn(1,10,7,generator=g),torch.randn(1,10,2,generator=g))
    target=torch.rand(1,10,7,generator=g)*2-1
    mask=torch.ones(1,10,dtype=torch.bool);masks=a.scope_masks(mask,torch.tensor([11]),torch.tensor([22]))
    queries=[];got=a.component_gradients(pred,target,masks,{k:int(v.sum()) for k,v in masks.items()},b,on_query=lambda *r:queries.append(r))
    assert len(got)==len(queries)==6 and all(r[2]==1102592 for r in queries)
    assert all(v.grad is None for v in model.parameters())
    assert not any(v.requires_grad for v in model.visual_encoder.backbone.parameters())
    assert all(torch.equal(v,before[k]) for k,v in model.state_dict().items())


def test_scope_and_metadata_budget_are_exact_and_zero_execution():
    c=cfg();p.validate_scope(c);b=c['primary_caps']
    assert set(c['scopes'])=={'global','late_half'}
    assert c['scopes']['global']['rows']==4188 and c['scopes']['late_half']['rows']==2103
    assert len(c['graph']['batches'])==54 and all(r['gradient_queries']==6 for r in c['graph']['batches'])
    assert b['policy_feature_forwards']==162 and b['functional_gradient_queries']==972
    assert b['gradient_returned_coordinates']==1071719424 and b['saved_aggregate_gradient_coordinates']==19846656
    assert b['forward_rows']==12960 and b['spatial_heatmaps']==6635520 and b['spatial_probability_values']==106168320
    assert b['spatial_coordinate_values']==13271040 and b['action_output_values']==90720
    for k in ['optimizer_steps','optimizer_creates','parameter_updates','parameter_grad_buffer_writes','gradient_clips','hdf5_opens','rgb_decodes','frozen_encoder_forwards','native_steps','initial_state_reads','public_weight_reads']:
        assert b[k]==0
    packet=c['input_packet'];size=sum(math.prod(v['shape'])*np.dtype(v['dtype']).itemsize for v in packet['members'].values())
    assert size==packet['uncompressed_bytes']==283406688
    assert not c['input_preparation']['currently_authorized'] and c['input_preparation']['missing_packet_action']=='deny_probe_execution'
    assert c['input_preparation']['proposed_caps']['frozen_encoder_forwards']==108
    assert c['independent_audit_caps']['policy_forwards']==c['independent_audit_caps']['gradient_queries']==0


@pytest.mark.parametrize('path,value',[(('source_role',),'meta_query'),(('research_init0_enabled',),True),
    (('scopes','late_half','rows'),2102),(('loss','group_dimension_normalization_for_gradients'),True),
    (('graph','batch_windows'),9),(('primary_caps','policy_feature_forwards'),163),(('primary_caps','optimizer_steps'),1),
    (('primary_caps','functional_gradient_queries'),971),(('decision','norm_share_below'),.11),
    (('decision','minimum_joint_signal_seeds'),1),(('decision','v7_training_authorized'),True),
    (('translation_metrics','target_norm_floor'),0.),(('numeric_verification','decision_tolerance'),1e-8),
    (('input_preparation','currently_authorized'),True),(('input_packet','packet_pin_not_yet_bound'),False),
    (('scientific_freeze_authorizes_execution',),True)])
def test_scientific_design_mutations_rejected(path,value):
    c=cfg();node=c
    for name in path[:-1]:node=node[name]
    node[path[-1]]=value
    with pytest.raises(ValueError):p.validate_scope(c)


@pytest.mark.parametrize('stage',['cache_preparation','probe','independent_audit','v7_training'])
def test_scientific_freeze_grants_no_research_execution(stage,monkeypatch):
    monkeypatch.setattr(torch,'load',lambda *_:pytest.fail('execution gate must precede payload'))
    with pytest.raises(PermissionError):p.require_execution_binding(stage=stage)


def test_six_round_review_recomputes_from_metadata_and_preserves_rejected_gates():
    c=cfg();r=json.loads(p.ROOT.joinpath('docs/evidence/libero-task7-six-round-review-2026-11-19.json').read_text())
    assert r==p.make_review(r['sources'])
    assert [(v['control'],v['candidate']) for v in r['rounds']]==[(3,4),(8,10),(8,11),(8,10),(11,7),(11,7)]
    assert [(v['anchor_step'],v['pairs'],v['shared3A'],v['v5'],v['v6']) for v in r['anchor_comparison']]==[(75,8,6,3,0),(100,8,2,4,4),(125,2,1,0,1),(150,2,0,0,0),(200,2,2,0,2)]
    assert not r['full_evaluation_unlocked'] and not r['causal_gradient_competition_established']
    assert not c['scientific_freeze_authorizes_execution']
