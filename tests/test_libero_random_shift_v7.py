"""Invented pixel windows and blank policies only; no dataset/weights loads."""
from copy import deepcopy
import json
import math
from pathlib import Path
import numpy as np
import pytest
import torch
from src.algorithms.libero_random_shift_v7 import ARMS,sample_offsets,shift_view,transform_pair
from experiments import libero_task7_random_shift_protocol_v7 as p

torch.set_num_threads(1)


def pixels():
    g=torch.Generator().manual_seed(12)
    return [torch.randint(256,(2,10,3,128,128),generator=g,dtype=torch.uint8) for _ in range(2)]


def invented_benchmark(cpu=.1,gpu=.01):
    devices={}
    for name,t in [('cpu',cpu),('cuda:0',gpu)]:
        devices[name]=dict(encoder_forwards=20,image_rows=1600,repeat_bitwise=True,state_unchanged=True,optimizer_updates=0,research_payload_reads=0,
            tf32=False,cudnn_benchmark=False,cudnn_deterministic=True,deterministic_algorithms=True,AMP=False,dtype='float32',
            cpu_threads=1,interop_threads=1,hardware=dict(uuid='invented_GPU_UUID'),
            timed={a:dict(batches=9,encoder_mean_seconds=t,total_mean_seconds=t*1.1,total_p95_seconds=t*1.2) for a in ARMS})
    return dict(status='complete_invented_cpu_gpu_benchmark',devices=devices)


def test_both_zero_offsets_and_identity_match_original_scaling_exactly():
    a,h=pixels();before=[v.clone() for v in [a,h]]
    identity=transform_pair(a,h,arm=ARMS[0]);shifted=transform_pair(a,h,arm=ARMS[1],offsets=torch.zeros((2,2,2),dtype=torch.int64))
    for raw,old,x,y in zip([a,h],before,identity,shifted):
        assert torch.equal(raw,old) and torch.equal(x,raw.float()/255) and torch.equal(x,y)
        assert x.dtype==torch.float32 and not x.requires_grad and x.is_contiguous()


@pytest.mark.parametrize('dy,dx',[(-4,-4),(-4,4),(4,-4),(4,4),(0,0),(2,-1)])
def test_integer_crop_matches_numpy_replicate_and_no_interpolation(dy,dx):
    values=torch.arange(128*128,dtype=torch.float32).reshape(1,1,1,128,128)/(128*128)
    values=values.expand(2,10,3,-1,-1).contiguous();offset=torch.tensor([[dy,dx],[-dy,-dx]])
    got=shift_view(values,offset,pad=4).numpy();raw=values.numpy();expected=np.empty_like(raw)
    for i,(oy,ox) in enumerate(offset.tolist()):
        padded=np.pad(raw[i],((0,0),(0,0),(4,4),(4,4)),mode='edge');expected[i]=padded[:,:,4+oy:132+oy,4+ox:132+ox]
    np.testing.assert_array_equal(got,expected)


def test_offsets_are_independent_view_draws_repeated_only_in_time():
    g=torch.Generator().manual_seed(202);reference=torch.Generator().manual_seed(202)
    offsets=sample_offsets(g,8);assert torch.equal(offsets,torch.randint(-4,5,(2,8,2),generator=reference,dtype=torch.int64))
    assert not torch.equal(offsets[0],offsets[1])
    a,h=pixels();a=a[:,:1].expand_as(a).contiguous();h=h[:,:1].expand_as(h).contiguous()
    x,y=transform_pair(a,h,arm=ARMS[1],offsets=offsets[:,:2])
    assert torch.equal(x,x[:,:1].expand_as(x)) and torch.equal(y,y[:,:1].expand_as(y))
    assert not torch.equal(x,shift_view(a,offsets[1,:2],pad=4))


def test_augmentation_does_not_consume_batch_or_global_rng_or_touch_labels():
    batch=torch.Generator().manual_seed(8);reference=torch.Generator().manual_seed(8);augment=torch.Generator().manual_seed(9)
    a,h=pixels();labels=torch.ones(2,10,7);proprio=torch.ones(2,10,9);mask=torch.ones(2,10,dtype=torch.bool)
    before=torch.get_rng_state().clone();saved=[v.clone() for v in [labels,proprio,mask]]
    transform_pair(a,h,arm=ARMS[1],offsets=sample_offsets(augment,2));transform_pair(a,h,arm=ARMS[0])
    assert torch.equal(torch.get_rng_state(),before) and torch.equal(torch.randint(432,(8,),generator=batch),torch.randint(432,(8,),generator=reference))
    assert all(torch.equal(x,y) for x,y in zip([labels,proprio,mask],saved))


@pytest.mark.parametrize('bad',['pad','offset_range','offset_minint','offset_float','image_float64','image_nan','image_range','image_shape','history','grad'])
def test_invalid_pixel_or_offset_contract_rejected(bad):
    a=pixels()[0];offset=torch.zeros((2,2),dtype=torch.int64);pad=4
    if bad=='pad':pad=6
    elif bad=='offset_range':offset[0,0]=5
    elif bad=='offset_minint':offset[0,0]=torch.iinfo(torch.int64).min
    elif bad=='offset_float':offset=offset.float()
    elif bad=='image_float64':a=a.double()/255
    elif bad=='image_nan':a=a.float()/255;a[0,0,0,0,0]=float('nan')
    elif bad=='image_range':a=a.float()
    elif bad=='image_shape':a=a[:,:,:,:,:127]
    elif bad=='history':a=a[:,:9]
    else:a=(a.float()/255).requires_grad_(True)
    with pytest.raises(ValueError):shift_view(a,offset,pad=pad)


def test_identity_rng_and_camera_shape_contract_rejected():
    a,h=pixels()
    with pytest.raises(ValueError):transform_pair(a,h,arm=ARMS[0],offsets=torch.zeros((2,2,2),dtype=torch.int64))
    with pytest.raises(ValueError):transform_pair(a,h,arm=ARMS[1])
    with pytest.raises(ValueError):transform_pair(a,h[:1],arm=ARMS[0])
    with pytest.raises(ValueError):sample_offsets(None,2)


@pytest.mark.parametrize('cpu,gpu,wanted',[(.1,.01,'cuda:0'),(.01,.1,'cpu'),(.01,.01,'cpu')])
def test_device_selection_and_predeclared_time_formula(cpu,gpu,wanted):
    b=invented_benchmark(cpu,gpu);plan=p.runtime_plan(b);assert plan['training_device']==wanted
    per=max(b['devices'][wanted]['timed'][a]['total_p95_seconds'] for a in ARMS)
    assert plan['training_wall_seconds_max']==max(600,math.ceil((5*6000*per+180)/60)*60)
    assert plan['encoder_seconds_extrapolated']==pytest.approx(6000*(gpu if wanted=='cuda:0' else cpu))
    assert not plan['automatic_fallback_or_batch_change']


@pytest.mark.parametrize('field,value',[('encoder_forwards',21),('image_rows',1601),('repeat_bitwise',False),('state_unchanged',False),
    ('optimizer_updates',1),('research_payload_reads',1),('tf32',True),('cudnn_benchmark',True),('dtype','float16'),
    ('cudnn_deterministic',False),('AMP',True),('cpu_threads',2)])
def test_bad_benchmark_is_not_admitted_to_science(field,value):
    b=invented_benchmark();b['devices']['cuda:0'][field]=value
    with pytest.raises(ValueError):p.runtime_plan(b)


def test_exact_training_envelope_counts_online_images_and_all_shifts():
    b=p.train_caps();assert b['train_forward']==b['backward']==b['optimizer']==3000
    assert b['frozen_encoder']==6000 and b['frozen_encoder_image_rows']==480000
    assert b['shifted_image_rows']==b['identity_image_rows']==240000
    assert b['augmentation_rng_calls']==1500 and b['augmentation_integer_draws']==48000
    assert b['spatial_heatmaps']==122880000 and b['spatial_probability_values']==1966080000
    assert b['zero_xyz_coordinate_writes']==720000 and b['action_output_values']==1680000
    assert b['hdf5_slices']==2160 and b['dataset_items']==432
    assert b['parity_forward']==b['feature_cache_builds']==b['feature_cache_reads']==b['native_steps']==0
    spec=p.benchmark_spec();assert spec['batches_per_device']==spec['encoder_forwards_per_device']==20
    assert spec['warmup_included']+spec['timed_batches']==20 and spec['encoder_rows_per_device']==1600


@pytest.mark.parametrize('seed',p.SEEDS)
def test_same_full_blank_3a_initialization_and_exact_parameters_without_loads(seed,monkeypatch):
    def forbidden(*args,**kwargs):pytest.fail('no public or research payload load')
    monkeypatch.setattr(torch,'load',forbidden);monkeypatch.setattr(torch.hub,'load_state_dict_from_url',forbidden)
    policy=json.loads(p.parent.CONFIG.read_text())['policy'];before=torch.get_rng_state().clone()
    models=[p.make_policy(policy,arm=a,seed=seed) for a in ARMS]
    assert torch.equal(before,torch.get_rng_state())
    a,b=[m.state_dict() for m in models];assert set(a)==set(b) and all(torch.equal(v,b[k]) for k,v in a.items())
    for m in models:
        assert sum(v.numel() for v in m.parameters() if v.requires_grad)==1499144
        assert sum(v.numel() for v in m.parameters())==12675656 and m.fusion[0].in_features==268
        assert not any(v.requires_grad for v in m.visual_encoder.backbone.parameters())


def test_invented_only_gate_denies_payload_optimizer_and_backward(tmp_path):
    from experiments.benchmark_libero_random_shift_v7 import invented_only
    path=tmp_path/'invented.pt';path.write_bytes(b'example')
    with invented_only():
        with pytest.raises(PermissionError):path.read_bytes()
        with pytest.raises(PermissionError):torch.load(path)
        with pytest.raises(PermissionError):torch.ones(1,requires_grad=True).sum().backward()
        with pytest.raises(PermissionError):torch.optim.Adam([torch.nn.Parameter(torch.ones(1))])


@pytest.mark.parametrize('control,seed_counts,want',[(11,[12,3,0],True),(11,[12,2,1],False),(8,[8,3,1],False),(8,[8,4,0],True)])
def test_paired_relative_gate_uses_current_control_and_complete_identity(control,seed_counts,want):
    base=json.loads(p.parent.CONFIG.read_text());counts0=[8,3,0] if control==11 else [4,4,0];counts={ARMS[0]:counts0,ARMS[1]:seed_counts}
    seen={(a,s):0 for a in ARMS for s in p.SEEDS};rows=[]
    for job in p.problems(base,'handoff'):
        a,s=job['controller'],job['seed'];seen[a,s]+=1
        rows.append(dict(problem_id=job['problem_id'],controller=a,seed=s,success=seen[a,s]<=counts[a][p.SEEDS.index(s)]))
    d=p.decision(rows,'handoff');assert d['totals'][ARMS[0]]==control and d['passed'] is want
    with pytest.raises(ValueError):p.decision(rows[:-1],'handoff')


@pytest.mark.parametrize('stage',['train','handoff','full','research_SHA'])
def test_science_grants_no_real_training_data_or_evaluation(stage):
    with pytest.raises(PermissionError):p.require_execution_binding(stage=stage)


def test_saved_v7_scope_and_evaluation_budget_when_configured():
    if not p.CONFIG.exists():pytest.skip('measurement-dependent science not frozen yet')
    c=json.loads(p.CONFIG.read_text());p.validate_scope(c)
    assert c['candidate']['views_independent'] and c['candidate']['frames_share_one_offset']
    assert c['candidate']['labels_unchanged'] and not c['candidate']['evaluation_augmentation']
    assert c['whole_state_initialization_equal'] and c['minibatches_shared'] and c['online_backbone_both_arms']
    assert c['handoff_caps']['native_steps']==15980 and len(p.problems(c,'handoff'))==44
    assert c['full_caps']['native_steps']==36600 and len(p.problems(c,'full'))==120
    assert c['handoff_caps']['training_augmentation_calls']==c['full_caps']['augmentation_rng_calls']==0
    for path,value in [(('candidate','pad'),6),(('candidate','views_independent'),False),(('candidate','frames_share_one_offset'),False),
        (('candidate','labels_unchanged'),False),(('candidate','evaluation_augmentation'),True),(('training_device',),'bad'),
        (('updates_per_policy',),501),(('train_caps','frozen_encoder'),108),(('whole_state_initialization_equal',),False),
        (('scientific_freeze_authorizes_execution',),True),(('continuation','net_gain'),3)]:
        bad=deepcopy(c);node=bad
        for key in path[:-1]:node=node[key]
        node[path[-1]]=value
        with pytest.raises(ValueError):p.validate_scope(bad)
