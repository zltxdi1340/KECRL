"""Invented action heads and masks only; no original payload or SHA."""
import numpy as np
import pytest
import torch

from experiments import diagnose_libero_v3_task1_initialization as d


def test_generated_head_uses_weight_residual_and_separate_final7_bias():
    w=torch.zeros(7,256);b=torch.arange(7,dtype=torch.float32)
    projection=torch.zeros(1799,11);projection[:1792,0]=.25;projection[1792:,2]=.5
    context=torch.zeros(11);context[[0,2,7]]=1
    weight,bias,delta=d.head_parts(w,b,projection,context)
    assert torch.equal(weight,torch.full((7,256),.25))
    assert torch.equal(bias,b+.5) and delta.shape==(1799,)
    assert torch.equal(projection[:,7],torch.zeros(1799))


@pytest.mark.parametrize('where',[0,1,2,3])
def test_wrong_head_or_context_shape_rejected(where):
    args=[torch.zeros(7,256),torch.zeros(7),torch.zeros(1799,11),torch.zeros(11)]
    args[where]=args[where][:-1]
    with pytest.raises(ValueError):d.head_parts(*args)


def test_masked_support_mse_uses_global_valid7N_not_batch_average():
    prediction=np.zeros((2,10,7),np.float32);target=np.ones_like(prediction)
    mask=np.zeros((2,10),bool);mask[0,:1]=True;mask[1,:9]=True
    prediction[0,0]=2.;prediction[~mask]=1000
    score=d.support_mse(prediction,target,mask)
    assert score['valid_frames']==10 and score['MSE']==1.
    assert score['per_dimension_MSE']==[1.]*7


@pytest.mark.parametrize('kind',['empty','nonbool','wrong_shape','nan'])
def test_invalid_support_values_or_mask_rejected(kind):
    p=np.zeros((2,10,7),np.float32);a=np.ones_like(p);m=np.ones((2,10),bool)
    if kind=='empty':m[:]=False
    elif kind=='nonbool':m=m.astype(np.float32)
    elif kind=='wrong_shape':m=m[:1]
    else:p[0,0,0]=np.nan
    with pytest.raises(ValueError):d.support_mse(p,a,m)


def test_curve_is_preupdate_minibatch_not_claimed_final_whole_support():
    loss=[1.]*450+[.1]*50;summary=d.loss_summary(loss)
    assert summary['first50_mean']==1 and summary['last50_mean']==pytest.approx(.1)
    assert summary['blocks50'][-1]==pytest.approx(.1)
    assert 'not post500' in summary['interpretation']


@pytest.mark.parametrize('loss',[[0.]*499,[0.]*501,[float('nan')]*500,[-1.]*500])
def test_bad_curve_rejected(loss):
    with pytest.raises(ValueError):d.loss_summary(loss)


def test_payload_gate_denies_query_other_tasks_and_checkpoint_writes(tmp_path):
    item=dict(path=str(tmp_path/'source.pt'),sha256='0'*64)
    cfg=dict(sources=[dict(checkpoint=item)],targets=[],expected_cache=dict(source=dict(path=str(tmp_path/'task1.hdf5'))))
    gate=d.Gate(cfg)
    with gate.operation(item['path'],'load'):pass
    for path,kind in [(item['path'],'write'),(tmp_path/'task2.hdf5','load'),(tmp_path/'initial.pruned_init','load')]:
        with pytest.raises(ValueError):gate.operation(path,kind)


def test_blank_v3_cached_forward_needs_two_readouts_and_no_encoder():
    cfg=dict(cnn_channels=[32,64,128],spatial_pool_size=4,visual_embedding_dim=128,
        fusion_dim=256,recurrent_hidden_dim=256,action_dimension=7,memory_mode='cnn_only')
    model=d.make_visual_readout_policy_v3(cfg,arm='spatial_coordinates_zero_xyz',seed=123,public_state=None)
    model.eval();seen=[]
    def guard(key,fn,*args,**kwargs):seen.append(key);return fn(*args,**kwargs)
    model.compute_guard=guard
    with torch.no_grad():
        p,_=model.forward_feature_sequence(torch.zeros(1,1,512,4,4),torch.zeros(1,1,512,4,4),
            torch.zeros(1,1,7),torch.zeros(1,1,2))
    assert p.shape==(1,1,7) and not p.requires_grad
    assert seen==['spatial_readout','spatial_readout']
    assert sum(x.numel() for _,x in d.validate_policy(model))==1499144
