"""Pure tensor/vector diagnostics; no payload loading, optimizer or environment."""
from __future__ import annotations

import math
import numpy as np

GROUPS=(('translation',0,3),('rotation',3,6),('gripper',6,7))
SCOPES=('global','late_half')
EPS_GRAD=1e-12
TARGET_NORM_FLOOR=.01
PRED_NORM_FLOOR=1e-8


def scope_masks(valid,starts,demo_lengths):
    import torch
    if valid.ndim!=2 or valid.dtype!=torch.bool or not 1<=valid.shape[0]<=8 or valid.shape[1]!=10:
        raise ValueError('bounded [1..8,10] boolean window mask required')
    b=valid.shape[0]
    if starts.shape!=(b,) or demo_lengths.shape!=(b,) or starts.dtype!=torch.int64 or demo_lengths.dtype!=torch.int64:
        raise ValueError('integer source start/length metadata required')
    if starts.device!=valid.device or demo_lengths.device!=valid.device:
        raise ValueError('source metadata device differs')
    t=starts[:,None]+torch.arange(10,device=valid.device)
    if bool((starts<1).any()) or bool((starts>=demo_lengths).any()) or bool(((starts-1)%10!=0).any()) or not torch.equal(valid,t<demo_lengths[:,None]):
        raise ValueError('causal stride10 source prefix mask differs')
    return {'global':valid,'late_half':valid & (2*t>=demo_lengths[:,None])}


def component_gradients(prediction,target,masks,totals,blocks,*,on_query=None):
    """One supplied forward graph, <=6 functional queries, common7N denominator.

    Sum the returned per-batch vectors across batches to obtain the full-scope
    mean-loss gradient. No parameter.grad accumulation, clipping or updates.
    """
    import torch
    if (prediction.shape!=target.shape or prediction.ndim!=3 or prediction.shape[-1]!=7
            or prediction.device!=target.device or prediction.dtype!=target.dtype
            or prediction.dtype not in (torch.float32,torch.float64)):
        raise ValueError('matching [B,T,7] prediction and target required')
    if not prediction.requires_grad or target.requires_grad or not torch.isfinite(prediction).all() or not torch.isfinite(target).all():
        raise ValueError('finite differentiable prediction and detached target required')
    if set(masks)!=set(SCOPES) or set(totals)!=set(SCOPES) or not blocks or set(blocks)!={'readout','fusion'}:
        raise ValueError('fixed two scopes and shared blocks required')
    parameters=[];sizes={}
    for name,values in blocks.items():
        if not values or any(not p.requires_grad or p.grad is not None for p in values):
            raise ValueError('active shared parameters with empty grad buffers required')
        sizes[name]=len(values);parameters.extend(values)
    if len({id(p) for p in parameters})!=len(parameters):raise ValueError('shared parameter blocks overlap')
    jobs=[]
    for scope in SCOPES:
        mask=masks[scope]
        if mask.dtype!=torch.bool or mask.shape!=prediction.shape[:2] or mask.device!=prediction.device:
            raise ValueError('scope mask differs')
        n=int(mask.sum())
        if type(totals[scope]) is not int or totals[scope]<n or totals[scope]<0:
            raise ValueError('full-scope denominator differs')
        if n:
            if totals[scope]<1:raise ValueError('nonempty scope needs positive denominator')
            for group,lo,hi in GROUPS:jobs.append((scope,group,lo,hi))
    if bool((masks['late_half'] & ~masks['global']).any()):raise ValueError('late mask outside global scope')
    errors=(prediction-target).square();out={}
    for index,(scope,group,lo,hi) in enumerate(jobs):
        loss=(errors[:,:,lo:hi]*masks[scope][:,:,None]).sum()/(7*totals[scope])
        if on_query is not None:on_query(scope,group,sum(p.numel() for p in parameters))
        grads=torch.autograd.grad(loss,parameters,retain_graph=index<len(jobs)-1,create_graph=False,allow_unused=False)
        if any(not torch.isfinite(g).all() for g in grads):raise ValueError('nonfinite shared gradient')
        pos=0;vectors={}
        for block,size in sizes.items():
            vectors[block]=torch.cat([v.detach().reshape(-1).to(dtype=torch.float64) for v in grads[pos:pos+size]])
            pos+=size
        out[scope,group]=dict(loss_contribution=float(loss.detach()),vectors=vectors)
    if any(p.grad is not None for p in parameters):raise ValueError('functional audit populated parameter.grad')
    return out


def gradient_geometry(vectors):
    """Float64 raw-gradient geometry; norm shares are not update shares."""
    names=[g[0] for g in GROUPS]
    if set(vectors)!=set(names):raise ValueError('three component vectors required')
    arrays=[np.asarray(vectors[k],dtype=np.float64) for k in names]
    if any(a.ndim!=1 or a.size<1 or not np.isfinite(a).all() for a in arrays) or len({a.shape for a in arrays})!=1:
        raise ValueError('finite equally sized gradient vectors required')
    gram=np.array([[float(a@b) for b in arrays] for a in arrays],dtype=np.float64)
    if not np.isfinite(gram).all():raise ValueError('gradient dot product overflow')
    norms=np.sqrt(np.maximum(np.diag(gram),0.));total=float(norms.sum())
    pairs={}
    for i,j in [(0,1),(0,2),(1,2)]:
        pairs[names[i]+'__'+names[j]]=None if norms[i]<=EPS_GRAD or norms[j]<=EPS_GRAD else float(np.clip(gram[i,j]/(norms[i]*norms[j]),-1.,1.))
    return dict(coordinates=int(arrays[0].size),gram=gram.tolist(),norms=dict(zip(names,norms.tolist())),
        rms_gradients={k:float(norms[i]/math.sqrt(arrays[0].size)) for i,k in enumerate(names)},
        norm_shares={k:None if total<=EPS_GRAD else float(norms[i]/total) for i,k in enumerate(names)},
        cosines=pairs,norm_sum=total,combined_norm=float(np.linalg.norm(sum(arrays))),
        translation_dot_total=float(gram[0].sum()))


def cancellation_ratio(aggregate,batch_norms):
    vector=np.asarray(aggregate,dtype=np.float64);parts=np.asarray(batch_norms,dtype=np.float64)
    if vector.ndim!=1 or not vector.size or parts.ndim!=1 or not parts.size or not np.isfinite(vector).all() or not np.isfinite(parts).all() or (parts<0).any():
        raise ValueError('finite aggregate gradient and nonnegative part norms required')
    denominator=float(parts.sum())
    if denominator<=EPS_GRAD:return None
    ratio=float(np.linalg.norm(vector)/denominator)
    if not math.isfinite(ratio) or ratio>1+1e-8:raise ValueError('gradient triangle inequality differs')
    return min(1.,ratio)


def translation_statistics(prediction,target):
    """Raw per-row ratios require a target floor; undefined directions stay None."""
    p=np.asarray(prediction,dtype=np.float64);t=np.asarray(target,dtype=np.float64)
    if p.shape!=t.shape or p.ndim!=2 or p.shape[1]!=3 or p.shape[0]<1 or not np.isfinite(p).all() or not np.isfinite(t).all():
        raise ValueError('finite paired [N,3] translation vectors required')
    pn=np.linalg.norm(p,axis=1);tn=np.linalg.norm(t,axis=1);eligible=tn>=TARGET_NORM_FLOOR
    direction=eligible & (pn>=PRED_NORM_FLOOR)
    ratios=pn[eligible]/tn[eligible]
    cos=np.sum(p[direction]*t[direction],axis=1)/(pn[direction]*tn[direction])
    cos=np.clip(cos,-1.,1.)
    def rms_ratio(mask):
        energy=float(np.square(t[mask]).sum())
        return None if not bool(mask.any()) or energy<=1e-24 else math.sqrt(float(np.square(p[mask]).sum())/energy)
    energy=float(np.square(t[eligible]).sum())
    return dict(rows=len(t),eligible_rows=int(eligible.sum()),eligible_fraction=float(eligible.mean()),
        direction_rows=int(direction.sum()),direction_fraction=float(direction.sum()/eligible.sum()) if eligible.any() else None,
        target_rms=float(np.sqrt(np.square(t).sum()/len(t))),prediction_rms=float(np.sqrt(np.square(p).sum()/len(p))),
        all_rows_rms_ratio=rms_ratio(np.ones(len(t),bool)),eligible_rms_ratio=rms_ratio(eligible),
        eligible_relative_rmse=None if energy<=1e-24 else math.sqrt(float(np.square(p[eligible]-t[eligible]).sum())/energy),
        ratio_quantiles=None if not len(ratios) else np.quantile(ratios,[.1,.5,.9]).tolist(),
        ratio_at_most_half_fraction=None if not len(ratios) else float(np.mean(ratios<=.5)),
        direction_cosine_median=None if not len(cos) else float(np.median(cos)),
        negative_direction_fraction=None if not len(cos) else float(np.mean(cos<0)),
        predicted_near_zero_fraction=None if not eligible.any() else float(np.mean(pn[eligible]<PRED_NORM_FLOOR)))


def component_statistics(prediction,target):
    p=np.asarray(prediction,dtype=np.float64);t=np.asarray(target,dtype=np.float64)
    if p.shape!=t.shape or p.ndim!=2 or p.shape[1]!=7 or not len(p) or not np.isfinite(p).all() or not np.isfinite(t).all():
        raise ValueError('finite paired [N,7] actions required')
    e=np.square(p-t);n=len(p)
    return dict(rows=n,axis_mse=e.mean(axis=0).tolist(),axis_target_mean=t.mean(axis=0).tolist(),
        axis_target_std=t.std(axis=0).tolist(),axis_target_rms=np.sqrt(np.square(t).mean(axis=0)).tolist(),
        original_seven_dimensional_mse=float(e.mean()),
        group_mse={name:float(e[:,lo:hi].mean()) for name,lo,hi in GROUPS},
        group_original_loss_contribution={name:float(e[:,lo:hi].sum()/(7*n)) for name,lo,hi in GROUPS},
        translation=translation_statistics(p[:,:3],t[:,:3]))


def seed_signal(translation,batch_geometry):
    """Predeclared descriptive admission signals; no causal or significance test."""
    t=translation
    quality=t['eligible_rows']>=100 and t['eligible_fraction']>=.10
    shrink=t['eligible_rms_ratio'] is not None and t['eligible_rms_ratio']<=.5
    direction=(t['direction_rows']>=100 and t['direction_fraction'] is not None and t['direction_fraction']>=.5
        and t['direction_cosine_median'] is not None and t['direction_cosine_median']<.5)
    relative=t['eligible_relative_rmse'] is not None and t['eligible_relative_rmse']>=.5
    underfit=quality and relative and (shrink or direction)
    blocks={};all_quality=quality
    if set(batch_geometry)!={'readout','fusion'}:raise ValueError('both fixed shared blocks required')
    for block,rows in batch_geometry.items():
        if not rows:raise ValueError('late-scope batch records required')
        share=[r['norm_shares']['translation'] for r in rows if r['norms']['translation']>EPS_GRAD and r['norm_shares']['translation'] is not None]
        valid=len(share)>=8 and len(share)/len(rows)>=.5
        low=valid and sum(v<.1 for v in share)/len(share)>=.5
        pair_flags={};pair_coverage={}
        for pair in ['translation__rotation','translation__gripper']:
            values=[r['cosines'][pair] for r in rows if r['cosines'][pair] is not None]
            coverage=len(values)>=8 and len(values)/len(rows)>=.5
            pair_coverage[pair]=coverage
            pair_flags[pair]=coverage and sum(v<=-.2 for v in values)/len(values)>=.5
        conflict=any(pair_flags.values())
        all_quality=all_quality and valid
        blocks[block]=dict(share_coverage_sufficient=valid,low_share=low,conflict=conflict,
            pair_coverage=pair_coverage,pair_conflict=pair_flags,gradient_signal=bool(low or conflict))
    joint=bool(all_quality and underfit and all(v['gradient_signal'] for v in blocks.values()))
    any_flag=bool(shrink or direction or relative or any(v['gradient_signal'] for v in blocks.values()))
    return dict(coverage_sufficient=bool(all_quality),translation_underfit_signal=bool(underfit),
        shrinkage_signal=bool(shrink),direction_signal=bool(direction),relative_error_signal=bool(relative),
        blocks=blocks,joint_weighting_signal=joint,any_flag=any_flag)


def audit_decision(per_seed):
    if set(per_seed)!={'20261106','20261107','20261108'}:raise ValueError('three frozen seeds required')
    if any(type(v[k]) is not bool for v in per_seed.values() for k in ['joint_weighting_signal','coverage_sufficient','any_flag']):
        raise ValueError('strict boolean seed decisions required')
    if any(v['joint_weighting_signal'] and not (v['coverage_sufficient'] and v['any_flag']) for v in per_seed.values()):
        raise ValueError('joint signal lacks coverage or anomaly')
    hits=sum(bool(v['joint_weighting_signal']) for v in per_seed.values())
    if hits>=2:status='support_designing_one_weighted_candidate'
    elif all(v['coverage_sufficient'] and not v['any_flag'] for v in per_seed.values()):status='no_prespecified_anomaly_on_fixed_source_probes'
    else:status='mixed_or_insufficient_evidence'
    return dict(status=status,joint_signal_seeds=hits,v7_training_authorized=False,automatic_weight_selection=False,
        global_causal_exclusion=False,optimizer_updates=0,native_steps=0)
