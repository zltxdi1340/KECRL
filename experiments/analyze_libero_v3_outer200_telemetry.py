"""CPU-only scalar analysis of audited JSON. No Torch, models, data or environment."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import statistics

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT/'results/libero-v3-outer200-telemetry-20261128-v1'
ARMS = ('B_fomaml_context_free', 'C_pooled_bc_context_free')
ALL_ARMS = ('A_original',) + ARMS
SEEDS = (2026112701, 2026112702, 2026112703)
SOURCES = (0, 1, 3, 4, 7)
P = 1499144
WINDOWS = {'early20':(1,20), 'late20':(181,200),
           'block1':(1,50), 'block2':(51,100), 'block3':(101,150), 'block4':(151,200)}
TRAIN = ROOT/'results/libero-v3-outer200-20261127-v2/train'
EVAL = ROOT/'results/libero-v3-outer200-eval-20261127-v1/eval'
INPUTS = {'train_binding':ROOT/'configs/libero-v3-outer200-train-binding_v3.json',
    'eval_binding':ROOT/'configs/libero-v3-outer200-eval-binding_v1.json',
    'science':ROOT/'configs/libero-v3-outer200-science_v1.json',
    **{'train_'+key:TRAIN/(name+'.json') for key,name in
       [('raw','training'),('process','process'),('audit','independent-audit'),('completion','completion')]},
    **{'eval_'+key:EVAL/(name+'.json') for key,name in
       [('raw','evaluation'),('process','process'),('audit','independent-audit'),('completion','completion')]}}
ROOT_SHA = {'train_binding':'c96248b1f9a186d7a7295a5b0e593330fad6e663f0d61654203a3943d8ace76a',
    'eval_binding':'d90b63ea5a5239139d39515fe97376035390f183dc24d6a8c99e59aa4d384ad7',
    'eval_completion':'a2d1e91b636ea9bd8b078e3d87efefb3b43eadf4314667b581f5f9de5e1e6e0e'}
ROUND_BAND = 1e-4  # Descriptive FP32 sensitivity band, not a certified error bound or research gate.


def require(condition, message):
    if not condition:
        raise ValueError(message)


def finite(value):
    require(type(value) in (int,float) and math.isfinite(value), 'finite numeric scalar required')
    return float(value)


def json_hash(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':')).encode()).hexdigest()


class MetadataReader:
    def __init__(self, paths):
        self.paths, self.pins, self.values = dict(paths), {}, {}

    def read(self, name, expected):
        require(name in self.paths and name not in self.values, 'one read per declared metadata file')
        path = Path(self.paths[name]).resolve()
        require(path.suffix=='.json', 'metadata JSON only; no binary payload reads')
        require(path.stat().st_size<=128*1024**2, 'bounded metadata size')
        data = path.read_bytes()
        pin = dict(path=str(path),sha256=hashlib.sha256(data).hexdigest())
        require(pin['sha256']==expected, 'metadata SHA differs: '+name)
        self.pins[name] = pin
        self.values[name] = json.loads(data)
        return self.values[name]

    def reference(self, name, item):
        require(Path(item['path']).resolve()==Path(self.paths[name]).resolve(), 'metadata reference path differs')
        return self.read(name,item['sha256'])


def load_inputs(reader):
    tb=reader.read('train_binding',ROOT_SHA['train_binding'])
    eb=reader.read('eval_binding',ROOT_SHA['eval_binding'])
    require(eb['training_binding']==reader.pins['train_binding'], 'wrong training binding')
    cfg=reader.reference('science',tb['science'])
    references={row['path']:row for row in eb['training_metadata']}
    for name in ['train_completion','train_audit','train_process','train_raw']:
        reader.reference(name,references[str(INPUTS[name])])
    tr,ta,tp,tc=[reader.values['train_'+k] for k in ['raw','audit','process','completion']]
    require(tr['status']=='complete_outer200_training_pending_independent_audit','complete source200 metadata required')
    require(tc['training']==ta['raw']==tp['training_result']==reader.pins['train_raw']
        and tc['audit']==reader.pins['train_audit'] and ta['primary_process']==reader.pins['train_process']
        and ta['binding']==tp['binding']==reader.pins['train_binding'] and ta['pid']!=tp['pid'],
        'training provenance chain differs')
    ec=reader.read('eval_completion',ROOT_SHA['eval_completion'])
    ea=reader.reference('eval_audit',ec['audit'])
    er=reader.reference('eval_raw',ec['evaluation'])
    require(er['status']=='complete_outer200_360_pending_independent_audit','complete360 evaluation metadata required')
    ep=reader.reference('eval_process',ea['process'])
    require(ea['raw']==reader.pins['eval_raw'] and ea['binding']==ep['binding']==reader.pins['eval_binding']
        and ea['pid']!=ep['pid'] and er['decision']==ea['decision']==ec['decision'], 'evaluation provenance differs')
    require(ta['status']=='passed_independent_outer200_training_audit' and ta['checks']==216451
        and ea['status']=='passed_independent_outer200_360_audit' and ea['checks']==10925
        and tc['status']=='complete_independently_audited_outer200_training'
        and ec['status']=='complete_independently_audited_outer200_360_v1', 'completed audited campaigns required')
    require(cfg['source_optimizer']['inner_steps']==1 and cfg['source_optimizer']['inner_lr']==.001
        and cfg['adaptation']['updates_per_final_policy']==500 and cfg['adaptation']['adaptation_optimizer']=='Adam',
        'optimizer/horizon definition changed')
    require(tr['ledger']==tp['ledger'] and er['ledger']==ep['ledger'], 'process ledger differs')
    for stage,raw,audit in [('train',tr,ta),('eval',er,ea)]:
        require(set(raw['ledger']['counts'])==set(audit['actual_operations']), 'complete actual counters required')
        for key,want in audit['actual_operations'].items():
            require(type(want) is int and raw['ledger']['counts'][key]==dict(attempted=want,completed=want),
                stage+' counter mismatch: '+key)
    require(len(reader.values)==11, 'fixed eleven metadata inputs')
    return cfg,tr,er


def gradient_geometry(norms, mean_norm):
    """Identify aggregate alignment, not individual pair directions, from norms."""
    r=[finite(x) for x in norms];m=finite(mean_norm)
    require(len(r)==4 and min(r+[m])>=0, 'four nonnegative task norms')
    scale=max(r+[m])
    if scale==0:
        return dict(weighted_cosine=None,weighted_cosine_raw=None,resultant_fraction=None,
                    mean_pair_dot=0.,reconstruction_boundary_clipped=False)
    v=[x/scale for x in r];mu=m/scale;total=math.fsum(v)
    require(max(0.,2*max(v)-total)-ROUND_BAND<=4*mu<=total+ROUND_BAND,
            'task/mean norms violate vector-sum bounds')
    pair_dot=(16*mu*mu-math.fsum(x*x for x in v))/2
    denominator=math.fsum(v[i]*v[j] for i in range(4) for j in range(i+1,4))
    cosine=pair_dot/denominator if denominator else None
    require(cosine is None or -1-ROUND_BAND<=cosine<=1+ROUND_BAND, 'invalid reconstructed cosine')
    return dict(weighted_cosine=None if cosine is None else min(1.,max(-1.,cosine)),
        weighted_cosine_raw=cosine,resultant_fraction=4*mu/total if total else None,
        mean_pair_dot=pair_dot*scale*scale/6,
        reconstruction_boundary_clipped=cosine is not None and not -1<=cosine<=1)


def support_query_cosine(support,query,average):
    s,q,a=[finite(x) for x in [support,query,average]]
    require(min(s,q,a)>=0, 'nonnegative support/query norms')
    scale=max(s,q,a)
    if scale==0:return None
    s,q,a=s/scale,q/scale,a/scale
    require(abs(s-q)-ROUND_BAND<=2*a<=s+q+ROUND_BAND,'support/query average violates vector bounds')
    if s==0 or q==0:return None
    value=(4*a*a-s*s-q*q)/(2*s*q)
    require(-1-ROUND_BAND<=value<=1+ROUND_BAND,'invalid support/query cosine')
    return min(1.,max(-1.,value))


def validate_trace(raw):
    expected=[]
    for probe in (0,1):
        for seed in SEEDS:
            for arm in ARMS:
                for update in range(200):
                    identity=dict(kind='source',probe=probe,seed=seed,arm=arm,update=update)
                    for task in (t for t in SOURCES if t!=probe):
                        expected.extend(dict(**identity,operation='source_data_gradients',task=task,coordinates=P) for _ in range(2))
                        expected.append(dict(**identity,operation='identity_pullback',task=task,coordinates=P))
                    expected.append(dict(**identity,operation='source_outer',coordinates=P))
        expected.extend(dict(kind='target',probe=probe,seed=seed,arm=arm,update=update,
            operation='target_updates',coordinates=P) for seed in SEEDS for arm in ALL_ARMS for update in range(500))
    require(raw['autograd_trace']==expected, 'exact40200 observed operation identities/order required')
    require(all(all(type(row[key]) is int for key in ['probe','seed','update','coordinates'])
        and ('task' not in row or type(row['task']) is int) for row in raw['autograd_trace']), 'typed trace identities')


def extract(raw, evaluation):
    require(raw['policy_parameters']==raw['generator_parameters']==P and raw['denied_payloads']==[]
        and raw['probe_query_allowed'] is False, 'fixed policy and source scope required')
    expected=[(p,s,a) for p in (0,1) for s in SEEDS for a in ARMS]
    require([(r['probe'],r['seed'],r['arm']) for r in raw['sources']]==expected, 'exact12 source identities/order')
    require(all(type(r['probe']) is type(r['seed']) is int for r in raw['sources']),'typed source identities')
    validate_trace(raw)
    jobs=[(p,s,a,i) for p in (0,1) for s in SEEDS for a in ALL_ARMS for i in range(20)]
    require([(r['probe_task'],r['seed'],r['arm'],r['initial_state_index']) for r in evaluation['rows']]==jobs
        and all(type(r['success']) is bool and all(type(r[k]) is int for k in ['probe_task','seed','initial_state_index'])
            and r['episode_id']==f"{r['probe_task']}-{r['seed']}-{r['arm']}-{r['initial_state_index']:02d}"
            for r in evaluation['rows']), 'complete360 evaluation identities')
    target_ids=[(p,s,a) for p in (0,1) for s in SEEDS for a in ALL_ARMS]
    require([(r['probe'],r['seed'],r['arm']) for r in raw['targets']]==target_ids,'exact18 target identities')
    require(all(type(r['probe']) is type(r['seed']) is int for r in raw['targets']),'typed target identities')
    contexts={}
    for target in raw['targets']:
        key=tuple(target[k] for k in ['probe','seed','arm'])
        require(target['updates']==500 and len(target['losses'])==500, 'target500 online loss history required')
        losses=[finite(x) for x in target['losses']];require(min(losses)>=0,'nonnegative target losses')
        successes=sum(r['success'] for r in evaluation['rows'] if (r['probe_task'],r['seed'],r['arm'])==key)
        contexts[key]=dict(target_online_first20=statistics.mean(losses[:20]),
            target_online_last20=statistics.mean(losses[-20:]),closed_loop_successes=successes,
            closed_loop_episodes=20)
    updates=[];tasks=[];plans={}
    for source in raw['sources']:
        probe,seed,arm=(source[k] for k in ['probe','seed','arm']);is_B=arm==ARMS[0]
        require(type(source['updates']) is int and source['updates']==200 and len(source['history'])==len(source['batch_plan'])==200,
                'all200 source updates and batches required')
        require(source['batch_hash']==json_hash(source['batch_plan']),'source sample plan SHA differs')
        if (probe,seed) in plans:require(plans[(probe,seed)]==source['batch_plan'],'B/C sampled batches differ')
        else:plans[(probe,seed)]=source['batch_plan']
        clip_counts=dict(support_events=0,support_clipped=0,outer_events=0,outer_clipped=0)
        for index,receipt in enumerate(source['history'],1):
            require(receipt['arm']==arm and receipt['source_spi_count']==4
                and receipt['data_gradient_calls']==8 and receipt['identity_pullbacks']==4
                and receipt['generator_vjp_calls']==0 and receipt['generator_optimizer_updates']==1
                and receipt['disposable_policy_sgd_updates']==4*int(is_B), 'source receipt scope differs')
            require(all(type(receipt[k]) is int for k in ['source_spi_count','data_gradient_calls','identity_pullbacks',
                'generator_vjp_calls','generator_optimizer_updates','disposable_policy_sgd_updates']), 'typed operation counts')
            t=receipt['telemetry'];rr=t['tasks']
            require([r['task_id'] for r in rr]==[x for x in SOURCES if x!=probe], 'four source tasks in route order')
            require(all(type(r['task_id']) is int for r in rr), 'typed source task identities')
            norms=[]
            for row in rr:
                scalars={k:finite(row[k]) for k in ['support_loss','query_loss','support_gradient_norm',
                    'query_gradient_norm','task_gradient_norm']}
                require(min(scalars.values())>=0,'nonnegative task scalars')
                require(row['support_clip_applied'] is is_B,'B-only support clipping')
                scale=row['support_clip_scale']
                if is_B:
                    require(type(scale) is float and 0<scale<=1 and row['support_clip_triggered'] is (scale<1),
                            'actual B support clipping receipt')
                    require(scalars['task_gradient_norm']==scalars['query_gradient_norm'],'B uses post1-step query gradient')
                else:require(scale is None and row['support_clip_triggered'] is False,'C has no support clip event')
                norms.append(scalars['task_gradient_norm'])
                clip_counts['support_events']+=int(is_B)
                clip_counts['support_clipped']+=int(row['support_clip_triggered'])
                tasks.append(dict(probe=probe,seed=seed,arm=arm,update=index,task=row['task_id'],**scalars,
                    source_objective=scalars['query_loss'] if is_B else (scalars['support_loss']+scalars['query_loss'])/2,
                    support_clip_scale=scale,support_clip_triggered=row['support_clip_triggered'],
                    C_support_query_cosine=None if is_B else support_query_cosine(scalars['support_gradient_norm'],
                        scalars['query_gradient_norm'],scalars['task_gradient_norm'])))
            m=finite(t['preclip_mean_gradient_norm']);d=finite(t['task_gradient_rms_dispersion'])
            require(m==receipt['outer_gradient_norm'] and d==math.sqrt(max(0.,sum(x*x for x in norms)/4-m*m)),
                    'saved task dispersion/mean inconsistent')
            scale=finite(t['outer_clip_scale']);flag=t['outer_clip_triggered']
            require(0<scale<=1 and type(flag) is bool and flag is (scale<1),'actual outer clipping receipt')
            clip_counts['outer_events']+=1;clip_counts['outer_clipped']+=int(flag)
            require(t['cumulative_clipping']==clip_counts,'cumulative clipping counts differ')
            require(t['outer_clipping_frequency']==clip_counts['outer_clipped']/index,'outer clip frequency differs')
            require(t['support_clipping_frequency']==(clip_counts['support_clipped']/(4*index) if is_B else None),
                    'support frequency requires the correct event denominator')
            recent=tasks[-4:]
            updates.append(dict(probe=probe,seed=seed,arm=arm,update=index,
                source_objective=statistics.mean(r['source_objective'] for r in recent),
                support_loss=statistics.mean(r['support_loss'] for r in recent),
                query_loss=statistics.mean(r['query_loss'] for r in recent),
                mean_task_gradient_norm=statistics.mean(norms),preclip_mean_gradient_norm=m,
                task_gradient_rms_dispersion=d,outer_clip_scale=scale,outer_clip_triggered=flag,
                B_support_clip_fraction=sum(r['support_clip_triggered'] for r in recent)/4 if is_B else None,
                C_support_query_cosine=statistics.mean(v for r in recent if (v:=r['C_support_query_cosine']) is not None)
                    if any(r['C_support_query_cosine'] is not None for r in recent) else None,
                **gradient_geometry(norms,m)))
    require(len(updates)==2400 and len(tasks)==9600,'complete update/task records')
    return updates,tasks,contexts


def stats(values):
    values=[float(x) for x in values if x is not None]
    if not values:return dict(n=0,mean=None,median=None,minimum=None,maximum=None,std=None)
    return dict(n=len(values),mean=statistics.mean(values),median=statistics.median(values),
        minimum=min(values),maximum=max(values),std=statistics.pstdev(values))


def slope(rows,key):
    pairs=[(r['update'],r[key]) for r in rows if r[key] is not None]
    if len(pairs)<2:return None
    x=statistics.mean(p[0] for p in pairs);y=statistics.mean(p[1] for p in pairs)
    return sum((a-x)*(b-y) for a,b in pairs)/sum((a-x)**2 for a,b in pairs)


METRICS=('source_objective','support_loss','query_loss','preclip_mean_gradient_norm',
    'mean_task_gradient_norm','task_gradient_rms_dispersion','weighted_cosine','resultant_fraction',
    'outer_clip_triggered','B_support_clip_fraction','C_support_query_cosine')


def summarize(updates,tasks,contexts):
    runs=[]
    for probe in (0,1):
        for seed in SEEDS:
            for arm in ARMS:
                rows=[r for r in updates if (r['probe'],r['seed'],r['arm'])==(probe,seed,arm)]
                windows={name:{key:stats(r[key] for r in rows if lo<=r['update']<=hi)
                    for key in METRICS} for name,(lo,hi) in WINDOWS.items()}
                early=windows['early20']['source_objective']['mean'];late=windows['late20']['source_objective']['mean']
                block=[windows['block'+str(i)]['source_objective']['mean'] for i in range(1,5)]
                runs.append(dict(probe=probe,seed=seed,arm=arm,windows=windows,
                    objective_early20=early,objective_late20=late,objective_late_over_early=late/early if early else None,
                    objective_block_means=block,all_block_transitions_decreasing=all(a>b for a,b in zip(block,block[1:])),
                    objective_decreasing_adjacent_fraction=sum(a['source_objective']>b['source_objective'] for a,b in zip(rows,rows[1:]))/199,
                    full_objective_OLS_slope=slope(rows,'source_objective'),late50_objective_OLS_slope=slope(rows[-50:],'source_objective'),
                    outer_clip_frequency=statistics.mean(r['outer_clip_triggered'] for r in rows),
                    **contexts[(probe,seed,arm)]))
    aggregate=[]
    for arm in ARMS:
        for name,(lo,hi) in WINDOWS.items():
            rows=[r for r in updates if r['arm']==arm and lo<=r['update']<=hi]
            aggregate.append(dict(arm=arm,window=name,problems=6,
                metrics={key:stats(r[key] for r in rows) for key in METRICS}))
    per_task=[]
    for probe in (0,1):
        for arm in ARMS:
            for task in (t for t in SOURCES if t!=probe):
                for name,(lo,hi) in WINDOWS.items():
                    rows=[r for r in tasks if (r['probe'],r['arm'],r['task'])==(probe,arm,task) and lo<=r['update']<=hi]
                    per_task.append(dict(probe=probe,arm=arm,task=task,window=name,problems=3,
                        metrics={key:stats(r[key] for r in rows) for key in
                            ['source_objective','support_loss','query_loss','support_gradient_norm','query_gradient_norm',
                             'task_gradient_norm','C_support_query_cosine']}))
    return dict(runs=runs,arm_windows=aggregate,task_windows=per_task)


def write_json(path,value):
    with Path(path).open('x') as handle:json.dump(value,handle,ensure_ascii=False,indent=2,allow_nan=False);handle.write('\n')


def write_csv(path,rows):
    with Path(path).open('x',newline='') as handle:
        writer=csv.DictWriter(handle,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)


def plot(updates,output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    figures=[]
    lookup={(r['probe'],r['seed'],r['arm'],r['update']):r for r in updates}
    fig,axes=plt.subplots(2,3,figsize=(13,7),constrained_layout=True)
    titles=[('source_objective','Own source objective'),('support_loss','Support before adaptation'),
        ('query_loss','Query: B after one SGD; C unadapted'),('preclip_mean_gradient_norm','Mean gradient L2 before outer clip'),
        ('weighted_cosine','Norm-product-weighted task cosine'),('task_gradient_rms_dispersion','Across-task gradient RMS dispersion')]
    for ax,(metric,title) in zip(axes.flat,titles):
        for arm,color,label in zip(ARMS,['#0072B2','#D55E00'],['B: 1-step FOMAML','C: pooled BC']):
            values=np.array([[lookup[(p,s,arm,u)][metric]
                for u in range(1,201)] for p in (0,1) for s in SEEDS],dtype=float)
            for y in values:ax.plot(range(1,201),y,color=color,alpha=.12,linewidth=.6)
            ax.fill_between(range(1,201),*np.nanquantile(values,[.25,.75],axis=0),color=color,alpha=.17)
            ax.plot(range(1,201),np.nanmean(values,axis=0),color=color,label=label,linewidth=1.5)
        ax.set_title(title,fontsize=10);ax.set_xlabel('Source Adam update');ax.grid(alpha=.2)
        if metric=='weighted_cosine':ax.axhline(0,color='black',linewidth=.6);ax.set_ylim(-1,1)
        elif metric in ['source_objective','support_loss','query_loss','preclip_mean_gradient_norm','task_gradient_rms_dispersion']:ax.set_yscale('log')
    axes[0,0].legend(fontsize=8)
    fig.suptitle('outer_200 archived online minibatches; 6 problems per arm, shading = IQR (not CI)',fontsize=11)
    for suffix in ['svg','pdf','png']:
        path=output/('source-curves.'+suffix);fig.savefig(path,dpi=180);figures.append(path.name)
    plt.close(fig)
    return dict(matplotlib_version=matplotlib.__version__,numpy_version=np.__version__,files=figures)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--run',action='store_true');args=parser.parse_args()
    require(args.run,'explicit --run required')
    OUTPUT.mkdir(parents=True,exist_ok=False)
    scope=dict(kind='posthoc_readonly_outer200_archived_scalar_analysis',windows=WINDOWS,
        metadata_files={k:str(v) for k,v in INPUTS.items()},source_models=12,updates=2400,task_rows=9600,
        operation_trace=40200,new_model_constructions=0,new_model_forwards=0,new_gradients=0,
        optimizer_updates=0,HDF5_reads=0,checkpoint_reads=0,initial_reads=0,RGB_or_NPZ_reads=0,native_steps=0,
        interpretation='descriptive minibatch curves and aggregate norm identities, not causal proof of horizon mismatch')
    write_json(OUTPUT/'scope.json',scope)
    reader=MetadataReader(INPUTS);cfg,raw,evaluation=load_inputs(reader)
    updates,tasks,contexts=extract(raw,evaluation)
    summary=summarize(updates,tasks,contexts)
    write_csv(OUTPUT/'update-scalars.csv',updates);write_csv(OUTPUT/'task-scalars.csv',tasks)
    short=[{k:v for k,v in r.items() if k!='windows'} for r in summary['runs']]
    write_csv(OUTPUT/'run-summary.csv',short)
    write_json(OUTPUT/'analysis.json',dict(status='complete_readonly_archived_scalar_analysis',scope=scope,
        inputs=reader.pins,optimizers=dict(source=cfg['source_optimizer'],target=cfg['adaptation']),
        counts=dict(operation_trace=40200,source_updates=len(updates),source_tasks=len(tasks),paired_problems=6),
        **summary,closed_loop_decision=evaluation['decision']))
    plots=plot(updates,OUTPUT)
    write_json(OUTPUT/'completion.json',dict(status='complete_readonly_outer200_scalar_analysis_and_plots',
        metadata_reads=len(reader.pins),source_updates=2400,task_rows=9600,plots=plots,
        new_model_forwards=0,new_gradients=0,optimizer_updates=0,native_steps=0))
    print(json.dumps(dict(output=str(OUTPUT),updates=2400,tasks=9600,metadata_reads=len(reader.pins),native_steps=0)))


if __name__=='__main__':main()
