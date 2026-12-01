"""Metadata admission and durable, source-only context-free ABC evaluation."""
from __future__ import annotations

from contextlib import contextmanager
from copy import deepcopy
import json
import os
from pathlib import Path

from experiments import libero_v3_outer200_execution_v3 as train
from experiments import libero_v3_source_abc_execution as base
from experiments import libero_v3_source_abc_eval_recovery as disk
from experiments.libero_formal_execution import Ledger

ROOT,require,pin=train.ROOT,train.require,train.pin
science=train.science
ARMS,SEEDS=science.ARMS,science.SEEDS
LOG=ROOT/'logs/libero-v3-outer200-evaluation-preparation-20261127-v1'
CONFIG=ROOT/'configs/libero-v3-outer200-evaluation_v1.json'
LINEAGE=ROOT/'configs/libero-v3-outer200-eval-lineage_v1.json'
CONTRACT=ROOT/'configs/libero-v3-outer200-eval-contract_v1.json'
AUTH=ROOT/'configs/libero-v3-outer200-eval-authorization_v1.json'
BINDING=ROOT/'configs/libero-v3-outer200-eval-binding_v1.json'
CODE=['experiments/libero_v3_outer200_evaluation.py','experiments/run_libero_v3_outer200_eval.py',
 'experiments/audit_libero_v3_outer200_eval.py','experiments/execute_libero_v3_outer200_eval.py',
 'experiments/libero_process_watchdog_v2.py']
TEST='tests/test_libero_v3_outer200_evaluation.py'
DOC = 'docs/libero-v3-outer200-evaluation-contract-2026-11-27.md'
STATUS='complete_outer200_360_pending_independent_audit'
AUDIT_STATUS='passed_independent_outer200_360_audit'
COMPLETE_STATUS='complete_independently_audited_outer200_360_v1'
VALIDATION_NAMES=frozenset(['tests.log','tests.xml','environment.log','compile.log',
    'verification.json','core-equivalence.json','synthetic-validation.json',
    'full-flow-tests.log','full-flow-tests.xml','tests-related.log','tests-related.xml'])
tensor_hash,frozen_hash,json_hash=base.tensor_hash,base.frozen_hash,base.json_hash
durable_json,fsync_directory,append_journal,save_archive=disk.durable_json,disk.fsync_directory,disk.append_journal,disk.save_archive


def metadata():
    """Read declarations and completed training JSON, never checkpoint bytes."""
    original,binding=train.preflight();root=Path(original['output'])/'train'
    paths=[root/name for name in ['training.json','process.json','independent-audit.json','completion.json']]
    raw,process,audit,completion=[json.loads(path.read_text()) for path in paths]
    require(raw['status']==train.TRAIN_STATUS and audit['status']==train.AUDIT_STATUS
        and completion['status']==train.COMPLETE_STATUS,'independently audited context-free training required')
    require(completion['training']==pin(paths[0]) and completion['audit']==pin(paths[2])
        and audit['raw']==pin(paths[0]) and audit['primary_process']==pin(paths[1])
        and audit['binding']==pin(train.BINDING) and process['binding']==pin(train.BINDING)
        and process['pid']!=audit['pid'],'training metadata provenance changed')
    require(audit['identity_initializations_verified']==18 and audit['source_checkpoint_count']==12
        and audit['target_checkpoint_count']==18 and audit['probe_query_reads']==0,'training scope differs')
    require(audit['actual_operations']['source_outer']==2400
        and audit['actual_operations']['target_updates']==9000
        and len(raw['sources'])==12 and all(type(row['updates']) is int and row['updates']==200
            and len(row['history'])==200 for row in raw['sources']), 'audited outer200 training required')
    ids=[(p,s,a) for p in [0,1] for s in SEEDS for a in ARMS]
    require([(r['probe'],r['seed'],r['arm']) for r in raw['targets']]==ids,'exact18 trained policies required')
    targets=[]
    for row in raw['targets']:
        p,s,a=(row[k] for k in ['probe','seed','arm'])
        require(type(p) is type(s) is type(row['updates']) is int and row['updates']==500,'typed final500 policy')
        expected=Path(original['checkpoints'])/f'target-{p}-{s}-{a}-last500.pt'
        item=row['checkpoint'];require(Path(item['path']).resolve()==expected
            and len(item['sha256'])==64 and set(item['sha256'])<=set('0123456789abcdef'),'declared final checkpoint path/SHA')
        targets.append({k:row[k] for k in ['probe','seed','arm','checkpoint','updates','initial_hash','frozen','batch_hash']})
    cfg=dict(kind='outer200_source_development_360_evaluation',version=1,formal_result=False,
        science=pin(science.CONFIG),training_binding=pin(train.BINDING),
        arms=list(ARMS),seeds=list(SEEDS),probes=[0,1],policy=deepcopy(original['policy']),
        policy_parameters=1499144,context_parameters=0,versions=deepcopy(original['versions']),
        runtime=deepcopy(original['runtime']),closed_loop=deepcopy(original['closed_loop']),
        continuation=deepcopy(original['continuation']),native_steps_max=109800,
        initial_banks=base.declared_inputs(original)['initial_banks'],
        output=str(ROOT/'results/libero-v3-outer200-eval-20261127-v1'),
        training_updates=0,HDF5_reads=0,probe_query_reads=0,private_object_coordinates=False,
        no_automatic_retry=True,validation_unlocked=False,heldout_unlocked=False,qualification_unlocked=False)
    lineage=dict(training_metadata=[pin(path) for path in paths],targets=targets,jobs=science.episodes(),
        training_recovery=pin(train.RECOVERY),source_checkpoint_endpoint='last200',
        historical_episode_reuse=False,training_audit_checks=audit['checks'])
    return cfg,lineage,binding


def caps(cfg):
    require(cfg['native_steps_max']==109800,'frozen360 step envelope')
    return dict(models=18,checkpoint_sha=18,checkpoint_load=18,weight_checks=36,frozen_checks=36,
        adapters=18,resets=360,episodes=360,archive_writes=360,stabilization_steps=1800,
        native_steps=109800,policy_forward=108000,policy_actions=108000,frozen_encoder=216000,
        spatial_readout=216000,observations=108360,initial_reads=2,numeric_rows=40,
        hdf5_reads=0,backwards=0,optimizer_updates=0,extra_render_calls=0,sealed_role_reads=0)


class BudgetLedger(base.BudgetLedger):
    def __init__(self,cfg):
        self.cfg=cfg;Ledger.__init__(self,caps(cfg),seconds=cfg['runtime']['closed_loop_wall_seconds_max'])


class PayloadGate(base.PayloadGate):
    def __init__(self,cfg,lineage,*,audit=False):
        super().__init__();self.allowed={}
        require(set(cfg['initial_banks'])=={'0','1'},'only the two source probe banks')
        for row in lineage['targets']:
            require(type(row.get('probe')) is type(row.get('seed')) is int and row['probe'] in [0,1]
                and row['seed'] in SEEDS and row.get('arm') in ARMS,'only new18 target identities')
            require(Path(row['checkpoint']['path']).name.endswith(f"{row['probe']}-{row['seed']}-{row['arm']}-last500.pt"),
                'only matching new-seed last500 checkpoint names')
            self.allowed[str(Path(row['checkpoint']['path']).resolve())]={'hash','load'}
        if not audit:
            for item in cfg['initial_banks'].values():self.allowed[str(Path(item['path']).resolve())]={'load'}
        for job in lineage['jobs']:
            require(all(type(job.get(k)) is int for k in ['probe_task','seed','initial_state_index'])
                and job['probe_task'] in [0,1] and job['seed'] in SEEDS and job.get('arm') in ARMS
                and job['initial_state_index'] in range(20)
                and job.get('episode_id')==f"{job['probe_task']}-{job['seed']}-{job['arm']}-{job['initial_state_index']:02d}",
                'new source0..19 job identities only')
            self.allowed[str((Path(cfg['output'])/'eval'/(job['episode_id']+'.npz')).resolve())]={'hash','load'} if audit else {'write','hash'}
    @contextmanager
    def operation(self,path,kind):
        require(kind in self.allowed.get(str(Path(path).resolve()),set()),'payload outside bound context-free evaluation')
        with super().operation(path,kind):yield


def authority():
    return dict(authority='Current user: 建立360条source闭环评估绑定',
        preparation_only=True,real_launch_requires_next_explicit_command=True,
        training_binding=pin(train.BINDING),episodes=360,native_steps_max=109800,updates=0,HDF5_reads=0,
        initial_tasks=[0,1],initial_indices=list(range(20)),private_object_coordinates=False,
        validation=False,heldout=False,qualification=False,no_automatic_retry=True)


def contract(cfg,lineage):
    return dict(kind='outer200_source_development_evaluation_execution_v1',science=pin(science.CONFIG),
        caps=caps(cfg),targets=lineage['targets'],initial_banks=cfg['initial_banks'],
        reset='strict exact RGB and joint/gripper summary across all3 arms; stop on any difference',
        persistence='reserve305 before reset; fsync NPZ and parent; fsync journal; complete episode ledger',
        numerical_tolerances=0,training_updates=0,HDF5_reads=0,private_object_coordinates=False,
        continuation=cfg['continuation'],later_partitions_auto_unlock=False)


def validation_pins(paths):
    require(len(paths)==len(VALIDATION_NAMES) and {Path(path).name for path in paths}==VALIDATION_NAMES,
        'exact sealed evaluation validation whitelist required')
    for path in paths:require(Path(path).resolve().parent==LOG,'current preparation metadata only')
    return [pin(path) for path in paths]


def verify_human(proof):
    for key,path in [('human_primary',LOG/'human/output/eval/evaluation.json'),('human_audit',LOG/'human/audit.json')]:
        require(Path(proof[key]['path']).resolve()==path,'persistent current human evidence only')
    for key in ['human_primary','human_audit']:require(pin(proof[key]['path'])==proof[key],'human evidence missing/changed')


def prepare(validation):
    require(not BINDING.exists(),'evaluation binding cannot be overwritten')
    cfg,lineage,parent=metadata();require(not Path(cfg['output']).exists(),'fresh evaluation namespace required')
    require(validation_pins([r['path'] for r in validation])==validation,'validation changed')
    proof=next((r for r in validation if Path(r['path']).name=='verification.json'),None)
    require(proof is not None,'synthetic machine proof required');v=json.loads(Path(proof['path']).read_text())
    require(v['status']=='passed_full_outer200_360_synthetic_and_fresh_audit'
        and v['original_research_payload_reads']==v['original_research_payload_SHA']==v['real_native_steps']==v['real_optimizer_updates']==0
        and v['environment_passed'],'zero-research full synthetic proof required')
    require({r['path'] for r in v['tested_code']}=={str(ROOT/n) for n in CODE+[TEST,DOC]},'complete tested code closure')
    require(all(pin(r['path'])==r for r in v['tested_code']),'code changed after tests');verify_human(v)
    h=json.loads(Path(v['human_audit']['path']).read_text())
    require(h['status']==AUDIT_STATUS and h['episodes']==360 and h['actual_operations']['native_steps']==109800
        and h['actual_operations']['optimizer_updates']==0 and h['checkpoint_reads']==18
        and h['primary_pid']!=h['pid'] and h['decision']['passed'] is False
        and h['decision']['validation_authorized'] is False and h['decision']['heldout_authorized'] is False,'full envelope and refusal gate required')
    for path,value in [(CONFIG,cfg),(LINEAGE,lineage),(AUTH,authority()),(CONTRACT,contract(cfg,lineage))]:durable_json(path,value)
    deps={r['path']:r for r in parent['code_dependencies']}
    for path in [ROOT/n for n in CODE+[TEST,DOC]]+[train.BINDING,CONFIG,LINEAGE,CONTRACT,AUTH]:
        item=pin(path);require(item['path'] not in deps or deps[item['path']]==item,'immutable parent dependency conflict');deps[item['path']]=item
    durable_json(BINDING,dict(status='bound_context_free_replication_eval_before_payload',config=pin(CONFIG),lineage=pin(LINEAGE),
        contract=pin(CONTRACT),authorization=pin(AUTH),training_binding=pin(train.BINDING),
        code_dependencies=[deps[k] for k in sorted(deps)],validation=validation,training_metadata=lineage['training_metadata'],
        research_payload_reads_before_binding=0,research_payload_SHA_before_binding=0))
    preflight(BINDING);return BINDING


def preflight(binding=BINDING):
    require(Path(binding).resolve()==BINDING,'fixed context-free evaluation binding')
    cfg,lineage,parent=metadata();b=json.loads(BINDING.read_text())
    require(json.loads(CONFIG.read_text())==cfg and json.loads(LINEAGE.read_text())==lineage,'evaluation definitions changed')
    require(b['status']=='bound_context_free_replication_eval_before_payload' and b['config']==pin(CONFIG)
        and b['lineage']==pin(LINEAGE) and b['contract']==pin(CONTRACT)
        and json.loads(CONTRACT.read_text())==contract(cfg,lineage) and b['authorization']==pin(AUTH)
        and json.loads(AUTH.read_text())==authority() and b['training_binding']==pin(train.BINDING),'evaluation authority changed')
    require(b['research_payload_reads_before_binding']==b['research_payload_SHA_before_binding']==0,'premature binary access')
    require(b['training_metadata']==lineage['training_metadata'],'training provenance changed')
    for row in b['code_dependencies']:require(science.parent.old.is_code_or_definition_path(row['path']),'binary payload in code closure')
    require(validation_pins([row['path'] for row in b['validation']])==b['validation'],'evaluation validation whitelist differs')
    for row in b['code_dependencies']+b['validation']+b['training_metadata']:require(pin(row['path'])==row,'dependency changed: '+row['path'])
    closure={r['path']:r['sha256'] for r in b['code_dependencies']}
    require({r['path']:r['sha256'] for r in parent['code_dependencies']}.items()<=closure.items(),'training closure lost')
    for path in [ROOT/n for n in CODE+[TEST,DOC]]+[train.BINDING,CONFIG,LINEAGE,CONTRACT,AUTH]:require(closure.get(str(path))==pin(path)['sha256'],'unbound evaluation component')
    proof=next(r for r in b['validation'] if Path(r['path']).name=='verification.json');verify_human(json.loads(Path(proof['path']).read_text()))
    return cfg,lineage,b


def claim(cfg,binding):
    root=Path(cfg['output']);root.mkdir(parents=True,exist_ok=False);fsync_directory(root.parent)
    durable_json(root/'eval-started.json',dict(stage='context_free_eval',binding=binding,pid=os.getpid(),no_automatic_retry=True))
