"""Four-arm480 metadata admission; no checkpoint/bank contents before binding."""
from __future__ import annotations

from contextlib import contextmanager
from copy import deepcopy
import json
from pathlib import Path
import xml.etree.ElementTree as ET

from experiments import libero_v3_inner_horizon_execution as train
from experiments import libero_v3_source_abc_execution as base
from experiments import libero_v3_source_abc_eval_recovery as disk
from experiments.libero_formal_execution import Ledger
from experiments.libero_inner_horizon_metadata_v1 import project_targets

ROOT,require,pin=train.ROOT,train.require,train.pin
science=train.science
ARMS,SEEDS=list(train.ARMS),list(train.SEEDS)
A,B1,B5,C=ARMS
LOG=ROOT/'logs/libero-v3-inner-horizon-evaluation-preparation-20261202-v1'
CONFIG=ROOT/'configs/libero-v3-inner-horizon-evaluation_v1.json'
LINEAGE=ROOT/'configs/libero-v3-inner-horizon-eval-lineage_v1.json'
CONTRACT=ROOT/'configs/libero-v3-inner-horizon-eval-contract_v1.json'
AUTH=ROOT/'configs/libero-v3-inner-horizon-eval-authorization_v1.json'
BINDING=ROOT/'configs/libero-v3-inner-horizon-eval-binding_v1.json'
WHITELIST=ROOT/'configs/libero-v3-inner-horizon-eval-file-whitelist_v1.json'
TRAIN_EVIDENCE=ROOT/'docs/evidence/libero-v3-inner-horizon-training-results-2026-12-02.json'
CODE=['experiments/libero_v3_inner_horizon_evaluation.py',
      'experiments/libero_inner_horizon_metadata_v1.py',
      'experiments/run_libero_v3_inner_horizon_eval.py',
      'experiments/audit_libero_v3_inner_horizon_eval.py',
      'experiments/execute_libero_v3_inner_horizon_eval.py',
      'experiments/libero_process_watchdog_v2.py']
TEST='tests/test_libero_v3_inner_horizon_evaluation.py'
DOC='docs/libero-v3-inner-horizon-evaluation-contract-2026-12-02.md'
STATUS='complete_inner_horizon_480_pending_independent_audit'
AUDIT_STATUS='passed_independent_inner_horizon_480_audit'
COMPLETE_STATUS='complete_independently_audited_inner_horizon_480_v1'
VALIDATION_NAMES=frozenset(['tests.log','tests.xml','environment.log','verification.json','human-audit.json'])
tensor_hash,frozen_hash,json_hash=base.tensor_hash,base.frozen_hash,base.json_hash
durable_json,fsync_directory=disk.durable_json,disk.fsync_directory
append_journal,save_archive=disk.append_journal,disk.save_archive


def jobs():return science.protocol.episodes()


def decision(rows):
    fields=('probe_task','seed','arm','initial_state_index','episode_id','success')
    require(type(rows) is list and all(type(row) is dict and set(fields)<=set(row) for row in rows),
            'complete typed episode decision rows required')
    return science.protocol.decision([{key:row[key] for key in fields} for row in rows])


def metadata():
    """Only small audit/completion declarations, never weights, banks or losses."""
    original,parent=train.preflight()
    root=Path(original['output'])/'train'
    paths=[TRAIN_EVIDENCE,root/'process.json',root/'independent-audit.json',root/'completion.json']
    evidence,process,audit,completion=[json.loads(path.read_text()) for path in paths]
    require(evidence['status']==completion['status']==train.COMPLETE_STATUS
        and audit['status']==train.AUDIT_STATUS,'audited four-arm training required')
    require(evidence['binding']==process['binding']==audit['binding']==pin(train.BINDING)
        and evidence['completion']==pin(paths[3]) and evidence['independent_audit']==completion['audit']==pin(paths[2])
        and evidence['process']==audit['primary_process']==pin(paths[1])
        and evidence['training']==process['training_result']==completion['training']==audit['raw']
        and process['pid']!=audit['pid'],'training metadata provenance changed')
    require(audit['source_checkpoint_count']==18 and audit['target_checkpoint_count']==24
        and audit['identity_initializations_verified']==24 and audit['new_checkpoint_reads']==42
        and audit['actual_operations']['source_outer']==3600
        and audit['actual_operations']['source_data_gradients']==48000
        and audit['actual_operations']['target_updates']==12000
        and audit['probe_query_reads']==0,'full four-arm training scope required')
    pins=evidence['checkpoints']
    require(type(pins) is list and len(pins)==42 and len({p['path'] for p in pins})==42,'42 unique audited declarations')
    expected_paths=train.checkpoint_paths(original)
    require({str(p) for p in expected_paths}=={p['path'] for p in pins},'exact audited checkpoint paths')
    for item in pins:
        require(set(item)=={'path','sha256'} and type(item['sha256']) is str and len(item['sha256'])==64
            and set(item['sha256'])<=set('0123456789abcdef'),'declared checkpoint SHA256 required')
    lookup={item['path']:item for item in pins}
    # This authenticated JSON is training metadata, not a tensor payload. Only
    # identities/SHAs are decoded; losses, source telemetry and plans are skipped.
    targets=project_targets(root/'training.json',audit['raw'])
    require([(r['probe'],r['seed'],r['arm']) for r in targets]==
        [(p,s,a) for p in (0,1) for s in SEEDS for a in ARMS],'exact24 target metadata projections')
    for row in targets:
        require(type(row['probe']) is type(row['seed']) is type(row['updates']) is int
            and row['updates']==500 and row['checkpoint']==lookup[str(Path(original['checkpoints'])/
                f"target-{row['probe']}-{row['seed']}-{row['arm']}-last500.pt")],
            'target declaration differs from authenticated training metadata')
        for key in ['initial_hash','frozen','batch_hash']:
            require(type(row[key]) is str and len(row[key])==64 and set(row[key])<=set('0123456789abcdef'),
                    'target metadata SHA256 required')
    cfg=dict(kind='inner_horizon_source_development_480_evaluation',version=1,formal_result=False,
        science=pin(science.CONFIG),training_binding=pin(train.BINDING),
        arms=ARMS,seeds=SEEDS,probes=[0,1],policy=deepcopy(original['policy']),policy_parameters=1499144,
        context_parameters=0,versions=deepcopy(original['versions']),runtime=deepcopy(original['runtime']),
        closed_loop=deepcopy(original['closed_loop']),continuation=deepcopy(original['continuation']),
        native_steps_max=146400,initial_banks=base.declared_inputs(original)['initial_banks'],
        output=str(ROOT/'results/libero-v3-inner-horizon-eval-20261202-v1'),
        training_updates=0,HDF5_reads=0,probe_query_reads=0,private_object_coordinates=False,
        no_automatic_retry=True,validation_unlocked=False,heldout_unlocked=False,qualification_unlocked=False)
    cfg['runtime']['closed_loop_wall_seconds_max']=4800
    lineage=dict(training_metadata=[pin(path) for path in paths]+[audit['raw']],targets=targets,jobs=jobs(),
        source_checkpoint_endpoint='last200',target_checkpoint_endpoint='last500',
        historical_episode_reuse=False,training_audit_checks=audit['checks'],
        payload_pins='copied from completed training audit; not rehashed during preparation')
    return cfg,lineage,parent


def caps(cfg):
    require(cfg['native_steps_max']==480*(5+300)==146400,'four-arm480 step envelope')
    return dict(models=24,checkpoint_sha=24,checkpoint_load=24,weight_checks=48,frozen_checks=48,
        adapters=24,resets=480,episodes=480,archive_writes=480,stabilization_steps=2400,
        native_steps=146400,policy_forward=144000,policy_actions=144000,frozen_encoder=288000,
        spatial_readout=288000,observations=144480,initial_reads=2,numeric_rows=40,
        hdf5_reads=0,backwards=0,optimizer_updates=0,extra_render_calls=0,sealed_role_reads=0)


class BudgetLedger(base.BudgetLedger):
    def __init__(self,cfg):
        self.cfg=cfg;Ledger.__init__(self,caps(cfg),seconds=cfg['runtime']['closed_loop_wall_seconds_max'])


class PayloadGate(base.PayloadGate):
    def __init__(self,cfg,lineage,*,audit=False):
        super().__init__();self.allowed={}
        require(set(cfg['initial_banks'])=={'0','1'},'only two source initial banks')
        seen=set()
        for row in lineage['targets']:
            require(type(row.get('probe')) is type(row.get('seed')) is int and row['probe'] in (0,1)
                and row['seed'] in SEEDS and row.get('arm') in ARMS,'four-arm new24 target identity')
            identity=(row['probe'],row['seed'],row['arm'])
            require(identity not in seen,'duplicate target declaration');seen.add(identity)
            require(Path(row['checkpoint']['path']).name==f"target-{row['probe']}-{row['seed']}-{row['arm']}-last500.pt",
                    'matching final500 checkpoint name required')
            self.allowed[str(Path(row['checkpoint']['path']).resolve())]={'hash','load'}
        if not audit:
            for item in cfg['initial_banks'].values():self.allowed[str(Path(item['path']).resolve())]={'load'}
        for job in lineage['jobs']:
            require(all(type(job.get(k)) is int for k in ['probe_task','seed','initial_state_index'])
                and job['probe_task'] in (0,1) and job['seed'] in SEEDS and job.get('arm') in ARMS
                and 0<=job['initial_state_index']<20 and job.get('episode_id')==
                f"{job['probe_task']}-{job['seed']}-{job['arm']}-{job['initial_state_index']:02d}",
                'bound new source0..19 job required')
            self.allowed[str((Path(cfg['output'])/'eval'/(job['episode_id']+'.npz')).resolve())]=({'hash','load'} if audit else {'write','hash'})
    @contextmanager
    def operation(self,path,kind):
        require(kind in self.allowed.get(str(Path(path).resolve()),set()),'payload outside four-arm eval scope')
        with super().operation(path,kind):yield


def authority():
    return dict(authority='Current user: four-arm480 evaluation adaptation, synthetic envelope and binding only',
        preparation_only=True,real_launch_requires_next_explicit_command=True,training_binding=pin(train.BINDING),
        episodes=480,native_steps_max=146400,updates=0,HDF5_reads=0,initial_tasks=[0,1],initial_indices=list(range(20)),
        private_object_coordinates=False,validation=False,heldout=False,qualification=False,no_automatic_retry=True)


def contract(cfg,lineage):
    return dict(kind='inner_horizon_source480_eval_execution_v1',science=pin(science.CONFIG),
        caps=caps(cfg),targets=lineage['targets'],initial_banks=cfg['initial_banks'],
        wall_seconds_max=4800,reset='all4 arms exact RGB/public joint/gripper; stop on any difference',
        persistence='reserve305 before reset; fsync archive then journal then completed ledger',
        watchdog='experiments.libero_process_watchdog_v2.launch',numerical_tolerances=0,
        training_updates=0,HDF5_reads=0,private_object_coordinates=False,continuation=cfg['continuation'],
        horizon_comparison='K5-K1 descriptive only; never changes continuation gate',later_partitions_auto_unlock=False)


def validation_pins(paths):
    require(len(paths)==len(VALIDATION_NAMES) and {Path(p).name for p in paths}==VALIDATION_NAMES,
            'exact evaluation validation files required')
    require(all(Path(p).resolve().parent==LOG for p in paths),'current immutable preparation evidence only')
    return [pin(p) for p in paths]


def verify_human_evidence(proof):
    wanted={'human_primary':LOG/'human/output/eval/evaluation.json',
            'human_config':LOG/'human/config.json','human_lineage':LOG/'human/lineage.json',
            'human_process':LOG/'human/primary.json','human_audit':LOG/'human-audit.json'}
    # Reject arbitrary/real result pointers before even hashing them.
    for key,path in wanted.items():
        require(Path(proof[key]['path']).resolve()==path,'only current invented validation metadata')
    for key in wanted:require(pin(proof[key]['path'])==proof[key],'invented validation metadata changed')
    cfg=json.loads(wanted['human_config'].read_text())
    lineage=json.loads(wanted['human_lineage'].read_text())
    raw=json.loads(wanted['human_primary'].read_text())
    process=json.loads(wanted['human_process'].read_text())
    audit=json.loads(wanted['human_audit'].read_text())
    require(Path(cfg['output']).resolve()==LOG/'human/output'
        and cfg['native_steps_max']==146400 and len(raw['rows'])==480
        and lineage['jobs']==jobs() and raw['profile']=='invented_inner_horizon_eval_only',
        'exact current invented480 cohort required')
    require(all(Path(row['checkpoint']['path']).resolve().is_relative_to(LOG/'human')
        for row in lineage['targets']) and len(lineage['targets'])==24,'only invented24 checkpoint fixtures')
    require(audit['pid']!=audit['primary_pid']==process['pid'] and process['ledger']==raw['ledger']
        and raw['decision']==audit['decision']==decision(raw['rows']),'fresh audit/current primary provenance required')


def verify_validation(items):
    require(validation_pins([p['path'] for p in items])==items,'validation changed')
    tree=ET.parse(LOG/'tests.xml').getroot();suites=[tree] if tree.tag=='testsuite' else list(tree.iter('testsuite'))
    require(sum(int(x.get('tests',0)) for x in suites)>0 and all(sum(int(x.get(k,0)) for x in suites)==0
        for k in ['failures','errors','skipped']),'all scoped tests must pass')
    proof=json.loads((LOG/'verification.json').read_text())
    require(proof['status']=='passed_inner_horizon480_zero_research_preparation'
        and proof['tested_components']==[pin(ROOT/n) for n in CODE+[TEST,DOC]]
        and all(type(proof[k]) is int and proof[k]==0 for k in ['research_payload_reads','research_payload_SHA','real_updates','real_native_steps']),
        'tested immutable zero-research proof required')
    verify_human_evidence(proof)
    human=json.loads((LOG/'human-audit.json').read_text())
    require(human['status']==AUDIT_STATUS and human['episodes']==480 and human['checkpoint_reads']==24
        and human['actual_operations']['native_steps']==146400 and human['actual_operations']['optimizer_updates']==0
        and human['pid']!=human['primary_pid'] and human['decision']['passed'] is False
        and human['decision']['validation_authorized'] is False and human['decision']['heldout_authorized'] is False,
        'complete fake envelope, independent CPU audit and refusal required')


def prepare(validation):
    if BINDING.exists():preflight();return BINDING
    cfg,lineage,parent=metadata()
    require(not Path(cfg['output']).exists(),'new exclusive evaluation namespace')
    verify_validation(validation)
    for path,value in [(CONFIG,cfg),(LINEAGE,lineage),(AUTH,authority()),(CONTRACT,contract(cfg,lineage))]:durable_json(path,value)
    deps=science.dependency_pins(WHITELIST,phase='eval')
    closure={row['path']:row['sha256'] for row in deps}
    require({r['path']:r['sha256'] for r in parent['code_dependencies']}.items()<=closure.items(),'complete training closure required')
    for path in [ROOT/n for n in CODE+[TEST,DOC]]+[train.BINDING,CONFIG,LINEAGE,CONTRACT,AUTH]:
        require(closure.get(str(path))==pin(path)['sha256'],'eval component outside explicit whitelist')
    durable_json(BINDING,dict(status='bound_inner_horizon_480_eval_before_payload',config=pin(CONFIG),lineage=pin(LINEAGE),
        contract=pin(CONTRACT),authorization=pin(AUTH),training_binding=pin(train.BINDING),whitelist=pin(WHITELIST),
        code_dependencies=deps,validation=validation,training_metadata=lineage['training_metadata'],
        research_payload_reads_before_binding=0,research_payload_SHA_before_binding=0,real_execution_started=False))
    preflight();return BINDING


def preflight(binding=BINDING):
    require(Path(binding).resolve()==BINDING,'fixed four-arm480 evaluation binding')
    cfg,lineage,parent=metadata();value=json.loads(BINDING.read_text())
    require(json.loads(CONFIG.read_text())==cfg and json.loads(LINEAGE.read_text())==lineage,'evaluation definitions changed')
    require(value['status']=='bound_inner_horizon_480_eval_before_payload' and value['config']==pin(CONFIG)
        and value['lineage']==pin(LINEAGE) and value['contract']==pin(CONTRACT)
        and json.loads(CONTRACT.read_text())==contract(cfg,lineage) and value['authorization']==pin(AUTH)
        and json.loads(AUTH.read_text())==authority() and value['training_binding']==pin(train.BINDING),
        'evaluation binding/authority changed')
    require(value['research_payload_reads_before_binding']==value['research_payload_SHA_before_binding']==0,'premature binary access')
    require(value['training_metadata']==lineage['training_metadata'],'audited training provenance changed')
    for item in value['training_metadata']:require(pin(item['path'])==item,'training metadata changed')
    require(value['whitelist']==pin(WHITELIST) and value['code_dependencies']==science.dependency_pins(WHITELIST,phase='eval'),
            'explicit eval dependency closure changed')
    require({(x['path'],x['sha256']) for x in parent['code_dependencies']}<=
            {(x['path'],x['sha256']) for x in value['code_dependencies']},'training closure missing')
    verify_validation(value['validation'])
    return cfg,lineage,value


def claim(cfg,binding):
    root=Path(cfg['output']);root.mkdir(parents=True,exist_ok=False);fsync_directory(root.parent)
    durable_json(root/'eval-started.json',dict(stage='inner_horizon480_eval',binding=binding,pid=__import__('os').getpid(),no_automatic_retry=True))
