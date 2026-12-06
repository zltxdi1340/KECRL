"""Central grants and a read-only knowledge-phase audit; never launch workers."""
from __future__ import annotations

import argparse
import builtins
from collections import Counter
from contextlib import contextmanager
from copy import deepcopy
import json
import io
import os
from pathlib import Path
import time
import xml.etree.ElementTree as ET

from experiments import crafter_knowledge_formal_manifests_v2 as m
from experiments import run_crafter_knowledge_formal_v2 as r
from experiments import audit_and_score_crafter_formal_v2 as a
from experiments.crafter_knowledge_variance_v7 import write_json,verify_sources
from src.knowledge.evidence_v2 import fingerprint

ROOT=m.ROOT
SYNTHETIC=ROOT/'results/crafter-knowledge-formal-v2-synthetic-20261203'
SOURCE_CLOSURE=SYNTHETIC/'source-closure.json'
SOURCE_CLOSURE_SHA='ec9364f3321cde84f2c09b8f3e2d15b8688fc39e682c95d426c5c6df346fdbdb'
LOG=ROOT/'logs/crafter-knowledge-formal-central-freeze-20261203-v2'
NATIVE=ROOT/'results/crafter-knowledge-formal-v2-native-20261203'
MANIFESTS=NATIVE/'manifests'
RUN_OUTPUT=NATIVE/'run'
PREPARATION=ROOT/'configs/crafter_knowledge_formal_manifest_preparation_permit_v2.json'
SCIENCE=ROOT/'configs/crafter_knowledge_formal_science_freeze_v2.json'
BINDING=ROOT/'configs/crafter_knowledge_formal_execution_binding_v2.json'
REGISTRY=ROOT/'configs/crafter_knowledge_formal_stage_registry_v2.json'
CODE='experiments/crafter_knowledge_formal_central_authorization_v2.py'
TEST='tests/test_crafter_knowledge_formal_central_authorization_v2.py'
DOC='docs/crafter-knowledge-formal-scientific-freeze-and-permits-2026-12-03.md'


def pin(path):
    p=Path(path).resolve();return dict(path=str(p),sha256=m.file_sha256(p))


def require(condition,message):
    if not condition:raise PermissionError(message)


def checked_sources():
    require(m.file_sha256(SOURCE_CLOSURE)==SOURCE_CLOSURE_SHA,'reviewed119 source closure changed')
    prepared=m.load(SOURCE_CLOSURE)
    require(len(prepared['sources'])==119 and prepared==m.closure(),'runtime or119 source declarations differ')
    return prepared


def preparation_request(prepared):
    return dict(kind='native_manifest_preparation_v2',role_scope=list(m.ROLES),
        root_plan_sha256=m.file_sha256(m.ROOT_PLAN),closure_sha256=fingerprint(prepared),
        native_scene_materialization=True,execution_allowed=False)


def native_binding(index,prepared):
    return dict(schema_version=m.VERSION,backend='native',status='central_signed_formal_binding',
        central_freeze_sha256=m.file_sha256(m.FREEZE),closure_sha256=fingerprint(prepared),
        manifest_commitments_sha256=fingerprint(index),analysis_sha256=m.file_sha256(m.ANALYSIS),
        formal_scientific_freeze=True,execution_binding_complete=True)


@contextmanager
def no_native_execution():
    """Preparation/audit may read public package assets, never create or step worlds."""
    from experiments import crafter_knowledge_formal_producer_v1 as producer
    from experiments.crafter_knowledge_controlled_probe_v2 import PublicPrimitiveExecutor
    targets=[(producer.NativeCrafterRoom,'__init__'),(r._NativeTaskRoom,'__init__'),
             (producer.FormalProducerV1,'collect'),(PublicPrimitiveExecutor,'execute')]
    saved=[(obj,name,getattr(obj,name)) for obj,name in targets]
    def denied(*args,**kwargs):raise PermissionError('central preparation/readonly audit forbids native construction, execution and probing')
    for obj,name,_ in saved:setattr(obj,name,denied)
    try:yield
    finally:
        for obj,name,value in reversed(saved):setattr(obj,name,value)


def prepare_native():
    require(os.path.ismount('/data') and os.access(ROOT/'results',os.W_OK),'persistent /data required')
    prepared=checked_sources()
    verify_validation()
    require(not PREPARATION.exists() and not NATIVE.exists(),'exclusive preparation permit and manifest namespace')
    permit=preparation_request(prepared)
    write_json(PREPARATION,permit);NATIVE.mkdir(exist_ok=False)
    with no_native_execution():
        index,sha=m.make_package(MANIFESTS,backend='native',prepared=prepared,
            permit=permit,expected_permit_sha256=fingerprint(permit))
    write_json(LOG/'manifest-preparation.json',dict(status='native_role_definitions_generated_not_executed',
        permit=pin(PREPARATION),source_closure=pin(SOURCE_CLOSURE),commitments=pin(MANIFESTS/'commitments.json'),
        roots=len(index['commitments']),roles_per_root=4,scenes=sum(v['scenes'] for x in index['commitments'].values() for v in x.values()),
        native_env_constructions=0,native_env_steps=0,parameter_updates=0,agent_role_payload_reads=0))
    return sha


def verify_validation():
    tree=ET.parse(LOG/'tests-final.xml').getroot();suites=list(tree) if tree.tag=='testsuites' else [tree]
    require(sum(int(s.get('tests',0)) for s in suites)>=15
        and all(int(s.get(k,0))==0 for s in suites for k in ['failures','errors','skipped']),'central stage-audit tests must pass')
    proof=m.load(LOG/'verification.json')
    require(proof['tested_sources']=={str(ROOT/n):m.file_sha256(ROOT/n) for n in [CODE,TEST,DOC]}
        and proof['native_env_constructions']==proof['native_env_steps']==proof['native_formal_payload_reads']==0,'central verification source or zero-native scope changed')
    audit=m.load(LOG/'synthetic-knowledge-only-audit-final.json')
    require(audit['status']=='passed_independent_knowledge_only_integrity_audit' and audit['backend']=='synthetic'
        and audit['pid']!=os.getpid() and audit['observed_roots']==30 and audit['final_role_payload_reads']==0
        and audit['efficacy_evaluated'] is False,'fresh synthetic knowledge-only audit required')


@contextmanager
def knowledge_reads_only(vault,output):
    saved=builtins.open,io.open,Path.open
    final_root=(Path(output).resolve()/'final')
    manifests_root=vault.directory.resolve()
    def check(path):
        if isinstance(path,(str,bytes,os.PathLike)):
            p=Path(os.fsdecode(path)).resolve()
            if p.is_relative_to(final_root) or (p.is_relative_to(manifests_root) and p.name=='final_downstream.json'):
                raise PermissionError('knowledge-only audit cannot read final payloads')
    def wrap(original):
        def opened(path,*args,**kwargs):
            check(path)
            return original(path,*args,**kwargs)
        return opened
    def pathlib_open(path,*args,**kwargs):
        check(path)
        return saved[2](path,*args,**kwargs)
    builtins.open,io.open=wrap(saved[0]),wrap(saved[1])
    Path.open=pathlib_open
    try:yield
    finally:builtins.open,io.open,Path.open=saved


def verify_native_manifests():
    """Trusted independent preflight; all four roles are definitions, not trials."""
    prepared=checked_sources();permit=m.load(PREPARATION)
    require(permit==preparation_request(prepared),'native preparation authority differs')
    index=m.load(MANIFESTS/'commitments.json');binding=native_binding(index,prepared)
    vault=m.RoleVault(MANIFESTS,binding=binding,expected_binding_sha256=fingerprint(binding),prepared=prepared)
    plan=m.central()[2];manifests={}
    for root in plan['roots']:
        seed=root['root_seed']
        for role in m.ROLES:
            p=MANIFESTS/f'{seed}/{role}.json';entry=index['commitments'][str(seed)][role]
            require(p.resolve()==p and not p.is_symlink() and m.file_sha256(p)==entry['sha256'],'native role file changed')
            value=m.load(p);checked=m.check_role_manifest(value,root,role,'native')
            require(all(entry[k]==v for k,v in checked.items()),'native role metadata differs')
            manifests[seed,role]=value
    with no_native_execution():
        geometry=m.check_geometry(manifests,plan,'native',m.development_exclusions(prepared['development_exclusions']))
    return dict(status='passed_independent_native_manifest_preflight',pid=os.getpid(),
        source_closure=pin(SOURCE_CLOSURE),preparation_permit=pin(PREPARATION),commitments=pin(MANIFESTS/'commitments.json'),
        geometric_preflight_sha256=fingerprint(geometry),role_files_verified=len(manifests),
        scenes_verified=sum(len(v['scenes']) for v in manifests.values()),root_count=30,shards=[8,8,7,7],
        native_env_constructions=0,native_env_steps=0,parameter_updates=0,agent_role_payload_reads=0,
        trusted_custodian_role_definition_reads=120,efficacy_evaluated=False)


def audit_knowledge(vault,output,seal,expected_seal_sha256,permits,expected_permit_shas):
    """Replay only the three knowledge roles; do not score performance or read final."""
    r.check_runtime();started=time.perf_counter();binding=vault.binding;backend=binding['backend']
    r._preseal(seal,expected_seal_sha256,binding,'knowledge')
    require(all(v['status']=='sealed' for v in seal['roots'].values()),'all30 complete knowledge roots required before final release')
    require(set(permits)==set(expected_permit_shas)==set(range(4)),'four exact shard permits required')
    for shard in range(4):vault.check_permit(permits[shard],expected_permit_shas[shard],'knowledge',shard)
    grounder=None
    if backend=='native':
        from src.environments.crafter_public_grounding_v2 import CrafterPublicGrounder
        grounder=CrafterPublicGrounder(assume_legal_player_cell=True)
    total=Counter();shards=Counter();roots=[]
    with no_native_execution(),knowledge_reads_only(vault,output):
        for seed in m.ROOT_SEEDS:
            require(time.perf_counter()-started<1800,'knowledge-only audit wall cap')
            shard=vault.roots[seed]['shard'];permit=permits[shard];expected=expected_permit_shas[shard]
            manifests={role:vault.open_role(seed,role,permit=permit,expected_permit_sha256=expected,
                purpose='knowledge',shard=shard) for role in m.ROLES[:3]}
            folder,receipt,index=r._own_receipt(output,'knowledge',seed,seal['roots'][str(seed)])
            require(receipt['backend']==backend and receipt['binding_sha256']==fingerprint(binding)
                and receipt['permit_sha256']==fingerprint(permit) and receipt['prerequisite_sha256'] is None
                and receipt['parameter_updates']==0 and receipt['status']=='sealed'
                and 0<=receipt['active_wall_seconds']<=1200,'knowledge receipt/runtime mismatch')
            a._verify_index(folder,index);books,frames,counts=a._journals(folder,receipt)
            require(counts['env_step']<=3796 and counts['reset']<=299 and counts['clone']<=2860 and counts['probe']<=143,'knowledge-only root budget exceeded')
            require(all(name.split('/')[0] in m.ROLES[:3] for name in books),'knowledge audit cannot contain final books')
            views,restored=a._knowledge(folder,manifests,books,frames,backend,grounder)
            roots.append(dict(root_seed=seed,shard=shard,receipt_sha256=m.file_sha256(folder/'receipt.json'),
                primary_sha256=m.file_sha256(folder/'primary.json'),planning_views_sha256=fingerprint(views),
                restored_core_sha256=restored['core_sha256'],actual_cost_counts=dict(counts)))
            total.update(counts);shards[shard]+=1
    require([shards[k] for k in range(4)]==[8,8,7,7] and total['env_step']<=113880
        and total['reset']<=8970 and total['probe']<=4290 and total['clone']<=85800,'global knowledge budget/shards differ')
    return dict(status='passed_independent_knowledge_only_integrity_audit',backend=backend,pid=os.getpid(),
        binding_sha256=fingerprint(binding),knowledge_seal_sha256=expected_seal_sha256,roots=roots,
        observed_roots=30,shard_counts=[shards[k] for k in range(4)],actual_cost_counts=dict(total),
        final_role_payload_reads=0,final_execution_permits_issued=0,efficacy_evaluated=False,
        native_env_constructions=0,native_env_steps=0,parameter_updates=0,audit_wall_seconds=time.perf_counter()-started)


def final_release_gate(report,expected_report_sha,seal,expected_seal_sha,binding):
    require(fingerprint(report)==expected_report_sha,'independent knowledge audit SHA required')
    r._preseal(seal,expected_seal_sha,binding,'knowledge')
    require(report['status']=='passed_independent_knowledge_only_integrity_audit'
        and report['backend']=='native' and report['binding_sha256']==fingerprint(binding)
        and report['knowledge_seal_sha256']==expected_seal_sha and report['observed_roots']==30
        and report['shard_counts']==[8,8,7,7] and report['final_role_payload_reads']==0
        and report['efficacy_evaluated'] is False and all(v['status']=='sealed' for v in seal['roots'].values()),
        'final permit requires complete native knowledge-only audit, never efficacy selection')
    require([v['root_seed'] for v in report['roots']]==list(m.ROOT_SEEDS)
        and all(v['receipt_sha256']==seal['roots'][str(v['root_seed'])]['receipt_sha256'] for v in report['roots']), 'audited roots differ from knowledge seal')
    return [m.ticket(binding,'final',shard,expected_seal_sha) for shard in range(4)]


def issue_knowledge_grants():
    verify_validation()
    prepared=checked_sources();index=m.load(MANIFESTS/'commitments.json')
    prep=verify_native_manifests();independent=m.load(LOG/'native-manifest-independent-audit.json')
    require(independent['status']==prep['status'] and independent['pid']!=os.getpid()
        and all(independent[k]==prep[k] for k in prep if k!='pid'),'fresh independent manifest preflight differs')
    require(not SCIENCE.exists() and not BINDING.exists() and not REGISTRY.exists() and not RUN_OUTPUT.exists(),'new exclusive grant, no formal execution yet')
    primary=m.load(m.ANALYSIS)
    require(primary['fixed_n']==30 and primary['alpha_two_sided']==.05 and primary['minimum_relevant_difference']==.2,'primary parameters changed')
    extra={str(ROOT/n):m.file_sha256(ROOT/n) for n in [CODE,TEST,DOC]}
    validation=[pin(LOG/n) for n in ['tests-final.log','tests-final.xml','native-manifest-independent-audit.json','synthetic-knowledge-only-audit-final.json']]
    science=dict(status='complete_formal_scientific_freeze',version=2,parent_central_freeze=pin(m.FREEZE),
        decision=pin(m.DECISION),root_plan=pin(m.ROOT_PLAN),analysis=pin(m.ANALYSIS),analysis_contract=primary,
        reviewed119_source_closure=pin(SOURCE_CLOSURE),source_dependencies=prepared['sources'],central_supplement_sources=extra,
        runtime=prepared['runtime'],manifest_preparation_permit=pin(PREPARATION),manifest_commitments=pin(MANIFESTS/'commitments.json'),
        independent_manifest_preflight=pin(LOG/'native-manifest-independent-audit.json'),validation=validation,
        scientific_definition_frozen=True,formal_scientific_freeze=True,execution_binding_complete=True,
        root_count=30,shards=[8,8,7,7],env_step_cap=137280,
        knowledge_env_step_cap=113880,final_env_step_cap=23400,root_active_wall_seconds_cap=1200,
        knowledge_audit_wall_seconds_cap=1800,final_score_audit_wall_seconds_cap=1800,
        metadata_only_generation_native_steps=0,formal_experiment_started=False,
        knowledge_phase_execution_roles=list(m.ROLES[:3]),final_permits_issued=False,score_permit_issued=False,
        final_release_requires='fresh native knowledge-only integrity audit and central review; no efficacy gate or endpoint inspection',
        no_automatic_worker_launch=True,no_optional_stopping=True,no_silent_root_replacement=True)
    write_json(SCIENCE,science);binding=native_binding(index,prepared);write_json(BINDING,binding)
    m.check_binding(binding,fingerprint(binding),prepared,index)
    permits=[]
    for shard in range(4):
        path=ROOT/f'configs/crafter_knowledge_formal_knowledge_permit_shard{shard}_v2.json'
        permit=m.ticket(binding,'knowledge',shard);write_json(path,permit);permits.append(pin(path))
    registry=dict(status='knowledge_execution_permits_issued_final_and_score_withheld',science_freeze=pin(SCIENCE),
        execution_binding=pin(BINDING),manifest_preparation=pin(PREPARATION),manifest_commitments=pin(MANIFESTS/'commitments.json'),
        source_closure=pin(SOURCE_CLOSURE),knowledge_permits=permits,final_permits=[],score_permit=None,
        run_output=str(RUN_OUTPUT),custodian_preparation_complete=True,formal_workers_started=False,
        requires_explicit_worker_start=True,formal_payload_roles_for_workers=list(m.ROLES[:3]),
        worker_environment=dict(CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1'),
        worker_root_counts=[8,8,7,7],worker_wall_seconds_cap=9600,knowledge_audit_wall_seconds_cap=1800)
    write_json(REGISTRY,registry);return registry


def main():
    p=argparse.ArgumentParser();p.add_argument('--stage',choices=['prepare','manifest-audit','issue','knowledge-audit'],required=True)
    p.add_argument('--synthetic-check',action='store_true');p.add_argument('--output',type=Path)
    args=p.parse_args()
    if args.stage=='prepare':print(json.dumps(dict(commitments_sha256=prepare_native())))
    elif args.stage=='manifest-audit':
        report=verify_native_manifests();write_json(LOG/'native-manifest-independent-audit.json',report)
        print(json.dumps({k:v for k,v in report.items() if k not in ['pid']}))
    elif args.stage=='issue':print(json.dumps(issue_knowledge_grants()))
    else:
        if args.synthetic_check:
            prepared=m.load(SOURCE_CLOSURE);binding=m.load(SYNTHETIC/'synthetic-binding.json');directory=SYNTHETIC/'synthetic-manifests';output=SYNTHETIC/'raw-synthetic'
        else:
            prepared=checked_sources();binding=m.load(BINDING);directory=MANIFESTS;output=RUN_OUTPUT
        vault=m.RoleVault(directory,binding=binding,expected_binding_sha256=fingerprint(binding),prepared=prepared)
        seal=m.load(output/'knowledge-seal.json');permits={s:m.ticket(binding,'knowledge',s) for s in range(4)}
        report=audit_knowledge(vault,output,seal,fingerprint(seal),permits,{s:fingerprint(v) for s,v in permits.items()})
        require(args.output is not None,'audit needs an exclusive report path')
        write_json(args.output,report);print(json.dumps({k:v for k,v in report.items() if k!='roots'}))


if __name__=='__main__':main()
