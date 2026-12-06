"""Central fixed-N decision and metadata freeze; never a formal payload permit."""
from __future__ import annotations

import ast
from copy import deepcopy
import hashlib
import json
import math
import os
from pathlib import Path
import xml.etree.ElementTree as ET

ROOT=Path(__file__).resolve().parents[1]
DRAFT=ROOT/'configs/crafter_knowledge_formal_protocol_v1.json'
DRAFT_SHA='d26dd9dd17de91a6c247a42fa61ab6001a52ddca8f73c273b338ec1e25b42a72'
DECISION=ROOT/'configs/crafter_knowledge_formal_decision_v2.json'
ROOT_PLAN=ROOT/'configs/crafter_knowledge_formal_root_plan_v2.json'
WHITELIST=ROOT/'configs/crafter_knowledge_formal_decision_whitelist_v2.json'
FREEZE=ROOT/'configs/crafter_knowledge_formal_decision_freeze_v2.json'
LOG=ROOT/'logs/crafter-knowledge-formal-central-review-20261203-v2'
DOC='docs/crafter-knowledge-formal-central-decision-2026-12-03.md'
TEST='tests/test_crafter_knowledge_formal_review_v2.py'
CODE='experiments/crafter_knowledge_formal_review_v2.py'
N=30
ROOT_SEEDS=tuple(range(2026120301,2026120331))
ROLES=('initialization','acquisition','confirmation','final_downstream')


def require(value,message):
    if not value:raise ValueError(message)


def pin(path):
    path=Path(path).resolve();return dict(path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def write_new(path,value):
    with Path(path).open('x') as handle:
        json.dump(value,handle,indent=2,ensure_ascii=False,allow_nan=False);handle.write('\n');handle.flush();os.fsync(handle.fileno())
    fd=os.open(str(Path(path).parent),os.O_RDONLY)
    try:os.fsync(fd)
    finally:os.close(fd)


def cost(n):
    require(type(n) is int and n>0,'positive root count, never scene count')
    largest=(n+3)//4
    return dict(roots=n,groups_per_root=4,probe_pairs_per_root=143,explicit_resets_per_root=359,
        common_K0_steps_per_root=780,nonverification_scheduled_steps_per_arm=429,
        verified_scheduled_steps_per_root=2509,per_arm_common_hard_cap=2509,
        env_steps_per_root=4576,root_wall_seconds_cap=1200,
        env_steps_total=n*4576,explicit_resets_total=n*359,probe_pairs_total=n*143,clone_cap_total=n*2860,
        common_K0_steps_total=n*780,acquisition_tasks_total=n*4*39,final_downstream_episodes_total=n*4*15,
        serial_expected_hours=n*762.8165177781193/3600,serial_wall_cap_hours=n*1200/3600,
        four_shard_root_counts=[len(range(k,n,4)) for k in range(4)],
        largest_shard_expected_hours=largest*762.8165177781193/3600,
        largest_shard_wall_cap_hours=largest*1200/3600,
        audit_and_score_wall_time='separate bound still required; not included in projected worker time')


def sensitivity(n):
    """Conditional normal paired-difference model, not guaranteed formal power."""
    from scipy.optimize import brentq
    from scipy.stats import nct,t
    require(type(n) is int and n>=2,'at least two independent roots')
    critical=float(t.ppf(.975,n-1))
    def power(d):
        noncentrality=d*math.sqrt(n)
        return float(nct.sf(critical,n-1,noncentrality)+nct.cdf(-critical,n-1,noncentrality))
    mde=float(brentq(lambda d:power(d)-.8,.001,3))
    return dict(roots=n,alpha=.05,target_power=.8,delta=.2,assumed_root_difference_sd=1.,
        power_delta20_at_sd1=power(.2),standardized_difference_for80=mde,
        delta_for80_at_sd1=mde,sd_for80_at_delta20=.2/mde,
        sample_sd1_t_interval_half_width=critical/math.sqrt(n),
        assumption='independent normally distributed root differences; sensitivity only, not formal guarantee')


def root_plan():
    rows=[]
    for index,seed in enumerate(ROOT_SEEDS):
        roles={}
        for role in ROLES:
            namespace=f'crafter-knowledge-formal-v2:{seed}:{role}'
            roles[role]=dict(namespace=namespace,seed=int(hashlib.sha256(namespace.encode()).hexdigest()[:8],16)%(2**31-1),
                scenes_materialized=False,payload_access=False,realized_fingerprint=None)
        rows.append(dict(root_seed=seed,shard=index%4,roles=roles))
    return dict(version=2,kind='prospective_seed_namespaces_not_scene_or_execution_manifests',
        independent_unit='one independent four-arm agent root stream',roots=rows,
        geometry_disjointness_status='must verify realized fingerprints in future formal manifests; namespace uniqueness is insufficient',
        parent_draft=pin(DRAFT),formal_payload_access=False)


def validate_plan(plan):
    require(plan==root_plan(),'prospective roots/shards/role namespaces changed')
    require(len(plan['roots'])==N and len({r['root_seed'] for r in plan['roots']})==N,'exact30 distinct roots')
    all_roles=[v for r in plan['roots'] for v in r['roles'].values()]
    require(len({v['seed'] for v in all_roles})==N*4 and len({v['namespace'] for v in all_roles})==N*4,'cross-role namespace/seed collision')
    require([sum(r['shard']==k for r in plan['roots']) for k in range(4)]==[8,8,7,7],'fixed four-shard allocation')
    require(all(v['payload_access'] is False and v['scenes_materialized'] is False for v in all_roles),'no formal scene materialization')


def draft_and_audit():
    require(pin(DRAFT)['sha256']==DRAFT_SHA,'original draft SHA differs; never overwrite')
    draft=json.loads(DRAFT.read_text());audit_path=ROOT/draft['evidence']['development_v1_audit']
    require(pin(audit_path)['sha256']==draft['evidence']['development_v1_audit_sha256'],'development audit changed')
    audit=json.loads(audit_path.read_text())
    require(audit['passed'] is True and audit['formal_evidence_count']==0 and audit['files']==2028
        and audit['frame_groundings']==1913 and audit['role']=='development','development-only readiness evidence')
    return draft,pin(audit_path)


def decision():
    draft,audit=draft_and_audit()
    return dict(version=2,status='central_scientific_parameters_locked_formal_execution_denied',
        original_draft=pin(DRAFT),development_audit=audit,root_count=N,root_plan=str(ROOT_PLAN),
        decision_basis='fixed resource ceiling; not an effect-size-based replacement for the original197 power calculation',
        primary_endpoint=deepcopy(draft['primary_endpoint_candidate']),
        primary_minimum_relevant_difference=.2,primary_alpha=.05,
        primary_unit='root; three knowledge slots and15 final tasks are within-root measurements',
        scoring_fairness='score content of actual planning views by the same independent mechanism rule; correct empirical entries count without requiring a verified confirmed label',
        power_claim_at_delta20_sd1_80_percent=False,
        diagnostic_effect_scope=dict(development_roots=5,paired_scenes=15,diagnostic_input_views=3,
            correct_minus_wrong_success_percentage_points=200/3,formal_primary_effect_estimated=False),
        budget=cost(N),planning_sensitivity=[sensitivity(n) for n in (24,30,197)],
        groups=deepcopy(draft['groups']),knowledge_contract=deepcopy(draft['knowledge_contract']),
        fixed_components=deepcopy(draft['fixed_components']),scope=deepcopy(draft['scope']),
        roles=list(ROLES),role_execution_access={role:False for role in ROLES},
        scientific_decision_frozen=True,formal_scientific_freeze=False,execution_binding_complete=False,
        execution_allowed=False,formal_run_allowed=False,parameter_updates=0,model_or_api_budget=0,
        no_optional_stopping=True,no_significance_based_root_replacement=True,no_posthoc_N24_vs30_selection=True,
        missing_rule='unresolved and budget-exhausted candidates retain the3-slot denominator; technical faults stop and retain costs, not replace roots silently',
        freeze_acceptance_requirements=[
            'versioned native four-arm runner and independent mechanism/final scoring with all four roles implemented',
            'explicit source dependency closure, runtime versions/assets and tests; preserve this decision and all historical SHA values',
            'role scene manifests include seeds, worlds and realized layout/initial fingerprints; cross-role and development disjointness independently checked',
            'K0 receipt shared byte-identically across the three knowledge arms; injected wrong prior retains distinct provenance',
            'primary test formula and confidence interval, zero-variance/degenerate and incomplete-root rules fixed before payload access',
            'confirmatory secondary family and multiplicity handling fixed; no selecting a successful test after inspecting formal results',
            'global/arm/role counters and shared K0 charge once; no transfer of unused budget to outcome-guided extra probes',
            'all acquisition and confirmation streams finish, knowledge snapshots and primary endpoints sealed, then separate final_downstream and scorer permits',
            'synthetic full30-root four-arm flow, root and global maximum envelopes, fresh CPU audit and failure refusal',
            'global immutable role manifest commitments and per-role permits precede access; no worker sees another root or a sealed future role',
            'single explicit formal launch instruction after complete science and execution binding; no formal launch from this review freeze'],
        current_code_limit='formal_scenes_v1 downstream generator accepts development only; current native runner is development-only',
        native_formal_env_steps_this_review=0,formal_payload_reads_this_review=0)


def deny_formal_execution(*args,**kwargs):
    raise PermissionError('central decision freeze is not a formal four-role execution binding or payload permit')


def explicit_paths():
    seeds=[CODE,TEST,DOC,'AGENTS.md','PROJECT_BIBLE.md','pyproject.toml','scripts/storage_env.sh','scripts/with_storage.sh',
        'configs/crafter_knowledge_formal_protocol_v1.json','configs/crafter_knowledge_formal_development_v1.json',
        'docs/crafter-knowledge-formal-readiness-v1-2026-12-02.md',
        'experiments/crafter_knowledge_formal_scenes_v1.py','experiments/crafter_knowledge_formal_producer_v1.py',
        'experiments/crafter_knowledge_composition_v1.py','experiments/run_crafter_knowledge_formal_development_v1.py',
        'experiments/audit_crafter_knowledge_formal_development_v1.py','tests/test_crafter_knowledge_formal_v1.py',
        str(DECISION.relative_to(ROOT)),str(ROOT_PLAN.relative_to(ROOT))]
    paths=set();pending=[ROOT/n for n in seeds]
    def add_module(name):
        parts=name.split('.')
        if parts[0] not in {'src','experiments'}:return
        for i in range(1,len(parts)+1):
            p=ROOT.joinpath(*parts[:i],'__init__.py')
            if p.is_file():pending.append(p)
        for p in [ROOT.joinpath(*parts).with_suffix('.py'),ROOT.joinpath(*parts,'__init__.py')]:
            if p.is_file():pending.append(p)
    while pending:
        path=pending.pop().resolve()
        require(path.is_relative_to(ROOT) and not any(p in {'results','checkpoints','datasets','cache','tmp','third_party','archive','evidence'} for p in path.relative_to(ROOT).parts),'only code/definition dependencies')
        require(path.is_file(),'missing dependency: '+str(path))
        if path in paths:continue
        paths.add(path)
        if path.suffix!='.py':continue
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node,ast.Import):
                for alias in node.names:add_module(alias.name)
            elif isinstance(node,ast.ImportFrom):
                prefix='.'.join(path.relative_to(ROOT).parts[:-node.level]) if node.level else ''
                module='.'.join(x for x in [prefix,node.module or ''] if x)
                add_module(module)
                for alias in node.names:
                    if alias.name!='*':add_module(module+'.'+alias.name)
    return sorted(paths)


def freeze(validation):
    require(not FREEZE.exists() and os.path.ismount('/data'),'new persistent decision freeze only')
    validate_verification(validation)
    validate_plan(root_plan());write_new(DECISION,decision());write_new(ROOT_PLAN,root_plan())
    paths=explicit_paths()
    write_new(WHITELIST,dict(version=2,scope='central decision and current Crafter design source closure; not formal execution',files=[str(p.relative_to(ROOT)) for p in paths]))
    write_new(FREEZE,dict(status='central_decision_frozen_complete_formal_binding_pending',decision=pin(DECISION),root_plan=pin(ROOT_PLAN),
        whitelist=pin(WHITELIST),dependencies=[pin(p) for p in paths],validation=validation,
        formal_scientific_freeze=False,formal_execution_allowed=False,role_payload_access={role:False for role in ROLES}))
    return FREEZE


def validate_verification(items):
    names=['tests.log','tests.xml','verification.json','power-cost-sensitivity.json']
    require(type(items) is list and len(items)==len(names)
        and {Path(p['path']).resolve() for p in items}=={LOG/n for n in names},'fixed review verification metadata only')
    for item in items:require(pin(item['path'])==item,'review verification changed')
    tree=ET.parse(LOG/'tests.xml').getroot();suites=list(tree) if tree.tag=='testsuites' else [tree]
    require(sum(int(s.get('tests',0)) for s in suites)>=20
        and all(int(s.get(k,0))==0 for s in suites for k in ['errors','failures','skipped']),'review synthetic tests required')
    proof=json.loads((LOG/'verification.json').read_text())
    require(proof['tested_components']==[pin(ROOT/n) for n in [CODE,TEST,DOC]]
        and all(type(proof[k]) is int and proof[k]==0 for k in ['formal_payload_reads','native_env_constructions','native_env_steps','parameter_updates']), 'zero-formal verification required')
    require(json.loads((LOG/'power-cost-sensitivity.json').read_text())==
        [dict(cost=cost(n),sensitivity=sensitivity(n)) for n in (24,30,197)],'planning sensitivity changed')


def validate_freeze():
    value=json.loads(FREEZE.read_text())
    require(value['status']=='central_decision_frozen_complete_formal_binding_pending' and value['decision']==pin(DECISION)
        and value['root_plan']==pin(ROOT_PLAN) and value['whitelist']==pin(WHITELIST),'review freeze metadata changed')
    require(json.loads(DECISION.read_text())==decision(),'central scientific parameters changed')
    validate_plan(json.loads(ROOT_PLAN.read_text()))
    require(value['dependencies']==[pin(p) for p in explicit_paths()],'explicit current Crafter closure changed')
    validate_verification(value['validation'])
    require(value['formal_scientific_freeze'] is value['formal_execution_allowed'] is False
        and value['role_payload_access']=={role:False for role in ROLES},'review cannot unseal a role')
    return value
