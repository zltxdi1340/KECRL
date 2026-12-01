"""Science-only constant-generator source ablation; no research execution IO."""
from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path

from experiments import libero_v3_source_abc_protocol as old
from src.skills.libero_pick_place_spt_context_free_v3 import ARMS as ARM_NAMES

ROOT, require, pin, write_new = old.ROOT, old.require, old.pin, old.write_new
ARMS, SEEDS, SOURCES = list(ARM_NAMES), list(old.SEEDS), list(old.SOURCES)
CONFIG = ROOT / 'configs/libero-v3-context-free-abc-science_v1.json'
FREEZE = ROOT / 'configs/libero-v3-context-free-abc-scientific-freeze_v1.json'
PARENT = ROOT / 'configs/libero-v3-source-abc-eval-recovery-binding_v1.json'
V2_CONFIG = ROOT / 'configs/libero-v3-source-abc-no-probe-query_v2.json'
LOG = ROOT / 'logs/libero-v3-context-free-abc-freeze-20261123-v1'
CODE = ['src/skills/libero_pick_place_spt_context_free_v3.py',
    'src/algorithms/libero_bc_fomaml_context_free_v3.py',
    'experiments/libero_v3_context_free_abc_protocol.py']
TEST = 'tests/test_libero_v3_context_free_abc.py'
DOC = 'docs/libero-v3-context-free-abc-plan-2026-11-23.md'
RATIONALE = ROOT / 'docs/libero-v3-task1-initialization-diagnostic-results-2026-11-23.md'


def parent_definitions():
    """Read a binding declaration, not its research preflight or payloads."""
    value = json.loads(PARENT.read_text())
    require(value['status'] == 'bound_recovery_before_payload_SHA_or_reads', 'declared parent binding differs')
    dependencies = value['code_dependencies']
    require(all(old.is_code_or_definition_path(r['path']) for r in dependencies), 'definition closure cannot include raw research artifacts')
    return dependencies


def budget():
    value = deepcopy(json.loads(V2_CONFIG.read_text())['budgets']);p = 1499144
    value.update(context_parameters=0,policy_trainable_parameters=p,generator_trainable_parameters=p,
        source_outer_optimizer_updates=600,source_outer_updates_B_prime=300,source_outer_updates_C_prime=300,
        source_data_gradient_calls=4800,disposable_source_sgd_updates=1200,generator_vjp_calls=0,
        generator_gradient_coordinates=0,identity_pullback_vectors=2400,source_task_gradient_coordinates=2400*p,
        source_gradient_coordinates=4800*p,source_inner_coordinate_writes=1200*p,
        generator_optimizer_coordinate_writes=600*p,target_adaptation_coordinate_writes=9000*p,
        target_query_forwards_max=0,training_forwards=13800,policy_forwards_training_and_query_max=13800,
        spatial_readout_calls_training_and_query_max=27600)
    return value


def make_science():
    cfg = deepcopy(json.loads(V2_CONFIG.read_text()))
    cfg.update(kind='libero_v3_context_free_source_internal_ABC',version=1,formal_result=False,
        status='scientific_frozen_execution_not_bound',execution_authorized=False,
        parent_definition_binding=pin(PARENT),parent_training_restriction=pin(V2_CONFIG),
        parent_verification_scope='code/config definitions only; research checkpoints/HDF5/results and their SHA not opened',
        rationale=pin(RATIONALE),
        arms=list(ARMS),arm_semantics={ARMS[0]:'fixed_v3_initialization_then500',
            ARMS[1]:'constant_generator_FOMAML_then500',ARMS[2]:'constant_generator_pooled_BC_then500'},
        policy_factory='src.skills.libero_pick_place_spt_context_free_v3.make_context_free_abc',
        source_learner='src.algorithms.libero_bc_fomaml_context_free_v3.ContextFreeFirstOrderLearnerV3',
        target_adapter='src.algorithms.libero_bc_fomaml_v3.adapt500',
        context=dict(generator='G_omega(z)=omega',generator_input_dimension=0,trainable_context_parameters=0,
            SPI_context_dimension=11,SPI_context_role='preserved_metadata_never_used_to_form_weights',
            access_control_task_id=True,task_id_one_hot=False),
        probe_query_role='sealed_for_entire_fold_training_and_evaluation',
        source_query_role='other4 source tasks only; BC/FOMAML feedback, never independent probe evaluation',
        budgets=budget(),source_cohort_reused_after_known_outcomes=True,
        comparison_interpretation='generator parameterization module ablation, not proof of context OOD or overfitting',
        scientific_freeze_does_not_authorize_execution=True,requires_new_context_free_execution_binding=True,
        output=str(ROOT/'results/libero-v3-context-free-abc-20261123-v1'),
        checkpoints=str(ROOT/'checkpoints/libero-v3-context-free-abc-20261123-v1'),
        current_payload_reads=0,current_training_updates=0,current_native_steps=0)
    cfg.pop('parent_science',None);cfg.pop('parent_training_binding',None);cfg.pop('revision_reason',None)
    cfg['source_optimizer'].update(B_objective='adapted_query_gradient_identity_pullback',
        C_objective='unadapted_equal_task_mean_of_support_query_BC',
        aggregation='four tasks equally weighted; support/query equally weighted in C-prime',
        generator_vjp=False,updates_per_seed_fold_learned_arm=50,total_B_prime=300,total_C_prime=300)
    cfg['sampling'].pop('all_target_fits_before_probe_query',None)
    cfg['sampling']['probe_query_reads'] = 0
    cfg['continuation']['comparisons'] = [ARMS[1]+'-'+ARMS[0],ARMS[1]+'-'+ARMS[2]]
    cfg['persistence'] = dict(checkpoints='source last50 and target last500 only; no checkpoint selection',
        receipts='durable update admission/completion counters; archive fsync then journal fsync then completed ledger',
        episode_admission_reserved_native_steps=305,historical_result_reuse=False,
        interrupted_run='fail closed; keep artifacts and require separately versioned recovery binding')
    return cfg


def freeze(validation):
    require(not CONFIG.exists() and not FREEZE.exists(), 'scientific definitions cannot be overwritten')
    require(bool(validation) and all(pin(x['path'])==x for x in validation),'current synthetic proof required')
    proof = next((x for x in validation if Path(x['path']).name=='verification.json'),None)
    require(proof is not None,'machine synthetic summary required')
    v=json.loads(Path(proof['path']).read_text())
    require(v['status']=='passed_context_free_isomorphism_and_synthetic_double_fold'
        and v['research_payload_reads']==v['research_payload_SHA']==v['real_optimizer_updates']==v['real_native_steps']==0,
        'zero-research validation required')
    require(all(pin(x['path'])==x for x in v['tested_code']),'code changed after tests')
    require(pin(v['human_flow']['path'])==v['human_flow'],'human flow receipt changed')
    human=json.loads(Path(v['human_flow']['path']).read_text())
    require((human['actual_source_outer_updates'],human['actual_data_gradient_calls'],
        human['actual_disposable_inner_updates'],human['actual_identity_pullbacks'],human['actual_target_updates'])
        ==(600,4800,1200,2400,9000) and human['generator_vjp_calls']==human['probe_query_loader_calls']==0
        and human['synthetic_boolean_episodes']==360 and human['gate_passed'] is False,'complete human two-fold training required')
    require(len(v['isomorphism'])==3,'three real blank seed proofs required')
    for seed,item in zip(SEEDS,v['isomorphism']):
        require(pin(item['path'])==item,'isomorphism receipt changed')
        proof=json.loads(Path(item['path']).read_text())
        require(proof['seed']==seed and proof['trainable_parameters']==1499144 and proof['context_parameters']==0
            and proof['schemas_identical'] and len(set(proof['initial_state_hashes']))==1
            and proof['independent_parameter_storage'] and proof['legacy_A_policy_bytes_identical'],
            'byte-paired constant-generator seed proof required')
    deps = {x['path']:x for x in parent_definitions()}
    for item in deps.values():require(pin(item['path'])==item,'parent definition changed')
    cfg=make_science();write_new(CONFIG,cfg)
    for path in [ROOT/n for n in CODE+[TEST,DOC]]+[CONFIG,PARENT,V2_CONFIG,RATIONALE]:
        item=pin(path);require(item['path'] not in deps or deps[item['path']]==item,'parent closure conflict');deps[item['path']]=item
    write_new(FREEZE,dict(status='scientific_frozen_execution_not_bound',science=pin(CONFIG),
        dependencies=[deps[k] for k in sorted(deps)],validation=validation,
        research_payload_reads=0,research_payload_SHA=0,real_training_updates=0,real_native_steps=0))
    return validate_freeze()


def validate_freeze():
    cfg=json.loads(CONFIG.read_text());b=json.loads(FREEZE.read_text())
    require(cfg==make_science() and b['science']==pin(CONFIG) and b['status']=='scientific_frozen_execution_not_bound','constant-generator frozen scope differs')
    require(b['research_payload_reads']==b['research_payload_SHA']==b['real_training_updates']==b['real_native_steps']==0,'scientific phase executed research')
    for item in b['dependencies']:
        require(old.is_code_or_definition_path(item['path']),'research artifact in scientific closure')
    for item in b['validation']:
        require(Path(item['path']).parent==LOG and Path(item['path']).suffix in ['.json','.log','.xml'],'this phase validation only')
    for item in b['dependencies']+b['validation']:require(pin(item['path'])==item,'frozen dependency changed: '+item['path'])
    closure={x['path']:x['sha256'] for x in b['dependencies']}
    require({x['path']:x['sha256'] for x in parent_definitions()}.items()<=closure.items(),'parent closure incomplete')
    for path in [ROOT/n for n in CODE+[TEST,DOC]]+[CONFIG,PARENT,V2_CONFIG,RATIONALE]:
        require(closure.get(str(path))==pin(path)['sha256'],'component not frozen')
    return cfg,b


class SourcePartitionGate:
    """Fold planning guard. No payload can be read under a scientific freeze."""
    def __init__(self,probe):
        require(type(probe) is int and probe in [0,1],'probe0/1 only')
        self.probe=probe;self.source_completed=set();self.target_completed=set();self.target_started=False
    def source_complete(self,seed,arm,updates):
        require(type(seed) is int and seed in SEEDS and arm in ARMS[1:] and type(updates) is int and updates==50
            and not self.target_started and (seed,arm) not in self.source_completed,'source50 completion identity')
        self.source_completed.add((seed,arm))
    def target_complete(self,seed,arm,updates):
        require(type(seed) is int and seed in SEEDS and arm in ARMS and type(updates) is int and updates==500
            and len(self.source_completed)==6 and (seed,arm) not in self.target_completed,'target500 completion identity')
        self.target_started=True;self.target_completed.add((seed,arm))
    def plan_admits(self,task,role,purpose,index=None):
        if type(task) is not int or task not in SOURCES:raise PermissionError('sealed/non-source task')
        ranges={'meta_support':range(30),'meta_query':range(30,50),'source_initial_0_19':range(20)}
        if role not in ranges or (index is not None and (type(index) is not int or index not in ranges[role])):
            raise PermissionError('role/index outside source scope')
        if task==self.probe and role=='meta_query':raise PermissionError('probe query sealed for entire fold')
        if purpose=='source_update' and task!=self.probe and role in ['meta_support','meta_query'] and not self.target_started:
            return True
        if purpose=='probe_adaptation' and task==self.probe and role=='meta_support' and len(self.source_completed)==6 and len(self.target_completed)<9:
            self.target_started=True;return True
        if purpose=='closed_loop' and task==self.probe and role=='source_initial_0_19' and len(self.target_completed)==9:return True
        raise PermissionError('source/target phase gate denied')
    def read(self,loader,*,task,role,purpose,index=None):
        self.plan_admits(task,role,purpose,index);require_execution_binding()


def require_execution_binding(*_args,**_kwargs):
    raise PermissionError('context-free science freeze is not a training/evaluation execution binding')


def episodes():
    return [dict(probe_task=t,seed=s,arm=a,initial_state_index=i,episode_id=f'{t}-{s}-{a}-{i:02d}')
        for t in [0,1] for s in SEEDS for a in ARMS for i in range(20)]


def decision(rows):
    planned=episodes()
    require(len(rows)==360 and all(all(row.get(k)==v and type(row.get(k)) is type(v) for k,v in job.items())
        and type(row.get('success')) is bool for row,job in zip(rows,planned)),'complete paired360 typed coverage required')
    to_old=dict(zip(ARMS,old.ARMS));to_new=dict(zip(old.ARMS,ARMS))
    mapped=[dict(**{k:v for k,v in row.items() if k not in ['arm','episode_id']},arm=to_old[row['arm']],
        episode_id=f"{row['probe_task']}-{row['seed']}-{to_old[row['arm']]}-{row['initial_state_index']:02d}") for row in rows]
    result=old.decision(mapped)
    result['stage']='context_free_source_internal_probe'
    result['totals']={to_new[k]:v for k,v in result['totals'].items()}
    result['comparisons']={to_new[k]:v for k,v in result['comparisons'].items()}
    return result
