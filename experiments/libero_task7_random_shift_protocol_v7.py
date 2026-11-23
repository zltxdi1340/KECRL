"""Scientific-only v7: paired online3A with label-preserving pixel shifts.

Only invented-input benchmarking is authorized here. Real source/weights,
training and evaluation require new stage implementation and bindings.
"""
from __future__ import annotations
from copy import deepcopy
from fractions import Fraction
import json
import math
from pathlib import Path
from experiments import libero_action_component_audit_execution as latest
from experiments import libero_task7_spatial_readout_protocol_v3 as parent
from experiments import libero_task7_window_focus_protocol_v6 as counts_parent

ROOT,require,pin,write_new=latest.ROOT,latest.require,latest.pin,latest.write_new
ARMS=['identity_online_3a','window_shift4_online_3a'];SEEDS=parent.SEEDS
CONFIG=ROOT/'configs/libero-task7-random-shift_v7.json'
FREEZE=ROOT/'configs/libero-task7-random-shift-freeze-binding_v7.json'
BENCH_CONFIG=ROOT/'configs/libero-task7-random-shift-benchmark_v7.json'
BENCH_BINDING=ROOT/'configs/libero-task7-random-shift-benchmark-binding_v7.json'
BENCH_RESULT=ROOT/'docs/evidence/libero-task7-random-shift-benchmark-2026-11-19.json'
CODE=['src/algorithms/libero_random_shift_v7.py','experiments/libero_task7_random_shift_protocol_v7.py','experiments/benchmark_libero_random_shift_v7.py']
PARENT_KEYS=['latest_science','latest_binding','latest_completion','latest_evidence','base_science','base_handoff_binding',
    'base_training','base_training_audit','window_metadata','benchmark_config','benchmark_binding','benchmark_result']


def benchmark_spec():
    return dict(kind='invented_only_cpu_gpu0_encoding_calibration',version=7,seed=7192026,batch_windows=8,sequence_length=10,
        cameras=2,image_shape=[3,128,128],rows_per_encoder_call=80,batches_per_device=20,warmup_included=2,timed_batches=18,
        timed_control=9,timed_candidate=9,devices=['cpu','cuda:0'],gpu_physical_index=0,
        human_weight_initialization='torchvision_resnet18_weights_None_seed7192026',public_weight_loads=0,
        optimizer_updates=0,backwards=0,policy_forwards=0,research_payload_reads=0,research_payload_hashes=0,
        encoder_forwards_per_device=20,encoder_rows_per_device=1600,extra_warmup_forwards=0,
        repeat_check='first_two_equal_nonzero_shift_inputs_bitwise_features',tf32=False,AMP=False,dtype='float32',
        cudnn_deterministic=True,cudnn_benchmark=False,deterministic_algorithms=True,cpu_threads=1,interop_threads=1,
        environment=dict(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',PYTHONHASHSEED='0',CUBLAS_WORKSPACE_CONFIG=':4096:8'),
        stage_wall_seconds_max=180,resident_bytes_max=4*1024**3,gpu_allocated_bytes_max=4*1024**3,
        gpu_idle_memory_mib_max=256,gpu_idle_utilization_max=5,output=str(ROOT/'results/libero-task7-random-shift-benchmark-20261119-v7'))


def validate_benchmark(binding=BENCH_BINDING):
    c=json.loads(BENCH_CONFIG.read_text());b=json.loads(Path(binding).read_text())
    require(c==benchmark_spec() and b['status']=='invented_benchmark_bound_before_forward' and b['config']==pin(BENCH_CONFIG),
        'invented-only benchmark scope differs')
    for item in b['dependencies']+b['validation']:
        require(Path(item['path']).suffix.lower() not in ['.pt','.pth','.npz','.npy','.hdf5','.h5','.pruned_init','.safetensors'],
            'research payload forbidden in benchmark closure')
        require(pin(item['path'])==item,'benchmark dependency changed: '+item['path'])
    closure={v['path']:v['sha256'] for v in b['dependencies']}
    for name in CODE:require(closure.get(str(ROOT/name))==pin(ROOT/name)['sha256'],'unbound v7 benchmark/helper')
    return c,b


def runtime_plan(benchmark):
    require(benchmark['status']=='complete_invented_cpu_gpu_benchmark','complete paired benchmark required')
    results=benchmark['devices'];require(set(results)=={'cpu','cuda:0'},'both device measurements required')
    for name,row in results.items():
        require(row['encoder_forwards']==20 and row['image_rows']==1600 and row['repeat_bitwise'] is True
            and row['state_unchanged'] is True and row['optimizer_updates']==row['research_payload_reads']==0,
            'benchmark envelope/determinism differs')
        require(row['tf32'] is False and row['cudnn_benchmark'] is False and row['cudnn_deterministic'] is True
            and row['deterministic_algorithms'] is True and row['AMP'] is False and row['dtype']=='float32'
            and row['cpu_threads']==row['interop_threads']==1,'benchmark numerical mode differs')
        for arm in ARMS:
            s=row['timed'][arm]
            require(s['batches']==9 and all(type(s[k]) in (int,float) and math.isfinite(s[k]) and s[k]>0
                for k in ['encoder_mean_seconds','total_mean_seconds','total_p95_seconds']), 'finite timed batches required')
    cost=lambda name:max(results[name]['timed'][a]['total_p95_seconds'] for a in ARMS)
    selected='cuda:0' if cost('cuda:0')<cost('cpu') else 'cpu'
    enc=sum(results[selected]['timed'][a]['encoder_mean_seconds'] for a in ARMS)*3000
    total=sum(results[selected]['timed'][a]['total_mean_seconds'] for a in ARMS)*3000
    p95=cost(selected)*6000
    seconds=max(600,math.ceil((5*p95+180)/60)*60)
    return dict(training_device=selected,physical_GPU=0 if selected!='cpu' else None,
        GPU_UUID=results['cuda:0']['hardware']['uuid'] if selected!='cpu' else None,
        selection='lower_worst_arm_p95_total_after_both_bitwise_checks_no_policy_metrics',
        encoder_seconds_extrapolated=enc,encoder_transform_transfer_seconds_extrapolated=total,
        conservative_p95_path_seconds=p95,training_wall_seconds_max=seconds,
        wall_formula='max(600,ceil((5*6000*max_arm_p95_total+180)/60)*60)',
        limitation='blank_backbone_encoding_calibration_not_full_training_or_accuracy_benchmark',
        source_loading_head_backward_optimizer_checkpoint_overhead_in_headroom_only=True,
        gpu_allocated_bytes_max=8*1024**3,resident_bytes_max=4*1024**3,automatic_fallback_or_batch_change=False)


def train_caps():
    f=3000;rows=f*80;heat=2*rows*256
    return dict(train_forward=f,backward=f,optimizer=f,checkpoint=6,model_create=6,source_sha=1,public_weight_sha=1,public_weight_load=1,
        dataset_items=432,hdf5_opens=2,hdf5_slices=2160,frozen_encoder=6000,frozen_encoder_image_rows=480000,
        spatial_readout=6000,spatial_image_rows=480000,spatial_heatmaps=heat,spatial_probability_values=16*heat,
        spatial_coordinate_values=2*heat,spatial_entropy_values=heat,entropy_training_summaries=3000,action_output_values=rows*7,
        zero_xyz_coordinate_writes=rows*3,identity_pair_transforms=1500,identity_image_rows=240000,
        shifted_pair_transforms=1500,shifted_image_rows=240000,augmentation_rng_calls=1500,augmentation_integer_draws=48000,
        minibatch_rng_calls=3000,minibatch_window_draws=24000,offset_trace_hash_updates=1500,
        parity_forward=0,feature_cache_builds=0,feature_cache_reads=0,initial_row_loads=0,numeric_rows=0,native_steps=0,
        eef_payload_reads=0,private_object_state_reads=0,extra_render_calls=0)


def problems(c,stage):
    require(stage in ['handoff','full'],'unknown v7 stage')
    if stage=='handoff':return [dict(problem_id=s['source_id']+'-'+a,seed=s['seed'],controller=a,
        initial_state_index=s['initial_state_index'],anchor_step=s['anchor_step'],source=s) for s in c['handoff_sources'] for a in ARMS]
    return [dict(problem_id=f'{s}-{a}-{i:02d}',seed=s,controller=a,initial_state_index=i,anchor_step=0,source=None) for s in SEEDS for a in ARMS for i in range(20)]


def evaluation_caps(base,stage):
    b=counts_parent.spatial_caps(parent.evaluation_caps(base,stage));b['entropy_evaluation_summaries']=b['warm_forward']+b['policy_forward']
    b.update(training_augmentation_calls=0,augmentation_rng_calls=0);return b


def make_policy(policy,*,arm,seed,public_state=None):
    require(arm in ARMS and seed in SEEDS,'fixed v7 paired identity required')
    from src.algorithms.libero_spatial_readout_policy_v3 import make_visual_readout_policy_v3
    return make_visual_readout_policy_v3(policy,arm='spatial_coordinates_zero_xyz',seed=seed,public_state=public_state)


def make_science(parents):
    require(set(parents)==set(PARENT_KEYS),'v7 parent coverage differs')
    require(all(Path(v['path']).suffix=='.json' for v in parents.values()),'only JSON metadata parents admitted')
    base=json.loads(Path(parents['base_science']['path']).read_text());parent.validate_scope(base)
    benchmark=json.loads(Path(parents['benchmark_result']['path']).read_text());plan=runtime_plan(benchmark);c=deepcopy(base)
    environment=deepcopy(base['training_runtime_environment']);environment['CUDA_VISIBLE_DEVICES']='0' if plan['training_device']!='cpu' else ''
    c.update(kind='libero_task7_label_preserving_window_camera_shift_v7',version=7,controllers=ARMS,windows={a:1 for a in ARMS},
        expected_trainable_parameters={a:1499144 for a in ARMS},expected_total_parameters=12675656,
        expected_readout_parameters={a:1033728 for a in ARMS},readout_architecture=deepcopy(base['candidate']),
        candidate=dict(pad=4,padding='replicate',crop='integer_no_interpolation_128x128',per_window_offsets=[2,8,2],
            offset_order='view_window_crop_dy_dx',offset_range_inclusive=[-4,4],views_independent=True,frames_share_one_offset=True,
            preprocessing='uint8_to_float32_div255_then_optional_pad_integer_crop_then_original_ImageNet_normalization',
            labels_unchanged=True,proprioception_unchanged=True,evaluation_augmentation=False,
            augmentation_rng='dedicated_CPU_torch_Generator',augmentation_seed_offset=9700001,
            control_rng_consumption=0,train_stage_only=True,physical_motion_or_expert_labels_synthesized=False),
        control=dict(pad=0,online_backbone=True,original_images=True),online_backbone_both_arms=True,
        network_factory='unchanged_v3_spatial_coordinates_zero_xyz_both_arms',whole_state_initialization_equal=True,
        shared_initialization='all_parameters_and_buffers_equal_per_seed',minibatches_shared=True,
        minibatch_rng_seed='seed+7*10000+777_CPU_generator',training_device=plan['training_device'],training_runtime_environment=environment,
        training_wall_seconds_max=plan['training_wall_seconds_max'],runtime_selection=plan,
        numeric=dict(dtype='float32',AMP=False,tf32=False,deterministic_algorithms=True,cudnn_deterministic=True,cudnn_benchmark=False,
            cpu_threads=1,interop_threads=1,initialization='CPU_then_same_selected_training_device',
            eval_device='parent_GPU1_renderer_and_policy_both_arms',cross_device_historical_bitwise_reproduction_claimed=False),
        entropy={**base['entropy'],'control_value':'measured_spatial_entropy_both_arms','training_source':'current_online_forward_before_optimizer'},
        hypothesis='label_preserving_image_shift_robustness_under_same500_updates',OOD_or_missing_recovery_labels_proven=False,
        continuation=dict(net_gain=4,per_seed_nonregressing=True,current_run_control_only=True,
            illustration_only=dict(control=11,candidate_required=15),full_conditionally_authorized=True,
            full_requires_new_stage_binding_and_audited_handoff_pass=True,full_episode_cap=120,full_native_step_cap=36600),
        scientific_freeze_authorizes_execution=False,stage_binding_required=True,train_caps=train_caps(),
        parents=deepcopy(parents),output=str(ROOT/'results/libero-task7-random-shift-20261119-v7'),
        checkpoint_directory=str(ROOT/'checkpoints/libero-task7-random-shift-20261119-v7'))
    c['handoff_caps']=evaluation_caps(base,'handoff');c['full_caps']=evaluation_caps(base,'full')
    return c


def validate_scope(c):
    require(json.dumps(c,sort_keys=True)==json.dumps(make_science(c['parents']),sort_keys=True),'v7 frozen scope differs')


def validate_freeze(config=CONFIG,binding=FREEZE):
    c=json.loads(Path(config).read_text());validate_scope(c);b=json.loads(Path(binding).read_text())
    require(b['status']=='scientific_frozen_execution_not_bound' and b['science']==pin(config),'v7 scientific-only binding required')
    for item in b['dependencies']+b['validation']+list(c['parents'].values()):
        require(Path(item['path']).suffix.lower() not in ['.pt','.pth','.npz','.npy','.hdf5','.h5','.pruned_init','.safetensors'], 'no research payload in scientific closure')
        require(pin(item['path'])==item,'v7 frozen dependency changed: '+item['path'])
    old,ancestor=latest.preflight(c['parents']['latest_binding']['path'],'probe')
    base,prior=latest.science.base_execution.preflight(c['parents']['base_science']['path'],c['parents']['base_handoff_binding']['path'],'handoff')
    for key in ['source','public_weights','data_root','policy','versions']:
        require(c[key]==old[key]==base[key],'v7 model/source provenance differs: '+key)
    for key in ['initial_bank','handoff_sources','runtime_environment','metadata','libero_revision']:require(c[key]==base[key],'v7 evaluation provenance differs: '+key)
    proof=json.loads(Path(c['parents']['latest_completion']['path']).read_text())
    require(proof['status']=='complete_independently_audited_action_component_probe' and proof['decision']['joint_signal_seeds']==0
        and proof['supplemental_requested_signal']['triggered'] is False,'latest source audit context differs')
    for field in ['primary','audit']:require(pin(proof[field]['path'])==proof[field],'latest audit metadata changed')
    evidence=json.loads(Path(c['parents']['latest_evidence']['path']).read_text())
    require(evidence['probe_completion']==c['parents']['latest_completion'] and evidence['probe_binding']==c['parents']['latest_binding'],'latest audited evidence differs')
    benchmark,bb=validate_benchmark(c['parents']['benchmark_binding']['path'])
    require(pin(BENCH_CONFIG)==c['parents']['benchmark_config'] and pin(BENCH_RESULT)==c['parents']['benchmark_result'],'benchmark lineage differs')
    closure={r['path']:r['sha256'] for r in b['dependencies']}
    for prior_closure in [ancestor['code_dependencies'],prior['code_dependencies'],bb['dependencies']]:
        require({r['path']:r['sha256'] for r in prior_closure}.items()<=closure.items(),'v7 inherited closure incomplete')
    for name in CODE:require(closure.get(str(ROOT/name))==pin(ROOT/name)['sha256'],'v7 module/protocol unbound')
    return c,b


def require_execution_binding(*args,**kwargs):
    raise PermissionError('v7 science freeze denies research source, public/checkpoint SHA/load, training and evaluation; new stage binding required')


def decision(rows,stage):
    # Reuse the audited complete paired identity/seed/boolean rule with names mapped.
    require(stage in ['handoff','full'],'unknown v7 decision stage')
    remapped=[]
    for row in rows:
        require(row['controller'] in ARMS,'unknown v7 controller');r=dict(row);old=row['controller'];new=counts_parent.ARMS[ARMS.index(old)]
        r['controller']=new;r['problem_id']=r['problem_id'].replace(old,new);remapped.append(r)
    value=counts_parent.decision(remapped,stage)
    value['totals']={ARMS[counts_parent.ARMS.index(k)]:v for k,v in value['totals'].items()}
    value['per_seed']={s:{ARMS[counts_parent.ARMS.index(k)]:v for k,v in d.items()} for s,d in value['per_seed'].items()}
    return value
