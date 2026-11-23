"""Metadata-only freeze for a zero-update source action-component audit."""
from __future__ import annotations
from copy import deepcopy
import json
from pathlib import Path
from experiments import libero_window_focus_execution_v6 as latest
from experiments import libero_spatial_readout_execution_v3 as base_execution

ROOT,require,pin,write_new=latest.ROOT,latest.require,latest.pin,latest.write_new
SEEDS=[20261106,20261107,20261108]
CONFIG=ROOT/'configs/libero-task7-action-component-gradient-audit_v1.json'
FREEZE=ROOT/'configs/libero-task7-action-component-gradient-audit-freeze-binding_v1.json'
CODE=['src/algorithms/libero_action_component_audit.py','experiments/libero_task7_action_component_audit_protocol.py']
PARENT_KEYS=['latest_science','latest_binding','latest_evidence','base_science','base_binding','base_training','base_training_audit',
    'window_metadata','input_inventory','six_round_review',*['v'+str(i)+'_evidence' for i in range(1,6)]]


def make_review(sources):
    require(set(sources)=={f'v{i}' for i in range(1,7)},'six audited contexts required')
    data={k:json.loads(Path(v['path']).read_text()) for k,v in sources.items()}
    rounds=[]
    for i in range(1,7):
        value=data[f'v{i}'];d=value['stages']['handoff']['decision'] if i==6 else value['decision']
        counts=list(d['totals'].values())
        require(d['pairs']==22 and len(counts)==2 and d['passed'] is False,'six rejected paired gates required')
        rounds.append(dict(version=i,control=counts[0],candidate=counts[1],net=counts[1]-counts[0],
            each_seed_nonregressing=d['gates']['each_seed_nonregressing'],passed=d['passed'],per_seed=d['per_seed']))
    indexed=[{r['source_id']:r for r in rows} for rows in [data['v3']['paired_rows'],data['v5']['table'],data['v6']['stages']['handoff']['table']]]
    require(all(len(r)==22 and set(r)==set(indexed[0]) for r in indexed),'same22 archived source IDs required')
    anchors=[]
    for step in sorted({r['anchor_step'] for r in indexed[0].values()}):
        ids=[k for k,v in indexed[0].items() if v['anchor_step']==step]
        for key in ids:
            r,s,t=[items[key] for items in indexed]
            require(r['seed']==s['seed']==t['seed'] and r['anchor_step']==s['anchor_step']==t['anchor_step']
                and r['spatial_success']==s['control_success']==t['control_success'],'shared3A paired reference changed')
        anchors.append(dict(anchor_step=step,pairs=len(ids),source_ids=ids,
            shared3A=sum(indexed[0][k]['spatial_success'] for k in ids),
            v5=sum(indexed[1][k]['candidate_success'] for k in ids),v6=sum(indexed[2][k]['candidate_success'] for k in ids)))
    return dict(status='metadata_only_six_round_review',formal_result=False,sources=deepcopy(sources),rounds=rounds,
        anchor_comparison=anchors,current_reference='v3_shared3A_11_of_22_not_qualified',
        causal_gradient_competition_established=False,source_half_is_physical_phase=False,
        full_evaluation_unlocked=False,independent_sample_claim=False,
        research_work=dict(payload_reads=0,payload_hashes=0,policy_forwards=0,gradient_queries=0,optimizer_updates=0,native_steps=0))


def batch_plan(metadata):
    rows=metadata['windows'];out=[]
    require(len(rows)==432,'exact432 source windows required')
    for start in range(0,len(rows),8):
        items=rows[start:start+8];full=late=0
        for w in items:
            d,s,L,n=w['demo'],w['start'],w['valid_length'],w['demo_action_length']
            require(type(d) is int and 0<=d<30 and type(s) is int and s>=1 and (s-1)%10==0
                and type(n) is int and s<n and L==min(10,n-s),'causal source metadata differs')
            full+=L;late+=sum(2*t>=n for t in range(s,s+L))
        out.append(dict(index=len(out),window_start=start,windows=len(items),global_rows=full,late_rows=late,
            gradient_queries=3+3*(late>0)))
    require(sum(r['global_rows'] for r in out)==4188 and sum(r['late_rows'] for r in out)==2103,'fixed row scopes differ')
    return out


def blocks_from_training(training):
    models=[r for r in training['models'] if r['controller']=='spatial_coordinates_zero_xyz']
    require([r['seed'] for r in models]==SEEDS,'three saved3A endpoints required')
    groups={}
    for block,prefix in [('readout','visual_encoder.projection.'),('fusion','fusion.')]:
        values={k:v for k,v in models[0]['parameter_shapes'].items() if k.startswith(prefix)}
        require(values,'shared block missing')
        for model in models:require(values=={k:v for k,v in model['parameter_shapes'].items() if k.startswith(prefix)},'saved shared shapes differ')
        groups[block]=values
    return groups


def probe_caps(plan,coordinates):
    calls=3*len(plan);queries=3*sum(r['gradient_queries'] for r in plan);rows=3*432*10;heatmaps=2*rows*256
    return dict(checkpoint_hashes=3,checkpoint_loads=3,model_creates=3,input_packet_hashes=1,input_packet_loads=1,
        state_tensor_hash_checks=6,policy_feature_forwards=calls,forward_rows=rows,policy_image_forwards=0,
        spatial_readouts=2*calls,spatial_image_rows=2*rows,spatial_heatmaps=heatmaps,spatial_probability_values=16*heatmaps,
        spatial_coordinate_values=2*heatmaps,spatial_entropy_values=heatmaps,spatial_entropy_summaries=0,
        action_output_values=rows*7,valid_prediction_rows=3*4188,global_scope_rows=3*4188,late_scope_rows=3*2103,
        functional_gradient_queries=queries,gradient_returned_coordinates=queries*coordinates,
        saved_aggregate_gradient_coordinates=3*2*3*coordinates,diagnostic_archives=3,
        diagnostic_uncompressed_bytes_max=192*1024**2,diagnostic_file_bytes_max=256*1024**2,
        JSON_output_bytes_max=8*1024**2,resident_bytes_max=4*1024**3,wall_seconds_max=1800,
        optimizer_creates=0,optimizer_steps=0,parameter_updates=0,parameter_grad_buffer_writes=0,gradient_clips=0,
        hdf5_opens=0,hdf5_slices=0,rgb_decodes=0,frozen_encoder_forwards=0,public_weight_reads=0,
        initial_state_reads=0,native_steps=0,environment_creates=0,query_reads=0,private_geometry_reads=0)


def make_science(parents):
    require(set(parents)==set(PARENT_KEYS),'audit parent coverage differs')
    require(all(Path(v['path']).suffix=='.json' and Path(v['path']).is_relative_to(ROOT) for v in parents.values()),
        'only project JSON metadata parents admitted')
    base=json.loads(Path(parents['base_science']['path']).read_text());training=json.loads(Path(parents['base_training']['path']).read_text())
    metadata=json.loads(Path(parents['window_metadata']['path']).read_text());plan=batch_plan(metadata);blocks=blocks_from_training(training)
    import math
    sizes={name:sum(math.prod(shape) for shape in values.values()) for name,values in blocks.items()}
    require(sizes==dict(readout=1033728,fusion=68864),'exact shared coordinate blocks differ')
    checkpoints=[dict(seed=r['seed'],controller=r['controller'],checkpoint=r['checkpoint'],updates=500)
        for r in training['models'] if r['controller']=='spatial_coordinates_zero_xyz']
    return dict(kind='libero_task7_zero_update_action_component_source_audit',version=1,status='scientific_only_execution_not_bound',
        formal_result=False,task=7,seeds=SEEDS,checkpoint_selector='v3_spatial_coordinates_zero_xyz_last500_only',
        checkpoints=checkpoints,research_init0_enabled=False,trainable_parameters=1499144,policy=base['policy'],
        model_factory='unchanged_v3_spatial_coordinates_zero_xyz',model_mode='eval_with_original_trainable_mask',
        shared_blocks=blocks,shared_coordinates=sizes,shared_gradient_dtype='float32_autograd_then_float64_accumulation_and_geometry',
        source=base['source'],public_weights=base['public_weights'],data_root=base['data_root'],versions=base['versions'],
        source_role='meta_support',demonstrations=list(range(30)),source_meta_query_allowed=False,
        scientific_freeze_authorizes_execution=False,stage_execution_binding_required=True,training_runtime_environment=base['training_runtime_environment'],
        scopes={'global':dict(rows=4188,mask='valid_mask'),'late_half':dict(rows=2103,mask='valid_mask AND 2*(start+local_t)>=original_demo_action_length',physical_phase_label=False)},
        group_slices=dict(translation=[0,3],rotation=[3,6],gripper=[6,7]),
        loss=dict(per_group_contribution='sum_scope_squared_error_group/(7*N_scope_total)',
            original_loss='sum_of_three_group_contributions',per_dimension_fit_report='sum_scope_squared_error_group/(group_dimension*N_scope_total)',
            batch_aggregation='sum_gradient_contributions_using_fixed_full_scope_denominator_no_mean_of_batch_means',
            group_dimension_normalization_for_gradients=False,raw_gradients_before_clipping=True,gradient_share_is_optimizer_update_share=False),
        graph=dict(canonical_window_order=True,batch_windows=8,sequence_length=10,batches=plan,
            one_feature_forward_per_batch_per_seed=True,functional_autograd_grad=True,retain_until_last_nonempty_query=True,
            parameter_grad_buffers_remain_none=True,shared_buffers_and_weights_unchanged=True,extra_forward_or_probe_selection=False),
        geometry=dict(groups=['translation','rotation','gripper'],blocks=['readout','fusion'],combined_block_derived=True,
            reported=['raw_l2_norm','within_block_norm_share','gradient_rms_per_coordinate','pairwise_cosine','aggregate_and_batch_distribution','between_batch_cancellation_ratio'],
            norm_share='norm_g/sum_component_norms',zero_norm_epsilon=1e-12,undefined_cosine=None,zero_total_norm_share=None),
        translation_metrics=dict(target_norm_floor=.01,prediction_norm_floor=1e-8,all_rows_rms_ratio=True,
            primary='eligible_RMS_prediction_norm/eligible_RMS_target_norm',eligible='target_xyz_norm>=0.01',
            secondary=['eligible_per_row_ratio_p10_p50_p90','fraction_ratio_le0.5','3D_direction_cosine_median','fraction_negative_direction',
                'predicted_near_zero_fraction','relative_RMSE','near_zero_target_coverage','per_axis_target_mean_std_RMS_MSE'],
            predicted_zero_direction='undefined_not_zero_cosine',target_near_zero_ratio='excluded_and_coverage_reported',
            command_goal_scales=dict(translation_m_per_unit=.05,rotation_rad_per_unit=.5),actual_object_displacement_inferred=False),
        decision=dict(primary_scope='late_half',minimum_eligible_rows=100,minimum_eligible_fraction=.10,
            minimum_direction_rows=100,minimum_direction_fraction=.5,relative_RMSE_at_least=.5,RMS_shrinkage_at_most=.5,
            direction_median_below=.5,norm_share_below=.10,cosine_at_most=-.20,batch_fraction_at_least=.50,
            minimum_gradient_batches=8,minimum_gradient_batch_coverage=.50,shared_blocks_both_required=True,
            underfit_and_gradient_signal_both_required=True,minimum_joint_signal_seeds=2,
            three_outputs=['support_designing_one_weighted_candidate','no_prespecified_anomaly_on_fixed_source_probes','mixed_or_insufficient_evidence'],
            thresholds_are_descriptive_not_significance_tests=True,no_causal_certificate=True,no_global_exclusion=True,
            automatic_v7_weight_selection=False,v7_training_authorized=False,loss_change_authorized=False),
        numeric_verification=dict(loss_atol=1e-7,loss_rtol=1e-6,geometry_atol=1e-10,geometry_rtol=1e-8,
            decision_tolerance=0.,boundary_disagreement='stop_no_threshold_relaxation'),
        input_packet=dict(required=True,path=str(ROOT/'results/libero-task7-action-component-audit-20261119-v1/input/source-packet.npz'),
            packet_pin_not_yet_bound=True,availability_at_freeze='not_persisted_in_checked_v3_training_outputs',
            feature_hash_expected=training['cache']['sha256'],feature_hash_algorithm='legacy_cache_hash_list_of_agent_hand_rows',
            uncompressed_bytes=283406688,cache_preparation_receipt_required=True,
            members=dict(agent_features=dict(shape=[432,10,512,4,4],dtype='float32'),hand_features=dict(shape=[432,10,512,4,4],dtype='float32'),
                joint_states=dict(shape=[432,10,7],dtype='float32'),gripper_states=dict(shape=[432,10,2],dtype='float32'),actions=dict(shape=[432,10,7],dtype='float32'),
                valid_mask=dict(shape=[432,10],dtype='bool'),demo_index=dict(shape=[432],dtype='int64'),start_index=dict(shape=[432],dtype='int64'),demo_action_length=dict(shape=[432],dtype='int64'))),
        input_preparation=dict(currently_authorized=False,required_if_verified_packet_missing=True,missing_packet_action='deny_probe_execution',
            source_rebuild_proposal_only=True,new_unique_data_domain=False,source_fields=base['demonstration_fields'],
            proposed_caps=dict(source_sha=1,public_weight_sha=1,public_weight_load=1,model_create=1,hdf5_opens=2,hdf5_slices=2160,
                dataset_items=432,valid_rgb_images=8376,padded_encoder_image_rows=8640,frozen_encoder_forwards=108,packet_writes=1,
                policy_forwards=0,gradient_queries=0,optimizer_updates=0,native_steps=0,initial_state_reads=0,query_reads=0),
            proposal_is_not_execution_authority=True),
        primary_caps=probe_caps(plan,sum(sizes.values())),
        independent_audit_caps=dict(diagnostic_hashes=3,diagnostic_archive_loads=3,checkpoint_reads=0,input_packet_reads=0,
            policy_forwards=0,gradient_queries=0,hdf5_reads=0,native_steps=0,optimizer_updates=0,
            formula_engine='independent_NumPy_from_saved_predictions_targets_aggregate_vectors_and_batch_Gram',
            batch_Gram_formula_checks_only_not_claiming_reexecution=True),
        saved_diagnostics=dict(per_seed_archives=1,aggregate_gradient_shapes={k:[2,3,v] for k,v in sizes.items()},
            gradient_dtype='float64',scope_order=['global','late_half'],component_order=['translation','rotation','gripper'],
            predictions_and_targets='valid4188_by7_per_seed_with_demo_time_row_IDs',batch_Gram_shape=[2,2,54,3,3],
            batch_Gram_axes=['scope','shared_block','canonical_batch','component','component'],
            exact_parameter_name_order=blocks,per_batch_norms_cosines_from_Gram=True,
            combined_block_from_sum_of_disjoint_block_Gram=True,original_tensor_hash_before_after=True,
            independent_recomputation='NumPy_algebra_only_not_independent_forward_or_gradient'),
        forbidden=['query','validation','held_out','qualification','reserved','final','initial_states','private_object_geometry','training_updates','environment_rollouts'],
        output=str(ROOT/'results/libero-task7-action-component-audit-20261119-v1'),parents=deepcopy(parents))


def validate_scope(c):
    expected=make_science(c['parents'])
    require(json.dumps(c,sort_keys=True)==json.dumps(expected,sort_keys=True),'action-component frozen scope differs')


def validate_freeze(config=CONFIG,binding=FREEZE):
    c=json.loads(Path(config).read_text());validate_scope(c);b=json.loads(Path(binding).read_text())
    require(b['status']=='scientific_frozen_execution_not_bound' and b['science']==pin(config),'scientific audit freeze only')
    for item in b['dependencies']+b['validation']+list(c['parents'].values()):
        require(Path(item['path']).suffix.lower() not in ['.pt','.pth','.hdf5','.h5','.npz','.npy','.pruned_init','.safetensors'],'payload forbidden in scientific closure')
        require(pin(item['path'])==item,'audit frozen metadata/code changed: '+item['path'])
    latest_cfg,ancestor=latest.preflight(c['parents']['latest_science']['path'],c['parents']['latest_binding']['path'],'handoff')
    base,prior=base_execution.preflight(c['parents']['base_science']['path'],c['parents']['base_binding']['path'],'handoff')
    for name in ['source','public_weights','data_root','policy','versions']:
        require(c[name]==base[name]==latest_cfg[name],'audit source/model provenance differs: '+name)
    t=json.loads(Path(c['parents']['base_training']['path']).read_text());a=json.loads(Path(c['parents']['base_training_audit']['path']).read_text())
    require(a['status']=='passed_independent_postgrasp_training_audit' and a['result']==c['parents']['base_training']
        and a['science']==c['parents']['base_science'],'saved3A training proof differs')
    inventory=json.loads(Path(c['parents']['input_inventory']['path']).read_text())
    require(inventory['cache_record']==t['cache'] and inventory['payload_reads']==inventory['payload_hashes']==0
        and inventory['shared_block_coordinates']=={'visual_encoder.projection.':1033728,'fusion.':68864},'input inventory differs')
    context=json.loads(Path(c['parents']['latest_evidence']['path']).read_text())
    review=json.loads(Path(c['parents']['six_round_review']['path']).read_text())
    require(review==make_review({**{f'v{i}':c['parents'][f'v{i}_evidence'] for i in range(1,6)},
        'v6':c['parents']['latest_evidence']}),'six-round metadata review changed')
    proof_path=context['stages']['handoff']['completion'];require(pin(proof_path['path'])==proof_path,'latest completed handoff receipt differs')
    proof=json.loads(Path(proof_path['path']).read_text())
    require(proof['status']=='complete_audited_postgrasp_handoff' and proof['decision']['passed'] is False,'latest audited context differs')
    for key in ['result','audit']:require(pin(proof[key]['path'])==proof[key],'latest output metadata changed')
    closure={r['path']:r['sha256'] for r in b['dependencies']}
    for old in [ancestor,prior]:require({r['path']:r['sha256'] for r in old['code_dependencies']}.items()<=closure.items(),'audit inherited closure missing')
    for relative in CODE:
        path=ROOT/relative;require(closure.get(str(path))==pin(path)['sha256'],'audit helper/protocol unbound')
    return c,b


def require_execution_binding(*args,**kwargs):
    raise PermissionError('scientific audit freeze grants no cache preparation, checkpoint loading, forward, gradient or training authority')
