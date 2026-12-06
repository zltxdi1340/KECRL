"""Bounded blank1499144 cached-feature timing; never a research training run."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time

import torch

from experiments import libero_v3_inner_horizon_protocol as p
from experiments.libero_v3_inner_horizon_synthetic import zero_payload_guard, write_new
from src.algorithms import libero_bc_fomaml_inner_horizon_v1 as algorithm
from src.algorithms.libero_bc_fomaml import LiberoBCMetaTask
from src.algorithms.libero_bc_fomaml_v3 import bc_loss_v3
from src.skills import libero_pick_place_spt_context_free_v3 as spt
from src.skills.libero_pick_place_spt_v3 import validate_policy


def gpu_preflight():
    rows = subprocess.check_output([
        'nvidia-smi', '--query-gpu=index,uuid,memory.used,utilization.gpu',
        '--format=csv,noheader,nounits'], text=True)
    devices = {r.split(',')[0].strip(): [x.strip() for x in r.split(',')]
               for r in rows.splitlines()}
    item = devices['0']
    processes = subprocess.check_output([
        'nvidia-smi', '--query-compute-apps=gpu_uuid,pid',
        '--format=csv,noheader,nounits'], text=True)
    expected = p.make_science()['runtime']['GPU_UUID']
    if (os.environ.get('CUDA_VISIBLE_DEVICES') != '0' or item[1] != expected
            or int(item[2]) > 512 or int(item[3]) > 5 or expected in processes):
        raise PermissionError('GPU0 UUID/visibility/idle gate failed; no automatic device switch')
    return dict(physical_gpu=0, uuid=item[1], idle_memory_MiB=int(item[2]),
                idle_utilization_percent=int(item[3]), compute_processes=0)


def frozen_hash(cohort):
    digest = hashlib.sha256()
    for arm, generator in cohort.items():
        values = [(n, x) for n, x in generator.named_parameters() if not x.requires_grad]
        values += list(generator.named_buffers())
        for name, value in values:
            digest.update((arm + name).encode())
            digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def benchmark(device, output):
    output = Path(output).resolve()
    if output.exists() or not output.is_relative_to(p.ROOT / 'logs'):
        raise PermissionError('new persistent log output required')
    if device not in ('cpu', 'cuda:0'):
        raise ValueError('CPU or bound GPU0 only')
    hardware = gpu_preflight() if device == 'cuda:0' else dict(device='cpu', threads=1)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    if device == 'cuda:0':
        if torch.cuda.device_count() != 1 or torch.cuda._get_nvml_device_index(0) != 0:
            raise PermissionError('logical CUDA device does not match physical GPU0')
    with zero_payload_guard():
        family = json.loads((p.ROOT / 'configs/libero_spatial_skill_family_candidate_v1.json').read_text())
        learning = json.loads((p.ROOT / 'configs/libero_spatial_bc_policy_candidate_v1.json').read_text())
        cfg = p.make_science()
        record = spt.build_context_free_spt(family, learning)
        cohort = algorithm.make_horizon_cohort(
            record, cfg['policy'], seed=p.SEEDS[0], public_state=None)
        for candidate in cohort.values():
            candidate.to(device)
        spis = {task:spt.instantiate_context_free_spi(record, family, learning, task)[0]
                for task in p.SOURCES}
        rng = torch.Generator().manual_seed(901)
        def batch(label):
            return dict(
                agentview_features=torch.randn(8,10,512,4,4,generator=rng).to(device),
                eye_in_hand_features=torch.randn(8,10,512,4,4,generator=rng).to(device),
                joint_states=torch.zeros(8,10,7,device=device),
                gripper_states=torch.zeros(8,10,2,device=device),
                actions=torch.full((8,10,7),label,device=device),
                valid_mask=torch.ones(8,10,dtype=torch.bool,device=device))
        tasks = tuple(LiberoBCMetaTask(spis[t],batch(.01*t),batch(.02*t))
                      for t in p.SOURCES if t != 0)
        before = frozen_hash(cohort)
        if device == 'cuda:0':
            torch.cuda.reset_peak_memory_stats()
        def timed(call):
            if device == 'cuda:0':
                torch.cuda.synchronize()
            start = time.perf_counter()
            value = call()
            if device == 'cuda:0':
                torch.cuda.synchronize()
            return time.perf_counter() - start, value
        timings, calls, sgd = {}, 0, 0
        for arm in p.ARMS[1:]:
            learner = algorithm.InnerHorizonLearner(cohort[arm],arm=arm,probe_task=0)
            warm, receipt = timed(lambda:learner.step(tasks,arm))
            calls += receipt['data_gradient_calls']
            sgd += receipt['disposable_policy_sgd_updates']
            samples = []
            for _ in range(2):
                seconds, receipt = timed(lambda:learner.step(tasks,arm))
                samples.append(seconds)
                calls += receipt['data_gradient_calls']
                sgd += receipt['disposable_policy_sgd_updates']
            timings[arm] = dict(warmup_seconds=warm, measured_seconds=samples,
                                mean_seconds=sum(samples)/len(samples))
        policy = cohort[p.A].instantiate(spis[0]).policy
        policy.train()
        route = validate_policy(policy)
        optimizer = torch.optim.Adam([x for _,x in route],lr=.0003,
                                     betas=(.9,.999),eps=1e-8,weight_decay=0.)
        data = batch(.1)
        def target_step():
            optimizer.zero_grad(set_to_none=True)
            loss = bc_loss_v3(policy,data)
            loss.backward()
            torch.nn.utils.clip_grad_norm_([x for _,x in route],1.)
            optimizer.step()
            validate_policy(policy)
        warm,_ = timed(target_step)
        samples = [timed(target_step)[0] for _ in range(2)]
        if frozen_hash(cohort) != before:
            raise ValueError('blank benchmark changed frozen backbone or buffers')
        source_estimate = 1200*sum(row['mean_seconds'] for row in timings.values())
        target_estimate = 12000*sum(samples)/len(samples)
        result = dict(
            status='complete_blank_v3_cached_feature_timing', formal_result=False,
            device=device, hardware=hardware, dtype='float32', TF32=False,
            deterministic=True, parameters=1499144, public_weight_loads=0,
            source=timings, target=dict(warmup_seconds=warm,measured_seconds=samples),
            synthetic_source_outer_updates=9, synthetic_target_updates=3,
            synthetic_source_data_gradients=calls, synthetic_source_SGD=sgd,
            projected_head_only_seconds=dict(source=source_estimate,target=target_estimate,
                                             total=source_estimate+target_estimate),
            projection_is_wall_cap=False,
            excluded_costs=['HDF5','real_cache_rebuild','checkpoint_IO','environment','independent_audit'],
            frozen_state_unchanged=True, research_payload_reads=0, research_payload_SHA=0,
            real_policy_updates=0, real_native_steps=0,
            peak_CUDA_allocated_bytes=(torch.cuda.max_memory_allocated() if device=='cuda:0' else 0))
        output.parent.mkdir(parents=True,exist_ok=True)
        write_new(output,result)
        return result


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--device',choices=['cpu','cuda:0'],required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    print(json.dumps(benchmark(args.device,args.output),sort_keys=True))


if __name__=='__main__':
    main()
