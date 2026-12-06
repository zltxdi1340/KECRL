"""GPU UUID selection and environment-import admission before any payload read."""
from __future__ import annotations

from copy import deepcopy
import importlib
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import sys
import xml.etree.ElementTree as ET

from experiments import libero_v3_inner_horizon_gpu1_evaluation_v2 as previous

parent=previous.parent
ROOT,require,pin,durable_json=previous.ROOT,previous.require,previous.pin,previous.durable_json
GPU_UUID=previous.GPU_UUID
CONFIG=ROOT/'configs/libero-v3-inner-horizon-gpu-uuid-evaluation_v3.json'
CONTRACT=ROOT/'configs/libero-v3-inner-horizon-gpu-uuid-eval-contract_v3.json'
AUTH=ROOT/'configs/libero-v3-inner-horizon-gpu-uuid-eval-authorization_v3.json'
BINDING=ROOT/'configs/libero-v3-inner-horizon-gpu-uuid-eval-binding_v3.json'
WHITELIST=ROOT/'configs/libero-v3-inner-horizon-gpu-uuid-eval-file-whitelist_v3.json'
LOG=ROOT/'logs/libero-v3-inner-horizon-gpu-uuid-preparation-20261202-v3'
OUTPUT=ROOT/'results/libero-v3-inner-horizon-gpu-uuid-eval-20261202-v3'
CODE=['experiments/libero_v3_inner_horizon_gpu_uuid_evaluation_v3.py',
      'experiments/execute_libero_v3_inner_horizon_gpu_uuid_eval_v3.py']
TEST='tests/test_libero_v3_inner_horizon_gpu_uuid_evaluation_v3.py'
DOC='docs/libero-v3-inner-horizon-gpu-uuid-evaluation-contract-2026-12-02.md'
COMPLETE_STATUS='complete_independently_audited_inner_horizon_480_gpu_uuid_v3'


def make_config(old):
    cfg=deepcopy(old);cfg['version']=3;cfg['runtime']['CUDA_VISIBLE_DEVICES']=GPU_UUID
    cfg['output']=str(OUTPUT);return cfg


def evidence():
    stopped=previous.OUTPUT/'eval/stopped.json'
    value=json.loads(stopped.read_text());counts=value['ledger']['counts']
    require(value['rows']==[] and all(counts[k]['attempted']==counts[k]['completed']==0
        for k in ['resets','episodes','policy_forward','native_steps','backwards','optimizer_updates','hdf5_reads','sealed_role_reads']), 'previous attempt must have stopped before first reset')
    probe=previous.LOG/'compatibility-probe.json';proof=json.loads(probe.read_text())
    require(proof['status']=='passed_import_only_UUID_GPU1_compatibility_probe'
        and proof['physical_gpu']==proof['logical_CUDA_NVML_index']==1
        and proof['environment']==dict(CUDA_VISIBLE_DEVICES=GPU_UUID,MUJOCO_EGL_DEVICE_ID='0',MUJOCO_GL='egl')
        and proof['EGL']==dict(device_index=0,GPU_UUID=GPU_UUID,query='EGL_DEVICE_UUID_EXT')
        and all(type(proof[k]) is int and proof[k]==0 for k in ['research_payload_reads','research_payload_SHA','optimizer_updates','native_steps','model_forwards']), 'zero-payload import compatibility evidence required')
    return [pin(stopped),pin(previous.LOG/'run/stopped.json'),pin(probe)]


def contract():
    return dict(kind='GPU_UUID_selection_revision_before_next_explicit_run',version=3,
        parent_evaluation_binding=pin(parent.BINDING),previous_binding=pin(previous.BINDING),
        actual_failure_and_zero_step_import_evidence=evidence(),
        changes=['version','output','runtime.CUDA_VISIBLE_DEVICES'],
        physical_gpu=1,GPU_UUID=GPU_UUID,logical_CUDA_device='cuda:0',MUJOCO_EGL_DEVICE_ID='0',
        runtime_before_claim_or_payload=['physical_GPU_idle_and_UUID','CUDA_NVML_mapping','EGL_DEVICE_UUID_EXT','robosuite_import_and_binding_values'],
        jobs=480,native_steps_max=146400,wall_seconds_max=4800,audit_seconds_max=1800,
        checkpoint_selection='same24_audited_last500',training_updates=0,HDF5_reads=0,
        continuation_unchanged=True,reset_tolerance=0,no_automatic_retry=True,
        real_execution_started=False,next_real_run_requires_explicit_user_restart=True)


def authority():
    return dict(scope='repair and prepare after no-retry technical stop; no new real execution',
        physical_gpu=1,GPU_UUID=GPU_UUID,no_automatic_retry=True,
        next_run_requires_explicit_user_restart=True,previous_binding=pin(previous.BINDING),sealed_roles=[])


def check_gpu_receipt(gpu):
    row=gpu['target_gpu']
    require(len(row)==5 and row[0]=='1' and row[1]==GPU_UUID
        and 0<=int(row[3])<=512 and 0<=int(row[4])<=5
        and not any(GPU_UUID in s for s in gpu['compute_processes_before_run'].splitlines()), 'physical GPU1 UUID/idle gate differs')
    require(gpu['logical_CUDA_device']=='cuda:0' and gpu['logical_CUDA_NVML_index']==1
        and gpu['runtime_environment']==dict(CUDA_VISIBLE_DEVICES=GPU_UUID,MUJOCO_EGL_DEVICE_ID='0',MUJOCO_GL='egl')
        and gpu['EGL']==dict(device_index=0,GPU_UUID=GPU_UUID,query='EGL_DEVICE_UUID_EXT')
        and gpu['robosuite_import_preflight'] is True, 'CUDA/EGL/import admission differs')


def runtime(cfg):
    r=cfg['runtime']
    require(os.path.ismount('/data') and os.access(ROOT/'results',os.W_OK), 'persistent /data required')
    require(r['physical_gpu']==1 and r['GPU_UUID']==GPU_UUID, 'bound physical GPU1 only')
    for k in ['CUDA_VISIBLE_DEVICES','MUJOCO_EGL_DEVICE_ID','MUJOCO_GL']:
        require(os.environ.get(k)==r[k], 'runtime differs: '+k)
    require(os.environ.get('CUBLAS_WORKSPACE_CONFIG')==':4096:8'
        and all(os.environ.get(k)=='1' for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']), 'thread/precision environment differs')
    for k,v in cfg['versions'].items():require(importlib.metadata.version(k)==v,'package differs: '+k)
    require(sys.version.split()[0]=='3.10.22','Python differs')
    lines=subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,name,memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True)
    processes=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid,process_name,used_gpu_memory','--format=csv,noheader,nounits'],text=True)
    row=next([v.strip() for v in line.split(',')] for line in lines.splitlines() if line.split(',')[0].strip()=='1')
    require(row[1]==GPU_UUID and int(row[3])<=512 and int(row[4])<=5
        and not any(GPU_UUID in s for s in processes.splitlines()), 'physical GPU1 idle/UUID before initialization')
    import torch
    require(torch.cuda.is_available() and torch.cuda.device_count()==1 and torch.cuda._get_nvml_device_index(0)==1,'one UUID-selected CUDA0 maps to physical1')
    egl=previous.egl_identity(0)
    require(egl['GPU_UUID']==GPU_UUID,'EGL UUID differs')
    # This import is deliberately before the output claim, banks and checkpoints.
    binding=importlib.import_module('robosuite.utils.binding_utils')
    require(binding.CUDA_VISIBLE_DEVICES==GPU_UUID and binding.MUJOCO_EGL_DEVICE_ID=='0'
        and binding.GLContext.__module__=='robosuite.renderers.context.egl_context','robosuite import/binding differs')
    gpu=dict(gpu_rows_before_run=lines,compute_processes_before_run=processes,target_gpu=row,
        logical_CUDA_device='cuda:0',logical_CUDA_NVML_index=1,EGL=egl,robosuite_import_preflight=True,
        runtime_environment={k:os.environ[k] for k in ['CUDA_VISIBLE_DEVICES','MUJOCO_EGL_DEVICE_ID','MUJOCO_GL']})
    check_gpu_receipt(gpu)
    torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)
    torch.set_default_dtype(torch.float32);torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    return torch.device('cuda:0'),gpu


def verify_validation(items):
    require({Path(x['path']).resolve() for x in items}=={LOG/n for n in ['tests.log','tests.xml','verification.json']},'fixed UUID validation paths')
    for item in items:require(pin(item['path'])==item,'UUID validation changed')
    root=ET.parse(LOG/'tests.xml').getroot();suites=list(root) if root.tag=='testsuites' else [root]
    require(sum(int(s.get('tests',0)) for s in suites)>=10 and all(int(s.get(k,0))==0 for s in suites for k in ['errors','failures','skipped']),'UUID tests must pass')
    proof=json.loads((LOG/'verification.json').read_text())
    require(proof['tested_components']==[pin(ROOT/n) for n in CODE+[TEST,DOC]]
        and all(type(proof[k]) is int and proof[k]==0 for k in ['research_payload_reads','research_payload_SHA','real_updates','real_native_steps']),'zero-payload UUID tests required')


def prepare(validation):
    require(not BINDING.exists() and not OUTPUT.exists(),'new UUID binding and exclusive output required')
    old,_,b=previous.preflight();verify_validation(validation)
    for path,value in [(CONFIG,make_config(old)),(CONTRACT,contract()),(AUTH,authority())]:durable_json(path,value)
    files={str(Path(p['path']).relative_to(ROOT)) for p in b['code_dependencies']}
    files.update(CODE+[TEST,DOC]+[str(p.relative_to(ROOT)) for p in [CONFIG,CONTRACT,AUTH,previous.BINDING,previous.WHITELIST]])
    durable_json(WHITELIST,dict(version=1,phase='eval_gpu_uuid_v3',files=sorted(files)))
    deps=parent.science.dependency_pins(WHITELIST,phase='eval_gpu_uuid_v3')
    durable_json(BINDING,dict(status='bound_GPU_UUID480_ready_for_explicit_restart',config=pin(CONFIG),contract=pin(CONTRACT),authorization=pin(AUTH),
        previous_binding=pin(previous.BINDING),lineage=pin(parent.LINEAGE),whitelist=pin(WHITELIST),code_dependencies=deps,
        validation=validation,research_payload_reads_before_binding=0,research_payload_SHA_before_binding=0,real_execution_started=False))
    preflight();return BINDING


def preflight(binding=BINDING):
    require(Path(binding).resolve()==BINDING,'fixed UUID revision binding')
    old,lineage,prev=previous.preflight();b=json.loads(BINDING.read_text());cfg=json.loads(CONFIG.read_text())
    require(cfg==make_config(old) and json.loads(CONTRACT.read_text())==contract() and json.loads(AUTH.read_text())==authority(),'UUID revision scope differs')
    require(b['status']=='bound_GPU_UUID480_ready_for_explicit_restart' and b['config']==pin(CONFIG)
        and b['contract']==pin(CONTRACT) and b['authorization']==pin(AUTH) and b['previous_binding']==pin(previous.BINDING)
        and b['lineage']==pin(parent.LINEAGE) and b['whitelist']==pin(WHITELIST),'UUID binding provenance differs')
    require(b['code_dependencies']==parent.science.dependency_pins(WHITELIST,phase='eval_gpu_uuid_v3'),'UUID dependency changed')
    require({(x['path'],x['sha256']) for x in prev['code_dependencies']}<={(x['path'],x['sha256']) for x in b['code_dependencies']},'previous closure missing')
    require(b['research_payload_reads_before_binding']==b['research_payload_SHA_before_binding']==0 and b['real_execution_started'] is False,'premature UUID execution')
    verify_validation(b['validation']);return cfg,lineage,b
