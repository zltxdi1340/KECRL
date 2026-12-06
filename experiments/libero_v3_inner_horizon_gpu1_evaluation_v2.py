"""Explicit GPU1 evaluation revision; original four-arm binding stays immutable."""
from __future__ import annotations

from copy import deepcopy
import ctypes
import importlib.metadata
import json
import os
from pathlib import Path
import sys
import uuid
import xml.etree.ElementTree as ET

from experiments import libero_v3_inner_horizon_evaluation as parent

ROOT, require, pin = parent.ROOT, parent.require, parent.pin
durable_json = parent.durable_json
CONFIG = ROOT/'configs/libero-v3-inner-horizon-gpu1-evaluation_v2.json'
CONTRACT = ROOT/'configs/libero-v3-inner-horizon-gpu1-eval-contract_v2.json'
AUTH = ROOT/'configs/libero-v3-inner-horizon-gpu1-eval-authorization_v2.json'
BINDING = ROOT/'configs/libero-v3-inner-horizon-gpu1-eval-binding_v2.json'
WHITELIST = ROOT/'configs/libero-v3-inner-horizon-gpu1-eval-file-whitelist_v2.json'
LOG = ROOT/'logs/libero-v3-inner-horizon-gpu1-evaluation-20261202-v2'
OUTPUT = ROOT/'results/libero-v3-inner-horizon-gpu1-eval-20261202-v2'
GPU_UUID = 'GPU-d90bd7b2-16f6-c0fe-fbc1-7ed4060e95ff'
CODE = ['experiments/libero_v3_inner_horizon_gpu1_evaluation_v2.py',
        'experiments/run_libero_v3_inner_horizon_gpu1_eval_v2.py',
        'experiments/audit_libero_v3_inner_horizon_gpu1_eval_v2.py',
        'experiments/execute_libero_v3_inner_horizon_gpu1_eval_v2.py']
TEST = 'tests/test_libero_v3_inner_horizon_gpu1_evaluation_v2.py'
DOC = 'docs/libero-v3-inner-horizon-gpu1-evaluation-contract-2026-12-02.md'
COMPLETE_STATUS = 'complete_independently_audited_inner_horizon_480_gpu1_v2'


def make_config(original):
    result = deepcopy(original)
    result['version'] = 2
    result['runtime'].update(physical_gpu=1, GPU_UUID=GPU_UUID,
                            CUDA_VISIBLE_DEVICES='1', MUJOCO_EGL_DEVICE_ID='0')
    result['output'] = str(OUTPUT)
    return result


def make_contract(original, lineage):
    return dict(kind='inner_horizon480_gpu1_revision', version=2,
        parent_evaluation_binding=pin(parent.BINDING), parent_config=pin(parent.CONFIG),
        lineage=pin(parent.LINEAGE), target_checkpoints=[r['checkpoint'] for r in lineage['targets']],
        initial_banks=original['initial_banks'], jobs=480, native_steps_max=146400,
        wall_seconds_max=4800, CPU_audit_wall_seconds_max=1800,
        only_changes=['version', 'output', 'runtime.physical_gpu', 'runtime.GPU_UUID',
                      'runtime.CUDA_VISIBLE_DEVICES', 'runtime.MUJOCO_EGL_DEVICE_ID'],
        physical_gpu=1, GPU_UUID=GPU_UUID, logical_CUDA_device='cuda:0', EGL_device_index=0,
        renderer_identity_gate='EGL_DEVICE_UUID_EXT must equal bound physical GPU UUID',
        model_selection='all24_original_audited_last500', training_updates=0,
        HDF5_reads=0, original_initial_indices=list(range(20)), RGB_tolerance=0,
        reset_tolerance=0, no_automatic_retry=True, continuation=original['continuation'],
        validation_unlocked=False, heldout_unlocked=False, qualification_unlocked=False)


def authority():
    return dict(user_approved=True, instruction='请检查 GPU1 空闲与 UUID 后，启动本轮 480 条完整闭环评估与独立 CPU 审计。',
        parent_binding=pin(parent.BINDING), physical_gpu=1, GPU_UUID=GPU_UUID,
        CUDA_VISIBLE_DEVICES='1', logical_CUDA_device='cuda:0', MUJOCO_EGL_DEVICE_ID='0',
        scope='source task0/task1 initial0..19; exact480; zero training and HDF5',
        no_automatic_retry=True, no_automatic_sealed_partition_unlock=True)


def check_gpu_receipt(gpu):
    row = gpu['target_gpu']
    require(len(row)==5 and row[0]=='1' and row[1]==GPU_UUID
        and 0<=int(row[3])<=512 and 0<=int(row[4])<=5
        and not any(GPU_UUID in line for line in gpu['compute_processes_before_run'].splitlines()),
        'physical GPU1 UUID/idle gate differs')
    require(gpu['logical_CUDA_device']=='cuda:0' and gpu['logical_CUDA_NVML_index']==1
        and gpu['runtime_environment']==dict(CUDA_VISIBLE_DEVICES='1', MUJOCO_EGL_DEVICE_ID='0', MUJOCO_GL='egl')
        and gpu['EGL']==dict(device_index=0, GPU_UUID=GPU_UUID, query='EGL_DEVICE_UUID_EXT'),
        'CUDA and EGL must both identify physical GPU1')


def egl_identity(index=0):
    """Read the selected EGL device's UUID; no context, rendering or env step."""
    lib=ctypes.CDLL('libEGL.so.1')
    lib.eglGetProcAddress.argtypes=[ctypes.c_char_p]; lib.eglGetProcAddress.restype=ctypes.c_void_p
    qp=lib.eglGetProcAddress(b'eglQueryDevicesEXT'); bp=lib.eglGetProcAddress(b'eglQueryDeviceBinaryEXT')
    require(bool(qp) and bool(bp), 'EGL device UUID query extension required')
    query=ctypes.CFUNCTYPE(ctypes.c_uint,ctypes.c_int,ctypes.POINTER(ctypes.c_void_p),ctypes.POINTER(ctypes.c_int))(qp)
    binary=ctypes.CFUNCTYPE(ctypes.c_uint,ctypes.c_void_p,ctypes.c_int,ctypes.c_int,ctypes.c_void_p,ctypes.POINTER(ctypes.c_int))(bp)
    devices=(ctypes.c_void_p*16)(); count=ctypes.c_int()
    require(bool(query(16,devices,ctypes.byref(count))) and 0<=index<count.value<=16, 'EGL device missing')
    raw=(ctypes.c_ubyte*16)(); size=ctypes.c_int()
    require(bool(binary(devices[index],0x335C,16,raw,ctypes.byref(size))) and size.value==16, 'EGL device UUID unavailable')
    return dict(device_index=index,GPU_UUID='GPU-'+str(uuid.UUID(bytes=bytes(raw))),query='EGL_DEVICE_UUID_EXT')


def runtime(cfg):
    r=cfg['runtime']
    require(os.path.ismount('/data') and os.access(ROOT/'results',os.W_OK), 'persistent writable /data required')
    require(r['physical_gpu']==1 and r['GPU_UUID']==GPU_UUID, 'GPU1-only runtime')
    for key in ('CUDA_VISIBLE_DEVICES','MUJOCO_EGL_DEVICE_ID','MUJOCO_GL'):
        require(os.environ.get(key)==r[key], 'runtime environment differs: '+key)
    require(os.environ.get('CUBLAS_WORKSPACE_CONFIG')==':4096:8'
        and all(os.environ.get(k)=='1' for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']), 'deterministic runtime environment')
    for key,value in cfg['versions'].items():
        require(importlib.metadata.version(key)==value, 'runtime package differs: '+key)
    require(sys.version.split()[0]=='3.10.22', 'Python version differs')
    from experiments.run_libero_source_internal_spt_spi_diagnostic_v2 import idle_gpu
    gpu=idle_gpu(1)
    require(gpu['target_gpu'][1]==GPU_UUID, 'GPU1 UUID differs before CUDA initialization')
    import torch
    require(torch.cuda.is_available() and torch.cuda.device_count()==1
        and torch.cuda._get_nvml_device_index(0)==1, 'logical CUDA0 must map to physical GPU1')
    gpu.update(logical_CUDA_device='cuda:0',logical_CUDA_NVML_index=1,
        runtime_environment={k:os.environ[k] for k in ['CUDA_VISIBLE_DEVICES','MUJOCO_EGL_DEVICE_ID','MUJOCO_GL']}, EGL=egl_identity(0))
    check_gpu_receipt(gpu)
    torch.set_num_threads(1); torch.set_num_interop_threads(1); torch.use_deterministic_algorithms(True)
    torch.set_default_dtype(torch.float32)
    torch.backends.cudnn.benchmark=False; torch.backends.cudnn.deterministic=True
    torch.backends.cuda.matmul.allow_tf32=False; torch.backends.cudnn.allow_tf32=False
    return torch.device('cuda:0'),gpu


def verify_validation(items):
    require({Path(x['path']).resolve() for x in items}=={LOG/n for n in ['tests.log','tests.xml','verification.json']}, 'fixed GPU1 validation metadata only')
    for item in items: require(pin(item['path'])==item, 'GPU1 validation changed')
    tree=ET.parse(LOG/'tests.xml').getroot()
    suites=list(tree) if tree.tag=='testsuites' else [tree]
    require(sum(int(x.get('tests',0)) for x in suites)>=20 and all(int(x.get(k,0))==0 for x in suites for k in ['failures','errors','skipped']), 'GPU1 tests must pass')
    proof=json.loads((LOG/'verification.json').read_text())
    require(proof['tested_components']==[pin(ROOT/n) for n in CODE+[TEST,DOC]]
        and all(type(proof[k]) is int and proof[k]==0 for k in ['research_payload_reads','research_payload_SHA','real_updates','real_native_steps']), 'zero-payload GPU1 verification required')


def prepare(validation):
    require(not BINDING.exists(), 'GPU1 binding already exists; no refresh')
    original,lineage,old=parent.preflight()
    require(not OUTPUT.exists() and not Path(original['output']).exists(), 'no real evaluation has started; exclusive new output')
    verify_validation(validation)
    cfg=make_config(original)
    for path,value in [(CONFIG,cfg),(CONTRACT,make_contract(original,lineage)),(AUTH,authority())]: durable_json(path,value)
    files={str(Path(x['path']).relative_to(ROOT)) for x in old['code_dependencies']}
    files.update(CODE+[TEST,DOC]+[str(x.relative_to(ROOT)) for x in [CONFIG,CONTRACT,AUTH,parent.BINDING,parent.WHITELIST]])
    durable_json(WHITELIST,dict(version=1,phase='eval_gpu1_v2',files=sorted(files)))
    dependencies=parent.science.dependency_pins(WHITELIST,phase='eval_gpu1_v2')
    durable_json(BINDING,dict(status='bound_inner_horizon480_gpu1_v2_before_payload',
        config=pin(CONFIG),contract=pin(CONTRACT),authorization=pin(AUTH),lineage=pin(parent.LINEAGE),
        parent_evaluation_binding=pin(parent.BINDING),whitelist=pin(WHITELIST),code_dependencies=dependencies,
        validation=validation,research_payload_reads_before_binding=0,research_payload_SHA_before_binding=0))
    preflight(); return BINDING


def preflight(binding=BINDING):
    require(Path(binding).resolve()==BINDING,'only versioned GPU1 evaluation binding')
    original,lineage,old=parent.preflight()
    cfg=json.loads(CONFIG.read_text()); b=json.loads(BINDING.read_text())
    require(cfg==make_config(original) and json.loads(CONTRACT.read_text())==make_contract(original,lineage)
        and json.loads(AUTH.read_text())==authority(), 'GPU1 revision changed beyond device/output/version')
    require(b['status']=='bound_inner_horizon480_gpu1_v2_before_payload'
        and b['config']==pin(CONFIG) and b['contract']==pin(CONTRACT) and b['authorization']==pin(AUTH)
        and b['parent_evaluation_binding']==pin(parent.BINDING) and b['lineage']==pin(parent.LINEAGE)
        and b['whitelist']==pin(WHITELIST), 'GPU1 binding provenance changed')
    require(b['code_dependencies']==parent.science.dependency_pins(WHITELIST,phase='eval_gpu1_v2'), 'GPU1 dependency changed')
    require({(x['path'],x['sha256']) for x in old['code_dependencies']}<={(x['path'],x['sha256']) for x in b['code_dependencies']}, 'parent closure missing')
    require(b['research_payload_reads_before_binding']==b['research_payload_SHA_before_binding']==0, 'premature payload access')
    verify_validation(b['validation']); return cfg,lineage,b
