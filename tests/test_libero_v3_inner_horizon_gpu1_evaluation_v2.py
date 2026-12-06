"""Device-only revision and CPU audit refusal; no genuine payload or CUDA."""
from copy import deepcopy
import json
import os

import pytest

from experiments import libero_v3_inner_horizon_gpu1_evaluation_v2 as e
from experiments import audit_libero_v3_inner_horizon_gpu1_eval_v2 as audit
from experiments import execute_libero_v3_inner_horizon_gpu1_eval_v2 as driver
from test_libero_v3_source_abc_eval_recovery import human_only


def gpu():
    return dict(target_gpu=['1',e.GPU_UUID,'NVIDIA GeForce RTX 4090','1','0'],compute_processes_before_run='',
        logical_CUDA_device='cuda:0',logical_CUDA_NVML_index=1,
        runtime_environment=dict(CUDA_VISIBLE_DEVICES='1',MUJOCO_EGL_DEVICE_ID='0',MUJOCO_GL='egl'),
        EGL=dict(device_index=0,GPU_UUID=e.GPU_UUID,query='EGL_DEVICE_UUID_EXT'))


@pytest.mark.parametrize('field',['valid','physical','uuid','memory','utilization','process','logical','nvml','visible','egl_index','egl_uuid'])
def test_device_admission(field):
    value=gpu()
    if field=='physical':value['target_gpu'][0]='0'
    elif field=='uuid':value['target_gpu'][1]='wrong'
    elif field=='memory':value['target_gpu'][3]='513'
    elif field=='utilization':value['target_gpu'][4]='6'
    elif field=='process':value['compute_processes_before_run']=e.GPU_UUID+',1,busy'
    elif field=='logical':value['logical_CUDA_device']='cuda:1'
    elif field=='nvml':value['logical_CUDA_NVML_index']=0
    elif field=='visible':value['runtime_environment']['CUDA_VISIBLE_DEVICES']='0'
    elif field=='egl_index':value['EGL']['device_index']=1
    elif field=='egl_uuid':value['EGL']['GPU_UUID']='wrong'
    if field=='valid':e.check_gpu_receipt(value)
    else:
        with pytest.raises(ValueError):e.check_gpu_receipt(value)


def test_configuration_only_revises_device_output_version(tmp_path):
    with human_only(tmp_path) as denied:
        original=json.loads(e.parent.CONFIG.read_text());revised=e.make_config(original)
    assert denied==[]
    assert {k for k in original if original[k]!=revised[k]}=={'version','runtime','output'}
    assert {k for k in original['runtime'] if original['runtime'][k]!=revised['runtime'][k]}=={'physical_gpu','GPU_UUID','CUDA_VISIBLE_DEVICES'}
    assert revised['runtime']['MUJOCO_EGL_DEVICE_ID']=='0'
    for field in ['arms','seeds','closed_loop','continuation','initial_banks','native_steps_max','policy']:
        assert revised[field]==original[field]
    assert revised['native_steps_max']==146400 and e.parent.caps(revised)['episodes']==480


def process(monkeypatch):
    monkeypatch.setattr(e,'pin',lambda p:dict(path=str(p),sha256='0'*64))
    return dict(GPU=gpu(),pid=os.getpid()+100,binding=e.pin(e.BINDING),config=e.pin(e.CONFIG),lineage=e.pin(e.parent.LINEAGE),
        contract=e.pin(e.CONTRACT),parent_evaluation_binding=e.pin(e.parent.BINDING),device='cuda:0',dtype='float32',
        deterministic=True,matmul_TF32=False,cudnn_TF32=False,torch_threads=1,interop_threads=1,
        CUBLAS_WORKSPACE_CONFIG=':4096:8',CPU_thread_environment={k:'1' for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']})


@pytest.mark.parametrize('field',['valid','pid','binding','config','lineage','contract','parent_evaluation_binding','device','dtype','deterministic','matmul_TF32','cudnn_TF32','torch_threads','interop_threads','CUBLAS_WORKSPACE_CONFIG','CPU_thread_environment'])
def test_independent_CPU_process_provenance(field,monkeypatch):
    value=process(monkeypatch)
    if field=='valid':audit.verify_process(value,e.BINDING);return
    value[field]=os.getpid() if field=='pid' else 'invalid'
    with pytest.raises(ValueError):audit.verify_process(value,e.BINDING)


def test_driver_has_no_retry_and_audit_hides_CUDA(tmp_path,monkeypatch):
    cfg=dict(output=str(tmp_path/'output'),runtime=dict(closed_loop_wall_seconds_max=4800,RSS_limit_bytes=8*1024**3))
    monkeypatch.setattr(e,'preflight',lambda *_:(cfg,{},{}));calls=[]
    def launch(*args,**kwargs):calls.append((args,kwargs));raise RuntimeError('stop deliberately')
    monkeypatch.setattr(driver,'launch',launch)
    with pytest.raises(RuntimeError,match='deliberately'):driver.execute(e.BINDING,tmp_path/'logs')
    assert len(calls)==1 and (tmp_path/'logs/stopped.json').exists()
    assert calls[0][1]['seconds']==4800 and calls[0][1]['environment']['CUDA_VISIBLE_DEVICES']=='1'
    assert driver.execution_environment(True)['CUDA_VISIBLE_DEVICES']==''
    assert driver.execution_environment(False)['MUJOCO_EGL_DEVICE_ID']=='0'


def test_real_binary_reads_refused_during_parent_binding_validation(tmp_path):
    with human_only(tmp_path) as denied:
        original,lineage,b=e.parent.preflight()
    assert denied==[] and len(lineage['targets'])==24 and len(lineage['jobs'])==480
    assert len(b['code_dependencies'])==158
    assert original['output']!=str(e.OUTPUT)
