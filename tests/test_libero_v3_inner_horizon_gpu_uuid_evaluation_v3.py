"""UUID mapping and scoped adaptation; no real payload, GPU or environment."""
from copy import deepcopy
import json
import sys

import pytest

from experiments import libero_v3_inner_horizon_gpu_uuid_evaluation_v3 as e
from experiments import execute_libero_v3_inner_horizon_gpu_uuid_eval_v3 as driver
from test_libero_v3_inner_horizon_gpu1_evaluation_v2 import gpu
from test_libero_v3_source_abc_eval_recovery import human_only


@pytest.mark.parametrize('field',['valid','visible','UUID','physical','NVML','import','EGL','busy'])
def test_UUID_receipt(field):
    value=gpu();value['runtime_environment']['CUDA_VISIBLE_DEVICES']=e.GPU_UUID;value['robosuite_import_preflight']=True
    if field=='visible':value['runtime_environment']['CUDA_VISIBLE_DEVICES']='1'
    elif field=='UUID':value['target_gpu'][1]='wrong'
    elif field=='physical':value['target_gpu'][0]='0'
    elif field=='NVML':value['logical_CUDA_NVML_index']=0
    elif field=='import':value['robosuite_import_preflight']=False
    elif field=='EGL':value['EGL']['GPU_UUID']='wrong'
    elif field=='busy':value['compute_processes_before_run']=e.GPU_UUID+',9,busy'
    if field=='valid':e.check_gpu_receipt(value)
    else:
        with pytest.raises(ValueError):e.check_gpu_receipt(value)


@pytest.mark.parametrize('module',[driver.primary,driver.audit])
def test_scoped_adapter_restores_bound_module_on_failure(module):
    old,argv=module.e,sys.argv
    with pytest.raises(RuntimeError):
        with driver.adapted(module,e.BINDING):
            assert module.e is e and sys.argv[1:]==['--binding',str(e.BINDING)]
            raise RuntimeError('restore on all paths')
    assert module.e is old and sys.argv is argv


def test_matrix_and_gate_unchanged_and_metadata_only(tmp_path):
    with human_only(tmp_path) as denied:
        old=json.loads(e.previous.CONFIG.read_text());new=e.make_config(old);pins=e.evidence()
    assert denied==[] and len(pins)==3
    assert {k for k in old if old[k]!=new[k]}=={'version','runtime','output'}
    assert {k for k in old['runtime'] if old['runtime'][k]!=new['runtime'][k]}=={'CUDA_VISIBLE_DEVICES'}
    assert new['runtime']['CUDA_VISIBLE_DEVICES']==e.GPU_UUID
    assert new['native_steps_max']==146400 and e.parent.caps(new)['episodes']==480


def test_pipeline_never_retries_and_CPU_is_hidden(tmp_path,monkeypatch):
    cfg=dict(output=str(tmp_path/'outputs'),runtime=dict(closed_loop_wall_seconds_max=4800,RSS_limit_bytes=8*1024**3))
    monkeypatch.setattr(e,'preflight',lambda *_:(cfg,{},{}));calls=[]
    def launch(*a,**kw):calls.append((a,kw));raise RuntimeError('stop deliberately')
    monkeypatch.setattr(driver,'launch',launch)
    with pytest.raises(RuntimeError):driver.execute(e.BINDING,tmp_path/'logs')
    assert len(calls)==1 and calls[0][1]['environment']['CUDA_VISIBLE_DEVICES']==e.GPU_UUID
    assert driver.environment(True)['CUDA_VISIBLE_DEVICES']==''
    assert json.loads((tmp_path/'logs/stopped.json').read_text())['status']=='stopped_no_retry'
