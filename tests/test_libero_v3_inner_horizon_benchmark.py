"""CPU metadata-only tests for blank-model timing device admission."""
from __future__ import annotations

import pytest

from experiments import benchmark_libero_v3_inner_horizon_synthetic as b
from experiments import libero_v3_inner_horizon_protocol as p
from experiments.libero_v3_inner_horizon_synthetic import zero_payload_guard


@pytest.fixture(autouse=True)
def no_payloads():
    with zero_payload_guard():
        yield


def device(monkeypatch, *, memory=15, utilization=0, uuid=None, processes='', visible='0'):
    wanted = p.make_science()['runtime']['GPU_UUID']
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES',visible)
    def query(args,**kwargs):
        if '--query-compute-apps=gpu_uuid,pid' in args:
            return processes
        return f'0, {uuid or wanted}, {memory}, {utilization}\n1, GPU-other, 0, 0\n'
    monkeypatch.setattr(b.subprocess,'check_output',query)
    return wanted


@pytest.mark.parametrize('memory,utilization',[(0,0),(512,5),(15,0)])
def test_gpu0_idle_exact_boundaries(monkeypatch,memory,utilization):
    expected=device(monkeypatch,memory=memory,utilization=utilization)
    got=b.gpu_preflight()
    assert got['physical_gpu']==0 and got['uuid']==expected
    assert got['idle_memory_MiB']==memory


@pytest.mark.parametrize('kwargs',[
    {'memory':513},{'utilization':6},{'uuid':'GPU-changed'},
    {'visible':'1'},{'visible':''},{'visible':'0,1'},
])
def test_wrong_or_busy_device_rejected(monkeypatch,kwargs):
    device(monkeypatch,**kwargs)
    with pytest.raises(PermissionError):
        b.gpu_preflight()


def test_active_compute_on_target_gpu_rejected(monkeypatch):
    expected=p.make_science()['runtime']['GPU_UUID']
    device(monkeypatch,processes=f'{expected}, 12345\n')
    with pytest.raises(PermissionError):
        b.gpu_preflight()


def test_other_gpu_process_does_not_claim_gpu0_busy(monkeypatch):
    device(monkeypatch,processes='GPU-other, 12345\n')
    assert b.gpu_preflight()['physical_gpu']==0


def test_no_automatic_gpu_switch_or_dataset_output():
    with pytest.raises(ValueError):
        b.benchmark('cuda:1',p.ROOT/'logs/inner-horizon-unit-never-written.json')
    with pytest.raises(PermissionError):
        b.benchmark('cpu',p.ROOT/'results/inner-horizon-unit-never-written.json')
