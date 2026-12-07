"""Exact source envelope, selective held-out reads, and independent CPU workers."""
from __future__ import annotations

import hashlib
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from experiments import libero_v3_cprime_matched_protocol as p
from experiments import run_libero_v3_cprime_matched as run


def test_schedule_prefix_and_frozen_budget():
    sizes={f'{task}:{role}':7+task for task in p.SOURCES for role in p.val.ROLES}
    plan=p.source_schedule(p.SEEDS[0],sizes)
    assert len(plan)==2000 and plan[:200]==p.val.schedule(p.SEEDS[0],sizes)
    assert p.train_caps()['source_backward']==60000 and p.train_caps()['target_updates']==7500
    assert len(p.jobs())==300 and p.eval_caps()['native_steps']==91500
    assert sum(j['probe_task'] in p.val.TASKS for j in p.jobs())==120
    assert {j['initial_state_index'] for j in p.jobs() if j['probe_task'] in p.held.TASKS}==set(range(20,40))


def test_admission_waits_for_all_prefixes_and_endpoints(tmp_path):
    cfg={'checkpoints':str(tmp_path)}
    access=run.Admission(cfg)
    with pytest.raises(ValueError,match='candidate support sealed'):
        access.admit(5,'meta_support')
    seed=p.SEEDS[0]
    with pytest.raises(ValueError,match='step200'):
        access.match(seed,'wrong','known')
    access.match(seed,'known','known')
    item={'path':str(p.checkpoint(cfg,(seed,p.ARMS[0])))}
    with pytest.raises(ValueError,match='all three prefix'):
        access.complete_source(seed,item)
    for s in p.SEEDS[1:]:
        access.match(s,'known','known')
    for s in p.SEEDS:
        access.complete_source(s,{'path':str(p.checkpoint(cfg,(s,p.ARMS[0])))})
    with pytest.raises(ValueError,match='candidate support sealed'):
        access.admit(5,'meta_query')
    access.admit(5,'meta_support')


def test_strict_reader_never_reads_other_byte_ranges(tmp_path,monkeypatch):
    path=tmp_path/'bank.pruned_init'
    prefix=b'private-prefix'
    values=np.arange(20*92,dtype='<f8').reshape(20,92)
    encoded=values.tobytes().decode('latin-1').encode('utf-8')
    path.write_bytes(prefix+encoded+b'private-suffix')
    bank=dict(path=str(path),sha256='declared',size_bytes=path.stat().st_size)
    receipt=dict(selected_offset=len(prefix),selected_utf8_bytes=len(encoded),bank_sha256_declared='declared',
                 selected_row_sha256={str(i+20):hashlib.sha256(v.tobytes()).hexdigest() for i,v in enumerate(values)})
    original=Path.open
    calls=[]

    class Observed:
        def __enter__(self):
            self.handle=original(path,'rb',buffering=0)
            return self
        def __exit__(self,*args):
            self.handle.close()
        def seek(self,start):
            self.handle.seek(start)
        def read(self,length):
            calls.append((self.handle.tell(),length))
            assert calls==[(len(prefix),len(encoded))]
            return self.handle.read(length)

    def open_path(self,*args,**kwargs):
        assert self==path and args==('rb',) and kwargs=={'buffering':0}
        return Observed()

    monkeypatch.setattr(Path,'open',open_path)
    selected,proof=run.read_selected_heldout(bank,receipt,p.held.ROWS)
    assert np.array_equal(selected,values) and calls==[(len(prefix),len(encoded))]
    assert proof['skipped_utf8_bytes']==0 and not proof['checksum_reads_entire_container_bytes']


def test_full_cpu_flow(tmp_path):
    root=tmp_path/'matched'
    env={**os.environ,'CUDA_VISIBLE_DEVICES':'','OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1'}
    for stage in ('train','train-audit','eval','eval-audit'):
        subprocess.run([sys.executable,'-m','experiments.libero_v3_cprime_matched_synthetic',str(root),stage],
                       cwd=p.ROOT,env=env,check=True,timeout=300)
    train=p.held.read(root/'train-audit.json')
    evaluate=p.held.read(root/'eval-audit.json')
    assert train['status']==p.TRAIN_AUDIT and len(train['prefix_matches'])==3
    assert train['actual_operations']['source_outer']==6000 and train['actual_operations']['target_updates']==7500
    assert evaluate['status']==p.EVAL_AUDIT and evaluate['actual_operations']['native_steps']==91500
    assert evaluate['archived_resets_verified']==300
    for proof in (train,evaluate):
        assert proof['original_payload_reads']==proof['real_native_steps']==0 and proof['pid']!=proof['primary_pid']
    if path:=os.environ.get('LIBERO_CPRIME_MATCHED_SYNTHETIC_PROOF'):
        run.base.durable_json(Path(path),dict(train=train,evaluate=evaluate))
