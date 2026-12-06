"""Check the exact old/new boundary on invented payloads in fresh CPU workers."""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
import torch

from experiments import libero_v3_adam_reptile_heldout_recovery as r
from experiments.libero_formal_execution import Ledger
from test_libero_v3_source_abc_eval_recovery import Adapter, human_only, observation, profile, small_shapes


def test_frozen_continuation_budget():
    jobs = r.p.jobs()
    old, new = jobs[:r.HISTORICAL], jobs[r.HISTORICAL:]
    assert len(old) == 405 and len(new) == 135
    assert {row['probe_task'] for row in new} == {9}
    assert new[0]['episode_id'] == '9-2026120401-R_adam_reptile_context_free-25'
    caps = r.caps(dict(jobs=jobs))
    assert caps['native_steps'] == 41175 and caps['historical_sha'] == 405
    assert caps['models'] == 7 and caps['initial_reads'] == 1
    assert caps['optimizer_updates'] == caps['hdf5_reads'] == 0


def test_unfinished_or_reordered_matrix_rejected(tmp_path):
    jobs = r.p.jobs()[:r.HISTORICAL]
    with pytest.raises((ValueError, RuntimeError), match='exact journal coverage'):
        r.validate_rows([], jobs, tmp_path, {})
    with pytest.raises((ValueError, RuntimeError), match='identity and order'):
        r.validate_rows(list(reversed(jobs)), jobs, tmp_path, {})


def test_cross_process_reset_disagreement_stops():
    jobs = r.p.jobs()
    refs = {}
    r.correlate_reset(refs, jobs[0], {'rgb': 'old'})
    with pytest.raises((ValueError, RuntimeError), match='strict cross-process reset mismatch'):
        r.correlate_reset(refs, jobs[20], {'rgb': 'different'})


def fixture(root):
    old = root / 'old' / 'eval'
    new = root / 'new'
    checkpoints = root / 'checkpoints'
    old.mkdir(parents=True)
    new.mkdir()
    checkpoints.mkdir()
    setup = profile()
    bank = root / 'task9.pruned_init'
    states = np.arange(50*92, dtype=np.float64).reshape(50, 92)
    states[:20] = states[40:] = np.nan
    with bank.open('xb') as handle:
        torch.save(states, handle, pickle_protocol=2)
    cfg = dict(historical_output=str(old.parent), output=str(new), checkpoints=str(checkpoints),
        initial_banks={'9': {**r.p.pin(bank), 'size_bytes': bank.stat().st_size}},
        native_steps_max=41175, runtime={'closed_loop_wall_seconds_max': 4800})
    targets = []
    for ident in r.original.train.identities():
        task, seed, arm = ident
        model = setup['blank_policy'](seed, None)
        state = model.state_dict()
        full = r.e.tensor_hash(state)
        frozen = r.e.frozen_hash(model)
        identity = dict(probe=task, seed=seed, arm=arm)
        item = r.original.train.checkpoint(cfg, ident)
        torch.save(dict(identity=identity, updates=500, initial_hash=full, initial_frozen=frozen,
                        final_hash=full, state_dict=state, parameter_names=['head']), item)
        targets.append(dict(**identity, checkpoint=r.p.pin(item), updates=500, initial_hash=full, frozen=frozen))
    lineage = dict(targets=targets, jobs=r.p.jobs())
    indexed = r.target_map(lineage)
    for job in lineage['jobs'][:r.HISTORICAL]:
        obs = observation(job['probe_task'], job['initial_state_index']-r.p.ROWS[0])
        summary = r.e.base.observation_summary(obs)
        arrays = {key: np.repeat(value[None], 301, axis=0) for key, value in obs.items()}
        arrays.update(actions=np.zeros((300, 7), np.float32), rewards=np.zeros(300, np.float64),
                      terminated=np.zeros(300, bool), truncated=np.arange(300) == 299)
        item = old / (job['episode_id'] + '.npz')
        np.savez_compressed(item, **arrays)
        r.e.append_journal(old / 'episodes.jsonl', dict(**job, success=False, reset=summary, terminal=summary,
            reset_zero_steps=5, terminal_step=300, observation_sequence_sha256=r.e.json_hash([summary]*301),
            checkpoint=indexed[r.identity(job)]['checkpoint'], archive=r.p.pin(item)))
    r.e.durable_json(root / 'fixtures.json', dict(cfg=cfg, lineage=lineage))


def worker(root, stage):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    assert os.environ['CUDA_VISIBLE_DEVICES'] == ''
    with human_only(root) as denied, small_shapes():
        if stage == 'primary':
            fixture(root)
        data = r.p.read(root / 'fixtures.json')
        cfg, lineage = data['cfg'], data['lineage']
        old_journal = Path(cfg['historical_output']) / 'eval' / 'episodes.jsonl'
        historical = [json.loads(line) for line in old_journal.read_text().splitlines()]
        gate = r.PayloadGate(cfg, lineage, historical, audit=stage == 'audit')
        if stage == 'primary':
            ledger = Ledger(r.caps(lineage), seconds=4800)
            with gate.installed():
                raw = r.run_core(cfg, lineage, historical, profile(), gate=gate, ledger=ledger,
                    device=torch.device('cpu'), initial_loader=lambda task: r.original.load_bank(cfg, gate, task),
                    adapter_factory=Adapter)
            assert raw['ledger']['counts']['native_steps']['completed'] == 41175
            r.e.durable_json(root / 'primary.json', dict(pid=os.getpid(), old_journal=r.p.pin(old_journal)))
        else:
            primary = r.p.read(root / 'primary.json')
            assert primary['pid'] != os.getpid() and primary['old_journal'] == r.p.pin(old_journal)
            raw = r.p.read(Path(cfg['output']) / 'eval/evaluation.json')
            with gate.installed(), torch.no_grad(), r.original.zero_update_guard():
                report = r.audit_core(cfg, lineage, historical, raw, gate=gate, profile=profile(),
                                      old_native_steps=405*305)
            r.e.durable_json(root / 'audit.json', dict(**report, pid=os.getpid(), primary_pid=primary['pid'],
                 real_native_steps=0, original_payload_reads=len(denied)))
        assert not denied and not gate.denials


def test_full_synthetic_recovery_and_fresh_audit(tmp_path):
    root = tmp_path / 'synthetic'
    root.mkdir()
    env = {**os.environ, 'CUDA_VISIBLE_DEVICES': '', 'PYTHONPATH': str(r.p.ROOT)}
    for stage in ('primary', 'audit'):
        subprocess.run([sys.executable, str(Path(__file__).resolve()), str(root), stage],
                       env=env, check=True, timeout=180)
    report = r.p.read(root / 'audit.json')
    assert report['status'] == r.AUDIT_STATUS and report['episodes'] == 540
    assert report['retained_native_steps'] == 164700
    assert report['new_native_steps'] == 41175 and report['audit_reads']['counts']['archives']['completed'] == 540
    assert not report['decision']['retest_authorized'] and not report['qualification_authorized']
    if proof := os.environ.get('LIBERO_RECOVERY_SYNTHETIC_PROOF'):
        r.e.durable_json(Path(proof), report)


if __name__ == '__main__':
    worker(Path(sys.argv[1]), sys.argv[2])
