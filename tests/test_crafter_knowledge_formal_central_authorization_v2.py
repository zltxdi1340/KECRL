"""Supplementary staged grants; genuine role generation/execution denied in tests."""
from copy import deepcopy
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from experiments import crafter_knowledge_formal_central_authorization_v2 as c


def fixture():
    binding=c.m.load(c.SYNTHETIC/'synthetic-binding.json');binding.update(backend='native',status='central_signed_formal_binding',formal_scientific_freeze=True,execution_binding_complete=True)
    seal=dict(schema_version=c.r.VERSION,phase='knowledge',binding_sha256=c.fingerprint(binding),prerequisite_sha256=None,
        roots={str(seed):dict(receipt_sha256='0'*64,shard=index%4,status='sealed') for index,seed in enumerate(c.m.ROOT_SEEDS)})
    report=dict(status='passed_independent_knowledge_only_integrity_audit',backend='native',binding_sha256=c.fingerprint(binding),
        knowledge_seal_sha256=c.fingerprint(seal),observed_roots=30,shard_counts=[8,8,7,7],final_role_payload_reads=0,efficacy_evaluated=False,
        roots=[dict(root_seed=seed,receipt_sha256='0'*64) for seed in c.m.ROOT_SEEDS])
    return binding,seal,report


@pytest.mark.parametrize('condition',['valid','synthetic','wrong_binding','wrong_seal','missing_root','fault','efficacy','final_read','wrong_report_SHA','wrong_root_receipt'])
def test_final_release_depends_on_integrity_and_complete_seal(condition):
    binding,seal,report=fixture()
    if condition=='synthetic':report['backend']='synthetic'
    elif condition=='wrong_binding':report['binding_sha256']='f'*64
    elif condition=='wrong_seal':report['knowledge_seal_sha256']='f'*64
    elif condition=='missing_root':report['observed_roots']=29
    elif condition=='fault':seal['roots'][str(c.m.ROOT_SEEDS[0])]['status']='technical_fault';report['knowledge_seal_sha256']=c.fingerprint(seal)
    elif condition=='efficacy':report['efficacy_evaluated']=True
    elif condition=='final_read':report['final_role_payload_reads']=1
    elif condition=='wrong_root_receipt':report['roots'][0]['receipt_sha256']='f'*64
    expected='f'*64 if condition=='wrong_report_SHA' else c.fingerprint(report)
    if condition=='valid':
        permits=c.final_release_gate(report,expected,seal,c.fingerprint(seal),binding)
        assert len(permits)==4 and all(p['roles']==['final_downstream'] for p in permits)
    else:
        with pytest.raises(PermissionError):c.final_release_gate(report,expected,seal,c.fingerprint(seal),binding)


@pytest.mark.parametrize('shard',range(4))
def test_knowledge_permits_never_include_final(shard):
    binding,_,_=fixture();permit=c.m.ticket(binding,'knowledge',shard)
    assert permit['roles']==list(c.m.ROLES[:3]) and permit['seal_sha256'] is None


def test_stage_audit_read_guard_blocks_real_final_before_open(tmp_path):
    vault=type('Vault',(),dict(directory=tmp_path/'manifests'))()
    path=vault.directory/'1/final_downstream.json';path.parent.mkdir(parents=True);path.write_text('sealed')
    with c.knowledge_reads_only(vault,tmp_path/'run'):
        with pytest.raises(PermissionError):path.read_text()
        with pytest.raises(PermissionError):(tmp_path/'run/final/1/tasks.json').read_bytes()


def test_constructor_guard_restores_without_instantiating():
    old=c.r._NativeTaskRoom.__init__
    with c.no_native_execution():
        with pytest.raises(PermissionError):c.r._NativeTaskRoom(None,None,None)
    assert c.r._NativeTaskRoom.__init__ is old


def test_statistical_contract_boundary_and_Holm_order():
    assert c.a._two_sided_p_df29(0)==pytest.approx(1,abs=1e-12)
    assert c.a._two_sided_p_df29(c.a.T_CRITICAL_29)==pytest.approx(.05,abs=1e-10)
    source={k:dict(p=v) for k,v in [('a',.01),('b',.04),('c',None)]}
    out=c.a.holm(source,gate=True)
    assert out['a']['holm_p']==pytest.approx(.03) and out['b']['holm_p']==pytest.approx(.08)
    assert out['a']['confirmatory_rejection'] and not out['b']['confirmatory_rejection']


def test_fresh_process_replays30_knowledge_roots_without_reading_final(tmp_path):
    destination=Path(os.environ.get('KECRL_CRAFTER_KNOWLEDGE_AUDIT_PROOF',str(tmp_path/'knowledge-only-audit.json')))
    result=subprocess.run([sys.executable,'-m','experiments.crafter_knowledge_formal_central_authorization_v2',
        '--stage','knowledge-audit','--synthetic-check','--output',str(destination)],cwd=c.ROOT,
        env={**os.environ,'CUDA_VISIBLE_DEVICES':'','OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1'},
        stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,timeout=300)
    assert result.returncode==0,result.stdout[-5000:]
    report=c.m.load(destination)
    assert report['pid']!=os.getpid() and report['observed_roots']==30
    assert report['shard_counts']==[8,8,7,7] and report['actual_cost_counts']['env_step']<=113880
    assert report['final_role_payload_reads']==report['native_env_constructions']==report['native_env_steps']==0
    assert report['efficacy_evaluated'] is False and 'analysis' not in report
