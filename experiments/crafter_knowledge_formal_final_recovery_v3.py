"""One explicit final-stage recovery on the frozen Crafter v2 worker."""
from __future__ import annotations

import argparse
from collections import Counter
import json
import os
from pathlib import Path
import runpy
import signal
import subprocess
import sys
import time

from experiments import crafter_knowledge_formal_central_authorization_v2 as central
from experiments import crafter_knowledge_formal_manifests_v2 as manifests
from experiments import run_crafter_knowledge_formal_v2 as runner
from experiments.audit_and_score_crafter_formal_v2 import _verify_index
from experiments.libero_process_watchdog_v2 import _terminate
from src.knowledge.evidence_v2 import fingerprint

ROOT = central.ROOT
OUTPUT = central.NATIVE / 'run-recovery-v3'
PARENT = ROOT / 'configs/crafter_knowledge_formal_final_stage_registry_v2.json'
BINDING = ROOT / 'configs/crafter_knowledge_formal_final_recovery_binding_v3.json'
INCIDENT = central.NATIVE / 'final-stage-interruption-v2.json'
PREFLIGHT = ROOT / 'logs/crafter-knowledge-formal-final-recovery-preflight-20261205-v2'
LOG = ROOT / 'logs/crafter-knowledge-formal-final-recovery-run-v3'
PARENT_SHA = '5d342aae0816915f04c9f54fed09b7ff5d30d32114c943055859736e115a7168'
INCIDENT_SHA = '99eaeb40c7e6d108c3b233e527d0b30d737a388cd13525659422b542c0ffa607'
KNOWLEDGE_SHA = 'c906c72b90f1847d431021c404dc892618861ae3043d5afb01c6f012d7b86003'
ROLE = 'final_downstream'
ROOT_CAP = dict(env_step=780, construct=60, reset=60, controlled_rebuild=60, clone=0, probe=0)
CAP = {k: 30*v for k, v in ROOT_CAP.items()}
OLD_ATTEMPTS = dict(env_step=227, construct=28, reset=28, controlled_rebuild=28)
OLD_CONFIRMED = {**OLD_ATTEMPTS, 'env_step': 225}
OLD_WALL_RESERVE = 130
require, pin, load = central.require, central.pin, manifests.load


def combined_cost(source, recovery):
    require(set(recovery) <= set(CAP) and all(type(v) is int and 0 <= v <= CAP[k]
            for k, v in recovery.items()), 'recovery total budget exceeded')
    final = Counter(OLD_ATTEMPTS)
    final.update(recovery)
    overall = Counter(source)
    overall.update(final)
    require(overall['env_step'] <= 137280 and overall['reset'] <= 10798,
            'combined operational budget exceeded')
    return dict(final), dict(overall)


def check_snapshot(stage_root, seal, *, verify_all):
    require(pin(stage_root/'knowledge-seal.json')['sha256'] == KNOWLEDGE_SHA, 'copied seal bytes differ')
    refs = []
    for root in manifests.ROOT_SEEDS:
        folder, receipt, index = runner._own_receipt(stage_root, 'knowledge', root, seal['roots'][str(root)])
        require(receipt['status'] == 'sealed' and receipt['parameter_updates'] == 0
                and 0 < receipt['active_wall_seconds'] < 1200, 'invalid knowledge receipt')
        require(pin(folder/'primary.json')['sha256'] == index['primary.json'], 'frozen policy view drift')
        if verify_all:
            _verify_index(folder, index)
        refs.append(dict(root=root, active_wall_seconds=receipt['active_wall_seconds'],
                         index_entries=len(index), receipt_sha256=seal['roots'][str(root)]['receipt_sha256'],
                         primary_sha256=index['primary.json']))
    require(sum(x['index_entries'] for x in refs) == 108750, 'knowledge index coverage')
    return refs


def definition(*, verify_all=False):
    runner.check_runtime()
    require(os.path.ismount('/data') and os.access(OUTPUT, os.W_OK)
            and OUTPUT.resolve(strict=True) == OUTPUT, 'fresh persistent /data output required')
    require(pin(PARENT)['sha256'] == PARENT_SHA and pin(INCIDENT)['sha256'] == INCIDENT_SHA,
            'original decision or interruption evidence drift')
    incident, prior = load(INCIDENT), load(PARENT)
    fields = ('execution_binding','manifest_commitments','source_closure','knowledge_seal',
              'science_freeze','independent_knowledge_audit','knowledge_artifact_inventory')
    for name in fields:
        require(pin(prior[name]['path']) == prior[name], 'old binding component drift '+name)
    for field in ('launch','monitor_script','progress'):
        require(pin(incident[field]['path']) == incident[field], 'interruption process evidence drift')
    require(incident['registry'] == pin(PARENT) and incident['knowledge_seal'] == prior['knowledge_seal']
            and incident['knowledge_seal']['sha256'] == KNOWLEDGE_SHA and incident['started_roots'] == 4
            and incident['missing_terminal_receipts'] == 30 and incident['parameter_updates'] == 0
            and incident['final_seal'] is None and incident['score_started'] is False,
            'expected interrupted run differs')
    prepared = central.checked_sources()
    science = load(prior['science_freeze']['path'])
    for name, sha in science['central_supplement_sources'].items():
        require(pin(name)['sha256'] == sha, 'old supplemental source drift')
    require(prepared['runtime'] == prior['worker_runtime']
            and sys.executable == prepared['runtime']['python']
            and pin(sys.executable)['sha256'] == prepared['runtime']['interpreter_sha256'],
            'frozen native runtime differs')
    require(not (central.RUN_OUTPUT/'final-seal.json').exists(), 'original interrupted run obtained a seal')
    require({x.name for x in (central.RUN_OUTPUT/'final').iterdir()}
            == {str(r['root_seed']) for r in incident['roots'] if r['directory_present']},
            'original final directory has changed')
    require(ROOT_CAP['env_step'] == 4*runner.STEP_CAPS[ROLE]
            and ROOT_CAP['reset'] == 4*runner.EPISODE_CAPS[ROLE]
            and CAP['env_step'] == science['final_env_step_cap']
            and science['root_active_wall_seconds_cap'] == 1200, 'frozen final budget changed')
    reader_path = PREFLIGHT/'read_ledger_v2.py'
    reader_pin = pin(reader_path)
    reader = runpy.run_path(str(reader_path))
    with central.no_native_execution():
        ledger = reader['verify_interruption'](central.RUN_OUTPUT/'final', INCIDENT)
        require(reader['self_test']() == 6 and ledger['counts_began'] == OLD_ATTEMPTS
                and ledger['counts_completed'] == OLD_CONFIRMED
                and sum(x['files_verified'] for x in ledger['roots']) == 240, 'interrupt ledger differs')
        prior_binding = load(prior['execution_binding']['path'])
        vault = manifests.RoleVault(Path(prior['manifest_commitments']['path']).parent,
                                    binding=prior_binding, expected_binding_sha256=prior['execution_binding']['sha256'],
                                    prepared=prepared)
        seal = load(prior['knowledge_seal']['path'])
        known_audit = load(prior['independent_knowledge_audit']['path'])
        tickets = central.final_release_gate(known_audit, prior['independent_knowledge_audit']['sha256'],
                                            seal, KNOWLEDGE_SHA, prior_binding)
        with central.knowledge_reads_only(vault, OUTPUT):
            original = check_snapshot(central.RUN_OUTPUT, seal, verify_all=False)
            copied = check_snapshot(OUTPUT, seal, verify_all=verify_all)
        require(original == copied, 'knowledge snapshots differ')
    require(prior['worker_root_counts'] == [8,8,7,7] and prior['score_permit'] is None
            and prior['stage_one_cost_counts']['env_step'] == 93600
            and prior['stage_one_cost_counts']['reset'] == 8970, 'frozen budget or phase differs')
    refs = []
    for shard, ticket in enumerate(tickets):
        grant = prior['final_permits'][shard]
        require(pin(grant['path'])['sha256'] == grant['sha256'] == fingerprint(ticket),
                'old final ticket drift')
        path = ROOT/f'configs/crafter_knowledge_formal_final_recovery_permit_shard{shard}_v3.json'
        refs.append(dict(path=str(path), sha256=fingerprint(ticket),
                         shard=shard, roots=runner._roots_for(vault,shard)))
    old_roots = [dict(root=x['root_seed'], attempts=dict(x['counts_began']),
                      confirmed=dict(x['counts_completed']), max_reserved_wall_seconds=OLD_WALL_RESERVE)
                 for x in ledger['roots']]
    final_max, overall_max = combined_cost(prior['stage_one_cost_counts'], CAP)
    receipt = dict(status='bound_once_before_final_recovery', version=3,
        output=str(OUTPUT), parent_final_registry=pin(PARENT), interruption=pin(INCIDENT),
        interruption_reader=reader_pin, recovery_executable=pin(__file__),
        watchdog=pin(ROOT/'experiments/libero_process_watchdog_v2.py'),
        **{k:prior[k] for k in fields}, copied_knowledge_seal=pin(OUTPUT/'knowledge-seal.json'),
        knowledge_roots=copied, final_permits=refs, root_counts=[8,8,7,7], prior_terminal_receipts=0,
        original_partial_results_included=False, same_roots=True,
        final_scientific_cap=CAP, interrupted_attempts=OLD_ATTEMPTS,
        interrupted_confirmed=OLD_CONFIRMED, interrupted_roots=old_roots,
        interrupted_cost_in_operational_accounting=True,
        final_operational_max=final_max, combined_operational_max=overall_max,
        root_scientific_wall_seconds=1200, interrupted_wall_accounting_reserve_seconds=OLD_WALL_RESERVE,
        worker_environment=prior['worker_environment'], runtime=prepared['runtime'],
        score_permit=None, auto_retry=False, knowledge_rerun=False, root_replacement=False)
    return receipt, tickets


def prepare():
    bound, tickets = definition(verify_all=True)
    paths = [Path(row['path']) for row in bound['final_permits']]
    require(not any(p.exists() or p.is_symlink() for p in [BINDING,*paths,OUTPUT/'final',
            OUTPUT/'final-seal.json',OUTPUT/'recovery-started.json']), 'recovery signing paths already used')
    for path,ticket in zip(paths,tickets):
        central.write_json(path,ticket)
    central.write_json(BINDING,bound)
    return pin(BINDING)


def validate(binding_sha):
    require(pin(BINDING)['sha256'] == binding_sha, 'independent recovery binding SHA required')
    expected,_ = definition()
    require(load(BINDING) == expected and all(pin(x['path'])['sha256'] == x['sha256']
            for x in expected['final_permits']), 'recovery binding or permit drift')
    return expected


def command(spec, bound):
    return [sys.executable,'-m','experiments.run_crafter_knowledge_formal_v2',
        '--manifests',str(Path(bound['manifest_commitments']['path']).parent),
        '--closure',bound['source_closure']['path'],'--binding',bound['execution_binding']['path'],
        '--expected-binding-sha256',bound['execution_binding']['sha256'],
        '--output',bound['output'],'--expected-knowledge-seal-sha256',bound['knowledge_seal']['sha256'],
        '--phase','final','--shard',str(spec['shard']),'--permit',spec['path'],
        '--expected-permit-sha256',spec['sha256']]


def finish(bound, exits, elapsed):
    require(len(exits)==4 and exits==[0,0,0,0], 'recovery shard failed, preserve outputs')
    rows, costs = [], Counter()
    for prior in bound['knowledge_roots']:
        root = prior['root']
        folder = OUTPUT/'final'/str(root)
        row = load(folder/'receipt.json')
        shard = row['shard']
        require(row['root_seed']==root and row['phase']=='final' and row['backend']=='native'
                and root in bound['final_permits'][shard]['roots'] and row['status'] in {'sealed','technical_fault'}
                and row['binding_sha256']==bound['execution_binding']['sha256']
                and row['permit_sha256']==bound['final_permits'][shard]['sha256']
                and row['prerequisite_sha256']==KNOWLEDGE_SHA and row['parameter_updates']==0
                and pin(folder/'index.json')['sha256']==row['artifact_index_sha256'],
                'root final receipt differs')
        root_cost = Counter()
        for name, book in row['counts'].items():
            require(name.startswith(ROLE+'/'), 'non-final ledger in recovery')
            root_cost.update(book)
        require(set(root_cost)<=set(ROOT_CAP) and all(type(v) is int and 0<=v<=ROOT_CAP[k]
                for k,v in root_cost.items()), 'root recovery cap exceeded')
        total_wall = prior['active_wall_seconds'] + row['active_wall_seconds']
        # Cleanup and the receipt are included in elapsed. A genuine time
        # exhaustion is kept as a terminal technical fault.
        require(row['status'] == 'technical_fault' or total_wall<=1200,'sealed root exceeds 1200 seconds')
        costs.update(root_cost)
        interrupted = next((x for x in bound['interrupted_roots'] if x['root']==root), None)
        rows.append(dict(root=root,shard=shard,status=row['status'],counts=dict(root_cost),
                         active_wall_seconds=row['active_wall_seconds'],scientific_cumulative_wall_seconds=total_wall,
                         interrupted_wall_accounting_reserve_seconds=OLD_WALL_RESERVE if interrupted else 0,
                         receipt=pin(folder/'receipt.json')))
    source = load(bound['independent_knowledge_audit']['path'])['actual_cost_counts']
    final, combined = combined_cost(source,costs)
    _, digest = runner.seal_stage(OUTPUT,load(bound['execution_binding']['path']),'final',
                                 knowledge_seal_sha256=KNOWLEDGE_SHA)
    require(pin(OUTPUT/'final-seal.json')['sha256']==digest, 'written final seal differs')
    result=dict(status='recovered_final_sealed_pending_central_score_permit', binding=pin(BINDING),
        exits=exits, roots=rows, elapsed_seconds=elapsed,new_final_counts=dict(costs),
        interrupted_attempts=OLD_ATTEMPTS, interrupted_confirmed=OLD_CONFIRMED,
        final_operational_counts=final, combined_operational_counts=combined,
        technical_fault_roots=[r['root'] for r in rows if r['status']=='technical_fault'],
        final_seal=pin(OUTPUT/'final-seal.json'), score_permit=None, score_invocations=0)
    central.write_json(OUTPUT/'recovery-completion.json',result)
    return result


def check_fresh():
    require(not any(p.exists() or p.is_symlink() for p in
            (OUTPUT/'final', OUTPUT/'final-seal.json', OUTPUT/'recovery-started.json',LOG)),
            'recovery has already been attempted')


def execute(binding_sha):
    bound = validate(binding_sha)
    check_fresh()
    # This coordinator only inspects process state during execution. It reads
    # completed receipts after workers exit, avoiding partial JSONL parsing.
    central.write_json(OUTPUT/'recovery-started.json',dict(binding=pin(BINDING),pid=os.getpid(),no_auto_retry=True))
    LOG.mkdir(exist_ok=False)
    children = []

    def stop(signum, _frame):
        raise InterruptedError(f'recovery supervisor received signal {signum}')

    original_handler = signal.signal(signal.SIGTERM, stop)
    start = time.monotonic()
    # The per-root timers are still enforced by the frozen worker. This adds
    # a process-level limit for a worker stuck outside native steps.
    max_elapsed = max(sum(1200-r['active_wall_seconds'] for r in bound['knowledge_roots']
                      if r['root'] in spec['roots']) for spec in bound['final_permits'])+120
    try:
        for spec in bound['final_permits']:
            with (LOG/f"worker-{spec['shard']}.log").open('x') as console:
                children.append(subprocess.Popen(command(spec,bound),cwd=ROOT,stdout=console,
                                                 stderr=subprocess.STDOUT,start_new_session=True))
        central.write_json(LOG/'workers.json',dict(pids=[x.pid for x in children],wall_limit_seconds=max_elapsed))
        while any(child.poll() is None for child in children):
            require(time.monotonic()-start<=max_elapsed,'recovery worker wall limit')
            time.sleep(.5)
        validate(binding_sha)
        return finish(bound,[x.returncode for x in children],time.monotonic()-start)
    except BaseException as error:
        for child in children:
            if child.poll() is None:
                _terminate(child)
        central.write_json(LOG/'stopped.json',dict(error=repr(error),pids=[p.pid for p in children],auto_retry=False))
        raise
    finally:
        signal.signal(signal.SIGTERM, original_handler)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=('prepare','preflight','execute'))
    parser.add_argument('--expected-binding-sha256')
    args = parser.parse_args()
    if args.action=='prepare':
        print(json.dumps(prepare()))
    elif args.action=='preflight':
        result = validate(args.expected_binding_sha256)
        check_fresh()
        print(json.dumps(dict(status='ready_without_native_calls',output=result['output'],final_permits=result['final_permits'])))
    else:
        result = execute(args.expected_binding_sha256)
        print(json.dumps({k:v for k,v in result.items() if k!='roots'}))
