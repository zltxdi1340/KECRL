"""Fresh CPU audit of every public frame and both candidates' source gates."""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
import os
from pathlib import Path

import torch

from experiments import audit_libero_v3_inner_horizon_eval as engine
from experiments import libero_v3_adam_reptile_execution as train
from experiments import libero_v3_adam_reptile_freeze as freeze
from experiments import libero_v3_adam_reptile_protocol as p
from experiments.libero_action_component_audit_execution import zero_update_guard
from experiments.run_libero_v3_adam_reptile_eval import PayloadGate, reuse_core


def independent_decision(rows):
    counts = defaultdict(dict)
    for row in rows:
        key = row['probe_task'], row['seed'], row['initial_state_index']
        p.require(row['arm'] in p.ARMS and row['arm'] not in counts[key]
                  and type(row['success']) is bool, 'independent unique typed outcome')
        counts[key][row['arm']] = int(row['success'])
    p.require(set(counts) == {(t, s, i) for t in p.PROBES for s in p.SEEDS for i in range(20)}
              and all(set(v) == set(p.ARMS) for v in counts.values()), 'independent source grid coverage')
    totals = {arm: sum(val[arm] for val in counts.values()) for arm in p.ARMS}
    comparisons = {}
    for candidate in (p.R, p.W):
        comparisons[candidate] = {}
        for control in (p.A, p.C):
            seeds = {str(s): 0 for s in p.SEEDS}
            probes = {str(t): 0 for t in p.PROBES}
            wins = losses = 0
            for (t, s, _), val in counts.items():
                d = val[candidate]-val[control]
                seeds[str(s)] += d
                probes[str(t)] += d
                wins += int(d == 1)
                losses += int(d == -1)
            net = wins-losses
            flags = (net >= 6, all(v >= 0 for v in seeds.values()),
                     len([x for x in seeds.values() if x > 0]) >= 2, all(v >= -3 for v in probes.values()))
            comparisons[candidate][control] = dict(net=net, per_seed=seeds, per_probe=probes,
                                                   wins=wins, losses=losses, passed=all(flags))
    passing = [a for a in (p.R, p.W) if all(x['passed'] for x in comparisons[a].values())]
    return dict(passed=bool(passing), passing_candidates=passing, successes=totals,
                comparisons=comparisons, denominator_per_arm=120, validation_authorized=False,
                heldout_authorized=False, qualification_authorized=False)


def audit_core(cfg, lineage, raw, *, gate, expected_profile=train.PROFILE,
               expected_parameters=p.POLICY_PARAMETERS):
    checker = reuse_core(engine.audit_core, independent_decision=independent_decision)
    return checker(cfg, lineage, raw, gate=gate, expected_profile=expected_profile,
                   expected_parameters=expected_parameters)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--binding', type=Path, required=True)
    args = parser.parse_args()
    p.require(os.environ.get('CUDA_VISIBLE_DEVICES') == '', 'independent audit requires hidden CUDA')
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    cfg, bound = freeze.validate(args.binding, 'eval')
    root = Path(cfg['output'])
    output = root/'eval'
    binding = freeze.pin(args.binding)
    claim = json.loads((root/'eval-started.json').read_text())
    process = json.loads((output/'process.json').read_text())
    raw = json.loads((output/'evaluation.json').read_text())
    progress = json.loads((output/'progress.json').read_text())
    with (output/'episodes.jsonl').open() as handle:
        journal = [json.loads(line) for line in handle]
    p.require(claim['pid'] != os.getpid() and claim['binding'] == binding
              and claim['EGL']['GPU_UUID'] == claim['GPU']['target_gpu'][1] == cfg['runtime']['GPU_UUID']
              and all(process[k] == v for k, v in claim.items())
              and process['evaluation'] == freeze.pin(output/'evaluation.json')
              and journal == raw['rows'] and process['ledger'] == raw['ledger']
              and progress['completed_episodes'] == 480 and progress['pending_episode'] is None
              and progress['reserved_in_flight_native_steps'] == 0
              and progress['completed_ledger']['counts'] == raw['ledger']['counts'],
              'once-only evaluation process and durable journal provenance')
    gate = PayloadGate(cfg, bound['lineage'], audit=True)
    with gate.installed(), zero_update_guard(), torch.no_grad():
        report = audit_core(cfg, bound['lineage'], raw, gate=gate)
    train.previous.durable_json(output/'independent-audit.json', {**report, 'binding': binding,
        'evaluation': process['evaluation'], 'pid': os.getpid()})
    train.previous.durable_json(output/'completion.json', dict(status='complete_independently_audited_adam_reptile_source480',
        audit=freeze.pin(output/'independent-audit.json'), decision=report['decision']))
    print(json.dumps(dict(status=report['status'], checks=report['checks'], decision=report['decision'])), flush=True)


if __name__ == '__main__':
    main()
