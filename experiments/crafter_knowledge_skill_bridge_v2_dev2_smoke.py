"""Single authorized CPU native adapter smoke and independent offline readback."""
from collections import Counter
from datetime import datetime,timezone
from pathlib import Path
from xml.etree import ElementTree
import argparse
import json
import os
import subprocess
import sys

from experiments import crafter_knowledge_skill_bridge_v2_execution as old
from experiments import crafter_knowledge_skill_bridge_v2_audit as audit
from experiments import crafter_knowledge_skill_bridge_v2_dev2_execution as x
from experiments import crafter_knowledge_skill_bridge_v2_dev2_manifest as layouts
from experiments import crafter_knowledge_skill_bridge_v2_dev2_initial_rgb as rgb

p=layouts.p
NAME='development-v2-native-smoke-v1'
LOG=p.ROOT/'logs'/p.SLUG/NAME
OUT=p.ROOT/'results'/p.SLUG/NAME
SPEC=p.CONFIG/f'{p.NAME}_development_v2_native_smoke_spec_v1.json'
MODULE=f'experiments.{p.NAME}_dev2_smoke'


def pin(path):
    return dict(path=str(path.relative_to(p.ROOT)) if path.is_relative_to(p.ROOT) else str(path),
                sha256=p.digest(path.read_bytes()))


def save(path,data):
    return old.public.p.atomic_json(path,data)


def event_writer(path):
    def write(value):
        with path.open('ab') as stream:
            stream.write(p.canonical(value)+b'\n')
            stream.flush()
            os.fsync(stream.fileno())
    return write


class Budget(old.Budget):
    def _limit(self,role,kind):
        p.require(role==layouts.SMOKE_ROLE,'only isolated smoke role')
        if kind in ('trial','construct','reset','rebuild'):
            return 16
        if kind=='step':
            return 384
        raise ValueError('no optimizer or other role in smoke')


class Fixed:
    sha256=None
    def __init__(self,actions):
        self.actions=iter(actions)
    def act(self,features):
        return next(self.actions)


def cases(rows,ground,factory,expected,budget):
    def checked(row,role,meter,limit):
        env=factory(row,role,meter,limit)
        p.require(p.digest(env.public.rgb.tobytes())==expected[row['scene_id']],
                  'initial RGB mismatch before first action')
        return env
    results=[]
    for row in rows:
        kind=row['kind']
        limit=12 if kind.startswith('limit_12') or kind in layouts.PROBES[:3] else 24
        episode=x.Episode.open(row,budget,checked,ground,limit)
        checks=[]
        if kind in ('A_visibility','out_of_view'):
            result,labels,stone=x.demonstration(episode,'chain',support_labels=False)
            p.require(not labels and len(stone)==1 and stone[0]['target']=='wood','post-stone measurement')
            if kind=='A_visibility':
                p.require(result=='success' and stone[0]['visible'] and stone[0]['reason'] is None
                          and bool(stone[0]['trees']),'A visible reachable refill')
            else:
                p.require(result=='target_out_of_view_or_undecodable' and not stone[0]['visible'],
                          'out of view negative control')
            checks=stone
        elif kind in ('no_direction','inherit_direction'):
            actions=[5] if kind=='no_direction' else [1,5]
            segment=x.travel(episode,'forge_wood',Fixed(actions),len(actions),prefix=True)
            request=dict(row,upstream='forge_wood',slot='stone_far')
            accepted,reason=x.handoff(request,episode.observations,episode.steps,segment)
            wanted='no_directional_action' if kind=='no_direction' else 'inherited_direction'
            p.require(accepted and reason==wanted,'valid native direction history')
            tampered=[*episode.observations[:-1],dict(episode.state,heading=(1 if wanted=='no_directional_action' else 0))]
            p.require(x.handoff(request,tampered,episode.steps,segment)==(False,'history_unresolved'),
                      'wrong direction must reject')
            result=reason
            checks=[segment]
        elif kind=='blocked_turn':
            segment=x.travel(episode,'wood_open',Fixed([1,4]),2)
            first,second=episode.observations[:2]
            p.require(segment['status']=='success' and segment['steps']==2 and second['heading']==1
                      and old.tiles(first)==old.tiles(second),'blocked facing turn must count as physical step')
            result='blocked_turn_counted'
            checks=[segment]
        else:
            actions=[1]*limit
            if kind.endswith('_success'):
                actions[-1]=4
            segment=x.travel(episode,'wood_open',Fixed(actions),limit)
            target='success' if kind.endswith('_success') else 'exact_time_limit'
            p.require(segment['steps']==limit and segment['status']==target and episode.steps[-1]['done']
                      and all(not step['done'] for step in episode.steps[:-1])
                      and all(state['inventory']['health']==9 for state in episode.observations),
                      'exact physical horizon and last step success priority')
            result=target
            checks=[segment]
        results.append(dict(episode.receipt(),limit=limit,probe=kind,result=result,measurements=checks))
    p.require(len(results)==16,'full smoke roster')
    return results


def load(expected_revision,spec_sha):
    p.require(sys.dont_write_bytecode and sys.flags.optimize==0 and os.path.ismount('/data')
              and os.environ.get('CUDA_VISIBLE_DEVICES')==''
              and all(os.environ.get(k)=='1' for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS')),
              'CPU-only signed smoke wrapper')
    revision=p.read(layouts.REVISION,expected_revision)
    doc=revision['signed_decision']
    p.require(pin(p.ROOT/doc['path'])==doc and revision['permissions']['native_development_smoke_after_preconditions']
              and not any(revision['permissions'][key] for key in ('development_training','full_development_execution',
                            'formal_execution','formal_scene_payload_access','central_formal_custody_access')),
              'signed smoke authority')
    permit=revision['smoke']
    p.require(permit['launch_attempts_max']==1 and permit['trials_max']==16 and permit['env_steps_max']==384
              and permit['optimizer_updates_max']==permit['gpu_calls_max']==0
              and permit['formal_opaque_commitment_sha256']==layouts.FORMAL_COMMITMENT,
              'signed smoke envelope')
    spec=p.read(SPEC,spec_sha)
    p.require(spec['revision_sha256']==expected_revision,'smoke revision lineage')
    junit=p.ROOT/spec['cpu_junit']['path']
    p.require(pin(junit)==spec['cpu_junit'],'verified CPU regression proof')
    suites=list(ElementTree.parse(junit).iter('testsuite'))
    tests={node.attrib['name'] for suite in suites for node in suite.iter('testcase')}
    p.require(all(int(s.attrib.get(k,0))==0 for s in suites for k in ('errors','failures','skipped'))
              and set(spec['required_test_names'])<=tests and len(tests)>=10,'CPU regressions all passed')
    for ref in (*spec['sources'],*spec['runtime_files']):
        p.require(pin(p.ROOT/ref['path'])==ref,'smoke source/runtime drift')
    dev=p.read_pin(spec['development'])
    smoke=p.read_pin(spec['smoke'])
    all_rgb=p.read_pin(spec['development_rgb'])
    initial=p.read_pin(spec['smoke_rgb'])
    p.require(dev==layouts.build_development() and smoke==layouts.build_smoke(),'manifest difference')
    layouts.check_geometry(dev['rows'])
    p.require(all_rgb['manifest_sha256']==spec['development']['sha256']
              and initial['manifest_sha256']==spec['smoke']['sha256'],'expected RGB lineage')
    p.require(initial['initial_rgb_sha256']==rgb.fingerprints(smoke['rows'],spec['assets'])
              and all_rgb['initial_rgb_sha256']==rgb.fingerprints(dev['rows'],spec['assets']),
              'immutable offline expected first frames')
    isolate=layouts.check_isolation(dev['rows'],smoke['rows'],all_rgb['initial_rgb_sha256'],
                                     initial['initial_rgb_sha256'])
    p.require(permit['formal_opaque_pin']==pin(layouts.OPAQUE),'signed anonymous identity reference')
    return spec,smoke['rows'],initial['initial_rgb_sha256'],isolate


def sandbox(spec, *, reads, writing):
    allowed=[p.ROOT/ref['path'] for ref in (*spec['sources'],*spec['runtime_files'])]
    allowed += [p.ROOT/'experiments/__init__.py',p.ROOT/'src/__init__.py',
                p.ROOT/'src/skills/__init__.py',*reads]
    boundary=old.public.p.base.FileBoundary(allowed,writing,Path(spec['assets']).parent)
    sys.addaudithook(boundary.hook)


def audit_worker(revision,expected,reference,sha):
    spec,rows,initial,isolation=load(revision,expected)
    p.require(reference==OUT/'smoke-seal.json','only issued smoke seal')
    seal=p.read(reference,sha)
    receipt=p.read_pin(seal['receipts'])
    sandbox(spec,reads=(reference,OUT/'cases.json',LOG/'physical.jsonl',LOG/'launch.json'),writing=(LOG,))
    snapshots={}
    for row,record in zip(rows,receipt,strict=True):
        audit.audit_frames(record,row,old.public.Ground(Path(spec['assets'])),snapshots,{})
    replay_budget=Budget()
    replay=cases(rows,old.public.Ground(Path(spec['assets'])),audit.Readback(receipt),initial,replay_budget)
    p.require(replay==receipt and replay_budget.rows()==seal['costs'],'independent offline smoke replay')
    pending={}
    totals=Counter()
    for line in (LOG/'physical.jsonl').read_bytes().splitlines():
        event=json.loads(line)
        typ=event.pop('event')
        seq=event['sequence']
        if typ=='begin':
            p.require(not pending and seq==sum(totals.values())+1,'journal begin sequence')
            pending[seq]=event
        else:
            p.require(typ=='finish' and pending.pop(seq)==event,'journal finish identity')
            totals[event['role'],event['kind']]+=1
    p.require(not pending and totals==audit.counts(seal['costs']),'physical smoke ledger')
    p.require('torch' not in sys.modules and 'crafter' not in sys.modules,'independent offline audit no native imports')
    save(LOG/'independent-cpu-audit.json',dict(passed=True,seal_sha256=sha,binding_sha256=expected,
         observations=len(snapshots),trials=len(replay),physical_steps=totals[layouts.SMOKE_ROLE,'step'],
         parameter_updates=0,GPU_accesses=0,audit_native_constructs=0,audit_native_steps=0,
         formal_payload_reads=0,formal_payload_hashes=0,formal_native_constructs=0,isolation=isolation,
         producer_pid=os.getpid(),measurements=[dict(probe=x['probe'],result=x['result'],steps=len(x['trace']))
                                                 for x in replay]))


def execute(revision,expected):
    spec,rows,initial,isolation=load(revision,expected)
    for path in (LOG,OUT):
        p.require(path.resolve()==path and not path.exists(),'smoke namespace already used')
        path.parent.mkdir(exist_ok=True)
    LOG.mkdir(exist_ok=False)
    OUT.mkdir(exist_ok=False)
    save(LOG/'launch.json',dict(revision_sha256=revision,spec_sha256=expected,owner_pid=os.getpid(),
                                utc=datetime.now(timezone.utc).isoformat(),no_automatic_retry=True,
                                CUDA_VISIBLE_DEVICES='',formal_payload_reads=0))
    sandbox(spec,reads=(layouts.REVISION,SPEC),writing=(OUT,LOG))
    try:
        budget=Budget(event_writer(LOG/'physical.jsonl'))
        values=cases(rows,old.public.Ground(Path(spec['assets'])),old.public.Native,initial,budget)
        save(OUT/'cases.json',values)
        sha=save(OUT/'smoke-seal.json',dict(receipts=pin(OUT/'cases.json'),manifest=spec['smoke'],
            expected_rgb=spec['smoke_rgb'],spec=pin(SPEC),costs=budget.rows(),isolation=isolation,
            formal_payload_reads=0,parameter_updates=0,producer_pid=os.getpid()))
        with (LOG/'audit-console.log').open('x') as stream:
            subprocess.run([sys.executable,'-m',MODULE,'audit',revision,expected,str(OUT/'smoke-seal.json'),sha],
                           cwd=p.ROOT,check=True,timeout=120,stdout=stream,stderr=subprocess.STDOUT)
        audit_path=LOG/'independent-cpu-audit.json'
        report=json.loads(audit_path.read_bytes())
        p.require(report['passed'] and report['producer_pid']!=os.getpid(),'independent audit completion')
        save(LOG/'completion.json',dict(passed=True,seal=pin(OUT/'smoke-seal.json'),audit=pin(audit_path)))
    except BaseException as error:
        save(LOG/'stopped.json',dict(error=repr(error),no_automatic_retry=True))
        raise


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=('execute','audit'))
    parser.add_argument('revision')
    parser.add_argument('sha')
    parser.add_argument('seal',nargs='?',type=Path)
    parser.add_argument('seal_sha',nargs='?')
    cmd=parser.parse_args()
    if cmd.mode=='execute':
        execute(cmd.revision,cmd.sha)
    else:
        audit_worker(cmd.revision,cmd.sha,cmd.seal,cmd.seal_sha)
