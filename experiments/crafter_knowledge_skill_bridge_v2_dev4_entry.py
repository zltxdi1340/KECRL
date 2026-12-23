"""SSD-only dev4 development supervisor. No formal route exists."""
import argparse
from collections import Counter
from contextlib import contextmanager
import json
import os
from pathlib import Path
import subprocess
import sys
from xml.etree import ElementTree

from experiments import crafter_knowledge_skill_bridge_v2_dev3_entry as runner
from experiments import crafter_knowledge_skill_bridge_v2_dev4_audit as audit
from experiments import crafter_knowledge_skill_bridge_v2_dev4_budget as meter
from experiments import crafter_knowledge_skill_bridge_v2_dev4_development as development
from experiments import crafter_knowledge_skill_bridge_v2_dev4_kernel as mechanics

p,e,entry,dev2,files,synth=runner.p,runner.e,runner.entry,runner.dev2,runner.files,runner.synthetic
MODULE=f'experiments.{p.NAME}_dev4_entry'
BINDING=p.CONFIG/f'{p.NAME}_development_v4_execution_v1.json'
NAME='development-v4'
OUT,LOG,WEIGHTS=(p.ROOT / folder / p.SLUG / NAME for folder in ('results','logs','checkpoints'))
REGRESSION=LOG/'cpu-regression.xml'
PREVIOUS=runner.REUSED_IDENTITY
RSS_SOURCES=runner.SOURCES | {
    f'experiments/{p.NAME}_dev4_{file}.py' for file in ('entry','audit','budget','development','kernel')
} | {f'tests/test_{p.NAME}_dev4.py',f'experiments/{p.NAME}_dev3_witness_v1.py',
     f'experiments/{p.NAME}_dev3_witness_v2.py'}
CLOCK=mechanics.witness.CONFIG
CLOCK_SHA='019715478644c7eeab2c0e79e64c56a6bf509059f257bc95977f1a73a8b0ebb8'
BASE_WORKER=runner.worker_scope
BASE_BOUNDARY=entry.install_boundary


def safe_path(path):
    p.require(path.is_absolute() and path.resolve()==path and not path.is_relative_to(Path('/data')),
              'SSD canonical path required')
    return path


def safe_pin(path):
    return entry.pin(safe_path(path))


def external_pin(path):
    return dict(path=str(path),sha256=p.digest(safe_path(path).read_bytes()))


def pin_inputs():
    p.require(p.ROOT==Path('/home/zl202621/kecrl_ssd/KECRL') and sys.dont_write_bytecode and sys.flags.optimize==0
              and os.environ.get('KECRL_ROOT')==str(p.ROOT),'SSD storage wrapper and validation required')
    previous=p.read_pin(PREVIOUS)
    tree=ElementTree.parse(safe_path(REGRESSION))
    suites=list(tree.iter('testsuite'))
    p.require(len(suites)==1 and int(suites[0].get('tests',0))>=6
              and all(int(suites[0].get(k,0))==0 for k in ('failures','errors','skipped')),
              'dev4 CPU regression must pass')
    mechanics.witness.check_config(p.read(safe_path(CLOCK),CLOCK_SHA))
    executable=external_pin(Path(sys.executable))
    p.require(executable==previous['runtime']['executable'],'same Python bytes and device contract')
    return dict(schema='crafter-bridge-v2-dev4-native-v1', revision=4, approved_development_identity=PREVIOUS,
                formal_payload_access=False,formal_execution_authorized=False,roots=list(p.DEV_ROOTS),
                output_prefixes=[str(x.relative_to(p.ROOT)) for x in (OUT,LOG,WEIGHTS)], order=list(meter.ORDER),
                sources=[safe_pin(p.ROOT / s) for s in sorted(RSS_SOURCES)],regression=safe_pin(REGRESSION),
                manifest=previous['manifest'],public_first_frames=previous['development_initial_rgb'],
                clock=safe_pin(CLOCK),assets=previous['assets'],native_files=previous['native_files'],
                runtime=previous['runtime'],rss_limit_bytes=previous['rss_limit_bytes'],
                caps=meter.CAPS,unit_caps={k:meter.unit_caps(k) for k in meter.ORDER},
                GPU0=dict(index=0,uuid=p.UUID,max_used_mib=40000,min_free_mib=8192),
                max_unit_wall_seconds=900,max_audit_wall_seconds=1800,
                cold_updates=48,adam_lr=.018,development_gate=dict(layer=39,knowledge_gain=24,
                    min_reuse_advantage=-2,min_reuse_roots=3,wilson=.80,retention=1.0),
                dev3_previous_cost=dict(trials=5283,updates=4288,steps=31356))


def binding(expected):
    obj=p.read(safe_path(BINDING),expected)
    p.require(obj==pin_inputs(),'dev4 fixed inputs drift')
    manifest=p.read_pin(obj['manifest']);rows=audit.validate_manifest(manifest)
    p.require(len(rows)==1888 and {r['root'] for r in rows}==set(p.DEV_ROOTS),'only four approved roots')
    p.require(all(external_pin(Path(ref['path']))==ref for ref in obj['native_files']),'native assets closure')
    return obj,manifest,rows


def read_pins(obj):
    return tuple(p.ROOT / ref['path'] for ref in (PREVIOUS,obj['public_first_frames'],obj['regression'],obj['clock']))


def subid(slot,attempt):
    p.require(slot in (*p.SLOTS,'chain') and (attempt=='final' or (attempt=='reuse' and slot=='wood_refill')),
              'qualification stage not admitted')
    return slot if attempt=='final' else slot+'-reuse'


def scope_files():
    return entry.scope_files()


def primary(expected, root, arm):
    data,_,rows=binding(expected)
    p.require(root in p.DEV_ROOTS and arm in p.ARMS,'development root-arm only')
    claim=p.read(entry.LOG/'launch.json',os.environ['CRAFT_V2_LAUNCH_SHA'])
    p.require(claim['supervisor_pid']==os.getppid() and claim['binding_sha256']==expected
              and entry.dev.gpu_admitted(claim['gpu']),'signed single launch identity')
    output,weight_dir=entry.OUT/str(root)/arm,entry.WEIGHTS/str(root)/arm
    for path in (output,weight_dir):
        p.require(path.resolve()==path,'isolated development paths')
        path.mkdir(parents=True,exist_ok=False)
    entry.install_boundary(data,writing=(output,weight_dir),reading=scope_files())
    entry.atomic(output/'device.json',dict(entry.start_device(root),binding_sha256=expected,
                                     launch_sha256=os.environ['CRAFT_V2_LAUNCH_SHA']))
    view=p.projections()[root][arm]
    ground=e.public.Ground(Path(data['assets']))

    def save(actor):
        path=entry.weight_path(root,arm,actor.sha256)
        if not path.exists():
            with path.open('xb') as file:
                file.write(actor.data)
                file.flush()
                os.fsync(file.fileno())

    def qualify(candidate_root,candidate_arm,slot,actor,upstream,scheduled,*,attempt):
        folder=output/f'qualification-{subid(slot,attempt)}'
        folder.mkdir()
        job=folder/'job.json'
        job_sha=entry.atomic(job,dict(binding_sha256=expected,parent_pid=os.getpid(),root=candidate_root,
            arm=candidate_arm,slot=slot,attempt=attempt,weights=actor.sha256,upstream={key:v.sha256 for key,v in upstream.items()},
            scene_ids=[row['scene_id'] for row in scheduled]))
        with (folder/'worker.log').open('x') as console:
            subprocess.run([sys.executable,'-m',MODULE,'qualify',expected,str(job),job_sha],
                           cwd=p.ROOT,env=entry.scoped_env(True),stdout=console,stderr=subprocess.STDOUT,
                           check=True,timeout=data['max_unit_wall_seconds'])
        receipt=json.loads((folder/'receipt.json').read_bytes())
        p.require(receipt.pop('job_sha256')==job_sha,'independent qualification job lineage')
        return receipt

    result=development.unit(root,arm,view,rows,'cuda:0',e.public.Native,ground,qualify,save,entry.append_file(output/'physical.jsonl'))
    entry.atomic(output/'receipt.json',result)


def qualify_worker(expected, job_path, job_sha):
    data,_,rows=binding(expected)
    job=p.read(job_path,job_sha)
    root,arm,slot=job['root'],job['arm'],job['slot']
    p.require(root in p.DEV_ROOTS and arm in p.ARMS and slot in (*p.SLOTS,'chain')
              and job['binding_sha256']==expected and job['parent_pid']==os.getppid()
              and job_path==entry.OUT/str(root)/arm/f"qualification-{subid(slot,job['attempt'])}"/'job.json'
              and job_path.resolve()==job_path and (job['attempt']=='final' or arm=='D'),
              'independent qualification job path and identity')
    launch_sha=os.environ['CRAFT_V2_LAUNCH_SHA']
    claim=p.read(entry.LOG/'launch.json',launch_sha)
    parent_device=job_path.parent.parent/'device.json'
    device=json.loads(parent_device.read_bytes())
    p.require(claim['binding_sha256']==device['binding_sha256']==expected
              and device['launch_sha256']==launch_sha and device['pid']==job['parent_pid']!=claim['supervisor_pid']
              and entry.dev.gpu_admitted(claim['gpu']),'qualification primary identity and launch lineage')
    scheduled=p.role_rows(rows,root,p.QUALIFICATION,slot)
    upstream_slots={r['upstream'] for r in scheduled if r['upstream']}
    p.require(job['scene_ids']==[r['scene_id'] for r in scheduled] and set(job['upstream'])<=upstream_slots,
              'qualification worker layout routing')
    weights=[entry.weight_path(root,arm,sha) for sha in (job['weights'],*job['upstream'].values())]
    entry.install_boundary(data,writing=(job_path.parent,),reading=(*weights,job_path,parent_device,*scope_files()))
    entry.start_device(root)
    actor=e.FrozenPolicy(entry.weight_reader(root,arm,job['weights']),'cuda:0')
    upstream={name:e.FrozenPolicy(entry.weight_reader(root,arm,sha),'cuda:0') for name,sha in job['upstream'].items()}
    result=development.qualification(scheduled,slot,actor,upstream,e.public.Native,
                             e.public.Ground(Path(data['assets'])),entry.append_file(job_path.parent/'physical.jsonl'))
    entry.atomic(job_path.parent/'receipt.json',dict(result,job_sha256=job_sha))


def checked_unit(unit, weights, key, launch_pin, binding_sha):
    launch = p.read_pin(launch_pin)
    claim_sha = launch_pin['sha256']
    p.require(launch['binding_sha256'] == binding_sha and entry.dev.gpu_admitted(launch['gpu']),
              'worker launch device contract')
    u = files.read(unit / 'receipt.json')
    root, arm = key.split('/')
    d = files.read(unit / 'device.json')
    p.require(u['root'] == int(root) and u['arm'] == arm and d['pid'] == u['producer_pid']
              and d['binding_sha256'] == binding_sha and d['launch_sha256'] == claim_sha
              and d['physical_uuid'] == p.UUID and d['device'] == 'cuda:0' and d['deterministic'] is True
              and d['threads'] == 1 and d['precision'] == 'float32', 'root/arm and worker provenance')
    physical = entry.ledger_counts(unit / 'physical.jsonl')
    p.require(set(u['qualifications']) <= {*p.SLOTS, 'chain'}, 'qualification slots')
    receipts = {slot:('final',q) for slot,q in u['qualifications'].items()}
    if u['reuse_probe'] is not None:
        if u['reuse_probe']==u['qualifications'].get('wood_refill'):
            receipts.pop('wood_refill')
        receipts['wood_refill-reuse']=('reuse',u['reuse_probe'])
    p.require(set(receipts)=={x.name.removeprefix('qualification-') for x in unit.glob('qualification-*')},
              'all persisted qualification attempts must be billed')
    for name,(stage,qualified) in receipts.items():
        slot=qualified['slot']
        p.require(subid(slot,stage)==name,'qualification stage identity')
        folder = unit / f'qualification-{name}'
        job = files.read(folder / 'job.json')
        receipt = files.read(folder / 'receipt.json')
        p.require(receipt.pop('job_sha256') == entry.pin(folder / 'job.json')['sha256'] and receipt == qualified
                  and job['binding_sha256'] == binding_sha and job['root'] == u['root'] and job['arm'] == arm
                  and job['slot'] == slot and job['attempt']==stage and job['parent_pid'] == u['producer_pid'], 'qualification provenance')
        for digest in (job['weights'], *job['upstream'].values()):
            files.weight_blob(weights, digest)
        counts = entry.ledger_counts(folder / 'physical.jsonl')
        p.require(counts == files.role_counts(receipt['counts']), 'qualification ledger mismatch')
        physical.update(counts)
    p.require(physical == files.role_counts(u['costs']) and len(u['terminal']) == 24, 'complete unit ledger')
    merged = Counter()
    for (_, kind), count in physical.items():
        merged[kind] += count
    costs=files.budget(merged)
    meter.validate(key,costs)
    return u, dict(key=key, receipt=entry.pin(unit / 'receipt.json'), launch=launch_pin,
                   binding_sha256=binding_sha, counts=costs)



@contextmanager
def worker_scope(data,first,log_dir,out,weights,arm,slot):
    with BASE_WORKER(data,first,log_dir,out,weights,arm,slot), mechanics.scope(first,support=slot is None):
        yield


def worker(mode,expected,args):
    p.require(os.environ.get('CUDA_VISIBLE_DEVICES')==p.UUID,'GPU0 worker only')
    data,_,rows=binding(expected)
    first=runner.checked_first(data,rows)
    number=os.environ['CRAFT_DEV3_ATTEMPT']
    p.require(number.isascii() and number.isdecimal() and number==f'{int(number):06d}','attempt ID')
    log_dir=LOG/'attempts'/number
    claim=p.read(log_dir/'launch.json',os.environ['CRAFT_V2_LAUNCH_SHA'])
    p.require(claim['attempt']==number and claim['binding_sha256']==expected
              and claim['boot_id']==files.boot_id() and claim['key'] in meter.ORDER,'worker claim')
    root,arm=claim['key'].split('/')
    out,weights=(base/'attempts'/number for base in (OUT,WEIGHTS))
    with runner.attempt_lock(log_dir,shared=True):
        p.require(not (log_dir/'interruption.json').exists(),'attempt is archived')
        if mode=='primary':
            p.require(args==[root,arm],'primary root and arm')
            files.mkdir(out/root);files.mkdir(weights/root)
            with worker_scope(data,first,log_dir,out,weights,arm,None):
                primary(expected,int(root),arm)
        else:
            job,digest=Path(args[0]),args[1]
            tag=job.parent.name.removeprefix('qualification-')
            slot=tag.removesuffix('-reuse')
            p.require(tag==subid(slot,'reuse' if tag.endswith('-reuse') else 'final')
                      and job==out/root/arm/f'qualification-{tag}'/'job.json','qualification path')
            with worker_scope(data,first,log_dir,out,weights,arm,slot):
                qualify_worker(expected,job,digest)


def audit_replay(units, manifest, views, blob, ground, frames):
    with mechanics.scope(frames), dev2.override(e.public,{'Native':synth.deny_native}):
        return audit.assess(units,manifest,views,blob,ground,frames)


@contextmanager
def runtime_scope():
    ov=dev2.override
    with ov(runner,dict(MODULE=MODULE,BINDING=BINDING,OUT=OUT,LOG=LOG,WEIGHTS=WEIGHTS,
                        binding=binding,meter=meter,read_pins=read_pins,worker_scope=worker_scope)), \
         ov(files,{'checked_unit':checked_unit}), ov(runner.kernel,{'assess':audit_replay}):
        yield


def block_old_disk(event,args):
    if event in {'open','os.listdir','os.scandir','os.chdir'} and args and isinstance(args[0],(str,bytes,os.PathLike)):
        value=Path(os.fsdecode(args[0]))
        if value.is_absolute() and (value.is_relative_to('/data') or 'central-formal-custody-v1' in value.parts):
            raise PermissionError('sealed or retired storage')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=('bind','execute','primary','qualify','audit'))
    parser.add_argument('sha',nargs='?')
    parser.add_argument('args',nargs='*')
    args=parser.parse_args()
    sys.addaudithook(block_old_disk)
    with runtime_scope():
        if args.mode=='bind':
            p.require(not args.sha and not args.args and os.environ.get('CUDA_VISIBLE_DEVICES')=='','CPU binding only')
            p.projections()
            print(files.commit(BINDING,pin_inputs()))
        elif args.mode=='execute':
            p.require(not args.args,'exact execution invocation')
            runner.execute(args.sha)
        elif args.mode=='audit':
            runner.audit_worker(args.sha,*args.args)
        else:
            worker(args.mode,args.sha,args.args)


if __name__=='__main__':
    main()
