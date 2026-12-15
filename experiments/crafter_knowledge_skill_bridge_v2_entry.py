"""Fail-closed signed development supervisor, qualification worker and CPU readback."""
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
import argparse
import fcntl
import json
import os
import subprocess
import sys

from experiments import crafter_knowledge_skill_bridge_v2_protocol as p
from experiments import crafter_knowledge_skill_bridge_v2_execution as e
from experiments import crafter_knowledge_skill_bridge_v2_development as dev
from experiments import crafter_knowledge_skill_bridge_v2_audit as audit
from experiments.libero_process_watchdog_v2 import launch

MODULE = f'experiments.{p.NAME}_entry'
BINDING = p.CONFIG / f'{p.NAME}_development_execution_v1.json'
OUT, LOG, WEIGHTS = (p.ROOT/folder/p.SLUG/'development-v1' for folder in ('results','logs','checkpoints'))
SOURCE_PATHS = {
    f'experiments/{p.NAME}_{name}.py' for name in ('protocol','execution','development','audit','entry')
} | {
    'experiments/crafter_knowledge_skill_bridge_v1_formal_policy.py',
    'experiments/crafter_knowledge_skill_bridge_v1_formal_protocol.py',
    'experiments/crafter_knowledge_skill_bridge_v1_protocol.py',
    'experiments/crafter_knowledge_skill_bridge_v1.py',
    'experiments/libero_process_watchdog_v2.py', 'src/skills/models.py', 'src/skills/contracts.py',
}


def utc():
    return datetime.now(timezone.utc).isoformat()


def pin(path):
    return dict(path=str(path.relative_to(p.ROOT)),sha256=p.digest(path.read_bytes()))


def atomic(path,data):
    return e.public.p.atomic_json(path,data)


def binding(expected):
    p.require(sys.dont_write_bytecode and sys.flags.optimize==0 and os.path.ismount('/data'),
              'persistent storage and active validators')
    data=p.read(BINDING,expected)
    p.require(data['status']=='issued_native_development_only' and data['framework_sha256']==p.FRAMEWORK_SHA
              and data['manifest']['path']==str(p.MANIFEST.relative_to(p.ROOT))
              and data['native_device']==p.UUID and data['max_unit_wall_seconds']==900
              and data['max_audit_wall_seconds']==1800 and type(data['rss_limit_bytes']) is int
              and data['rss_limit_bytes']>0,'signed native development binding')
    commitment=data.get('formal_identity_commitment_sha256','')
    p.require(len(commitment)==64 and all(c in '0123456789abcdef' for c in commitment),
              'opaque central formal identity commitment required')
    p.require(len(data['sources'])==len(SOURCE_PATHS) and {ref['path'] for ref in data['sources']}==SOURCE_PATHS,
              'fixed CPU-reviewed source closure')
    for ref in data['sources']:
        p.require(pin(p.ROOT/ref['path'])==ref,'pinned source drift')
    p.framework()
    manifest=p.read_pin(data['manifest'])
    return data,manifest,p.validate_manifest(manifest)


def install_boundary(data, *, writing=(), reading=()):
    knowledge=p.framework()['knowledge']
    seal=p.ROOT/knowledge['seal']['path']
    allowed={BINDING,p.FRAMEWORK,p.MANIFEST,seal,*reading}
    for mapping in knowledge['development_roots']:
        folder=seal.parent/'knowledge'/str(mapping['knowledge_root'])
        allowed.update(folder/name for name in ('receipt.json','index.json','primary.json'))
    allowed.update(p.ROOT/ref['path'] for ref in data['sources'])
    asset_path=Path(data['assets'])
    # Exact native package/texture closure is checked before enabling device or constructing a room.
    for asset in data['native_files']:
        path=Path(asset['path'])
        p.require(path.is_absolute() and path.resolve().is_relative_to(asset_path.parent.resolve())
                  and p.digest(path.read_bytes())==asset['sha256'],'native dependency closure')
        allowed.add(path)
    allowed.update((p.ROOT/'experiments/__init__.py',p.ROOT/'src/__init__.py',p.ROOT/'src/skills/__init__.py'))
    boundary=e.public.p.base.FileBoundary(allowed,writing,asset_path.parent)
    sys.addaudithook(boundary.hook)


def weight_path(root,arm,sha):
    p.require(root in p.DEV_ROOTS and arm in p.ARMS and isinstance(sha,str) and len(sha)==64
              and all(c in '0123456789abcdef' for c in sha),'checkpoint identity')
    path=WEIGHTS/str(root)/arm/f'{sha}.pt'
    p.require(path.resolve()==path,'checkpoint symlink forbidden')
    return path


def weight_reader(root,arm,sha):
    blob=weight_path(root,arm,sha).read_bytes()
    p.require(p.digest(blob)==sha,'frozen weight file')
    return blob


def append_file(path):
    def record(event):
        with path.open('ab') as file:
            file.write(p.canonical(event)+b'\n')
            file.flush()
            os.fsync(file.fileno())
    return record


def scoped_env(cuda):
    return dict(os.environ,PYTHONDONTWRITEBYTECODE='1',CUDA_VISIBLE_DEVICES=p.UUID if cuda else '',
                OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',CUBLAS_WORKSPACE_CONFIG=':4096:8')


def start_device(root):
    import torch
    torch.backends.cudnn.allow_tf32=False
    return e.public.pre.setup_torch(root,'cuda:0')


def scope_files():
    return [LOG/name for name in ('launch.json','gpu-end.json')]


def primary(expected, root, arm):
    data,_,rows=binding(expected)
    p.require(root in p.DEV_ROOTS and arm in p.ARMS,'development root-arm only')
    claim=p.read(LOG/'launch.json',os.environ['CRAFT_V2_LAUNCH_SHA'])
    p.require(claim['supervisor_pid']==os.getppid() and claim['binding_sha256']==expected
              and dev.gpu_admitted(claim['gpu']),'signed single launch identity')
    output,weight_dir=OUT/str(root)/arm,WEIGHTS/str(root)/arm
    for path in (output,weight_dir):
        p.require(path.resolve()==path,'isolated development paths')
        path.mkdir(parents=True,exist_ok=False)
    install_boundary(data,writing=(output,weight_dir),reading=scope_files())
    atomic(output/'device.json',dict(start_device(root),binding_sha256=expected,
                                     launch_sha256=os.environ['CRAFT_V2_LAUNCH_SHA']))
    view=p.projections()[root][arm]
    ground=e.public.Ground(Path(data['assets']))

    def save(actor):
        path=weight_path(root,arm,actor.sha256)
        if not path.exists():
            with path.open('xb') as file:
                file.write(actor.data)
                file.flush()
                os.fsync(file.fileno())

    def qualify(candidate_root,candidate_arm,slot,actor,upstream,scheduled):
        folder=output/f'qualification-{slot}'
        folder.mkdir()
        job=folder/'job.json'
        job_sha=atomic(job,dict(binding_sha256=expected,parent_pid=os.getpid(),root=candidate_root,
            arm=candidate_arm,slot=slot,weights=actor.sha256,upstream={key:v.sha256 for key,v in upstream.items()},
            scene_ids=[row['scene_id'] for row in scheduled]))
        with (folder/'worker.log').open('x') as console:
            subprocess.run([sys.executable,'-m',MODULE,'qualify',expected,str(job),job_sha],
                           cwd=p.ROOT,env=scoped_env(True),stdout=console,stderr=subprocess.STDOUT,
                           check=True,timeout=data['max_unit_wall_seconds'])
        receipt=json.loads((folder/'receipt.json').read_bytes())
        p.require(receipt.pop('job_sha256')==job_sha,'independent qualification job lineage')
        return receipt

    result=dev.unit(root,arm,view,rows,'cuda:0',e.public.Native,ground,qualify,save,append_file(output/'physical.jsonl'))
    atomic(output/'receipt.json',result)


def qualify_worker(expected, job_path, job_sha):
    data,_,rows=binding(expected)
    job=p.read(job_path,job_sha)
    root,arm,slot=job['root'],job['arm'],job['slot']
    p.require(root in p.DEV_ROOTS and arm in p.ARMS and slot in (*p.SLOTS,'chain')
              and job['binding_sha256']==expected and job['parent_pid']==os.getppid()
              and job_path==OUT/str(root)/arm/f'qualification-{slot}'/'job.json'
              and job_path.resolve()==job_path,'independent qualification job path and identity')
    launch_sha=os.environ['CRAFT_V2_LAUNCH_SHA']
    claim=p.read(LOG/'launch.json',launch_sha)
    parent_device=job_path.parent.parent/'device.json'
    device=json.loads(parent_device.read_bytes())
    p.require(claim['binding_sha256']==device['binding_sha256']==expected
              and device['launch_sha256']==launch_sha and device['pid']==job['parent_pid']!=claim['supervisor_pid']
              and dev.gpu_admitted(claim['gpu']),'qualification primary identity and launch lineage')
    scheduled=p.role_rows(rows,root,p.QUALIFICATION,slot)
    upstream_slots={r['upstream'] for r in scheduled if r['upstream']}
    p.require(job['scene_ids']==[r['scene_id'] for r in scheduled] and set(job['upstream'])<=upstream_slots,
              'qualification worker layout routing')
    weights=[weight_path(root,arm,sha) for sha in (job['weights'],*job['upstream'].values())]
    install_boundary(data,writing=(job_path.parent,),reading=(*weights,job_path,parent_device,*scope_files()))
    start_device(root)
    actor=e.FrozenPolicy(weight_reader(root,arm,job['weights']),'cuda:0')
    upstream={name:e.FrozenPolicy(weight_reader(root,arm,sha),'cuda:0') for name,sha in job['upstream'].items()}
    result=dev.qualification(scheduled,slot,actor,upstream,e.public.Native,
                             e.public.Ground(Path(data['assets'])),append_file(job_path.parent/'physical.jsonl'))
    atomic(job_path.parent/'receipt.json',dict(result,job_sha256=job_sha))


def ledger_counts(path):
    count,pending=Counter(),{}
    for index,line in enumerate(path.read_bytes().splitlines()):
        event=json.loads(line)
        operation=event.pop('event')
        number=event['sequence']
        if operation=='begin':
            p.require(number==(index//2)+1 and not pending,'journal order')
            pending[number]=event
        else:
            p.require(operation=='finish' and pending.pop(number)==event,'journal completion')
            count[event['role'],event['kind']]+=1
    p.require(not pending,'physical operation in flight')
    return count


def audit_worker(expected, seal_sha):
    p.require(os.environ.get('CUDA_VISIBLE_DEVICES')=='','independent audit hides CUDA')
    data,manifest,_=binding(expected)
    seal=p.read(OUT/'seal.json',seal_sha)
    claim=p.read(LOG/'launch.json',os.environ['CRAFT_V2_LAUNCH_SHA'])
    p.require(claim['supervisor_pid']==os.getppid() and seal['binding_sha256']==expected,'separate audit supervisor')
    allowed=[OUT/'seal.json',*scope_files()]
    for ref in seal['units']:
        unit=(p.ROOT/ref['path']).parent
        allowed.extend(path for path in unit.rglob('*') if path.is_file())
        allowed.extend((WEIGHTS/unit.parent.name/unit.name).glob('*.pt'))
    install_boundary(data,writing=(LOG,),reading=allowed)
    values=[]
    for ref in seal['units']:
        u=p.read_pin(ref)
        path=(p.ROOT/ref['path']).parent
        p.require(path==OUT/str(u['root'])/u['arm'],'sealed unit scope')
        device=json.loads((path/'device.json').read_bytes())
        p.require(device['pid']==u['producer_pid'] and device['binding_sha256']==expected
                  and device['launch_sha256']==os.environ['CRAFT_V2_LAUNCH_SHA']
                  and device['physical_uuid']==p.UUID and device['device']=='cuda:0'
                  and device['deterministic'] is True and device['threads']==1 and device['precision']=='float32',
                  'root-arm CUDA provenance')
        physical=ledger_counts(path/'physical.jsonl')
        for slot,q in u['qualifications'].items():
            qpath=path/f'qualification-{slot}'
            qjob=json.loads((qpath/'job.json').read_bytes())
            actual=json.loads((qpath/'receipt.json').read_bytes())
            p.require(qjob['parent_pid']==u['producer_pid'] and actual.pop('job_sha256')==pin(qpath/'job.json')['sha256']
                      and q==actual,'qualification job and receipt')
            extra=ledger_counts(qpath/'physical.jsonl')
            p.require(extra==audit.counts(q['counts']),'qualification physical counts')
            physical.update(extra)
        p.require(physical==audit.counts(u['costs']),'physical run journal')
        values.append(u)
    device=e.public.pre.setup_torch(20261208,'cpu')
    result=audit.audit_development(values,manifest,p.projections(),weight_reader,
                                   e.public.Ground(Path(data['assets'])))
    end=json.loads((LOG/'gpu-end.json').read_bytes())
    p.require(end['index']==0 and end['uuid']==p.UUID,'terminal GPU0 provenance')
    atomic(LOG/'independent-audit.json',dict(result,binding_sha256=expected,seal_sha256=seal_sha,
                                           device=device,gpu_start=claim['gpu'],gpu_end=end))


def execute(expected):
    data,_,_=binding(expected)
    p.require(os.environ.get('CUDA_VISIBLE_DEVICES')=='','launch supervisor has no visible CUDA')
    for path in (OUT,LOG,WEIGHTS):
        p.require(path.resolve()==path and not path.exists(),'single launch namespace in use')
        path.parent.mkdir(parents=True,exist_ok=True)
    lock=LOG.parent/'development-v1.lock'
    with lock.open('a') as guard:
        fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
        p.require(not any(path.exists() for path in (OUT,LOG,WEIGHTS)),'namespace race')
        snapshot=dev.gpu_snapshot()
        if not dev.gpu_admitted(snapshot):
            print(json.dumps(dict(status='gpu_gate_closed',gpu=snapshot)),flush=True)
            return
        for path in (OUT,LOG,WEIGHTS):
            path.mkdir()
        claim=atomic(LOG/'launch.json',dict(binding_sha256=expected,supervisor_pid=os.getpid(),
                                          gpu=snapshot,utc=utc(),no_automatic_retry=True))
        env=lambda cuda:dict(scoped_env(cuda),CRAFT_V2_LAUNCH_SHA=claim)
        units, records=[],[]
        try:
            try:
                for index,root in enumerate(p.DEV_ROOTS):
                    for arm in p.ARMS[index:]+p.ARMS[:index]:
                        records.append(launch([sys.executable,'-m',MODULE,'primary',expected,str(root),arm],
                            console=LOG/f'{root}-{arm}.log',environment=env(True),
                            seconds=data['max_unit_wall_seconds'],rss_limit=data['rss_limit_bytes']))
                        units.append(pin(OUT/str(root)/arm/'receipt.json'))
            finally:
                atomic(LOG/'gpu-end.json',dev.gpu_snapshot())
            seal=atomic(OUT/'seal.json',dict(binding_sha256=expected,units=units))
            records.append(launch([sys.executable,'-m',MODULE,'audit',expected,seal],
                console=LOG/'audit-worker.log',environment=env(False),
                seconds=data['max_audit_wall_seconds'],rss_limit=data['rss_limit_bytes']))
            atomic(LOG/'completion.json',dict(seal=pin(OUT/'seal.json'),audit=pin(LOG/'independent-audit.json'),
                records=records,gpu_wall_seconds=sum(x['seconds'] for x in records[:-1]),
                shared_gpu_wall_clock=True,no_automatic_retry=True))
        except BaseException as error:
            atomic(LOG/'stopped.json',dict(error=repr(error),completed_units=units,no_automatic_retry=True))
            raise


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    commands=parser.add_subparsers(dest='mode',required=True)
    for mode in ('execute','primary','qualify','audit'):
        command=commands.add_parser(mode)
        command.add_argument('sha')
        if mode=='primary':
            command.add_argument('root',type=int)
            command.add_argument('arm',choices=p.ARMS)
        if mode=='qualify':
            command.add_argument('job_path',type=Path)
            command.add_argument('job_sha')
        if mode=='audit':
            command.add_argument('seal_sha')
    arguments=vars(parser.parse_args())
    mode=arguments.pop('mode')
    args=list(arguments.values())
    {'execute':execute,'primary':primary,'qualify':qualify_worker,'audit':audit_worker}[mode](*args)


if __name__=='__main__':
    main()
