"""One dev4 native CPU cohort with independent qualification and readback."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from collections import Counter
import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys

from experiments import crafter_knowledge_skill_bridge_v2_dev4_recovery_v2 as recovery

v1,p,e,meter,files = recovery.v1,recovery.p,recovery.e,recovery.meter,recovery.files
entry,runner,development,audit = v1.entry,v1.runner,recovery.development,recovery.audit
MODULE=f'experiments.{p.NAME}_dev4_cpu_native_recovery_v4'
NAME='development-v4-native-cpu-recovery01'
OUT,LOG,WEIGHTS=(p.ROOT/folder/p.SLUG/NAME for folder in ('results','logs','checkpoints'))
BINDING=recovery.BINDING.with_name(f'{p.NAME}_development_v4_cpu_native_recovery_execution_v4.json')
OLD_BINDING=recovery.BINDING.with_name(f'{p.NAME}_development_v4_cpu_native_execution_v3.json')
OLD_SHA='ad3853000f02c3f95d85e20d70ab26d130845b0d7933d06552a22b8650c8e23f'
FIRST_KEYS=meter.ORDER[::4]
GPU_BINDING_SHA='34c4423ae1203bd4479b36dd7b8f67570579a576f18369c0c8b4f0b420199afd'
scope_files=v1.scope_files
subid=v1.subid


def require_cpu():
    p.require(all(os.environ.get(k)==v for k,v in dict(CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',
        OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1').items()),'hidden CUDA, single-thread CPU only')


def cpu_device(root):
    require_cpu()
    return dict(e.public.pre.setup_torch(root,'cpu'),pid=os.getpid())


def pinned():
    first=p.read(v1.safe_path(recovery.BINDING),GPU_BINDING_SHA)
    recovery.interrupted()
    p.require(not (recovery.LOG/'attempts').exists(),'GPU continuation was not launched')
    source={*v1.RSS_SOURCES,f'experiments/{p.NAME}_dev4_recovery_v2.py',
            f'experiments/{p.NAME}_dev4_audit_v2.py',f'experiments/{p.NAME}_dev4_development_v2.py',
            str(Path(__file__).relative_to(p.ROOT)),f'experiments/{p.NAME}_dev4_cpu_native_v3.py'}
    data=dict(first, schema='crafter-bridge-v2-dev4-native-cpu-recovery-v4',device='cpu',lane_count=4,
              output_prefixes=[str(x.relative_to(p.ROOT)) for x in (OUT,LOG,WEIGHTS)],
              sources=[v1.safe_pin(p.ROOT/x) for x in sorted(source)], supersedes_gpu_before_launch=v1.safe_pin(recovery.BINDING))
    data.pop('GPU0')
    old=p.read(v1.safe_path(OLD_BINDING),OLD_SHA)
    p.require(old['device']=='cpu' and old['roots']==list(p.DEV_ROOTS),'same CPU experiment')
    data.update(supersedes_cpu_supervisor=v1.safe_pin(OLD_BINDING), retained=retained())
    return data


def binding(expected):
    require_cpu()
    p.require(sys.dont_write_bytecode and sys.flags.optimize==0 and os.environ['KECRL_ROOT']==str(p.ROOT)
              and p.ROOT==Path('/home/zl202621/kecrl_ssd/KECRL'),'SSD wrapper')
    data=p.read(v1.safe_path(BINDING),expected)
    p.require(data==pinned(),'CPU binding digest closure')
    p.require(v1.external_pin(Path(sys.executable))==data['runtime']['executable']
              and all(v1.external_pin(Path(x['path']))==x for x in data['native_files']),'CPU/native runtime bytes')
    manifest=p.read_pin(data['manifest'])
    rows=audit.validate_manifest(manifest)
    p.require(len(rows)==1888 and {x['root'] for x in rows}==set(p.DEV_ROOTS),'approved development only')
    return data,manifest,rows


def primary(expected, root, arm):
    data,_,rows=binding(expected)
    p.require(root in p.DEV_ROOTS and arm in p.ARMS,'development root-arm only')
    claim=p.read(entry.LOG/'launch.json',os.environ['CRAFT_V2_LAUNCH_SHA'])
    p.require(claim['supervisor_pid']==os.getppid() and claim['binding_sha256']==expected
              and claim['device']=='cpu','signed single launch identity')
    output,weight_dir=entry.OUT/str(root)/arm,entry.WEIGHTS/str(root)/arm
    for path in (output,weight_dir):
        p.require(path.resolve()==path,'isolated development paths')
        path.mkdir(parents=True,exist_ok=False)
    entry.install_boundary(data,writing=(output,weight_dir),reading=scope_files())
    entry.atomic(output/'device.json',dict(cpu_device(root),binding_sha256=expected,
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
                           cwd=p.ROOT,env=entry.scoped_env(False),stdout=console,stderr=subprocess.STDOUT,
                           check=True,timeout=data['max_unit_wall_seconds'])
        receipt=json.loads((folder/'receipt.json').read_bytes())
        p.require(receipt.pop('job_sha256')==job_sha,'independent qualification job lineage')
        return receipt

    result=development.unit(root,arm,view,rows,'cpu',e.public.Native,ground,qualify,save,entry.append_file(output/'physical.jsonl'))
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
              and claim['device']=='cpu','qualification primary identity and launch lineage')
    scheduled=p.role_rows(rows,root,p.QUALIFICATION,slot)
    upstream_slots={r['upstream'] for r in scheduled if r['upstream']}
    p.require(job['scene_ids']==[r['scene_id'] for r in scheduled] and set(job['upstream'])<=upstream_slots,
              'qualification worker layout routing')
    weights=[entry.weight_path(root,arm,sha) for sha in (job['weights'],*job['upstream'].values())]
    entry.install_boundary(data,writing=(job_path.parent,),reading=(*weights,job_path,parent_device,*scope_files()))
    cpu_device(root)
    actor=e.FrozenPolicy(entry.weight_reader(root,arm,job['weights']),'cpu')
    upstream={name:e.FrozenPolicy(entry.weight_reader(root,arm,sha),'cpu') for name,sha in job['upstream'].items()}
    result=development.qualification(scheduled,slot,actor,upstream,e.public.Native,
                             e.public.Ground(Path(data['assets'])),entry.append_file(job_path.parent/'physical.jsonl'))
    entry.atomic(job_path.parent/'receipt.json',dict(result,job_sha256=job_sha))


def checked_unit(unit, weights, key, launch_pin, binding_sha):
    launch = p.read_pin(launch_pin)
    claim_sha = launch_pin['sha256']
    p.require(launch['binding_sha256'] == binding_sha and launch['device']=='cpu' and launch['key']==key,
              'worker launch device contract')
    u = files.read(unit / 'receipt.json')
    root, arm = key.split('/')
    d = files.read(unit / 'device.json')
    p.require(u['root'] == int(root) and u['arm'] == arm and d['pid'] == u['producer_pid']
              and d['binding_sha256'] == binding_sha and d['launch_sha256'] == claim_sha
              and d['device'] == 'cpu' and d['deterministic'] is True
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




def attempt_paths(key):
    return tuple(base/'units'/key for base in (OUT,WEIGHTS,LOG))


def retained_paths(key):
    return tuple(base.with_name('development-v4-native-cpu')/'units'/key for base in (OUT,WEIGHTS,LOG))


def retained():
    old_logs=LOG.with_name('development-v4-native-cpu')/'units'
    seen={f'{x.parent.parent.name}/{x.parent.name}' for x in old_logs.glob('*/*/launch.json')}
    p.require(seen==set(FIRST_KEYS),'exactly four original worker launches')
    kept=[]
    for key in FIRST_KEYS:
        out,weights,log=retained_paths(key)
        _,unit=checked_unit(out,weights,key,v1.safe_pin(log/'launch.json'),OLD_SHA)
        exitpath=log/'worker-exit.json'
        p.require(files.read(exitpath)['exit_code']==0 and files.read(exitpath)['pid']==files.read(out/'device.json')['pid'],
                  'preserved completed worker')
        kept.append(dict(unit=unit, worker_exit=v1.safe_pin(exitpath), device=v1.safe_pin(out/'device.json')))
    return kept


def run_unit(expected,data,key):
    out,weights,log=attempt_paths(key)
    files.mkdir(log)
    launch=files.commit(log/'launch.json',dict(binding_sha256=expected,device='cpu',key=key,
              supervisor_pid=os.getpid(),boot_id=files.boot_id(),reservation=meter.unit_caps(key),utc=entry.utc()))
    print(f'dev4 CPU native {key} starts',flush=True)
    ex=entry.launch([sys.executable,'-m',MODULE,'primary',expected,key,str(log/'launch.json'),launch],
                   console=log/'primary.log',environment=dict(entry.scoped_env(False),CRAFT_V2_LAUNCH_SHA=launch),
                   seconds=data['max_unit_wall_seconds'],rss_limit=data['rss_limit_bytes'])
    files.commit(log/'worker-exit.json',ex)
    _,pin=checked_unit(out,weights,key,v1.safe_pin(log/'launch.json'),expected)
    print(f'dev4 CPU native {key} sealed',flush=True)
    return pin


@contextmanager
def cpu_scope(data,first,key,log,slot):
    out=OUT/'units'
    weights=WEIGHTS/'units'
    ov=v1.dev2.override
    def boundary(document,*,writing=(),reading=()):
        v1.BASE_BOUNDARY(document,writing=writing,reading=(*reading,*recovery.read_pins(data)))
        if writing:
            import tempfile
            scratch=writing[0]/'worker-scratch'
            scratch.mkdir(exist_ok=True)
            os.environ.update(TMPDIR=str(scratch),TORCHINDUCTOR_CACHE_DIR=str(scratch))
            tempfile.tempdir=str(scratch)
    with ov(entry,dict(MODULE=MODULE,BINDING=BINDING,LOG=log,OUT=out,WEIGHTS=weights,
                       install_boundary=boundary,atomic=files.commit,append_file=files.journal)), \
         ov(p,{'MANIFEST':p.ROOT/data['manifest']['path']}), \
         ov(e,{'Budget':meter.metering(key[-1],slot)}), v1.mechanics.scope(first,support=slot is None):
        yield


def worker(mode,expected,args):
    data,_,rows=binding(expected)
    first=runner.checked_first(data,rows)
    pin=os.environ['CRAFT_V2_LAUNCH_SHA']
    if mode=='primary':
        key,path,sha=args
        p.require(key in meter.ORDER and sha==pin,'primary reservation identity')
        log=attempt_paths(key)[2]
        p.require(Path(path)==log/'launch.json','primary reservation path')
        job=p.read(log/'launch.json',pin)
        p.require(job['key']==key and job['binding_sha256']==expected and job['boot_id']==files.boot_id(),
                  'CPU launch claim')
        sid,arm=key.split('/')
        with cpu_scope(data,first,key,log,None):
            primary(expected,int(sid),arm)
    else:
        path,digest=args
        job=p.read(Path(path),digest)
        key=f"{job['root']}/{job['arm']}"
        p.require(key in meter.ORDER,'qualification root and arm')
        out,weights,log=attempt_paths(key)
        slot=job['slot']
        p.require(Path(path)==out/f"qualification-{subid(slot,job['attempt'])}"/'job.json','qualifier path')
        with cpu_scope(data,first,key,log,slot):
            qualify_worker(expected,Path(path),digest)


def execute(expected):
    data,_,rows=binding(expected)
    runner.checked_first(data,rows)
    for path in (OUT,LOG,WEIGHTS):
        files.mkdir(path)
    with (LOG/'supervisor.lock').open('x') as handle:
        fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
        p.require(recovery.accounting({r['unit']['key']:r['unit']['counts'] for r in data['retained']},[])['within_cap'], 'full matrix plus billed previous attempt')
        def lane(root):
            return [run_unit(expected,data,k) for k in meter.ORDER if k.startswith(f'{root}/') and k not in FIRST_KEYS]
        with ThreadPoolExecutor(max_workers=4) as pool:
            pins=[item for group in pool.map(lane,p.DEV_ROOTS) for item in group]
        pins.extend(x['unit'] for x in data['retained'])
        pins.sort(key=lambda x:meter.ORDER.index(x['key']))
        cost=recovery.accounting({ref['key']:ref['counts'] for ref in pins},[])
        p.require(len(pins)==16 and cost['within_cap'],'full sealed matrix')
        seal=files.commit(OUT/'seal.json',dict(binding_sha256=expected,units=pins,cost=cost))
        job=LOG/'audit'
        files.mkdir(job)
        claim=files.commit(job/'claim.json',dict(binding=expected,seal=seal,pid=os.getpid()))
        execution=entry.launch([sys.executable,'-m',MODULE,'audit',expected,seal],
            console=job/'audit-worker.log',environment=dict(entry.scoped_env(False),CRAFT_V2_LAUNCH_SHA=claim),
            seconds=data['max_audit_wall_seconds'],rss_limit=data['rss_limit_bytes'])
        auditpath=job/'independent-audit.json'
        result=files.read(auditpath)
        p.require(result['units']==16 and result['episodes']==384 and result['seal_sha256']==seal
                  and result['native_constructs']==result['native_steps']==result['updates']==0,
                  'independent CPU acceptance')
        files.commit(LOG/'completion.json',dict(seal=v1.safe_pin(OUT/'seal.json'),audit=v1.safe_pin(auditpath),
            audit_process=execution,gate=result['gate'],cost=cost,formal_execution_authorized=False))


def audit_worker(expected,seal_digest):
    data,manifest,rows=binding(expected)
    cpu=cpu_device(20261216)
    job=LOG/'audit'
    claim=p.read(job/'claim.json',os.environ['CRAFT_V2_LAUNCH_SHA'])
    p.require(claim==dict(binding=expected,seal=seal_digest,pid=os.getppid()),'independent audit claim')
    sealed=p.read(OUT/'seal.json',seal_digest)
    p.require(sealed['binding_sha256']==expected and len(sealed['units'])==16,'audited seal identity')
    units=[]; dirs={}
    for ref in sealed['units']:
        key=ref['key']
        prior=key in FIRST_KEYS
        out,weights,log=(retained_paths if prior else attempt_paths)(key)
        u,r=checked_unit(out,weights,key,ref['launch'],OLD_SHA if prior else expected)
        p.require(r==ref and files.read(log/'worker-exit.json')['exit_code']==0,'independent journal and unit readback')
        units.append(u)
        dirs[key]=weights
    p.require(sealed['cost']==recovery.accounting({r['key']:r['counts'] for r in sealed['units']},[]),'cumulative costs')
    frames=runner.checked_first(data,rows)
    allowed=(*recovery.read_pins(data),*(path for folder in dirs.values() for path in folder.glob('*.pt')))
    with v1.dev2.override(entry,{'BINDING':BINDING}), v1.dev2.override(p,{'MANIFEST':p.ROOT/data['manifest']['path']}):
        entry.install_boundary(data,writing=(job,),reading=allowed)
    with v1.mechanics.scope(frames),v1.dev2.override(e.public,{'Native':v1.synth.deny_native}):
        result=audit.assess(units,manifest,p.projections(),
                            lambda r,a,sha:files.weight_blob(dirs[f'{r}/{a}'],sha),e.public.Ground(Path(data['assets'])),frames)
    files.commit(job/'independent-audit.json',dict(result,device=cpu,binding=expected,
        seal_sha256=seal_digest,cost=sealed['cost'],formal_payload_reads=0,formal_execution_authorized=False))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=('bind','execute','primary','qualify','audit'))
    parser.add_argument('sha',nargs='?')
    parser.add_argument('args',nargs='*')
    args=parser.parse_args()
    require_cpu()
    sys.addaudithook(v1.block_old_disk)
    with v1.dev2.override(meter,{'CAPS':dict(Counter(recovery.BASE_CAPS)+Counter(recovery.OPS))}):
        if args.mode=='bind':
            p.projections()
            print(files.commit(BINDING,pinned()))
        elif args.mode=='execute':
            execute(args.sha)
        elif args.mode=='audit':
            audit_worker(args.sha,*args.args)
        else:
            worker(args.mode,args.sha,args.args)


if __name__=='__main__':
    main()
