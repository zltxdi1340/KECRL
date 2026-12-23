"""48-unit, CPU-only formal supervisor. SHA approval is required before any payload."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, nullcontext
import argparse
import fcntl
from functools import lru_cache
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from time import monotonic, sleep
from types import SimpleNamespace
from threading import RLock

from experiments import crafter_knowledge_skill_bridge_v2_formal_dev4_contract_v1 as c
from experiments import libero_process_watchdog_v2 as watchdog

p,files,e,dev=c.p,c.files,c.e,c.dev
MODULE=f'experiments.{p.NAME}_formal_dev4_runner_v2'
_SEAL_LOCK=RLock()
NAMESPACE = 'formal-dev4-native-v2'
BINDING = c.BINDING_PATH.with_name(f'{p.NAME}_formal_dev4_cpu_execution_binding_v2.json')
V1_PIN = '312236d94840b1212e58f56c6905a4b98d0c5d432f09cd821712c99a7a104c7b'
MERGED_PIN = '40951a23f2d96bd8c35e37fc9855cc2736b251be51d2a6037967921ca7eca187'
OUT,LOG,WEIGHTS=(c.ROOT/folder/p.SLUG/NAMESPACE for folder in ('results','logs','checkpoints'))


def source_pins():
    audit = c.ROOT / 'experiments' / f'{p.NAME}_formal_dev4_audit_v2.py'
    return sorted([*c.source_pins(), c.pindoc(Path(__file__)), c.pindoc(audit)], key=lambda ref: ref['path'])


@lru_cache(maxsize=1)
def load_authority(path, digest):
    c.require_cpu()
    p.require(c.safe(path) == BINDING and c.manifest.hash_ok(digest),
              'v2 central binding plus out-of-band SHA required')
    signed = p.read(path, digest)
    data = signed.copy()
    p.require(data.pop('output_namespace') == NAMESPACE and data['schema'] == 'crafter-bridge-v2-formal-dev4-cpu-v2',
              'v2 schema and fresh output namespace')
    previous = data.pop('supersedes')
    old = p.read(c.safe(c.BINDING_PATH), V1_PIN)
    p.require(previous['binding_sha256'] == V1_PIN and previous['namespace'] == c.NAME
              and previous['interrupted_attempts'] == 16
              and previous['physical_upper'] == dict.fromkeys(old['caps'], 0),
              'v1 zero-cost interruption required')
    p.require(data.pop('sources') == source_pins(), 'v2 source closure changed')
    data.update(schema=old['schema'], sources=old['sources'])
    c.validate_header(data)
    p.require(data == old and data['manifest']['sha256'] == MERGED_PIN,
              'v2 must use the signed v1 scientific inputs and budget')
    runtime = c.dev4_input()
    p.require(c.read_ref(c.ANALYSIS) == c.analysis.ANALYSIS, 'analysis bytes drift')
    for ref in (runtime['runtime']['executable'], *runtime['native_files']):
        p.require(p.digest(c.safe(ref['path']).read_bytes()) == ref['sha256'], 'runtime or native asset changed')
    p.require(Path(sys.executable) == Path(runtime['runtime']['executable']['path']), 'wrong interpreter')
    c.read_ref(data['knowledge_seal'], c.INPUT)
    # The v1 signed matrix was already merged and checked. Verify its bytes without rebuilding it.
    merged = c.read_ref(data['manifest'], c.INPUT)
    p.require(merged['roots'] == data['roots'] and merged['schema'] == 'crafter-bridge-v2-formal-dev4-four-roles-v1'
              and merged['composition_identity_sha256'] == data['composition_identity_sha256'],
              'centrally merged manifest identity')
    return signed, merged, runtime


def install_formal_boundary(binding, data, *, writing=(), reading=()):
    """Install the file allowlist from accepted formal pins under any root scope."""
    reads = {c.safe(binding), c.safe(p.FRAMEWORK), *(c.safe(x) for x in reading)}
    reads.update(c.local_ref(data[key], c.INPUT) for key in ('manifest', 'knowledge_seal'))
    reads.update(c.local_ref(ref, c.ROOT) for ref in data['sources'])
    native_dir = c.safe(data['assets']).parent
    for ref in data['native_files']:
        path = c.safe(ref['path'])
        p.require(path.is_relative_to(native_dir) and p.digest(path.read_bytes()) == ref['sha256'],
                  'native dependency closure')
        reads.add(path)
    for module in ('experiments', 'src', 'src/skills'):
        reads.add(c.safe(c.ROOT / module / '__init__.py'))
    boundary = e.public.p.base.FileBoundary(reads, tuple(c.safe(x) for x in writing), native_dir)
    sys.addaudithook(boundary.hook)
    return boundary


def install_worker_boundary(binding, data, *, writing, reading):
    boundary = install_formal_boundary(binding, data, writing=writing, reading=reading)
    scratch = writing[0] / 'worker-scratch'
    scratch.mkdir(exist_ok=True)
    os.environ.update(TMPDIR=str(scratch), TORCHINDUCTOR_CACHE_DIR=str(scratch), TRITON_CACHE_DIR=str(scratch))
    tempfile.tempdir = str(scratch)
    return boundary


def attempt_paths(number):
    p.require(type(number) is int and 1<=number<=192,'fixed attempt domain')
    return tuple(base/'attempts'/f'{number:06d}' for base in (OUT,LOG,WEIGHTS))


def unit_path(base,key):
    return c.safe(base.joinpath(*key.split('/')))


def ledger(base,key):
    folder=unit_path(base,key)
    candidates=[folder/'physical.jsonl',*(folder/f'qualification-{slot}'/'physical.jsonl' for slot in c.QUAL_ROLES)]
    journals={str(x.relative_to(folder)):dict(pin=c.pindoc(x),**files.ledger_prefix(x)) for x in candidates if x.is_file()}
    lower,upper=(files.budget(files.add_rows(x[k] for x in journals.values())) for k in ('finished','began'))
    cap=c.unitcap(key)
    if any(x['uncertain_tail'] for x in journals.values()):
        upper=cap
    p.require(all(0<=lower[k]<=upper[k]<=cap[k] for k in cap),'physical prefix cap drift')
    return dict(lower=lower,upper=upper,journals=journals)


def account(data,completed,losses):
    lo,hi=Counter(),Counter()
    for record in completed.values():
        lo.update(record['counts']);hi.update(record['counts'])
    for record in losses:
        lo.update(record['lower']);hi.update(record['upper'])
    pending=set(data['unit_order'])-set(completed)
    reservation=hi+sum((Counter(data['unit_caps'][k]) for k in pending),Counter())
    caps=data['caps']
    return dict(lower={k:lo[k] for k in caps},upper={k:hi[k] for k in caps},caps=caps,
                reserved_with_remaining={k:reservation[k] for k in caps},
                within_cap=all(reservation[k]<=caps[k] for k in caps))


@contextmanager
def exclusive(path):
    with c.safe(path).open('a+b') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        yield lock


def unit_seal(number,key,claim,digest,roots):
    out,log,weights=attempt_paths(number)
    with _SEAL_LOCK,dev.v1.dev2.override(dev.meter,{'ORDER':c.order(roots)}):
        _,saved=dev.checked_unit(unit_path(out,key),unit_path(weights,key),key,claim,digest)
    trace=ledger(out,key)
    p.require(trace['lower']==trace['upper']==saved['counts']
              and all(not v['uncertain_tail'] and v['unknown_completion'] is None for v in trace['journals'].values()),
              'cannot seal ill-formed or in-flight physical journal')
    unit=unit_path(out,key)
    weights_dir=unit_path(weights,key)
    all_q=[pindoc for sub in sorted(unit.glob('qualification-*')) for pindoc in
           (c.pindoc(sub/'job.json'),c.pindoc(sub/'receipt.json'))]
    model_refs=[c.pindoc(path) for path in sorted(weights_dir.glob('*.pt'))]
    p.require(all(Path(ref['path']).stem==ref['sha256'] for ref in model_refs),'frozen Policy content filename')
    return dict(saved,attempt=number,device=c.pindoc(unit/'device.json'),qualification=all_q,
                physical=[v['pin'] for v in trace['journals'].values()],weights=model_refs)


def stocktake(data,digest,*,recover,validate=None):
    """Measure started attempts once. A fully written intact unit is never rerun."""
    validate=unit_seal if validate is None else validate
    done,losses,counts,history={},[],Counter(),[]
    parent=LOG/'attempts'
    # A crash between mkdir and the immutable claim has consumed no operations.
    folders=sorted(x for x in parent.iterdir() if x.is_dir()) if parent.exists() else []
    for number,folder in enumerate(folders,1):
        out,log,_=attempt_paths(number)
        p.require(folder==log,'attempt index gap')
        claim_path=log/'launch.json'
        if not claim_path.exists():
            unused=log/'unused.json'
            p.require(not out.exists() and not (attempt_paths(number)[2]).exists(),'ambiguous unclaimed attempt')
            expected=dict(attempt=number,binding_sha256=digest)
            if unused.exists():
                p.require(files.read(unused)==expected,'unused reservation binding mismatch')
            else:
                p.require(recover,'unclosed reservation seen by independent audit')
                with exclusive(log/'worker.lock'):
                    p.require(not claim_path.exists(),'claim published during recovery')
                    files.commit(unused,expected)
            history.append(dict(attempt=number,unused=c.pindoc(unused)))
            continue
        claim=c.pindoc(claim_path); obj=c.read_ref(claim)
        key=obj['key'];counts[key]+=1
        p.require(key in data['unit_order'] and key not in done and obj['attempt']==number
                  and obj['binding_sha256']==digest and obj['device']=='cpu'
                  and obj['reservation']==data['unit_caps'][key] and counts[key]<=data['max_attempts_per_unit'],
                  'attempt binding/reservation/logical unit mismatch')
        unit=unit_path(out,key); stage=log/'unit-seal.json'; loss=log/'interruption.json'
        p.require(not (stage.exists() and loss.exists()),'terminal seal plus interruption')
        if stage.exists():
            checked=validate(number,key,claim,digest,data['roots'])
            p.require(files.read(stage)==checked,'completed unit readback SHA mismatch')
            done[key]=checked
            history.append(dict(attempt=number,key=key,seal=c.pindoc(stage)))
        elif loss.exists():
            bill=ledger(out,key)
            p.require(files.read(loss)==bill and not (unit/'receipt.json').exists(),'interrupted ledger drift')
            losses.append(bill);history.append(dict(attempt=number,key=key,interruption=c.pindoc(loss)))
        else:
            p.require(recover,'non-terminal attempt seen by read-only audit')
            with exclusive(log/'worker.lock'):
                if (unit/'receipt.json').exists():
                    checked=validate(number,key,claim,digest,data['roots'])
                    files.commit(stage,checked);done[key]=checked
                    history.append(dict(attempt=number,key=key,seal=c.pindoc(stage)))
                else:
                    bill=ledger(out,key);files.commit(loss,bill);losses.append(bill)
                    history.append(dict(attempt=number,key=key,interruption=c.pindoc(loss)))
    return done,history,counts,account(data,done,losses)


def spawn(command,console,env,*,wall,rss,lock=None):
    # Lock is inherited by the primary and its qualifier. If the supervisor is
    # killed, no restart can archive an active orphan or replay its unit.
    start=monotonic()
    with c.safe(console).open('x') as stream:
        inherited=() if lock is None else (lock.fileno(),)
        with subprocess.Popen(command,cwd=c.ROOT,env=env,stdout=stream,stderr=subprocess.STDOUT,
                              start_new_session=True,pass_fds=inherited) as proc:
            peak=0
            try:
                while proc.poll() is None:
                    peak=max(peak,watchdog.process_rss(proc.pid))
                    p.require(peak<=rss and monotonic()-start<=wall,'formal process limit')
                    sleep(.3)
                p.require(proc.returncode==0,f'worker failed; see {console}')
            except BaseException:
                watchdog._terminate(proc)
                raise
    return dict(pid=proc.pid,exit_code=0,seconds=monotonic()-start,peak_tree_rss=peak,console=c.pindoc(console))


def _start(data,digest,number,key,path):
    out,log,weights=attempt_paths(number)
    files.mkdir(log)
    with exclusive(log/'worker.lock') as fd:
        sha=files.commit(log/'launch.json',dict(attempt=number,key=key,binding_sha256=digest,device='cpu',
                  supervisor_pid=os.getpid(),boot_id=files.boot_id(),reservation=data['unit_caps'][key]))
        print(f'formal dev4 {key}: attempt {number:06d}',flush=True)
        env=dict(dev.entry.scoped_env(False),FORMAL_DEV4_LOCK=str(fd.fileno()),FORMAL_DEV4_CLAIM=sha)
        result=spawn([sys.executable,'-m',MODULE,'primary',str(path),digest,str(number),key],log/'worker.log',env,
                    wall=data['max_unit_seconds'],rss=data['rss_limit_bytes'],lock=fd)
        files.commit(log/'worker-exit.json',result)
        seal=unit_seal(number,key,c.pindoc(log/'launch.json'),digest,data['roots'])
        files.commit(log/'unit-seal.json',seal)


def next_wave(data,completed,workers):
    """One serial arm at a time per root. Worker count cannot alter scientific pairing."""
    roots=set()
    wave=[]
    for key in data['unit_order']:
        root=key.split('/')[0]
        if key not in completed and root not in roots:
            wave.append(key)
            roots.add(root)
        if len(wave)==workers:
            break
    return wave


def execute(path,digest,workers):
    data,merged,runtime=load_authority(path,digest)
    p.require(1<=workers<=data['max_workers'],'CPU root worker cap')
    for folder in (OUT,LOG,WEIGHTS):
        files.mkdir(folder)
    with exclusive(LOG/'supervisor.lock'):
        while True:
            done,history,tried,cost=stocktake(data,digest,recover=True)
            p.require(cost['within_cap'],'remaining units plus physical retries exceed bound upper limit')
            if len(done)==48:
                break
            wave=next_wave(data,done,workers)
            p.require(wave and all(tried[k]<data['max_attempts_per_unit'] for k in wave),'attempt cap')
            reservations=[(len(history)+i+1,key) for i,key in enumerate(wave)]
            # Allocate indices serially, so a hard stop cannot leave a gap.
            for n,_ in reservations:
                files.mkdir(attempt_paths(n)[1])
            with ThreadPoolExecutor(max_workers=workers) as pool:
                jobs=[pool.submit(_start,data,digest,n,key,path) for n,key in reservations]
                # No retry within a run. Already launched workers leave separate physical journals.
                for job in jobs:
                    job.result()
        seal=dict(binding_sha256=digest,units=[done[k] for k in data['unit_order']],attempts=history,cost=cost)
        saved=OUT/'seal.json'
        if saved.exists():
            p.require(files.read(saved)==seal,'immutable 48-unit seal mismatch')
        else:
            files.commit(saved,seal)
        audit_digest=c.pindoc(saved)['sha256']
        finished=LOG/'completion.json'
        if finished.exists():
            result=files.read(finished)
            report=c.read_ref(result['audit'])
            p.require(result['seal']==c.pindoc(saved) and report['seal_sha256']==audit_digest
                      and report['binding_sha256']==digest,'completed independent audit drift')
            return result
        files.mkdir(LOG/'independent-audits')
        job=files.next_dir(LOG/'independent-audits')
        claim=files.commit(job/'claim.json',dict(parent_pid=os.getpid(),binding_sha256=digest,seal_sha256=audit_digest))
        run=spawn([sys.executable,'-m',f'experiments.{p.NAME}_formal_dev4_audit_v2',
                   str(path),digest,audit_digest,job.name],job/'audit.log',
                  dict(dev.entry.scoped_env(False),FORMAL_DEV4_AUDIT_CLAIM=claim),
                  wall=data['max_audit_seconds'],rss=data['rss_limit_bytes'])
        pin=c.pindoc(job/'audit.json');report=c.read_ref(pin)
        p.require(report['units']==48 and report['episodes']==1152 and report['seal_sha256']==audit_digest
                  and report['binding_sha256']==digest and report['audit_native_operations']==0,
                  'independent audit completion')
        files.commit(finished,dict(seal=c.pindoc(saved),audit=pin,process=run))
        return files.read(finished)


def worker(args):
    data,merged,runtime=load_authority(args.binding,args.sha)
    number,key=args.attempt,args.unit
    p.require(key in data['unit_order'],'foreign logical unit')
    root,arm=key.split('/')
    root=int(root)
    out,log,weights=attempt_paths(number)
    claim_sha=os.environ['FORMAL_DEV4_CLAIM']
    claim=p.read(log/'launch.json',claim_sha)
    fd=int(os.environ['FORMAL_DEV4_LOCK'])
    pin=c.safe(log/'worker.lock').stat()
    inherited=os.fstat(fd)
    p.require((pin.st_dev,pin.st_ino)==(inherited.st_dev,inherited.st_ino)
              and claim['boot_id']==files.boot_id() and claim['key']==key and claim['attempt']==number
              and claim['binding_sha256']==args.sha,'live locked attempt and binding')
    # Workers receive one root's schedule; the Policy itself only gets public frames.
    rows=[r for r in merged['rows'] if r['root']==root]
    assets=runtime['assets']
    state=dict(data,assets=assets,native_files=runtime['native_files'],max_unit_wall_seconds=data['max_unit_seconds'])
    item=unit_path(out,key)
    slot=None
    if args.mode=='qualify':
        job=c.safe(args.job)
        j=p.read(job,args.job_sha)
        slot=j['slot']
        p.require(job==item/f"qualification-{dev.subid(slot,j['attempt'])}"/'job.json'
                  and j['root']==root and j['arm']==arm,'qualifier limited to claimed root/arm/slot')
    else:
        p.require(claim['supervisor_pid']==os.getppid(),'independent supervisor ancestry')
        files.mkdir(out/str(root));files.mkdir(weights/str(root))
    os.environ['CRAFT_V2_LAUNCH_SHA']=claim_sha
    root_views=c.views(data,root) if slot is None else {}
    frames={r['scene_id']:merged['first_rgb'][r['scene_id']] for r in rows}
    override=dev.v1.dev2.override

    def boundary(document,*,writing=(),reading=()):
        install_worker_boundary(args.binding,document,writing=writing,reading=reading)

    def qualify_subprocess(command,**kw):
        base=[sys.executable,'-m',MODULE,'qualify',str(args.binding),args.sha,str(number),key]
        p.require(command[:5]==[sys.executable,'-m',MODULE,'qualify',args.sha],'qualification subprocess route')
        p.require(len(command)==7,'expected qualifier job and SHA')
        spool=str(Path(os.environ['BRIDGE_SSD_STORE'])/'tmp')
        kw['env']=dict(kw['env'],TMPDIR=spool,TEMP=spool,TMP=spool)
        return subprocess.run([*base,*command[-2:]],pass_fds=(fd,),**kw)

    pins=dict(MODULE=MODULE,BINDING=args.binding,OUT=out,LOG=log,WEIGHTS=weights,
              atomic=files.commit,append_file=files.journal,install_boundary=boundary)
    with override(dev,dict(binding=lambda expected:(state,merged,rows),MODULE=MODULE,
                           subprocess=SimpleNamespace(run=qualify_subprocess,STDOUT=subprocess.STDOUT))),override(dev.entry,pins), \
            override(p,{'projections':lambda:{root:root_views},'MANIFEST':c.local_ref(data['manifest'],c.INPUT)}), \
            c.root_scope(data['roots'],frames,support=slot is None,budget=dev.meter.metering(arm,slot)):
        if slot is None:
            dev.primary(args.sha,root,arm)
        else:
            dev.qualify_worker(args.sha,job,args.job_sha)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=('execute','primary','qualify'))
    parser.add_argument('binding',type=Path)
    parser.add_argument('sha')
    parser.add_argument('attempt',type=int,nargs='?')
    parser.add_argument('unit',nargs='?')
    parser.add_argument('job',type=Path,nargs='?')
    parser.add_argument('job_sha',nargs='?')
    parser.add_argument('--workers',type=int,default=4)
    args=parser.parse_args()
    sys.addaudithook(c.manifest.guard)
    if args.mode=='execute':
        p.require(args.attempt is None,'no scope changes via CLI')
        execute(args.binding,args.sha,args.workers)
    else:
        worker(args)


if __name__=='__main__':
    main()
