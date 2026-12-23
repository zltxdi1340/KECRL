"""Full 48-unit CPU exercise on disjoint synthetic root IDs; no native route."""
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path
import argparse
import os
import subprocess
import sys
from time import monotonic

from experiments import crafter_knowledge_skill_bridge_v2_formal_dev4_contract_v1 as c
from experiments import crafter_knowledge_skill_bridge_v2_formal_dev4_audit_v1 as audit

p,e,dev,files,m=c.p,c.e,c.dev,c.files,c.manifest
synth=dev.v1.synth
ROOTS=m.SYNTHETIC_ROOTS
OUT=p.ROOT/'logs'/p.SLUG/'formal-dev4-cpu-synthetic-v2'
MODULE=f'experiments.{p.NAME}_formal_dev4_synthetic_v1'


def domain():
    ground=e.public.Ground(synth.ASSETS)
    devrows,devfirst,assets=m.development_inputs()
    nonterm=m._generate(ROOTS,devrows,devfirst,assets)
    terminal=[]
    for ri,root in enumerate(ROOTS):
        for n in range(24):
            row=m._base_row(root,ri,p.COMPOSITION,'chain',n,808000000+1000*ri+n)
            row['scene_id']=f'fixture-{root}-composition-{n:02d}'
            terminal.append(row)
    rendered=m.rgb.fingerprints(terminal,assets)
    identity=p.digest(p.canonical(m.composition_identity(terminal,rendered)))
    full=m._merge(nonterm,terminal,rendered,identity,roots=ROOTS,dev_rows=devrows,dev_first=devfirst,assets=assets)
    with dev.v1.dev2.override(e.public,{'Native':synth.deny_native}):
        full['first_rgb']=synth.first_frames(full['rows'],ground)
    p.require(len(set(full['first_rgb'].values()))==len(full['rows']),'fixture frame collisions')
    views_root=p.projections()
    views={r:views_root[p.DEV_ROOTS[i%4]] for i,r in enumerate(ROOTS)}
    return full,views


def qualifier(pipe,frames):
    synth.cpu()
    ground=e.public.Ground(synth.ASSETS)
    with c.root_scope(ROOTS,frames),dev.v1.dev2.override(e.public,{'Native':synth.deny_native}):
        while (task:=pipe.recv()) is not None:
            roster,slot,data,upstream=task
            pipe.send(dev.development.qualification(roster,slot,e.FrozenPolicy(data),
                      {k:e.FrozenPolicy(w) for k,w in upstream.items()},partial(synth.factory,ground),ground))


def run_shard(index):
    synth.cpu()
    total=files.read(OUT/'inputs.json')
    full=total['manifest'];views={int(k):v for k,v in total['views'].items()}; frames=full['first_rgb']
    ground=e.public.Ground(synth.ASSETS)
    pins=[]
    with dev.recovery.cpu_child(qualifier,frames) as pipe,dev.v1.dev2.override(e.public,{'Native':synth.deny_native}):
        def qualify(root,arm,slot,actor,upstream,roster,*,attempt):
            pipe.send((roster,slot,actor.data,{name:x.data for name,x in upstream.items()}))
            p.require(pipe.poll(90),'fixture qualification timeout')
            return pipe.recv()

        for r in ROOTS[index::4]:
            root_rows=[row for row in full['rows'] if row['root']==r]
            for arm in p.ARMS:
                home=OUT/'units'/str(r)/arm
                files.mkdir(home)

                def save(actor):
                    path=home/f'{actor.sha256}.pt'
                    if not path.exists():
                        with path.open('xb') as out:
                            out.write(actor.data)

                with c.root_scope(ROOTS,frames,support=True,budget=dev.meter.metering(arm)):
                    unit=dev.development.unit(r,arm,views[r][arm],root_rows,'cpu',partial(synth.factory,ground),
                       ground,qualify,save,files.journal(home/'virtual-physical.jsonl'))
                receipt=home/'receipt.json'
                files.commit(receipt,unit);pins.append(c.pindoc(receipt))
                print(f'synthetic {r}/{arm} sealed',flush=True)
        pipe.send(None)
    files.commit(OUT/f'shard-{index}.json',dict(units=pins))


def audit_shards():
    synth.cpu()
    full=files.read(OUT/'inputs.json')
    seal=files.read(OUT/'seal.json')
    units=[c.read_ref(ref) for ref in seal['units']]
    for u in units:
        path=OUT/'units'/str(u['root'])/u['arm']/'virtual-physical.jsonl'
        # The independent qualifier's receipts are separate from the primary journal.
        physical=files.entry.ledger_counts(path)
        stages=list(u['qualifications'].values())
        if u['reuse_probe'] is not None and u['reuse_probe'] not in stages:
            stages.append(u['reuse_probe'])
        for record in stages:
            physical.update(dev.audit.counts(record['counts']))
        p.require(physical==dev.audit.counts(u['costs']),'fixture qualifier cost reconciliation')
    report=audit.replay(units,full['manifest'],ROOTS,{int(k):v for k,v in full['views'].items()},
        lambda r,a,sha:files.weight_blob(OUT/'units'/str(r)/a,sha),e.public.Ground(synth.ASSETS),
        cost=dict(reservation=c.initial(ROOTS)))
    files.commit(OUT/'independent-audit.json',dict(report,fixture=True,native_constructs=0,native_steps=0,
                                                seal=c.pindoc(OUT/'seal.json'),producer_pid=os.getpid()))


def run():
    OUT.mkdir(exist_ok=False,parents=True)
    start=monotonic()
    full,views=domain()
    files.commit(OUT/'inputs.json',dict(manifest=full,views={str(r):v for r,v in views.items()}))
    def shard(i):
        with (OUT/f'shard-{i}.log').open('x') as stream:
            subprocess.run([sys.executable,'-m',MODULE,'shard',str(i)],cwd=p.ROOT,stdout=stream,
                           stderr=subprocess.STDOUT,check=True,timeout=900)
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(shard,range(4)))
    pins=[ref for i in range(4) for ref in files.read(OUT/f'shard-{i}.json')['units']]
    files.commit(OUT/'seal.json',dict(units=pins))
    subprocess.run([sys.executable,'-m',MODULE,'audit'],cwd=p.ROOT,check=True,timeout=900)
    ref=c.pindoc(OUT/'independent-audit.json');result=c.read_ref(ref)
    p.require(result['units']==48 and result['episodes']==1152 and result['native_constructs']==result['native_steps']==0,
              'full independent exercise')
    print(files.commit(OUT/'completion.json',dict(audit=ref,units=48,episodes=1152,seconds=monotonic()-start,
                                                native_constructs=0,native_steps=0)))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=('run','shard','audit'))
    parser.add_argument('index',type=int,nargs='?')
    args=parser.parse_args()
    c.require_cpu()
    sys.addaudithook(m.guard)
    if args.mode=='run':
        run()
    elif args.mode=='shard':
        p.require(args.index in range(4),'fixture shard')
        run_shard(args.index)
    else:
        audit_shards()


if __name__=='__main__':
    main()
