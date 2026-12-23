"""Dev4 recovery: preserve and bind the complete failed-A physical ledger."""
from collections import Counter
from contextlib import contextmanager
from functools import partial
from multiprocessing import get_context
from pathlib import Path
from time import monotonic
import argparse
import os
import sys

from experiments import crafter_knowledge_skill_bridge_v2_dev4_entry as v1
from experiments import crafter_knowledge_skill_bridge_v2_dev4_development_v2 as development
from experiments import crafter_knowledge_skill_bridge_v2_dev4_audit_v2 as audit

p,e,meter,files,synth=v1.p,v1.e,v1.meter,v1.files,v1.synth
ROOT=v1.p.ROOT
MODULE=f'experiments.{p.NAME}_dev4_recovery_v2'
BINDING=v1.BINDING.with_name(f'{p.NAME}_development_v4_recovery_execution_v2.json')
NAME='development-v4-recovery01'
OUT,LOG,WEIGHTS=(ROOT/base/p.SLUG/NAME for base in ('results','logs','checkpoints'))
CPU=LOG.with_name('development-v4-cpu-acceptance-v2')
FIRST_BINDING=v1.BINDING
FIRST_SHA='2ec65fd418c743c3adf077c6976f0139f1fecb07bce906909e3dfe8d63dcc76c'
LOSS_PATH=v1.LOG/'attempt-000001-interruption.json'
LOSS_SHA='244ca135edde9c448871143d57c797ab72c1e064e884e1cb7cd5bd723fbd4086'
OPS={'construct':88,'rebuild':88,'reset':88,'trial':88,'total_updates':192,'step':1212}
ACCOUNT=meter.accounting
BASE_CAPS=meter.CAPS.copy()
BASE_INPUTS=v1.pin_inputs
BASE_READ_PINS=v1.read_pins


def interrupted():
    first=p.read(v1.safe_path(FIRST_BINDING),FIRST_SHA)
    p.require(first['revision']==4,'first binding')
    loss=p.read(v1.safe_path(LOSS_PATH),LOSS_SHA)
    p.require(loss['cost']['lower']==loss['cost']['upper']==OPS and loss['sealed'] is False,
              'complete and separate failed launch bill')
    for row in loss['cost']['journals'].values():
        p.require(v1.safe_pin(ROOT/row['pin']['path'])==row['pin'],'original ledger digest')
    return loss['cost']


def accounting(completed, losses):
    return dict(ACCOUNT(completed, [('2026120801/A',dict(lower=OPS,upper=OPS)),*losses]),
                first_attempt=OPS,successful_matrix_caps=BASE_CAPS)


def cpu_qualifier(pipe,frames):
    synth.cpu()
    ground=e.public.Ground(synth.ASSETS)
    with v1.mechanics.scope(frames),v1.dev2.override(e.public,{'Native':synth.deny_native}):
        while (job:=pipe.recv()) is not None:
            roster,slot,blob,upstream=job
            pipe.send(development.qualification(roster,slot,e.FrozenPolicy(blob),
                    {k:e.FrozenPolicy(w) for k,w in upstream.items()},partial(synth.factory,ground),ground))


def cpu_audit(pipe,frames):
    synth.cpu()
    manifest=p.read_pin(synth.MANIFEST)
    seal=files.read(CPU/'seal.json')
    units=[p.read_pin(ref) for ref in seal['units']]
    with v1.mechanics.scope(frames),v1.dev2.override(e.public,{'Native':synth.deny_native}):
        report=audit.assess(units,manifest,p.projections(),lambda r,a,sha:files.weight_blob(
            CPU/'weights'/str(r)/a,sha),e.public.Ground(synth.ASSETS),frames)
    files.commit(CPU/'independent-audit.json',dict(report,synthetic=True,seal=v1.safe_pin(CPU/'seal.json')))
    pipe.send(True)


@contextmanager
def cpu_child(target,frames):
    ctx=get_context('spawn')
    parent,child=ctx.Pipe()
    proc=ctx.Process(target=target,args=(child,frames))
    proc.start()
    child.close()
    try:
        yield parent
        proc.join(20)
        p.require(proc.exitcode==0,'independent CPU worker exit')
    finally:
        parent.close()
        if proc.is_alive():
            proc.terminate()
            proc.join()


def synthetic():
    synth.cpu()
    CPU.mkdir(exist_ok=False)
    start=monotonic()
    manifest=p.read_pin(synth.MANIFEST);rows=audit.validate_manifest(manifest)
    views=p.projections()
    ground=e.public.Ground(synth.ASSETS)
    frames=synth.first_frames(rows,ground)
    p.require(len(set(frames.values()))==1888,'virtual scene separation')
    pins=[]
    with cpu_child(cpu_qualifier,frames) as pipe, v1.mechanics.scope(frames,support=True), \
         v1.dev2.override(e.public,{'Native':synth.deny_native}):
        def qualify(root,arm,slot,actor,upstream,roster,*,attempt):
            pipe.send((roster,slot,actor.data,{k:a.data for k,a in upstream.items()}))
            p.require(pipe.poll(90),'CPU qualification timeout')
            return pipe.recv()

        for key in meter.ORDER:
            rid,arm=key.split('/');root=int(rid)
            weights=CPU/'weights'/rid/arm
            weights.mkdir(parents=True)

            def save(actor):
                path=weights/f'{actor.sha256}.pt'
                if not path.exists():
                    path.write_bytes(actor.data)

            with v1.dev2.override(e,{'Budget':meter.metering(arm)}):
                unit=development.unit(root,arm,views[root][arm],rows,'cpu',partial(synth.factory,ground),
                                      ground,qualify,save)
            path=CPU/f'{rid}-{arm}.json'
            files.commit(path,unit);pins.append(v1.safe_pin(path))
            print(f'{key}: dev4 synthetic {len(pins)}/16',flush=True)
        pipe.send(None)
    files.commit(CPU/'seal.json',dict(units=pins))
    with cpu_child(cpu_audit,frames) as pipe:
        p.require(pipe.poll(600) and pipe.recv(),'independent CPU readback')
    files.commit(CPU/'completion.json',dict(units=16,episodes=384,seconds=monotonic()-start,
        audit=v1.safe_pin(CPU/'independent-audit.json'),native_steps=0,native_constructs=0))


def pin_inputs():
    data=BASE_INPUTS()
    loss=interrupted()
    receipt=files.read(CPU/'completion.json')
    report=p.read_pin(receipt['audit'])
    p.require(receipt['units']==16 and receipt['episodes']==384 and report['synthetic'] is True
              and report['native_constructs']==report['native_steps']==report['updates']==0,'CPU integrity replay required')
    return dict(data,schema='crafter-bridge-v2-dev4-native-recovery-v2',recovery_of=v1.safe_pin(FIRST_BINDING),
                interruption=v1.safe_pin(LOSS_PATH),interruption_counts=loss['upper'],
                cpu_acceptance=v1.safe_pin(CPU/'completion.json'),cpu_audit=receipt['audit'],
                matrix_caps=BASE_CAPS,
                sources=[*data['sources'],*(v1.safe_pin(Path(f)) for f in (__file__,audit.__file__,development.__file__))])


def read_pins(data):
    return (*BASE_READ_PINS(data),*(ROOT/data[k]['path'] for k in ('recovery_of','interruption','cpu_acceptance','cpu_audit')))


@contextmanager
def runtime_scope():
    ov=v1.dev2.override
    with ov(v1,dict(MODULE=MODULE,BINDING=BINDING,OUT=OUT,LOG=LOG,WEIGHTS=WEIGHTS,
                    audit=audit,development=development,pin_inputs=pin_inputs,read_pins=read_pins)), \
         ov(meter,dict(CAPS=dict(Counter(BASE_CAPS)+Counter(OPS)),accounting=accounting)),v1.runtime_scope():
        yield


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=('synthetic','bind','execute','primary','qualify','audit'))
    parser.add_argument('sha',nargs='?')
    parser.add_argument('args',nargs='*')
    args=parser.parse_args()
    sys.addaudithook(v1.block_old_disk)
    if args.mode=='synthetic':
        synthetic()
        return
    with runtime_scope():
        if args.mode=='bind':
            p.require(not args.sha and not args.args and os.environ.get('CUDA_VISIBLE_DEVICES')=='','hidden CUDA binding')
            p.projections()
            print(files.commit(BINDING,pin_inputs()))
        elif args.mode=='execute':
            p.require(not args.args,'exact execution invocation')
            v1.runner.execute(args.sha)
        elif args.mode=='audit':
            v1.runner.audit_worker(args.sha,*args.args)
        else:
            v1.worker(args.mode,args.sha,args.args)


if __name__=='__main__':
    main()
