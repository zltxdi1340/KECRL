"""Targeted virtual-only failure injection: audit both old and adapted qualifications."""
from functools import partial
from pathlib import Path
import os
import subprocess
import sys

from experiments import crafter_knowledge_skill_bridge_v2_formal_dev4_synthetic_v1 as synth

c,p,e,dev,files=synth.c,synth.p,synth.e,synth.dev,synth.files
ROOT=synth.ROOTS[0]
OUT=synth.OUT.with_name('formal-dev4-cpu-fallback-fixture-v1')
MODULE=f'experiments.{p.NAME}_formal_dev4_fallback_fixture_v1'


class NoTreeOutput(e.public.Virtual):
    def step(self,index):
        dx,dy=p.DIRS[self.heading]
        face=(self.pos[0]+dx,self.pos[1]+dy)
        if index==4 and self.progress['stone']>0 and self.cells.get(face)=='tree':
            self.ticks+=1
            return self.public,dict(self.progress),self.ticks>=self.limit
        return super().step(index)


def qualifier(pipe,frames):
    synth.synth.cpu()
    ground=e.public.Ground(synth.synth.ASSETS)
    ov=dev.v1.dev2.override
    with c.root_scope(synth.ROOTS,frames),ov(e.public,{'Native':synth.synth.deny_native}):
        while (item:=pipe.recv()) is not None:
            slot,data,upstream,rows,stage=item
            def factory(row,role,budget,limit):
                p.require(role==p.QUALIFICATION,'fault fixture qualification only')
                cls=NoTreeOutput if stage=='reuse' else e.public.Virtual
                return cls(row,role,budget,limit,ground)
            pipe.send(dev.development.qualification(rows,slot,e.FrozenPolicy(data),
                        {k:e.FrozenPolicy(v) for k,v in upstream.items()},factory,ground))


def read_input():
    obj=files.read(synth.OUT/'inputs.json')
    allrows=obj['manifest']['rows']; view=obj['views'][str(ROOT)]
    return [r for r in allrows if r['root']==ROOT],obj['manifest']['first_rgb'],view['D']


def independent():
    synth.synth.cpu()
    rows,frames,view=read_input()
    unit=files.read(OUT/'receipt.json')
    ov=dev.v1.dev2.override
    ground=e.public.Ground(synth.synth.ASSETS)
    with c.root_scope(synth.ROOTS,frames,budget=dev.meter.metering('D')),ov(e.public,{'Native':synth.synth.deny_native}):
        coverage=dev.audit.audit_unit(unit,rows,view,lambda sha:files.weight_blob(OUT,sha),ground,{}, {})
    probe=unit['reuse_probe'];selected=unit['qualifications']['wood_refill']
    p.require(probe['assessment']['status']=='failed' and probe['assessment']['valid']==48
              and selected['assessment']['status']=='passed' and selected['weights']!=probe['weights'],'fallback coverage')
    fallback=[x for x in unit['optimizer'] if x['slot']=='wood_refill']
    p.require(len(fallback)==1 and fallback[0]['updates']==48 and not unit['extensions'],'no failed extension installed')
    physical=files.entry.ledger_counts(OUT/'virtual-physical.jsonl')
    for q in (probe,*unit['qualifications'].values()):
        physical.update(dev.audit.counts(q['counts']))
    p.require(physical==dev.audit.counts(unit['costs']) and physical[p.QUALIFICATION,'trial']==336,
              'both independent attempts included once')
    files.commit(OUT/'independent-audit.json',dict(fault_fixture=True,native_constructs=0,native_steps=0,
       audit_pid=os.getpid(),first_probe=probe['assessment'],adapted_qualification=selected['assessment'],
       coverage=coverage['passed'],updates=fallback[0]['updates'],qualification_trials=336,
       first_probe_steps=dev.audit.counts(probe['counts'])[p.QUALIFICATION,'step'],
       adapted_steps=dev.audit.counts(selected['counts'])[p.QUALIFICATION,'step'],
       receipt=c.pindoc(OUT/'receipt.json')))


def run():
    synth.synth.cpu()
    OUT.mkdir(exist_ok=False)
    rows,frames,view=read_input()
    ground=e.public.Ground(synth.synth.ASSETS)
    with dev.recovery.cpu_child(qualifier,frames) as pipe, \
         c.root_scope(synth.ROOTS,frames,support=True,budget=dev.meter.metering('D')), \
         dev.v1.dev2.override(e.public,{'Native':synth.synth.deny_native}):
        def qualify(root,arm,slot,actor,upstream,roster,*,attempt):
            pipe.send((slot,actor.data,{k:x.data for k,x in upstream.items()},roster,attempt))
            p.require(pipe.poll(90),'fixture qualification')
            return pipe.recv()
        def save(actor):
            path=OUT/f'{actor.sha256}.pt'
            if not path.exists():
                with path.open('xb') as handle:
                    handle.write(actor.data)
        unit=dev.development.unit(ROOT,'D',view,rows,'cpu',partial(synth.synth.factory,ground),
                  ground,qualify,save,files.journal(OUT/'virtual-physical.jsonl'))
        pipe.send(None)
    files.commit(OUT/'receipt.json',unit)
    subprocess.run([sys.executable,'-m',MODULE,'audit'],cwd=p.ROOT,check=True,timeout=120)
    print(c.pindoc(OUT/'independent-audit.json'))


if __name__=='__main__':
    c.require_cpu()
    sys.addaudithook(c.manifest.guard)
    if sys.argv[1:]==['audit']:
        independent()
    elif not sys.argv[1:]:
        run()
    else:
        raise ValueError('fixture only')
