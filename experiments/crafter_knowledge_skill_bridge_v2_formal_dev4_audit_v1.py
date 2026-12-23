"""Independent CPU readback with no environment factory, then predeclared analysis."""
from pathlib import Path
import argparse
import os
import sys

from experiments import crafter_knowledge_skill_bridge_v2_formal_dev4_contract_v1 as c
from experiments import crafter_knowledge_skill_bridge_v2_formal_dev4_analysis_v1 as analysis
from experiments import crafter_knowledge_skill_bridge_v2_formal_dev4_runner_v1 as run

p,e,files,dev=c.p,c.e,c.files,c.dev


def replay(units,merged,roots,views,blob,ground,*,cost):
    p.require(os.environ.get('CUDA_VISIBLE_DEVICES')=='','independent audit hides CUDA')
    by={(u['root'],u['arm']):u for u in units}
    p.require(len(units)==48 and set(by)=={(r,a) for r in roots for a in p.ARMS},'all 48 roots/arms')
    for r in roots:
        _,b,cc,d=[by[r,arm] for arm in p.ARMS]
        p.require(views[r]['C']==views[r]['D'] and b['optimizer']==cc['optimizer']
                  and b['registered']==cc['registered'],'B/C share training, C/D share knowledge')
        for slot in p.SLOTS[:4]:
            p.require([o for o in cc['optimizer'] if o['slot']==slot]==[o for o in d['optimizer'] if o['slot']==slot]
                     and cc['registered'].get(slot)==d['registered'].get(slot),'D removed prior and shares pre-reuse cold fit')
    first,pairs={},{}
    frames=merged['first_rgb']
    coverage={}
    ov=dev.v1.dev2.override
    with ov(e.public,{'Native':dev.v1.synth.deny_native}):
        for u in units:
            r,a=u['root'],u['arm']
            rows=[row for row in merged['rows'] if row['root']==r]
            with c.root_scope(roots,frames,budget=dev.meter.metering(a)):
                coverage[f'{r}/{a}']=dev.audit.audit_unit(u,rows,views[r][a],lambda sha:blob(r,a,sha),ground,first,pairs)
    p.require(all(frames.get(k)==value for k,value in pairs.items()),'exact public first frames before first action')
    # A scientific qualification failure remains a valid observation, not an
    # integrity failure. All failed terminal cases stay in the denominator.
    return dict(analysis.summarize(units,roots,cost=cost,coverage=coverage),
                coverage=coverage,unique_observed_initial_frames=len(first),audit_native_operations=0)


def audit(path,digest,seal_digest,number):
    data,merged,runtime=c.load_authority(path,digest)
    c.validate_inputs(data,merged,runtime)
    p.require(number.isascii() and number.isdecimal() and number==f'{int(number):06d}','audit claim slot')
    job=run.LOG/'independent-audits'/number
    claim=p.read(c.safe(job/'claim.json'),os.environ['FORMAL_DEV4_AUDIT_CLAIM'])
    p.require(claim==dict(parent_pid=os.getppid(),binding_sha256=digest,seal_sha256=seal_digest),
              'independent audit claim')
    seal=p.read(c.safe(run.OUT/'seal.json'),seal_digest)
    done,history,_,cost=run.stocktake(data,digest,recover=False)
    p.require(len(done)==48 and seal==dict(binding_sha256=digest,units=[done[k] for k in data['unit_order']],
                                         attempts=history,cost=cost) and cost['within_cap'],
              'immutable full seal, provenance and cumulative physical ledger')
    units=[c.read_ref(ref['receipt']) for ref in seal['units']]
    dirs={x['key']:run.unit_path(run.attempt_paths(x['attempt'])[2],x['key']) for x in seal['units']}
    knowledge={r:c.views(data,r) for r in data['roots']}
    device=dev.cpu_device(20261216)
    override=dev.v1.dev2.override
    allowed=[c.local_ref(ref,c.ROOT) for unit in seal['units'] for ref in unit['weights']]
    # Write only the audit receipt. Archived training traces/checkpoints remain read-only.
    with override(dev.entry,{'BINDING':path}),override(p,{'MANIFEST':c.local_ref(data['manifest'],c.INPUT)}):
        dev.v1.BASE_BOUNDARY(dict(data,assets=runtime['assets'],native_files=runtime['native_files']),
                            writing=(job,),reading=allowed)
    result=replay(units,merged,data['roots'],knowledge,lambda r,a,sha:files.weight_blob(dirs[f'{r}/{a}'],sha),
                  e.public.Ground(Path(runtime['assets'])),cost=cost)
    files.commit(job/'audit.json',dict(result,device=device,binding_sha256=digest,seal_sha256=seal_digest))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('binding',type=Path)
    parser.add_argument('sha')
    parser.add_argument('seal_sha')
    parser.add_argument('audit_number')
    args=parser.parse_args()
    sys.addaudithook(c.manifest.guard)
    audit(args.binding,args.sha,args.seal_sha,args.audit_number)


if __name__=='__main__':
    main()
