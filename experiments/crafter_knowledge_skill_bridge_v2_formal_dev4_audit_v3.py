"""Independent CPU readback with no environment factory, then predeclared analysis."""
from pathlib import Path
import argparse
import os
import sys

from experiments import crafter_knowledge_skill_bridge_v2_formal_dev4_contract_v1 as c
from experiments.crafter_knowledge_skill_bridge_v2_formal_dev4_audit_v1 import replay
from experiments import crafter_knowledge_skill_bridge_v2_formal_dev4_runner_v3 as run

p,e,files,dev=c.p,c.e,c.files,c.dev


def install_boundary(path, data, runtime, *, writing, reading):
    return run.previous.install_formal_boundary(path, dict(data, assets=runtime['assets'], native_files=runtime['native_files']),
                                       writing=writing, reading=reading)


def audit(path,digest,seal_digest,number):
    data,merged,runtime=run.load_authority(path,digest)
    p.require(number.isascii() and number.isdecimal() and number==f'{int(number):06d}','audit claim slot')
    job=run.AUDITS/number
    claim=p.read(c.safe(job/'claim.json'),os.environ['FORMAL_DEV4_AUDIT_CLAIM'])
    p.require(claim==dict(parent_pid=os.getppid(),binding_sha256=digest,seal_sha256=seal_digest),
              'independent audit claim')
    seal=p.read(c.safe(run.SEAL),seal_digest)
    done,history,_,cost=run.stocktake(data,digest,recover=False)
    p.require(len(done)==48 and seal==dict(binding_sha256=digest,units=[done[k] for k in data['unit_order']],
                                         attempts=history,cost=cost) and cost['within_cap'],
              'immutable full seal, provenance and cumulative physical ledger')
    units=[c.read_ref(ref['receipt']) for ref in seal['units']]
    dirs={x['key']:run.unit_path(run.attempt_paths(x['attempt'])[2],x['key']) for x in seal['units']}
    knowledge={r:c.views(data,r) for r in data['roots']}
    device=dev.cpu_device(20261216)
    allowed=[c.local_ref(ref,c.ROOT) for unit in seal['units'] for ref in unit['weights']]
    # Write only the audit receipt. Archived training traces/checkpoints remain read-only.
    install_boundary(path, data, runtime, writing=(job,), reading=allowed)
    with dev.v1.dev2.override(dev.meter, {'metering': run.budget.metering}):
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
