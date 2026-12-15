"""Development-v2 full execution adapter. Its separate native binding is absent."""
from contextlib import contextmanager
from pathlib import Path
import os
import sys
import tempfile

from experiments import crafter_knowledge_skill_bridge_v2_entry as entry
from experiments import crafter_knowledge_skill_bridge_v2_audit as old_audit
from experiments import crafter_knowledge_skill_bridge_v2_development as old_dev
from experiments import crafter_knowledge_skill_bridge_v2_dev2_audit as audit
from experiments import crafter_knowledge_skill_bridge_v2_dev2_development as dev
from experiments import crafter_knowledge_skill_bridge_v2_dev2_execution as execution
from experiments import crafter_knowledge_skill_bridge_v2_dev2_manifest as layouts
from experiments.crafter_knowledge_skill_bridge_v2_dev2_initial_rgb import fingerprints

p,e=layouts.p,entry.e
MODULE=f'experiments.{p.NAME}_dev2_entry'
BINDING=p.CONFIG/f'{p.NAME}_development_execution_v3.json'
SOURCE_PATHS=entry.SOURCE_PATHS | {f'experiments/{p.NAME}_dev2_{name}.py'
    for name in ('entry','execution','development','audit','manifest','initial_rgb','smoke')}


@contextmanager
def override(obj,values):
    previous={key:getattr(obj,key) for key in values}
    try:
        for key,value in values.items():
            setattr(obj,key,value)
        yield
    finally:
        for key,value in previous.items():
            setattr(obj,key,value)


@contextmanager
def kernel_scope(episode=None):
    actual=episode or execution.Episode
    with override(e,{'ActiveEpisode':actual,'travel':execution.travel}), override(execution,{'Episode':actual}):
        yield


@contextmanager
def full_scope():
    old_binding=entry.binding
    old_boundary=entry.install_boundary
    initial={}
    base_episode=execution.Episode

    class Guarded(base_episode):
        @classmethod
        def open(cls,row,budget,factory,ground,limit):
            p.require(row['scene_id'] in initial,'sealed development-only first frame registry')
            episode=super().open(row,budget,factory,ground,limit)
            p.require(episode.state['rgb_sha256']==initial[row['scene_id']],'native first frame mismatch before action')
            return episode

    def bound(expected):
        data,manifest,rows=old_binding(expected)
        p.require(data['status']=='issued_native_development_only' and data['development_revision']==2
                  and data['formal_payload_access'] is False and data['formal_identity_commitment_sha256']==layouts.FORMAL_COMMITMENT,
                  'central full development-v2 grant')
        runtime=data['runtime']
        p.require(Path(sys.executable)==Path(runtime['executable']['path'])
                  and p.digest(Path(sys.executable).read_bytes())==runtime['executable']['sha256'],
                  'fixed Python interpreter')
        acceptance=p.read_pin(data['native_cpu_smoke_audit'])
        p.require(acceptance['passed'] is True and acceptance['trials']==16 and acceptance['formal_payload_reads']==0,
                  'independently passed CPU native adapter smoke')
        observed=p.read_pin(data['development_initial_rgb'])
        p.require(observed['manifest_sha256']==data['manifest']['sha256']
                  and observed['initial_rgb_sha256']==fingerprints(rows,data['assets']),'pinned initial RGBs')
        initial.update(observed['initial_rgb_sha256'])
        return data,manifest,rows

    def boundary(data,*,writing=(),reading=()):
        old_boundary(data,writing=writing,reading=reading)
        if writing:
            scratch=writing[0]/'worker-scratch'
            scratch.mkdir(exist_ok=True)
            os.environ.update(TMPDIR=str(scratch),TORCHINDUCTOR_CACHE_DIR=str(scratch),TRITON_CACHE_DIR=str(scratch))
            tempfile.tempdir=str(scratch)

    def audited(units,manifest,views,load_weight,ground):
        for unit in units:
            rows=([*unit['terminal'],*(x for v in unit['support'].values() for x in v),
                   *(x for v in unit['retention'].values() for x in v),
                   *(x for v in unit['qualifications'].values() for x in v['trials'])])
            p.require(all(x['observations'][0]['rgb_sha256']==initial[x['scene_id']] for x in rows),
                      'CPU readback of signed initial state')
        result=audit.audit_development(units,manifest,views,load_weight,ground)
        return dict(result,formal_payload_reads=0,guarded_first_frames=True,shared_gpu_coexistence=True)

    paths={name:getattr(entry,name).with_name('development-v2') for name in ('LOG','OUT','WEIGHTS')}
    changes=dict(paths,BINDING=BINDING,MODULE=MODULE,SOURCE_PATHS=SOURCE_PATHS,binding=bound,install_boundary=boundary)
    with override(entry,changes), override(p,{'MANIFEST':layouts.DEV,'validate_manifest':audit.validate_manifest}), \
         override(old_dev,{'unit':dev.unit,'qualification':dev.qualification}), \
         override(old_audit,{'audit_development':audited}), kernel_scope(Guarded):
        yield


if __name__=='__main__':
    with full_scope():
        entry.main()
