"""Pinned formal authority, SSD-only paths, immutable dev4 mechanics."""
from collections import Counter
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path
import json
import os
import stat
import sys

from experiments import crafter_knowledge_skill_bridge_v2_formal_dev4_manifests_v1 as manifest
from experiments import crafter_knowledge_skill_bridge_v2_formal_dev4_analysis_v1 as analysis
from experiments import crafter_knowledge_skill_bridge_v2_dev4_cpu_native_recovery_v4 as dev

p,files,e=manifest.p,manifest.files,dev.e
ROOT=p.ROOT
NAME='formal-dev4-native-v1'
INPUT=ROOT/'results'/p.SLUG/'formal-dev4-central-inputs-v1'
BINDING_PATH=ROOT/'configs'/f'{p.NAME}_formal_dev4_cpu_execution_binding_v1.json'
DEV4_BINDING=dict(path='configs/crafter_knowledge_skill_bridge_v2_development_v4_cpu_native_recovery_execution_v4.json',
                  sha256='6c3f5f97527fb2ace4319d1f72552e25b0fbdefb57b7d1a5d0244671f8bf9e2c')
NONTERM=dict(path=(manifest.OUTPUT/'nonterminal-manifest.json').relative_to(ROOT).as_posix(),
             sha256='fd49d4e88b484022c623eb7104336f291098705bd66a6b2ccaa0f4fdf627920d')
ANALYSIS=dict(path=analysis.CONFIG.relative_to(ROOT).as_posix(),
              sha256='2a630a767ec0ffbe6f690aa69f99dc18fee98e2cec92b3a86bad3d6605b70447')
CREDIT=dict.fromkeys(dev.meter.TRIAL_OPS,19200)|dict(step=244224,total_updates=18432)
POLICY=dict(encoder='detour-sequence-dev4-facing-contact',features=248,cold_steps=48,adam_lr=.018,
            extra_prior_updates=0,reuse_slot='wood_refill',reuse_module='wood_open',
            qualification_trials=48,wilson_lower=.8,adapt_fallback=True,clock='witness_v2')
DEV_ANCHOR=p.DEV_ROOTS[0]
QUAL_ROLES=(*p.SLOTS,'chain','wood_refill-reuse')


def require_cpu():
    spool=ROOT/'logs'/p.SLUG/'formal-dev4-storage-v1'
    p.require(os.environ.get('BRIDGE_SSD_STORE')==str(spool)
              and safe(os.environ['TMPDIR'])==spool/'tmp'
              and safe(os.environ['XDG_CACHE_HOME'])==spool/'cache','dev4 SSD cache/tmp wrapper required')
    p.require(ROOT==Path('/home/zl202621/kecrl_ssd/KECRL') and os.environ.get('KECRL_ROOT')==str(ROOT)
              and all(os.environ.get(k)==v for k,v in dict(CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',
                    MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1').items())
              and sys.dont_write_bytecode and sys.flags.optimize==0,'SSD wrapped single-thread CPU only')


def safe(path):
    """Only verified local inputs; reject symlink components without following them."""
    path=Path(path)
    p.require(path.is_absolute() and '..' not in path.parts and not path.is_relative_to('/data')
              and 'central-formal-custody-v1' not in path.parts,'retired disk, traversal or custody path')
    prefix=Path(path.anchor)
    for part in path.parts[1:]:
        prefix/=part
        try:
            mode=prefix.lstat().st_mode
        except FileNotFoundError:
            break  # may be a new output location
        p.require(not stat.S_ISLNK(mode),'symlink artifact path forbidden')
    return path


def pindoc(path):
    return files.entry.pin(safe(path))


def local_ref(ref,where):
    p.require(isinstance(ref,dict) and set(ref)=={'path','sha256'} and manifest.hash_ok(ref['sha256'])
              and isinstance(ref['path'],str) and not Path(ref['path']).is_absolute(),'invalid SSD pin')
    path=safe(ROOT/ref['path'])
    p.require(path.is_relative_to(where),'input pin outside staging scope')
    return path


def read_ref(ref,where=ROOT):
    return p.read(local_ref(ref,where),ref['sha256'])


def order(roots):
    return tuple(f'{r}/{a}' for i,r in enumerate(roots) for a in p.ARMS[i%4:]+p.ARMS[:i%4])


def unitcap(key):
    return dev.meter.unit_caps(f'{DEV_ANCHOR}/{key[-1]}')


def initial(roots):
    return dict(sum((Counter(unitcap(k)) for k in order(roots)),Counter()))


def dev4_input():
    return read_ref(DEV4_BINDING)


def source_pins():
    old=dev4_input()['sources']
    for ref in old:
        p.require(pindoc(local_ref(ref,ROOT))==ref,'frozen dev4 source changed')
    added=(p.ROOT/'experiments'/f'{p.NAME}_formal_dev4_{suffix}_v1.py' for suffix in
           ('manifests','contract','analysis','runner','audit'))
    return sorted([*old,*(pindoc(path) for path in added),
        pindoc(ROOT/'scripts/crafter_knowledge_skill_bridge_v2_formal_dev4_storage_v1.sh')],key=lambda x:x['path'])


def validate_header(data,*,native=True):
    expected=manifest.framework_roots() if native else manifest.SYNTHETIC_ROOTS
    p.require(set(data)=={'schema','status','backend','execution_allowed','roots','device','threads',
              'dev4','policy','sources','analysis','nonterminal','manifest','composition_identity_sha256',
              'knowledge_seal','knowledge','unit_order','unit_caps','caps','max_attempts_per_unit',
              'max_workers','max_unit_seconds','max_audit_seconds','rss_limit_bytes'},
              'exact central binding schema')
    p.require(data['schema']=='crafter-bridge-v2-formal-dev4-cpu-v1'
              and data['status']==('central_signed_formal_execution' if native else 'synthetic_test_only')
              and data['backend']==('native' if native else 'synthetic') and data['execution_allowed'] is True
              and data['device']=='cpu' and type(data['threads']) is int and data['threads']==1
              and data['roots']==list(expected) and data['dev4']==DEV4_BINDING and data['policy']==POLICY
              and data['analysis']==ANALYSIS and data['unit_order']==list(order(expected))
              and data['unit_caps']=={k:unitcap(k) for k in order(expected)}
              and (not native or data['nonterminal']==NONTERM) and manifest.hash_ok(data['composition_identity_sha256']),
              'central freeze/device/development mismatch')
    caps=data['caps']; base=initial(expected)
    p.require(set(caps)==set(base) and all(type(x) is int and base[k]<=x<=CREDIT[k] for k,x in caps.items())
              and type(data['max_attempts_per_unit']) is int and 1<=data['max_attempts_per_unit']<=2
              and type(data['max_workers']) is int and 1<=data['max_workers']<=12
              and type(data['max_unit_seconds']) is int and 0<data['max_unit_seconds']<=900
              and type(data['max_audit_seconds']) is int and 0<data['max_audit_seconds']<=1800
              and type(data['rss_limit_bytes']) is int and 0<data['rss_limit_bytes']<=dev4_input()['rss_limit_bytes'],
              'authorized physical and process caps')
    p.require(set(data['knowledge'])=={str(r) for r in expected},'all 12 knowledge view pins')
    if native:
        spec=p.framework()['knowledge']
        seal=data['knowledge_seal']
        p.require(seal['sha256']==spec['seal']['sha256'],'historic seal SHA')
        local_ref(seal,INPUT)
        for declaration in spec['formal_roots']:
            r=str(declaration['seed']); record=data['knowledge'][r]
            p.require(set(record)=={'primary','projections'} and record['primary']['sha256']==declaration['primary']['sha256']
                      and record['projections']=={k:v['selected_projection_sha256'] for k,v in declaration['views'].items()},
                      'primary and projection pins must match original scientific framework')
            local_ref(record['primary'],INPUT)
        local_ref(data['manifest'],INPUT)
    return expected


def binding_candidate(*,merged_pin,composition_identity_sha256,knowledge_seal_pin,
                      primary_pins,max_workers=4,max_attempts_per_unit=2,caps=None):
    """Build an unsigned proposal from central-supplied pins. No payload is opened."""
    roots=manifest.framework_roots()
    knowledge={}
    for spec in p.framework()['knowledge']['formal_roots']:
        key=str(spec['seed'])
        knowledge[key]=dict(primary=primary_pins[key],
            projections={k:v['selected_projection_sha256'] for k,v in spec['views'].items()})
    data=dict(schema='crafter-bridge-v2-formal-dev4-cpu-v1',status='central_signed_formal_execution',
        backend='native',execution_allowed=True,roots=list(roots),device='cpu',threads=1,dev4=DEV4_BINDING,
        policy=POLICY,sources=source_pins(),analysis=ANALYSIS,nonterminal=NONTERM,manifest=merged_pin,
        composition_identity_sha256=composition_identity_sha256,knowledge_seal=knowledge_seal_pin,
        knowledge=knowledge,unit_order=list(order(roots)),unit_caps={key:unitcap(key) for key in order(roots)},
        caps=initial(roots) if caps is None else caps,max_attempts_per_unit=max_attempts_per_unit,
        max_workers=max_workers,max_unit_seconds=900,max_audit_seconds=1800,
        rss_limit_bytes=dev4_input()['rss_limit_bytes'])
    p.require(set(primary_pins)==set(knowledge),'exact primary pin roster')
    validate_header(data)
    # No caller can use the proposal directly to authorize file or environment access.
    return dict(data,status='awaiting_central_formal_execution_permit',execution_allowed=False)


@lru_cache(maxsize=1)
def load_authority(path,digest_value):
    require_cpu()
    p.require(safe(path)==BINDING_PATH and manifest.hash_ok(digest_value),'central binding plus out-of-band SHA required')
    data=p.read(path,digest_value)
    validate_header(data)
    p.require(data['sources']==source_pins() and read_ref(ANALYSIS)==analysis.ANALYSIS,
              'execution and analysis bytes drift')
    runtime=dev4_input()
    for ref in (runtime['runtime']['executable'],*runtime['native_files']):
        p.require(p.digest(safe(ref['path']).read_bytes())==ref['sha256'],'runtime/asset bytes changed')
    p.require(Path(sys.executable)==Path(runtime['runtime']['executable']['path']),'wrong interpreter')
    # No formal artifact read precedes the external binding digest and authorization checks.
    read_ref(data['knowledge_seal'],INPUT)
    merged=read_ref(data['manifest'],INPUT)
    p.require(merged['roots']==data['roots'] and merged['schema']=='crafter-bridge-v2-formal-dev4-four-roles-v1'
              and merged['composition_identity_sha256']==data['composition_identity_sha256'],'merged manifest identity')
    return data,merged,runtime


def validate_inputs(data,merged,runtime):
    """Supervisor and independent auditor each recheck the complete merged roster."""
    composition=[r for r in merged['rows'] if r['role']==p.COMPOSITION]
    frames={r['scene_id']:merged['first_rgb'][r['scene_id']] for r in composition}
    comparison=manifest.merge_for_central(read_ref(data['nonterminal']),composition,frames,
        expected_composition_identity_sha256=data['composition_identity_sha256'])
    p.require(comparison==merged,'central merge did not preserve every row and commitment')
    return True


def views(data,root):
    spec=next(x for x in p.framework()['knowledge']['formal_roots'] if x['seed']==root)
    bound=data['knowledge'][str(root)]
    primary=read_ref(bound['primary'],INPUT)
    p.require(primary['root_seed']==spec['knowledge_root'] and primary['knowledge_frozen'] is True
              and primary['final_payload_accessed'] is False,'original frozen primary projection required')
    result={}
    for key,s in spec['views'].items():
        raw=primary['views'][s['view']]
        rows=[x for x in raw if x['mechanism']['target']['item'] in ('wood_pickaxe','stone_pickaxe')]
        p.require(p.digest(p.canonical(rows))==bound['projections'][key],'exact projected knowledge bytes')
        items={x['mechanism']['target']['item']:x['mechanism'] for x in rows}
        p.require(len(rows)==len(items)==2 and items['wood_pickaxe']['id']==s['wood_pickaxe_rule']
                  and p.wood_threshold(items)==s['wood_threshold'],'declared threshold and mechanism identity')
        if key=='C_D':
            p.require(items['wood_pickaxe']['cognitive_status']=='confirmed','confirmed repaired mechanism')
        result[key]=items
    p.require(result['B']['stone_pickaxe']==result['C_D']['stone_pickaxe'],'same stone rule')
    return dict(A={},B=result['B'],C=result['C_D'],D=result['C_D'])


@contextmanager
def root_scope(roots,frames,*,support=False,budget=None):
    # This local injection replaces the dev-only allowlist in a dedicated process.
    # It does not mutate the archived module files or any algorithm branch.
    override=dev.v1.dev2.override
    p.require(tuple(roots) in (manifest.FORMAL_ROOTS,manifest.SYNTHETIC_ROOTS),'scoped cohort')
    with override(p,{'DEV_ROOTS':tuple(roots)}),override(dev.meter,{'ORDER':order(roots)}),dev.v1.mechanics.scope(frames,support=support):
        if budget is None:
            yield
        else:
            with override(e,{'Budget':budget}):
                yield
