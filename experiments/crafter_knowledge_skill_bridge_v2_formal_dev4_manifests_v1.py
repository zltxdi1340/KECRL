"""Generate only non-composition roles; merge custodian-provided records in memory."""
from collections import Counter
from itertools import product
from pathlib import Path
import re

from experiments import crafter_knowledge_skill_bridge_v2_dev2_manifest as layouts
from experiments import crafter_knowledge_skill_bridge_v2_dev2_initial_rgb as rgb
from experiments import crafter_knowledge_skill_bridge_v2_dev3_synthetic as dev_inputs
from experiments import crafter_knowledge_skill_bridge_v2_dev2_recovery_v1 as files

p=layouts.p
FORMAL_ROOTS=tuple(range(2026121201,2026121213))
SYNTHETIC_ROOTS=tuple(range(79000001,79000013))
DEVELOPMENT_BINDING=dict(path='configs/crafter_knowledge_skill_bridge_v2_development_execution_v3.json',
    sha256='a8a6663cb25f548cda665875a656cc4aca8ea3c62c94f441ab420b7339a4ddf7')
NONTERMINAL=(p.SUPPORT,p.QUALIFICATION,p.RETENTION)
OUTPUT=p.ROOT/'results'/p.SLUG/'formal-dev4-nonterminal-v1'
ROSTER={
    p.SUPPORT: {**dict.fromkeys(p.SLOTS,12),'chain':32},
    p.QUALIFICATION:dict.fromkeys((*p.SLOTS,'chain'),48),
    p.RETENTION:{'wood_open':8},
    p.COMPOSITION:{'chain':24},
}


def hash_ok(value):
    return bool(isinstance(value,str) and re.fullmatch('[0-9a-f]{64}',value))


def guard(event,args):
    # Reject path syntax first, before any possible dereference of old/custody.
    import os
    if event in {'open','os.listdir','os.scandir','os.chdir','os.rename','os.remove','os.mkdir'} and args:
        for argument in args[:2] if event=='os.rename' else args[:1]:
            if isinstance(argument,(str,bytes,os.PathLike)):
                path=Path(os.path.abspath(os.fsdecode(argument)))
                if (path.is_relative_to('/data') or 'central-formal-custody-v1' in path.parts
                        or path.is_relative_to(p.ROOT/'tmp') or path.is_relative_to(p.ROOT/'cache')):
                    raise PermissionError('retired disk or sealed custody path')


def framework_roots():
    declarations=p.framework()['knowledge']['formal_roots']
    p.require(tuple(x['seed'] for x in declarations)==FORMAL_ROOTS
              and tuple(x['knowledge_root'] for x in declarations)==tuple(range(2026120301,2026120313)),
              'signed 12-root mapping')
    return FORMAL_ROOTS


def development_inputs():
    data=p.read_pin(DEVELOPMENT_BINDING)
    p.require(data['manifest']==dev_inputs.MANIFEST,'approved development identity')
    dev=p.read_pin(data['manifest'])['rows']
    immutable=p.read_pin(data['development_initial_rgb'])
    p.require(immutable['manifest_sha256']==data['manifest']['sha256'],'development RGB lineage')
    first=immutable['initial_rgb_sha256']
    _partition_ids(dev,first)
    return dev,first,Path(data['assets'])


def _partition_ids(rows,frames):
    p.require(len(frames)==len(rows) and set(frames)=={x['scene_id'] for x in rows}
              and all(hash_ok(x) for x in frames.values()),'exact first-frame roster')
    parts={name:{row[name] for row in rows} for name in ('seed','scene_id','family')}
    parts['first_rgb_sha256']=set(frames.values())
    p.require(all(len(items)==len(rows) for items in parts.values()),'duplicate scene, seed, layout or RGB')
    return parts


def _base_row(root,ri,role,slot,n,seed):
    rindex=p.ROLES.index(role)
    if role==p.SUPPORT and slot=='chain':
        twist,rot,facing=n//8,n//8,(n//2)%4
        tiles,stock,upstream,kind=layouts.a_tiles(),[n%2,0,0,0],None,'A_chain_support'
    elif slot in p.SLOTS and role in (p.SUPPORT,p.QUALIFICATION):
        twist=n//4 if role==p.SUPPORT else n//16
        rot=(n%4+ri)%4 if role==p.SUPPORT else (n//4)%4
        facing=(n%4+twist+ri)%4 if role==p.SUPPORT else n%4
        tiles,stock,upstream,kind=layouts.atomic_template(role,slot,twist,n)
    else:
        twist,rot,facing=(n//4)%3,(n//4+ri)%4,n%4
        tiles,stock,upstream,kind=p._template(role,slot,n)
    row=layouts.row_for(root,role,slot,n,seed,twist,rot,facing,stock,tiles,upstream,kind,
        [(*point,'water') for point in layouts.CORNERS[:rindex+1]])
    row['scene_id']=f'{root}-{role}-{slot}-formal-dev4-v1-{n:02d}'
    if kind=='A_chain_support':
        row['batch']=n//8
        row['post_stone']=layouts.post_stone_witness(row)
    return row


def _generate(roots,dev_rows,dev_first,assets):
    occupied=_partition_ids(dev_rows,dev_first)
    rows=[]; frames={}
    for ri,root in enumerate(roots):
        for role in NONTERMINAL:
            for si,(slot,count) in enumerate(ROSTER[role].items()):
                for n in range(count):
                    seed=710_000_000+ri*100_000+p.ROLES.index(role)*10_000+si*1000+n
                    for salt in range(64):
                        row=_base_row(root,ri,role,slot,n,seed+salt*2_000_000)
                        if any(row[k] in occupied[k] for k in ('seed','scene_id','family')):
                            continue
                        first=p.digest(rgb.frame(row,assets).tobytes())
                        if first in occupied['first_rgb_sha256']:
                            continue
                        rows.append(row);frames[row['scene_id']]=first
                        for k in ('seed','scene_id','family'):
                            occupied[k].add(row[k])
                        occupied['first_rgb_sha256'].add(first)
                        break
                    else:
                        raise ValueError('dev4 geometry identity could not be kept disjoint')
    check_coverage(rows,roots,NONTERMINAL)
    return dict(schema='crafter-bridge-v2-formal-dev4-nonterminal-v1',roots=list(roots),rows=rows,first_rgb=frames)


def generate_nonterminal():
    """Central entry: generate the signed roots' three allowed roles, with no Env calls."""
    dev,first,assets=development_inputs()
    return _generate(framework_roots(),dev,first,assets)


def check_coverage(rows,roots,roles):
    groups={}
    for row in rows:
        k=row['root'],row['role'],row['slot']
        p.require(k[0] in roots and k[1] in roles and k[2] in ROSTER[k[1]],'role/root/slot admission')
        _validate_row(row)
        groups.setdefault(k,[]).append(row)
    for root,role in product(roots,roles):
        for slot,count in ROSTER[role].items():
            cases=groups.get((root,role,slot),[])
            p.require([x['number'] for x in cases]==list(range(count)),'fixed roster/order')
            if role==p.QUALIFICATION and slot in p.SLOTS:
                p.require(Counter((x['twist'],x['rotation'],x['facing']) for x in cases)
                         ==Counter(product(range(3),range(4),range(4))),'atomic qualification coverage')
            if role==p.SUPPORT and slot in p.SLOTS:
                p.require(Counter((x['twist'],x['facing']) for x in cases)==Counter(product(range(3),range(4)))
                          and {(x['twist'],x['rotation']) for x in cases}==set(product(range(3),range(4))),
                          'atomic support coverage')
            if role==p.SUPPORT and slot=='chain':
                p.require(Counter((x['start'][0],x['rotation'],x['facing']) for x in cases)
                         ==Counter(product(range(2),range(4),range(4))) and all(
                          x['batch']==x['number']//8 and x['post_stone']==layouts.post_stone_witness(x) for x in cases),
                          'A 32 starts with public post-stone contact')
            if role==p.COMPOSITION:
                p.require(Counter((x['kind'],x['facing']) for x in cases)
                          ==Counter({(k,h):3 for k,h in product(p.STRATA,range(4))}),
                          'composition layer and heading balance')
            if role==p.RETENTION or (role==p.QUALIFICATION and slot=='chain'):
                p.require(Counter(x['facing'] for x in cases)==dict.fromkeys(range(4),count//4),
                          'retention and A qualification heading coverage')
    return groups


def _validate_row(row):
    p.require(type(row['seed']) is int and 0<row['seed']<2**31 and type(row['number']) is int
              and row['number']>=0 and type(row['facing']) is int and row['facing'] in range(4)
              and isinstance(row['scene_id'],str) and bool(row['scene_id'])
              and len(row['start'])==4 and all(type(x) is int and 0<=x<=9 for x in row['start']),
              'scene identity/inventory schema')
    tiles=row['tiles']
    p.require(all(isinstance(t,list) and len(t)==3 and all(type(v) is int and -4<=v<=4 for v in t[:2])
                  and t[2] in {'sand','grass','path','water','stone','tree','table'} for t in tiles)
              and len({tuple(t[:2]) for t in tiles})==len(tiles) and [0,0] not in [t[:2] for t in tiles]
              and p.family(tiles)==row['family'],'normalized layout malformed')


def composition_identity(rows,first):
    return [dict(seed_sha256=p.digest(p.canonical(r['seed'])),scene_sha256=p.digest(p.canonical(r['scene_id'])),
                 family=r['family'],first_rgb_sha256=first[r['scene_id']]) for r in rows]


def _merge(nonterminal,composition_rows,composition_first_rgb,expected_composition_identity_sha256,
           *,roots,dev_rows,dev_first,assets):
    p.require(nonterminal['schema']=='crafter-bridge-v2-formal-dev4-nonterminal-v1'
              and nonterminal['roots']==list(roots),'non-terminal role schema')
    check_coverage(nonterminal['rows'],roots,NONTERMINAL)
    check_coverage(composition_rows,roots,(p.COMPOSITION,))
    p.require(len(composition_rows)==len(roots)*24,'288 custodied composition scenes required')
    _partition_ids(composition_rows,composition_first_rgb)
    p.require(hash_ok(expected_composition_identity_sha256) and p.digest(p.canonical(
        composition_identity(composition_rows,composition_first_rgb)))==expected_composition_identity_sha256,
        'independent composition identity commitment mismatch')
    rows=[*nonterminal['rows'],*composition_rows]
    frames=nonterminal['first_rgb']|composition_first_rgb
    p.require(rgb.fingerprints(rows,assets)==frames,'static first-frame mismatch before native reset')
    new=_partition_ids(rows,frames)
    old=_partition_ids(dev_rows,dev_first)
    p.require(all(not (new[k]&old[k]) for k in new),'development identities overlap formal roles')
    return dict(schema='crafter-bridge-v2-formal-dev4-four-roles-v1',roots=list(roots),rows=rows,first_rgb=frames,
                composition_identity_sha256=expected_composition_identity_sha256)


def merge_for_central(nonterminal, composition_rows, composition_first_rgb, *,
                      expected_composition_identity_sha256):
    """Read-only merge; all terminal rows must be supplied by the authorized custodian."""
    dev,first,assets=development_inputs()
    roots=framework_roots()
    p.require(nonterminal==_generate(roots,dev,first,assets),'non-terminal generator/seed drift')
    return _merge(nonterminal,composition_rows,composition_first_rgb,expected_composition_identity_sha256,
                  roots=roots,dev_rows=dev,dev_first=first,assets=assets)


def main():
    import os,sys
    sys.addaudithook(guard)
    p.require(os.environ['KECRL_ROOT']==str(p.ROOT) and os.environ.get('CUDA_VISIBLE_DEVICES')==''
              and os.environ.get('BRIDGE_SSD_STORE')==str(p.ROOT/'logs'/p.SLUG/'formal-dev4-storage-v1'),
              'SSD CPU wrapper')
    p.require(len(sys.argv)==1,'non-terminal generator takes no formal payload path')
    payload=generate_nonterminal()
    OUTPUT.mkdir(exist_ok=False,parents=True)
    print(files.commit(OUTPUT/'nonterminal-manifest.json',payload))


if __name__=='__main__':
    main()
