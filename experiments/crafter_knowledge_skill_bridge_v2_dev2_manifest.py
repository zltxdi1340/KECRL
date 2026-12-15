"""Development-v2 layouts and offline reachability, with no formal payload reader."""
from collections import Counter
from itertools import product
import random

from experiments import crafter_knowledge_skill_bridge_v2_protocol as base
from experiments import crafter_knowledge_skill_bridge_v1_formal_policy as public

p = base
REFERENCE = public.teacher
REVISION = p.CONFIG / f'{p.NAME}_development_revision_v1.json'
DEV = p.CONFIG / f'{p.NAME}_development_manifest_v2.json'
SMOKE = p.CONFIG / f'{p.NAME}_development_v2_native_smoke_manifest_v1.json'
DEV_RGB = p.CONFIG / f'{p.NAME}_development_initial_rgb_v2.json'
SMOKE_ROLE = 'development_v2_adapter_smoke'
OLD_MANIFEST_SHA = '6b6e90200d3e0ad1e2bee379dfce8f895e94a822fa6c9f90d98f8c6e67163286'
OLD_RGB = p.CONFIG / f'{p.NAME}_development_initial_rgb_v1.json'
OLD_RGB_SHA = '8557bf2873273895a49c282ad6b85ae59df42fa0be3431913da072cb877e85ca'
OPAQUE = p.CONFIG / f'{p.NAME}_formal_identity_commitment_v1.json'
OPAQUE_SHA = '69214f1671676026e14c0ad004471c47ea573bcb59ed613f535fde78f81b74cb'
FORMAL_COMMITMENT = 'fc3ee0274b6f488a2372a50ef03d01c06447b7421950c8ee384392902d1f6068'
CORNERS = ((-3,-3),(3,-3),(3,3),(-3,3))
PROBES = ('no_direction','inherit_direction','blocked_turn','out_of_view',
          'limit_12_success','limit_12_failure','limit_24_success','limit_24_failure')


def anchor(stock):
    return dict(zip(('wood','stone','wood_pickaxe','stone_pickaxe','health'),[*stock,9],strict=True))


def a_tiles():
    return [(0,-1,'table'),(2,0,'stone'),(2,1,'tree'),(-1,2,'tree')]


def atomic_template(role, slot, twist, n):
    # Keep the frozen atom geometries and vary their rotation independently.
    index = 4*twist + 12*(n//12)
    return p._template(role,slot,index)


def row_for(root, role, slot, n, seed, twist, rotation, facing, stock, tiles, prefix, kind, obstacles):
    rng = random.Random(seed)
    fixed = [(*p.rotate(x,y,rotation),mat) for x,y,mat in tiles+obstacles]
    occupied = {(x,y) for x,y,_ in fixed}
    p.require(len(occupied)==len(fixed) and (0,0) not in occupied,'fixture tile overlap')
    cells = sorted(set(product(range(-3,4),repeat=2))-occupied-{(0,0)})
    decorated = sorted(fixed+[(x,y,'grass') for x,y in rng.sample(cells,9)])
    return dict(root=root,role=role,slot=slot,number=n,seed=seed,twist=twist,rotation=rotation,
                facing=facing,start=stock,tiles=[list(x) for x in decorated],upstream=prefix,kind=kind,
                layout_target_tiles=[list(x) for x in sorted(t for t in fixed if t[2] in ('tree','stone','table'))],
                family=p.family(decorated),scene_id=f'{root}-{role}-{slot}-development-v2-{n:02d}')


def grid_at(world, position):
    x,y=position
    return {(dx,dy):mat for dx,dy in product(range(-4,5),range(-3,4))
            if (mat:=world.get((x+dx,y+dy))) in public.MATERIALS and (dx,dy)!=(0,0)}


def post_stone_witness(row):
    """Pure geometry check using the public reference; performs no Env calls."""
    world={(x,y):('sand' if -5<x<5 and -5<y<5 else 'water')
           for x,y in product(range(-5,6),repeat=2)}
    world.update({(x,y):m for x,y,m in row['tiles']})
    inventory=anchor(row['start'])
    position=(0,0)
    heading=-1
    facing=row['facing']
    witness=None
    for step in range(24):
        grid=grid_at(world,position)
        observation=public.Public(None,inventory)
        action=REFERENCE(observation,grid,'chain',heading)
        p.require(action is not None,'A support route loses its public target')
        if action<4:
            heading=facing=action
            dx,dy=p.DIRS[action]
            target=(position[0]+dx,position[1]+dy)
            if world.get(target) in ('sand','grass','path'):
                position=target
        elif action==4:
            dx,dy=p.DIRS[facing]
            target=(position[0]+dx,position[1]+dy)
            material=world[target]
            if material=='tree':
                inventory['wood']+=1
                world[target]='grass'
            elif material=='stone' and inventory['wood_pickaxe']:
                inventory['stone']+=1
                world[target]='path'
                view=grid_at(world,position)
                trees=sorted([list(point) for point,kind in view.items() if kind=='tree'])
                p.require(trees and REFERENCE(public.Public(None,inventory),view,'wood',heading) is not None,
                          'post-stone tree is outside the public window or has no public route')
                witness=dict(step=step+1,trees=trees)
        else:
            p.require(public.near_table(grid) and inventory['wood'] and (action==5 or inventory['stone']),
                      'reference world craft contract')
            inventory['wood']-=1
            if action==5:
                inventory['wood_pickaxe']+=1
            else:
                inventory['stone']-=1
                inventory['stone_pickaxe']+=1
                p.require(witness is not None,'required stone intermediate')
                return dict(witness,chain_steps=step+1)
    raise ValueError('A support witness route exceeds 24 steps')


def build_development():
    rows=[]
    for ri,root in enumerate(p.DEV_ROOTS):
        for role_index,role in enumerate(p.ROLES):
            if role==p.SUPPORT:
                roster=[(slot,12) for slot in p.SLOTS]+[('chain',32)]
            elif role==p.QUALIFICATION:
                roster=[(slot,48) for slot in (*p.SLOTS,'chain')]
            elif role==p.COMPOSITION:
                roster=[('chain',24)]
            else:
                roster=[('wood_open',8)]
            for si,(slot,count) in enumerate(roster):
                for n in range(count):
                    seed=510_000_000+ri*100_000+role_index*10_000+si*1000+n
                    obstacles=[(*point,'water') for point in CORNERS[:role_index+1]]
                    if role==p.SUPPORT and slot=='chain':
                        twist,rotation,facing=n//8,n//8,(n//2)%4
                        tiles,stock,prefix,kind=a_tiles(),[n%2,0,0,0],None,'A_chain_support'
                    elif slot in p.SLOTS and role in (p.SUPPORT,p.QUALIFICATION):
                        twist=n//4 if role==p.SUPPORT else (n//16)
                        rotation=(n%4+ri)%4 if role==p.SUPPORT else (n//4)%4
                        facing=(n%4+twist+ri)%4 if role==p.SUPPORT else n%4
                        tiles,stock,prefix,kind=atomic_template(role,slot,twist,n)
                    else:
                        twist,rotation,facing=(n//4)%3,(n//4+ri)%4,n%4
                        tiles,stock,prefix,kind=p._template(role,slot,n)
                    row=row_for(root,role,slot,n,seed,twist,rotation,facing,stock,tiles,prefix,kind,obstacles)
                    if kind=='A_chain_support':
                        row['batch']=n//8
                        row['post_stone']=post_stone_witness(row)
                    rows.append(row)
    return dict(schema='crafter_knowledge_skill_bridge_v2_development_manifest_v2',rows=rows)


def build_smoke():
    root=p.DEV_ROOTS[0]
    rows=[]
    for n in range(16):
        kind='A_visibility' if n<8 else PROBES[n-8]
        rotation=(n%4) if n<8 else 0
        facing=n%4 if n<8 else 1
        stock=[int(n>=4 and n<8),0,0,0]
        tiles=a_tiles()
        if kind in ('no_direction','inherit_direction'):
            tiles=[(0,-1,'table'),(2,-1,'stone'),(-2,0,'tree')]
            if kind=='inherit_direction':
                tiles[0]=(2,0,'table')
            stock=[1,0,0,0]
        elif kind=='out_of_view':
            tiles=[(0,-1,'table'),(2,-1,'stone'),(-2,-1,'tree'),(-3,2,'tree')]
        elif kind=='blocked_turn' or kind.startswith('limit_'):
            tiles=[(0,-1,'table'),(1,0,'tree'),(2,1,'stone')]
            facing=0 if kind=='blocked_turn' else 1
        row=row_for(root,SMOKE_ROLE,'chain' if n<8 else kind,n,620_000_000+n,
                    0,rotation,facing,stock,tiles,None,kind,[(-3,-3,'water')])
        if n<8:
            row['post_stone']=post_stone_witness(row)
        rows.append(row)
    return dict(schema='crafter_knowledge_skill_bridge_v2_development_v2_native_smoke_manifest_v1',rows=rows)


def check_geometry(rows):
    for root,role,slot in product(p.DEV_ROOTS,(p.SUPPORT,p.QUALIFICATION),p.SLOTS):
        cases=[x for x in rows if (x['root'],x['role'],x['slot'])==(root,role,slot)]
        expected=set(product(range(3),range(4)))
        observed=set()
        for row in cases:
            template=atomic_template(role,slot,row['twist'],row['number'])[0]
            geometry=sorted([*p.rotate(x,y,row['rotation']),m] for x,y,m in template)
            actual=[tile for tile in row['tiles'] if tile[2] in ('tree','stone','table')]
            p.require(geometry==actual==row['layout_target_tiles'],'material geometry drift')
            observed.add((row['twist'],row['rotation']))
        p.require(observed==expected,'coupled twist and rotation')
        if role==p.QUALIFICATION:
            p.require(Counter((x['twist'],x['rotation'],x['facing']) for x in cases)
                      ==Counter(product(range(3),range(4),range(4))),'48 independent geometry-heading cells')
        else:
            p.require(len(cases)==12 and Counter((x['twist'],x['facing']) for x in cases)==
                      Counter(product(range(3),range(4))),'balanced atomic support headings')
    for root in p.DEV_ROOTS:
        cases=[r for r in rows if (r['root'],r['role'],r['slot'])==(root,p.SUPPORT,'chain')]
        p.require(Counter((r['start'][0],r['rotation'],r['facing']) for r in cases)
                  ==Counter(product(range(2),range(4),range(4))),'32 A crossed support identities')
        p.require(all(r['post_stone']==post_stone_witness(r) for r in cases),'A post-stone public witness')


def check_isolation(dev,smoke,dev_rgb,smoke_rgb):
    before=p.read(p.MANIFEST,OLD_MANIFEST_SHA)['rows']
    previous_frames=p.read(OLD_RGB,OLD_RGB_SHA)['initial_rgb_sha256']
    opaque=p.read(OPAQUE,OPAQUE_SHA)
    p.require(opaque['sha256']==FORMAL_COMMITMENT,'anonymous formal commitment drift')
    merged=before+dev+smoke
    for field in ('seed','scene_id','family'):
        p.require(len({x[field] for x in merged})==len(merged),f'development/smoke role {field} collision')
    first=[*previous_frames.values(),*dev_rgb.values(),*smoke_rgb.values()]
    p.require(len(first)==len(merged)==len(set(first)),'development/smoke initial RGB collision')
    proof=p.verify_formal_identity_isolation(merged,opaque['identities'],first)
    p.require(proof['sha256']==FORMAL_COMMITMENT and proof['rendered_cross_role_frames_checked'],
              'opaque formal identity intersection')
    return proof
