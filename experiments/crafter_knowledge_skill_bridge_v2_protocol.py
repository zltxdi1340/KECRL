"""Immutable bridge-v2 inputs and development-only scene identities."""
from collections import Counter
from hashlib import sha256
from itertools import product
from pathlib import Path
import json
import random

ROOT = Path(__file__).resolve().parents[1]
NAME = 'crafter_knowledge_skill_bridge_v2'
SLUG = NAME.replace('_', '-')
CONFIG = ROOT / 'configs'
FRAMEWORK = CONFIG / f'{NAME}_science_framework_v1.json'
FRAMEWORK_SHA = 'ba8d3aa36f25e6a63dc41fc67abf4ef9eda30084b3b83fee29e70af08951f05a'
MANIFEST = CONFIG / f'{NAME}_development_manifest_v1.json'
ARMS = tuple('ABCD')
DEV_ROOTS = tuple(range(2026120801, 2026120805))
DIRS = ((-1, 0), (1, 0), (0, -1), (0, 1))
SLOTS = ('wood_open', 'wood_second', 'forge_wood', 'stone_far', 'wood_refill', 'forge_stone')
GOALS = dict(zip(SLOTS, ('wood', 'wood', 'wood_pickaxe', 'stone', 'wood', 'stone_pickaxe'), strict=True))
HANDOFFS = dict(zip(SLOTS, ('first_wood', 'second_wood', 'return_to_table_wood_pickaxe',
    'stone_after_wood_pickaxe', 'wood_refill_after_stone', 'return_to_table_stone_pickaxe'), strict=True))
SUPPORT, QUALIFICATION, COMPOSITION, RETENTION = (
    'development_support', 'independent_qualification', 'development_composition', 'retention')
ROLES = (SUPPORT, QUALIFICATION, COMPOSITION, RETENTION)
STRATA = ('wood_threshold_witness', 'cross_material')
CAPS = {SUPPORT: (72, 864), QUALIFICATION: (288, 3456), COMPOSITION: (24, 576), RETENTION: (16, 192)}
UUID = 'GPU-beb93e4f-e8b8-8589-1e45-06ad2b320bbe'


def require(ok, message):
    if not ok:
        raise ValueError(message)


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()


def digest(value):
    return sha256(value).hexdigest()


def read(path, expected):
    raw = path.read_bytes()
    require(digest(raw) == expected, f'SHA256 mismatch: {path}')
    return json.loads(raw)


def read_pin(pin):
    return read(ROOT / pin['path'], pin['sha256'])


def framework():
    data = read(FRAMEWORK, FRAMEWORK_SHA)
    require(data['experiment'] == NAME and data['admission'] == dict(
        implementation_and_synthetic_validation=True, native_development=False,
        native_qualification=False, formal_execution=False, formal_terminal_payload_reads=False),
        'signed science framework')
    require(tuple(row['seed'] for row in data['knowledge']['development_roots']) == DEV_ROOTS,
            'development roots')
    return data


def _projection(seal_path, seal, declaration):
    root = declaration['knowledge_root']
    ref = seal['roots'][str(root)]
    folder = seal_path.parent / 'knowledge' / str(root)
    require(ref['status'] == 'sealed', 'unsealed knowledge root')
    receipt = read(folder / 'receipt.json', ref['receipt_sha256'])
    require(receipt['root_seed'] == root and receipt['status'] == 'sealed', 'knowledge receipt root')
    index = read(folder / 'index.json', receipt['artifact_index_sha256'])
    primary_pin = declaration['primary']
    require(ROOT / primary_pin['path'] == folder / 'primary.json'
            and index['primary.json'] == primary_pin['sha256'], 'primary index closure')
    primary = read_pin(primary_pin)
    require(primary['root_seed'] == root and primary['knowledge_frozen'] is True
            and primary['final_payload_accessed'] is False, 'frozen knowledge primary')
    views = {}
    for key, spec in declaration['views'].items():
        source = primary['views'][spec['view']]
        rows = [x for x in source if x['mechanism']['target']['item'] in ('wood_pickaxe', 'stone_pickaxe')]
        require(digest(canonical(rows)) == spec['selected_projection_sha256'], 'projection digest')
        items = {row['mechanism']['target']['item']: row['mechanism'] for row in rows}
        wood = items['wood_pickaxe']
        require(wood['id'] == spec['wood_pickaxe_rule']
                and wood_threshold(items) == spec['wood_threshold'], 'frozen wood declaration')
        if key == 'C_D':
            require(wood['cognitive_status'] == 'confirmed' and any(
                x['mechanism']['id'] == 'public_wood_sword_wood1_stone0'
                and x['mechanism']['cognitive_status'] == 'confirmed' for x in source), 'verified corrections')
        views[key] = items
    require(views['B']['stone_pickaxe'] == views['C_D']['stone_pickaxe'], 'paired stone mechanism')
    return {'A': {}, 'B': views['B'], 'C': views['C_D'], 'D': views['C_D']}


def projections(*, inspection=False):
    """Inspection reads 12 sealed knowledge members. Development reads exactly the first four."""
    knowledge = framework()['knowledge']
    seal_path = ROOT / knowledge['seal']['path']
    seal = read(seal_path, knowledge['seal']['sha256'])
    declarations = knowledge['formal_roots']
    if inspection:
        return {row['knowledge_root']: _projection(seal_path, seal, row) for row in declarations}
    out = {}
    for mapping, declaration in zip(knowledge['development_roots'], declarations[:len(DEV_ROOTS)], strict=True):
        require(mapping['knowledge_root'] == declaration['knowledge_root'], 'development projection mapping')
        out[mapping['seed']] = _projection(seal_path, seal, declaration)
    return out


def wood_threshold(view):
    return next(p['threshold'] for p in view['wood_pickaxe']['p_start'] if p.get('item') == 'wood')


def rotate(x, y, turns):
    return ((x, y), (-y, x), (-x, -y), (y, -x))[turns]


def family(tiles):
    shape = min(tuple(sorted(((y if swap else x) * sx, (x if swap else y) * sy, label)
                             for x, y, label in tiles))
                for swap, sx, sy in product((False, True), (-1, 1), (-1, 1)))
    return digest(canonical(shape))


def _template(role, slot, number):
    if role == COMPOSITION or slot == 'chain':
        kind = STRATA[(number // 12) % 2]
        if kind == STRATA[0]:
            tiles = [(0, -1, 'table'), (2, 0, 'stone'), (2, 1, 'tree'), (-1, 2, 'tree')]
        else:
            tiles = [(0, -1, 'table'), (2, 1, 'stone'), (2, 0, 'tree'), (-1, 2, 'tree')]
        return tiles, [int(kind == STRATA[0]), 0, 0, 0], None, kind
    twist = (number // 4) % 3
    stone = ((2, -1), (2, 0), (2, 1))[twist]
    tree = ((-2, -1), (-2, 0), (-2, 1))[twist]
    tiles = [(0, -1, 'table'), (*stone, 'stone'), (*tree, 'tree'), (-3, 2, 'tree')]
    if role == RETENTION:
        return tiles, [0, 0, 0, 0], None, 'old_wood_open'
    prefix, stock = {
        'wood_open': (None, [0, 0, 0, 0]),
        'wood_second': ('wood_open', [0, 0, 0, 0]),
        'forge_wood': ('wood_open', [(number // 4) % 2, 0, 0, 0]),
        'stone_far': ('forge_wood', [1 + (number // 4) % 2, 0, 0, 0]),
        'wood_refill': ('stone_far', [0, 0, 1, 0]),
        'forge_stone': ('wood_refill', [0, 1, 1, 0]),
    }[slot]
    # Isolate the upstream return/craft handoff before gathering on the far side.
    if slot == 'stone_far':
        tiles[0] = (-1, -1, 'table')
    if slot in ('forge_wood', 'forge_stone'):
        tiles[2] = (-3, tree[1], 'tree')
    # The witness can request these skills directly from the spawn state. Keep
    # two variants of every heading for actual upstream handoffs as well.
    if twist == 2 and slot in ('wood_second','forge_wood'):
        prefix = None
        stock = [1 if slot=='wood_second' else 1 + (number // 12) % 2,0,0,0]
    return tiles, stock, prefix, HANDOFFS[slot]


def build_manifest():
    """CPU-only development layout construction. Formal generation has no entry point here."""
    framework()
    rows, used = [], set()
    for r_index, root in enumerate(DEV_ROOTS):
        for role_index, role in enumerate(ROLES):
            slots, count = {SUPPORT: (SLOTS, 12), QUALIFICATION: ((*SLOTS, 'chain'), 48),
                            COMPOSITION: (('chain',), 24), RETENTION: (('wood_open',), 8)}[role]
            for slot_index, slot in enumerate(slots):
                for n in range(count):
                    seed = (role_index + 1) * 100_000_000 + r_index * 100_000 + slot_index * 1000 + n
                    rng = random.Random(seed)
                    tiles, stock, prefix, kind = _template(role, slot, n)
                    corners = ((-3,-3),(3,-3),(3,3),(-3,3))
                    tiles += [(*corner,'water') for corner in corners[:role_index+1]]
                    rotation = (n // 4 + r_index) % 4
                    fixed = [(*rotate(x, y, rotation), label) for x, y, label in tiles]
                    candidates = sorted(set(product(range(-3, 4), repeat=2))
                                        - {(0, 0), *((x, y) for x, y, _ in fixed)})
                    while True:
                        patterned = sorted(fixed + [(x, y, 'grass') for x, y in rng.sample(candidates, 9)])
                        identifier = family(patterned)
                        if identifier not in used:
                            break
                    used.add(identifier)
                    rows.append(dict(root=root, role=role, slot=slot, number=n, seed=seed, kind=kind,
                                     upstream=prefix, facing=n % 4, start=stock, tiles=[list(t) for t in patterned],
                                     family=identifier, scene_id=f'{root}-{role}-{slot}-{n:02d}'))
    return dict(schema=f'{NAME}_development_manifest_v1', framework_sha256=FRAMEWORK_SHA, rows=rows)


def validate_manifest(manifest):
    require(manifest.get('schema') == f'{NAME}_development_manifest_v1'
            and manifest.get('framework_sha256') == FRAMEWORK_SHA, 'development manifest scope')
    rows = manifest['rows']
    require(bool(rows) and all(r['root'] in DEV_ROOTS and r['role'] in ROLES for r in rows),
            'foreign root or formal payload denied')
    require(manifest == build_manifest(), 'development layout drift, overlap or coverage failure')
    return rows


def role_rows(rows, root, role, slot=None):
    require(root in DEV_ROOTS and role in ROLES, 'development role restriction')
    return [row for row in rows if row['root'] == root and row['role'] == role
            and (slot is None or row['slot'] == slot)]


def layout_coverage(rows):
    return Counter((row['role'], row['kind'], row['facing']) for row in rows)


def verify_formal_identity_isolation(dev_rows, opaque_formal_rows, dev_first_rgb=()):
    """Central pre-binding check on digest identities, without formal seeds or layouts."""
    keys = {'seed_sha256','family','scene_sha256','first_rgb_sha256'}
    require(len(opaque_formal_rows)==288 and all(set(row)==keys for row in opaque_formal_rows),
            'expected 12 × 24 opaque formal identities')
    development = {
        'seed_sha256': {digest(canonical(row['seed'])) for row in dev_rows},
        'family': {row['family'] for row in dev_rows},
        'scene_sha256': {digest(canonical(row['scene_id'])) for row in dev_rows},
        'first_rgb_sha256': set(dev_first_rgb),
    }
    for key,dev_values in development.items():
        values = [row[key] for row in opaque_formal_rows]
        if key=='first_rgb_sha256' and all(value is None for value in values):
            continue
        require(all(isinstance(x,str) and len(x)==64 and all(c in '0123456789abcdef' for c in x) for x in values)
                and len(set(values))==288 and not set(values)&dev_values, f'formal/development {key} collision')
    frames_verified=bool(dev_first_rgb) and all(row['first_rgb_sha256'] is not None for row in opaque_formal_rows)
    return dict(sha256=digest(canonical(opaque_formal_rows)),geometry_seed_identity_checked=True,
                rendered_cross_role_frames_checked=frames_verified)
