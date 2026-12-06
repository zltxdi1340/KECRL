"""Crafter v2 的清单托管、几何预检与分阶段载荷准入。"""
from __future__ import annotations

import argparse
from collections import Counter, deque
from copy import deepcopy
from importlib.metadata import version
import json
from pathlib import Path
import platform
import random
import sys

from experiments.crafter_knowledge_formal_review_v2 import (
    DECISION, FREEZE, ROOT, ROOT_PLAN, ROLES, ROOT_SEEDS, validate_plan,
)
from experiments.crafter_knowledge_formal_producer_v1 import native_source_hashes
from experiments.crafter_knowledge_formal_scenes_v1 import DIRECTIONS
from experiments.crafter_knowledge_protocol_v1 import PUBLIC_ITEMS
from experiments.crafter_knowledge_variance_v7 import file_sha256, verify_sources, write_json
from src.knowledge.evidence_v2 import canonical, digest, fingerprint


VERSION = "crafter_formal_manifests_v2"
GROUPS = ("no_knowledge", "static_initial", "empirical_unverified", "verified_evolution")
TARGETS = ("wood_sword", "wood_pickaxe", "stone_pickaxe")
CONFIRMATION_LANES = ("wrong_wood2", "discover_sword", "verify_wood1", "maintain_stone")
ANALYSIS = ROOT / "configs/crafter_knowledge_formal_analysis_v2.json"
FILES = (
    "experiments/crafter_knowledge_formal_manifests_v2.py",
    "experiments/run_crafter_knowledge_formal_v2.py",
    "experiments/audit_and_score_crafter_formal_v2.py",
    "tests/test_crafter_knowledge_formal_v2.py",
    "configs/crafter_knowledge_formal_analysis_v2.json",
)
ROLE_COUNTS = dict(initialization=13, acquisition=39, confirmation=52, final_downstream=15)
ROLE_TASK_ARMS = dict(initialization=("common_K0",), acquisition=GROUPS,
                      confirmation=("verified_evolution",), final_downstream=GROUPS)
WALKABLE = {"grass", "path", "sand"}


def load(path):
    return json.loads(Path(path).read_text())


def central():
    freeze, decision, plan = load(FREEZE), load(DECISION), load(ROOT_PLAN)
    for key, path in (("decision", DECISION), ("root_plan", ROOT_PLAN)):
        if freeze[key] != {"path": str(path), "sha256": file_sha256(path)}:
            raise ValueError("中央裁决摘要不符")
    validate_plan(plan)
    if (decision["groups"] != list(GROUPS) or decision["root_count"] != 30
            or decision["budget"]["env_steps_total"] != 137280
            or freeze["formal_scientific_freeze"] is not False or freeze["formal_execution_allowed"] is not False
            or freeze["role_payload_access"] != dict.fromkeys(ROLES, False)
            or decision["role_execution_access"] != dict.fromkeys(ROLES, False)):
        raise PermissionError("中央参数冻结不能兼作载荷授权")
    return freeze, decision, plan


def closure():
    """显式中央依赖加本线新增入口与固定原生发行物，无全仓递归。"""
    freeze, _, _ = central()
    sources = {item["path"]: item["sha256"] for item in freeze["dependencies"]}
    for relative in (*FILES, str(FREEZE.relative_to(ROOT))):
        path = ROOT / relative
        sources[str(path)] = file_sha256(path)
    for key in ("whitelist",):
        entry = freeze[key]
        sources[entry["path"]] = entry["sha256"]
    native = native_source_hashes()
    for path, sha in native.items():
        if path in sources and sources[path] != sha:
            raise ValueError("历史闭包与当前原生依赖不一致")
        sources[path] = sha
    verify_sources(sources)
    cited_dev = ROOT / "results/crafter-knowledge-variance-preparation-v7-20261202/execution-preflight-v7.json"
    cited_atomic = ROOT / "results/crafter-knowledge-formal-preparation-v1-20261202/preflight.json"
    return dict(schema_version=VERSION, sources=sources, development_exclusions={
        str(p): file_sha256(p) for p in (cited_dev, cited_atomic)},
        runtime=dict(python=str(Path(sys.executable).resolve()), python_version=platform.python_version(),
                     interpreter_sha256=file_sha256(Path(sys.executable).resolve()),
                     packages={name: version(name) for name in ("crafter", "numpy", "Pillow", "imageio", "opensimplex", "ruamel.yaml")},
                     device="cpu", threads=1, cuda_visible_devices="", parameter_updates=0))


def _pinned_object(value, expected, description):
    digest(expected, description)
    if fingerprint(value) != expected:
        raise PermissionError(f"{description}需要独立预期 SHA")


def _transforms():
    for swap in (False, True):
        for sx in (-1, 1):
            for sy in (-1, 1):
                yield (1 if swap else 0, sx, sy)


def _orient(cell, orientation):
    swap, sx, sy = orientation
    x, y = (cell[1], cell[0]) if swap else cell
    return sx*x, sy*y


def geometry_fingerprint(room):
    """可行走几何的旋转/镜像规范形，忽略角色标签、资源名与朝向。"""
    masks = []
    for orientation in _transforms():
        masks.append("".join("1" if room[x+4][y+4] in WALKABLE else "0"
                             for i in range(-4, 5) for j in range(-4, 5)
                             for x, y in (_orient((i, j), orientation),)))
    return fingerprint(min(masks))


def realized_fingerprint(scene):
    return fingerprint({k: scene[k] for k in ("room", "facing", "initial_inventory", "spawn")})


def _stock(wood, stone, food=8):
    return dict.fromkeys(sorted(PUBLIC_ITEMS), 0) | dict(wood=wood, stone=stone, food=food, drink=9, energy=9, health=9)


def _reachable(room, opened=()):
    walk = {(x, y) for x in range(9) for y in range(9) if room[x][y] in WALKABLE} | set(opened)
    result, queue = {(4, 4): 0}, deque([(4, 4)])
    while queue:
        x, y = queue.popleft()
        for dx, dy in DIRECTIONS:
            cell = x+dx, y+dy
            if cell in walk and cell not in result:
                result[cell] = result[x, y]+1
                queue.append(cell)
    return result


def _sites(room, material):
    return [(x, y) for x in range(9) for y in range(9) if room[x][y] == material]


def scene_geometry(scene):
    room = scene["room"]
    if len(room) != 9 or any(len(col) != 9 for col in room) or room[4][4] not in WALKABLE:
        raise ValueError("场景尺寸或起点不符")
    (table,) = _sites(room, "table")
    reachable = _reachable(room)
    distance = max(abs(table[0]-4), abs(table[1]-4))
    cells = sum(r in WALKABLE for col in room for r in col)
    if distance != 1:
        raise ValueError("工作台不可配对")
    if scene["partition"] == "final_downstream":
        (stone,), (tree,) = _sites(room, "stone"), _sites(room, "tree")
        def access(material, reach):
            distances = [reach[(material[0]+dx, material[1]+dy)] for dx, dy in DIRECTIONS
                         if (material[0]+dx, material[1]+dy) in reach]
            if not distances:
                raise ValueError("多步合成资源不可到达")
            return min(distances)
        before = access(tree, reachable)
        opened = _reachable(room, [stone])
        after = access(tree, opened)
        if before <= after or access(stone, reachable) != 0 or len(opened) != cells+1:
            raise ValueError("多步任务必须有木镐打开捷径和可达的绕行")
        return dict(table_distance=distance, walkable_cells=len(reachable), craft_reachable=True,
                    tree_distance_before_mining=before, tree_distance_after_mining=after)
    if len(reachable) != cells:
        raise ValueError("原子房间的可行走区域不连通")
    return dict(table_distance=distance, walkable_cells=len(reachable), craft_reachable=True)


def development_exclusions(pins):
    """仅读取两个已封存 development 预检的布局，不打开其他研究目录。"""
    permitted = {
        str(ROOT / "results/crafter-knowledge-variance-preparation-v7-20261202/execution-preflight-v7.json"),
        str(ROOT / "results/crafter-knowledge-formal-preparation-v1-20261202/preflight.json"),
    }
    if set(pins) != permitted:
        raise PermissionError("仅接受声明的历史 development 排除集")
    verify_sources(pins)
    layouts, identities = set(), set()
    for path in sorted(pins):
        value = load(path)
        if value["role"] != "development":
            raise PermissionError("排除集必须来自 development")
        if "seed_blocks" in value:
            scenes = [s for block in value["seed_blocks"] for s in
                      ([p["scene"] for p in block["probes"]] + block["tasks"])]
            for scene in scenes:
                layouts.add(geometry_fingerprint(scene["room"]))
                identities.update((scene["scene_id"], scene["base_world_id"], scene["seed"]))
        else:
            for root in value["manifest"]["roots"]:
                layouts.update(geometry_fingerprint(room) for room in root["rooms"].values())
                for scene in root["scenes"]:
                    identities.update((scene["scene_id"], scene["base_world_id"], scene["seed"]))
    return layouts, identities


def _atomic_room(rng, direction, role):
    dx, dy = DIRECTIONS[direction]
    near, far = (4+dx, 4+dy), (4+2*dx, 4+2*dy)
    room = [["stone" if x in (0, 8) or y in (0, 8) else "grass" for y in range(9)] for x in range(9)]
    room[near[0]][near[1]], room[far[0]][far[1]] = "table", "stone"
    outside = [(x, y) for x in range(1, 8) for y in range(1, 8) if max(abs(x-4), abs(y-4)) == 3]
    lower = {"initialization": 6, "acquisition": 9, "confirmation": 12}[role]
    for x, y in rng.sample(outside, lower + rng.randrange(3)):
        room[x][y] = "stone"
    return room, list(near), list(far)


def _chain_room(rng, ordinal):
    span = 2 + ordinal % 2
    depth = 1 + (ordinal // 2) % 2
    tiles = {(0, 0): "grass", (-1, 0): "table", (1, 0): "stone", (span, 0): "tree"}
    tiles.update({(x, -depth): "grass" for x in range(span+1)})
    tiles.update({(x, 0): "grass" for x in range(2, span)})
    tiles.update({(x, y): "grass" for x in (0, span) for y in range(-depth+1, 0)})
    # 仅接入绕行通道一次。支路布局改变可行走图，不改变制作链最短通路。
    connector = (0, -depth-1)
    tiles[connector] = "grass"
    visited = {connector}
    region = {(x, y) for x in range(-4, 5) for y in range(-4, -depth)
              if y < -depth-1 or not 0 <= x <= span}
    for _ in range(6 + rng.randrange(5)):
        adjacent = sorted({(x+dx, y+dy) for x, y in visited for dx, dy in DIRECTIONS} & (region-visited))
        visited.add(rng.choice(adjacent))
    for cell in visited:
        tiles[cell] = "grass"
    orientation = tuple(_transforms())[ordinal % 8]
    room = [["water"]*9 for _ in range(9)]
    for cell, material in tiles.items():
        x, y = _orient(cell, orientation)
        room[x+4][y+4] = material
    return room, list(_orient((1, 0), orientation))


def _specs(role):
    if role == "initialization":
        return [("measure_K0", "stone_pickaxe", 1, index, 1) for index in range(13)]
    if role == "acquisition":
        return [("public_transition", target, 1, index, 6) for target in TARGETS for index in range(13)]
    if role == "confirmation":
        return [(lane, target, wood, index, 1) for lane, target, wood in zip(CONFIRMATION_LANES,
                ("wood_pickaxe", "wood_sword", "wood_pickaxe", "stone_pickaxe"), (2, 1, 1, 1)) for index in range(13)]
    return [("composition_chain", "stone_pickaxe", 1, index, budget) for budget in (9, 13, 17) for index in range(5)]


def _make_role(root, role, backend, occupied, identities):
    reservation = root["roles"][role]
    base, scenes = reservation["namespace"], []
    for ordinal, (lane, target, wood, index, cap) in enumerate(_specs(role)):
        scene_id = f"{backend}:{base}:{ordinal}"
        rng = random.Random(f"{backend}:{reservation['seed']}:{ordinal}:{VERSION}")
        seed = rng.randrange(1, 2**31-1)
        identity = (scene_id, scene_id + ":base", seed)
        if any(key in identities for key in identity):
            raise ValueError("场景身份或原生种子撞车")
        stock = _stock(wood, int(role != "final_downstream"), 4+ordinal%5)
        for _ in range(2048):
            if role == "final_downstream":
                room, facing = _chain_room(rng, ordinal + root["root_seed"])
                near = far = None
            else:
                room, near, far = _atomic_room(rng, ordinal % 4, role)
                facing = list(DIRECTIONS[(ordinal // 4) % 4])
            scene = dict(scene_id=scene_id, base_world_id=identity[1], seed=seed, partition=role,
                         root_seed=root["root_seed"], lane=lane, context_index=index, step_cap=cap,
                         target_item=target, initial_inventory=stock, facing=facing, spawn=[4, 4],
                         table_near=near, table_far=far, room=room)
            geometry = geometry_fingerprint(room)
            if geometry in occupied:
                continue
            try:
                facts = scene_geometry(scene)
            except ValueError:
                continue
            scene.update(geometry_sha256=geometry, initial_sha256=realized_fingerprint(scene), geometry=facts)
            break
        else:
            raise ValueError("预注册几何生成未找到独立布局")
        occupied.add(geometry)
        identities.update(identity)
        scenes.append(scene)
    return dict(schema_version=VERSION, backend=backend, root_seed=root["root_seed"], shard=root["shard"],
                partition=role, namespace=base, namespace_seed=reservation["seed"], scenes=scenes,
                schedule={arm: [s["scene_id"] for s in scenes] for arm in ROLE_TASK_ARMS[role]})


def check_role_manifest(manifest, root, role, backend):
    reservation = root["roles"][role]
    header = dict(schema_version=VERSION, backend=backend, root_seed=root["root_seed"], shard=root["shard"],
                  partition=role, namespace=reservation["namespace"], namespace_seed=reservation["seed"])
    if (set(manifest) != {*header, "scenes", "schedule"}
            or any(manifest[k] != v for k, v in header.items()) or len(manifest["scenes"]) != ROLE_COUNTS[role]):
        raise PermissionError("清单中的根流、分区、后端或数量不符")
    ids = [s["scene_id"] for s in manifest["scenes"]]
    if manifest["schedule"] != {arm: ids for arm in ROLE_TASK_ARMS[role]} or len(set(ids)) != len(ids):
        raise ValueError("四臂必须共享冻结场景计划")
    by_id = dict(zip(ids, manifest["scenes"]))
    for ordinal, (s, spec) in enumerate(zip(manifest["scenes"], _specs(role))):
        lane, target, wood, index, cap = spec
        expected_id = f"{backend}:{reservation['namespace']}:{ordinal}"
        if (s["scene_id"] != expected_id or s["base_world_id"] != expected_id+":base"
                or s["root_seed"] != root["root_seed"] or s["partition"] != role
                or (s["lane"], s["target_item"], s["context_index"], s["step_cap"]) != (lane, target, index, cap)
                or s["initial_inventory"] != _stock(wood, int(role != "final_downstream"), 4+ordinal%5)
                or s["spawn"] != [4, 4] or tuple(s["facing"]) not in DIRECTIONS
                or type(s["seed"]) is not int or not 0 < s["seed"] < 2**31
                or s["geometry_sha256"] != geometry_fingerprint(s["room"])
                or s["initial_sha256"] != realized_fingerprint(s) or s["geometry"] != scene_geometry(s)):
            raise ValueError("真实布局/公开初态声明无法复算")
    hists = {}
    for arm, schedule in manifest["schedule"].items():
        counts = Counter(canonical([by_id[k]["geometry"], by_id[k]["facing"], by_id[k]["step_cap"]]) for k in schedule)
        hists[arm] = dict(counts)
    if len({fingerprint(h) for h in hists.values()}) != 1:
        raise ValueError("配对距离、朝向、可达性分布不同")
    return dict(fingerprints={"geometry": fingerprint([s["geometry_sha256"] for s in manifest["scenes"]]),
                              "realized": fingerprint([s["initial_sha256"] for s in manifest["scenes"]])},
                paired_distribution_sha256=fingerprint(hists), scenes=len(ids))


def check_geometry(manifests, plan, backend, excluded):
    layouts, identities = map(set, excluded)
    starts, metadata = set(), {}
    for root in plan["roots"]:
        seed = root["root_seed"]
        metadata[str(seed)] = {}
        for role in ROLES:
            manifest = manifests[seed, role]
            metadata[str(seed)][role] = check_role_manifest(manifest, root, role, backend)
            for s in manifest["scenes"]:
                identity = {s["scene_id"], s["base_world_id"], s["seed"]}
                if (identities & identity or s["geometry_sha256"] in layouts or s["initial_sha256"] in starts):
                    raise ValueError("跨角色、跨根流或与 development 复用几何/初态")
                layouts.add(s["geometry_sha256"])
                starts.add(s["initial_sha256"])
                identities.update(identity)
    if set(manifests) != {(seed, role) for seed in ROOT_SEEDS for role in ROLES}:
        raise ValueError("全局角色清单缺失或额外")
    return metadata


def make_package(output, *, backend, prepared, permit=None, expected_permit_sha256=None):
    _, _, plan = central()
    if backend == "native":
        request = dict(kind="native_manifest_preparation_v2", role_scope=list(ROLES),
                       root_plan_sha256=file_sha256(ROOT_PLAN), closure_sha256=fingerprint(prepared),
                       native_scene_materialization=True, execution_allowed=False)
        if permit != request or expected_permit_sha256 is None:
            raise PermissionError("真实清单需中央独立的清单准备授权")
        _pinned_object(permit, expected_permit_sha256, "清单准备授权")
    elif backend != "synthetic" or permit is not None or expected_permit_sha256 is not None:
        raise PermissionError("仅接受隔离的显式合成模式")
    if prepared != closure():
        raise PermissionError("实际源码与清单闭包绑定不同")
    excluded = development_exclusions(prepared["development_exclusions"])
    layouts, identities = map(set, excluded)
    manifests = {(root["root_seed"], role): _make_role(root, role, backend, layouts, identities)
                 for root in plan["roots"] for role in ROLES}
    metadata = check_geometry(manifests, plan, backend, excluded)
    output = Path(output).resolve()
    if not any(output.is_relative_to(ROOT/name) for name in ("results", "tmp")):
        raise PermissionError("清单使用项目存储目录")
    output.mkdir(exist_ok=False)
    commitments = {}
    for (root, role), manifest in manifests.items():
        folder = output / str(root)
        folder.mkdir(exist_ok=True)
        rel = f"{root}/{role}.json"
        sha = write_json(output / rel, manifest)
        commitments.setdefault(str(root), {})[role] = dict(path=rel, sha256=sha, **metadata[str(root)][role])
    index = dict(schema_version=VERSION, backend=backend, root_plan_sha256=file_sha256(ROOT_PLAN),
                 central_freeze_sha256=file_sha256(FREEZE), closure_sha256=fingerprint(prepared),
                 geometric_preflight_passed=True, commitments=commitments, sealed_roles=list(ROLES))
    sha = write_json(output / "commitments.json", index)
    return index, sha


def check_binding(binding, expected, prepared, index, *, check_runtime=True):
    _pinned_object(binding, expected, "执行绑定")
    required = {"schema_version", "backend", "status", "central_freeze_sha256", "closure_sha256",
                "manifest_commitments_sha256", "analysis_sha256", "formal_scientific_freeze", "execution_binding_complete"}
    backend = binding.get("backend")
    if (set(binding) != required or binding["schema_version"] != VERSION or backend not in {"native", "synthetic"}
            or index["schema_version"] != VERSION or backend != index["backend"] or index["geometric_preflight_passed"] is not True
            or tuple(index["sealed_roles"]) != ROLES or set(index["commitments"]) != {str(s) for s in ROOT_SEEDS}
            or any(set(v) != set(ROLES) for v in index["commitments"].values())
            or index["root_plan_sha256"] != file_sha256(ROOT_PLAN)
            or binding["central_freeze_sha256"] != index["central_freeze_sha256"] or index["central_freeze_sha256"] != file_sha256(FREEZE)
            or binding["closure_sha256"] != index["closure_sha256"] or index["closure_sha256"] != fingerprint(prepared)
            or binding["manifest_commitments_sha256"] != fingerprint(index) or binding["analysis_sha256"] != file_sha256(ANALYSIS)):
        raise PermissionError("执行绑定与预提交清单、中央裁决或分析规约不符")
    if backend == "native":
        if (binding["status"] != "central_signed_formal_binding" or binding["formal_scientific_freeze"] is not True
                or binding["execution_binding_complete"] is not True):
            raise PermissionError("真实执行需要独立签发的完整冻结")
    elif (binding["status"] != "synthetic_test_binding" or binding["formal_scientific_freeze"] is not False
          or binding["execution_binding_complete"] is not False):
        raise PermissionError("合成测试不能使用正式执行绑定")
    if check_runtime and prepared != closure():
        raise PermissionError("运行源码、安装版本或项目绝对路径改变")


def ticket(binding, purpose, shard, seal_sha256=None):
    roles = {"knowledge": list(ROLES[:3]), "final": [ROLES[-1]], "score": list(ROLES)}
    if purpose not in roles or (shard not in range(4) if purpose != "score" else shard is not None):
        raise ValueError("许可目的或分片不符")
    if purpose == "knowledge" and seal_sha256 is not None or purpose != "knowledge" and seal_sha256 is None:
        raise ValueError("终局/评分必须绑定上一阶段封存")
    return dict(schema_version=VERSION, backend=binding["backend"], purpose=purpose, roles=roles[purpose],
                shard=shard, binding_sha256=fingerprint(binding), seal_sha256=seal_sha256,
                formal_launch=binding["backend"] == "native" and purpose == "knowledge")


class RoleVault:
    """成员只持当前分片入口。permit 在任何根流、角色的文件载荷之前核对。"""
    def __init__(self, directory, *, binding, expected_binding_sha256, prepared):
        self.directory = Path(directory).resolve()
        if not any(self.directory.is_relative_to(ROOT/name) for name in ("results", "tmp")):
            raise PermissionError("清单托管目录越界")
        index_path = self.directory / "commitments.json"
        if index_path.is_symlink():
            raise PermissionError("拒绝清单索引路径替换")
        self.index = load(index_path)
        check_binding(binding, expected_binding_sha256, prepared, self.index)
        self.binding, self.prepared = deepcopy(binding), deepcopy(prepared)
        self.plan = central()[2]
        self.roots = {r["root_seed"]:r for r in self.plan["roots"]}

    def check_permit(self, permit, expected_sha256, purpose, shard, seal_sha256=None):
        _pinned_object(permit, expected_sha256, "分阶段权限")
        if canonical(permit) != canonical(ticket(self.binding, purpose, shard, seal_sha256)):
            raise PermissionError("阶段、分片、角色或封存许可不符")

    def open_role(self, root_seed, role, *, permit, expected_permit_sha256, purpose, shard, seal_sha256=None):
        self.check_permit(permit, expected_permit_sha256, purpose, shard, seal_sha256)
        root = self.roots.get(root_seed)
        if root is None or role not in permit["roles"] or purpose != "score" and root["shard"] != shard:
            raise PermissionError("当前 worker 无权读取该根流或角色")
        if role == "final_downstream" and purpose == "final" and seal_sha256 is None:
            raise PermissionError("终局未绑定全局阶段一封存")
        entry = self.index["commitments"][str(root_seed)][role]
        expected_path = f"{root_seed}/{role}.json"
        path = self.directory / expected_path
        if entry["path"] != expected_path or path.is_symlink() or path.resolve() != path or not path.is_file():
            raise PermissionError("角色文件路径被替换或缺失")
        data = path.read_bytes()
        import hashlib
        if hashlib.sha256(data).hexdigest() != entry["sha256"]:
            raise PermissionError("角色载荷与独立预提交 SHA 不符")
        manifest = json.loads(data)
        checked = check_role_manifest(manifest, root, role, self.binding["backend"])
        if any(entry[k] != val for k, val in checked.items()):
            raise ValueError("角色几何与预提交审核不一致")
        return manifest


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--backend", choices=("synthetic", "native"), required=True)
    parser.add_argument("--preparation-permit", type=Path)
    parser.add_argument("--expected-permit-sha256")
    args = parser.parse_args()
    prepared = closure()
    permit = load(args.preparation_permit) if args.preparation_permit else None
    index, sha = make_package(args.output, backend=args.backend, prepared=prepared,
                              permit=permit, expected_permit_sha256=args.expected_permit_sha256)
    print(json.dumps(dict(backend=index["backend"], roots=len(index["commitments"]), index_sha256=sha)))


if __name__ == "__main__":
    main()
