"""受控知识探针与多步任务的场景声明，正式分区按清单单独准入。"""
from __future__ import annotations

from copy import deepcopy

from experiments.crafter_knowledge_controlled_probe_v2 import TARGETS
from experiments.crafter_knowledge_protocol_v1 import PUBLIC_ITEMS
from src.knowledge.evidence_v2 import fingerprint


DIRECTIONS = ((1, 0), (0, 1), (-1, 0), (0, -1))
PARTITIONS = {"development", "initialization", "confirmation"}
TARGET_ORDER = ("wood_sword", "wood_pickaxe", "stone_pickaxe")
ROOTS = (2026120211, 2026120212, 2026120213, 2026120214, 2026120215)
MATERIALS = {"grass", "stone", "table", "tree", "path", "water"}


def _role(partition):
    if partition not in PARTITIONS:
        raise PermissionError("当前生产入口只接受 development、initialization 或 confirmation 声明")


def _base_scene(root, slot, partition, target, layout, facing, stock, purpose):
    _role(partition)
    scene_id = f"ck-v1:{partition}:{root}:{slot}"
    return dict(scene_id=scene_id, base_world_id=f"{scene_id}:base", partition=partition,
                seed=int(fingerprint(scene_id)[:8], 16) % (2**31 - 1), purpose=purpose,
                target_item=target, room=layout, facing=list(facing), initial_inventory=stock)


def probe_scene(root, slot, *, partition="development", target="stone_pickaxe", wood=1, rotation=0):
    _role(partition)
    if target not in TARGETS or wood not in (1, 2) or rotation not in range(4):
        raise ValueError("未声明的制作探针参数")
    if partition == "initialization" and (target != "stone_pickaxe" or wood != 1):
        raise ValueError("initialization 只执行事先声明的正确 K0 候选")
    room = [["stone" if x in (0, 8) or y in (0, 8) else "grass" for y in range(9)] for x in range(9)]
    dx, dy = DIRECTIONS[rotation]
    near, far = [4 + dx, 4 + dy], [4 + 2 * dx, 4 + 2 * dy]
    room[near[0]][near[1]], room[far[0]][far[1]] = "table", "stone"
    # 只改变距玩家三格的障碍，不为任何 H1 动作增加资源来源。
    ring = [(x, y) for x in range(1, 8) for y in range(1, 8) if max(abs(x - 4), abs(y - 4)) == 3]
    offset = int(fingerprint([root, slot])[:6], 16) % len(ring)
    for i in range(1 + root % 5):
        x, y = ring[(offset + i * 5) % len(ring)]
        room[x][y] = "stone"
    scene = _base_scene(root, slot, partition, target, room, DIRECTIONS[(rotation + 1) % 4],
                        dict(wood=wood, stone=1, health=9, food=8, drink=9, energy=9), "atomic_probe")
    scene.update(table_near=near, table_far=far)
    validate_scene(scene)
    return scene


def _rotate(dx, dy, rotation):
    for _ in range(rotation):
        dx, dy = -dy, dx
    return dx, dy


def downstream_scene(root_seed, variant, *, partition="development"):
    if partition != "development":
        raise PermissionError("本版多步布局生成器只开放 development 校准场景")
    if root_seed not in ROOTS or variant not in range(3):
        raise ValueError("多步开发清单的根种子与场景编号必须预先固定")
    index = ROOTS.index(root_seed)
    rotation = (index + variant) % 4
    tree_distance = 2 + ((index + variant) % 2)
    bypass_depth = 1 + ((index + 2 * variant) % 3 == 0)
    deadline = (9, 13, 17)[variant]
    room = [["water"] * 9 for _ in range(9)]

    def place(dx, dy, material):
        x, y = _rotate(dx, dy, rotation)
        room[4 + x][4 + y] = material

    place(0, 0, "grass")
    place(-1, 0, "table")
    for x in range(tree_distance + 1):
        place(x, -bypass_depth, "grass")
    for distance in range(1, bypass_depth):
        place(0, -distance, "grass")
        place(tree_distance, -distance, "grass")
    for x in range(1, tree_distance):
        place(x, 0, "grass")
    place(1, 0, "stone")
    place(tree_distance, 0, "tree")
    scene = _base_scene(root_seed, f"chain-{variant}", partition, "stone_pickaxe", room,
                        _rotate(1, 0, rotation), dict(wood=1, stone=0, health=9, food=8, drink=9, energy=9),
                        "development_chain")
    scene.update(root_seed=root_seed, variant=variant, max_steps=deadline, table_near=None, table_far=None)
    validate_scene(scene)
    return scene


def validate_scene(scene):
    _role(scene.get("partition"))
    fields = {"scene_id", "base_world_id", "partition", "seed", "purpose", "target_item", "room",
              "facing", "initial_inventory", "table_near", "table_far"}
    expected = fields | {"root_seed", "variant", "max_steps"} if scene["purpose"] == "development_chain" else fields
    if set(scene) != expected or scene["purpose"] not in {"atomic_probe", "development_chain"}:
        raise ValueError("场景字段与版本化用途不符")
    if (scene["target_item"] not in TARGETS or tuple(scene["facing"]) not in DIRECTIONS
            or type(scene["seed"]) is not int or not 0 <= scene["seed"] < 2**31):
        raise ValueError("场景动作、目标或原生种子非法")
    stock = scene["initial_inventory"]
    if (set(stock) - PUBLIC_ITEMS or any(type(v) is not int or not 0 <= v <= 9 for v in stock.values())
            or any(stock.get(t, 0) for t in TARGETS)):
        raise ValueError("初始库存须合法且目标尚未成立")
    room = scene["room"]
    if (len(room) != 9 or any(len(col) != 9 or set(col) - MATERIALS for col in room)
            or room[4][4] != "grass"):
        raise ValueError("受控房间尺寸、材料或起点非法")
    if scene["purpose"] == "development_chain":
        if scene["partition"] != "development" or scene["max_steps"] not in (9, 13, 17):
            raise PermissionError("只开放已经声明的多步开发任务")
        return
    near, far = scene["table_near"], scene["table_far"]
    offset = (near[0] - 4, near[1] - 4)
    if (offset not in DIRECTIONS or far != [4 + 2 * offset[0], 4 + 2 * offset[1]]
            or room[near[0]][near[1]] != "table" or room[far[0]][far[1]] != "stone"
            or any(set(col) - {"grass", "table", "stone"} for col in room)
            or sum(col.count("table") for col in room) != 1):
        raise ValueError("H1 探针需单一工作台及阻挡等价的远端交换点")


def check_partition_disjoint(manifests):
    """拒绝跨分区同一世界、原生种子或同一实质布局/初态。"""
    seen = {}
    for manifest in manifests:
        partition = manifest["partition"]
        _role(partition)
        for scene in manifest["scenes"]:
            if scene["partition"] != partition:
                raise PermissionError("场景分区与来源不符")
            keys = (
                ("id", scene["scene_id"]), ("base", scene["base_world_id"]), ("seed", scene["seed"]),
                ("realized", fingerprint({k: scene[k] for k in ("room", "facing", "initial_inventory")})),
            )
            for key in keys:
                previous = seen.setdefault(key, partition)
                if previous != partition:
                    raise ValueError("数据分区重复使用物理场景")
    return True


def development_schedule():
    """13 个初始化校准场景和每根流四类正式生产路径的开发测量。"""
    blocks = []
    for index, root in enumerate(ROOTS):
        probes = []
        for context in range(3 if index < 3 else 2):
            scene = probe_scene(root, f"initialization-cal-{context}", rotation=(index + context) % 4)
            probes.append(dict(stage="K0_calibration", scene=scene, mechanism="K0_stone"))
        for key, target, wood in (("sword", "wood_sword", 1), ("pickaxe", "wood_pickaxe", 1),
                                  ("wrong_threshold", "wood_pickaxe", 2)):
            scene = probe_scene(root, f"{key}-cal", target=target, wood=wood, rotation=index % 4)
            probes.append(dict(stage="confirmation_calibration", scene=scene, mechanism=key))
        blocks.append(dict(root_seed=root, probes=probes,
                           tasks=[downstream_scene(root, variant) for variant in range(3)]))
    return deepcopy(blocks)
