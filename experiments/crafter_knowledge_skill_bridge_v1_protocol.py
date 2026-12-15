"""Crafter 桥接的专属角色、物理计账及资格契约。"""
from __future__ import annotations

from collections import Counter
from dataclasses import asdict
from hashlib import sha256
from itertools import combinations
import json
import math
import os
from pathlib import Path
import random
import time

from src.skills.contracts import ImplementationContract, TransitionRequest
from src.skills.models import InMemoryQualifiedSkillLibrary, Module, QualificationConfig, SPI, SPT

ROOT = Path(__file__).resolve().parents[1]
NAME = "crafter_knowledge_skill_bridge_v1"
SLUG = "crafter-knowledge-skill-bridge-v1"
CONFIG = ROOT / f"configs/{NAME}_protocol.json"
HISTORY = "results/crafter-knowledge-formal-v2-native-20261203/run/knowledge-seal.json"
HISTORY_SHA = "c906c72b90f1847d431021c404dc892618861ae3043d5afb01c6f012d7b86003"
UUID = "GPU-beb93e4f-e8b8-8589-1e45-06ad2b320bbe"
DIRS = ((-1, 0), (1, 0), (0, -1), (0, 1))
ACTIONS = ("move_left", "move_right", "move_up", "move_down", "do")
ROLES = {"train": 48, "qualification": 48, "invocation": 4}
CAP = 8
SCOPE = {"name": "bridge_v1_crafter_quiet_room_cardinal_wood", "version": "1"}
START = ({"name": "bridge_v1_one_visible_cardinal_tree"},
         {"name": "bridge_v1_wood_empty"}, {"name": "inventory_at_least", "item": "health", "threshold": 9})
TARGET = {"name": "inventory_at_least", "item": "wood", "threshold": 1}
CONTRACT = ImplementationContract(START, (START[-1],), (TARGET,),
    {"env_step": CAP, "construct": 1, "reset": 1, "controlled_rebuild": 1,
     "wood_consumed": 0, "health_consumed": 0}, {"wood": 1},
    {"observation": "rgb64_public_wood_health_previous_action", "actor": "frozen_neural_argmax"}, SCOPE)
SPT_RECORD = SPT(f"{NAME}:fixed_template", "gather_wood", "1", {"contract": asdict(CONTRACT)})


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode()


def digest(data):
    return sha256(data).hexdigest()


def load_bytes(path, expected):
    path = Path(path)
    if path.absolute() != path.resolve(strict=True) or not path.is_file():
        raise PermissionError(f"输入路径未按原样绑定：{path}")
    data = path.read_bytes()
    if digest(data) != expected:
        raise PermissionError(f"输入 SHA 不符：{path}")
    return data


def load_pin(pin):
    path = Path(pin["path"])
    return load_bytes(path if path.is_absolute() else ROOT / path, pin["sha256"])


def write_new(path, value):
    with path.open("xb") as stream:
        stream.write(canonical(value) + b"\n")
        stream.flush()
        os.fsync(stream.fileno())
    return digest(path.read_bytes())


def tagged_geometry(row):
    dx, dy = DIRS[row["direction"]]
    points = [(dx * row["distance"], dy * row["distance"], "tree")]
    points.extend((x, y, tile) for x, y, tile in row["markers"])
    return points


def geometry_id(row):
    points = tagged_geometry(row)
    return min(tuple(sorted(((y if swap else x) * sx, (x if swap else y) * sy, m)
                            for x, y, m in points))
               for swap in (False, True) for sx in (-1, 1) for sy in (-1, 1))


def make_layouts(seed):
    """先构造匹配层，再在层内抽样独占几何；层顺序不决定角色。"""
    rng = random.Random(seed)
    result = {role: [] for role in ROLES}
    used = set()
    cells = [(x, y) for x in (-2, -1, 1, 2) for y in (-2, -1, 1, 2)]
    marker_sets = list(combinations(cells, 3))
    assignments = [(d, n, f, role) for d in range(4) for n in (1, 2, 3) for f in range(4)
                   for role in ("train", "qualification")]
    assignments += [(d, 2, (d+2)%4, "invocation") for d in range(4)]
    rng.shuffle(assignments)
    for number, (d, n, f, role) in enumerate(assignments):
        row = dict(role=role, scene_id=f"{role}-{len(result[role]):02}", seed=seed+1+number,
                   direction=d, distance=n, facing=f)
        options = marker_sets.copy()
        rng.shuffle(options)
        for marks in options:
            row["markers"] = [[x, y, "stone" if k < 2 else "path"] for k, (x, y) in enumerate(marks)]
            identity = geometry_id(row)
            if identity not in used:
                used.add(identity)
                result[role].append(dict(row))
                break
        else:
            raise RuntimeError("互斥布局空间耗尽")
    return result


def check_layouts(layouts):
    hashes, seeds, identities = set(), set(), set()
    distribution = {}
    for role, rows in layouts.items():
        if role not in ROLES or len(rows) != ROLES[role]:
            raise ValueError("布局角色或数量不符")
        bins = Counter()
        for row in rows:
            if (set(row) != {"role", "scene_id", "seed", "direction", "distance", "facing", "markers"}
                    or row["role"] != role or row["seed"] in seeds or row["scene_id"] in identities
                    or not row["scene_id"].startswith(role+"-")
                    or any(type(row[k]) is not int for k in ("seed", "direction", "distance", "facing"))
                    or row["direction"] not in range(4) or row["facing"] not in range(4)
                    or row["distance"] not in (1, 2, 3)):
                raise PermissionError("布局身份跨角色或字段越界")
            marks = row["markers"]
            if (len(marks)!=3 or len({(x, y) for x, y, _ in marks})!=3
                    or Counter(m for _, _, m in marks)!={"stone":2,"path":1}
                    or any(abs(x) not in (1,2) or abs(y) not in (1,2) for x,y,_ in marks)):
                raise ValueError("装饰不得占据采集路径或越界")
            shape = geometry_id(row)
            if shape in hashes:
                raise PermissionError("旋转或镜像规范化几何重复")
            seeds.add(row["seed"])
            identities.add(row["scene_id"])
            hashes.add(shape)
            bins[row["direction"],row["distance"],row["facing"]]+=1
        distribution[role]=bins
    for role in ("train","qualification"):
        if role in distribution and distribution[role] != {
                (d,n,f):1 for d in range(4) for n in (1,2,3) for f in range(4)}:
            raise ValueError("方向、距离、朝向的联合分布失配")
    if "invocation" in distribution and distribution["invocation"] != {(d,2,(d+2)%4):1 for d in range(4)}:
        raise ValueError("调用布局未覆盖四个方向")
    return len(hashes)


class FileBoundary:
    """角色级程序白名单。检查 Python 活动，不替代系统级沙箱。"""
    def __init__(self, reads, writes, native_pkg=None):
        self.reads = {Path(p).resolve() for p in reads}
        self.writes = tuple(Path(p).resolve() for p in writes)
        self.native_pkg = None if native_pkg is None else Path(native_pkg).resolve()

    def check(self, path, flags):
        if isinstance(path, int) or path is None:
            return
        p = Path(os.fsdecode(path)).resolve()
        in_repo = p.is_relative_to(ROOT)
        in_native = self.native_pkg is not None and p.is_relative_to(self.native_pkg)
        if not (in_repo or in_native):
            return
        write = flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND)
        allowed_output = any(p.is_relative_to(directory) for directory in self.writes)
        if (write and allowed_output) or (not write and (p in self.reads or allowed_output)):
            return
        raise PermissionError(f"桥接文件白名单拒止：{p}")

    def hook(self, event, args):
        if event == "open":
            self.check(args[0], args[2])


class BudgetError(RuntimeError):
    pass


class Meter:
    def __init__(self, limits, seconds, journal=None, clock=time.monotonic):
        self.limits, self.seconds, self.journal = limits, seconds, journal
        self.clock, self.started = clock, clock()
        self.began, self.finished, self.internal = Counter(), Counter(), Counter()
        self.sequence = 0

    def check_time(self):
        if self.clock() - self.started >= self.seconds:
            raise BudgetError("阶段墙钟用尽")

    def _event(self, row):
        if self.journal:
            with self.journal.open("ab") as stream:
                stream.write(canonical(row)+b"\n")
                stream.flush()
                os.fsync(stream.fileno())

    def call(self, kind, scene, work, *, world_resets=False):
        self.check_time()
        if kind not in self.limits or self.began[kind] >= self.limits[kind]:
            raise BudgetError(f"{kind} 硬预算用尽")
        self.sequence += 1
        identity = dict(attempt=self.sequence, kind=kind, scene=scene)
        self.began[kind]+=1
        self._event(dict(event="begin", **identity))
        result = work()
        self.finished[kind]+=1
        if world_resets:
            self.internal[kind] += result[1]
        self._event(dict(event="finish", **identity, internal_world_resets=result[1] if world_resets else 0))
        return result[0] if world_resets else result

    def summary(self):
        return dict(attempts=dict(self.began), completed=dict(self.finished), internal_world_resets=dict(self.internal),
                    wall_seconds=self.clock()-self.started, limits=self.limits, wall_cap_seconds=self.seconds)


def qualification(trials, min_valid, threshold, z):
    statuses = Counter(trial["status"] for trial in trials)
    passed, valid = statuses["success"], statuses["success"]+statuses["failure"]
    interval = None
    status = "unresolved"
    if valid:
        p = passed/valid
        center = (p + z*z/(2*valid))/(1+z*z/valid)
        margin = z*math.sqrt(p*(1-p)/valid+z*z/(4*valid*valid))/(1+z*z/valid)
        interval = [max(0.,center-margin),min(1.,center+margin)]
        if valid >= min_valid:
            if interval[0]>=threshold:
                status = "passed"
            elif interval[1]<threshold:
                status = "failed"
    if statuses["contract_violation"]:
        status = "failed"
    return dict(status=status, valid=valid, successes=passed, total_trials=len(trials),
                status_counts=dict(statuses), wilson_interval=interval, threshold=threshold, min_valid=min_valid)


def transition_request():
    return TransitionRequest(START, TARGET, {"env_step": CAP}, SCOPE, dict(CONTRACT.implementation_constraints))


def library_entry(assessment, candidate_sha, qualification_sha, min_valid, threshold):
    """只接受与该唯一候选绑定且全部硬门通过的独立资格回执。"""
    if assessment["status"] != "passed" or assessment["valid"] != assessment["total_trials"]:
        return None
    request = transition_request()
    spi = SPI(f"{NAME}:spi", SPT_RECORD.skill_family, SPT_RECORD.spt_id, SPT_RECORD.version,
              {"target_item":"wood"}, request, CONTRACT, {}, {}, {"method":"development_behavior_cloning"})
    library = InMemoryQualifiedSkillLibrary(SPT_RECORD, QualificationConfig(min_valid, threshold, 1.0))
    module = library.qualify(spi,candidate_sha,assessment["successes"],assessment["valid"],assessment["valid"])
    if module is None:
        return None
    result = asdict(module)
    result["metadata"].update(qualification_sha256=qualification_sha, policy_sha256=candidate_sha,
                              bridge_only=True)
    return json.loads(canonical(result))


def restore_library(entry):
    if entry is None:
        return InMemoryQualifiedSkillLibrary(SPT_RECORD,QualificationConfig())
    value = dict(entry)
    value["implementation_contract"] = CONTRACT
    return InMemoryQualifiedSkillLibrary(SPT_RECORD,QualificationConfig(),(Module(**value),))
