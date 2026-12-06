"""正式 Crafter 接口的合成验证，原生环境构造禁止。"""
from copy import deepcopy
import time

import pytest

from experiments.crafter_knowledge_composition_v1 import (
    DIAGNOSTIC_ARMS, MOVES, WALKABLE, CompositionPlannerV1, Navigation, development_views,
)
from experiments.crafter_knowledge_controlled_probe_v2 import PublicPrimitiveExecutor
from experiments.crafter_knowledge_formal_producer_v1 import (
    ACTION_NAMES, INIT_ID, KINDS, TABLE, FormalProducerV1, PartitionLedger, adjudicate,
    build_manifest, candidate_from_transition, current_confirmed, initialize_k0, initial_candidate,
    initial_error, inventory, register, relation, requests, scope, specs, statistics, supersede,
)
from experiments.crafter_knowledge_formal_scenes_v1 import (
    ROOTS, check_partition_disjoint, development_schedule, downstream_scene, probe_scene,
)
from src.knowledge.evidence_v2 import canonical, fingerprint
from src.knowledge.evolution_v2 import KnowledgeEvolutionV2


@pytest.fixture(autouse=True)
def deny_native(monkeypatch):
    def prohibited(*args, **kwargs):
        pytest.fail("合成测试禁止原生环境构造")
    monkeypatch.setattr("experiments.crafter_knowledge_formal_producer_v1.NativeCrafterRoom", prohibited)


class FakeRoom:
    """声明式玩具提交，记录真实执行顺序的同构日志，不调用 Crafter。"""
    def __init__(self, scene, ledger):
        self.scene, self.ledger, self.executor = scene, ledger, PublicPrimitiveExecutor()
        self.materials = deepcopy(scene["room"])
        self.stock = dict(wood_pickaxe=0, stone_pickaxe=0, wood_sword=0, **scene["initial_inventory"])
        self.tick = 0
        for kind in ("construct", "reset", "controlled_rebuild"):
            row = ledger.begin(kind, scene["scene_id"])
            ledger.finish(row, time.perf_counter())

    def observation(self):
        return dict(inventory=deepcopy(self.stock), nearby={"table": any(
            self.materials[x][y] == "table" for x in range(3, 6) for y in range(3, 6))})

    def refresh(self):
        pass

    def clone(self):
        row = self.ledger.begin("clone", self.scene["scene_id"])
        obj = object.__new__(type(self))
        obj.__dict__ = dict(self.__dict__, stock=deepcopy(self.stock), materials=deepcopy(self.materials))
        self.ledger.finish(row, time.perf_counter())
        return obj

    def apply(self, intervention):
        if intervention["kind"] == "inventory":
            self.stock[intervention["item"]] = intervention["value"]
        else:
            x, y = self.scene["table_near"]
            a, b = self.scene["table_far"]
            self.materials[x][y], self.materials[a][b] = "stone", "table"

    def _audit_signature(self):
        return dict(inventory=deepcopy(self.stock), materials=deepcopy(self.materials),
                    walkability=[[m == "grass" for m in row] for row in self.materials],
                    objects=[["Player", [4, 4]]], position=[4, 4], facing=self.scene["facing"], tick=self.tick,
                    daylight=.8, sleeping=False, life_counters=[0, 0, 0, 0], rng="synthetic_same_base")

    def _step(self, action, before_commit=None):
        row = self.ledger.begin("env_step", self.scene["scene_id"], action=action)
        self.tick += 1
        target = action.removeprefix("make_")
        stone = int(target == "stone_pickaxe")
        if (action.startswith("make_") and target in ("wood_pickaxe", "wood_sword", "stone_pickaxe")
                and self.stock["wood"] >= 1 and self.stock["stone"] >= stone and self.observation()["nearby"]["table"]):
            self.stock["wood"] -= 1
            self.stock["stone"] -= stone
            if before_commit is not None:
                before_commit()
            self.stock[target] += 1
        self.ledger.finish(row, time.perf_counter(), native_step_delta=1, world_tick_delta=1)
        return self.observation()

    def public_step(self, action):
        return self._step(action)

    def craft(self, target, before_commit):
        return self._step("make_" + target, before_commit)

    def close(self):
        pass


def producer(partition, cases, root, *, readonly=False, factory=FakeRoom):
    scenes, queries = [], []
    for index, (target, wood, predicates) in enumerate(cases):
        scene = probe_scene(root, index, partition=partition, target=target, wood=wood, rotation=index % 4)
        scenes.append(scene)
        queries.extend(dict(scene_id=scene["scene_id"], predicate=p) for p in predicates)
    manifest = build_manifest(f"fixture-{partition}-{root}", partition, scenes, queries, backend="synthetic")
    ledger = None if readonly else PartitionLedger({k: 10000 for k in KINDS}, partition, wall_seconds=120)
    return FormalProducerV1(manifest, expected_manifest_sha256=fingerprint(manifest), ledger=ledger,
                            synthetic_factory=None if readonly else factory)


def init_fixture():
    return producer("initialization", [("stone_pickaxe", 1, [inventory("wood"), inventory("stone"), TABLE])] * 13, 32014)


def state(*sources, budget=12000):
    return KnowledgeEvolutionV2(statistics(budget), scope=scope("synthetic"), authorities=[a.authority for a in sources])


def run_cases(p, engine, mechanism, *, step=None):
    rows = [q for q in p.manifest["queries"] if p.scenes[q["scene_id"]]["target_item"] == mechanism.target["item"]
            and q["predicate"] in mechanism.p_start and all(
                p.scenes[q["scene_id"]]["initial_inventory"].get(parent.get("item"), 0) >= parent["threshold"]
                for parent in mechanism.p_start if parent["name"] == "inventory_at_least")]
    for i, query in enumerate(rows, 1):
        p.collect(engine, query, mechanism)
        if step is not None:
            step(i)


def test_native_v2_legal_k0_discovery_refinement_and_maintenance():
    init = init_fixture()
    confirm_cases = [("wood_sword", 1, [inventory("wood"), TABLE])] * 13
    confirm_cases += [("wood_pickaxe", 2, [inventory("wood", 2)])] * 13
    confirm_cases += [("wood_pickaxe", 1, [inventory("wood"), TABLE])] * 13
    confirm_cases += [("stone_pickaxe", 1, [inventory("wood"), inventory("stone"), TABLE])]
    confirm = producer("confirmation", confirm_cases, 48748)
    engine = state(init, confirm)
    k0 = initialize_k0(init, engine)
    assert k0["status"] == "ready" and k0["accepted_ids"] == [INIT_ID]
    assert k0["core_source_role"] == "acquisition" and k0["backend"] == "synthetic"
    assert all(engine.propositions[k].support == 13 for k in engine.mechanisms[INIT_ID])
    assert engine.config["budget"] - engine.budget_remaining == 39 * 20
    assert {r["role"] for r in init.ledger.rows} == {"initialization"}
    assert engine.operations[8]["event"] == "attempt"

    before = dict(inventory=dict(wood=1, stone=1, wood_sword=0), nearby={"table": True})
    after = dict(inventory=dict(wood=0, stone=1, wood_sword=1), nearby={"table": True})
    discovery = candidate_from_transition(before, after, "wood_sword", backend="synthetic")
    register(engine, discovery)

    def crossing(i):
        depth = i // 2
        if i in (20, 24, 26):
            assert (discovery.id in engine.confirmed_mechanism_ids()) is (depth == 13)
            assert all(engine.propositions[k].support == depth for k in engine.mechanisms[discovery.id])

    run_cases(confirm, engine, discovery, step=crossing)
    wrong, revised = initial_error("synthetic"), relation("revised_wood1", "wood_pickaxe", backend="synthetic")
    register(engine, wrong)
    register(engine, revised, derived_from=wrong.id)
    with pytest.raises(ValueError, match="拒绝门"):
        supersede(engine, wrong, revised)
    run_cases(confirm, engine, wrong)
    wrong_keys = [k for k, c in specs(wrong) if c["kind"] == "necessity" and engine.propositions[k].counterevidence]
    assert len(wrong_keys) == 1 and engine.propositions[wrong_keys[0]].status == "rejected"
    run_cases(confirm, engine, revised)
    supersede(engine, wrong, revised)
    correct = initial_candidate("synthetic")
    run_cases(confirm, engine, correct)
    assert all(engine.propositions[k].support == 14 and engine.propositions[k].status == "confirmed"
               for k in engine.mechanisms[INIT_ID])
    statements = [correct, wrong, revised, discovery]
    expected = {INIT_ID, revised.id, discovery.id}
    assert {m.id for m in current_confirmed(engine, {m.id: m for m in statements})} == expected
    assert engine.extension_history[-1]["kind"] == "supersede"
    assert engine.lineage[revised.id]["derived_from"] == wrong.id
    assert engine.config["budget"] - engine.budget_remaining == init.ledger.counts["env_step"] + confirm.ledger.counts["env_step"]

    restored = []
    for original in (init, confirm):
        manifest = original.manifest
        other = FormalProducerV1(manifest, expected_manifest_sha256=fingerprint(manifest))
        archive = original.archive()
        other.restore_archive(archive, statements, expected_archive_sha256=fingerprint(archive))
        restored.append(other)
    reloaded = KnowledgeEvolutionV2.from_dict(engine.to_dict(), authorities=[r.authority for r in restored])
    assert canonical(reloaded.to_dict()) == canonical(engine.to_dict())
    assert {m.id for m in current_confirmed(reloaded, {m.id: m for m in statements})} == expected


@pytest.mark.parametrize("fault", ["no_commit", "already_completed", "unknown", "confounded", "incomplete"])
def test_whole_window_necessity_cannot_substitute_for_start_role(fault):
    p = producer("confirmation", [("wood_sword", 1, [TABLE])], 822)
    mechanism = relation("sword", "wood_sword", backend="synthetic")
    engine = state(p)
    register(engine, mechanism)
    result = p.collect(engine, p.manifest["queries"][0], mechanism)
    entry = p.archive()["entries"][result["attempt_id"]]
    trace = entry["trace"]
    if fault == "no_commit":
        trace["late"]["commit"] = []
    elif fault == "already_completed":
        trace["late"]["commit"][0]["released"]["facts"]["inventory"]["wood_sword"] = 1
    elif fault == "unknown":
        trace["late"]["commit"][0]["released"]["facts"]["nearby"]["table"] = "unknown"
    elif fault == "confounded":
        trace["late"]["commit"][0]["comparison"]["checks"]["rng_unchanged"] = False
    elif fault == "incomplete":
        trace["early"]["rows"].pop()
    verdict = adjudicate(trace, entry["rows"], "wood_sword", TABLE, mechanism.p_start)
    assert verdict["start_role"] == "bottom"
    assert verdict["outcome"] == ("UNKNOWN" if fault == "incomplete" else "PROVEN_UNREACHABLE")


def test_dev_receipts_never_count_and_independent_attempt_charges_once():
    p = producer("development", [("wood_sword", 1, [TABLE])], 32115)
    mechanism = relation("sword", "wood_sword", backend="synthetic")
    engine = state(p)
    register(engine, mechanism)
    result = p.collect(engine, p.manifest["queries"][0], mechanism)
    assert result["actual_steps"] == 20 and result["physical_verdict"]["start_role"] == 1
    assert all(u["observation"] == "bottom" and not u["counted"] for u in result["updates"])
    before = canonical(engine.to_dict())
    p.associate(engine, result["attempt_id"], mechanism)
    assert canonical(engine.to_dict()) == before
    with pytest.raises(PermissionError):
        initialize_k0(p, engine)


def test_budget_exhaustion_does_not_construct_or_charge():
    p = producer("development", [("wood_sword", 1, [TABLE])], 32115)
    m = relation("sword", "wood_sword", backend="synthetic")
    engine = state(p, budget=19)
    register(engine, m)
    result = p.collect(engine, p.manifest["queries"][0], m)
    assert result["status"] == "not_executed" and p.ledger.rows == [] and engine.budget_remaining == 19


def test_physical_cost_survives_missing_temporal_commit():
    class BrokenPhase(FakeRoom):
        def craft(self, target, before_commit):
            return self._step("make_" + target)
    p = producer("confirmation", [("wood_sword", 1, [TABLE])], 825, factory=BrokenPhase)
    m = relation("sword", "wood_sword", backend="synthetic")
    engine = state(p)
    register(engine, m)
    result = p.collect(engine, p.manifest["queries"][0], m)
    assert result["status"] == "pending" and result["actual_steps"] == 20
    assert engine.budget_remaining == 11980
    assert all(engine.claims[u["claim_id"]]["kind"] != "start_role" for u in result["updates"])


@pytest.mark.parametrize("partition", ["initialization", "confirmation", "final_downstream"])
def test_unpermitted_native_roles_refuse_before_touching_scene_payload(partition):
    class ForbiddenScenes:
        def __iter__(self):
            pytest.fail("未授权不能读取场景")
    manifest = dict(partition=partition, scope=scope("native"), scenes=ForbiddenScenes())
    with pytest.raises(PermissionError):
        FormalProducerV1(manifest, expected_manifest_sha256="0" * 64)


def test_disjoint_sources_reject_relabelled_physical_scene():
    a = probe_scene(7, 3, partition="development")
    b = deepcopy(a)
    b.update(partition="initialization", scene_id="different", base_world_id="new_base", seed=22)
    with pytest.raises(ValueError, match="重复使用物理场景"):
        check_partition_disjoint([dict(partition="development", scenes=[a]), dict(partition="initialization", scenes=[b])])


def _toy_chain(scene, knowledge):
    stock = dict(wood_pickaxe=0, stone_pickaxe=0, **scene["initial_inventory"])
    room = {(x, y): col[y] for x, col in enumerate(scene["room"]) for y in range(9)}
    state, player, facing = Navigation(tuple(scene["facing"])), (4, 4), tuple(scene["facing"])
    planner = CompositionPlannerV1(lambda view: view)
    actions = []
    for _ in range(scene["max_steps"] - 1):
        table = any(value == "table" and max(abs(x-player[0]), abs(y-player[1])) <= 1 for (x, y), value in room.items())
        public = {(x-player[0], y-player[1]): value for (x, y), value in room.items()
                  if abs(x-player[0]) <= 4 and abs(y-player[1]) <= 3}
        action, _ = planner.action(dict(rgb=public, inventory=stock.copy(), nearby={"table": table}), state, knowledge)
        assert action in ACTION_NAMES
        actions.append(action)
        state.advance(action)
        if action in MOVES:
            facing = MOVES[action]
        forward = (player[0] + facing[0], player[1] + facing[1])
        if action in MOVES and room.get(forward) in WALKABLE:
            player = forward
        if action == "do" and room.get(forward) == "tree":
            stock["wood"] += 1
            room[forward] = "grass"
        elif action == "do" and room.get(forward) == "stone" and stock["wood_pickaxe"]:
            stock["stone"] += 1
            room[forward] = "path"
        elif action == "make_wood_pickaxe" and table and stock["wood"]:
            stock["wood"] -= 1
            stock["wood_pickaxe"] = 1
        elif action == "make_stone_pickaxe" and table and stock["wood"] and stock["stone"]:
            return True, 1 + len(actions), actions
    return False, 1 + len(actions), actions


def test_predeclared_multistep_scenes_have_budget_and_threshold_cost_separation():
    views = development_views()
    rows = []
    for block in development_schedule():
        for scene in block["tasks"]:
            result = {arm: _toy_chain(scene, views[arm]) for arm in DIAGNOSTIC_ARMS}
            assert not result["public_fallback"][0]
            assert result["wood1_view"][0]
            assert result["wood1_view"][2].index("make_wood_pickaxe") < result["wood1_view"][2].index("do")
            wrong_actions = result["wood2_view"][2]
            if "make_wood_pickaxe" in wrong_actions:
                assert wrong_actions.index("do") < wrong_actions.index("make_wood_pickaxe")
            # 紧预算下两臂可能花同样多步，只有 wood1 在截止点成功。
            assert result["wood2_view"][1] >= result["wood1_view"][1]
            if result["wood2_view"][0]:
                assert result["wood2_view"][1] > result["wood1_view"][1]
            rows.append(result["wood2_view"][0])
    assert any(rows) and not all(rows)
    with pytest.raises(PermissionError):
        downstream_scene(ROOTS[0], 0, partition="final_downstream")
