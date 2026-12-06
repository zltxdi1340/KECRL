"""零原生环境，合成清单及固定 30 根流的完整执行/独立评分回归。"""
from __future__ import annotations

import builtins
from collections import Counter
from copy import deepcopy
from fractions import Fraction
import multiprocessing
import os
from pathlib import Path
import time

import pytest

from experiments import audit_and_score_crafter_formal_v2 as audit
from experiments import crafter_knowledge_formal_manifests_v2 as manifests
from experiments import run_crafter_knowledge_formal_v2 as runner
from experiments.crafter_knowledge_composition_v1 import MOVES, WALKABLE
from experiments.crafter_knowledge_controlled_probe_v2 import PublicPrimitiveExecutor
from experiments.crafter_knowledge_formal_producer_v1 import initial_candidate, initial_error
from experiments.crafter_knowledge_formal_review_v2 import write_new
from experiments.crafter_knowledge_variance_v7 import file_sha256, write_json
from src.knowledge.evidence_v2 import fingerprint


@pytest.fixture(autouse=True)
def cpu_and_constructor_guard(monkeypatch):
    for name, value in {"CUDA_VISIBLE_DEVICES":"", "OMP_NUM_THREADS":"1",
                        "MKL_NUM_THREADS":"1", "OPENBLAS_NUM_THREADS":"1"}.items():
        monkeypatch.setenv(name, value)
    import_original = builtins.__import__
    def guarded(name, *args, **kwargs):
        if name == "crafter" or name.startswith("crafter."):
            pytest.fail("v2 合成执行和审计禁止导入原生 Crafter")
        return import_original(name, *args, **kwargs)
    monkeypatch.setattr(builtins, "__import__", guarded)


class FixtureRoom:
    def __init__(self, scene, ledger):
        self.scene, self.ledger, self.executor = scene, ledger, PublicPrimitiveExecutor()
        self.room = deepcopy(scene["room"])
        self.stock = deepcopy(scene["initial_inventory"])
        self.facing, self.location, self.tick = tuple(scene["facing"]), (4,4), 0
        for kind in ("construct","reset","controlled_rebuild"):
            row = ledger.begin(kind, scene["scene_id"])
            ledger.finish(row, time.perf_counter(), internal_world_resets=0,
                          actual_room_sha256=fingerprint(scene["room"]),
                          actual_initial_sha256=scene.get("initial_sha256"))

    def _tile(self, cell):
        x, y = cell
        return self.room[x][y] if 0 <= x < 9 and 0 <= y < 9 else "water"

    def _table(self):
        x, y = self.location
        return any(self._tile((x+dx,y+dy)) == "table" for dx in (-1,0,1) for dy in (-1,0,1))

    def observation(self):
        x, y = self.location
        local = {(dx,dy):self._tile((x+dx,y+dy)) for dx in range(-4,5) for dy in range(-3,4)
                 if (dx,dy)!=(0,0)}
        return dict(inventory=dict(self.stock), nearby=dict(table=self._table()), rgb=local)

    def refresh(self):
        pass

    def clone(self):
        row = self.ledger.begin("clone", self.scene["scene_id"])
        child = object.__new__(type(self))
        child.__dict__ = dict(self.__dict__, room=deepcopy(self.room), stock=dict(self.stock))
        self.ledger.finish(row, time.perf_counter())
        return child

    def _audit_signature(self):
        return dict(materials=deepcopy(self.room), walkability=[[m in WALKABLE for m in col] for col in self.room],
                    inventory=dict(self.stock), objects=[["Player",list(self.location)]], position=list(self.location),
                    facing=list(self.facing), tick=self.tick, daylight=.8, sleeping=False,
                    life_counters=[0,0,0,0], rng="fixture_deterministic")

    def apply(self, intervention):
        if intervention["kind"] == "inventory":
            self.stock[intervention["item"]] = intervention["value"]
        else:
            (x,y), (a,b) = self.scene["table_near"], self.scene["table_far"]
            self.room[x][y], self.room[a][b] = "stone", "table"

    def _step(self, action, before_commit=None):
        row = self.ledger.begin("env_step", self.scene["scene_id"], action=action)
        self.tick += 1
        if action in MOVES:
            self.facing = MOVES[action]
        x,y = self.location[0]+self.facing[0], self.location[1]+self.facing[1]
        material = self._tile((x,y))
        if action in MOVES and material in WALKABLE:
            self.location = (x,y)
        elif action == "do" and material == "tree":
            self.stock["wood"] += 1
            self.room[x][y] = "grass"
        elif action == "do" and material == "stone" and self.stock["wood_pickaxe"] > 0:
            self.stock["stone"] += 1
            self.room[x][y] = "path"
        target = action.removeprefix("make_")
        stone = int(target == "stone_pickaxe")
        if (action.startswith("make_") and target in manifests.TARGETS and self._table()
                and self.stock["wood"] >= 1 and self.stock["stone"] >= stone):
            self.stock["wood"] -= 1
            self.stock["stone"] -= stone
            if before_commit:
                before_commit()
            self.stock[target] += 1
        self.ledger.finish(row, time.perf_counter(), native_step_delta=1, world_tick_delta=1)
        return self.observation()

    def public_step(self, action):
        return self._step(action)

    def craft(self, target, before_commit):
        return self._step("make_"+target, before_commit)

    def close(self):
        pass


def _binding(index):
    return {key:index[key] for key in ("schema_version", "backend", "central_freeze_sha256", "closure_sha256")} | dict(
        status="synthetic_test_binding", manifest_commitments_sha256=fingerprint(index),
        analysis_sha256=file_sha256(manifests.ANALYSIS), formal_scientific_freeze=False, execution_binding_complete=False)


@pytest.fixture(scope="module")
def synthetic_vault(tmp_path_factory):
    requested = os.environ.get("KECRL_CRAFTER_FORMAL_V2_EVIDENCE")
    if requested:
        parent = Path(requested).resolve()
        assert parent.is_relative_to(manifests.ROOT/"results")
        parent.mkdir(exist_ok=False)
    else:
        parent = tmp_path_factory.mktemp("formal-v2")
    prepared = manifests.closure()
    index, sha = manifests.make_package(parent/"synthetic-manifests", backend="synthetic", prepared=prepared)
    binding = _binding(index)
    assert sha == fingerprint(index)
    write_json(parent/"source-closure.json", prepared)
    write_json(parent/"synthetic-binding.json", binding)
    vault = manifests.RoleVault(parent/"synthetic-manifests", binding=binding, expected_binding_sha256=fingerprint(binding),
                                prepared=prepared)
    return parent, vault


def test_native_manifest_prepare_denies_before_any_scene_generation(monkeypatch, tmp_path):
    monkeypatch.setattr(manifests, "_make_role", lambda *a,**k: pytest.fail("未准入原生生成"))
    with pytest.raises(PermissionError):
        manifests.make_package(tmp_path/"sealed", backend="native", prepared={})
    assert not (tmp_path/"sealed").exists()


def test_vault_rejects_future_roles_and_other_roots_before_reading(synthetic_vault, monkeypatch):
    _, vault = synthetic_vault
    root = manifests.ROOT_SEEDS[0]
    permit = manifests.ticket(vault.binding, "knowledge", 0)
    def forbid_file(*args, **kwargs):
        pytest.fail("拒止应发生在任何工作负载文件字节读取之前")
    with monkeypatch.context() as context:
        original = Path.read_bytes
        def guard(path):
            return forbid_file() if path.is_relative_to(vault.directory) else original(path)
        context.setattr(Path, "read_bytes", guard)
        with pytest.raises(PermissionError):
            vault.open_role(root, "final_downstream", permit=permit, expected_permit_sha256=fingerprint(permit),
                            purpose="knowledge", shard=0)
        with pytest.raises(PermissionError):
            vault.open_role(root+1, "initialization", permit=permit, expected_permit_sha256=fingerprint(permit),
                            purpose="knowledge", shard=0)
        with pytest.raises(PermissionError):
            vault.open_role(root, "initialization", permit=permit, expected_permit_sha256="0"*64,
                            purpose="knowledge", shard=0)


def test_geometry_not_determined_by_role_labels_and_pairing_checks(synthetic_vault):
    _, vault = synthetic_vault
    root = manifests.ROOT_SEEDS[0]
    p = manifests.ticket(vault.binding,"knowledge",0)
    m = vault.open_role(root,"acquisition",permit=p,expected_permit_sha256=fingerprint(p),purpose="knowledge",shard=0)
    room = m["scenes"][0]["room"]
    assert manifests.geometry_fingerprint(room)==manifests.geometry_fingerprint([list(reversed(c)) for c in reversed(room)])
    tamper = deepcopy(m)
    tamper["schedule"]["no_knowledge"] = tamper["schedule"]["no_knowledge"][1:]
    with pytest.raises(ValueError, match="四臂"):
        manifests.check_role_manifest(tamper,vault.roots[root],"acquisition","synthetic")
    tamper = deepcopy(m)
    tamper["scenes"][0]["initial_inventory"]["wood"] = 2
    with pytest.raises(ValueError, match="初态"):
        manifests.check_role_manifest(tamper,vault.roots[root],"acquisition","synthetic")


def _knowledge_worker(vault, output, shard):
    permit = manifests.ticket(vault.binding, "knowledge", shard)
    runner.run_knowledge_shard(vault, output, shard, permit=permit, expected_permit_sha256=fingerprint(permit),
                               synthetic_factory=FixtureRoom)


def _final_worker(vault, output, shard, seal, sha):
    permit = manifests.ticket(vault.binding, "final", shard, sha)
    runner.run_final_shard(vault, output, shard, permit=permit, expected_permit_sha256=fingerprint(permit),
                          knowledge_seal=seal, expected_knowledge_seal_sha256=sha, synthetic_factory=FixtureRoom)


def _four_workers(target, *arguments):
    context = multiprocessing.get_context("fork")
    processes = [context.Process(target=target, args=(*arguments[:2], shard, *arguments[2:])) for shard in range(4)]
    for process in processes:
        process.start()
    try:
        for process in processes:
            process.join(480)
            assert process.exitcode == 0
    finally:
        for process in processes:
            if process.is_alive():
                process.terminate()
                process.join()


def test_full_30_root_four_arm_pipeline_and_fresh_cpu_audit(synthetic_vault):
    parent, vault = synthetic_vault
    output = parent/"raw-synthetic"
    with pytest.raises(PermissionError, match="终止回执"):
        runner.seal_stage(output, vault.binding, "knowledge")
    started = time.perf_counter()
    _four_workers(_knowledge_worker, vault, output)
    knowledge, sha_k = runner.seal_stage(output, vault.binding, "knowledge")
    assert [sum(row["shard"]==shard for row in knowledge["roots"].values()) for shard in range(4)] == [8,8,7,7]
    faults = [key for key,row in knowledge["roots"].items() if row["status"] != "sealed"]
    assert not faults, [manifests.load(output/"knowledge"/key/"receipt.json")["fault"] for key in faults]
    assert not (output/"final").exists()
    permit = manifests.ticket(vault.binding, "final", 0, sha_k)
    tamper = deepcopy(knowledge)
    tamper["roots"].pop(str(manifests.ROOT_SEEDS[-1]))
    with pytest.raises(PermissionError):
        runner.run_final_shard(vault,output,0,permit=permit,expected_permit_sha256=fingerprint(permit),
                              knowledge_seal=tamper,expected_knowledge_seal_sha256=fingerprint(tamper),synthetic_factory=FixtureRoom)
    _four_workers(_final_worker, vault, output, knowledge, sha_k)
    final, sha_f = runner.seal_stage(output,vault.binding,"final",knowledge_seal_sha256=sha_k)
    assert {row["status"] for row in final["roots"].values()} == {"sealed"}
    worker_seconds = time.perf_counter()-started
    permit = manifests.ticket(vault.binding,"score",None,sha_f)
    # 使用不同 CPU 进程读取冻结载荷与动态账本，不继承 worker 状态。
    context = multiprocessing.get_context("fork")
    def scoring():
        result = audit.score(vault,output,permit=permit,expected_permit_sha256=fingerprint(permit),
                             knowledge_seal=knowledge,expected_knowledge_seal_sha256=sha_k,
                             final_seal=final,expected_final_seal_sha256=sha_f)
        write_new(parent/"synthetic-audit.json", result)
    process = context.Process(target=scoring)
    process.start()
    process.join(480)
    if process.is_alive():
        process.terminate()
        process.join()
    assert process.exitcode == 0
    result = manifests.load(parent/"synthetic-audit.json")
    cost = result["total_cost_counts"]
    assert result["backend"] == "synthetic" and result["observed_roots"] == 30
    assert result["shard_counts"] == [8,8,7,7]
    assert cost["env_step"] <= 137280 and cost["probe"] == 4290 and cost["clone"] <= 85800 and cost["reset"] == 10770
    assert all(row["native_core_replay"]["init_probe_steps"]==780 and row["native_core_replay"]["supersede_count"]==1
               for row in result["roots"])
    assert all(row["arms"]["no_knowledge"]["final_success_over_15"] == [0,15] for row in result["roots"])
    assert all(row["arms"]["verified_evolution"]["active_correct_slots_over_3"] == [3,3]
               and row["arms"]["empirical_unverified"]["active_correct_slots_over_3"] == [2,3] for row in result["roots"])
    assert result["analysis"]["primary"]["status"] == "zero_variance_no_inference"
    assert result["analysis"]["primary"]["p"] is None
    write_json(parent/"full-chain-receipt.json",dict(roots=30,arms=4,phase1_root_seal_sha256=sha_k,
        phase2_root_seal_sha256=sha_f,synthetic_cost_counts=cost,worker_wall_seconds=worker_seconds,
        audit_sha256=file_sha256(parent/"synthetic-audit.json"),native_env_constructions=0,real_role_payload_accesses=0))


def test_exact_global_envelope_meters_refuse_each_excess_physical_operation():
    totals, shards = Counter(), Counter()
    for offset, root in enumerate(manifests.ROOT_SEEDS):
        root_counts = Counter()
        schedule = [("initialization",runner.COMMON),("confirmation",runner.VERIFIED)]
        schedule += [(role,arm) for role in ("acquisition","final_downstream") for arm in manifests.GROUPS]
        for role,arm in schedule:
            ledger = runner.RoleLedger(role,arm,started=time.perf_counter())
            for kind,limit in ledger.limits.items():
                for _ in range(limit):
                    row = ledger.begin(kind,str(root))
                    ledger.finish(row,time.perf_counter())
                with pytest.raises(RuntimeError):
                    ledger.begin(kind,str(root))
            root_counts.update(ledger.counts)
        assert root_counts["env_step"] == 4576
        assert root_counts["probe"] == 143
        totals.update(root_counts)
        shards[offset%4]+=1
    assert (totals["env_step"],totals["probe"],totals["clone"],totals["reset"])==(137280,4290,85800,10770)
    assert list(shards.values())==[8,8,7,7]
    output = os.environ.get("KECRL_CRAFTER_FORMAL_V2_EVIDENCE")
    if output:
        write_json(Path(output)/"exact-cap-meter-test.json",dict(simulated_meter=totals, sharded_root_counts=list(shards.values())))


def test_failed_root_preserves_attempted_cost_and_cannot_be_replaced(synthetic_vault,tmp_path):
    _, vault = synthetic_vault
    class Failure(FixtureRoom):
        def public_step(self, action):
            self.ledger.begin("env_step",self.scene["scene_id"],action=action)
            raise RuntimeError("合成故障：原生调用前仅写开始事件")
    root = manifests.ROOT_SEEDS[0]
    permit = manifests.ticket(vault.binding,"knowledge",0)
    rec = runner._run_knowledge_root(vault,tmp_path/"failed",root,0,permit,fingerprint(permit),Failure)
    assert rec["root_seed"] == root and rec["status"]=="technical_fault"
    folder=tmp_path/"failed"/"knowledge"/str(root)
    ledgers, _, cost = audit._journals(folder,rec)
    assert cost["env_step"] > 0 and cost["env_step"] == cost["probe"]
    assert not (folder/"primary.json").exists()
    assert manifests.load(folder/"access.json").keys() == {"initialization"}
    assert all(r["completed"] is False for rows in ledgers.values() for r in rows.values() if r["kind"]=="env_step")
    with pytest.raises(FileExistsError):
        runner._run_knowledge_root(vault,tmp_path/"failed",root,0,permit,fingerprint(permit),FixtureRoom)


def test_content_correctness_is_the_same_for_empirical_and_verified_labels():
    backend="synthetic"
    known = initial_candidate(backend)
    empirical = runner.item(known,"public_success")
    verified = deepcopy(empirical)
    verified["mechanism"]["cognitive_status"]="confirmed"
    verified["origin"]="verified_confirmation"
    assert audit.content_score([empirical],backend)==audit.content_score([verified],backend)
    wrong = runner.item(initial_error(backend),"experimental_injection")
    assert audit.content_score([empirical,wrong],backend)["numerator"]==1
    conflict=deepcopy(empirical)
    conflict["mechanism"]["p_start"][0]["threshold"]=2
    assert audit.content_score([empirical,conflict],backend)["numerator"]==0


@pytest.mark.parametrize("constant",[Fraction(0),Fraction(1,3),Fraction(-1,3)])
def test_degenerate_zero_variance_reports_no_inference(constant):
    result=audit.paired_analysis({root:constant for root in manifests.ROOT_SEEDS})
    assert result["p"] is result["ci95"] is None and result["sample_variance"]==0


def test_inferential_formula_missing_rule_and_holm():
    roots=manifests.ROOT_SEEDS
    assert audit._two_sided_p_df29(audit.T_CRITICAL_29) == pytest.approx(.05,abs=1e-10)
    assert audit._two_sided_p_df29(0) == pytest.approx(1.,abs=1e-10)
    result=audit.paired_analysis({root:Fraction(i%2,3) for i,root in enumerate(roots)})
    assert result["status"]=="paired_t_df29" and result["p"]<.001 and result["ci95"][0]>0
    missing=audit.paired_analysis({root:None if i==0 else Fraction(1,3) for i,root in enumerate(roots)})
    assert missing["fixed_n"]==30 and missing["observed_n"]==29 and missing["missing_roots"]==[roots[0]]
    assert missing["p"] is None and missing["full_N_identification_bounds"]==pytest.approx([13/45,16/45])
    result=audit.holm({"a":{"p":.01},"b":{"p":.03},"c":{"p":None}},gate=True)
    assert [result[k]["holm_p"] for k in ("a","b","c")]==[.03,.06,1.]
    assert [result[k]["confirmatory_rejection"] for k in ("a","b","c")]==[True,False,False]
    with pytest.raises(ValueError):
        audit.paired_analysis(dict.fromkeys(roots[:-1],Fraction(0)))
