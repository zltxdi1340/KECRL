"""Two isolated GPU1 development fixtures, no training or final payload access."""

from dataclasses import replace
import json
import os
from pathlib import Path

from experiments.alfworld_kecrl_baselines_v1 import make_arm
from experiments.alfworld_kecrl_planner_v1 import BackwardPlanner
from experiments.alfworld_kecrl_v1_evaluator import digest, verify_freeze
from experiments.alfworld_kecrl_v1_smoke import PROBE_GAME, PROBE_PREFIX
from experiments.alfworld_kecrl_v3_audit import audit
from experiments.alfworld_kecrl_v3_checkpoint import durable_write
from experiments.alfworld_kecrl_v3_production import CHECKPOINTS, PARENT, ROOT
from experiments.alfworld_kecrl_v3_supervisor import OWNERSHIP
from experiments.alfworld_kecrl_v3_workers import split_for
from experiments.alfworld_kecrl_v36_custody import CONTROL, RUNS, gpu_node, isolate
from experiments.alfworld_kecrl_v36_production import audited_reuse_events, frozen_episode
from src.environments.alfworld_kecrl_adapter_v1 import InteractionLedger
from src.environments.alfworld_kecrl_adapter_v3 import encoded, episode_factory


class Prepared:
    def __init__(self, adapter, observation, transcript):
        self._ledger, self.step = adapter._ledger, adapter.step
        self.observation = replace(observation, text="\n".join(transcript))

    def reset(self, _):
        return self.observation


def smoke(protocol, prior, device):
    record = prior["modules"]["TransferObject"]
    output = []
    for method in ("Full", "Static"):
        ledger = InteractionLedger(20)
        opening = episode_factory(split_for(protocol), protocol["corpus"]["root"], ledger, roles={"development"}, limit=16)
        adapter = opening(PROBE_GAME, "development", "reuse")
        try:
            obs = adapter.reset("v36-fixture")
            transcript = [obs.text]
            for command in (*PROBE_PREFIX, "heat apple 3 with microwave 1", "go to countertop 1"):
                result = adapter.step(command)
                if result.terminated or result.truncated:
                    raise AssertionError("fixture ended before qualified execution")
                obs = result.observation
                transcript.append(obs.text)
            before = ledger.total
            planner = BackwardPlanner()
            planner.surfaces = frozenset()
            modules = {record["module"]: record} if method == "Full" else {}
            outcome, used = frozen_episode(Prepared(adapter, obs, transcript), "v36", 1, planner, make_arm(method), modules, device)
            steps = ledger.total - before
            expected = ("success", 1) if method == "Full" else ("unavailable", 0)
            if (outcome, steps) != expected:
                raise AssertionError(f"{method}: {outcome}, {steps}, {ledger.events[-1]}")
            boundary = next(index for index, event in enumerate(ledger.events) if event["event"] == "reset")
            receipts = [ledger.events[boundary], *ledger.events[-steps:]] if steps else [ledger.events[boundary]]
            audited_reuse_events(receipts, modules=modules)
            output.append(dict(method=method, fixture_steps=before, execution_steps=steps, outcome=outcome, modules=used,
                               budget=ledger.snapshot(), receipts=receipts))
        finally:
            adapter.close()
    return output


if __name__ == "__main__":
    import torch
    from experiments.alfworld_kecrl_skills_v1 import compute_device

    parent = verify_freeze(PARENT, "d898f9f4d8645b8ad83ba87284d3519b808a9e8c348f2c2c01ee29bc7a54553d")
    config = parent["protocol"]
    evidence = Path("results/alfworld-kecrl-v1/phase3-cases-v2-2026-12-12-through-12.json")
    if digest(evidence) != parent["development_evidence_sha256"][str(evidence)]:
        raise PermissionError("historical qualification evidence changed")
    prior = json.loads(evidence.read_bytes())
    if audit(prior, config)["modules"] != 4:
        raise PermissionError("historical qualification audit failed")
    directory = ROOT / CHECKPOINTS / "v36-smoke"
    scratch = directory / "scratch"
    for path in (ROOT / CONTROL, ROOT / RUNS, ROOT / OWNERSHIP, scratch):
        path.mkdir(parents=True, exist_ok=True)
    os.environ.update(TMPDIR=str(scratch), TEMP=str(scratch), TMP=str(scratch), CUDA_CACHE_PATH=str(scratch))
    node = gpu_node()
    torch.set_num_threads(1)
    device = compute_device("gpu1")
    torch.empty(0, device=device)
    isolate("smoke", directory, scratch, gpu=node)
    rows = smoke(config, prior, device)
    durable_write(directory / "two-cell-evidence.json", encoded(rows), exclusive=True)
    print(json.dumps(rows, ensure_ascii=False))
