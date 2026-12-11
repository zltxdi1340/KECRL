"""Paired CPU sampling + single GPU update throughput with no final-game access."""

import argparse
from collections import Counter
import json
from pathlib import Path
from time import perf_counter

from experiments.alfworld_kecrl_v3_checkpoint import durable_write
from experiments.alfworld_kecrl_v3_engine import HEAT, PARENT, _rows, pool
from experiments.alfworld_kecrl_v3_workers import eligible_games, work
from src.environments.alfworld_kecrl_adapter_v3 import encoded


def benchmark(protocol, device, jobs=32):
    import torch
    from experiments.alfworld_kecrl_skills_v1 import SkillEvolution

    games = [game for _, game in eligible_games(protocol, "development") if Path(game).parts[1].startswith(HEAT + "-")][:jobs]
    if len(games) != jobs:
        raise ValueError("insufficient development benchmark games")
    reference = None
    summaries = []
    for workers, cache in ((1, "off"), (1, "disk"), (8, "disk"), (16, "disk"), (32, "disk")):
        torch.manual_seed(protocol["seeds"][0])
        started = perf_counter()
        stats = Counter()
        with pool(workers) as executor:
            futures = [executor.submit(work, protocol, game, "fixture", 80, cache, 2) for game in games]
            results = [future.result() for future in futures]
        for result in results:
            stats.update(result["cache"])
        steps = sum(result["ledger"]["total"] for result in results)
        rows = _rows(results)
        signature = [(result["ledger"]["total"], sorted(recipe.command for recipe, _ in result["samples"])) for result in results]
        if reference is not None and signature != reference:
            raise RuntimeError("different native work across cache conditions")
        reference = signature
        rollout_seconds = perf_counter() - started
        model = SkillEvolution(device, evolve=False)
        for family, records in rows.items():
            learner = model.instantiate(family)
            model.adapt(learner, records)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        seconds = perf_counter() - started
        seen = sorted({result["pid"] for result in results})
        row = dict(cache=cache, workers=workers, worker_processes=len(seen), seconds=seconds, rollout_seconds=rollout_seconds,
                   steps=steps, steps_per_second=steps / seconds, cache_events=dict(stats),
                   target_optimizer_updates=model.optimizer_steps["target"], samples=sum(map(len, rows.values())))
        summaries.append(row)
        print(row, flush=True)
    return dict(status="paired_development_fixture_benchmark", device=str(device), results=summaries, games=games)


if __name__ == "__main__":
    import torch
    from experiments.alfworld_kecrl_skills_v1 import compute_device

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "gpu1"), default="gpu1")
    args = parser.parse_args()
    torch.set_num_threads(1)
    destination = Path("results/alfworld-kecrl-v1/phase3-throughput-2026-12-12.json")
    if destination.exists():
        raise FileExistsError(destination)
    result = benchmark(json.loads(PARENT.read_bytes())["protocol"], compute_device(args.device))
    durable_write(destination, encoded(result), exclusive=True)
