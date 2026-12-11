"""Paired detector-only diagnostic using a delayed public witness, never V2 evidence."""

from collections import Counter
import json
from pathlib import Path

from experiments.alfworld_kecrl_v3_checkpoint import durable_write
from experiments.alfworld_kecrl_v3_engine import HEAT, PARENT
from experiments.alfworld_kecrl_v3_workers import eligible_games, kitchen_recipes, split_for
from src.environments.alfworld_kecrl_adapter_v1 import Atom, InteractionLedger, PublicDetector, Truth
from src.environments.alfworld_kecrl_adapter_v3 import encoded, episode_factory


def diagnostic(protocol, episodes=36):
    if not 1 <= episodes <= 60:
        raise ValueError("bounded diagnostic only")
    ledger = InteractionLedger(episodes * 24)
    split = split_for(protocol)
    opening = episode_factory(split, protocol["corpus"]["root"], ledger, roles={"development"}, limit=25)
    games = [game for _, game in eligible_games(protocol, "development") if Path(game).parts[1].startswith(HEAT + "-")][:8]
    rates = (0., .20)
    stats = {rate: Counter() for rate in rates}
    witnessed = 0
    for index in range(episodes):
        game = games[index % len(games)]
        adapter = opening(game, "development", "probe")
        detector = {rate: PublicDetector(fp_rate=rate, noise_seed=protocol["seeds"][0]) for rate in rates}
        view = {}

        def reset(key):
            clean = adapter.reset(key)
            for rate, parser in detector.items():
                parser.reset(key)
                view[rate] = parser.observe(clean.text).detector_only()
            return clean

        def step(command):
            result = adapter.step(command)
            for rate, parser in detector.items():
                view[rate] = parser.observe(result.observation.text, command).detector_only()
            for atom, truth in view[0.].facts:
                if truth is Truth.FALSE:
                    for rate in rates:
                        stats[rate]["known_false"] += 1
                        stats[rate]["false_to_true"] += int(view[rate].detect(atom) is Truth.TRUE)
            return result

        try:
            recipes = kitchen_recipes(reset, step, f"noise:{index}")
            if "TransformObject" not in recipes:
                continue
            recipe = recipes["TransformObject"]
            obj, appliance = (dict(recipe.bindings)[name] for name in ("$o", "$r"))
            relation = Atom("In", (obj, appliance))
            step(f"go to {appliance}")
            if view[0.].detect(Atom("Open", (appliance,))) is not Truth.TRUE:
                step(f"open {appliance}")
            placed = step(f"move {obj} to {appliance}")
            if placed.terminated or view[0.].detect(relation) is not Truth.TRUE:
                continue
            step(f"close {appliance}")
            if view[0.].detect(relation) is not Truth.UNKNOWN:
                continue
            proposed = {rate: {mode: view[rate].permits(((relation, Truth.FALSE),), binary=binary)
                               for mode, binary in (("trivalent", False), ("closed_world", True))} for rate in rates}
            step(f"open {appliance}")
            if view[0.].detect(relation) is not Truth.TRUE:
                continue
            witnessed += 1
            for rate in rates:
                for mode, error in proposed[rate].items():
                    stats[rate][f"{mode}_erroneous_absence_proposals"] += int(error)
        finally:
            adapter.close()
    if witnessed == 0:
        raise RuntimeError("no delayed public witness for the negative guard")
    return dict(status="development_shadow_update_only", paired_episodes=episodes, delayed_witness_cases=witnessed,
                matrix={str(rate): {**stats[rate],
                                   "realized_fp_rate": stats[rate]["false_to_true"] / stats[rate]["known_false"],
                                   "trivalent_erroneous_absence_rate": stats[rate]["trivalent_erroneous_absence_proposals"] / witnessed,
                                   "closed_world_erroneous_absence_rate": stats[rate]["closed_world_erroneous_absence_proposals"] / witnessed}
                        for rate in rates}, ledger=ledger.snapshot(), real_knowledge_updates=0)


if __name__ == "__main__":
    destination = Path("results/alfworld-kecrl-v1/phase3-noise-2026-12-12.json")
    if destination.exists():
        raise FileExistsError(destination)
    result = diagnostic(json.loads(PARENT.read_bytes())["protocol"])
    durable_write(destination, encoded(result), exclusive=True)
    print(json.dumps(result, ensure_ascii=False, indent=2))
