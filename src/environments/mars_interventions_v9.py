"""Controlled one-action Mars adapter. The learner receives only explicit facts."""

from dataclasses import asdict
import numpy as np
from src.knowledge.contracts import KnowledgeEvidence
from src.knowledge.adaptive_intervention import Access

ITEMS = ("wood", "stone", "iron", "coal", "diamond", "sapling")
MATERIALS = ("table", "furnace", "tree")
SCHEMA = tuple("has." + k for k in ITEMS) + tuple("near." + k for k in MATERIALS)
POSITIONS = ((-1, -1), (1, -1), (1, 1), (-1, 1))
SCOPE = "world_terr_npc_ach/isolated-craft-v9/1"


class CraftLab:
    def __init__(self, env, install, step, textures):
        self.env = env
        self._install = install
        self._step = step
        self._textures = np.array(
            [textures.get(name, (7, 7))[:, :, :3] for name in ("grass", *MATERIALS)],
            dtype=np.float32,
        )
        self.actions = tuple(a for a in env.action_names if a.startswith("make_"))
        self.calls = 0

    def _visible(self, frame):
        cells = {}
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                if dx == dy == 0:
                    continue
                i, j = 7 * (4 + dy), 7 * (4 + dx)
                patch = frame[i : i + 7, j : j + 7].transpose(1, 0, 2)
                errors = ((patch - self._textures) ** 2).mean(axis=(1, 2, 3))
                if np.sum(errors == errors.min()) != 1:
                    raise ValueError("ambiguous local observation")
                cells[dx, dy] = ("grass", *MATERIALS)[int(errors.argmin())]
        return cells

    def run(self, action, seed, facts, removed=None):
        if (
            action not in self.actions
            or set(facts) != set(SCHEMA)
            or any(type(v) is not bool for v in facts.values())
        ):
            raise ValueError("invalid fixture")
        if removed is not None and not facts.get(removed):
            raise ValueError("no legal single removal")
        active = dict(facts)
        if removed is not None:
            active[removed] = False
        tiles = {
            POSITIONS[(seed + i) % 4]: m
            for i, m in enumerate(MATERIALS)
            if active["near." + m]
        }
        self._install(self.env, seed, tiles)
        self.env._player.inventory.update({k: int(active["has." + k]) for k in ITEMS})
        before = self.env._player.inventory.copy()
        target = action.removeprefix("make_")
        if before[target] != 0:
            raise ValueError("target already held")
        frame = self.env._obs()
        observed = self._visible(frame)
        if any(m != tiles.get(p, "grass") for p, m in observed.items()):
            raise ValueError("unvalidated material decoding")
        public = {"has." + k: bool(before[k]) for k in ITEMS}
        public.update({"near." + m: m in observed.values() for m in MATERIALS})
        if active != public:
            raise ValueError("unverified initial condition")
        _, after = self._step(self.env, action)
        self.calls += 1
        if tuple(self.env._player.pos) != (12, 12):
            raise ValueError("position changed")
        return KnowledgeEvidence(
            before_state=public,
            after_state={action: bool(after[target] > before[target])},
            public_observation={
                "executed": True,
                "inventory_before": before,
                "inventory_after": after,
            },
            environment_scope={"scope": SCOPE},
            intervention_metadata=dict(
                target=action, window=1, base_id=f"{seed}/{action}", removed=removed
            ),
            evidence_validity="valid",
        )

    def access(self, control):
        return {
            k: Access(1.0, 2.0, 2)
            for k, v in control.before_state.items()
            if v and k in SCHEMA
        }

    def pair(self, control, key):
        meta = control.intervention_metadata
        seed = int(meta["base_id"].split("/")[0])
        args = (meta["target"], seed, control.before_state)
        a, b = self.run(*args), self.run(*args, removed=key)
        if asdict(a) != asdict(control):
            raise ValueError("control did not reproduce")
        return a, b
