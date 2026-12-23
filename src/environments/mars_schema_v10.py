"""Mars binding of the shared vocabulary. Only fixture reset may set tiles or stocks."""

from src.capabilities import Capability, condition
from src.environments.mars_interventions_v9 import CraftLab, ITEMS, MATERIALS
from src.knowledge.contracts import KnowledgeEvidence

SCOPE = "world_terr_npc_ach/move-then-craft-v10/1"
INPUTS = tuple(Capability("inventory_at_least", k) for k in ITEMS) + tuple(
    Capability("nearby", k) for k in MATERIALS
)
MOVES = {
    "move_left": (-1, 0),
    "move_right": (1, 0),
    "move_up": (0, -1),
    "move_down": (0, 1),
}


def goal(action):
    if not action.startswith("make_"):
        raise ValueError("not a production action")
    return Capability("inventory_at_least", action[5:])


def layout(seed):
    positions = [(-1, -1), (-1, 1), (1, 0)]
    tiles = {}
    for i, (x, y) in enumerate(positions):
        for _ in range(seed % 4):
            x, y = -y, x
        tiles[x, y] = MATERIALS[(i + seed // 4) % len(MATERIALS)]
    return tiles


def movement(observed, desired):
    """A scripted one-step policy using the visible local patch and a bound goal."""
    for action, (dx, dy) in MOVES.items():
        if observed[dx, dy] != "grass":
            continue
        nearby = {
            v for (x, y), v in observed.items() if max(abs(x - dx), abs(y - dy)) <= 1
        }
        if all(
            c.detect({}, nearby) is v for c, v in desired.items() if c.name == "nearby"
        ):
            return action
    return None


class MovementLab:
    def __init__(self, env, install, step, textures):
        self.env = env
        self.install = install
        self.step = step
        self.sensor = CraftLab(env, install, step, textures)
        self.actions = self.sensor.actions
        self.steps = 0

    def reset(self, seed):
        self.install(self.env, seed, layout(seed))
        self.env._player.inventory.update(dict.fromkeys(ITEMS, 1))
        self.seed = seed
        self.frame = self.env._obs()
        self.inventory = self.env._player.inventory.copy()
        self.log = []
        return self.read()

    def read(self):
        near = set(self.sensor._visible(self.frame).values())
        return {c: c.detect(self.inventory, near) for c in INPUTS}

    def act(self, action):
        self.frame, self.inventory = self.step(self.env, action)
        self.steps += 1
        self.log.append(dict(action=action, inventory=dict(self.inventory)))

    def position(self, contract):
        desired = dict(
            map(
                condition,
                (*contract.hold_capabilities, *contract.declared_output_capabilities),
            )
        )
        if len(desired) != len(INPUTS) or set(desired) != set(INPUTS):
            raise ValueError("incomplete one-step positioning contract")
        action = movement(self.sensor._visible(self.frame), desired)
        if action is None:
            return False
        self.act(action)
        return self.read() == desired

    def craft(self, action, removed=None):
        if action not in self.actions:
            raise ValueError("not available")
        target = goal(action)
        if target.detect(self.inventory, set()) is not False:
            raise ValueError("unverified target precondition")
        before = self.read()
        self.act(action)
        return KnowledgeEvidence(
            before_state={k.key: v for k, v in before.items()},
            after_state={target.key: target.detect(self.inventory, set())},
            public_observation={
                "executed": True,
                "action": action,
                "steps": len(self.log),
            },
            environment_scope={"scope": SCOPE},
            intervention_metadata=dict(
                target=target.key,
                window=1,
                base_id=f"{self.seed}/{action}",
                removed=removed.key if removed else None,
            ),
            evidence_validity="valid",
        )
