"""Separate contextual navigation and object-placement policies, no recipe lookup."""

from random import Random
from src.environments.mars_workshop_v14 import PLACE, SCOPE, MATERIALS
from src.skills.intervention_spi import family
from src.skills.mars_position_v11 import Position


def templates(script=False):
    return (
        family(
            "visible_position" if script else "learn_position",
            SCOPE,
            "nearby",
            [False],
            MATERIALS,
            direct=True,
            program="visible_v10" if script else "rotation_bandit_v11",
            cap=1,
        ),
        family(
            "learn_consumption",
            SCOPE,
            "inventory_at_least",
            [False],
            ("wood", "stone", "iron"),
            direct=True,
            program="placement_bandit_v14",
            cap=1,
        ),
    )


class Placement:
    def __init__(self, seed):
        self.order = {"place": Random(seed).sample(PLACE, len(PLACE))}

    def choose(self, observed, target):
        if observed[0, 1] != "grass":
            raise ValueError("not in qualified placement scope")
        return "place", self.order["place"][0]

    def update(self, key, hit):
        if key != "place" or type(hit) is not bool:
            raise ValueError("need contract feedback")
        if not hit:
            actions = self.order[key]
            actions.append(actions.pop(0))


def policy(spi, seed):
    return {"rotation_bandit_v11": Position, "placement_bandit_v14": Placement}[
        spi.program_spec["program"]
    ](seed)
