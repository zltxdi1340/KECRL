"""Bind local deficit requests to finite policies and the existing two-site gate."""

import random
from src.skills.mars_open_v17 import Skills, Trial, GATE
from src.skills.models import SPT, SPI, InMemoryQualifiedSkillLibrary
from src.skills.contracts import TransitionRequest, ImplementationContract

# Binding, required observation, observable change, candidate programs.
TASKS = {
    "drink": ("water", "drink", ("do", "noop", "place_plant")),
    "harvest": ("ripe-plant", "food", ("do", "noop", "place_plant")),
    "sow": ("grass", "plant", ("place_plant", "do", "noop")),
    "rest": ("self", "energy", ("sleep", "noop")),
}
FAMILY = "local_supply"


class Supply(Skills):
    def __init__(self, seed):
        self.seed = seed
        self.scope = {"name": "mars-default-v19", "strokes": True}
        self.trials = {}
        template = SPT("supply", FAMILY, "19", {"bindings": TASKS})
        self.libraries = {FAMILY: InMemoryQualifiedSkillLibrary(template, GATE)}

    def state(self, name):
        key = name, FAMILY
        if key not in self.trials:
            lib = self.libraries[FAMILY]
            target, resource, options = TASKS[name]
            start = (
                {"name": "local_target", "target": target},
                (
                    {"name": "inventory_at_least", "item": "sapling", "threshold": 1}
                    if name == "sow"
                    else {"name": "room", "item": resource}
                ),
            )
            out = {
                "name": "plant_at_target" if name == "sow" else "increase_alive",
                "resource": resource,
            }
            uses = {"sapling": 1} if name == "sow" else {}
            req = TransitionRequest(start, out, uses, self.scope, {})
            contract = ImplementationContract(
                start, (), (out,), uses, {}, {}, self.scope
            )
            spi = SPI(
                "supply/" + name,
                FAMILY,
                lib.spt.spt_id,
                lib.spt.version,
                {"task": name},
                req,
                contract,
                {"options": options},
                {"seed": self.seed},
                {"on_failure": "discard"},
            )
            order = [(p,) for p in options]
            random.Random(f"{self.seed}/{name}").shuffle(order)
            self.trials[key] = Trial(spi, order)
            lib.spis[spi.spi_id] = spi
        return self.trials[key]

    def offer(self, name, dst):
        s = self.state(name)
        if s.module:
            phase = "reuse"
        elif s.frozen:
            if dst in s.sites | s.checks:
                return None
            phase = "check"
        elif s.order:
            phase = "practice"
        else:
            return None
        program = s.frozen or s.order[0]
        return dict(
            kind=phase,
            family=FAMILY,
            tile=name,
            dst=list(dst),
            program=list(program),
            actions=list(program),
        )


def outcome(name, before, after):
    if after["dead"] or after["sleeping"]:
        return False
    if name == "sow":
        return (
            after["objects"].get(before["facing"]) == "plant"
            and after["inventory"]["sapling"] == before["inventory"]["sapling"] - 1
        )
    field = TASKS[name][1]
    return after["inventory"][field] > before["inventory"][field]
