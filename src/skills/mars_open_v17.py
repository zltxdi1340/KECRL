"""Finite action-program search with qualification on later distinct sites."""

from dataclasses import dataclass, field
from hashlib import sha256
import random

from src.skills.contracts import ImplementationContract, TransitionRequest
from src.skills.models import (
    SPT,
    SPI,
    InMemoryQualifiedSkillLibrary,
    QualificationConfig,
)

PROGRAMS = {
    "contact": (
        ("do", "advance"),
        ("place_stone", "advance"),
        ("place_table", "advance"),
    ),
    "propulsion": tuple(
        (a, b) for a in ("paddle_a", "paddle_b") for b in ("paddle_a", "paddle_b")
    ),
}
GATE = QualificationConfig(min_samples=2)


def policy_ref(program):
    return sha256(" ".join(program).encode()).hexdigest()


@dataclass
class Trial:
    spi: SPI
    order: list
    sites: set = field(default_factory=set)
    checks: set = field(default_factory=set)
    frozen: tuple = ()
    module: object = None


class Skills:
    def __init__(self, seed, extended):
        self.libraries = {}
        self.orders = {}
        self.trials = {}
        self.scope = {"name": "mars-default-v17", "strokes": extended}
        for family, programs in PROGRAMS.items():
            if family == "propulsion" and not extended:
                continue
            spt = SPT(f"local-{family}", family, "17", {"programs": programs})
            self.libraries[family] = InMemoryQualifiedSkillLibrary(spt, GATE)
            order = list(programs)
            random.Random(f"{seed}/{family}").shuffle(order)
            self.orders[family] = order

    def instantiate(self, tile, family):
        key = (tile, family)
        if key not in self.trials:
            lib = self.libraries[family]
            spt = lib.spt
            start = ({"name": "adjacent", "material": tile},)
            target = {"name": "reach_initial_cell_alive", "material": tile}
            request = TransitionRequest(start, target, {}, self.scope, {})
            contract = ImplementationContract(
                start, (), (target,), {}, {}, {}, self.scope
            )
            spi = SPI(
                f"{spt.spt_id}/{tile}",
                family,
                spt.spt_id,
                spt.version,
                {"material": tile},
                request,
                contract,
                spt.static_schema,
                {"attempts": 0},
                {"on_failure": "discard"},
            )
            lib.spis[spi.spi_id] = spi
            self.trials[key] = Trial(spi, self.orders[family].copy())
        return self.trials[key]

    def record(self, decision, success):
        kind, tile, family = (decision[k] for k in ("kind", "tile", "family"))
        state = self.trials[tile, family]
        lib = self.libraries[family]
        site = tuple(decision["dst"])
        program = tuple(decision["program"])
        if kind == "practice":
            assert not state.frozen and state.order[0] == program
            state.order.pop(0)
            state.sites.add(site)
            if success:
                state.frozen = program
        elif kind == "check":
            assert state.frozen == program and state.module is None
            assert site not in state.sites | state.checks
            state.checks.add(site)
            if not success:
                state.frozen = ()
                state.sites.update(state.checks)
                state.checks.clear()
            elif len(state.checks) == GATE.min_samples:
                state.module = lib.qualify(state.spi, policy_ref(program), 2, 2, 2)
                assert state.module is not None
                return state.module.module_id
        else:
            assert kind == "reuse" and state.module.policy_ref == policy_ref(program)
            assert (
                lib.request_implementation(state.spi.transition_request).module_id
                == state.module.module_id
            )
        return None
