"""Three Mars templates. Infer local one-action policies from public transitions."""

from collections import defaultdict
from dataclasses import asdict, dataclass
import json
from src.capabilities import Capability
from src.skills.contracts import ImplementationContract, TransitionRequest
from src.skills.models import SPT, SPI, InMemoryQualifiedSkillLibrary
from src.skills.mars_open_v17 import GATE, Skills, policy_ref

RESOURCES = ("wood", "stone", "coal", "iron", "diamond")
TOOLS = tuple(
    f"{tier}_{kind}"
    for tier in ("wood", "stone", "iron")
    for kind in ("pickaxe", "sword")
)
STATIONS = ("table", "furnace")
STRUCTURES = (*STATIONS, "stone")
BINDINGS = {"acquire": RESOURCES, "manufacture": TOOLS, "place": STRUCTURES}
SCOPE = {"name": "mars-default-tech", "version": "31", "view": "four-neighbours"}


def change(a, b):
    return {
        k: b["inventory"][k] - a["inventory"][k]
        for k in (*RESOURCES, *TOOLS)
        if b["inventory"][k] != a["inventory"][k]
    }


def target(family, item):
    if family not in BINDINGS or item not in BINDINGS[family]:
        raise ValueError("unknown binding")
    return Capability("nearby" if family == "place" else "inventory_at_least", item)


def achieved(family, item, a, b):
    target(family, item)
    if (
        a["dead"]
        or a["sleeping"]
        or b["dead"]
        or a["pos"] != b["pos"]
        or a["facing"] != b["facing"]
    ):
        return False
    if family == "place":
        dr = a["facing"]
        return a["near"][dr] != item and b["near"][dr] == item
    return change(a, b).get(item, 0) == 1


@dataclass(frozen=True)
class Rule:
    family: str
    item: str
    action: str
    faces: tuple
    requires: tuple
    consumes: tuple
    stations: tuple = ()

    @property
    def key(self):
        return self.family + "/" + self.item

    @property
    def ref(self):
        return policy_ref((json.dumps(asdict(self), sort_keys=True),))

    def inputs(self):
        predicates = [
            Capability("inventory_at_least", k, n).spec() for k, n in self.requires
        ]
        predicates.extend(Capability("nearby", k).spec() for k in self.stations)
        if self.faces:
            predicates.append(dict(name="facing_one_of", materials=self.faces))
        return tuple(predicates)

    def applicable(self, o):
        if o["dead"] or o["sleeping"]:
            return False
        if self.faces and o["near"][o["facing"]] not in self.faces:
            return False
        if self.family != "place" and o["inventory"][self.item] >= 9:
            return False
        return all(o["inventory"][k] >= n for k, n in self.requires) and set(
            self.stations
        ) <= set(o["near"].values())

    def passes(self, a, b):
        if not self.applicable(a) or not achieved(self.family, self.item, a, b):
            return False
        delta = {k: -n for k, n in self.consumes}
        if self.family != "place":
            delta[self.item] = 1
        return change(a, b) == delta


def fit(rows):
    """Minimal successful contexts. No configuration tables or evaluation data."""
    observations = defaultdict(list)
    for a, action, b in rows:
        if a["dead"] or b["dead"] or a["sleeping"]:
            continue
        if action == "do":
            family = "acquire"
        elif action.startswith("place_"):
            family = "place"
        elif action.startswith("make_"):
            family = "manufacture"
        else:
            continue
        for item in BINDINGS[family]:
            if not achieved(family, item, a, b):
                continue
            pay = tuple(sorted((k, -n) for k, n in change(a, b).items() if n < 0))
            face = a["near"][a["facing"]]
            tools = tuple(sorted(k for k in TOOLS if a["inventory"][k]))
            stations = tuple(sorted(set(a["near"].values()) & set(STATIONS)))
            observations[family, item].append((action, pay, face, tools, stations))
    result = {}
    for (family, item), seen in sorted(observations.items()):
        actions = {(row[0], row[1]) for row in seen}
        if len(actions) != 1:
            raise ValueError("ambiguous successful transition")
        action, pay = actions.pop()
        tools, stations = min(
            ((r[3], r[4]) for r in seen), key=lambda x: (len(x[0]) + len(x[1]), x)
        )
        if any(
            not set(tools) <= set(r[3]) or not set(stations) <= set(r[4]) for r in seen
        ):
            raise ValueError("multiple incomparable contexts")
        faces = (
            ()
            if family == "manufacture"
            else tuple(sorted({r[2] for r in seen if r[3:] == (tools, stations)}))
        )
        rule = Rule(
            family,
            item,
            action,
            faces,
            tuple(sorted((*pay, *[(k, 1) for k in tools]))),
            pay,
            stations,
        )
        result[rule.key] = rule
    return result


class TechSkills:
    """Keep the two movement libraries separate from the new transition goals."""

    def __init__(self, seed):
        self.movement = Skills(seed, True)
        self.native = {}
        for family, items in BINDINGS.items():
            spt = SPT(
                "mars-" + family,
                family,
                "31",
                dict(
                    bindings=items,
                    program="local_guard_then_native_action",
                    feedback="measured_delta",
                ),
            )
            self.native[family] = InMemoryQualifiedSkillLibrary(spt, GATE)
        self.rules = {}
        self.checks = defaultdict(list)
        self.used = set()
        self.sealed = False

    @property
    def libraries(self):
        return {**self.movement.libraries, **self.native}

    def freeze(self, rows, practice_maps):
        if self.sealed or not practice_maps:
            raise ValueError("already frozen or missing provenance")
        self.rules = fit(rows)
        self.used.update(practice_maps)
        for key, rule in self.rules.items():
            lib = self.native[rule.family]
            t = lib.spt
            goal = target(rule.family, rule.item).spec()
            contract = ImplementationContract(
                rule.inputs(),
                (),
                (goal,),
                dict(rule.consumes),
                {},
                dict(output="front_changed" if rule.family == "place" else "gain_one"),
                SCOPE,
            )
            req = TransitionRequest(
                rule.inputs(), goal, {}, SCOPE, contract.implementation_constraints
            )
            spi = SPI(
                "mars31/" + key,
                rule.family,
                t.spt_id,
                t.version,
                dict(item=rule.item),
                req,
                contract,
                dict(**t.static_schema, policy=asdict(rule)),
                {},
                dict(frozen=True),
            )
            lib.spis[spi.spi_id] = spi
        self.sealed = True

    def check(self, key, identity, a, action, b, ref):
        r = self.rules[key]
        if not identity or identity in self.used or ref != r.ref:
            raise ValueError("invalid qualification identity or policy")
        log = self.checks[key]
        if len(log) >= GATE.min_samples:
            raise ValueError("qualification closed")
        if action != r.action:
            raise ValueError("unexpected action")
        self.used.add(identity)
        log.append((identity, r.passes(a, b)))
        if len(log) == GATE.min_samples and all(ok for _, ok in log):
            lib = self.native[r.family]
            return lib.qualify(
                lib.spis["mars31/" + key], r.ref, len(log), len(log), len(log)
            )
        return None

    def resolve(self, key, o):
        rule = self.rules[key]
        if not rule.applicable(o):
            return None
        lib = self.native[rule.family]
        spi = lib.spis["mars31/" + key]
        response = lib.request_implementation(spi.transition_request)
        if response.status == "unavailable":
            return None
        module = lib.modules[response.module_id]
        if module.spi_id != spi.spi_id or module.policy_ref != rule.ref:
            raise ValueError("unbound module")
        return module

    def offers(self, o):
        return {
            k: r.action for k, r in self.rules.items() if self.resolve(k, o) is not None
        }
