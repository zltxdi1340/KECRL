"""Public, grounded skill contracts shared by training, qualification and reuse."""

from dataclasses import dataclass
from hashlib import sha256
import re

from experiments.alfworld_kecrl_planner_v1 import OPENABLE, category, named_locations, operator
from src.environments.alfworld_kecrl_adapter_v1 import Atom, ENTITY, Truth
from src.environments.alfworld_kecrl_adapter_v37 import CleanPublicDetector


APPLIANCES = {"microwave": "heat", "fridge": "cool", "sink": "clean", "sinkbasin": "clean"}
OUTPUT = {"go": "At", "open": "Open", "take": "Holding", "move": "In", "use": "Toggled",
          "heat": "Heated", "cool": "Cooled", "clean": "Cleaned"}
FAMILY = {"go": "NavigateTo", "open": "ManipulateContainer", "use": "ManipulateContainer",
          "take": "TransferObject", "move": "TransferObject", **dict.fromkeys(APPLIANCES.values(), "TransformObject")}


class InstanceDetector(CleanPublicDetector):
    def reset(self, episode):
        super().reset(episode)
        self.instances = {}

    def _update(self, sentence, previous):
        super()._update(sentence, previous)
        if match := re.fullmatch(rf"on the ({ENTITY}), you see .+", sentence):
            self.instances[match[1]] = "fixed_surface"
        elif match := re.fullmatch(rf"(?:the ({ENTITY}) is (?:open|closed)|you (?:open|close) the ({ENTITY}))", sentence):
            self.instances[match[1] or match[2]] = "openable_container"

    def scope(self, name):
        return "appliance" if category(name) in APPLIANCES and name in self.instances else self.instances.get(name)


def atom(name, *args):
    return Atom(name, args)


@dataclass(frozen=True)
class SkillKey:
    operation: str
    output: str
    scope: str
    parameter_types: tuple[str, ...]
    start: tuple[tuple[str, ...], ...]
    hold: tuple[tuple[str, ...], ...]

    @property
    def family(self):
        return FAMILY[self.operation]

    @property
    def label(self):
        start = "+".join(f"{name}({','.join(args)})" for name, *args in self.start)
        hold = "+".join(f"{name}({','.join(args)})" for name, *args in self.hold)
        return f"{self.operation}/{self.output}/{self.scope}/{','.join(self.parameter_types)}:{start}|{hold}"


@dataclass(frozen=True)
class Request:
    key: SkillKey
    receptacle: str
    obj: str = ""
    lamp: str = ""
    extra_start: tuple[Atom, ...] = ()
    extra_hold: tuple[Atom, ...] = ()

    def ground(self, patterns):
        roles = {"r": self.receptacle, "o": self.obj, "l": self.lamp}
        return tuple(atom(name, *(roles[arg] for arg in args)) for name, *args in patterns)

    @property
    def start(self):
        return requirements(*self.ground(self.key.start), *self.extra_start)

    @property
    def hold(self):
        return requirements(*self.ground(self.key.hold), *self.extra_hold)

    @property
    def target(self):
        args = {"go": (self.receptacle,), "open": (self.receptacle,), "use": (self.lamp,),
                "move": (self.obj, self.receptacle)}.get(self.key.operation, (self.obj,))
        return atom(self.key.output, *args)

    @property
    def command(self):
        op, obj, loc = self.key.operation, self.obj, self.receptacle
        if op == "go":
            return f"go to {loc}"
        if op == "open":
            return f"open {loc}"
        if op == "use":
            return f"use {self.lamp}"
        prep = {"take": "from", "move": "to"}.get(op, "with")
        return f"{op} {obj} {prep} {loc}"

    def option(self):
        scope = (dict(appliance_class=category(self.receptacle)) if self.key.operation in APPLIANCES.values()
                 else dict(receptacle_class=category(self.receptacle)))
        return operator(self.key.family, self.command, self.target, tuple(a for a, _ in self.start),
                        tuple(a for a, _ in self.hold), scope)


def requirements(*atoms):
    return tuple((value, Truth.TRUE) for value in dict.fromkeys(atoms))


def request(op, receptacle, *, obj="", lamp="", detector=None, known=frozenset()):
    """Match public instance type before ever offering an open or transfer action."""
    near, holding, opened = ("At", "r"), ("Holding", "o"), ("Open", "r")
    scope = detector.scope(receptacle) if detector else None
    is_lidded = detector is not None and detector.instances.get(receptacle) == "openable_container"
    start, hold, types = (), (), ("receptacle",)
    extra_start, extra_hold = (), ()
    kind = category(receptacle)
    if op == "go":
        scope = "navigable"
    elif op == "open":
        if not is_lidded:
            return None
        start = hold = (near,)
    elif op in ("take", "move"):
        if scope not in {"fixed_surface", "openable_container", "appliance"} or not obj:
            return None
        hold = (near, opened) if is_lidded else (near,)
        start = (*hold, ("In", "o", "r") if op == "take" else holding)
        types = ("object", "receptacle")
        if op == "move" and kind in {"countertop", "sidetable"} and kind not in known:
            extra_hold = (atom("Open", receptacle),)
    elif op == "use":
        if not obj or "lamp" not in category(lamp):
            return None
        scope, types = "appliance", ("object", "receptacle", "lamp")
        hold = (near, holding)
        start = (*hold, ("In", "l", "r"))
    elif APPLIANCES.get(kind) == op and scope == "appliance" and obj:
        start = hold = (near, holding)
        types = ("object", kind)
        if op in ("heat", "cool") and kind not in known:
            extra_start = (atom("Open", receptacle),)
    else:
        return None
    return Request(SkillKey(op, OUTPUT[op], scope, types, start, hold), receptacle, obj, lamp, extra_start, extra_hold)


def choices(obs, req):
    """Ground to public roles while retaining several genuinely competing actions."""
    r, o, lamp = req.receptacle, req.obj, req.lamp
    candidates = {"look", "inventory", f"go to {r}", f"open {r}", f"close {r}", f"examine {r}"}
    if o:
        candidates.update((f"take {o} from {r}", f"move {o} to {r}", f"examine {o}"))
        if category(r) in APPLIANCES:
            candidates.add(f"{APPLIANCES[category(r)]} {o} with {r}")
    if lamp:
        candidates.update((f"use {lamp}", f"examine {lamp}"))
    return tuple(sorted(candidates))


@dataclass(frozen=True)
class QualifiedModule:
    key: SkillKey
    weights: bytes
    digest: str
    floors: tuple[int, ...]


def qualify(key, frozen, receipts):
    floors = tuple(row[0] for row in receipts)
    if (len(floors) != 3 or len(set(floors)) != 3 or any(row[1] != key for row in receipts)
            or not isinstance(frozen, bytes) or not frozen):
        raise ValueError("qualification needs one immutable policy and three independent matching floors")
    outcomes = [row[2] for row in receipts]
    if any(value not in {"success", "failure"} for value in outcomes) or outcomes.count("success") < 2:
        return None
    return QualifiedModule(key, frozen, sha256(frozen).hexdigest(), floors)


def dispatch(adapter, detector, obs, req, module, actor, *, require_native=False, policy_obs=None):
    """The actor is the sole proposer of a native execution command."""
    if module is None or module.key != req.key:
        return obs, "unavailable", None
    if not obs.permits((*req.start, *req.hold)):
        return obs, "pre_guard", None
    actions = choices(obs, req)
    selected = actor(obs if policy_obs is None else policy_obs, req, actions)
    if selected not in actions or selected != req.command:
        return obs, "binding_rejected", None
    result = adapter.step(selected)
    after = detector.observe(result.observation.text, selected)
    adapter._ledger.events[-1]["v4_execution"] = dict(
        contract=req.key.label, action=selected, pre_verified=True,
        start=[[a.name, list(a.args), value.value] for a, value in req.start],
        hold=[[a.name, list(a.args), value.value] for a, value in req.hold],
        expected_hold=[value.value for _, value in req.hold], actual_hold=[after.detect(a).value for a, _ in req.hold],
        target=after.detect(req.target).value, reward=result.reward, terminated=result.terminated)
    if not after.permits(req.hold):
        return after, "hold_unverified", result
    achieved = after.detect(req.target) is Truth.TRUE
    if achieved and (not require_native or result.terminated and result.reward == 1):
        return after, "success", result
    return after, "failure", result


def route(goal, obs, detector, known):
    """Public ready edges and safe exploration. Matching happens before priority."""
    held = [a.args[0] for a, value in obs.facts if a.name == "Holding" and value is Truth.TRUE]
    objects = {a.args[0] for a, value in obs.facts if a.name == "In" and value is Truth.TRUE
               and category(a.args[0]) == goal.object_class}
    objects.update(o for o in held if category(o) == goal.object_class)
    carrying = objects.intersection(held)
    if carrying:
        objects = carrying
    locs = named_locations(obs)
    candidates = []

    def approach(r, edge, *, needs_open=False):
        near = obs.detect(atom("At", r)) is Truth.TRUE
        if not near:
            options = (request("go", r),)
        elif needs_open and detector.instances.get(r) == "openable_container" and obs.detect(atom("Open", r)) is Truth.FALSE:
            options = (request("open", r, detector=detector),)
        else:
            options = (edge,)
        candidates.extend(o for o in options if o is not None)

    for obj in sorted(objects):
        if obj not in held:
            for a, value in obs.facts:
                if a.name == "In" and a.args[0] == obj and value is Truth.TRUE:
                    r = a.args[1]
                    if category(r) == goal.destination_class and (not goal.transform or obs.detect(atom(goal.transform, obj)) is Truth.TRUE) and not goal.light:
                        continue
                    approach(r, request("take", r, obj=obj, detector=detector), needs_open=True)
        elif goal.light:
            for a, value in obs.facts:
                if a.name == "In" and category(a.args[0]) == goal.destination_class and value is Truth.TRUE:
                    approach(a.args[1], request("use", a.args[1], obj=obj, lamp=a.args[0], detector=detector))
        elif goal.transform and obs.detect(atom(goal.transform, obj)) is not Truth.TRUE:
            for r in locs:
                op = APPLIANCES.get(category(r))
                if op and OUTPUT[op] == goal.transform:
                    approach(r, request(op, r, obj=obj, detector=detector, known=known), needs_open=category(r) not in known and op != "clean")
        else:
            for r in locs:
                if category(r) == goal.destination_class:
                    approach(r, request("move", r, obj=obj, detector=detector, known=known), needs_open=True)
    exploration = []
    for r in locs:
        if obs.detect(atom("At", r)) is Truth.TRUE:
            opening = request("open", r, detector=detector)
            if opening and obs.detect(atom("Open", r)) is Truth.FALSE:
                exploration.append(opening)
        else:
            exploration.append(request("go", r))

    def priority(req):
        r = req.receptacle
        closed = detector.instances.get(r) == "openable_container"
        unobserved_cabinet = r not in detector.instances and category(r) in OPENABLE
        # Prefer surveying exposed contents. A name is a search hint only;
        # permission to open still requires public instance evidence.
        return req.key.operation == "go" and (closed or unobserved_cabinet), r

    return tuple(dict.fromkeys(candidates)), tuple(sorted(exploration, key=priority))
