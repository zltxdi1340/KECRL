"""Public, grounded backward chaining and a separate acquisition scheduler."""

from dataclasses import dataclass, replace
import re

from src.environments.alfworld_kecrl_adapter_v1 import ENTITY, Atom, Truth
from src.knowledge.contracts import Mechanism


OPENABLE = frozenset({"cabinet", "drawer", "fridge", "microwave", "safe"})
TRANSFORM = {"Heated": ("heat", {"microwave"}), "Cooled": ("cool", {"fridge"}),
             "Cleaned": ("clean", {"sink", "sinkbasin"})}


def category(entity):
    return entity.rsplit(" ", 1)[0]


def named_locations(obs):
    return sorted({atom.args[0] for atom, _ in obs.facts if atom.name == "At"})


def names_in_text(text):
    return sorted(set(re.findall(rf"\b{ENTITY}\b", text.lower())))


@dataclass(frozen=True)
class Operator:
    family: str
    command: str
    knowledge: Mechanism

    @property
    def start(self):
        return self._guards(self.knowledge.p_start)

    @property
    def hold(self):
        return self._guards(self.knowledge.p_hold)

    @staticmethod
    def _guards(clauses):
        return tuple((Atom(clause["name"], tuple(clause["args"])), Truth(clause["value"])) for clause in clauses)

    @property
    def target(self):
        return self._guards((self.knowledge.target,))[0][0]


def clause(atom, value=Truth.TRUE):
    return dict(name=atom.name, args=list(atom.args), value=value.value)


def relation(name, *args):
    return Atom(name, args)


@dataclass(frozen=True)
class TaskGoal:
    object_class: str
    destination_class: str
    transform: str | None = None
    count: int = 1
    light: bool = False

    @classmethod
    def parse(cls, text):
        match = re.search(r"your task is to:\s*([^.!\n]+)", text.lower())
        if not match:
            raise ValueError("public ALFWorld instruction missing")
        instruction = match[1].strip()
        poses = {"hot": "Heated", "cool": "Cooled", "clean": "Cleaned", "heat": "Heated", "cold": "Cooled"}
        if match := re.fullmatch(r"put (a|an|some|two) (?:(hot|cool|cold|clean) )?([a-z]+) (?:in|on) (?:the )?([a-z]+)", instruction):
            return cls(match[3], match[4], poses.get(match[2]), 2 if match[1] == "two" else 1)
        if match := re.fullmatch(r"(clean|heat|cool) some ([a-z]+) and put it (?:in|on) (?:the )?([a-z]+)", instruction):
            return cls(match[2], match[3], poses[match[1]])
        if match := re.fullmatch(r"find two ([a-z]+) and put them (?:in|on) (?:the )?([a-z]+)", instruction):
            return cls(match[1], match[2], count=2)
        if match := re.fullmatch(r"(?:look at|examine) (?:the )?([a-z]+) (?:under|with) the ([a-z]+)", instruction):
            return cls(match[1], match[2], light=True)
        raise ValueError("unknown public task template")

    def subgoals(self, obs):
        entities = sorted({entity for atom, _ in obs.facts for entity in atom.args})
        objects = [entity for entity in entities if category(entity) == self.object_class]
        destinations = [entity for entity in entities if category(entity) == self.destination_class]
        for destination in destinations:
            if self.light:
                for obj in objects:
                    yield relation("Holding", obj), relation("Toggled", destination)
                continue
            placed = [obj for obj in objects if obs.detect(relation("In", obj, destination)) is Truth.TRUE]
            if self.transform:
                placed = [obj for obj in placed if obs.detect(relation(self.transform, obj)) is Truth.TRUE]
            if len(placed) >= self.count:
                yield ()
                continue
            for obj in objects:
                if obj in placed:
                    continue
                processing = (relation(self.transform, obj),) if self.transform else ()
                yield (*processing, relation("In", obj, destination))


def operator(family, command, target, start=(), hold=(), scope=None):
    return Operator(family, command, Mechanism(command, tuple(clause(atom) for atom in start),
                                                tuple(clause(atom) for atom in hold), clause(target), scope or {},
                                                cognitive_status="candidate"))


class BackwardPlanner:
    def __init__(self, banks=None, *, binary=False, alternative_open_rule=None):
        self.banks = dict(banks or {})
        self.binary = binary
        self.alternative_open_rule = alternative_open_rule
        self.surfaces = frozenset({"countertop", "sidetable"})
        self.unresolved = set()

    def operators(self, goal, obs):
        subject = goal.args[0]
        if goal.name == "At":
            if subject in named_locations(obs):
                yield operator("NavigateTo", f"go to {subject}", goal, scope={"receptacle_class": category(subject)})
        elif goal.name == "Open":
            if category(subject) in OPENABLE:
                nearby = relation("At", subject)
                yield operator("ManipulateContainer", f"open {subject}", goal, (nearby,), (nearby,),
                               {"receptacle_class": category(subject)})
        elif goal.name == "Holding":
            for atom, value in obs.facts:
                if atom.name != "In" or atom.args[0] != subject or value is not Truth.TRUE:
                    continue
                container = atom.args[1]
                start = (relation("At", container), atom)
                hold = start[:1]
                if category(container) in OPENABLE:
                    hold += (relation("Open", container),)
                    start += hold[1:]
                yield operator("TransferObject", f"take {subject} from {container}", goal, start, hold,
                               {"receptacle_class": category(container)})
        elif goal.name == "In":
            destination = goal.args[1]
            kind = category(destination)
            nearby, held, opened = relation("At", destination), relation("Holding", subject), relation("Open", destination)
            hold = (nearby, opened) if kind in (OPENABLE | self.surfaces) else (nearby,)
            start = (held, nearby)
            if kind in OPENABLE:
                start += (opened,)
            elif kind in self.surfaces:
                self.unresolved.add(("surface_open_transplant", kind))
            yield operator("TransferObject", f"move {subject} to {destination}", goal, start, hold, {"receptacle_class": kind})
        elif goal.name in TRANSFORM:
            verb, allowed = TRANSFORM[goal.name]
            for appliance in named_locations(obs):
                kind = category(appliance)
                if kind not in allowed:
                    continue
                hold = (relation("Holding", subject), relation("At", appliance))
                start = hold
                if kind in {"fridge", "microwave"}:
                    bank = self.banks.get(kind)
                    verified = bank is not None and "open_guard_removed" in bank.evolution.confirmed_mechanism_ids()
                    alternative = self.alternative_open_rule is not None and self.alternative_open_rule(kind)
                    if not (verified or alternative):
                        start += (relation("Open", appliance),)
                        self.unresolved.add(("open_necessary", kind))
                else:
                    self.unresolved.add(("unseeded", kind))
                yield operator("TransformObject", f"{verb} {subject} with {appliance}", goal, start, hold,
                               {"appliance_class": kind})
        elif goal.name == "Toggled":
            for atom, value in obs.facts:
                if atom.name == "In" and atom.args[0] == subject and value is Truth.TRUE:
                    nearby = relation("At", atom.args[1])
                    yield operator("ManipulateContainer", f"use {subject}", goal, (nearby, atom), (nearby,),
                                   {"appliance_class": category(subject)})

    def chain(self, goal, obs, *, scope=None):
        def predict(option, view):
            facts = dict(view.facts)
            target = option.target
            if target.name in {"At", "Holding"}:
                for known in facts:
                    if known.name == target.name:
                        facts[known] = Truth.FALSE
            if target.name == "In" and option.command.startswith("move "):
                facts[relation("Holding", target.args[0])] = Truth.FALSE
            facts[target] = Truth.TRUE
            return replace(view, facts=tuple(sorted(facts.items())))

        def solve(atom, view, ancestors, required_scope=None):
            if view.detect(atom) is Truth.TRUE:
                return (), view
            if atom in ancestors or len(ancestors) >= 8:
                return None
            for option in self.operators(atom, view):
                if required_scope and option.knowledge.applicability_scope != required_scope:
                    continue
                branch = ()
                predicted = view
                guards = tuple(dict.fromkeys((*option.start, *option.hold)))
                for dependency, expected in guards:
                    if expected is not Truth.TRUE:
                        if predicted.permits(((dependency, expected),), binary=self.binary):
                            continue
                        break
                    subplan = solve(dependency, predicted, ancestors | {atom})
                    if subplan is None:
                        break
                    actions, predicted = subplan
                    branch += actions
                else:
                    if predicted.permits(guards, binary=self.binary):
                        return (*branch, option), predict(option, predicted)
            return None

        result = solve(goal, obs, set(), scope)
        return () if result is None else tuple(option.command for option in result[0])

    def select(self, goal, obs, *, scope=None):
        for command in self.chain(goal, obs, scope=scope):
            todo = [goal]
            seen = set()
            while todo:
                current = todo.pop()
                if current in seen:
                    continue
                seen.add(current)
                for option in self.operators(current, obs):
                    if option.command == command and obs.permits((*option.start, *option.hold), binary=self.binary):
                        return option
                    todo.extend(atom for atom, expected in (*option.start, *option.hold) if expected is Truth.TRUE)
        return None

    def execute(self, option, obs, step, controller):
        if not obs.permits((*option.start, *option.hold), binary=self.binary):
            return None, "blocked"
        result = step(controller(obs))
        if not result.observation.permits(option.hold, binary=self.binary):
            return result, "hold_not_verified"
        return result, "achieved" if result.observation.detect(option.target) is Truth.TRUE else "not_verified"


class AcquisitionScheduler:
    def __init__(self, planner, split, open_episode, ledger, plans):
        self.planner, self.split, self.open, self.ledger = planner, split, open_episode, ledger
        self.plans = tuple(plans)
        self.used = set()
        self.pre_refinement = {}

    def resolve(self):
        results = []
        for plan in self.plans:
            kind = category(plan.appliance)
            bank = self.planner.banks.get(kind)
            if (bank is None or ("open_necessary", kind) not in self.planner.unresolved or plan.game in self.used
                    or self.ledger.remaining("probe") < plan.maximum_cost or not bank.evolution.can_admit_probe(plan.maximum_cost)):
                continue
            self.used.add(plan.game)
            scene = self.split.validate(plan.game, "knowledge_acquisition")
            refined = "open_guard_removed" in bank.evolution.mechanisms
            result = bank.run_pair(self.open, self.ledger, plan, split=self.split, fp_rate=0)
            results.append(result)
            if not refined:
                if result.counterexample:
                    self.pre_refinement.setdefault(kind, set()).add(scene)
                if bank.evolution.propositions["open_necessary"].status == "rejected":
                    bank.refine_rejected()
            elif scene not in self.pre_refinement.get(kind, ()):
                bank.record_fresh_witness(scene, result)
        return results
