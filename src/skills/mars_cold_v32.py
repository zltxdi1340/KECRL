"""Life-persistent native skill development from observed Mars transitions only."""

from collections import Counter
from dataclasses import asdict
from src.skills.mars_tech_v31 import (
    RESOURCES,
    TOOLS,
    STRUCTURES,
    STATIONS,
    TechSkills,
    achieved,
    fit,
)
from src.knowledge.mars_tech_v31 import ConditionalEvidence

# Named actions are the public interface. No tool, input or yield mapping.
TARGETS = {
    **{"make_" + k: "manufacture/" + k for k in TOOLS},
    **{"place_" + k: "place/" + k for k in STRUCTURES},
}


def profile(o, action):
    front = o["near"][o["facing"]] if action.startswith("place_") else None
    return (
        action,
        front,
        tuple(sorted(set(o["near"].values()) & set(STATIONS))),
        tuple(o["inventory"][k] for k in (*RESOURCES, *TOOLS)),
    )


class Attempts:
    def __init__(self):
        self.n = Counter()
        self.actions = Counter()
        self.hits = Counter()

    def observe(self, state, hit):
        self.n[state] += 1
        self.actions[state[0]] += 1
        self.hits[state[0]] += int(hit)

    def terms(self, state):
        action = state[0]
        n = self.n[state]
        a = self.actions[action]
        h = self.hits[action]
        u = 2 / (2 + n)
        q = (1 + h) / (2 + a)
        return n, a, h, 0.32 * (0.6 * u + 0.4 * q) - 0.045


class ColdSkills:
    def __init__(self, seed, movement):
        self.seed = seed
        self.templates = TechSkills(seed)
        self.templates.movement = movement
        self.pending = {}
        self.qualified = {}
        self.history = Attempts()
        self.responses = ConditionalEvidence()
        self.events = []
        self.j = -1
        self.versions = Counter()

    def begin(self, life):
        if life != self.j + 1:
            raise ValueError("lives must be consecutive")
        self.j = life
        self.tried = Attempts()

    def menu(self, o):
        for act, k in TARGETS.items():
            if k in self.qualified or k in self.pending:
                continue
            family, item = k.split("/")
            if family == "manufacture" and o["inventory"][item]:
                continue
            if family == "place" and (
                item in o["near"].values()
                or o["near"][o["facing"]] in ("edge", "occupied")
            ):
                continue
            state = profile(o, act)
            if self.tried.n[state]:
                continue
            yield k, act, self.history.terms(state), self.tried.terms(state)

    def executable(self, o):
        for k, book in sorted({**self.qualified, **self.pending}.items()):
            r = book.rules[k]
            if not r.applicable(o):
                continue
            if r.family == "manufacture" and o["inventory"][r.item]:
                continue
            if r.family == "place" and r.item in o["near"].values():
                continue
            if k in self.pending:
                if str(self.j) not in book.used:
                    yield "tech_check", k, r
            elif book.resolve(k, o) is not None:
                yield "tech_use", k, r

    def _start(self, rule, a, act, b, t, origin):
        key = rule.key
        self.versions[key] += 1
        # An isolated qualification ledger for each candidate, sharing the same
        # three native SPT libraries. Zero is a real life ID, encoded as a string.
        book = TechSkills(self.seed)
        book.native = self.templates.native
        book.freeze([(a, act, b)], {str(self.j)})
        if book.rules != {key: rule}:
            raise ValueError("ambiguous observation")
        self.pending[key] = book
        self.events.append(
            dict(
                t=t,
                j=self.j,
                kind="freeze",
                key=key,
                origin=origin,
                version=self.versions[key],
                ref=rule.ref,
                rule=asdict(rule),
            )
        )

    def observe(self, t, d, a, act, b):
        direct = d["kind"] in ("tech_try", "tech_check", "tech_use")
        if direct and (act != d["actions"][0] or len(d["actions"]) != 1):
            raise ValueError("action mismatch")
        if act != "do" and act not in TARGETS:
            return
        self.responses.add(str(t), a, act, b)
        valid = self.responses.rows[-1].evidence_validity == "valid"
        if act in TARGETS and valid:
            k = TARGETS[act]
            success = achieved(*k.split("/"), a, b)
            state = profile(a, act)
            self.history.observe(state, success)
            self.tried.observe(state, success)
        if d["kind"] in ("tech_check", "tech_use"):
            check = d["kind"] == "tech_check"
            key = d["tech"]
            book = (self.pending if check else self.qualified)[key]
            r = book.rules[key]
            if act != r.action or d["ref"] != r.ref or not r.applicable(a):
                raise ValueError("unbound technology attempt")
            ok = r.passes(a, b)
            event = dict(
                t=t,
                j=self.j,
                key=key,
                ref=r.ref,
                kind="check" if check else "use",
                ok=ok,
                version=self.versions[key],
            )
            if check:
                module = book.check(key, str(self.j), a, act, b, r.ref)
                if not ok:
                    del self.pending[key]
                    event["rejected"] = True
                elif module:
                    self.qualified[key] = self.pending.pop(key)
                    event["module"] = module.module_id
            elif book.resolve(key, a).module_id != d["module"]:
                raise ValueError("module mismatch")
            self.events.append(event)
            return
        if not valid:
            return
        for k, r in fit([(a, act, b)]).items():
            if k not in self.pending and k not in self.qualified:
                self._start(r, a, act, b, t, d["kind"])
