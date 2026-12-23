"""Typed single-agent predicates shared by knowledge, planning and skills."""

from dataclasses import dataclass
import json
from typing import Mapping


@dataclass(frozen=True, order=True)
class Capability:
    name: str
    subject: str
    threshold: int = 1

    def __post_init__(self):
        if self.name not in ("inventory_at_least", "nearby"):
            raise ValueError("outside frozen predicate vocabulary")
        if type(self.subject) is not str or not self.subject.strip():
            raise ValueError("missing entity binding")
        if (
            type(self.threshold) is not int
            or self.threshold < 1
            or (self.name == "nearby" and self.threshold != 1)
        ):
            raise ValueError("invalid quantity")

    def spec(self):
        if self.name == "nearby":
            return dict(name=self.name, object=self.subject)
        return dict(name=self.name, item=self.subject, threshold=self.threshold)

    def fact(self, value=True):
        if type(value) is not bool:
            raise ValueError("a constraint needs a known truth value")
        return dict(self.spec(), value=value)

    @property
    def key(self):
        return json.dumps(self.spec(), sort_keys=True, separators=(",", ":"))

    @classmethod
    def parse(cls, spec):
        if not isinstance(spec, Mapping):
            raise ValueError("invalid predicate")
        if set(spec) == {"name", "object"} and spec["name"] == "nearby":
            return cls(spec["name"], spec["object"])
        if (
            set(spec) == {"name", "item", "threshold"}
            and spec["name"] == "inventory_at_least"
        ):
            return cls(spec["name"], spec["item"], spec["threshold"])
        raise ValueError("invalid predicate arguments")

    @classmethod
    def from_key(cls, key):
        result = cls.parse(json.loads(key))
        if key != result.key:
            raise ValueError("noncanonical predicate key")
        return result

    def detect(self, inventory, nearby):
        if self.name == "nearby":
            return None if nearby is None else self.subject in nearby
        n = inventory.get(self.subject)
        if n is None:
            return None
        if type(n) is not int or n < 0:
            raise ValueError("invalid inventory")
        return n >= self.threshold


def condition(spec):
    args = dict(spec)
    v = args.pop("value", True)
    if type(v) is not bool:
        raise ValueError("condition has no binary value")
    return Capability.parse(args), v


def facts(state):
    """Omit unknowns, never turn a missing measurement into a negative statement."""
    return tuple(k.fact(v) for k, v in sorted(state.items()) if v is not None)


def validate(state):
    bounds = {}
    for k, v in state.items():
        if not isinstance(k, Capability) or (v is not None and type(v) is not bool):
            raise ValueError("malformed state")
        if k.name == "inventory_at_least" and v is not None:
            low, high = bounds.get(k.subject, (0, float("inf")))
            low, high = (
                (max(low, k.threshold), high)
                if v
                else (low, min(high, k.threshold - 1))
            )
            if low > high:
                raise ValueError("contradictory quantities")
            bounds[k.subject] = low, high
