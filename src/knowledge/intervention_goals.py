"""Bind the v9 finite hypothesis graph to the shared capability vocabulary."""

from dataclasses import dataclass, replace
from src.capabilities import Capability, condition, validate
from src.knowledge.adaptive_intervention import Access, LocalGraph
from src.knowledge.contracts import KnowledgeBank


class GraphView(KnowledgeBank):
    """Translate predicate arguments at the legacy string-key boundary only."""

    def __init__(self, bank):
        self.bank = bank

    def retrieve_mechanisms(
        self, target_capability, current_capability_facts, environment_scope
    ):
        target = Capability.from_key(target_capability["capability"])
        current = [
            Capability.from_key(p["capability"]).fact()
            for p in current_capability_facts
        ]
        rows = self.bank.retrieve_mechanisms(target.spec(), current, environment_scope)

        def keys(entries):
            return tuple({"capability": c.key} for c, v in map(condition, entries) if v)

        return tuple(
            replace(
                m,
                target=target_capability,
                p_start=keys(m.p_start),
                p_hold=keys(m.p_hold),
            )
            for m in rows
            if m.cognitive_status == "confirmed"
            and m.target == target.spec()
            and m.applicability_scope == environment_scope
        )


@dataclass(frozen=True)
class Demand:
    target: Capability
    change: Capability
    desired: dict
    bits: float
    scope: str

    def __post_init__(self):
        validate(self.desired)
        if self.desired.get(self.change) is not False or None in self.desired.values():
            raise ValueError("need an explicit single-condition ablation")


class Questions:
    def __init__(self, bank, reference, *, target, scope):
        self.target = target
        self.scope = scope
        self.graph = LocalGraph(
            GraphView(bank), reference, target=target.key, scope=scope
        )
        self.anchor = {Capability.from_key(k): v for k, v in self.graph.anchor.items()}
        validate(self.anchor)
        if target in self.anchor:
            raise ValueError("outcome cannot be a candidate parent")

    def ingest(self, row):
        self.graph.ingest(row)

    def demands(self):
        # Request information only. Actual feasibility and cost are computed later.
        opportunities = {p.key: Access(1.0, 1.0, 1) for p in self.anchor}
        for query in self.graph.propose(opportunities, 1):
            c = Capability.from_key(query.remove)
            yield Demand(
                self.target, c, {**self.anchor, c: False}, query.bits, self.scope
            )

    def update(self, demand, control, trial):
        if (
            demand.target != self.target
            or demand.scope != self.scope
            or demand.desired != {**self.anchor, demand.change: False}
        ):
            raise ValueError("foreign intervention")
        return self.graph.update(demand.change.key, control, trial)
