"""Read-only local graph of alternative preconditions for a binary one-step response."""

from dataclasses import dataclass
from itertools import combinations
from math import fsum, isfinite
from typing import Mapping

from src.algorithms.epistemic_gain import Belief, Probe, forecast
from src.knowledge.contracts import KnowledgeBank, KnowledgeEvidence, Mechanism


@dataclass(frozen=True)
class Access:
    chance: float
    cost: float
    cap: int

    def __post_init__(self):
        if (
            type(self.chance) not in (float, int)
            or not 0 <= self.chance <= 1
            or type(self.cap) is not int
            or type(self.cost) not in (float, int)
            or not isfinite(self.cost)
            or not 0 < self.cost <= self.cap
        ):
            raise ValueError("invalid intervention access")


@dataclass(frozen=True)
class Intervention:
    remove: str
    bits: float
    expected_bits: float
    score: float


def _facts(values):
    if not values or any(
        not isinstance(k, str) or not k or type(v) is not bool
        for k, v in values.items()
    ):
        raise ValueError("explicit boolean observations required")
    return frozenset(k for k, v in values.items() if v)


class LocalGraph:
    """Experimental planning view; only the bank owns confirmed mechanisms."""

    def __init__(
        self,
        bank: KnowledgeBank,
        control: KnowledgeEvidence,
        *,
        target: str,
        scope: str,
    ):
        if not target or not scope:
            raise ValueError("missing graph identity")
        self.scope = scope
        self.target = target
        self.anchor = dict(control.before_state)
        self.base = _facts(self.anchor)
        if not self._response(control):
            raise ValueError("no positive reference")
        self.known = bank.retrieve_mechanisms(
            {"capability": target},
            [{"capability": p} for p in sorted(self.base)],
            {"scope": scope},
        )
        self.prior_parents = set()
        for m in self.known:
            if (
                m.target != {"capability": target}
                or m.cognitive_status != "confirmed"
                or dict(m.applicability_scope) != {"scope": scope}
            ):
                raise ValueError("unmatched bank record")
            for fact in (*m.p_start, *m.p_hold):
                if set(fact) != {"capability"} or fact["capability"] not in self.anchor:
                    raise ValueError("unsupported parent schema")
                self.prior_parents.add(fact["capability"])
        self.positive = self.base
        self.history = []
        self.failed = set()
        self._models = None

    def _response(self, row):
        if (
            not isinstance(row, KnowledgeEvidence)
            or row.evidence_validity != "valid"
            or row.environment_scope != {"scope": self.scope}
            or row.intervention_metadata.get("target") != self.target
            or row.intervention_metadata.get("window") != 1
            or type(row.intervention_metadata["window"]) is not int
            or row.public_observation.get("executed") is not True
            or set(row.before_state) != set(self.anchor)
            or type(row.after_state.get(self.target)) is not bool
        ):
            raise ValueError("out of scope or invalid one-step observation")
        _facts(row.before_state)
        return row.after_state[self.target]

    def ingest(self, row: KnowledgeEvidence):
        if self._models is not None:
            raise ValueError("historical evidence must precede interventions")
        y = self._response(row)
        x = _facts(row.before_state)
        if y:
            self.positive = self.positive & x
        self.history.append((x, y))

    def _compile(self):
        if self._models is not None:
            return
        nodes = sorted(self.positive)
        if len(nodes) > 10:
            raise ValueError("local graph too large; narrow the observable scope")
        models = []
        weights = []
        for k in range(len(nodes) + 1):
            for parents in combinations(nodes, k):
                h = frozenset(parents)
                if any((h <= x) != y for x, y in self.history):
                    continue
                models.append(h)
                weights.append(
                    2.0 ** (len(h & self.prior_parents) - len(h - self.prior_parents))
                )
        if not models:
            raise ValueError("knowledge_gap: history outside hypothesis support")
        total = fsum(weights)
        self.belief = Belief(self.scope, self.target, tuple(v / total for v in weights))
        self._models = tuple(models)

    def edges(self):
        self._compile()
        return {
            node: fsum(p for p, h in zip(self.belief.mass, self._models) if node in h)
            for node in sorted(self.positive)
        }

    def candidates(self):
        self._compile()
        return tuple(
            Mechanism(
                id=f"{self.target}/{i}",
                p_start=tuple({"capability": p} for p in sorted(h)),
                p_hold=(),
                target={"capability": self.target},
                applicability_scope={"scope": self.scope},
                cognitive_status="testing",
            )
            for i, (h, w) in enumerate(zip(self._models, self.belief.mass))
            if w > 0
        )

    def probability(self, values):
        self._compile()
        if set(values) != set(self.anchor):
            raise ValueError("missing or unknown capability")
        x = _facts(values)
        return fsum(w for w, h in zip(self.belief.mass, self._models) if h <= x)

    def _probe(self, key):
        self._compile()
        if key not in self.base:
            raise ValueError("ablation requires positive reference")
        return Probe(
            self.scope, self.target, key, tuple(int(key not in h) for h in self._models)
        )

    def propose(self, access: Mapping[str, Access], remaining: int):
        if type(remaining) is not int or remaining < 0:
            raise ValueError("invalid step budget")
        self._compile()
        result = []
        for node in sorted(self.positive):
            a = access.get(node)
            if a is None or node in self.failed or a.cap > remaining or not a.chance:
                continue
            p = self._probe(node)
            support = {y for y, w in zip(p.likelihood, self.belief.mass) if w > 0}
            if len(support) < 2:
                continue
            g = forecast(self.belief, p, a.chance, baseline_bits=0.0)
            result.append(
                Intervention(
                    node, g.bits_if_valid, g.expected_bits, g.expected_bits / a.cost
                )
            )
        return sorted(result, key=lambda x: -x.score)

    def update(self, key, control: KnowledgeEvidence, trial: KnowledgeEvidence):
        probe = self._probe(key)
        if any(x.evidence_validity != "valid" for x in (control, trial)):
            self.failed.add(key)
            return False
        a, b = control.intervention_metadata, trial.intervention_metadata
        if (
            not a.get("base_id")
            or a.get("base_id") != b.get("base_id")
            or a.get("removed") is not None
            or b.get("removed") != key
            or control.before_state != self.anchor
            or trial.before_state != {**self.anchor, key: False}
        ):
            raise ValueError("pair changed outside requested intervention")
        if not self._response(control):
            self.failed.add(key)
            return False
        self.belief = probe.conditional(self.belief, self._response(trial))
        return True
