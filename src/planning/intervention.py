"""Bounded planning for explicit state gaps. No skill is trained by this module."""

from dataclasses import dataclass
from heapq import heappush, heappop
from itertools import count
from src.capabilities import condition, facts, validate
from src.knowledge.intervention_goals import Demand
from src.skills.contracts import TransitionRequest
from src.skills.models import SPI
from src.skills.intervention_spi import instantiate


@dataclass(frozen=True)
class Step:
    request: TransitionRequest
    module_id: str | None
    candidate: SPI | None


@dataclass(frozen=True)
class Plan:
    status: str
    steps: tuple[Step, ...] = ()
    reason: str = ""

    @property
    def proposals(self):
        return tuple(s.candidate for s in self.steps if s.candidate is not None)


def _signed(specs):
    return tuple(map(condition, specs))


def _holds(state, conditions):
    return all(state.get(p) is v for p, v in conditions)


def _routes(bank, demand, initial):
    """Back-chain over scoped OR alternatives. No testing mechanism is a premise."""
    pending = list(demand.desired.items())
    result = {}
    while pending:
        goal = pending.pop()
        if goal in result:
            continue
        c, v = goal
        target = c.spec() if v else c.fact(False)
        result[goal] = []
        for m in bank.retrieve_mechanisms(
            target, facts(initial), {"scope": demand.scope}
        ):
            if (
                m.cognitive_status != "confirmed"
                or m.applicability_scope != {"scope": demand.scope}
                or m.target != target
            ):
                continue
            result[goal].append(m)
            pending.extend(_signed((*m.p_start, *m.p_hold)))
    return result


def _request(demand, state, goal, mechanism, resources):
    c, v = goal
    preserve = {k: x for k, x in demand.desired.items() if state.get(k) is x}
    start = tuple(mechanism.p_start) if mechanism else ()
    hold = tuple(mechanism.p_hold) if mechanism else ()
    return TransitionRequest(
        facts(state),
        c.fact(v),
        resources,
        {"scope": demand.scope},
        dict(
            p_start=start,
            p_hold=hold,
            preserve=facts(preserve),
            mechanism=mechanism.id if mechanism else None,
            intervention=demand.change.spec(),
            outcome=demand.target.spec(),
            required=facts(demand.desired),
        ),
    )


def _apply(state, goal, contract, required):
    # A positive inventory threshold gives a lower bound, a negative one an upper bound.
    # Do not project an exact effect from an unknown quantity.
    if contract.resource_release:
        return None
    after = dict(state)
    for item, n in contract.resource_consumption.items():
        if type(n) is not int or n < 0:
            return None
        if n == 0:
            continue
        related = [
            c for c in state if c.name == "inventory_at_least" and c.subject == item
        ]
        lo = max((p.threshold for p in related if state[p] is True), default=0)
        hi = min(
            (p.threshold - 1 for p in related if state[p] is False),
            default=float("inf"),
        )
        if n > lo:
            return None
        for p in related:
            after[p] = (
                True
                if lo - n >= p.threshold
                else False if hi - n < p.threshold else None
            )
    c, v = goal
    after[c] = v
    if c.name == "inventory_at_least":
        for p in state:
            if p.name == c.name and p.subject == c.subject:
                if v and p.threshold <= c.threshold:
                    after[p] = True
                elif not v and p.threshold >= c.threshold:
                    after[p] = False
    try:
        validate(after)
    except ValueError:
        return None
    return after if _holds(after, required) else None


def _reuse(library, request, state, goal):
    result = library.request_implementation(request)
    if result.status == "unavailable":
        return None
    if result.status != "reused_module":
        raise ValueError("planning requires a read-only library")
    contract = result.implementation_contract
    required = _signed(
        request.execution_context["preserve"] + request.execution_context["p_hold"]
    )
    guarded = _signed(contract.hold_capabilities)
    if (
        contract.applicability_scope != request.environment_scope
        or _signed(contract.declared_output_capabilities) != (goal,)
        or not _holds(state, guarded + _signed(contract.start_capabilities))
        or not set(required).issubset(guarded)
        or any(
            request.execution_context.get(k) != v
            for k, v in contract.implementation_constraints.items()
        )
    ):
        return None
    after = _apply(state, goal, contract, required + guarded)
    return (Step(request, result.module_id, None), after) if after is not None else None


def plan(
    demand: Demand, initial, bank, libraries, templates, *, max_hops=5, max_states=256
):
    """Find a bounded single-effect path, preferring reuse over new skill requests."""
    validate(initial)
    if any(initial.get(k) is None for k in demand.desired):
        return Plan("deferred", reason="unknown_observation")
    if _holds(initial, demand.desired.items()):
        return Plan("ready")
    paths = _routes(bank, demand, initial)
    serial = count()
    queue = [(0, 0, next(serial), dict(initial), ())]
    seen = set()
    limit = False
    unknown = False
    while queue:
        need, depth, _, state, steps = heappop(queue)
        if _holds(state, demand.desired.items()):
            return Plan("candidate" if need else "reuse", steps)
        key = (tuple(sorted(state.items())), depth)
        if key in seen:
            continue
        if len(seen) >= max_states:
            return Plan("deferred", reason="search_limit")
        seen.add(key)
        if depth >= max_hops:
            limit = True
            continue
        for goal, alternatives in paths.items():
            p, v = goal
            if state.get(p) is None:
                unknown = True
                continue
            if state[p] is v or (p in demand.desired and demand.desired[p] is not v):
                continue
            for m in [None, *alternatives]:
                if m:
                    prereqs = _signed((*m.p_start, *m.p_hold))
                    if not _holds(state, prereqs):
                        continue
                req = _request(demand, state, goal, m, {})
                # Programs are part of the implementation scope, not knowledge.
                for library in libraries:
                    reuse = _reuse(library, req, state, goal)
                    if reuse:
                        step, after = reuse
                        heappush(
                            queue,
                            (need, depth + 1, next(serial), after, steps + (step,)),
                        )
                for template in templates:
                    candidate = instantiate(template, req)
                    if candidate:
                        contract = candidate.implementation_contract
                        after = _apply(
                            state, goal, contract, _signed(contract.hold_capabilities)
                        )
                        if after is None:
                            continue
                        step = Step(req, None, candidate)
                        heappush(
                            queue,
                            (need + 1, depth + 1, next(serial), after, steps + (step,)),
                        )
    return Plan(
        "deferred",
        reason=(
            "search_limit"
            if limit
            else ("unknown_observation" if unknown else "no_supported_implementation")
        ),
    )
