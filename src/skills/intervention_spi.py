"""Instantiate candidate specifications only. This path cannot register a Module."""

from dataclasses import asdict
from hashlib import sha256
import json

from src.capabilities import condition
from src.skills.models import SPT, SPI
from src.skills.contracts import ImplementationContract, TransitionRequest


def family(name, scope, predicate, values, subjects, *, direct, program, cap):
    """Bind a reviewed family to a set of possible outputs, not to a probe list."""
    if type(cap) is not int or cap <= 0 or not name or not scope or not program:
        raise ValueError("invalid family metadata")
    return SPT(
        f"{scope}/{name}",
        name,
        "1",
        dict(
            scope=scope,
            predicate=predicate,
            values=tuple(values),
            subjects=tuple(subjects),
            direct=direct,
            program=program,
            cap=cap,
        ),
    )


def instantiate(template: SPT, request: TransitionRequest):
    cfg = template.static_schema
    c, v = condition(request.target_capability)
    if (
        request.environment_scope != {"scope": cfg["scope"]}
        or c.name != cfg["predicate"]
        or c.subject not in cfg["subjects"]
        or v not in cfg["values"]
        or (not cfg["direct"] and request.execution_context["mechanism"] is None)
    ):
        return None
    role = request.execution_context
    contract = ImplementationContract(
        start_capabilities=tuple(role["p_start"]),
        hold_capabilities=tuple(role["p_hold"]) + tuple(role["preserve"]),
        declared_output_capabilities=(request.target_capability,),
        resource_consumption=dict(request.resource_requirements),
        resource_release={},
        implementation_constraints={},
        applicability_scope=request.environment_scope,
    )
    binding = dict(
        goal=request.target_capability,
        hold=contract.hold_capabilities,
        start=contract.start_capabilities,
        mechanism=role["mechanism"],
    )
    # Repeated questions with the same transition and constraints share a specification.
    payload = dict(spt=asdict(template), binding=binding, contract=asdict(contract))
    digest = sha256(
        json.dumps(payload, sort_keys=True, ensure_ascii=True).encode()
    ).hexdigest()
    return SPI(
        "spi:" + digest,
        template.skill_family,
        template.spt_id,
        template.version,
        binding,
        request,
        contract,
        dict(
            program=cfg["program"],
            step_cap=cfg["cap"],
            success="observed_goal_and_preserved_conditions",
        ),
        dict(template.omega),
        dict(independent_qualification_required=True),
    )
