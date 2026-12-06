"""Crafter preparation-only boundary checks and guarded synthetic replay.

Reuses Mechanism, KnowledgeEvidence, InMemoryKnowledgeBank and KnowledgeEvolution.
This is neither a second Knowledge Bank nor a real online Agent. No oracle state
or outcome certificate is generated here; fixture certificates are untrusted
until checked. Real certificate production and process isolation remain absent.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace
import json
from pathlib import Path
from typing import Any, Mapping

from src.knowledge.contracts import InMemoryKnowledgeBank, KnowledgeEvidence, Mechanism
from src.knowledge.evolution import AtomicProposition, KnowledgeEvolution


PROTOCOL_PATH = Path("configs/crafter_knowledge_independent_protocol_v1.json")
PUBLIC_ITEMS = frozenset({
    "health", "food", "drink", "energy", "sapling", "wood", "stone", "coal",
    "iron", "diamond", "wood_pickaxe", "stone_pickaxe", "iron_pickaxe",
    "wood_sword", "stone_sword", "iron_sword",
})
FORBIDDEN = frozenset({
    "semantic", "player_pos", "world", "_world", "_player", "recipe", "recipes",
    "oracle_truth", "oracle_path", "planner_path", "policy", "policy_params",
    "gradient", "trajectory", "module_performance", "skill_success_rate", "diagnostics",
})
META_FIELDS = frozenset({
    "protocol", "evidence_id", "scene_id", "role", "origin", "mechanism_id",
    "claim_id", "pair_id", "window_steps", "legal", "comparable", "control_found",
    "target_initially_false", "conditions_met", "assignment_held", "role_checked",
    "outcome", "proof_complete", "reason_code",
})


def load_protocol(path: str | Path = PROTOCOL_PATH) -> dict:
    protocol = json.loads(Path(path).read_text(encoding="utf-8"))
    validate_protocol(protocol)
    return protocol


def validate_protocol(protocol: dict) -> None:
    if protocol["protocol_id"] != "crafter_knowledge_independent_v1":
        raise ValueError("unexpected protocol")
    if protocol["formal_run_allowed"] is not False or protocol["status"] != "draft_preparation_only":
        raise ValueError("preparation code cannot authorize a formal run")
    groups = protocol["groups"]
    if [g["id"] for g in groups] != [
        "no_knowledge", "static_initial", "empirical_unverified", "verified_evolution"
    ]:
        raise ValueError("all four predefined groups are required")
    if groups[0]["initial_knowledge"] is not None or len({g["initial_knowledge"] for g in groups[1:]}) != 1:
        raise ValueError("initial knowledge mismatch")
    scenes = protocol["scenes"]
    for key in ("scene_id", "base_world_id", "seed"):
        if len({s[key] for s in scenes}) != len(scenes):
            raise ValueError(f"overlapping scene provenance: {key}")
    if set(s["role"] for s in scenes) != set(protocol["roles"]):
        raise ValueError("missing or unexpected data role")
    categories = {s["category"] for s in protocol["knowledge_slots"]}
    if categories != {"unknown", "seeded_wrong", "seeded_correct"}:
        raise ValueError("all three knowledge categories are required")


def reject_hidden(value: Any) -> None:
    if isinstance(value, Mapping):
        if FORBIDDEN.intersection(value):
            raise ValueError("private or skill-side field in public evidence")
        for item in value.values():
            reject_hidden(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            reject_hidden(item)


def _inventory(value: Any) -> dict | None:
    if value is None:
        return None
    if not isinstance(value, Mapping):
        raise ValueError("inventory must be a mapping or unknown")
    result = {}
    for key in PUBLIC_ITEMS.intersection(value):
        count = value[key]
        if type(count) is not int or not 0 <= count <= 9:
            raise ValueError("invalid public inventory count")
        result[key] = count
    return result


def public_packet(rgb: Any, info: Mapping[str, Any]) -> dict:
    """Project to RGB and named inventory; never copy arbitrary native info.

    Reset inventory is None. Accumulated world_object_setup is intentionally
    excluded: having placed a table is not evidence of current nearby(table).
    """
    if tuple(getattr(rgb, "shape", ())) != (64, 64, 3) or str(getattr(rgb, "dtype", "")) != "uint8":
        raise ValueError("expected uint8 RGB64")
    return {"rgb": rgb.copy(), "inventory": _inventory(info.get("inventory"))}


def paired_schedule(protocol: dict) -> list[dict]:
    return [
        {"group": group["id"], **scene, "fixed_components": dict(protocol["fixed_components"]),
         "initial_knowledge": group["initial_knowledge"]}
        for scene in protocol["scenes"] for group in protocol["groups"]
    ]


def validate_pairing(protocol: dict, rows: list[dict]) -> None:
    expected = paired_schedule(protocol)
    def normalized(row):
        # Actions/costs may differ with knowledge; pairing does not compare them.
        return {key: row.get(key) for key in expected[0]}
    actual = [normalized(row) for row in rows]
    if sorted(map(lambda r: json.dumps(r, sort_keys=True), actual)) != sorted(
        map(lambda r: json.dumps(r, sort_keys=True), expected)
    ):
        raise ValueError("unpaired scenes, groups, or fixed components")


@dataclass
class CostLedger:
    verification_budget: int
    rows: list[dict] = field(default_factory=list)

    @property
    def remaining(self) -> int:
        return self.verification_budget - sum(row["verification_units"] for row in self.rows)

    def charge(self, *, role: str, scene_id: str, verification_units: int = 0,
               probes: int = 0, upper_steps: int = 0, native_steps: int = 0,
               modeled_steps: int = 0, wall_seconds: float = 0.0) -> bool:
        counts = (verification_units, probes, upper_steps, native_steps, modeled_steps)
        if any(type(n) is not int or n < 0 for n in counts) or wall_seconds < 0:
            raise ValueError("costs must be nonnegative and explicit")
        if verification_units > self.remaining:
            return False
        self.rows.append({
            "role": role, "scene_id": scene_id, "verification_units": verification_units,
            "probe_attempts": probes, "upper_env_steps": upper_steps,
            "native_env_steps": native_steps, "modeled_env_steps": modeled_steps,
            "wall_seconds": wall_seconds,
        })
        return True

    def summary(self) -> dict:
        keys = ("verification_units", "probe_attempts", "upper_env_steps", "native_env_steps", "modeled_env_steps", "wall_seconds")
        return {**{key: sum(row[key] for row in self.rows) for key in keys},
                "budget_cap": self.verification_budget, "budget_remaining": self.remaining,
                "parameter_updates": 0}


def recipe_mechanism(protocol: dict, identifier: str, item: str, wood: int,
                     stone: int = 0, status: str = "candidate") -> Mechanism:
    parents = [{"name": "inventory_at_least", "item": "wood", "threshold": wood},
               {"name": "nearby", "object": "table"}]
    if stone:
        parents.append({"name": "inventory_at_least", "item": "stone", "threshold": stone})
    mechanism = Mechanism(identifier, tuple(parents), (),
                          {"name": "inventory_at_least", "item": item, "threshold": 1},
                          dict(protocol["scope"]), cognitive_status=status)
    validate_mechanism(protocol, mechanism)
    return mechanism


def validate_mechanism(protocol: dict, mechanism: Mechanism) -> None:
    if dict(mechanism.applicability_scope) != protocol["scope"] or mechanism.p_hold:
        raise ValueError("only the frozen one-step scope is supported")
    for fact in [*mechanism.p_start, mechanism.target]:
        if fact.get("name") == "inventory_at_least":
            if set(fact) != {"name", "item", "threshold"} or fact["item"] not in protocol["schema"]["inventory_at_least"]["items"] or type(fact["threshold"]) is not int or fact["threshold"] not in protocol["schema"]["inventory_at_least"]["quantities"]:
                raise ValueError("inventory fact outside frozen Schema")
        elif fact.get("name") == "nearby":
            if set(fact) != {"name", "object"} or fact["object"] not in protocol["schema"]["nearby"]["objects"]:
                raise ValueError("nearby fact outside frozen Schema")
        else:
            raise ValueError("new Schema is not allowed")


def _validate_snapshot(snapshot: Mapping) -> None:
    if set(snapshot) - {"inventory", "nearby"}:
        raise ValueError("snapshot is outside public fact allowlist")
    inventory = snapshot.get("inventory")
    if inventory is not None and set(inventory) - PUBLIC_ITEMS:
        raise ValueError("unexpected inventory field")
    _inventory(inventory)
    nearby = snapshot.get("nearby", {})
    if set(nearby) - {"table"} or any(value is not None and type(value) is not bool for value in nearby.values()):
        raise ValueError("nearby observation must be true/false/unknown")


def _fact_value(snapshot: Mapping, fact: Mapping) -> bool | None:
    if fact["name"] == "nearby":
        return snapshot.get("nearby", {}).get(fact["object"])
    count = (snapshot.get("inventory") or {}).get(fact["item"])
    return None if count is None else count >= fact["threshold"]


def classify_evidence(protocol: dict, evidence: KnowledgeEvidence, mechanism: Mechanism,
                      claim_id: str, kind: str) -> tuple[int | str, str]:
    """Validate compact certificates and map outcomes for the specific claim."""
    reject_hidden(asdict(evidence))
    if dict(evidence.environment_scope) != protocol["scope"]:
        raise ValueError("scope mismatch")
    for snapshot in (evidence.before_state, evidence.after_state, evidence.public_observation):
        _validate_snapshot(snapshot)
    meta = evidence.intervention_metadata
    if set(meta) != META_FIELDS:
        raise ValueError("missing or unexpected evidence provenance")
    if meta["protocol"] != protocol["protocol_id"] or meta["mechanism_id"] != mechanism.id or meta["claim_id"] != claim_id:
        raise ValueError("claim/protocol mismatch")
    scenes = {scene["scene_id"]: scene for scene in protocol["scenes"]}
    scene = scenes.get(meta["scene_id"])
    if scene is None or scene["role"] != meta["role"]:
        raise ValueError("scene role mismatch")
    if meta["role"] == "final_downstream":
        raise ValueError("final data cannot update knowledge")
    if kind not in protocol["claim_kinds"]:
        raise ValueError("unknown atomic claim kind")
    if meta["origin"] == "ordinary_execution":
        return "bottom", "ordinary_execution_not_structural_refutation"
    if meta["origin"] != "mechanism_probe" or meta["role"] != "confirmation":
        return "bottom", "wrong_data_role_or_origin"
    if evidence.evidence_validity != "valid":
        return "bottom", f"evidence_{evidence.evidence_validity}"
    required = ("legal", "comparable", "control_found", "target_initially_false", "conditions_met", "assignment_held")
    if any(meta[key] is not True for key in required):
        return "bottom", "illegal_incomparable_or_incomplete_probe"
    if type(meta["window_steps"]) is not int or meta["window_steps"] != protocol["scope"]["window_steps"]:
        return "bottom", "window_mismatch"
    if not all(isinstance(meta[key], str) and meta[key] for key in ("evidence_id", "pair_id")):
        raise ValueError("missing stable evidence/pair identity")
    if _fact_value(evidence.before_state, mechanism.target) is not False:
        return "bottom", "initial_target_not_observed_false"
    ablated_index = int(claim_id.rsplit(":", 1)[1]) if kind == "necessity" else None
    for index, fact in enumerate(mechanism.p_start):
        expected = index != ablated_index
        if _fact_value(evidence.before_state, fact) is not expected:
            return "bottom", "public_preconditions_missing_or_inconsistent"
    outcome = meta["outcome"]
    if outcome not in {"FOUND", "PROVEN_UNREACHABLE", "UNKNOWN"}:
        raise ValueError("unsupported outcome")
    if outcome == "UNKNOWN" or (outcome == "PROVEN_UNREACHABLE" and meta["proof_complete"] is not True):
        return "bottom", "incomplete_search_or_unknown"
    if _fact_value(evidence.after_state, mechanism.target) is not (outcome == "FOUND"):
        return "bottom", "public_target_outcome_inconsistent"
    if kind == "start_role" and meta["role_checked"] is not True:
        return "bottom", "time_role_unresolved"
    # FOUND under an ablation REFUTES necessity. It is not generic support.
    observation = int(outcome == "PROVEN_UNREACHABLE") if kind == "necessity" else int(outcome == "FOUND")
    return observation, "admitted"


class GuardedSyntheticReplay:
    """Experiment journal around existing contracts; synthetic certificates only."""

    def __init__(self, protocol: dict, budget: int | None = None):
        self.protocol = protocol
        self.evolution = KnowledgeEvolution({**protocol["statistics"], "budget": float("inf"), "evidence_cost": 0})
        self.ledger = CostLedger(protocol["synthetic_verification_budget_per_group"] if budget is None else budget)
        self.mechanisms: dict[str, Mechanism] = {}
        self.claims: dict[str, dict[str, str]] = {}
        self.lineage: dict[str, dict] = {}
        self.journal: list[dict] = []
        self.pending: dict[str, dict] = {}
        self.version = 0
        self._seen_units: set[tuple[str, str]] = set()
        self._seen_events: set[str] = set()

    def add(self, mechanism: Mechanism, *, derived_from: str | None = None,
            injected_snapshot: bool = False) -> None:
        validate_mechanism(self.protocol, mechanism)
        if mechanism.id in self.mechanisms:
            raise ValueError("duplicate mechanism")
        if derived_from is not None and derived_from not in self.mechanisms:
            raise ValueError("missing parent relation")
        if not injected_snapshot and mechanism.cognitive_status != "candidate":
            raise ValueError("a new relation must start as candidate")
        self.mechanisms[mechanism.id] = mechanism
        # Parent necessity is tested separately for every frozen parent.
        kinds = {f"{mechanism.id}:reachability": "reachability", f"{mechanism.id}:start_role": "start_role"}
        kinds.update({f"{mechanism.id}:necessity:{i}": "necessity" for i in range(len(mechanism.p_start))})
        self.claims[mechanism.id] = kinds
        self.evolution.register_mechanism(mechanism.id, list(kinds))
        if injected_snapshot:
            for claim in kinds:
                self.evolution.propositions[claim] = AtomicProposition(claim, status=mechanism.cognitive_status)
        self.lineage[mechanism.id] = {"lifecycle": "current", "derived_from": derived_from,
                                      "injected_snapshot": injected_snapshot}
        if not injected_snapshot:
            for claim in kinds:
                self.pending[claim] = {"reason": "not_yet_probed", "retry_when": "legal_confirmation_opportunity"}
        self.version += 1
        self.journal.append({"event": "add", "version": self.version, "mechanism": asdict(mechanism), "derived_from": derived_from, "injected_snapshot": injected_snapshot})

    def record(self, mechanism_id: str, claim_id: str, evidence: KnowledgeEvidence) -> dict:
        kind = self.claims[mechanism_id][claim_id]
        observation, reason = classify_evidence(self.protocol, evidence, self.mechanisms[mechanism_id], claim_id, kind)
        meta = evidence.intervention_metadata
        event_id = meta["evidence_id"]
        scene = next(s for s in self.protocol["scenes"] if s["scene_id"] == meta["scene_id"])
        unit = (claim_id, scene["base_world_id"])
        if event_id in self._seen_events or unit in self._seen_units:
            observation, reason = "bottom", "duplicate_evidence_or_independent_unit"
        elif not self.ledger.charge(role=meta["role"], scene_id=meta["scene_id"],
                                    verification_units=int(meta["origin"] == "mechanism_probe"),
                                    probes=int(meta["origin"] == "mechanism_probe"),
                                    modeled_steps=2 * int(meta["origin"] == "mechanism_probe")):
            observation, reason = "bottom", "budget_exhausted"
        else:
            self._seen_events.add(event_id)
        if observation != "bottom":
            self._seen_units.add(unit)
            old = self.evolution.propositions.get(claim_id)
            was_confirmed = old is not None and old.status == "confirmed"
            update = self.evolution.record(claim_id, observation, evidence)
            # Local guard for the audited shared-core gap: admitted knowledge
            # only retreats after the rejection rule, never on a weak conflict.
            if was_confirmed and update["status"] != "rejected":
                self.evolution.propositions[claim_id].status = "confirmed"
            assessment = self.evolution.assess_mechanism(mechanism_id)
            self.mechanisms[mechanism_id] = replace(self.mechanisms[mechanism_id], cognitive_status=assessment["status"])
            self.version += 1
            if self.evolution.propositions[claim_id].status in {"confirmed", "rejected"}:
                self.pending.pop(claim_id, None)
            else:
                self.pending[claim_id] = {"reason": "insufficient_evidence_or_wide_interval", "retry_when": "new_independent_legal_evidence"}
        else:
            self.pending[claim_id] = {"reason": reason, "retry_when": "new_independent_legal_evidence_or_new_budget"}
        row = {"event": "evidence", "version": self.version, "claim_id": claim_id,
               "observation": observation, "reason": reason, "evidence": asdict(evidence),
               "mechanism_status": self.mechanisms[mechanism_id].cognitive_status}
        self.journal.append(row)
        return row

    def supersede(self, old_id: str, new_id: str) -> None:
        old, new = self.mechanisms[old_id], self.mechanisms[new_id]
        if self.lineage[new_id]["derived_from"] != old_id or new.cognitive_status != "confirmed" or new.applicability_scope != old.applicability_scope or new.target != old.target:
            raise ValueError("replacement requires confirmed derived relation with covering scope and target")
        self.lineage[old_id].update(lifecycle="superseded", replaced_by=new_id)
        self.version += 1
        self.journal.append({"event": "supersede", "version": self.version, "old_id": old_id, "new_id": new_id})

    def bank_view(self) -> InMemoryKnowledgeBank:
        return InMemoryKnowledgeBank([m for key, m in self.mechanisms.items() if self.lineage[key]["lifecycle"] == "current"])

    def snapshot(self) -> dict:
        return {"version": self.version, "mechanisms": [asdict(m) for m in self.mechanisms.values()],
                "lineage": self.lineage, "statistics": self.evolution.to_dict(),
                "pending": self.pending, "costs": self.ledger.summary()}
