"""Public witnesses for fixed supports; never pool with lidded or thermal mechanisms."""

from hashlib import sha256

from experiments.alfworld_kecrl_planner_v1 import category
from experiments.alfworld_kecrl_v3_workers import split_for
from src.environments.alfworld_kecrl_adapter_v1 import Atom, Truth, native_command
from src.environments.alfworld_kecrl_adapter_v3 import encoded
from src.knowledge.evidence_v2 import VERSION, EvidenceAuthorityV2, EvidenceSourceV2, PublicEvidenceSchemaV2, attempt_header
from src.knowledge.evolution_v2 import KnowledgeEvolutionV2


SURFACES = ("countertop", "sidetable")
CONTROLS = ("cabinet", "drawer")
CLAIM = "reachable_with_open_false"
REPLACEMENT = "surface_move_without_open"


def cost_bound(row):
    return 2 * len(row["prefix"]) + 5


def run_pair(opening, ledger, row, *, role="knowledge_acquisition"):
    if (role not in {"knowledge_acquisition", "development"} or category(row["surface"]) not in SURFACES
            or category(row["control"]) not in CONTROLS or row["action"] != "move"
            or not row["prefix"] or any(native_command(cmd) != cmd or not cmd.startswith(("go to ", "open ", "take "))
                                         for cmd in row["prefix"])):
        raise PermissionError("surface and openable control scopes or prefix are invalid")
    ledger.require(cost_bound(row), "probe")
    start = ledger.total
    transcript = []

    def branch(destination, control):
        adapter = opening(row["game"], role, "probe")
        if adapter._ledger is not ledger or adapter._detector.fp_rate:
            adapter.close()
            raise PermissionError("surface witnesses require the shared clean probe ledger")
        held, nearby, opened, inside = (Atom("Holding", (row["object_id"],)), Atom("At", (destination,)),
                                        Atom("Open", (destination,)), Atom("In", (row["object_id"], destination)))
        trace = []
        transcript.append(trace)
        try:
            obs = adapter.reset(f"surface-{control}")
            trace.append(obs.text)
            for action in (*row["prefix"], f"go to {destination}"):
                result = adapter.step(action)
                trace.append((action, result.observation.text))
                if result.terminated or result.truncated:
                    return False
                obs = result.observation
            if control:
                result = adapter.step(f"open {destination}")
                trace.append((f"open {destination}", result.observation.text))
                if result.terminated or result.truncated:
                    return False
                obs = result.observation
            flag = Truth.TRUE if control else Truth.FALSE
            if not obs.permits(((held, Truth.TRUE), (nearby, Truth.TRUE), (opened, flag), (inside, Truth.FALSE))):
                return False
            if not control and f"on the {destination}, you see" not in obs.text.lower():
                return False
            command = f"move {row['object_id']} to {destination}"
            result = adapter.step(command)
            trace.append((command, result.observation.text))
            return not result.truncated and result.observation.permits(((nearby, Truth.TRUE), (opened, flag), (inside, Truth.TRUE)))
        finally:
            adapter.close()

    control, contrast = branch(row["control"], True), branch(row["surface"], False)
    return dict(witness=control and contrast, control=control, contrast=contrast, cost=ledger.total - start,
                digest=sha256(encoded(transcript)).hexdigest())


class SurfaceKnowledge:
    def __init__(self, protocol, scope, binding_sha, verifier_sha, state=None):
        if scope not in SURFACES:
            raise ValueError("not a fixed surface scope")
        self.scope = {"receptacle_class": scope, "window_steps": 1}
        self.evidence, self.attempts = {}, {}
        self.context = sha256(encoded([self.scope, "holding + at, move, in while Open explicitly false"])).hexdigest()
        schema = PublicEvidenceSchemaV2(dict(before_state={"target_met": "flag"}, after_state={"target_met": "flag"},
                                            public_observation={"pair_digest": "sha256"}))
        source = EvidenceSourceV2(f"alfworld_surface_{scope}", "v1", "acquisition", True, self.scope, binding_sha, verifier_sha)
        self.authority = EvidenceAuthorityV2(source, schema, self.evidence.__getitem__, attempt_resolver=self.attempts.__getitem__)
        self.evolution = KnowledgeEvolutionV2(protocol["knowledge"]["statistics"], scope=self.scope, authorities=[self.authority])
        self.evolution.register_claim(CLAIM, kind="reachability", target_id="In", mechanism_context_sha256=self.context)
        self.evolution.register_mechanism(REPLACEMENT, [CLAIM])
        if state is not None:
            for op in state["operations"]:
                if op["event"] == "attempt":
                    self.attempts[op["receipt"]["attempt_id"]] = op["receipt"]
                if op["event"] == "record":
                    self.evidence[op["evidence"]["intervention_metadata"]["evidence_id"]] = op["evidence"]
            self.evolution = KnowledgeEvolutionV2.from_dict(state, authorities=[self.authority])

    def run(self, protocol, opening, ledger, row):
        scene = split_for(protocol).validate(row["game"], "knowledge_acquisition")
        if category(row["surface"]) != self.scope["receptacle_class"]:
            raise PermissionError("cross-surface evidence cannot enter this bank")
        if not self.evolution.can_admit_probe(cost_bound(row)):
            raise RuntimeError("surface evidence budget unavailable")
        result = run_pair(opening, ledger, row)
        attempt = f"{scene}:{len(self.attempts)}"
        source = self.authority.source
        meta = dict(schema_version=VERSION, producer=source["producer"], source_version="v1", evidence_id=attempt,
                    attempt_id=attempt, pair_id=attempt, base_world_id=str(scene), role="acquisition",
                    admissible_for_confirmation=True, executed=True, cost=result["cost"],
                    outcome="FOUND" if result["witness"] else "UNKNOWN", control_outcome="FOUND" if result["control"] else "UNKNOWN",
                    window_steps=1, intervention=dict(kind="none", subject=None, assignment=None, temporal_role=None),
                    guarantee=dict(kind="witness" if result["witness"] else "none", window_steps=1,
                                   receipt_sha256=result["digest"], control_receipt_sha256=None),
                    target_id="In", mechanism_context_sha256=self.context)
        payload = dict(before_state={"target_met": False} if result["witness"] else {},
                       after_state={"target_met": True} if result["witness"] else {},
                       public_observation={"pair_digest": result["digest"]}, environment_scope=self.scope,
                       intervention_metadata=meta, evidence_validity="valid" if result["witness"] else "unknown")
        self.attempts[attempt] = attempt_header(payload)
        self.evidence[attempt] = payload
        self.evolution.record_attempt(self.authority.certify_attempt(self.attempts[attempt]))
        self.evolution.record(CLAIM, 1 if result["witness"] else "bottom", self.authority.certify(payload))
        return result

    def released(self):
        # The migrated guard asserts universal necessity. One positive counterexample
        # withdraws that assertion for this exact scope. Replacement confirmation
        # remains a distinct decision made at the unchanged statistical threshold.
        return any(row["counted"] and row["observation"] == 1 for row in self.evolution.evidence)
