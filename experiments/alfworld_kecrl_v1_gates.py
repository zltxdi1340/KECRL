"""Trusted ALFWorld runner helpers, not part of the policy-facing API."""

from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path, PurePosixPath
import re

from src.environments.alfworld_kecrl_adapter_v1 import (
    ALFWorldAdapter, Atom, Truth, native_command, official_textworld,
)
from src.knowledge.evidence_v2 import (
    VERSION, EvidenceAuthorityV2, EvidenceSourceV2, PublicEvidenceSchemaV2, attempt_header, fingerprint,
)
from src.knowledge.evolution_v2 import KnowledgeEvolutionV2


class SceneSplit:
    def __init__(self, floorplans, tasks):
        roles = {"development", "knowledge_acquisition", "qualification", "final_test"}
        if set(floorplans) != roles:
            raise ValueError("all scene roles required")
        self._roles = {}
        for role, scenes in floorplans.items():
            if not scenes:
                raise ValueError("empty scene role")
            for scene in scenes:
                if type(scene) is not int or scene < 1 or scene in self._roles:
                    raise ValueError("floorplan role overlap or invalid identifier")
                self._roles[scene] = role
        self._tasks = frozenset(tasks)

    def validate(self, game, role):
        split, task_dir, trial, filename = PurePosixPath(game).parts
        task, _, _, _, scene = task_dir.rsplit("-", 4)
        if (task not in self._tasks or not scene.isdecimal() or self._roles.get(int(scene)) != role
                or split != ("valid_unseen" if role == "final_test" else "train")
                or not re.fullmatch(r"trial_T[0-9_]+", trial) or filename != "game.tw-pddl"
                or "movable" in task_dir.lower() or "sliced" in task_dir.lower()):
            raise PermissionError("game does not belong to the requested role or supported corpus")
        return int(scene)

    def factory(self, root, ledger, *, allowed_roles, episode_limit, fp_rate=0, noise_seed=0):
        root = Path(root).resolve()
        allowed_roles = frozenset(allowed_roles)

        def open_episode(game, role, kind):
            if role not in allowed_roles:
                raise PermissionError("runner role not authorized")
            self.validate(game, role)
            path = (root / game).resolve(strict=True)
            if not path.is_relative_to(root):
                raise PermissionError("game path escapes ALFWorld corpus")
            return ALFWorldAdapter(official_textworld(path), ledger, role=role, kind=kind,
                                   episode_limit=episode_limit, fp_rate=fp_rate, noise_seed=noise_seed, game=game)

        return open_episode


@dataclass(frozen=True)
class OpenProbePlan:
    game: str
    prefix: tuple[str, ...]
    object_id: str
    appliance: str
    action: str

    def __post_init__(self):
        native_command(f"{self.action} {self.object_id} with {self.appliance}")
        appliance_type = self.appliance.rsplit(" ", 1)[0]
        if (self.action, appliance_type) not in (("heat", "microwave"), ("cool", "fridge")):
            raise ValueError("only predeclared heat/cool single-macro contrasts allowed")
        if not self.prefix or any(cmd != native_command(cmd) for cmd in self.prefix):
            raise ValueError("invalid public preparation recipe")
        if any(cmd.split()[0] not in {"go", "take", "open", "close", "examine", "inventory", "look"} for cmd in self.prefix):
            raise ValueError("preparation cannot execute the target or mutate its processing state")

    @property
    def requirements(self):
        return ((Atom("At", (self.appliance,)), Truth.TRUE), (Atom("Holding", (self.object_id,)), Truth.TRUE))

    @property
    def target(self):
        return Atom({"heat": "Heated", "cool": "Cooled"}[self.action], (self.object_id,))

    @property
    def maximum_cost(self):
        return 2 * (len(self.prefix) + 3)


@dataclass(frozen=True)
class OpenProbeResult:
    control_witness: bool
    counterexample: bool
    cost: int
    receipt: str


def _probe_pair(open_episode, ledger, plan, role):
    if role not in ("development", "knowledge_acquisition"):
        raise PermissionError("probes are not a qualification or final-test activity")
    ledger.require(plan.maximum_cost, "probe")
    start = ledger.total
    transcript = []
    guard = Atom("Open", (plan.appliance,))

    def branch(opened):
        recipe = (*plan.prefix, f"open {plan.appliance}")
        adapter = open_episode(plan.game, role, "probe")
        log = []
        transcript.append(log)
        try:
            if adapter._role != role or adapter._kind != "probe" or adapter._ledger is not ledger or adapter._detector.fp_rate:
                raise PermissionError("probe requires the shared ledger and a non-noisy public adapter")
            obs = adapter.reset(plan.game)
            log.append(obs.text)
            for command in recipe:
                result = adapter.step(command)
                obs = result.observation
                log.append([command, obs.text])
                if result.terminated or result.truncated:
                    return False
            if not obs.permits((*plan.requirements, (plan.target, Truth.FALSE), (guard, Truth.TRUE))):
                return False
            command = "inventory" if opened else f"close {plan.appliance}"
            treatment = adapter.step(command)
            obs = treatment.observation
            log.append([command, obs.text])
            if treatment.terminated or treatment.truncated:
                return False
            if not opened and obs.text.strip().lower() != f"you close the {plan.appliance}.":
                return False
            expected = Truth.TRUE if opened else Truth.FALSE
            if not obs.permits((*plan.requirements, (plan.target, Truth.FALSE), (guard, expected))):
                return False
            command = f"{plan.action} {plan.object_id} with {plan.appliance}"
            result = adapter.step(command)
            log.append([command, result.observation.text])
            return not result.truncated and result.observation.permits(
                (*plan.requirements, (plan.target, Truth.TRUE), (guard, expected)))
        finally:
            adapter.close()

    control = branch(True)
    contrast = branch(False)
    return OpenProbeResult(control, control and contrast, ledger.total - start, fingerprint(transcript))


class ScopedOpenKnowledge:
    def __init__(self, scope, config, manifest_sha, verifier_sha):
        if scope.get("window_steps") != 1:
            raise ValueError("one native macro action is the only supported witness window")
        self.scope = dict(scope)
        self._evidence, self._attempts = {}, {}
        source = EvidenceSourceV2("alfworld_open_pair", "v1", "acquisition", True, self.scope, manifest_sha, verifier_sha)
        schema = PublicEvidenceSchemaV2(dict(before_state={"target_met": "flag"}, after_state={"target_met": "flag"},
                                            public_observation={"pair_digest": "sha256"}))
        self.authority = EvidenceAuthorityV2(source, schema, self._evidence.__getitem__,
                                             attempt_resolver=self._attempts.__getitem__)
        self.evolution = KnowledgeEvolutionV2(config, scope=self.scope, authorities=[self.authority])
        self._context = fingerprint(dict(p_start=["At(appliance)", "Holding(object)", "Open(appliance)"],
                                         p_hold=["At(appliance)", "Holding(object)"], scope=self.scope))
        self._target = {"microwave": "Heated", "fridge": "Cooled"}[scope["appliance_class"]]
        self.evolution.register_claim("open_necessary", kind="necessity", subject="Open", target_id=self._target,
                                      mechanism_context_sha256=self._context)
        self.evolution.register_mechanism("open_required_prior", ["open_necessary"])

    def run_pair(self, open_episode, ledger, plan, *, split, fp_rate):
        scene = split.validate(plan.game, "knowledge_acquisition")
        if (fp_rate != 0 or plan.appliance.rsplit(" ", 1)[0] != self.scope["appliance_class"]
                or plan.target.name != self._target):
            raise PermissionError("only clean, scope-matched acquired pairs can update this bank")
        if not self.evolution.can_admit_probe(plan.maximum_cost):
            raise RuntimeError("knowledge probe allowance exhausted")
        start = ledger.total
        try:
            result = _probe_pair(open_episode, ledger, plan, "knowledge_acquisition")
        except Exception as error:
            if ledger.total > start:
                self._record_pair(scene, OpenProbeResult(False, False, ledger.total - start,
                                                        fingerprint({"interruption": type(error).__name__})))
            raise
        self._record_pair(scene, result)
        return result

    def _record_pair(self, scene, result):
        attempt = f"{scene}:{len(self._attempts)}"
        evidence_id = f"open:{attempt}"
        meta = dict(schema_version=VERSION, producer="alfworld_open_pair", source_version="v1",
                    evidence_id=evidence_id, attempt_id=attempt, pair_id=attempt, base_world_id=str(scene),
                    role="acquisition", admissible_for_confirmation=True, executed=True, cost=result.cost,
                    outcome="FOUND" if result.counterexample else "UNKNOWN",
                    control_outcome="FOUND" if result.control_witness else "UNKNOWN", window_steps=1,
                    intervention=dict(kind="ablation", subject="Open", assignment=0, temporal_role="whole_window"),
                    guarantee=dict(kind="witness" if result.counterexample else "none", window_steps=1,
                                   receipt_sha256=result.receipt, control_receipt_sha256=result.receipt if result.control_witness else None),
                    target_id=self._target, mechanism_context_sha256=self._context)
        payload = dict(before_state={"target_met": False} if result.counterexample else {},
                       after_state={"target_met": True} if result.counterexample else {},
                       public_observation={"pair_digest": result.receipt}, environment_scope=self.scope,
                       intervention_metadata=meta, evidence_validity="valid" if result.counterexample else "unknown")
        self._attempts[attempt] = attempt_header(payload)
        self._evidence[evidence_id] = payload
        self.evolution.record_attempt(self.authority.certify_attempt(self._attempts[attempt]))
        self.evolution.record("open_necessary", 0 if result.counterexample else "bottom", self.authority.certify(payload))

    def record_fresh_witness(self, scene, result):
        if not result.counterexample or "open_guard_removed" not in self.evolution.mechanisms:
            return
        claim = self.evolution.claims["reachable_without_open_guard"]
        previous = self.evolution.evidence[-1]["evidence"]
        if previous["intervention_metadata"]["base_world_id"] != str(scene):
            raise ValueError("witness must bind the immediately executed pair")
        payload = {**previous, "intervention_metadata": {
            **previous["intervention_metadata"], "evidence_id": previous["intervention_metadata"]["evidence_id"] + ":reach",
            "intervention": dict(kind="none", subject=None, assignment=None, temporal_role=None),
            "mechanism_context_sha256": claim["mechanism_context_sha256"],
        }}
        self._evidence[payload["intervention_metadata"]["evidence_id"]] = payload
        self.evolution.record("reachable_without_open_guard", 1, self.authority.certify(payload))

    def refine_rejected(self):
        if self.evolution.propositions["open_necessary"].status != "rejected":
            raise RuntimeError("the prior has not met its rejection threshold")
        statement = dict(p_start=["At(appliance)", "Holding(object)"], p_hold=["At(appliance)", "Holding(object)"],
                         target=self._target, scope=self.scope)
        self.evolution.register_claim("reachable_without_open_guard", kind="reachability", target_id=self._target,
                                      mechanism_context_sha256=fingerprint(statement))
        self.evolution.register_mechanism("open_guard_removed", ["reachable_without_open_guard"],
                                          derived_from="open_required_prior")
        self.evolution.append_extension_history(dict(event_id="refine_open", kind="refine", parent_id="open_required_prior",
                                                     child_id="open_guard_removed"))


@dataclass(frozen=True)
class QualificationCase:
    game: str
    prefix: tuple[str, ...]
    start: tuple[tuple[Atom, Truth], ...]
    hold: tuple[tuple[Atom, Truth], ...]
    target: Atom
    bindings: tuple[tuple[str, str], ...] = ()
    environment_scope: tuple[tuple[str, str], ...] = ()

    def matches(self, contract):
        bindings = dict(self.bindings)
        scope = dict(self.environment_scope)
        anchor = {atom.args[0] for atom, expected in (*self.start, *self.hold)
                  if atom.name == "At" and expected is Truth.TRUE}
        if self.target.name in {"At", "Open", "Toggled"}:
            anchor.add(self.target.args[0])
        if self.target.name == "In":
            anchor.add(self.target.args[1])
        types = {entity.rsplit(" ", 1)[0] for entity in anchor}
        if set(scope) - {"receptacle_class", "appliance_class"} or not set(scope.values()) <= types:
            return False

        def ground(specification):
            return frozenset((Atom(atom["name"], tuple(bindings[arg] if arg.startswith("$") else arg for arg in atom["args"])),
                              Truth(atom.get("value", True))) for atom in specification)

        return (bool(contract.applicability_scope) and scope == contract.applicability_scope
                and ground(contract.start_capabilities) == frozenset(self.start)
                and ground(contract.hold_capabilities) == frozenset(self.hold)
                and ground(contract.declared_output_capabilities) == {(self.target, Truth.TRUE)})


class QualificationRegistry:
    def __init__(self):
        self._evaluated = set()
        self._weights = {}

    def module_weights(self, module_id):
        return self._weights[module_id]


class QualificationGate:
    def __init__(self, split, open_episode, cases, library, *, ledger, registry):
        cases = tuple(cases)
        floorplans = [split.validate(case.game, "qualification") for case in cases]
        if not cases or len(set(floorplans)) != len(floorplans):
            raise ValueError("qualification needs an independent floorplan per case")
        self._open, self._cases, self._library = open_episode, tuple(cases), library
        self._ledger, self._registry = ledger, registry

    def qualify(self, spi, frozen_weights: bytes, controller_factory):
        if type(frozen_weights) is not bytes or not frozen_weights or spi.spi_id in self._registry._evaluated:
            raise ValueError("commit one immutable candidate per SPI before opening qualification cases")
        contract = spi.implementation_contract
        if contract.resource_consumption or contract.resource_release or contract.implementation_constraints:
            raise ValueError("phase-one gate does not admit unevaluated resource or implementation claims")
        if not all(case.matches(contract) for case in self._cases):
            raise ValueError("qualification cases must ground the candidate contract exactly")
        self._registry._evaluated.add(spi.spi_id)
        policy_ref = f"sha256:{sha256(frozen_weights).hexdigest()}"
        successes = valid = 0
        for case in self._cases:
            controller = controller_factory(frozen_weights)
            adapter = self._open(case.game, "qualification", "qualification")
            outcome = "unknown"
            try:
                if adapter._role != "qualification" or adapter._kind != "qualification" or adapter._ledger is not self._ledger:
                    raise PermissionError("qualification adapter role or ledger mismatch")
                obs = adapter.reset(spi.spi_id)
                for command in case.prefix:
                    result = adapter.step(command)
                    obs = result.observation
                    if result.terminated or result.truncated:
                        break
                else:
                    if not obs.permits((*case.start, *case.hold, (case.target, Truth.FALSE))):
                        continue
                    while True:
                        result = adapter.step(controller(obs))
                        obs = result.observation
                        if any(obs.detect(atom) not in (expected, Truth.UNKNOWN) for atom, expected in case.hold):
                            outcome = "violation"
                            return None
                        if not obs.permits(case.hold):
                            break
                        if obs.detect(case.target) is Truth.UNKNOWN and (result.terminated or result.truncated):
                            break
                        if obs.detect(case.target) is Truth.TRUE or result.terminated or result.truncated:
                            valid += 1
                            successes += int(obs.detect(case.target) is Truth.TRUE)
                            outcome = "success" if obs.detect(case.target) is Truth.TRUE else "failure"
                            break
            finally:
                if getattr(adapter, "_episode", None) is not None:
                    self._ledger.events.append(dict(event="qualification_outcome", spi=spi.spi_id,
                                                    episode=adapter._episode, outcome=outcome))
                adapter.close()
        module = self._library.qualify(spi, policy_ref, successes, valid, valid)
        if module is not None:
            if module.module_id in self._registry._weights:
                raise RuntimeError("Module identifiers must be unique across the registry")
            self._registry._weights[module.module_id] = frozen_weights
        return module
