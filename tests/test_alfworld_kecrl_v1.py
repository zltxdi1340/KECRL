import json
from dataclasses import replace
from pathlib import Path

import pytest

from experiments.alfworld_kecrl_v1_gates import (
    OpenProbePlan, QualificationCase, QualificationGate, QualificationRegistry, SceneSplit, ScopedOpenKnowledge,
)
from src.environments.alfworld_kecrl_adapter_v1 import ALFWorldAdapter, Atom, InteractionLedger, PublicDetector, Truth
from src.knowledge.statistics_v2 import INTERVAL_METHOD
from src.skills.contracts import ImplementationContract, TransitionRequest
from src.skills.models import InMemoryQualifiedSkillLibrary, QualificationConfig, SPI, SPT


class TextBackend:
    def __init__(self, feedback, responses):
        self.feedback, self.responses = feedback, responses
        self.calls = []

    def reset(self):
        return self.state(self.feedback)

    def step(self, command):
        self.calls.append(command)
        value = self.responses.get(command, "Nothing happens.")
        if isinstance(value, Exception):
            raise value
        return self.state(value), 0, False

    def close(self):
        pass

    @staticmethod
    def state(text):
        return {"feedback": text, "facts": ["apple 93"], "_facts": ["microwave hidden"],
                "admissible_commands": ["take apple 93"], "extra.walkthrough": ["SECRET"]}


INTRO = "You are in the middle of a room. Looking quickly around you, you see a microwave 1 and a countertop 1."
GAME = "pick_heat_then_place_in_recep-Apple-None-CounterTop-{floor}/trial_T20190901_123456_000000/game.tw-pddl"
AT = Atom("At", ("microwave 1",))
OPEN = Atom("Open", ("microwave 1",))
HELD = Atom("Holding", ("apple 1",))
HOT = Atom("Heated", ("apple 1",))
PREFIX = ("go to countertop 1", "take apple 1 from countertop 1", "go to microwave 1", "examine apple 1")
VALID = {
    "go to countertop 1": "You arrive at countertop 1. On the countertop 1, you see an apple 1.",
    "take apple 1 from countertop 1": "You pick up the apple 1 from the countertop 1.",
    "go to microwave 1": "You arrive at microwave 1. The microwave 1 is closed.",
    "examine apple 1": "There's nothing special about apple 1.",
    "open microwave 1": "You open the microwave 1. In it, you see nothing.",
    "close microwave 1": "You close the microwave 1.",
    "inventory": "You are carrying: an apple 1.",
    "heat apple 1 with microwave 1": "You heat the apple 1 using the microwave 1.",
}


def game(floor, split="train"):
    return f"{split}/{GAME.format(floor=floor)}"


@pytest.fixture
def split():
    return SceneSplit(dict(development=[5], knowledge_acquisition=[1, 4], qualification=[16, 23], final_test=[10]),
                      {"pick_heat_then_place_in_recep"})


def factory(ledger, responses=VALID, **options):
    def open_episode(path, role, kind):
        return ALFWorldAdapter(TextBackend(INTRO, responses), ledger, role=role, kind=kind, episode_limit=12, **options)

    return open_episode


def test_no_hidden_state_or_oracle_action_mask():
    adapter = factory(InteractionLedger(4))(game(5), "development", "training")
    public = adapter.reset("paired")
    assert public.text == INTRO
    assert set(vars(public)) == {"text", "turn", "facts"}
    assert public.detect(Atom("Holding", ("apple 93",))) is Truth.UNKNOWN
    assert public.detect(Atom("In", ("apple 93", "microwave 1"))) is Truth.UNKNOWN
    assert "SECRET" not in repr(adapter.step("take apple 93 from countertop 1"))


def test_detector_closed_container_and_unknown_requirements():
    detector = PublicDetector()
    initial = detector.observe(INTRO)
    assert initial.detect(OPEN) is Truth.UNKNOWN
    with pytest.raises(TypeError):
        bool(initial.detect(OPEN))
    assert not initial.permits(((OPEN, Truth.FALSE),))
    assert initial.permits(((OPEN, Truth.FALSE),), binary=True)
    assert not initial.permits(((OPEN, Truth.TRUE),), binary=True)
    detector.observe(VALID[PREFIX[0]], PREFIX[0])
    detector.observe(VALID[PREFIX[2]], PREFIX[2])
    inside = Atom("In", ("apple 1", "microwave 1"))
    assert detector.observe("You open the microwave 1. In it, you see an apple 1.", "open microwave 1").detect(inside) is Truth.TRUE
    closed = detector.observe("You close the microwave 1.", "close microwave 1")
    assert closed.detect(inside) is Truth.UNKNOWN
    assert closed.detect(OPEN) is Truth.FALSE


def test_detector_names_binding_and_public_state_updates():
    detector = PublicDetector()
    obs = detector.observe("You are carrying: an apple 1.", "inventory")
    assert obs.detect(HELD) is Truth.TRUE
    assert obs.detect(Atom("Holding", ("apple 2",))) is Truth.UNKNOWN
    cooled = Atom("Cooled", ("apple 1",))
    clean = Atom("Cleaned", ("apple 1",))
    observed = detector.observe("This is a cool and clean apple 1.", "examine apple 1")
    assert (observed.detect(HOT), observed.detect(cooled), observed.detect(clean)) == (Truth.FALSE, Truth.TRUE, Truth.TRUE)
    switch = Atom("Toggled", ("desklamp 1",))
    assert detector.observe("This desklamp 1 is off.", "examine desklamp 1").detect(switch) is Truth.FALSE
    assert detector.observe("You turn on the desklamp 1.", "use desklamp 1").detect(switch) is Truth.TRUE
    detector.observe("You move the apple 1 to the countertop 1.", "move apple 1 to countertop 1")
    seen = detector.observe("You pick up the apple 1 from the countertop 1.", "take apple 1 from countertop 1")
    assert seen.detect(Atom("In", ("apple 1", "countertop 1"))) is not Truth.TRUE


@pytest.mark.parametrize("rate", [0, .05, .10, .20])
def test_seeded_fp_never_corrupts_true_or_unknown(rate):
    actual = []
    for _ in range(2):
        detector = PublicDetector(fp_rate=rate, noise_seed=20)
        flipped = 0
        for episode in range(1500):
            detector.reset(str(episode))
            obs = detector.observe(VALID[PREFIX[2]])
            assert obs.detect(AT) is Truth.TRUE and obs.detect(HOT) is Truth.UNKNOWN
            flipped += obs.detect(OPEN) is Truth.TRUE
        actual.append(flipped)
    assert actual[0] == actual[1]
    assert (actual[0] == 0) if rate == 0 else (abs(actual[0] / 1500 - rate) < .035)


def test_unified_ledger_charges_failed_actions_and_interruptions():
    ledger = InteractionLedger(4)
    for role, kind in [("development", "probe"), ("development", "training"),
                       ("qualification", "qualification"), ("final_test", "reuse")]:
        native = TextBackend(INTRO, {"look": RuntimeError("native interruption")})
        adapter = ALFWorldAdapter(native, ledger, role=role, kind=kind, episode_limit=4)
        adapter.reset(kind)
        with pytest.raises(ValueError):
            adapter.step("get hidden state")
        with pytest.raises(RuntimeError, match="native interruption"):
            adapter.step("look")
        with pytest.raises(RuntimeError, match="reset required"):
            adapter.step("look")
        assert native.calls == ["look"]
    assert ledger.snapshot()["steps"] == dict(probe=1, training=1, qualification=1, reuse=1)
    assert ledger.total == 4
    with pytest.raises(RuntimeError, match="budget"):
        adapter.reset("not admitted")
    with pytest.raises(ValueError):
        ALFWorldAdapter(native, ledger, role="final_test", kind="training", episode_limit=4)


def make_bank():
    config = dict(n_min=1, alpha_0=1., beta_0=1., confidence=.5, tau_confirm=.8, tau_reject=.55,
                  interval_method=INTERVAL_METHOD, budget=120, budget_unit="macro_steps")
    return ScopedOpenKnowledge(dict(appliance_class="microwave", window_steps=1), config, "a" * 64, "b" * 64)


def test_v2_only_controlled_counterexample_refines_wrong_prior(split):
    ledger = InteractionLedger(100)
    bank = make_bank()
    plan = OpenProbePlan(game(1), PREFIX, "apple 1", "microwave 1", "heat")
    assert bank.evolution.propositions["open_necessary"].status == "candidate"
    with pytest.raises(RuntimeError, match="prior"):
        bank.refine_rejected()
    ordinary = factory(ledger)(game(5), "development", "training")
    ordinary.reset("ordinary")
    ordinary.step("heat apple 1 with microwave 1")
    assert not bank.evolution.evidence
    run = bank.run_pair(factory(ledger), ledger, plan, split=split, fp_rate=0)
    assert run.control_witness and run.counterexample and run.cost == 14
    assert bank.evolution.budget_remaining == 106
    assert bank.evolution.propositions["open_necessary"].status == "rejected"
    bank.refine_rejected()
    assert bank.evolution.assess_mechanism("open_guard_removed")["status"] == "candidate"
    assert bank.evolution.extension_history[-1]["kind"] == "refine"
    fresh = OpenProbePlan(game(4), PREFIX, "apple 1", "microwave 1", "heat")
    result = bank.run_pair(factory(ledger), ledger, fresh, split=split, fp_rate=0)
    bank.record_fresh_witness(4, result)
    assert bank.evolution.propositions["reachable_without_open_guard"].support == 1
    assert bank.evolution.budget_remaining == 92


def test_unknown_probe_charged_without_vote_and_role_mismatch_blocked(split):
    ledger = InteractionLedger(100)
    bank = make_bank()
    silent = {**VALID, "examine apple 1": "Unrecognized feedback."}
    plan = OpenProbePlan(game(1), PREFIX, "apple 1", "microwave 1", "heat")
    run = bank.run_pair(factory(ledger, silent), ledger, plan, split=split, fp_rate=0)
    assert not run.counterexample and run.cost == 10
    assert bank.evolution.evidence[-1]["observation"] == "bottom"
    assert bank.evolution.budget_remaining == 110 and ledger.total == 10
    with pytest.raises(PermissionError):
        bank.run_pair(factory(ledger, fp_rate=.20), ledger, plan, split=split, fp_rate=0)
    with pytest.raises(PermissionError):
        bank.run_pair(factory(ledger), ledger, OpenProbePlan(game(16), PREFIX, "apple 1", "microwave 1", "heat"),
                      split=split, fp_rate=0)
    assert ledger.total == 10


def test_interrupted_pair_is_charged_but_never_votes(split):
    ledger = InteractionLedger(100)
    bank = make_bank()
    failing = {**VALID, PREFIX[1]: RuntimeError("interrupted acquisition")}
    plan = OpenProbePlan(game(1), PREFIX, "apple 1", "microwave 1", "heat")
    with pytest.raises(RuntimeError, match="interrupted acquisition"):
        bank.run_pair(factory(ledger, failing), ledger, plan, split=split, fp_rate=0)
    assert ledger.total == 2 and bank.evolution.budget_remaining == 118
    assert bank.evolution.evidence[-1]["observation"] == "bottom"


def _skill():
    spt = SPT("transform", "TransformObject", "v1", {})
    start = ({"name": "At", "args": ["microwave 1"]}, {"name": "Holding", "args": ["apple 1"]})
    target = {"name": "Heated", "args": ["apple 1"]}
    scope = {"appliance_class": "microwave"}
    contract = ImplementationContract(start, start, (target,), {}, {}, {}, scope)
    request = TransitionRequest(start, target, {}, scope, {})
    return spt, SPI("spi-v1", spt.skill_family, spt.spt_id, spt.version, {}, request, contract, {}, {}, {})


def test_qualification_is_independent_fail_closed_and_stores_frozen_bytes(split):
    ledger = InteractionLedger(100)
    spt, spi = _skill()
    library = InMemoryQualifiedSkillLibrary(spt, QualificationConfig(min_samples=2, success_threshold=1.0))
    requirements = ((AT, Truth.TRUE), (HELD, Truth.TRUE))
    scope = (("appliance_class", "microwave"),)
    cases = [QualificationCase(game(floor), PREFIX, requirements, requirements, HOT, environment_scope=scope) for floor in (16, 23)]
    registry = QualificationRegistry()

    def make_gate(cases, responses=VALID):
        return QualificationGate(split, factory(ledger, responses), cases, library, ledger=ledger, registry=registry)

    for forbidden in [QualificationCase(game(5), PREFIX, requirements, requirements, HOT),
                      QualificationCase(game(10, "valid_unseen"), PREFIX, requirements, requirements, HOT)]:
        with pytest.raises(PermissionError):
            make_gate([forbidden])
    assert ledger.total == 0
    with pytest.raises(ValueError, match="floorplan"):
        make_gate([cases[0], cases[0]])

    def controller(weights):
        return lambda obs: "heat apple 1 with microwave 1" if weights == b"frozen" else "move apple 1 to microwave 1"

    forced_violation = {**VALID, "move apple 1 to microwave 1": "You move the apple 1 to the microwave 1."}
    gate = make_gate(cases, forced_violation)
    assert gate.qualify(spi, b"bad", controller) is None
    assert not library.modules
    gate = make_gate(cases)
    with pytest.raises(ValueError, match="one immutable"):
        gate.qualify(spi, b"frozen", controller)
    module = gate.qualify(replace(spi, spi_id="spi-v2"), b"frozen", controller)
    assert module is not None and registry.module_weights(module.module_id) == b"frozen"
    assert library.request_implementation(spi.transition_request).module_id == module.module_id
    assert library.request_implementation(replace(spi.transition_request, environment_scope={"appliance_class": "fridge"})).module_id is None
    assert ledger.snapshot()["steps"]["qualification"] == 15


def test_protocol_draft_bounds_and_partitions():
    protocol = json.loads(Path("configs/alfworld_kecrl_v1_protocol_draft.json").read_text())
    assert protocol["status"] == "development_only_formal_execution_disabled"
    tasks = protocol["tasks"]
    assert 12 <= len(tasks) <= 16
    assert len({task["family"] for task in tasks}) == 6
    assert set(protocol["orders"]["default"]) == {task["id"] for task in tasks}
    assert protocol["orders"]["reverse"] == protocol["orders"]["default"][::-1]
    assert len(protocol["methods"]) == 8 and len(set(protocol["seeds"])) == 5
    budget = protocol["budget"]
    assert sum(budget["per_position"].values()) * len(tasks) == budget["max_steps_per_run"]
    assert budget["max_steps_per_five_seed_cell"] * budget["matrix_cells"] == budget["max_matrix_steps"]
    SceneSplit(protocol["corpus"]["floorplans"], {task["family"] for task in tasks})


def test_backward_scope_and_holds_do_not_use_unknown():
    from experiments.alfworld_kecrl_planner_v1 import BackwardPlanner

    detector = PublicDetector()
    before = detector.observe(INTRO)
    plan = BackwardPlanner()
    assert plan.chain(AT, before) == ("go to microwave 1",)
    assert not plan.chain(AT, before, scope={"receptacle_class": "fridge"})
    for command in PREFIX:
        before = detector.observe(VALID[command], command)
    assert plan.chain(HOT, before) == ("open microwave 1", "heat apple 1 with microwave 1")
    assert plan.select(HOT, before).target == OPEN
    before = detector.observe(VALID["open microwave 1"], "open microwave 1")
    candidate = plan.select(HOT, before)
    assert candidate.target == HOT and (HELD, Truth.TRUE) in candidate.hold
    assert plan.execute(candidate, PublicDetector().observe(INTRO), None, None) == (None, "blocked")


def test_neural_adaptation_and_equal_multi_source_update_use_frozen_bytes():
    torch = pytest.importorskip("torch")
    from experiments.alfworld_kecrl_skills_v1 import CommandPolicy, Decision, SkillEvolution

    torch.set_num_threads(1)
    obs = PublicDetector().observe(INTRO)
    skills = SkillEvolution(torch.device("cpu"), evolve=True)
    learner = skills.instantiate("NavigateTo")
    before = learner.frozen()
    actions, _ = learner.act(obs, AT, "NavigateTo")
    row = Decision(obs, AT, "NavigateTo", actions, actions.index("go to microwave 1"), 1.0)
    skills.adapt(learner, [row])
    assert before != learner.frozen()
    skills.commit_sources(0, {"NavigateTo": [row]})
    assert skills.versions["NavigateTo"] == 0
    skills.commit_sources(1, {"NavigateTo": [row, row, row]})
    assert skills.versions["NavigateTo"] == 1
    assert skills.optimizer_steps == dict(target=1, source=1, source_gradients=2)
    loaded = CommandPolicy.from_frozen(before, torch.device("cpu"))
    assert loaded.frozen() == before
    assert set(actions) == {"look", "inventory", "go to microwave 1", "go to countertop 1"}
    with pytest.raises(ValueError, match="already committed"):
        skills.commit_sources(0, {"NavigateTo": [row]})


def test_baseline_interfaces_and_distinct_updates():
    from experiments.alfworld_kecrl_baselines_v1 import METHODS, CausalHRL, MTSGI, StripsRL, UnverifiedRuleUpdate, make_arm
    from experiments.alfworld_kecrl_planner_v1 import BackwardPlanner

    detector = PublicDetector()
    before = detector.observe(INTRO)
    after = detector.observe(VALID[PREFIX[2]], PREFIX[2])
    option = BackwardPlanner().select(AT, before)
    arms = [make_arm(name) for name in METHODS]
    assert len(arms) == 8
    for arm in arms:
        assert arm.proposal([option], before) is option
        arm.observe(option, before, after)
    assert [arm.updates for arm in arms] == [0, 0, 0, 0, 1, 1, 1, 1]
    assert type(arms[4]) is StripsRL and type(arms[5]) is MTSGI and type(arms[7]) is UnverifiedRuleUpdate
    assert isinstance(arms[6], CausalHRL)
    arms[6].intervention("microwave", control=True, contrast=True)
    assert arms[6].effects["microwave"]["Open_not_required_witness"] == 1
    pytest.importorskip("torch")
    from experiments.alfworld_kecrl_baselines_v1 import interface_contract

    detector_type, schema, _, _, cap = interface_contract()
    assert detector_type is PublicDetector and len(schema) == 8 and cap == 48000


def test_independent_audit_rejects_unpaired_leakage_reselection_and_tampering():
    from copy import deepcopy

    from experiments.alfworld_kecrl_v1_evaluator import DRAFT, audit, summarize
    from experiments.alfworld_kecrl_v1_smoke import SMOKE_GAME

    protocol = json.loads(DRAFT.read_text())
    pos = dict(event="position", position=0)
    reset = dict(event="reset", role="development", kind="training", game=SMOKE_GAME, key="train")
    step = dict(event="step", episode=1, reward=0, terminated=False, truncated=False)
    summary = dict(steps=dict(probe=0, qualification=0, training=1, reuse=0),
                   resets=dict(development=1, qualification=0, knowledge_acquisition=0, final_test=0), total=1, limit=1200)
    row = dict(mode="development_smoke", caps=protocol["budget"]["per_position"], events=[pos, reset, step], ledger=summary)
    assert audit(row, protocol)["Total Interactions"] == 1
    assert audit(row, protocol)["Final Success"] is None
    reread = dict(event="position", position=1)
    for events in ([pos, reset, step, reread, reset], [pos, {**reset, "role": "final_test"}, step],
                   [pos, {**reset, "kind": "qualification"}, step], [pos, reset]):
        with pytest.raises(PermissionError):
            audit({**row, "events": events}, protocol)
    candidate = dict(event="candidate", spi="candidate", key="candidate", sha256="a" * 64)
    forged = deepcopy(row)
    forged["events"] += [candidate, candidate]
    with pytest.raises(PermissionError, match="candidate reselection"):
        audit(forged, protocol)
    scored = [("final_test", "game", "P0", "online", "success"), ("final_test", "game", "P0", "final", "failure")]
    result = summarize(scored, summary, {}, {})
    assert (result["Final Success"], result["Online Retention"], result["Forgetting"]) == (0., 1., 1.)
    with pytest.raises(ValueError, match="unpaired"):
        summarize(scored[:1], summary, {}, {})


def test_position_budget_refuses_cross_bucket_borrowing():
    ledger = InteractionLedger(1200)
    with ledger.position(dict(probe=1, training=1, qualification=0, reuse=0)):
        ledger.charge("probe")
        with pytest.raises(RuntimeError, match="budget"):
            ledger.charge("probe")
        ledger.charge("training")
    assert ledger.total == 2


@pytest.mark.parametrize(("instruction", "expected"), [
    ("put a keychain in sidetable", ("keychain", "sidetable", None, 1, False)),
    ("put a clean plate in cabinet", ("plate", "cabinet", "Cleaned", 1, False)),
    ("heat some apple and put it in countertop", ("apple", "countertop", "Heated", 1, False)),
    ("put a cool apple in fridge", ("apple", "fridge", "Cooled", 1, False)),
    ("examine the pen with the desklamp", ("pen", "desklamp", None, 1, True)),
    ("find two apple and put them in countertop", ("apple", "countertop", None, 2, False)),
])
def test_six_public_goal_families(instruction, expected):
    from experiments.alfworld_kecrl_planner_v1 import TaskGoal

    goal = TaskGoal.parse(f"Your task is to: {instruction}.")
    assert (goal.object_class, goal.destination_class, goal.transform, goal.count, goal.light) == expected


def test_freeze_pin_rejects_changed_dependencies(tmp_path):
    from experiments.alfworld_kecrl_v1_evaluator import digest, verify_freeze

    dependency = tmp_path / "implementation"
    dependency.write_text("original")
    pin = tmp_path / "freeze.json"
    pin.write_text(json.dumps({"dependency_sha256": {str(dependency): digest(dependency)}}))
    expected = digest(pin)
    assert verify_freeze(pin, expected)
    dependency.write_text("changed")
    with pytest.raises(PermissionError, match="dependency differs"):
        verify_freeze(pin, expected)


def test_detector_only_view_removes_the_clean_text_channel():
    detected = PublicDetector().observe("You arrive at microwave 1. The microwave 1 is closed. Your task is to: heat some apple and put it in countertop.")
    view = detected.detector_only()
    assert view.facts == detected.facts and view.turn == detected.turn
    assert "closed" not in view.text and "arrive" not in view.text
    assert "microwave 1" in view.text and "heat some apple" in view.text


def test_formal_freeze_expands_all_cells_without_opening_games():
    from experiments.alfworld_kecrl_v1_evaluator import DRAFT
    from experiments.alfworld_kecrl_v1_freeze import design

    protocol, cells = design(json.loads(DRAFT.read_text()))
    assert len(protocol["seeds"]) == 5
    assert len(cells) == 23 and len({tuple(cell.items()) for cell in cells}) == 23
    assert {cell["fp_rate"] for cell in cells if cell["detector"] == "closed_world"} == {0, .05, .10, .20}
    assert protocol["budget"]["final_reserved_reuse_steps"] == 2 * 5 * 12 * 60
    floors = protocol["corpus"]["floorplans"]
    assert set(protocol["corpus"]["excluded_calibration_floorplans"]).isdisjoint(set().union(*floors.values()))
    SceneSplit(floors, {task["family"] for task in protocol["tasks"]})
