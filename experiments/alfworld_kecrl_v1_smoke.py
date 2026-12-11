"""Bounded CPU replay on one explicitly development-only stock game."""

import argparse
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
from time import perf_counter

from experiments.alfworld_kecrl_v1_gates import OpenProbePlan, SceneSplit, _probe_pair
from src.environments.alfworld_kecrl_adapter_v1 import Atom, InteractionLedger, Truth


PROTOCOL = Path("configs/alfworld_kecrl_v1_protocol_draft.json")
SMOKE_GAME = "train/pick_and_place_simple-AlarmClock-None-Desk-307/trial_T20190907_072303_146844/game.tw-pddl"
PROBE_GAME = "train/pick_heat_then_place_in_recep-Apple-None-CounterTop-5/trial_T20190907_113507_490654/game.tw-pddl"
PROBE_PREFIX = ("go to countertop 1", "take apple 3 from countertop 1", "go to microwave 1", "examine apple 3")
REPLAY = (
    ("go to sidetable 1", Atom("At", ("sidetable 1",))),
    ("take alarmclock 2 from sidetable 1", Atom("Holding", ("alarmclock 2",))),
    ("examine alarmclock 2", None),
    ("go to desk 1", Atom("At", ("desk 1",))),
    ("put alarmclock 2 in desk 1", Atom("In", ("alarmclock 2", "desk 1"))),
)


def run(episodes):
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise RuntimeError("this smoke requires explicit CPU-only visibility")
    if type(episodes) is not int or not 1 <= episodes <= 80:
        raise ValueError("smoke is bounded to 1–80 measured episodes")
    protocol = json.loads(PROTOCOL.read_text())
    corpus = protocol["corpus"]
    split = SceneSplit(corpus["floorplans"], {task["family"] for task in protocol["tasks"]})
    plan = OpenProbePlan(PROBE_GAME, PROBE_PREFIX, "apple 3", "microwave 1", "heat")
    ledger = InteractionLedger((episodes + 1) * len(REPLAY) + plan.maximum_cost)
    open_episode = split.factory(corpus["root"], ledger, allowed_roles={"development"}, episode_limit=16)
    initial = perf_counter()
    adapter = open_episode(SMOKE_GAME, "development", "reuse")
    load_seconds = perf_counter() - initial

    def replay(episode):
        obs = adapter.reset(f"smoke-{episode}")
        if (obs.detect(Atom("Holding", ("alarmclock 2",))) is not Truth.UNKNOWN
                or obs.detect(Atom("In", ("alarmclock 2", "desk 1"))) is not Truth.UNKNOWN):
            raise AssertionError("reset leaked an unobserved object fact")
        steps_seconds = 0.0
        for index, (command, expected) in enumerate(REPLAY, start=1):
            started = perf_counter()
            result = adapter.step(command)
            steps_seconds += perf_counter() - started
            obs = result.observation
            if expected is not None and obs.detect(expected) is not Truth.TRUE:
                raise AssertionError(f"{command!r} lacked public witness: {obs.text!r}")
            if result.truncated or result.terminated != (index == len(REPLAY)):
                raise AssertionError(f"unexpected episode boundary at {command!r}: {obs.text!r}")
        if result.reward != 1:
            raise AssertionError("native game goal was not achieved")
        return steps_seconds

    try:
        replay(0)
        initial = perf_counter()
        steps_seconds = sum(replay(episode) for episode in range(1, episodes + 1))
        elapsed = perf_counter() - initial
    finally:
        adapter.close()
    probe = _probe_pair(open_episode, ledger, plan, "development")
    if not probe.counterexample:
        raise AssertionError("native open/closed contrast did not reproduce the expected public witness")
    steps = episodes * len(REPLAY)
    return dict(status="development_smoke_not_research", backend=corpus["backend"], game=SMOKE_GAME,
                replay=[command for command, _ in REPLAY], warmup_episodes=1, measured_episodes=episodes,
                measured_steps=steps, native_successes=episodes, seconds_with_reset=elapsed,
                seconds_step_only=steps_seconds, steps_per_second_with_reset=steps / elapsed,
                steps_per_second_step_only=steps / steps_seconds, load_seconds=load_seconds, ledger=ledger.snapshot(),
                native_development_probe=dict(game=PROBE_GAME, recipe=list(PROBE_PREFIX), cost=probe.cost,
                                              common_setup=f"open {plan.appliance}", control="inventory", contrast=f"close {plan.appliance}",
                                              control_witness=probe.control_witness, counterexample=probe.counterexample,
                                              public_transcript_sha256=probe.receipt, entered_knowledge_bank=False),
                cpu_affinity_count=len(os.sched_getaffinity(0)), python=platform.python_version(),
                platform=platform.platform(), dependencies={name: version(name) for name in ("alfworld", "textworld", "fast-downward-textworld")})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=int, default=40)
    parser.add_argument("--write-result", action="store_true")
    options = parser.parse_args()
    summary = run(options.episodes)
    encoded = json.dumps(summary, indent=2) + "\n"
    if options.write_result:
        destination = Path("results/alfworld-kecrl-v1")
        destination.mkdir(parents=True, exist_ok=True)
        with (destination / "smoke-2026-12-11-open-contrast.json").open("x") as output:
            output.write(encoded)
    print(encoded, end="")
