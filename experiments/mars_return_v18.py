"""Fresh paired development lives. No scoring labels in the action loop."""

from hashlib import sha256
from pathlib import Path
import json, os, platform, random, sys, time
import numpy as np

from src.algorithms.mars_open_v17 import Explorer
from src.knowledge.mars_return_v18 import LocalEvidence

ROOTS = 48
LIMIT = 240
ARMS = ("multi", "locked", "no_prop", "one", "eager", "no_gain")


def seeds(i):
    if i not in range(ROOTS) and i != -1:
        raise ValueError(i)
    return 1900020000 + i, 740001 + i


class Life:
    def __init__(self, seed, arm):
        assert arm in ARMS
        self.explorer = Explorer(
            seed, arm if arm in ("one", "eager", "no_gain") else "multi"
        )
        self.arm = arm
        self.evidence = LocalEvidence()
        self.gate = None
        self.disabled = set()
        if arm == "no_prop":
            del self.explorer.skills.orders["propulsion"]

    def choose(self, obs, t):
        self.explorer.observe(obs)
        probe = self.evidence.proposal(obs)
        if probe:
            return probe
        # Only the navigation choice is filtered. Observations and probes are identical.
        if self.disabled:
            obs = dict(
                obs,
                near={
                    d: ("occupied" if v in self.disabled else v)
                    for d, v in obs["near"].items()
                },
            )
        return self.explorer.decide(obs, LIMIT - t)

    def update(self, t, before, d, events):
        if d["kind"] == "probe":
            assert len(events) == 1 and events[0]["action"] == "do"
            self.evidence.record(t + 1, before, events[0]["after"])
            return {}
        result = self.explorer.update(d, events)
        if result["registered"] and d["family"] == "propulsion":
            assert self.gate is None
            self.gate = t + len(events)
            if self.arm == "locked":
                self.disabled.add(d["tile"])
        return result


def run(root, i, mode):
    from src.environments.mars_open_v17b import StableOpenMars
    from src.environments.mars_open_v17 import SOURCE

    assert (
        __debug__ and os.environ["PYTHONHASHSEED"] == "0" and mode in ("run", "replay")
    )
    ws, seed = seeds(i)
    dest = root / mode / str(i)
    dest.mkdir()
    maps = set()
    for arm in ARMS:
        start = time.perf_counter()
        random.seed(ws)
        np.random.seed(ws)
        env = StableOpenMars(dest / arm, ws, LIMIT, True)
        maps.add(env.initial)
        assert len(maps) == 1
        obs = env.observation()
        if mode == "replay":
            trace = json.loads((root / "run" / str(i) / arm / "life.json").read_text())
            assert obs == trace["initial"] and trace["map_sha"] == env.initial
            for row in trace["records"]:
                for event in row["events"]:
                    actual = env.act(event["action"])
                    assert actual == event["after"]
            assert env.done and env.steps == trace["steps"]
            print("MATCH", i, arm, env.steps, flush=True)
            continue
        agent = Life(seed, arm)
        trace = dict(
            version="v18",
            index=i,
            arm=arm,
            world_seed=ws,
            agent_seed=seed,
            limit=LIMIT,
            initial=obs,
            map_sha=env.initial,
            config_sha=sha256(SOURCE.read_bytes()).hexdigest(),
            python=platform.python_version(),
            numpy=np.__version__,
            device="cpu",
            records=[],
        )
        while not env.done:
            t = env.steps
            before = obs
            d = agent.choose(obs, t)
            events = []
            for action in d["actions"]:
                obs = env.act(action)
                events.append(dict(action=action, after=obs))
                if env.done:
                    break
            result = agent.update(t, before, d, events)
            trace["records"].append(
                dict(t=t, decision=d, events=events, outcome=result)
            )
        assert env.steps == LIMIT or obs["dead"]
        trace.update(
            steps=env.steps,
            gate=agent.gate,
            predictions=agent.evidence.predictions(),
            wall_seconds=time.perf_counter() - start,
        )
        with (dest / arm / "life.json").open("x") as f:
            json.dump(trace, f, allow_nan=False)
        print(i, arm, env.steps, agent.gate, flush=True)


if __name__ == "__main__":
    run(Path(sys.argv[1]), int(sys.argv[3]), sys.argv[2])
