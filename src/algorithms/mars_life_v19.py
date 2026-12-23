"""Continuous v17 explorer with explicit resource priorities and local memory."""

from collections import deque
from src.algorithms.mars_open_v17 import Explorer, DELTAS
from src.knowledge.mars_return_v18 import LocalEvidence
from src.skills.mars_life_v19 import Supply, FAMILY, outcome

ARMS = ("multi", "one", "no_prop", "reactive", "passive")
LIMIT = 600


def shift(pos, d):
    dx, dy = DELTAS[d]
    return pos[0] + dx, pos[1] + dy


def adjacent(obs):
    return {d: obs["objects"].get(d, v) for d, v in obs["near"].items()}


def primitive(kind, action, goal):
    return dict(kind=kind, actions=[action], goal=goal)


def approach(obs, d, goal):
    return primitive("orient", "move_" + d, goal) if d != obs["facing"] else None


class Controller:
    def __init__(self, seed, arm):
        if arm not in ARMS:
            raise ValueError(arm)
        self.arm = arm
        self.explorer = Explorer(seed, "one" if arm == "one" else "multi")
        if arm == "no_prop":
            del self.explorer.skills.orders["propulsion"]
        self.supply = Supply(seed)
        self.evidence = LocalEvidence()
        self.memory = {}
        self.planted = {}

    def observe(self, obs):
        self.explorer.observe(obs)
        pos = tuple(obs["pos"])
        self.memory[pos] = obs["here"]
        self.planted.pop(pos, None)
        for d, tile in adjacent(obs).items():
            site = shift(pos, d)
            self.memory[site] = tile
            if tile not in ("plant", "ripe-plant"):
                self.planted.pop(site, None)

    def route(self, obs, goal, t):
        # Find a remembered target by walking on previously observed, traversable ground.
        if self.arm == "reactive":
            return None
        state = self.supply.state(goal)
        if not state.frozen and not state.order:
            return None
        targets = {
            p
            for p, v in self.memory.items()
            if (
                v == "water"
                if goal == "drink"
                else v == "ripe-plant"
                or (v == "plant" and p in self.planted and t - self.planted[p] >= 32)
            )
        }
        if state.frozen and not state.module:
            targets -= state.sites | state.checks
        start = tuple(obs["pos"])
        targets.discard(start)
        for d, v in adjacent(obs).items():
            if v == "plant":
                targets.discard(shift(start, d))
        if not targets:
            return None
        swim = self.explorer.skills.trials.get(("water", "propulsion"))
        can_swim = swim is not None and swim.module is not None
        queue = deque([(start, None)])
        visited = {start}
        while queue:
            pos, first = queue.popleft()
            for d in DELTAS:
                nxt = shift(pos, d)
                if nxt in targets and first:
                    if obs["near"][first] == "water":
                        assert can_swim
                        actions = (
                            ["move_" + first] if first != obs["facing"] else []
                        ) + list(swim.frozen)
                        if len(actions) > LIMIT - t:
                            return None
                        return dict(
                            kind="reuse",
                            tile="water",
                            family="propulsion",
                            program=list(swim.frozen),
                            direction=first,
                            dst=list(shift(start, first)),
                            actions=actions,
                            goal=goal,
                        )
                    return primitive("seek", "move_" + first, goal)
                terrain = self.memory.get(nxt)
                if nxt not in visited and (
                    self.explorer.walk.get(terrain, False)
                    or (can_swim and terrain == "water")
                ):
                    queue.append((nxt, first or d))
                    visited.add(nxt)
        return None

    def care(self, obs, t):
        pos = tuple(obs["pos"])
        inv = obs["inventory"]
        near = adjacent(obs)
        need = []
        if inv["drink"] <= 7:
            need.append((inv["drink"], "drink", "water"))
        if inv["food"] <= 7:
            need.append((inv["food"], "harvest", "ripe-plant"))
        for level, name, target in sorted(need):
            for d, v in near.items():
                if v == target:
                    offer = self.supply.offer(name, shift(pos, d))
                    if offer:
                        return approach(obs, d, name) or offer
            if name == "harvest":
                for d, v in near.items():
                    if v == "cow":
                        return approach(obs, d, "hunt") or primitive(
                            "hunt", "do", "food"
                        )
            if level <= (6 if name == "harvest" else 5):
                step = self.route(obs, name, t)
                if step:
                    return step
        if inv["energy"] <= 7 and LIMIT - t >= 12:
            offer = self.supply.offer("rest", pos)
            if offer:
                return offer
        d = obs["facing"]
        local = sum(abs(x - pos[0]) + abs(y - pos[1]) <= 5 for x, y in self.planted)
        if near[d] == "grass" and local < 3:
            if inv["sapling"] > 0:
                return self.supply.offer("sow", shift(pos, d))
            if inv["food"] <= 8:
                return primitive("seed", "do", "sapling")
        return None

    def decide(self, obs, t):
        assert not obs["sleeping"] and not obs["dead"] and t < LIMIT
        self.observe(obs)
        for d, v in adjacent(obs).items():
            if v in ("zombie", "skeleton"):
                return approach(obs, d, "defense") or primitive(
                    "defense", "do", "threat"
                )
        if self.arm != "passive":
            d = self.care(obs, t)
            if d:
                return d
        return self.evidence.proposal(obs) or self.explorer.decide(obs, LIMIT - t)

    def update(self, t, obs, d, events):
        for e in events:
            self.observe(e["after"])
        after = events[-1]["after"]
        if d.get("family") == FAMILY:
            name = d["tile"]
            success = outcome(name, obs, after)
            module = self.supply.record(d, success)
            if success and name in ("sow", "harvest"):
                self.planted[tuple(d["dst"])] = t + len(events)
            return dict(success=success, registered=module)
        if d["kind"] == "probe":
            self.evidence.record(t + 1, obs, after)
        elif d["kind"] in ("practice", "check", "reuse", "walk", "wait"):
            return self.explorer.update(d, events)
        return {}
