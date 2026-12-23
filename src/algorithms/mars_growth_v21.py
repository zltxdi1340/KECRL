"""Anonymous tabular learner. No Mars constants, object labels, or named vital fields."""

from collections import Counter
import random, json
from hashlib import sha256
from src.skills.mars_growth_v21 import Effects

DELTAS = ((1, 0), (0, 1), (-1, 0), (0, -1))
ANY = -1


def face(o):
    return o["adjacent"][o["facing"]]


def shift(pos, i):
    return tuple(a + b for a, b in zip(pos, DELTAS[i]))


def more(start, d, events):
    end = events[-1]
    if end["busy"]:
        return True
    if any(e["busy"] for e in events) or len(events) >= d.get("span", 1):
        return False
    return (
        face(start) == face(end)
        and end["facing"] == start["facing"]
        and tuple(end["pos"]) == tuple(start["pos"])
        and not any(x > y for x, y in zip(end["values"], start["values"]))
    )


class Memory:
    def __init__(self):
        self.fx = Effects()
        self.peak = []
        self.minimum = []
        self.ends = []
        self.terminal_index = None
        self.drops = Counter()
        self.tried = Counter()
        self.context = Counter()
        self.turn = {}
        self.move = Counter()
        self.attempt = Counter()
        self.interactions = Counter()
        self.cost = Counter()
        self.exposures = Counter()
        self.harm = Counter()
        self.level_count = Counter()
        self.level_harm = Counter()
        self.total = 0
        self.loss = 0

    def digest(self):
        state = {
            k: sorted(v.items()) if isinstance(v, dict) else v
            for k, v in vars(self).items()
            if k != "fx"
        }
        state["trials"] = self.fx.history
        return sha256(json.dumps(state, sort_keys=True).encode()).hexdigest()

    def read(self, o):
        values = o["values"]
        if not self.peak:
            self.peak = list(values)
            self.minimum = list(values)
        for k, x in enumerate(values):
            self.peak[k] = max(x, self.peak[k])
            if not o["terminal"]:
                self.minimum[k] = min(x, self.minimum[k])
        if o["terminal"]:
            self.ends.append(list(values))
        candidates = [
            k
            for k, v in enumerate(self.minimum)
            if self.ends and all(end[k] < v for end in self.ends)
        ]
        self.terminal_index = candidates[0] if len(candidates) == 1 else None

    def risk(self, tile):
        n = self.exposures[tile]
        return max(
            0.0, (self.harm[tile] - n * self.loss / max(1, self.total)) / (n + 6)
        )

    def shortage(self, k, x):
        # Empirical excess frequency of a subsequent decrease in the terminal-associated channel.
        n = self.level_count[k, x]
        return max(
            0.0, (self.level_harm[k, x] - n * self.loss / max(1, self.total)) / (n + 12)
        )

    def observe_step(self, o, nxt):
        h = self.terminal_index
        hit = h is not None and nxt["values"][h] < o["values"][h]
        if h is not None:
            self.total += 1
            self.loss += hit
            for tile in set(o["adjacent"]):
                self.exposures[tile] += 1
                self.harm[tile] += hit
            for pair in enumerate(o["values"]):
                self.level_count[pair] += 1
                self.level_harm[pair] += hit
        for k, x in enumerate(o["values"]):
            if nxt["values"][k] < x:
                self.drops[k] += 1
        self.read(nxt)


class Learner:
    def __init__(self, memory, life, seed, actions, risk=True):
        self.m = memory
        self.life = life
        self.rng = random.Random(seed)
        self.actions = tuple(actions)
        self.use_risk = risk
        self.visits = Counter()
        self.local = Counter()

    def choose(self, o):
        assert not o["busy"] and not o["terminal"]
        m = self.m
        pos = tuple(o["pos"])
        self.visits[pos] += 1
        r = self.rng
        # No decoded actions. Explore every symbol, then learn which of them turn/move.
        fresh = [a for a in self.actions if not m.tried[a]]
        if fresh:
            return dict(mode="sample", a=r.choice(fresh))
        risk = [m.risk(v) if self.use_risk else 0.0 for v in o["adjacent"]]
        moves = []
        for i, a in sorted(m.turn.items()):
            dst = shift(pos, i)
            tile = o["adjacent"][i]
            p = (1 + m.move[tile]) / (2 + m.attempt[tile])
            priority = (0.3 + 0.7 / (1 + self.visits[dst])) * p
            avoid = risk[(i + 2) % 4] - risk[i]
            moves.append((priority, avoid, p, i, a))
        if moves and max(risk) > 0.075 and r.random() < 0.9:
            best = max(
                moves, key=lambda z: z[2] * (z[1] + 0.03 * z[0]) + r.random() * 0.002
            )
            return dict(mode="avoid", a=best[4])
        options = []
        for s in m.fx.eligible(self.life):
            k = s["k"]
            x = o["values"][k]
            if x >= m.peak[k] or not m.drops[k] or not o["values"][k] < self.initial[k]:
                continue
            token = s["token"]
            if token != ANY and token not in o["adjacent"]:
                continue
            if token != ANY and face(o) != token:
                # Only turn toward a context that has previously obstructed motion.
                i = o["adjacent"].index(token)
                if i not in m.turn or m.attempt[token] <= m.move[token]:
                    continue
                d = dict(mode="orient", a=m.turn[i], k=k, token=token)
            else:
                d = dict(
                    mode="reuse" if s["module"] else "check",
                    a=s["action"],
                    span=s["span"],
                    spi=s["spi"],
                    k=k,
                    token=token,
                )
            gap = (self.initial[k] - x) / self.initial[k]
            extra = m.shortage(k, x) if self.use_risk else 0.0
            value = (gap + 3 * extra) / (
                1 + 0.04 * m.cost[s["action"]] / m.tried[s["action"]]
            )
            if self.local[pos, d["a"]] < 3:
                options.append((value, d))
        if options and r.random() < 0.85:
            return max(options, key=lambda z: z[0])[1]
        token = face(o)
        # Transfer evidence about which stationary actions change *any* observed value.
        nonmoves = [a for a in self.actions if a not in m.turn.values()]
        # Transfer a promising action to under-tested symbols. A short bout
        # stops on the first increase, displacement or context change.
        if nonmoves:
            best = max(nonmoves, key=lambda a: m.interactions[a] / (3 + m.tried[a]))
            if m.interactions[best] >= 2:
                if m.context[token, best] < 4 and self.local[pos, best] < 2:
                    return dict(mode="burst", a=best, span=4)
                for i, target in enumerate(o["adjacent"]):
                    if (
                        target != token
                        and i in m.turn
                        and m.context[target, best] < 4
                        and self.local[pos, m.turn[i]] < 2
                    ):
                        return dict(mode="scan", a=m.turn[i])
        if nonmoves and (not moves or r.random() < 0.32):

            def priority(a):
                novelty = 1 / (1 + m.context[token, a]) ** 0.5
                change = m.interactions[a] / (m.tried[a] + 3)
                return (novelty + 4 * change + r.random() * 0.22) / (
                    1 + self.local[pos, a]
                )

            return dict(mode="probe", a=max(nonmoves, key=priority))
        if not moves or (len(m.turn) < 4 and r.random() < 0.25):
            return dict(mode="sample", a=r.choice(self.actions))
        return dict(
            mode="move", a=max(moves, key=lambda z: z[0] + r.random() * 0.22)[4]
        )

    def start(self, o):
        self.initial = tuple(o["values"])
        self.m.read(o)

    def learn(self, o, d, events):
        m = self.m
        a = d["a"]
        pos = tuple(o["pos"])
        self.local[pos, a] += 1
        m.tried[a] += 1
        m.cost[a] += len(events)
        m.context[face(o), a] += 1
        prev = o
        for after in events:
            m.observe_step(prev, after)
            prev = after
        first = events[0]
        if first["facing"] != o["facing"]:
            direction = first["facing"]
            m.turn[direction] = a
        if a in m.turn.values():
            tile = o["adjacent"][first["facing"]]
            m.attempt[tile] += 1
            m.move[tile] += tuple(first["pos"]) != pos
        token = ANY if first["busy"] else face(o)
        gained = [k for k, x in enumerate(o["values"]) if after["values"][k] > x]
        still = tuple(after["pos"]) == pos and after["facing"] == o["facing"]
        valid = still and not after["terminal"] and not after["busy"]
        if valid and gained and not first["busy"]:
            m.interactions[a] += 1
        result = {}
        if d["mode"] in ("check", "reuse"):
            ok = valid and token == d["token"] and d["k"] in gained
            result = dict(ok=ok, registered=m.fx.execute(self.life, d, ok))
        elif valid and a not in m.turn.values():
            for k in gained:
                if (
                    self.initial[k] > 0
                    and o["values"][k] < self.initial[k]
                    and k != m.terminal_index
                ):
                    m.fx.discover(
                        token, k, a, self.life, 1 if first["busy"] else len(events)
                    )
        return result
