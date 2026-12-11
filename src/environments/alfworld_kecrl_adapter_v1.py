"""ALFWorld TextWorld public-text boundary; no oracle action mask or facts."""

from dataclasses import dataclass
from enum import Enum
from hashlib import sha256
import os
from pathlib import Path
import re
from contextlib import contextmanager
from typing import Literal


class Truth(Enum):
    TRUE = True
    FALSE = False
    UNKNOWN = None

    def __bool__(self):
        raise TypeError("compare three-valued facts explicitly")


PREDICATES = dict(At=1, Open=1, Holding=1, In=2, Heated=1, Cooled=1, Cleaned=1, Toggled=1)
ENTITY = r"[a-z][a-z0-9]* [1-9][0-9]*"
ActionKind = Literal["probe", "training", "qualification", "reuse"]
ROLES = {
    "development": {"probe", "training", "reuse"},
    "knowledge_acquisition": {"probe"},
    "qualification": {"qualification"},
    "final_test": {"reuse"},
}
COUNTERS = ("probe", "training", "qualification", "reuse")


@dataclass(frozen=True, order=True)
class Atom:
    name: str
    args: tuple[str, ...]

    def __post_init__(self):
        if self.name not in PREDICATES or type(self.args) is not tuple or len(self.args) != PREDICATES[self.name]:
            raise ValueError("invalid predicate arity")
        if any(not re.fullmatch(ENTITY, arg) for arg in self.args):
            raise ValueError("expected publicly named instance, e.g. cabinet 1")


@dataclass(frozen=True)
class PublicObservation:
    text: str
    turn: int
    facts: tuple[tuple[Atom, Truth], ...]

    def detect(self, atom: Atom) -> Truth:
        return dict(self.facts).get(atom, Truth.UNKNOWN)

    def detector_only(self):
        instruction = re.search(r"your task is to:\s*([^.!\n]+)", self.text, flags=re.IGNORECASE)
        names = sorted({arg for atom, _ in self.facts for arg in atom.args} | set(re.findall(rf"\b{ENTITY}\b", self.text.lower())))
        text = ("Your task is to: " + instruction[1] + ".\n") if instruction else ""
        return PublicObservation(text + "Public names: " + ", ".join(names), self.turn, self.facts)

    def permits(self, requirements: tuple[tuple[Atom, Truth], ...], *, binary=False) -> bool:
        for atom, expected in requirements:
            if expected not in (Truth.TRUE, Truth.FALSE):
                raise ValueError("a guard must require a determinate value")
            observed = self.detect(atom)
            if binary and observed is Truth.UNKNOWN:
                observed = Truth.FALSE
            if observed is not expected:
                return False
        return True


def _listing(text):
    if text == "nothing":
        return set()
    parts = re.split(r",\s*(?:and )?| and ", text)
    names = [re.fullmatch(rf"(?:a|an|the) ({ENTITY})", part) for part in parts]
    return {match[1] for match in names} if all(names) else None


class PublicDetector:
    def __init__(self, *, fp_rate=0, noise_seed=0):
        if isinstance(fp_rate, bool) or fp_rate not in (0, .05, .10, .20) or type(noise_seed) is not int:
            raise ValueError("use a declared FP rate and integer noise seed")
        self.fp_rate, self.noise_seed = fp_rate, noise_seed
        self.reset(0)

    def reset(self, episode):
        self._episode = episode
        self._facts = {}
        self._entities = set()
        self._locations = set()
        self._holding = None
        self._at = None
        self._contents = {}
        self._turn = 0

    def _set(self, name, entity, value):
        self._facts[Atom(name, (entity,))] = Truth.TRUE if value else Truth.FALSE

    def _remove_from_containers(self, entity):
        for contents in self._contents.values():
            contents.discard(entity)
        for atom in tuple(self._facts):
            if atom.name == "In" and atom.args[0] == entity:
                del self._facts[atom]

    def observe(self, text: str, command: str | None = None) -> PublicObservation:
        if command is not None:
            self._turn += 1
        sentences = re.split(r"[.!]\s*|\n+", text.lower())
        if command is not None and not any(self._recognized(sentence) for sentence in sentences):
            if text.strip().lower() != "nothing happens." and command not in ("look", "inventory") and not command.startswith("examine "):
                self._facts.clear()
                self._contents.clear()
                self._at = self._holding = None
        previous = ""
        for sentence in sentences:
            sentence = sentence.strip()
            self._update(sentence, previous)
            previous = sentence
        facts = self._facts.copy()
        for entity in self._entities:
            if self._holding is not None:
                facts[Atom("Holding", (entity,))] = Truth.TRUE if entity in self._holding else Truth.FALSE
            for container, contents in self._contents.items():
                facts[Atom("In", (entity, container))] = Truth.TRUE if entity in contents else Truth.FALSE
            if self._holding is not None and entity in self._holding:
                for container in self._locations:
                    facts[Atom("In", (entity, container))] = Truth.FALSE
        if self._at is not None:
            for location in self._locations:
                facts[Atom("At", (location,))] = Truth.TRUE if location == self._at else Truth.FALSE
        if self.fp_rate:
            facts = {atom: self._corrupt(atom, value) for atom, value in facts.items()}
        return PublicObservation(text, self._turn, tuple(sorted(facts.items())))

    def _corrupt(self, atom, value):
        if value is not Truth.FALSE:
            return value
        key = repr((self.noise_seed, self._episode, self._turn, atom.name, atom.args)).encode()
        draw = int.from_bytes(sha256(key).digest()[:8], "big") / 2**64
        return Truth.TRUE if draw < self.fp_rate else value

    @staticmethod
    def _recognized(sentence):
        return re.fullmatch(
            rf"(?:you (?:open|close) the {ENTITY}|you arrive at {ENTITY}|"
            rf"you pick up the {ENTITY} from the {ENTITY}|you move the {ENTITY} to the {ENTITY}|"
            rf"you (?:heat|cool|clean) the {ENTITY} using the {ENTITY}|you turn (?:on|off) the {ENTITY})",
            sentence.strip(),
        ) is not None

    def _update(self, sentence, previous):
        if match := re.fullmatch(rf"(?:you arrive at|you are facing the) ({ENTITY})", sentence):
            self._at = match[1]
            self._locations.add(match[1])
        elif sentence.startswith("looking quickly around you, you see "):
            self._locations.update(_listing(sentence.removeprefix("looking quickly around you, you see ")) or ())
        elif sentence == "you are in the middle of a room":
            self._at = ""
        elif sentence == "you are not carrying anything":
            self._holding = set()
        elif sentence.startswith("you are carrying: "):
            self._holding = _listing(sentence.removeprefix("you are carrying: "))
        elif match := re.fullmatch(rf"(?:the ({ENTITY}) is (open|closed)|you (open|close) the ({ENTITY}))", sentence):
            container = match[1] or match[4]
            opened = match[2] == "open" or match[3] == "open"
            self._set("Open", container, opened)
            if not opened:
                self._contents.pop(container, None)
                for atom in tuple(self._facts):
                    if atom.name == "In" and atom.args[1] == container:
                        del self._facts[atom]
        elif match := re.fullmatch(rf"on the ({ENTITY}), you see (.+)", sentence):
            self._set("Open", match[1], False)
            self._observe_contents(match[1], match[2])
        elif match := re.fullmatch(r"in it, you see (.+)", sentence):
            if associated := re.fullmatch(rf"(?:the ({ENTITY}) is open|you open the ({ENTITY}))", previous):
                self._observe_contents(associated[1] or associated[2], match[1])
        elif match := re.fullmatch(rf"you pick up the ({ENTITY}) from the ({ENTITY})", sentence):
            self._holding = {match[1]}
            self._remove_from_containers(match[1])
        elif match := re.fullmatch(rf"you move the ({ENTITY}) to the ({ENTITY})", sentence):
            self._holding = set()
            self._remove_from_containers(match[1])
            if match[2] in self._contents:
                self._contents[match[2]].add(match[1])
            else:
                self._facts[Atom("In", (match[1], match[2]))] = Truth.TRUE
        elif match := re.fullmatch(rf"you (heat|cool|clean) the ({ENTITY}) using the ({ENTITY})", sentence):
            name = dict(heat="Heated", cool="Cooled", clean="Cleaned")[match[1]]
            self._set(name, match[2], True)
            if name != "Cleaned":
                self._set("Heated" if name == "Cooled" else "Cooled", match[2], False)
        elif match := re.fullmatch(rf"this is a ((?:(?:hot|cold|cool|clean|sliced|and) )+)({ENTITY})", sentence):
            self._qualities(match[2], match[1].split())
        elif match := re.fullmatch(rf"there's nothing special about ({ENTITY})", sentence):
            self._qualities(match[1], ())
        elif match := re.fullmatch(rf"(?:this ({ENTITY}) is (on|off)|you turn (on|off) the ({ENTITY}))", sentence):
            self._set("Toggled", match[1] or match[4], (match[2] or match[3]) == "on")
        self._entities.update(re.findall(ENTITY, sentence) if (
            self._recognized(sentence) or sentence.startswith(("you are facing the ", "looking quickly around you, you see ",
                "on the ", "in it, you see ", "you are carrying: ", "the ", "this ", "there's nothing special about "))
        ) else ())

    def _observe_contents(self, container, text):
        contents = _listing(text)
        self._contents.pop(container, None)
        for atom in tuple(self._facts):
            if atom.name == "In" and atom.args[1] == container:
                del self._facts[atom]
        if contents is not None:
            self._contents[container] = contents

    def _qualities(self, entity, qualities):
        self._set("Heated", entity, "hot" in qualities)
        self._set("Cooled", entity, bool({"cool", "cold"}.intersection(qualities)))
        self._set("Cleaned", entity, "clean" in qualities)


class InteractionLedger:
    def __init__(self, limit: int):
        if type(limit) is not int or limit < 1:
            raise ValueError("positive integer interaction limit required")
        self.limit = limit
        self._steps = dict.fromkeys(COUNTERS, 0)
        self._resets = dict.fromkeys(ROLES, 0)
        self._caps = None
        self._baseline = None
        self.events = []

    @contextmanager
    def position(self, caps):
        if self._caps is not None or set(caps) != set(COUNTERS) or any(type(value) is not int or value < 0 for value in caps.values()):
            raise ValueError("invalid position budget")
        self._caps, self._baseline = dict(caps), self._steps.copy()
        try:
            yield
        finally:
            self._caps = self._baseline = None

    def remaining(self, kind):
        remaining = self.limit - self.total
        if self._caps is not None:
            remaining = min(remaining, self._caps[kind] - self._steps[kind] + self._baseline[kind])
        return remaining

    def require(self, count: int, kind=None):
        remaining = self.limit - self.total if kind is None else self.remaining(kind)
        if type(count) is not int or count < 1 or count > remaining:
            raise RuntimeError("interaction budget exhausted or invalid request")

    @property
    def total(self):
        return sum(self._steps.values())

    def charge(self, kind: ActionKind, episode=None):
        if kind not in self._steps:
            raise ValueError("unrecognized interaction type")
        self.require(1, kind)
        self._steps[kind] += 1
        if episode is not None:
            self.events.append(dict(event="step", episode=episode))

    def reset(self, role, *, game=None, kind=None, key=None):
        self.require(1)
        self._resets[role] += 1
        if game is not None:
            index = len(self.events)
            self.events.append(dict(event="reset", role=role, game=game, kind=kind, key=key))
            return index

    def snapshot(self):
        return dict(steps=self._steps.copy(), resets=self._resets.copy(), total=self.total, limit=self.limit)


def native_command(command):
    command = " ".join(command.lower().split())
    if match := re.fullmatch(rf"put ({ENTITY}) (?:in|into|on|to) ({ENTITY})", command):
        command = f"move {match[1]} to {match[2]}"
    if not re.fullmatch(rf"(?:look|inventory|(?:go to|open|close|use|examine) {ENTITY}|"
                        rf"take {ENTITY} from {ENTITY}|move {ENTITY} to {ENTITY}|"
                        rf"(?:heat|cool|clean) {ENTITY} with {ENTITY})", command):
        raise ValueError("unsupported ALFWorld macro command")
    return command


@dataclass(frozen=True)
class Step:
    observation: PublicObservation
    reward: int
    terminated: bool
    truncated: bool


class ALFWorldAdapter:
    def __init__(self, backend, ledger: InteractionLedger, *, role, kind: ActionKind, episode_limit, fp_rate=0, noise_seed=0, game=None):
        if kind not in ROLES.get(role, ()) or type(episode_limit) is not int or episode_limit < 1:
            raise ValueError("role, interaction type or episode limit not permitted")
        self._backend = backend
        self._ledger, self._role, self._kind = ledger, role, kind
        self._episode_limit = episode_limit
        self._detector = PublicDetector(fp_rate=fp_rate, noise_seed=noise_seed)
        self._active = False
        self._game = game

    def reset(self, episode_key):
        if not isinstance(episode_key, str) or not episode_key:
            raise ValueError("paired episode key required")
        self._active = False
        self._episode = self._ledger.reset(self._role, game=self._game, kind=self._kind, key=episode_key)
        self._detector.reset(episode_key)
        state = self._backend.reset()
        observation = self._detector.observe(state["feedback"])
        self._active = True
        return observation

    def step(self, command):
        command = native_command(command)
        if not self._active:
            raise RuntimeError("reset required before another step")
        self._ledger.charge(self._kind, self._episode)
        self._active = False
        state, reward, done = self._backend.step(command)
        observation = self._detector.observe(state["feedback"], command)
        truncated = not done and observation.turn >= self._episode_limit
        self._active = not (done or truncated)
        if self._episode is not None:
            self._ledger.events[-1].update(reward=int(reward), terminated=bool(done), truncated=truncated)
        return Step(observation, int(reward), bool(done), truncated)

    def close(self):
        self._active = False
        self._backend.close()


def official_textworld(game_file):
    storage_root = Path(__file__).resolve().parents[2] / "third_party" / "alfworld-20261211" / "data"
    os.environ.setdefault("ALFWORLD_DATA", str(storage_root))
    if os.environ["ALFWORLD_DATA"] != str(storage_root) or not Path(game_file).absolute().is_relative_to(storage_root):
        raise RuntimeError("ALFWORLD_DATA and native games must use the ALFWorld NVMe installation")
    from alfworld.agents.environment.alfred_tw_env import AlfredDemangler
    from textworld import EnvInfos
    from textworld.envs import PddlEnv

    backend = AlfredDemangler(PddlEnv(EnvInfos()), shuffle=False)
    backend.load(str(game_file))
    return backend
