"""Train-only native ALFWorld and scoped versioned noise."""

from contextlib import contextmanager
from dataclasses import dataclass
from hashlib import sha256
import os
from pathlib import Path
import re
import tempfile

from experiments.alfworld_kecrl_v36_custody import landlock, runtime_imports
from experiments.alfworld_kecrl_v4_control import InstanceDetector, atom, category, choices, request
from src.environments.alfworld_kecrl_adapter_v1 import ALFWorldAdapter, PublicObservation, Truth

ROOT = Path(__file__).absolute().parents[1]
V5 = ROOT / "third_party/alfworld-v5-20261216"
TRAIN = V5 / "train"
NATIVE_RUNTIME = V5 / "native-runtime"



def local_train(game):
    parts = Path(game).parts
    if len(parts) != 4 or parts[0] != "train" or parts[-1] != "game.tw-pddl" or ".." in parts:
        raise PermissionError("only a bound v5 train game is permitted")
    path = V5 / game
    for item in (V5, TRAIN, path.parent.parent, path.parent, path):
        if item.is_symlink():
            raise PermissionError("symlink in v5 train path")
    return path


def floor_of(game):
    return int(local_train(game).parent.parent.name.rsplit("-",1)[-1])


def check_game(row):
    raw = local_train(row["game"]).read_bytes()
    if sha256(raw).hexdigest() != row["sha256"]:
        raise PermissionError("training game checksum mismatch")


def sandbox(scratch):
    scratch.mkdir(parents=True,exist_ok=True)
    os.environ.update(TMPDIR=str(scratch), TMP=str(scratch), TEMP=str(scratch), ALFWORLD_DATA=str(V5))
    tempfile.tempdir = str(scratch)
    runtime_imports(scratch)
    readable = [ROOT/"src", ROOT/"experiments", V5/".venv", TRAIN, NATIVE_RUNTIME,
                *(Path(x) for x in ("/usr","/etc","/proc","/sys","/dev/urandom","/dev/random","/dev/shm"))]
    landlock(readable, [scratch,Path("/dev/null"),Path("/dev/shm")])


@contextmanager
def native_file(path, ledger, game, role, kind, horizon):
    from alfworld.agents.environment.alfred_tw_env import AlfredDemangler
    from fast_downward import interface
    from textworld import EnvInfos
    from textworld.envs import PddlEnv

    library=NATIVE_RUNTIME/"libdownward.so"
    if NATIVE_RUNTIME.is_symlink() or library.is_symlink() or not library.is_file():
        raise PermissionError("missing physical v5 Fast Downward runtime")
    interface.DOWNWARD_LIB_PATH=str(library)
    world=PddlEnv(EnvInfos())
    adapter=None
    try:
        backend=AlfredDemangler(world,shuffle=False)
        backend.load(str(path))
        adapter=ALFWorldAdapter(backend,ledger,role=role,kind=kind,episode_limit=horizon,game=game)
        adapter._detector=InstanceDetector()
        yield adapter
    finally:
        if adapter is not None:
            adapter.close()


@contextmanager
def native(ledger, game, kind, horizon=60):
    path=local_train(game)
    role={"probe":"knowledge_acquisition","qualification":"qualification"}.get(kind,"development")
    with native_file(path,ledger,game,role,kind,horizon) as adapter:
        yield adapter


@dataclass(frozen=True)
class DecisionView(PublicObservation):
    closed_world: bool = False

    def detect(self, proposition):
        value = super().detect(proposition)
        return Truth.FALSE if self.closed_world and value is Truth.UNKNOWN else value


class Noise:
    def __init__(self, seed, key, fp=0., dropout=0., closed=False):
        if fp not in (0,.05,.10,.20) or dropout not in (0,.10,.20) or fp and dropout:
            raise ValueError("use a declared single-axis corruption condition")
        self.seed, self.key, self.fp, self.dropout, self.closed = seed,key,fp,dropout,closed
        self.fp_count = self.drop_count = 0

    def apply(self, obs, instruction=None):
        public = obs.detector_only()
        values = []
        for proposition,value in public.facts:
            if self.fp or self.dropout:
                raw = repr((self.seed,self.key,obs.turn,proposition)).encode()
                token = sha256(raw).digest()
                fp = int.from_bytes(token[:8],"big")/2**64
                drop = int.from_bytes(token[8:16],"big")/2**64
                if value is Truth.FALSE and fp < self.fp:
                    value = Truth.TRUE
                    self.fp_count += 1
                if value is not Truth.UNKNOWN and drop < self.dropout:
                    value = Truth.UNKNOWN
                    self.drop_count += 1
            values.append((proposition, Truth.FALSE if self.closed and value is Truth.UNKNOWN else value))
        text = public.text
        if instruction and not text.lower().startswith("your task is to:"):
            text = instruction + "\n" + text
        return DecisionView(text, public.turn, tuple(values),self.closed)


def follow(adapter, key, prefix):
    obs = adapter.reset(key)
    for command in prefix:
        result = adapter.step(command)
        if result.terminated or result.truncated:
            return None
        obs = result.observation
    return obs


def instruction(obs):
    if match := re.search(r"your task is to:[^.!\n]+",obs.text,flags=re.I):
        return match[0]+"."
    return ""


def contract_case(adapter, case):
    obs = follow(adapter, "v5-qualification", case.prefix)
    if obs is None:
        return None, None
    return obs, request(case.operation,case.r,obj=case.obj,lamp=case.lamp,detector=adapter._detector,known={category(case.r)})


def hand_empty(obs):
    values = [v for a,v in obs.facts if a.name == "Holding"]
    if Truth.TRUE in values:
        return Truth.FALSE
    return Truth.TRUE if values and all(v is Truth.FALSE for v in values) else Truth.UNKNOWN


def public_commands(obs, detector, *, clean=None):
    safety = clean if clean is not None else obs
    hands_occupied = hand_empty(safety) is Truth.FALSE
    places = sorted(a.args[0] for a,_ in obs.facts if a.name == "At")
    if not places:
        return {}
    proposals = {"look":request("go",places[0]), "inventory":request("go",places[0])}
    nearby = {r for r in places if obs.detect(atom("At",r)) is Truth.TRUE}
    held = sorted(a.args[0] for a,v in obs.facts if a.name=="Holding" and v is Truth.TRUE)
    for place in places:
        req = request("go",place)
        if safety.detect(atom("At",place)) is not Truth.TRUE:
            proposals[req.command] = req
        if place not in nearby:
            continue
        if opened := request("open",place,detector=detector):
            state = safety.detect(atom("Open",place))
            if state is not Truth.TRUE:
                proposals[opened.command] = opened
            if state is Truth.TRUE:
                proposals[f"close {place}"] = opened
        proposals[f"examine {place}"] = req
        present = sorted(a.args[0] for a,v in obs.facts if a.name=="In" and a.args[1]==place and v is Truth.TRUE)
        for obj in ([] if hands_occupied else present):
            if take := request("take",place,obj=obj,detector=detector):
                proposals[take.command] = take
        for obj in held:
            for verb in ("move","heat","cool","clean"):
                act = request(verb,place,obj=obj,detector=detector,known={category(place)})
                if act and safety.permits(act.start):
                    proposals[act.command] = act
            for lamp in present:
                act = request("use",place,obj=obj,lamp=lamp,detector=detector)
                if act:
                    proposals[act.command] = act
    return proposals
