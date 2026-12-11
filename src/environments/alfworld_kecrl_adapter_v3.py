"""Versioned SAS cache for the pinned native TextWorld backend."""

from collections import Counter, OrderedDict, defaultdict
from hashlib import sha256
from importlib.metadata import version
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from types import SimpleNamespace

from src.environments.alfworld_kecrl_adapter_v1 import ALFWorldAdapter, official_textworld


INSTALL = Path(__file__).resolve().parents[2] / "third_party" / "alfworld-20261211"
_MEMORY = OrderedDict()
_LEASES = set()
CACHE_STATS = Counter()


def encoded(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def cache_identity(raw):
    return sha256(encoded([2, version("textworld"), version("fast-downward-textworld"), version("alfworld"),
                           sha256(raw).hexdigest()])).hexdigest()


def _compiled(env):
    state = env._pddl_state
    return dict(sas=state.sas, sas_replan=state.sas_replan, names=state.name2type,
                types=[[kind.name, list(kind.parents)] for kind in env._logic.types],
                facts=[fact.serialize() for fact in sorted(state.facts, key=str)],
                actions={name: [[param.name, param.type_name] for param in action.parameters]
                         for name, action in state._actions.items()},
                entities={name: [info.id, info.type, info.name, info.definite, info.indefinite]
                          for name, info in env._entity_infos.items()})


def _materialize(env, logic, compiled):
    from textworld.envs.pddl.logic import PddlState
    from textworld.logic import Proposition

    state = PddlState.__new__(PddlState)
    state._facts, state._vars_by_name = defaultdict(set), {}
    state._vars_by_type, state._var_counts = defaultdict(set), Counter()
    state._logic, state.downward_lib = logic, env.downward_lib
    state.name2type = compiled["names"]
    state.sas, state.sas_replan = compiled["sas"], compiled["sas_replan"]
    state._actions = {name: SimpleNamespace(parameters=[SimpleNamespace(name=param, type_name=kind)
                                                       for param, kind in params])
                      for name, params in compiled["actions"].items()}
    env.downward_lib.load_sas(state.sas.encode())
    env.downward_lib.load_sas_replan(state.sas_replan.encode())
    state.add_facts(Proposition.deserialize(fact) for fact in compiled["facts"])
    return state


def _store(path, key, compiled):
    body = encoded(compiled)
    with NamedTemporaryFile(dir=path.parent, delete=False) as output:
        output.write(encoded(dict(key=key, sha256=sha256(body).hexdigest(), compiled=compiled)))
        temporary = Path(output.name)
    try:
        try:
            os.link(temporary, path)
        except FileExistsError:
            pass
    finally:
        temporary.unlink()


class CachedNative:
    def __init__(self, path, *, disk=True):
        from textworld import EnvInfos
        from textworld.envs import PddlEnv
        from textworld.envs.pddl.logic import GameLogic
        from textworld.generator.game import EntityInfo
        from textworld.logic import Type

        self._env = PddlEnv(EnvInfos())
        self._closed = False
        raw = path.read_bytes()
        key = cache_identity(raw)
        if key in _MEMORY:
            CACHE_STATS["memory"] += 1
            self._logic, self._compiled = _MEMORY[key]
            _MEMORY.move_to_end(key)
        else:
            source = json.loads(raw)
            directory = INSTALL / "cache" / "sas-v2"
            entry = directory / f"{key}.json"
            if disk and entry.exists():
                envelope = json.loads(entry.read_bytes())
                if envelope["key"] != key or sha256(encoded(envelope["compiled"])).hexdigest() != envelope["sha256"]:
                    raise PermissionError("compiled cache integrity failure")
                self._compiled = envelope["compiled"]
                self._logic = GameLogic(source["pddl_domain"], source["grammar"])
                for name, parents in self._compiled["types"]:
                    self._logic.types.add(Type(name, parents))
                CACHE_STATS["disk"] += 1
            else:
                cold = official_textworld(path)
                try:
                    self._logic, self._compiled = cold._logic, _compiled(cold)
                finally:
                    cold.close()
                CACHE_STATS["compile"] += 1
                if disk:
                    directory.mkdir(parents=True, exist_ok=True)
                    _store(entry, key, self._compiled)
            _MEMORY[key] = self._logic, self._compiled
            if len(_MEMORY) > 24:
                _MEMORY.popitem(last=False)
        self._env._entity_infos = {}
        self._env._logic = self._logic
        for name, (identifier, kind, alias, definite, indefinite) in self._compiled["entities"].items():
            info = EntityInfo(identifier, kind)
            info.name, info.definite, info.indefinite = alias, definite, indefinite
            self._env._entity_infos[name] = info

    def reset(self):
        from textworld.core import GameState

        if self._closed:
            raise RuntimeError("cached environment closed")
        env = self._env
        env._pddl_state = _materialize(env, self._logic, self._compiled)
        env.prev_state, env.state, env._last_action, env._moves = None, GameState(), None, 0
        context = dict(state=env._pddl_state, facts=list(env._pddl_state.facts), variables={},
                       mapping={}, entity_infos=env._entity_infos)
        env.state.feedback = env.state.raw = self._logic.grammar.derive("#intro#", context)
        env._gather_infos()
        return env.state

    def step(self, command):
        if self._closed:
            raise RuntimeError("cached environment closed")
        return self._env.step(command)

    def close(self):
        if not self._closed:
            self._closed = True
            try:
                self._env.close()
            finally:
                _LEASES.discard(os.getpid())


def episode_factory(split, root, ledger, *, roles, limit, cache="disk", rate=0, seed=0):
    expected = INSTALL / "data" / "json_2.1.1"
    if Path(root).absolute() != expected or not set(roles) <= {"development", "qualification", "knowledge_acquisition"}:
        raise PermissionError("production development factory has no final payload access")
    if cache not in {"off", "memory", "disk"}:
        raise ValueError("unknown cache mode")
    os.environ.setdefault("ALFWORLD_DATA", str(INSTALL / "data"))
    if os.environ["ALFWORLD_DATA"] != str(INSTALL / "data"):
        raise PermissionError("ALFWORLD_DATA must bind the local installation")

    def open_episode(game, role, kind):
        if role not in roles:
            raise PermissionError("role not authorized")
        split.validate(game, role)
        path = (expected / game).resolve(strict=True)
        if not path.is_relative_to(expected / "train"):
            raise PermissionError("native payload outside authorized train tree")
        if cache == "off":
            backend = official_textworld(path)
        else:
            pid = os.getpid()
            if pid in _LEASES:
                raise RuntimeError("one live Fast Downward instance per process")
            _LEASES.add(pid)
            try:
                backend = CachedNative(path, disk=cache == "disk")
            except BaseException:
                _LEASES.discard(pid)
                raise
        return ALFWorldAdapter(backend, ledger, role=role, kind=kind, episode_limit=limit, fp_rate=rate,
                               noise_seed=seed, game=game)

    return open_episode
