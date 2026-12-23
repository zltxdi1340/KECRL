"""Bounded public-observation diagnosis on v2.1 development games only."""
from contextlib import contextmanager
from hashlib import sha256
import json
import os
import tempfile
from time import monotonic

from experiments import icml_alf_dev_v2 as a
BINDINGS = "f9eba150ee1dd84da20065e03161b5143cb8bab839ed544c01e6c7e425d438af"

v = a.v


def emit(**data):
    print(json.dumps(data, allow_nan=False), flush=True)


@contextmanager
def traced(ledger, game, kind, horizon):
    with v.native(ledger, game, kind, horizon) as env:
        original = env.step

        def step(command):
            result = original(command)
            emit(action=command, text=result.observation.text, reward=result.reward,
                 turn=result.observation.turn, done=result.terminated, truncated=result.truncated)
            return result

        env.step = step
        yield env


def run():
    games = a.roster()
    files = [a.local_train(g) for g in sum(games.values(), [])]
    os.environ["ALFWORLD_DATA"] = str(v.V5)
    a.isolate([a.NATIVE_RUNTIME, *files], tempfile.mkdtemp(dir=os.environ["TMPDIR"]))
    bindings = {str(f.relative_to(v.V5)): sha256(f.read_bytes()).hexdigest() for f in files}
    if sha256(json.dumps(bindings, sort_keys=True).encode()).hexdigest() != BINDINGS:
        raise ValueError("development roster drift")
    seed = a.SEEDS[0]
    v.cpu(a.SEED)
    ledger = v.InteractionLedger(600)
    prepared = a.prepare(games, ledger)
    models, summary = a.qualify(seed, True, prepared, ledger)
    rules = a.Rules(True)
    rules.pair("countertop", *prepared[2], 411)
    game = games[405][0]
    emit(seed=seed, game=game, arm="Full", skill=summary, prefix=ledger.snapshot())
    result = v.episode(ledger, game, rules, None, models, v.Noise(seed, game), 60, opener=traced)
    return result, ledger.snapshot()


if __name__ == "__main__":
    started = monotonic()
    result, ledger = run()
    emit(result=result, ledger=ledger, seconds=monotonic()-started)
