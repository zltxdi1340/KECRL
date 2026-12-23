"""One bounded native rehearsal on the previous development partition only."""
import io
import json
import os
import sys
import tempfile
from time import monotonic

from experiments import icml_alf_core_v6 as core

a, c, v, dev = core.a, core.c, core.v, core.dev


def fixture():
    root = dev.ROOTS[0]
    games, pool = dev.allocate()
    stream = dev.schedule(root, pool)
    stream["support"] = next(g for g in pool if g not in stream["sources"])
    training = dict(stream=stream, probe=games[411][0], binding=None)
    qualification = dict(games=[[f,games[f][0]] for f in a.QUAL])
    scoring = dict(root=root, games=[games[f][0] for f in a.SCORE], floors=list(a.QUAL), probe_floor=411)
    allowed = {g: ["probe","training"] for g in [*stream["sources"], stream["support"], training["probe"]]}
    allowed.update({g:["qualification"] for _,g in qualification["games"]})
    allowed.update({g:["reuse"] for g in scoring["games"]})
    os.environ["ALFWORLD_DATA"] = str(v.V5)
    a.isolate([a.NATIVE_RUNTIME, *(a.local_train(g) for g in allowed)],
              tempfile.mkdtemp(dir=c.DATA/"tmp"))
    v.cpu(root)
    results = []
    for fn, spec in zip((core.train,core.qualify,core.score),(training,qualification,scoring),strict=True):
        started = monotonic()
        output = io.BytesIO()
        journal = core.Journal(allowed, 3000, output=output)
        data = json.loads(c.encode(fn(spec, journal, *results)))
        entries = [json.loads(line) for line in output.getvalue().splitlines()]
        audit = core.Journal(allowed, 3000, replay=entries)
        replay = fn(spec, audit, *(results or [data]))
        core.same(data, replay, "dev readback")
        print(json.dumps(dict(phase=fn.__name__, cost=data["cost"], hash=core.sha(data),
                              elapsed=monotonic()-started, replay=True)), flush=True)
        results.append(data)


if __name__ == "__main__":
    core.check(len(sys.argv) == 1, "no external inputs")
    fixture()
