"""Post hoc removal of automatic registered busy-cycle uses, with a shared first eight lives."""

from pathlib import Path
import os, json, sys, random
import numpy as np
from src.algorithms.mars_growth_v21 import Learner, Memory, ANY
from src.skills.mars_growth_v21 import Effects
from experiments.mars_growth_v21 import LIMIT, LIVES, seeds, play, ROOTS
from experiments.audit_mars_return_v18 import paired


class Filtered(Effects):
    def eligible(self, life):
        for s in super().eligible(life):
            if life < 8 or not s["module"] or s["token"] != ANY:
                yield s


def run(root, i, mode):
    from src.environments.mars_blind_v20 import BlindMars

    assert (
        __debug__
        and mode in ("without", "repeat")
        and os.environ["PYTHONHASHSEED"] == "0"
    )
    dest = root / mode / str(i)
    dest.mkdir()
    m = Memory()
    m.fx = Filtered()
    for j in range(LIVES):
        data = json.loads(
            (root / "run" / str(i) / f"{j}-continual" / "trace.json").read_text()
        )
        ws, cs, ps = seeds(i, j)
        agent = Learner(m, j, ps, data["actions"])
        if j <= 8:
            assert m.digest() == data["begin"]
        if j < 8:
            obs = data["initial"]
            agent.start(obs)
            for row in data["records"]:
                d = agent.choose(obs)
                assert d == row["d"]
                assert agent.learn(obs, d, row["events"]) == row["result"]
                obs = row["events"][-1]
            assert m.digest() == data["end"]
            continue
        random.seed(ws)
        np.random.seed(ws)
        world = BlindMars(dest / str(j), ws, cs, LIMIT)
        assert world._world.initial == data["map_sha"]
        before = m.digest()
        rows = play(world, agent)
        assert not any(
            r["d"]["mode"] == "reuse" and r["d"]["token"] == ANY for r in rows
        )
        trace = dict(
            i=i,
            j=j,
            seeds=[ws, cs, ps],
            begin=before,
            end=m.digest(),
            steps=world._world.steps,
            records=rows,
        )
        encoded = json.dumps(trace, allow_nan=False)
        path = root / "without" / str(i) / str(j) / "trace.json"
        if mode == "without":
            with path.open("x") as f:
                f.write(encoded)
        else:
            assert encoded == path.read_text()
        print(mode, i, j, trace["steps"], flush=True)


def measurements(data):
    stream = [e for r in data["records"] for e in r["events"]]
    assert len(stream) == data["steps"] and (
        len(stream) == LIMIT or stream[-1]["terminal"]
    )
    return dict(
        alive=len(stream) - int(stream[-1]["terminal"]),
        forced=sum(int(o["busy"]) for o in stream[:-1]),
        forced_death=int(
            stream[-1]["terminal"] and len(stream) > 1 and stream[-2]["busy"]
        ),
    )


def main(root):
    summaries = {}
    for arm in ("continual", "without", "reset"):
        means = []
        for i in range(ROOTS):
            rows = []
            for j in range(8, LIVES):
                folder = (
                    root / "without" / str(i) / str(j)
                    if arm == "without"
                    else root / "run" / str(i) / f"{j}-{arm}"
                )
                rows.append(
                    measurements(json.loads((folder / "trace.json").read_text()))
                )
            means.append({k: sum(r[k] for r in rows) / len(rows) for k in rows[0]})
        summaries[arm] = means
        print(arm, {k: sum(r[k] for r in means) / len(means) for k in means[0]})
    print(paired(summaries["without"], summaries["continual"], "alive"))
    print(paired(summaries["without"], summaries["reset"], "alive"))
    with (root / "without" / "summary.json").open("x") as f:
        json.dump(summaries, f)


if __name__ == "__main__":
    root = Path(sys.argv[1])
    if sys.argv[2] == "analyze":
        main(root)
    else:
        run(root, int(sys.argv[3]), sys.argv[2])
