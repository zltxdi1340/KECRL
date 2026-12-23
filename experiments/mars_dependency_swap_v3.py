"""Post hoc controlled terminal replacement without loading any A checkpoint."""

from collections import Counter
import json
from pathlib import Path
import sys
from unittest.mock import patch
from experiments import mars_dependency_v3 as env
from experiments.mars_dependency_analysis_v3 import audit


def straight(sentinel, board, trees, p, f):
    assert sentinel is PLACEHOLDER and not trees
    if env.add(p, env.DIRS[f]) == board[0]:
        return 5
    direction = next(
        a for a, d in enumerate(env.DIRS) if sum(v * u for v, u in zip(d, board[0])) > 0
    )
    assert env.add(p, env.DIRS[direction]) not in board
    return direction


PLACEHOLDER = object()


def main(src, dest):
    dest.mkdir()
    ids = json.loads((src / "ids.json").read_text())
    rows = []
    counts = Counter()
    atlas = env.refs()
    with patch.object(env, "sample_action", straight):
        for w, world in enumerate(env.WORLDS):
            game = env.create(dest, world)
            for old in json.loads((src / f"test-{w}.json").read_text()):
                r, i = old["root"], old["i"]
                item = ids[r]["test"][i]
                if item["z"] != 0:
                    continue
                runs = {}
                for k in "ABC":
                    before = old["runs"][k]
                    now = env.play(
                        game, item, k, atlas, None if k == "C" else PLACEHOLDER
                    )
                    audit(item, k, now)
                    assert before["frame"] == now["frame"]
                    assert now["y"] is None or now["y"] == old["truth"][int(k != "A")]
                    if k == "C":
                        assert before == now
                    if k == "B":
                        n = len(before["actions"]) - before["calls"]
                        assert len(now["actions"]) - now["calls"] == n
                        for key in ("actions", "stocks"):
                            assert before[key][:n] == now[key][:n]
                    counts[k + "-steps"] += len(now["actions"])
                    counts[k + "-before"] += int(before["y"] is not None)
                    counts[k + "-after"] += int(now["y"] is not None)
                    counts[k + "-lost"] += int(
                        before["y"] is not None and now["y"] is None
                    )
                    runs[k] = now
                rows.append(dict(root=r, i=i, runs=runs))
    assert len(rows) == 192
    env.dump(dest / "paired.json", rows)
    env.dump(dest / "summary.json", counts)
    print(dict(counts))


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
