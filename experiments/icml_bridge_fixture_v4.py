"""Regression on the previous development roster only. Never opens new B identities."""
import json
from pathlib import Path
import os
import sys
import tempfile

from experiments import icml_bridge_core_v4 as core
from experiments import icml_bridge_dev_v2 as old


def exercise(mode, folder):
    core.require(mode in ("virtual", "fault", "native"), "unsupported mode")
    folder.mkdir(mode=0o700)
    core.synth.cpu()
    groups, first, assets = old.prepare()
    probe = old.readback()
    core.require(probe["receipts_sha256"] == old.PROBE_SHA, "development probe")
    from experiments.alfworld_kecrl_v36_custody import landlock
    from experiments.icml_dev_preflight_v1 import ROOT
    scratch = Path(tempfile.mkdtemp(dir=os.environ["TMPDIR"]))
    landlock([ROOT/"src", ROOT/"experiments", Path(sys.prefix), Path("/usr"), Path("/etc"),
              Path("/proc"), Path("/sys"), Path("/dev/urandom"), Path("/dev/random")],
             [folder, scratch, Path("/dev/null"), Path("/dev/shm")])
    if mode != "native":
        first = core.synth.first_frames(sum(groups.values(), []), core.e.public.Ground(assets))
    terminal = f"{core.p.COMPOSITION}/chain"
    score = {terminal: groups.pop(terminal)}
    result = {}
    for arm in ("D",) if mode == "fault" else ("C", "D"):
        trained = None
        for phase, roster in (("train",groups), ("score",score)):
            journal = folder/f"{arm}-{phase}.jsonl"
            frames = {row["scene_id"]: first[row["scene_id"]] for rows in roster.values() for row in rows}
            args = (phase,core.DEV,arm,mode,roster,frames,assets,journal)
            kw = {} if phase == "train" else dict(view=probe["diagnostic_view"], training=trained)
            raw = core.phase_run(*args, **kw)
            path = folder/f"{arm}-{phase}.json"
            with path.open("xb") as f:
                f.write(core.p.canonical(raw))
            replay = core.phase_run(*args, **kw, saved=json.loads(path.read_bytes()))
            if phase == "train":
                trained = replay
            else:
                result[arm] = dict(train=trained["summary"], score=replay["summary"])
    return result


if __name__ == "__main__":
    print(json.dumps(exercise(sys.argv[1], Path(sys.argv[2]).resolve()), sort_keys=True))
