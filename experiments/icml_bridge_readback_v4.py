"""Verify the frozen execution paths on B2 development receipts in read-only child processes."""
import json
import os
from pathlib import Path
import sys

from experiments import icml_bridge_v4 as runner
from experiments import icml_bridge_dev_v2 as old
from experiments.icml_bridge_v4 import core, p, require


def worker(phase, arm, folder, mode, pipe):
    os.setsid()
    core.synth.cpu()
    groups, frames, assets = old.prepare()
    require(mode in ("virtual","native","fault"), "development modes")
    if mode != "native":
        frames = core.synth.first_frames(sum(groups.values(), []), core.e.public.Ground(assets))
    terminal = f"{p.COMPOSITION}/chain"
    scoring = {terminal: groups.pop(terminal)}
    kw = {}
    if phase == "score":
        probe = old.readback()
        require(probe["receipts_sha256"] == old.PROBE_SHA, "development only")
        groups = scoring
        kw = dict(training=json.loads((folder/f"{arm}-train.json").read_bytes()), view=probe["diagnostic_view"])
    first = {r["scene_id"]:frames[r["scene_id"]] for group in groups.values() for r in group}
    journal = folder/f"{arm}-{phase}.jsonl"
    saved = json.loads((folder/f"{arm}-{phase}.json").read_bytes())
    runner.boundary(folder, False)
    result = core.phase_run(phase,core.DEV,arm,mode,groups,first,assets,journal,saved=saved,**kw)
    pipe.send(runner.audit_receipt(phase,(core.DEV,arm),result))
    pipe.close()


def review(base):
    checks = {}
    for mode, name in (("native","native"),("fault","fault-2"),("virtual","virtual-2")):
        folder = base/name
        expected = json.loads((base/(name+".json")).read_bytes())
        result, support = {}, set()
        for arm in ("D",) if mode=="fault" else "CD":
            stages = {}
            for phase in runner.STAGES:
                args = (phase,arm,folder,mode)
                with old.override(runner, {"worker": worker}):
                    data = runner.supervise(*args)
                if phase == "train":
                    support.add(data["support_trials"])
                    runner.stats.validate_training(arm,data["summary"])
                require(data["summary"] == expected[arm][phase], "independent receipt drift")
                stages[phase] = data["summary"]
            result[arm] = dict(steps=stages["train"]["steps"]+stages["score"]["steps"],
                               wins=sum(t["success"] for t in stages["score"]["outcomes"]),
                               calls=stages["score"]["calls"], updates=stages["train"]["updates"],
                               charges=stages["train"]["channels"], composition=stages["score"]["steps"])
        require(len(support)==1, "development support drift")
        checks[mode] = result
    return checks


if __name__ == "__main__":
    print(json.dumps(review(Path(sys.argv[1])), sort_keys=True))
