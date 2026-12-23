"""Post-qualification, read-only descriptive checks on fixed teacher states and transfers."""

from collections import Counter, defaultdict
from pathlib import Path
import json
import sys

import torch

from experiments.mars_repair_v2 import ZERO, DIRS, add, inputs, model, logits


def read(p):
    return json.loads(p.read_text())


def audit(src, old, ck):
    ids = read(src / "ids.json")
    training = read(src / "train.json")
    diagnostics = defaultdict(Counter)
    paired = defaultdict(Counter)
    roots = defaultdict(Counter)
    for r, t in training.items():
        nets = {}
        for key, path in [
            ("old", old / f"{r}-1.pt"),
            ("local", ck / f"{r}-local.pt"),
            ("full", ck / f"{r}-full.pt"),
        ]:
            net = model(int(r))
            net.load_state_dict(torch.load(path, weights_only=True))
            nets[key] = net.eval()
        for i, row in zip(ids[r]["support"], t["support"]):
            board = tuple(map(tuple, i["board"]))
            p, f = ZERO, 3
            tool = home = False
            for a in row["actions"]:
                home = home or (tool and p == ZERO)
                phase = "sample" if home else ("return" if tool else "out")
                x = inputs(board, p, f, not tool)
                equal = [
                    b
                    for b in range(6)
                    if b != a and x[b, 0] and torch.equal(x[b], x[a])
                ]
                c = diagnostics[phase]
                c["rows"] += 1
                c["alias"] += int(bool(equal))
                c["unreproducible"] += int(any(b < a for b in equal))
                for key, net in nets.items():
                    c[key] += int(int(logits(net, x).argmax()) == a)
                if a < 4:
                    p, f = add(p, DIRS[a]), a
                elif a == 4:
                    tool = True
    for w in range(3):
        for r, data in read(src / f"world-{w}.json").items():
            for j, row in data.items():
                case = row["runs"]
                old_hit = case["old"]["y"] is not None
                for name, v in case.items():
                    hit = v["y"] is not None
                    pair = paired[name]
                    pair["different"] += int(v["actions"] != case["old"]["actions"])
                    pair["rescued"] += int(not old_hit and hit)
                    pair["lost"] += int(old_hit and not hit)
                    pair["both"] += int(old_hit and hit)
                    pair["postcraft"] += int(hit and case["old"]["stage"] == "return")
                    roots[r][name] += int(hit)
                roots[r]["a_zero"] += int(case["A"]["y"] == 0)
    return dict(demonstrations=diagnostics, paired=paired, roots=roots)


if __name__ == "__main__":
    with torch.no_grad():
        print(json.dumps(audit(*map(Path, sys.argv[1:])), indent=2))
