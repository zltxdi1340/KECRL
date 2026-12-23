"""Exploratory B4 input overlap. No access to new episodes or current evaluation roles."""
from collections import Counter
import json

from experiments.icml_bridge_v4 import OUT, B_ROOTS, p, require, core

PINS = {
    "train": "627031d678d039bebf91e7c2ef5bda55c2bc5556fe63eb58d9b3ae0e22fa283c",
    "score": "1b5bdcf2ee3d289d969a888d7ab673d6c2144eb6a811ec196cd79ca4dd079d44",
}


def read_units(phase):
    records = p.read(OUT/phase/"seal.json", PINS[phase])["rows"]
    keys = {(root, arm) for root in B_ROOTS for arm in ("C","D")}
    require(len(records) == 96 and {tuple(r["key"]) for r in records} == keys, "paired rows")
    return {r["key"][0]:r["raw"] for r in records if r["key"][1]=="D"}


def features(trials, slot, weights, *, terminal=False):
    sequences = []
    for trial in trials:
        if terminal:
            req, = [x for x in trial["requests"] if x["slot"]==slot]
        else:
            req = trial["request"]
        require(req["goal"] == "wood" and req["slot"] == slot and req["weights"] == weights, "request")
        entries = []
        for i in range(req["offset"], req["offset"]+req["steps"]):
            step = trial["trace"][i]
            require(step["goal"]=="wood" and step["weights"]==weights, "actor")
            frame = trial["observations"][i]
            vec = core.kernel.detour.detour_features(frame, "wood", False)
            # For this goal, holding the public geometry and heading fixed, inventory
            # differences should be invisible to the neural actor.
            other = dict(frame,inventory=dict(frame["inventory"],wood=1,stone=1,wood_pickaxe=1))
            alt = core.kernel.detour.detour_features(other, "wood", False)
            require(list(vec)==list(alt) and vec.turn==alt.turn, "inventory affects features")
            entries.append((tuple(vec),vec.turn))
        require(entries, "empty attempt")
        sequences.append(tuple(entries))
    return sequences


def compare(source, target, oriented):
    def project(trials):
        return [tuple(v if oriented else v[0] for v in seq) for seq in trials]
    old, new = project(source), project(target)
    pool = {x for seq in old for x in seq}
    return Counter(source_calls=len(old), target_calls=len(new),
                   matching_start=sum(seq[0] in {s[0] for s in old} for seq in new),
                   matching_sequence=sum(seq in set(old) for seq in new),
                   target_steps=sum(map(len, new)),
                   matching_steps=sum(x in pool for seq in new for x in seq))


def main():
    pins = {phase:read_units(phase) for phase in PINS}
    unique, result = {}, {}
    passed = Counter()
    for root in B_ROOTS:
        train, test = [p.read(OUT/phase/f"{root}-D/unit.json", pins[phase][root]) for phase in PINS]
        w = train["fits"]["wood_open"]["sha"]
        passed[train["assessments"]["reuse"]["successes"]] += 1
        old = features(train["stages"]["independent_qualification/wood_open"],"wood_open",w)
        reuse = features(train["stages"]["reuse"],"wood_refill",w)
        score = features(test["trials"],"wood_refill",w,terminal=True)
        require([len(old),len(reuse),len(score)]==[48,48,24], "counts")
        for key, seqs in (("old",old),("reuse",reuse),("terminal",score)):
            unique.setdefault(key,set()).update(s[0][0] for s in seqs)
        for label, source, target in [("old_to_reuse",old,reuse),("old_to_test",old,score),
                                      ("reuse_to_test",reuse,score)]:
            for oriented in [False,True]:
                name = label+("_with_turn" if oriented else "_neural")
                result.setdefault(name,Counter()).update(compare(source,target,oriented))
    return dict(roots=len(B_ROOTS),D_qualification_histogram=passed,
                distinct_neural_starts={k:len(v) for k,v in unique.items()},within_root=result)


if __name__ == "__main__":
    print(json.dumps(main(),sort_keys=True,indent=2))
