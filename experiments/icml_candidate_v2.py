"""Dry capacity check, no composition generator, no execution permits."""
from collections import Counter
import json

from experiments.icml_bridge_dev_v2 import m, p, partition
from experiments.icml_probe_dev_v2 import B_ROOTS, DEV, REPS, PROBE_CAP, schedule


def design():
    _, _, assets, occupied, opaque = partition()
    old = {k: {r[k] for r in opaque["identities"]} for k in opaque["identities"][0]}
    rosters, collisions = {}, Counter()
    for ri, (root, scenes, queries) in enumerate(schedule((DEV, *B_ROOTS), REPS)):
        for scene in scenes:
            seed = scene["seed"]
            p.require(seed not in occupied["seed"] and p.digest(p.canonical(seed)) not in old["seed_sha256"],
                      "probe seed collision")
            occupied["seed"].add(seed)
        if root == DEV:
            continue
        identities = []
        for role in (p.SUPPORT, p.QUALIFICATION, p.RETENTION, "fallback"):
            source = p.QUALIFICATION if role == "fallback" else role
            roster = {"wood_refill": 48} if role == "fallback" else m.ROSTER[role]
            for slot, count in roster.items():
                if slot == "chain":
                    continue
                for n in range(count):
                    for salt in range(32):
                        seed = 930000000 + ri*100000 + len(identities)*32 + salt
                        row = m._base_row(root, ri-1, source, slot, n, seed)
                        row["scene_id"] = f"design-v2/{root}/{role}/{slot}/{n}"
                        m._validate_row(row)
                        if any(row[k] in occupied[k] for k in ("seed", "scene_id", "family")):
                            collisions["geometry_or_id"] += 1
                            continue
                        first = p.digest(m.rgb.frame(row, assets).tobytes())
                        identity = m.composition_identity([row], {row["scene_id"]: first})[0]
                        if first in occupied["first_rgb_sha256"] or any(v in old[k] for k, v in identity.items()):
                            collisions["frame_or_commitment"] += 1
                            continue
                        for k in ("seed", "scene_id", "family"):
                            occupied[k].add(row[k])
                        occupied["first_rgb_sha256"].add(first)
                        identities.append(p.digest(p.canonical([role, row, first])))
                        break
                    else:
                        raise ValueError("cannot allocate disjoint nonterminal identity")
        p.require(len(identities) == 416 and len(scenes) == 39 and len(queries) == 78, "incomplete root")
        rosters[root] = dict(probe=p.digest(p.canonical(dict(root=root, scenes=scenes, queries=queries))),
                             nonterminal=p.digest(p.canonical(identities)))
    return dict(schema="icml-b-v2-candidate", stage="design_only", executable=False, frozen=False,
                probes_per_root=78, checks_per_root=416, probe_cap=PROBE_CAP, composition_count=0,
                arm_caps=dict(C=5088+PROBE_CAP, D=5664+PROBE_CAP), rejected_identities=dict(collisions),
                roots=rosters)


if __name__ == "__main__":
    print(json.dumps(design(), sort_keys=True))
