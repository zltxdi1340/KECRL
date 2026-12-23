"""Read-only cross-check of B atomic identities against pinned development room geometry."""
from collections import Counter
import json
from pathlib import Path

from experiments.crafter_knowledge_formal_central_authorization_v2 import SOURCE_CLOSURE_SHA
from experiments.icml_custody_v3 import ALLOC, BASE, B_ROOTS, CHECK, ROLES, km, p
from experiments.icml_knowledge_v3 import INDEX


def exclusions():
    pins = p.read(BASE.parent/"crafter-knowledge-formal-v2-synthetic-20261203/source-closure.json",
                  SOURCE_CLOSURE_SHA)["development_exclusions"]
    CHECK(set(map(Path, pins)) == {
        BASE.parent/"crafter-knowledge-formal-preparation-v1-20261202/preflight.json",
        BASE.parent/"crafter-knowledge-variance-preparation-v7-20261202/execution-preflight-v7.json",
    }, "development paths")
    identities, shapes = set(), set()
    for path, expected in pins.items():
        data = p.read(Path(path), expected)
        CHECK(data["role"] == "development", "historical role")
        if "seed_blocks" in data:
            rows = [s for b in data["seed_blocks"] for s in ([q["scene"] for q in b["probes"]] + b["tasks"])]
            shapes.update(km.geometry_fingerprint(s["room"]) for s in rows)
        else:
            roots = data["manifest"]["roots"]
            rows = [s for root in roots for s in root["scenes"]]
            shapes.update(km.geometry_fingerprint(room) for root in roots for room in root["rooms"].values())
        for scene in rows:
            identities.update((scene["scene_id"], scene["base_world_id"], scene["seed"]))
    return identities, shapes


def audit():
    ids, old = exclusions()
    plan = p.read(ALLOC/"index.json", INDEX)
    unique, initial, detached, counts = set(), set(), Counter(), Counter()
    for root in B_ROOTS:
        for role in ROLES:
            manifest = p.read(ALLOC/role/f"{root}.json", plan["roots"][str(root)][role])
            for s in manifest["scenes"]:
                keys = (s["scene_id"], s["base_world_id"], s["seed"])
                geo, first = km.geometry_fingerprint(s["room"]), km.realized_fingerprint(s)
                CHECK(not ids.intersection(keys) and geo not in old and geo not in unique and first not in initial,
                      "prior or duplicate world")
                CHECK(s["partition"] == role and geo == s["geometry_sha256"] and first == s["initial_sha256"]
                      and s["spawn"] == [4, 4] and s["room"][4][4] == "grass", "identity drift")
                (table,) = km._sites(s["room"], "table")
                CHECK(max(abs(x-4) for x in table) == 1, "table location")
                ring = [(x,y) for x in range(1,8) for y in range(1,8) if max(abs(x-4),abs(y-4)) == 3]
                CHECK(sum(s["room"][x][y] == "stone" for x,y in ring) in (15, 16, 17, 18),
                      "historical ring range")
                reachable = km._reachable(s["room"])
                walk = {(x,y) for x in range(9) for y in range(9) if s["room"][x][y] in km.WALKABLE}
                CHECK(all(max(abs(x-4),abs(y-4)) == 3 for x,y in walk-set(reachable)), "inner obstruction")
                detached[role] += bool(walk-set(reachable))
                counts[role] += 1
                unique.add(geo)
                initial.add(first)
                ids.update(keys)
    CHECK(len(unique) == len(initial) == 2496 and all(counts[r] == plan["counts"][r] for r in ROLES),
          "incomplete room check")
    return dict(unique=len(unique), development_geometries=len(old), detached_outer_cells_in_rooms=detached,
                scope="atomic_only", roles=counts, terminal_access=False)


if __name__ == "__main__":
    print(json.dumps(audit(), sort_keys=True))
