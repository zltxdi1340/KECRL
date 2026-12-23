"""One-shot allocation and separate offline validation of ICML B identities. No world execution."""
import json
import os
from pathlib import Path
import random
import secrets
import sys

from experiments import crafter_knowledge_formal_manifests_v2 as km
from experiments import run_crafter_knowledge_formal_v2 as r
from experiments.icml_bridge_dev_v2 import m, p, partition
from experiments.icml_probe_dev_v2 import B_ROOTS, DEV, REPS, schedule, k, validate_scene, probe_scene

BASE = Path("/data/zl202621/KECRL/results/icml-v3-20261219")
PRIOR = BASE.parents[1]/"logs/icml-development-20261219/candidate-v2.json"
PRIOR_SHA = "5a7ac5237996617943cfcb00d19b7bf2f8094c219b47ea05e971ad308cd75102"
ALLOC = BASE/"identities"
ROLES = ("initialization", "acquisition", "confirmation")
RING = [(x, y) for x in range(1, 8) for y in range(1, 8) if max(abs(x-4), abs(y-4)) == 3]
LANES = (("measure_K0", 15), ("public_transition", 18), ("wrong_wood2", 16), ("verify_wood1", 17))
CHECK = p.require


def knowledge(root, used, backend="native"):
    """Fresh rooms and seeds even relative to v2's unused design. Public acquisition costs two actions."""
    result = {}
    for role in ROLES:
        scenes = []
        for lane, stones in LANES:
            if {"measure_K0": "initialization", "public_transition": "acquisition"}.get(lane, "confirmation") != role:
                continue
            for n in range(REPS):
                sid = f"icml-b3-{backend}-{root}-{lane}-{n}"
                target = "stone_pickaxe" if lane == "measure_K0" else "wood_pickaxe"
                wood = 2 if lane == "wrong_wood2" else 1
                scene = probe_scene(root, sid, target=target, wood=wood, rotation=n % 4,
                                    partition="initialization" if role == "initialization" else "confirmation")
                rng = random.Random(sid)
                for _ in range(512):
                    seed = rng.randrange(1, 2**31-1)
                    blocked = set(rng.sample(RING, stones))
                    for x, y in RING:
                        scene["room"][x][y] = "stone" if (x, y) in blocked else "grass"
                    geo = km.geometry_fingerprint(scene["room"])
                    if geo not in used["geometry"] and seed not in used["seed"]:
                        break
                else:
                    raise ValueError("knowledge allocation exhausted")
                used["seed"].add(seed)
                used["geometry"].add(geo)
                if role != "acquisition":
                    validate_scene(scene)
                scene.update(scene_id=sid, base_world_id=sid+":base", seed=seed, partition=role, lane=lane,
                             initial_inventory=km._stock(wood, 1), spawn=[4, 4], context_index=n,
                             step_cap=2 if role == "acquisition" else 1, geometry_sha256=geo,
                             purpose="public_transition" if role == "acquisition" else "atomic_probe")
                scene["initial_sha256"] = km.realized_fingerprint(scene)
                scenes.append(scene)
        result[role] = dict(root_seed=root, backend=backend, partition=role, scenes=scenes)
    return result


def nonterminal(root, index):
    for role in (p.SUPPORT, p.QUALIFICATION, p.RETENTION, "fallback"):
        source = p.QUALIFICATION if role == "fallback" else role
        roster = {"wood_refill": 48} if role == "fallback" else m.ROSTER[role]
        for slot, count in roster.items():
            if slot == "chain":
                continue
            for n in range(count):
                yield role, source, slot, n


def reserve(row, assets, used, old):
    m._validate_row(row)
    name = row["scene_id"]
    first = p.digest(m.rgb.frame(row, assets).tobytes())
    identity = m.composition_identity([row], {name: first})[0]
    if any(v in old[k] for k, v in identity.items()):
        return None
    fields = dict(seed=row["seed"], scene_id=name, family=row["family"], first_rgb_sha256=first)
    if any(v in used[k] for k, v in fields.items()):
        return None
    for key, value in fields.items():
        used[key].add(value)
    return first


def training(root, index, assets, used, old, expected):
    records, commits = [], []
    for j, (role, source, slot, n) in enumerate(nonterminal(root, index)):
        seed = 930000000 + (index+1)*100000 + j*32
        row = m._base_row(root, index, source, slot, n, seed)
        row["scene_id"] = f"design-v2/{root}/{role}/{slot}/{n}"
        first = reserve(row, assets, used, old)
        CHECK(first, "nonterminal collision")
        records.append(dict(group=role, row=row, first_rgb=first))
        commits.append(p.digest(p.canonical([role, row, first])))
    CHECK(len(records) == 416 and p.digest(p.canonical(commits)) == expected, "nonterminal drift")
    return records


def terminal(root, index, assets, used, old, secret):
    rng = random.Random(f"{secret}/{root}")
    rows, first = [], {}
    for n in range(24):
        for _ in range(64):
            row = m._base_row(root, index, p.COMPOSITION, "chain", n, rng.randrange(1, 2**31-1))
            row["scene_id"] = f"icml-b3/{root}/composition/{n}"
            frame = reserve(row, assets, used, old)
            if frame:
                break
        else:
            raise ValueError("composition collision")
        rows.append(row)
        first[row["scene_id"]] = frame
    m.check_coverage(rows, [root], [p.COMPOSITION])
    return dict(rows=rows, first_rgb=first)


def emit(path, data, verify):
    if verify:
        CHECK(path.is_file() and not path.is_symlink() and path.read_text() == k.canonical(data), "file drift")
    else:
        k.write_json(path, data)
        path.chmod(0o400)
    return k.file_sha256(path)


def custody(verify=False):
    CHECK(ALLOC.resolve() == ALLOC, "physical path required")
    os.umask(0o077)
    if not verify:
        ALLOC.mkdir()
        for name in (*ROLES, "nonterminal", "terminal"):
            (ALLOC/name).mkdir()
        emit(ALLOC/"terminal/nonce.json", secrets.token_hex(32), False)
    secret = km.load(ALLOC/"terminal/nonce.json")
    CHECK(m.hash_ok(secret), "custody nonce")
    previous = p.read(PRIOR, PRIOR_SHA)
    CHECK(previous["rejected_identities"] == {} and previous["composition_count"] == 0, "old design")
    _, _, assets, used, opaque = partition()
    old = {key: {row[key] for row in opaque["identities"]} for key in opaque["identities"][0]}
    used["geometry"] = set()
    for _, rows, _ in schedule((DEV, *B_ROOTS), REPS):
        for row in rows:
            used["seed"].add(row["seed"])
            used["geometry"].add(km.geometry_fingerprint(row["room"]))
    index = {}
    for i, root in enumerate(B_ROOTS):
        records = training(root, i, assets, used, old, previous["roots"][str(root)]["nonterminal"])
        index[str(root)] = dict(nonterminal=emit(ALLOC/f"nonterminal/{root}.json", records, verify))
    for root in B_ROOTS:
        for role, data in knowledge(root, used).items():
            for s in data["scenes"]:
                CHECK(p.digest(p.canonical(s["seed"])) not in old["seed_sha256"]
                      and s["scene_id"] not in used["scene_id"], "knowledge overlap")
                used["scene_id"].add(s["scene_id"])
            if role != "acquisition":
                raw = r.producer_manifest(data)
                CHECK(len(raw["queries"]) == 39, "wrong probe count")
                index[str(root)][role+"_producer"] = k.fingerprint(raw)
            index[str(root)][role] = emit(ALLOC/f"{role}/{root}.json", data, verify)
    for i, root in enumerate(B_ROOTS):
        payload = terminal(root, i, assets, used, old, secret)
        index[str(root)]["terminal"] = emit(ALLOC/f"terminal/{root}.json", payload, verify)
    public = dict(schema="icml-b3-identity", roots=index, old_nonterminal=PRIOR_SHA,
                  counts=dict(initialization=624, acquisition=624, confirmation=1248,
                              nonterminal=19968, terminal=1152),
                  terminal_nonce_sha256=k.file_sha256(ALLOC/"terminal/nonce.json"),
                  terminal_execution=False, knowledge_execution=False)
    return dict(index_sha256=emit(ALLOC/"index.json", public, verify), counts=public["counts"],
                verified=verify, executable=False)


if __name__ == "__main__":
    CHECK(sys.argv[1:] in (["prepare"], ["verify"]), "identity preparation or validation only")
    print(json.dumps(custody(sys.argv[1] == "verify")))
