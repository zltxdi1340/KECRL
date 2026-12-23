"""Offline A trace comparison and B paired input bindings. No execution capability."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import sys

from experiments.icml_dev_review_v2 import A_ARMS, B_ROOTS, review_alf, require, digest

STORAGE = Path("/data/zl202621/KECRL")
LOG = STORAGE/"logs/icml-v3-20261219"
B = STORAGE/"results/icml-v3-20261219"
SOURCE = "4dbc13d8b6a7b05317d38244074c06c9ab847a1ae41de01d0dffa61b5ba747ef"
INDEX = "98c65ef6a4ce299d30043a263c52749353765807e3883fa8b94f47ed3a8ac6c8"


def read(path, expected, lines=False):
    raw = path.read_bytes()
    require(sha256(raw).hexdigest() == expected, "receipt digest drift")
    return list(map(json.loads, raw.splitlines())) if lines else json.loads(raw)


def check_trace(lines, row):
    header, *steps, end = lines
    case = row["scores"][1]
    require(header["game"] == case["game"] and case["floor"] == 405
            and header["seed"] == row["seed"] == 2026121912 and row["arm"] == header["arm"] == "Full"
            and header["skill"] == row["skill"], "diagnostic mismatch")
    h = sha256()
    for n, record in enumerate(steps, 1):
        require(record["turn"] == n and type(record["done"]) is bool and type(record["truncated"]) is bool
                and (n == len(steps) or not (record["done"] or record["truncated"])), "invalid trajectory")
        h.update(repr(tuple(record[key] for key in ("action", "text", "reward", "done", "truncated"))).encode())
    ledger = end["ledger"]
    require(end["result"] == [case["success"], case["actions"], case["trace"]]
            and case["trace"]["trace_sha256"] == h.hexdigest() and 0 < len(steps) == case["charged"] <= 60
            and case["success"] == (steps[-1]["done"] and steps[-1]["reward"] == 1)
            and ledger["steps"] == dict(header["prefix"]["steps"], reuse=len(steps))
            and ledger["total"] == sum(ledger["steps"].values()) == header["prefix"]["total"]+len(steps)
            and ledger["resets"]["final_test"] == 0, "trace or billing mismatch")
    return dict(steps=len(steps), physical=ledger["total"], seconds=end["seconds"],
                rejected=sum(t["text"].strip().lower() == "nothing happens." for t in steps),
                opened=[t["action"] for t in steps if t["action"].startswith("open ")],
                placed=[t["turn"] for t in steps if t["action"].startswith("move ") and
                        t["text"].lower().startswith("you move")])


def alf():
    before = read(STORAGE/"logs/icml-development-20261219/alf-v21.jsonl",
                  "e3514ee17e50fdb13efed90ad34d116a40d198d6f6d0c1916eef153a226df053", True)
    label, *after = read(LOG/"pair.jsonl", "f22c71a39a7c3bb45a462dac533a390429dd0b6dbdae93b77e0e8a1b82c6f89a", True)
    require(label == dict(protocol="development-v3-inspect", ceiling=60) and before[0] == after[0],
            "roster changed")
    for old, new in zip(before[1:-1], after[1:-1], strict=True):
        require({k: v for k, v in old.items() if k != "scores"} ==
                {k: v for k, v in new.items() if k != "scores"}, "fit or rules changed")
    result = dict(stage="development_only", before=review_alf(before), after=review_alf(after))
    result["by_floor"] = {str(f): {arm: sum(trial["success"] for row in after[1:-1] if row["arm"] == arm
                                            for trial in row["scores"] if trial["floor"] == f)
                                   for arm in A_ARMS} for f in (405, 407)}
    for label, lines, path, pin in (
        ("control", before, "trace2", "f0b9f2387c8b4f01adf886e911b21012bd5cd3676a0edb6adeabde6a98c6ce18"),
        ("inspect", after, "inspect", "b85560c592281657c9961fe73c58e860c803f4ff6e6abdcb3f80d8fda8e2a19d")
    ):
        result[label] = check_trace(read(LOG/(path+".jsonl"), pin, True), lines[4])
    return result


def paired_inputs(audit, seal, index):
    roots = list(B_ROOTS)
    require(audit["bridge_released"] is False and seal["freeze"] == SOURCE and seal["phase"] == "knowledge"
            and [r["root"] for r in seal["rows"]] == [r["root"] for r in audit["rows"]] == roots
            and set(index["roots"]) == set(map(str, roots)) and index["terminal_execution"] is False,
            "missing or unpaired roots")
    bindings, totals = [], Counter()
    for row, archive in zip(audit["rows"], seal["rows"], strict=True):
        require(row["backend"] == "native" and row["ready"] is True and row["pairs"] == 78
                and all(digest(v) for v in (row["projection"], row["snapshot"], archive["sha256"])),
                "unresolved knowledge")
        counts = row["role_counts"]
        expected = {"initialization/common_K0": (39, 780), "acquisition/verified_evolution": (13, 26),
                    "confirmation/verified_evolution": (39, 780)}
        require(set(counts) == set(expected), "role drift")
        for role, (trials, cap) in expected.items():
            charge = counts[role]
            require(all(charge[key] == trials for key in ("construct", "reset", "controlled_rebuild"))
                    and charge.get("probe", 0) == (0 if trials == 13 else 39)
                    and type(charge["env_step"]) is int and 0 < charge["env_step"] <= cap, "role charge")
            totals.update(charge)
        require(sum(c["env_step"] for c in counts.values()) == row["steps"] <= 1586
                and counts["acquisition/verified_evolution"]["env_step"] == row["acquisition"], "physical charge")
        bindings.append(dict(root=row["root"], arms=["C", "D"], archive=archive["sha256"],
                             knowledge=row["projection"], snapshot=row["snapshot"], charge_each=row["steps"],
                             identities=index["roots"][str(row["root"])]))
    require(len({r["snapshot"] for r in bindings}) == len(roots) == audit["ready"]
            and totals["env_step"] == audit["steps"], "duplicate evidence or inconsistent total")
    return dict(stage="knowledge_only", bridge_released=False, charges=dict(totals),
                matched_charge_per_arm=totals["env_step"], rows=bindings)


def verified_view(row, receipt):
    from src.knowledge.evidence_v2 import fingerprint
    from experiments.crafter_knowledge_formal_producer_v1 import scope

    projection = receipt["projection"]
    require(receipt["root"] == row["root"] and receipt["backend"] == "native"
            and receipt["status"] == "sealed" and receipt["phase"] == "knowledge"
            and sum(c["env_step"] for c in receipt["counts"].values()) == row["charge_each"]
            and fingerprint(projection) == row["knowledge"]
            and set(projection) == {"wood_pickaxe", "stone_pickaxe"}
            and all(rule["cognitive_status"] == "confirmed" and rule["target"]["item"] == target
                    and rule["applicability_scope"] == scope("native") for target, rule in projection.items()),
            "crossed projection or accounting")
    return projection


def bridge(expected):
    data = read(LOG/"audit.json", expected)
    seal = read(B/"knowledge/seal.json", data["seal"])
    index = read(B/"identities/index.json", INDEX)
    bindings = paired_inputs(data, seal, index)
    projections = {}
    for row in bindings["rows"]:
        folder = B/"knowledge"/str(row["root"])
        require(folder.resolve() == folder, "archive path")
        files = read(folder/"index.json", row["archive"])
        require(files["snapshot.json"] == row["snapshot"], "snapshot mismatch")
        receipt = read(folder/"receipt.json", files["receipt.json"])
        projections[row["knowledge"]] = verified_view(row, receipt)
    return dict(bindings, seal=data["seal"], audit=expected, index=INDEX, freeze=SOURCE, projections=projections)


if __name__ == "__main__":
    require(sys.argv[1:] == ["alf"] or (len(sys.argv) == 3 and sys.argv[1] == "bridge"), "review mode")
    result = alf() if sys.argv[1] == "alf" else bridge(sys.argv[2])
    print(json.dumps(result, allow_nan=False, sort_keys=True))
