"""Conditioned raw responses from public observations. No Module statistics."""

from collections import Counter
from src.knowledge.contracts import KnowledgeEvidence
from src.skills.mars_tech_v31 import RESOURCES, TOOLS, STATIONS, SCOPE, change


def context(o, action):
    # A station outside the four observed cells is unknown, not absent.
    return (
        action,
        o["near"][o["facing"]],
        tuple(sorted(set(o["near"].values()) & set(STATIONS))),
        tuple(o["inventory"][k] for k in (*RESOURCES, *TOOLS)),
    )


def transition(a, action, b, identity):
    def snapshot(o):
        return dict(
            front=o["near"][o["facing"]],
            near=dict(o["near"]),
            inventory={k: o["inventory"][k] for k in (*RESOURCES, *TOOLS)},
            dead=o["dead"],
        )

    return KnowledgeEvidence(
        snapshot(a),
        snapshot(b),
        dict(action=action, delta=change(a, b)),
        SCOPE,
        dict(identity=identity, steps=1),
        (
            "confounded"
            if a["sleeping"]
            or a["dead"]
            or b["dead"]
            or a["pos"] != b["pos"]
            or a["facing"] != b["facing"]
            else "valid"
        ),
    )


class ConditionalEvidence:
    def __init__(self):
        self.seen = set()
        self.rows = []
        self.count = Counter()
        self.hits = Counter()

    def add(self, identity, a, action, b):
        if not identity or identity in self.seen:
            raise ValueError("duplicate evidence identity")
        row = transition(a, action, b, identity)
        self.seen.add(identity)
        self.rows.append(row)
        if row.evidence_validity != "valid":
            return
        key = context(a, action)
        for item in (*RESOURCES, *TOOLS):
            if a["inventory"][item] < 9:
                self.count[key, item] += 1
                self.hits[key, item] += int(b["inventory"][item] > a["inventory"][item])
        for material in (*STATIONS, "stone"):
            if key[1] != material:
                self.count[key, "place/" + material] += 1
                self.hits[key, "place/" + material] += int(
                    b["near"][a["facing"]] == material
                )
