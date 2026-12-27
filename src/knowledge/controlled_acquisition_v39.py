"""Inventory-level evidence from controlled tool interventions, never policy scores."""

from dataclasses import asdict
from src.knowledge.contracts import KnowledgeEvidence, Mechanism, InMemoryKnowledgeBank


def target(item):
    return {"name": "inventory_at_least", "item": item, "threshold": 1}


def collect(item, world, events):
    assert len(events) == 16 and len({r["seed"] for r in events}) == 16
    assert {(r["tool"], r["ray"]) for r in events} == {
        (t, d) for t in range(4) for d in range(4)
    }
    scope = {"world": world, "setup": "v39-isolated-ore"}
    records = []
    for r in events:
        assert r["goal"] == item
        assert (r["ray"] == r["move"]) == (r["face"] == item)
        if r["face"] != item:
            continue
        assert r["before"][item] == 0 and r["after"][item] in (0, 1)
        records.append(
            KnowledgeEvidence(
                before_state={
                    item: r["before"][item],
                    "loadout": r["tool"],
                    "face": item,
                },
                after_state={item: r["after"][item]},
                public_observation={"material": item},
                environment_scope=scope,
                intervention_metadata={"seed": r["seed"], "loadout": r["tool"]},
                evidence_validity="valid",
            )
        )
    return records


def summarize(item, world, events):
    rows = collect(item, world, events)
    scope = {"world": world, "setup": "v39-isolated-ore"}
    rules = []
    counts = []
    for tool in range(4):
        group = [e for e in rows if e.before_state["loadout"] == tool]
        hits = sum(e.after_state[item] for e in group)
        counts.append([len(group), hits])
        if len(group) >= 2 and hits == len(group):
            rules.append(
                Mechanism(
                    id=f"{world}/{item}/{tool}",
                    p_start=(
                        {"name": "loadout", "index": tool},
                        {"name": "facing", "tile": item},
                    ),
                    p_hold=(),
                    target=target(item),
                    applicability_scope=scope,
                    cognitive_status="confirmed",
                )
            )
    available = InMemoryKnowledgeBank(rules).retrieve_mechanisms(
        target(item), (), scope
    )
    return dict(
        counts=counts,
        confirmed=[m.p_start[0]["index"] for m in available],
        positive=[t for t, (n, h) in enumerate(counts) if h],
        records=[asdict(x) for x in rows],
    )


def preference(order, bank, mode):
    assert sorted(order) == list(range(4))
    if mode == "mask":
        return None
    if mode not in ("confirmed", "positive"):
        raise ValueError(mode)
    return next((t for t in order if t in bank[mode]), None)
