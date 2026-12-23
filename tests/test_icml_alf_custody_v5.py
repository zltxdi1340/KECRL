"""Synthetic stream custody tests. No ALFWorld reset or data read."""
from copy import deepcopy

import pytest

from experiments import icml_alf_custody_v5 as c


def pool():
    games = {}
    for floor, n in c.COUNTS.items():
        names = [f"train/task-{floor}/{i}/game.tw-pddl" for i in range(n)]
        games[floor] = sorted(names, key=lambda g: c.dev.sha(f"{c.SEED}:{g}".encode()))
    return games


def test_fixed_order_and_seeds():
    data = pool()
    games, panel = c.allocate(data)
    assert list(map(int, panel)) == c.FOLDS["panel"]
    assert all(rows == data[int(f)][:2] for f, rows in panel.items())
    streams = [c.schedule(r, games) for r in c.ROOTS]
    assert len(set(r["policy_seed"] for r in streams)) == 40
    assert all(set(r["sources"]) == set(games["413"]) and r["support"] in games["414"] for r in streams)
    assert len({(tuple(r["sources"]), r["support"]) for r in streams}) == 6
    with pytest.raises(ValueError):
        c.schedule(c.dev.ROOTS[0], games)
    data[417].reverse()
    with pytest.raises(ValueError):
        c.allocate(data)


def test_duplicate_or_historical_bytes_and_foreign_role():
    games, panel = c.allocate(pool())
    paths = sum(games.values(), []) + sum(panel.values(), [])
    pins = {p:c.dev.sha(p.encode()) for p in paths}
    c.validate(games, panel, pins, set())
    with pytest.raises(ValueError):
        c.validate(games, panel, pins, {pins[paths[-1]]})
    pins[paths[-1]] = pins[paths[0]]
    with pytest.raises(ValueError):
        c.validate(games, panel, pins, set())
    data = pool()
    data[421][0] = panel["417"][0]
    with pytest.raises(ValueError):
        c.allocate(data)


def sample():
    games, _ = c.allocate(pool())
    plan = dict(games=games, streams=[c.schedule(r, games) for r in c.ROOTS])
    ledger = c.v.InteractionLedger(c.LIMIT)
    game = games["406"][0]
    idx = ledger.reset("knowledge_acquisition", game=game, kind="probe", key="start")
    ledger.charge("probe", idx)
    ledger.events[-1].update(reward=0, terminated=False, truncated=False)
    def rows(game, names):
        return {k:dict(case=dict(game=game, floor=c.v.floor_of(game), prefix=[], operation=k.split("/")[0],
                                 r="table"), key=k) for k in names}
    support = {g:rows(g, c.dev.GATES - {c.TARGET} | {c.SOURCE}) for g in games["413"]}
    support.update({g:rows(g, {c.TARGET}) for g in games["414"]})
    qual = {str(f):rows(games[str(f)][0], c.dev.GATES) for f in c.FOLDS["qualification"]}
    info = dict(probe=dict(recipe=dict(game=game), paired=[True, True]), support=support, qualification=qual)
    return plan, dict(prefixes=info, cost=ledger.snapshot(), events=ledger.events)


def test_prefix_coverage_and_tampering():
    plan, receipt = sample()
    c.validate_prefixes(plan, receipt)
    for mutation in (
        lambda r: r["prefixes"]["qualification"]["416"].pop(c.TAKE),
        lambda r: r["prefixes"]["qualification"]["416"][c.TARGET]["case"].update(floor=427),
        lambda r: r["prefixes"]["qualification"]["421"][c.TARGET].update(key="other"),
        lambda r: r["prefixes"]["probe"].update(paired=[True, False]),
        lambda r: r["events"][0].update(game=pool()[417][0]),
        lambda r: r["events"][1].update(episode=-1),
        lambda r: r["cost"].update(total=3),
    ):
        tampered = deepcopy(receipt)
        mutation(tampered)
        with pytest.raises(ValueError):
            c.validate_prefixes(plan, tampered)


def test_append_only_and_pin(tmp_path):
    path = tmp_path/"records"
    pin = c.save(path, c.RELEASE)
    assert not any(c.read(path, pin).values())
    with pytest.raises(FileExistsError):
        c.save(path, {})
    with pytest.raises(ValueError):
        c.read(path, "0"*64)
