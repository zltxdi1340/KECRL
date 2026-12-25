"""Independent do-interventions for scoring only. Never pass this view to learners."""

from src.environments.mars_life_v19 import LifeMars
from src.environments.mars_blind_v20 import BlindMars
from src.algorithms.mars_open_v17 import DELTAS


def fixture(folder, ws, cs, condition, action):
    from mars.objects import Zombie

    wrapper = BlindMars(folder, ws, cs, 24)
    life = wrapper._world
    player = life.env._player
    world = life.env._world
    if condition in ("food", "drink", "energy"):
        player.inventory[condition] = 0
    if condition == "danger":
        pos = player.pos + player.facing
        _, obj = world[pos]
        if obj is not None:
            world.remove(obj)
        world[pos] = "grass"
        world.add(Zombie(world, pos, player))
    life.info.update(inventory=player.inventory.copy(), semantic=life.env._sem_view())
    wrapper._obs = life.observation()
    initial = wrapper.view()
    code = wrapper._codec
    a = code._actions.index(action)
    noop = code._actions.index("noop")
    obs = initial
    events = []
    while not life.done:
        obs, _ = wrapper.step(None if obs["busy"] else (a if not events else noop))
        events.append(obs)
    h = code._channels.index("health")
    return dict(
        seed=ws,
        condition=condition,
        action=a,
        initial=initial,
        events=events,
        y=int(any(e["values"][h] < initial["values"][h] for e in events)),
        h=h,
        map_sha=life.initial,
    )


def response(folder, ws, tile, channel, kind):
    life = LifeMars(folder, ws, 1, True)
    player = life.env._player
    world = life.env._world
    pos = player.pos + player.facing
    _, obj = world[pos]
    if obj is not None:
        world.remove(obj)
    world[pos] = tile
    player.inventory["drink"] = 6
    life.info.update(inventory=player.inventory.copy(), semantic=life.env._sem_view())
    before = life.observation()
    assert before["near"][before["facing"]] == tile
    after = life.act("do" if kind == "do" else "move_" + before["facing"])
    y = (
        after["inventory"][channel] > before["inventory"][channel]
        if kind == "do"
        else after["pos"] != before["pos"] and not after["dead"]
    )
    return dict(
        seed=ws,
        tile=tile,
        kind=kind,
        field=channel if kind == "do" else "reach",
        y=int(y),
        initial=before,
        events=[after],
        map_sha=life.initial,
    )
