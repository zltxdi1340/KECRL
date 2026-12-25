"""Diagnostic layout pair for testing native station reach at a map boundary."""

from src.environments.mars_open_v17 import DIRECTIONS, SIZE
from src.environments.mars_transfer_v26 import life_for


def station_pair(folder, seed, side, at_edge, rep, stock, stations):
    life = life_for(False, folder, seed, 1)
    p = life.env._player
    world = life.env._world
    dx, dy = DIRECTIONS[side]
    x, y = (SIZE // 2, SIZE // 2)
    if at_edge:
        if dx:
            x = 0 if dx < 0 else SIZE - 1
        if dy:
            y = 0 if dy < 0 else SIZE - 1
    for i in range(max(x - 1, 0), min(SIZE, x + 2)):
        for j in range(max(y - 1, 0), min(SIZE, y + 2)):
            _, obj = world[i, j]
            if obj is not None and obj is not p:
                world.remove(obj)
            world[i, j] = "grass"
    if tuple(p.pos) != (x, y):
        world.move(p, (x, y))
    life.start = p.pos.copy()
    remaining = [d for d in DIRECTIONS if d != side]
    p.facing = DIRECTIONS[remaining[rep]]
    for k, b in enumerate(stations):
        world[p.pos + DIRECTIONS[remaining[(k + rep) % 3]]] = b
    p.inventory.update(stock)
    life.info.update(
        player_pos=p.pos,
        inventory=p.inventory.copy(),
        player_facing=p.facing,
        walk_in="grass",
        semantic=life.env._sem_view(),
    )
    o = life.observation()
    assert (o["near"][side] == "edge") == at_edge
    assert set(stations) <= set(o["near"].values())
    return life
