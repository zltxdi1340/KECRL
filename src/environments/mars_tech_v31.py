"""Controlled reset for native one-step diagnostics. No edits to the world rules."""

from src.environments.mars_open_v17 import DIRECTIONS
from src.environments.mars_transfer_v26 import life_for


def bench(folder, seed, face, stock, stations, rotation):
    life = life_for(False, folder, seed, 1)
    env = life.env
    player = env._player
    x, y = player.pos
    assert 1 <= x < 47 and 1 <= y < 47
    # Neutralize hidden diagonals in the native 3x3 crafting neighbourhood.
    for i in range(-1, 2):
        for j in range(-1, 2):
            if not (i or j):
                continue
            pos = (x + i, y + j)
            _, obj = env._world[pos]
            if obj is not None:
                env._world.remove(obj)
            env._world[pos] = "grass"
    directions = list(DIRECTIONS)
    front = directions[rotation % 4]
    player.facing = tuple(DIRECTIONS[front])
    sides = [d for d in directions if d != front]
    for idx, material in enumerate(stations):
        env._world[player.pos + DIRECTIONS[sides[(idx + rotation) % 3]]] = material
    env._world[player.pos + DIRECTIONS[front]] = face
    player.inventory.update(stock)
    life.info.update(
        inventory=player.inventory.copy(),
        player_facing=player.facing,
        semantic=env._sem_view(),
    )
    before = life.observation()
    assert before["facing"] == front and before["near"][front] == face
    assert set(stations) <= set(before["near"].values())
    return life
