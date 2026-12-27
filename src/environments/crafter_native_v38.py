"""Expose native Crafter with the v26 observation and v34 audit interface."""

from src.environments.mars_transfer_v26 import life_for


def native_life(craft, folder, ws, limit, fast=True):
    # The shared v34 loop calls the constructor with a legacy Mars flag.
    # The environment on this lane is always Crafter.
    assert craft is False and fast
    life = life_for(True, folder, ws, limit, fast)
    assert type(life.env).__module__ == "crafter.env" and not life.env._reward
    life.info = {}
    act = life.act

    def step(action):
        obs = act(action)
        assert life.steps == life.env._step
        life.info["action"] = action
        return obs

    life.act = step
    return life
