"""The v3.7 clean detector recognises native examination of unaltered receptacle objects."""

import re

from src.environments.alfworld_kecrl_adapter_v1 import ENTITY, PublicDetector
from src.environments.alfworld_kecrl_adapter_v3 import episode_factory


class CleanPublicDetector(PublicDetector):
    def _update(self, sentence, previous):
        super()._update(sentence, previous)
        if match := re.fullmatch(rf"this is a normal ({ENTITY})", sentence):
            self._qualities(match[1], ())


def clean_episode_factory(split, root, ledger, *, roles, limit):
    opening = episode_factory(split, root, ledger, roles=roles, limit=limit)

    def open_episode(game, role, kind):
        adapter = opening(game, role, kind)
        adapter._detector = CleanPublicDetector()
        return adapter

    return open_episode
