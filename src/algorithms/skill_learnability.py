"""Pre-practice probability of passing the next frozen gate, given completed attempts."""

from dataclasses import dataclass
from itertools import product
from math import prod

METHODS = ("legacy", "pooled", "family", "static", "rank", "blend")


@dataclass(frozen=True)
class SearchProfile:
    """One fixed valid action per context, shuffled once, rotate only after a miss.

    A tuple gives (number of actions, practice visits, gate checks) in a context.
    Both the practice allocation and test mix repeat on each new block.
    """

    contexts: tuple[tuple[int, int, int], ...]

    def __post_init__(self):
        if not self.contexts or any(
            len(row) != 3 or any(type(n) is not int or n <= 0 for n in row)
            for row in self.contexts
        ):
            raise ValueError("invalid visit counts")
        if prod(n for n, _, _ in self.contexts) > 100000:
            raise ValueError("profile exceeds finite enumeration limit")

    @property
    def gate(self):
        return sum(m for _, _, m in self.contexts)

    def probability(self, history: tuple[int, ...], blocks: int = 1):
        """Condition on observed totals only, never on the shuffled action order."""
        if (
            type(blocks) is not int
            or blocks < 1
            or any(type(h) is not int or not 0 <= h < self.gate for h in history)
        ):
            raise ValueError("need an unfinished trajectory and a positive horizon")

        def hits(ranks, k):
            # The gate tries the new front action after the last failed practice.
            return sum(
                m
                for r, (_, visits, m) in zip(ranks, self.contexts, strict=True)
                if r <= 1 + k * visits
            )

        den = num = 0
        for ranks in product(*(range(1, n + 1) for n, _, _ in self.contexts)):
            if all(hits(ranks, k) == h for k, h in enumerate(history, 1)):
                den += 1
                num += hits(ranks, len(history) + blocks) == self.gate
        if not den:
            raise ValueError("gate history incompatible with the search profile")
        return num / den


def forecasts(target, families, histories, profiles):
    """Only completed earlier gates from this stream are admissible inputs."""
    if target not in families or set(histories) - set(families):
        raise ValueError("unbound SPI")
    profile = profiles[families[target]]
    h = tuple(histories.get(target, ()))
    n = len(h)
    prior = profile.probability(h)
    peers = []
    for other, seq in histories.items():
        peer = profiles[families[other]]
        if (
            peer.gate != profile.gate
            or any(type(k) is not int or not 0 <= k <= peer.gate for k in seq)
            or peer.gate in seq[:-1]
        ):
            raise ValueError("inconsistent episode or gate")
        if other != target and len(seq) > n:
            peers.append(
                (
                    families[other] == families[target],
                    tuple(seq[:n]) == h,
                    int(seq[n] == peer.gate),
                )
            )

    def smooth(obs):
        return (1 + sum(obs)) / (2 + len(obs))

    matches = [y for same, match, y in peers if same and match]
    calibrated = (2 * prior + sum(matches)) / (2 + len(matches))
    return dict(
        legacy=1 / (n + 2),
        pooled=smooth([y for _, _, y in peers]),
        family=smooth([y for same, _, y in peers if same]),
        static=profile.probability(()),
        rank=prior,
        blend=calibrated,
    )
