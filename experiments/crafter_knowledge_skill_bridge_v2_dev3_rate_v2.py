"""CPU-only bisection of the wood_second qualification transition."""
from contextlib import contextmanager

from experiments import crafter_knowledge_skill_bridge_v2_dev3_rate_v1 as previous

PROFILE = 'detour-cold-lr-004'
PROFILES = {PROFILE: (0.004, previous.PRIOR_RATE, previous.TRANSFER_RATE)}


@contextmanager
def scope(first, profile, *, support=False):
    base = previous.detour.base
    with previous.scope(first, 'detour-cold-lr-005', support=support), \
         base.dev2.override(base, {'ADAPT_LR': PROFILES[profile][0]}):
        yield
