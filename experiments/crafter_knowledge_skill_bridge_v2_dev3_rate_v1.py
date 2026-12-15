"""CPU-only matched cold-start rate sweep for the qualified detour encoder."""
from contextlib import contextmanager

from experiments import crafter_knowledge_skill_bridge_v2_dev3_oscillation_v1 as detour

REFERENCE = 'detour-sequence-low-rate'
PRIOR_RATE, TRANSFER_RATE = detour.PROFILES[REFERENCE][1:]
PROFILES = {
    'detour-cold-lr-008': (0.008, PRIOR_RATE, TRANSFER_RATE),
    'detour-cold-lr-005': (0.005, PRIOR_RATE, TRANSFER_RATE),
    'detour-cold-lr-003': (0.003, PRIOR_RATE, TRANSFER_RATE),
}


@contextmanager
def scope(first, profile, *, support=False):
    cold_rate, _, _ = PROFILES[profile]
    base = detour.base
    with detour.scope(first, REFERENCE, support=support), base.dev2.override(base, {'ADAPT_LR': cold_rate}):
        yield
