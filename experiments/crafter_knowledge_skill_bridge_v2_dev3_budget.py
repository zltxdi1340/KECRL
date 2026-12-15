"""Cumulative development-v3 physical reservations and durable recovery."""
from collections import Counter

from experiments import crafter_knowledge_skill_bridge_v2_dev2_recovery_v1 as files

p, e = files.p, files.entry.e
TRIAL_OPS = ('trial', 'construct', 'reset', 'rebuild')
CAPS = dict.fromkeys(TRIAL_OPS, 6400) | {'total_updates': 6144, 'step': 81408}
ORDER = files.ORDER


def role_caps(arm):
    p.require(arm in p.ARMS, 'development arm required')
    if arm == 'A':
        return dict(p.CAPS, **{p.SUPPORT: (32, 768), p.QUALIFICATION: (48, 1152)})
    return p.CAPS.copy()


def unit_caps(key):
    p.require(key in ORDER, 'development-v3 root/arm required')
    arm = key.split('/')[1]
    trials, steps = map(sum, zip(*role_caps(arm).values(), strict=True))
    return dict.fromkeys(TRIAL_OPS, trials) | {'total_updates': {'A': 192, 'B': 288, 'C': 288, 'D': 352}[arm],
                                             'step': steps}


def metering(arm, slot=None):
    class Budget(e.Budget):
        def _limit(self, role, kind):
            if slot is not None:
                p.require(role == p.QUALIFICATION, 'qualification worker cannot charge other roles')
                if kind in (*TRIAL_OPS, 'step'):
                    return 48 if kind in TRIAL_OPS else (24 if slot == 'chain' else 12) * 48
            if kind in (*TRIAL_OPS, 'step'):
                return role_caps(arm)[role][kind == 'step']
            return super()._limit(role, kind)

        def add(self, role, kind, amount=1):
            if kind in ('update', 'prior_update'):
                key = f'{p.DEV_ROOTS[0]}/{arm}'
                cap = unit_caps(key)['total_updates']
                p.require(sum(self.counts[p.SUPPORT, k] for k in ('update', 'prior_update')) + amount <= cap,
                          'development-v3 root/arm optimizer cap')
            super().add(role, kind, amount)
    return Budget


def accounting(completed, interrupted):
    p.require(set(completed) <= set(ORDER), 'development-v3 completion scope')
    lower, upper, reserved = Counter(), Counter(), Counter()
    for key, costs in completed.items():
        validate(key, costs)
        lower.update(costs)
        upper.update(costs)
    for key, loss in interrupted:
        low, high = loss['lower'], loss['upper']
        validate(key, low)
        validate(key, high)
        p.require(all(low[k] <= high[k] for k in CAPS), 'invalid interruption bounds')
        lower.update(low)
        upper.update(high)
    for key in ORDER:
        if key not in completed:
            reserved.update(unit_caps(key))
    pending = {k: upper[k] + reserved[k] for k in CAPS}
    return dict(lower={k: lower[k] for k in CAPS}, upper={k: upper[k] for k in CAPS},
                reserved_with_remaining=pending, caps=CAPS,
                within_cap=all(pending[k] <= CAPS[k] for k in CAPS))


def validate(key, costs):
    cap = unit_caps(key)
    p.require(set(costs) == set(cap) and all(type(costs[k]) is int and 0 <= costs[k] <= cap[k] for k in cap),
              'development-v3 per-unit cap or counter schema')


def interruption(directory, key):
    logs = files.interrupted_cost(directory)
    if any(row['uncertain_tail'] for row in logs['journals'].values()):
        logs['upper'] = unit_caps(key)
    validate(key, logs['lower'])
    validate(key, logs['upper'])
    return logs
