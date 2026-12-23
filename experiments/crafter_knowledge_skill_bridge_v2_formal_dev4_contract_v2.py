"""Formal dev4 arm budgets, using the signed scientific envelope."""
from experiments import crafter_knowledge_skill_bridge_v2_formal_dev4_contract_v1 as contract

p, dev, e = contract.p, contract.dev, contract.e


def arm_cap(arm):
    p.require(arm in p.ARMS, 'formal arm')
    trials, steps = map(sum, zip(*dev.meter.role_caps(arm).values(), strict=True))
    return dict.fromkeys(dev.meter.TRIAL_OPS, trials) | {
        'step': steps, 'total_updates': 192 if arm == 'A' else 288,
    }


def unitcap(key):
    root, sep, arm = key.partition('/')
    p.require(sep and root in {str(r) for r in contract.manifest.FORMAL_ROOTS}, 'formal root/arm')
    return arm_cap(arm)


def validate_unit(key, cost):
    cap = unitcap(key)
    p.require(cost.keys() == cap.keys() and all(type(v) is int and 0 <= v <= cap[k] for k, v in cost.items()),
              'formal unit physical cap')


def metering(arm, slot=None):
    role_caps = dev.meter.role_caps(arm)
    update_cap = arm_cap(arm)['total_updates']

    class Budget(e.Budget):
        def _limit(self, role, kind):
            if slot is not None:
                p.require(role == p.QUALIFICATION, 'qualification charges')
                if kind in (*dev.meter.TRIAL_OPS, 'step'):
                    return 48 if kind in dev.meter.TRIAL_OPS else 48 * (24 if slot == 'chain' else 12)
            if kind in (*dev.meter.TRIAL_OPS, 'step'):
                return role_caps[role][kind == 'step']
            p.require(kind != 'prior_update', 'no pooled update in dev4')
            return super()._limit(role, kind)

        def add(self, role, kind, amount=1):
            if kind == 'update':
                p.require(self.counts[role, kind] + amount <= update_cap, 'fixed formal unit update budget')
            super().add(role, kind, amount)

    return Budget
