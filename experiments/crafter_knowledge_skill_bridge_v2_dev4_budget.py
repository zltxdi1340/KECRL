"""Physical envelope for one dev4 matrix, including both qualification paths."""
from collections import Counter

from experiments import crafter_knowledge_skill_bridge_v2_dev3_budget as base

p,e,files = base.p,base.e,base.files
TRIAL_OPS,ORDER = base.TRIAL_OPS,base.ORDER


def role_caps(arm):
    caps=base.role_caps(arm)
    if arm=='D':
        caps[p.QUALIFICATION]=(336,4032)
    return caps


def unit_caps(key):
    p.require(key in ORDER, 'development root/arm')
    arm=key[-1]
    trials,steps=map(sum,zip(*role_caps(arm).values(),strict=True))
    return dict.fromkeys(TRIAL_OPS,trials)|dict(step=steps,total_updates=192 if arm=='A' else 288)


CAPS=dict(sum((Counter(unit_caps(k)) for k in ORDER),Counter()))


def metering(arm,slot=None):
    class Budget(e.Budget):
        def _limit(self,role,kind):
            if slot is not None:
                p.require(role==p.QUALIFICATION, 'qualification charges')
                if kind in (*TRIAL_OPS,'step'):
                    return 48 if kind in TRIAL_OPS else 48*(24 if slot=='chain' else 12)
            if kind in (*TRIAL_OPS,'step'):
                return role_caps(arm)[role][kind=='step']
            p.require(kind!='prior_update','no pooled update in dev4')
            return super()._limit(role,kind)

        def add(self,role,kind,amount=1):
            if kind=='update':
                p.require(self.counts[role,kind]+amount<=unit_caps(f'{p.DEV_ROOTS[0]}/{arm}')['total_updates'],
                          'fixed unit update budget')
            super().add(role,kind,amount)
    return Budget


def validate(key,cost):
    cap=unit_caps(key)
    p.require(set(cost)==set(cap) and all(type(v) is int and 0<=v<=cap[k] for k,v in cost.items()),
              'dev4 unit cap')


def accounting(completed,interrupted):
    p.require(set(completed)<=set(ORDER),'dev4 roots')
    lo,hi=Counter(),Counter()
    for key,cost in completed.items():
        validate(key,cost)
        lo.update(cost);hi.update(cost)
    for key,loss in interrupted:
        low,high=loss['lower'],loss['upper']
        validate(key,low);validate(key,high)
        p.require(all(low[k]<=high[k] for k in CAPS),'interrupted bounds')
        lo.update(low);hi.update(high)
    reserv = hi+sum((Counter(unit_caps(k)) for k in ORDER if k not in completed),Counter())
    return dict(lower={k:lo[k] for k in CAPS},upper={k:hi[k] for k in CAPS},caps=CAPS,
                reserved_with_remaining={k:reserv[k] for k in CAPS},
                within_cap=all(reserv[k]<=CAPS[k] for k in CAPS))


def interruption(directory,key):
    labels=(*p.SLOTS,'chain','wood_refill-reuse')
    candidates=[directory/'physical.jsonl',*(directory/f'qualification-{slot}'/'physical.jsonl' for slot in labels)]
    journals={str(path.relative_to(directory)):dict(pin=files.entry.pin(path),**files.ledger_prefix(path))
              for path in candidates if path.is_file()}
    low,high=(files.budget(files.add_rows(x[k] for x in journals.values())) for k in ('finished','began'))
    if any(x['uncertain_tail'] for x in journals.values()):
        high=unit_caps(key)
    validate(key,low);validate(key,high)
    return dict(lower=low,upper=high,journals=journals)
