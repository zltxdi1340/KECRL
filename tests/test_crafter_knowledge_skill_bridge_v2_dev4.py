from collections import Counter
from types import SimpleNamespace
import pytest

from experiments import crafter_knowledge_skill_bridge_v2_dev4_development as d
from experiments import crafter_knowledge_skill_bridge_v2_dev4_budget as meter
from experiments import crafter_knowledge_skill_bridge_v2_dev4_kernel as k
from experiments import crafter_knowledge_skill_bridge_v2_dev4_entry as entry

p,e=d.p,d.e


def actor(tag):
    return SimpleNamespace(sha256=tag,parameter_sha256=tag,unchanged=lambda:True)


def receipt(slot, policy, successes):
    trials=[dict(scene_id=str(i),status='success' if i<successes else 'failure',
                 handoff_observed=True,preset_heading=i%4) for i in range(48)]
    return dict(slot=slot,weights=policy.sha256,before=policy.sha256,after=policy.sha256,
                trials=trials,assessment=e.verdict(trials))


@pytest.mark.parametrize('successes,expected',[(43,False),(44,True),(48,True)])
def test_qualification_actual_wilson_boundary(successes,expected):
    assert (receipt('wood_refill',actor('old'),successes)['assessment']['status']=='passed')==expected


@pytest.mark.parametrize('old_successes,new_successes,expected_updates,expected_trials',[
    (48,48,0,48),(40,48,48,96),(40,40,48,96)])
def test_real_registration_and_full_fallback_charges(old_successes,new_successes,expected_updates,expected_trials):
    old,fresh=actor('old'),actor('fresh')
    bank=e.SkillBank();bank.register('wood_open',old,receipt('wood_open',old,48))
    charges=meter.metering('D')()
    events=Counter()

    def qualify(selected,stage):
        for i in range(48):
            charges.call(p.QUALIFICATION,'trial',str(i))
            for _ in range(12):
                charges.call(p.QUALIFICATION,'step',str(i))
        events[stage]+=1
        return receipt('wood_refill',selected,old_successes if stage=='reuse' else new_successes)

    def fit():
        for i in range(48):
            charges.call(p.SUPPORT,'update',str(i))
        return fresh

    selected,final,probe=d.qualify_or_adapt(old,[1],fit,qualify,bank)
    assert events==Counter(reuse=1,**({'final':1} if expected_updates else {}))
    assert charges.counts[p.QUALIFICATION,'trial']==expected_trials
    assert charges.counts[p.QUALIFICATION,'step']==12*expected_trials
    assert charges.counts[p.SUPPORT,'update']==expected_updates
    assert ('wood_open','wood_refill') in bank.extensions if selected is old else not bank.extensions
    assert ('wood_refill' in bank.entries) == (selected is fresh and new_successes==48)
    assert final['weights']==selected.sha256 and probe['weights']=='old'


def test_dev4_caps_include_double_qualification_without_adding_updates():
    assert meter.CAPS['step']==74112
    assert meter.CAPS['trial']==5472
    assert meter.CAPS['total_updates']==4224
    assert meter.unit_caps(f'{p.DEV_ROOTS[0]}/D')['trial']==448
    b=meter.metering('D')()
    b.add(p.QUALIFICATION,'trial',336)
    with pytest.raises(ValueError,match='phase budget'):
        b.add(p.QUALIFICATION,'trial')
    with pytest.raises(ValueError,match='no pooled'):
        b.add(p.SUPPORT,'prior_update')
    assert entry.subid('wood_refill','reuse')!=entry.subid('wood_refill','final')
    with pytest.raises(ValueError):
        entry.subid('stone_far','reuse')


def test_support_contact_label_includes_visible_blocked_turn_then_do():
    stock=dict(wood=0,stone=0,wood_pickaxe=0,stone_pickaxe=0)
    state=dict(tiles=[[2,0,'tree'],[1,0,'grass'],[0,1,'table']],heading=2,inventory=stock)
    with k.scope(None,support=True):
        samples=k.contact_examples([state])
        assert samples and all(action==4 and len(features)==248 for features,action in samples)
        assert k.contact_examples([dict(state,tiles=[[2,0,'tree'],[1,0,'water']])])==[]
