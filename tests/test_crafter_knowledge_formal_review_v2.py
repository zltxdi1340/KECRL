"""Fixed-root budget, power caveats and fail-closed formal-role admission."""
from copy import deepcopy
import builtins
import json

import pytest

from experiments import crafter_knowledge_formal_review_v2 as p


@pytest.fixture(autouse=True)
def no_native_imports(monkeypatch):
    original=builtins.__import__
    def imported(name,*args,**kwargs):
        if name=='crafter' or name.startswith('crafter.'):
            pytest.fail('central review never imports native Crafter')
        return original(name,*args,**kwargs)
    monkeypatch.setattr(builtins,'__import__',imported)


def test_exact30_budget_and_shards():
    b=p.cost(30)
    assert b['env_steps_total']==137280 and b['common_K0_steps_total']==23400
    assert b['explicit_resets_total']==10770 and b['clone_cap_total']==85800
    assert b['probe_pairs_total']==4290 and b['final_downstream_episodes_total']==1800
    assert b['acquisition_tasks_total']==4680 and b['four_shard_root_counts']==[8,8,7,7]
    assert 780+3*429+2509==4576 and b['serial_wall_cap_hours']==10
    assert b['largest_shard_wall_cap_hours']==pytest.approx(8/3)


@pytest.mark.parametrize('n',[True,False,0,-1,30.,'30'])
def test_non_root_integer_refused(n):
    with pytest.raises(ValueError):p.cost(n)


def test_power_uses_root_difference_not_15_scenes_or_development_success():
    a,b=p.sensitivity(24),p.sensitivity(30)
    assert a['power_delta20_at_sd1']<b['power_delta20_at_sd1']<.2
    assert b['delta_for80_at_sd1']==pytest.approx(.5292356151)
    assert b['sd_for80_at_delta20']==pytest.approx(.3779035165)
    assert p.sensitivity(197)['power_delta20_at_sd1']==pytest.approx(.7976886061)


@pytest.mark.parametrize('mutation',['root','shard','role_seed','access','scene'])
def test_root_namespace_and_materialization_guards(mutation):
    plan=p.root_plan()
    if mutation=='root':plan['roots'][1]['root_seed']=plan['roots'][0]['root_seed']
    elif mutation=='shard':plan['roots'][0]['shard']=1
    elif mutation=='role_seed':plan['roots'][0]['roles']['acquisition']['seed']=plan['roots'][0]['roles']['initialization']['seed']
    elif mutation=='access':plan['roots'][0]['roles']['confirmation']['payload_access']=True
    else:plan['roots'][0]['roles']['final_downstream']['scenes_materialized']=True
    with pytest.raises(ValueError):p.validate_plan(plan)


def test_original_draft_and_independent_development_metadata():
    draft,audit=p.draft_and_audit()
    assert p.pin(p.DRAFT)['sha256']==p.DRAFT_SHA
    assert draft['status']=='draft_not_frozen' and draft['execution_allowed'] is False
    d=p.decision()
    assert d['root_count']==30 and d['scientific_decision_frozen'] is True
    assert d['formal_scientific_freeze'] is d['execution_binding_complete'] is d['execution_allowed'] is False
    assert not d['power_claim_at_delta20_sd1_80_percent']
    assert d['diagnostic_effect_scope']['development_roots']==5
    assert d['diagnostic_effect_scope']['formal_primary_effect_estimated'] is False
    assert d['primary_minimum_relevant_difference']==.2


@pytest.mark.parametrize('role',p.ROLES)
def test_every_formal_role_denied_even_with_review_metadata(role):
    with pytest.raises(PermissionError,match='not a formal'):p.deny_formal_execution(role,root=p.ROOT_SEEDS[0],approved=True)


def test_namespace_plan_is_not_realized_geometry_evidence():
    plan=p.root_plan();p.validate_plan(plan)
    assert len(plan['roots'])==30 and len({v['seed'] for r in plan['roots'] for v in r['roles'].values()})==120
    assert all(v['realized_fingerprint'] is None for r in plan['roots'] for v in r['roles'].values())
    assert plan['formal_payload_access'] is False


def test_unadmitted_verification_refused_before_hash(monkeypatch):
    monkeypatch.setattr(p,'pin',lambda *_:pytest.fail('no hashing unadmitted formal paths'))
    with pytest.raises(ValueError):p.validate_verification([dict(path='/sealed/initialization.json',sha256='0'*64)])


def test_cost_accounting_keeps_common_K0_once_and_confirmation_separate():
    b=p.cost(30)
    assert b['env_steps_per_root']==143*20+4*(39*6+5*(9+13+17))
    assert b['verified_scheduled_steps_per_root']==104*20+b['nonverification_scheduled_steps_per_arm']
