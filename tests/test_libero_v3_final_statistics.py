"""Analytic fixtures for paired statistics without opening archived payloads."""
import pytest

from experiments import analyze_libero_v3_final_statistics as s


@pytest.mark.parametrize('left,right,p', [(0,0,1.), (3,0,.25), (3,1,.625), (1,3,.625), (3,3,1.)])
def test_exact_mcnemar(left,right,p):
    assert s.mcnemar(left,right) == p


def test_bootstrap_seed_and_analytic_distribution():
    data=[1,-1]
    assert s.bootstrap(data) == s.bootstrap(data, seed=20261206) == [-1.,1.]
    assert s.bootstrap([1]*10) == [1.,1.]


def test_stratified_replicates_preserve_each_stratum_size():
    data=[1,1,1,-1]
    assert s.bootstrap(data,[(0,1)]*3+[(1,1)]) == [.5,.5]
    assert s.bootstrap(data)[0] < .5


def test_common_success_steps_only():
    outcomes=[(True,True,10,20),(True,True,20,14),(False,True,300,8),(True,False,5,300)]
    cells={(0,11,i):{'l':{'success':left,'terminal_step':ls},'r':{'success':right,'terminal_step':rs}}
           for i,(left,right,ls,rs) in enumerate(outcomes)}
    summary=s.paired(cells,'l','r')
    assert [summary[k] for k in ('both_pass','only_left','only_right','both_fail')] == [2,1,1,0]
    assert summary['common_success_policy_steps'] == dict(
        n=2,left=dict(mean=15,median=15),right=dict(mean=17,median=17),
        paired_left_minus_right=dict(mean=-2,median=-2))
    assert s.paired({(0,11,0):cells[0,11,2]},'l','r')['common_success_policy_steps']['left'] is None
