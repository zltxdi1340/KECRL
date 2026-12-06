"""One-time held-out comparison metadata and sealed-role guards."""
import pytest
import torch

from experiments import libero_v3_adam_reptile_heldout_protocol as p
from experiments import libero_v3_adam_reptile_heldout_eval as ev
from experiments import run_libero_v3_adam_reptile_heldout as train


def test_decision_preserves_failed_validation():
    d=p.decision_record()
    assert not d['original_validation_passed'] and d['original_validation_gate']=={'R_vs_C_seed_2026120402':-2}
    assert d['candidate']==p.R and d['comparators']==[p.C,p.A]
    assert not d['retest_allowed'] and not d['qualification_authorized']


def test_scope_and_priors():
    cfg=p.make_science()
    assert set(p.inputs(cfg,'train')['sources'])==set(p.inputs(cfg,'eval'))=={'5','8','9'}
    assert list(p.ROWS)==list(range(20,40)) and len(p.jobs())==540
    assert [(x['seed'],x['arm']) for x in cfg['source_lineage']['sources']]==[(s,a) for s in p.SEEDS for a in (p.C,p.R)]
    assert train.caps(cfg)['source_outer']==0
    assert ev.caps(cfg)['native_steps']==164700


def test_barrier_and_whole_hdf_hash_rejected():
    cfg=p.make_science()
    ins=p.inputs(cfg,'train')
    g=train.PayloadGate(cfg,ins)
    with pytest.raises(ValueError):
        with g.support(5):
            raise AssertionError
    g.priors_loaded=True
    with g.support(5):
        with pytest.raises(PermissionError):
            g.operation(ins['sources']['5']['path'],'hash')
    with pytest.raises(ValueError):
        with g.support(2):
            raise AssertionError


def test_sampling_determination():
    rng=torch.Generator().manual_seed(p.SEEDS[2]+9*10000+777)
    expected=[{'support':torch.randint(0,19,(8,),generator=rng).tolist()} for _ in range(500)]
    assert p.target_plan(p.SEEDS[2],9,19)==expected


@pytest.mark.parametrize('winner',[p.A,p.C,p.R])
def test_complete_paired_outcomes_without_gate_rewrite(winner):
    jobs=p.jobs()
    rows=[dict(j,success=j['arm']==winner and j['initial_state_index']<25) for j in jobs]
    out=p.summarize(rows)
    assert out==ev.independent_decision(rows)
    assert out['successes'][winner]==45 and not out['validation_passed'] and not out['retest_authorized']
    with pytest.raises(ValueError):
        p.summarize(rows[:-1])
