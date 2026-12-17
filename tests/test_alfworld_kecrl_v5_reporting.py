"""Synthetic custody and statistics only. The scorer export does not run ALFWorld."""
import pytest

from experiments.alfworld_kecrl_v5_report import ARMS, summarize, tex
from experiments.alfworld_kecrl_v5_seals import DEFAULT_ORDER, digest, read_seal, stage1_body, stage2_body, validate_stage2, write_seal


def fixture(seed, arm, order):
    weights={"operation":"a"*64}
    physical=dict(probe=10,training=30,qualification=15,reuse=20)
    protocol={**physical,"training":50}
    body=stage1_body(dict(key=(seed,arm,order,"trivalent",0.,0.),steps=protocol,
                         native=dict(steps=physical,total=75,resets=dict(final_test=0)),qualified_module_sha256=weights,
                         target_gradient_updates=8,spt_source_gradient_updates=3 if arm in {"Full","S-only"} else 0,
                         spt_source_optimizer_updates=1 if arm in {"Full","S-only"} else 0,
                         cross_slot_qualified_module_reuses=10))
    a,b=[],[]
    for index,slot in enumerate(DEFAULT_ORDER):
        first=index<3
        last=index<{"Static":3,"K-only":5,"S-only":6,"Full":10}[arm]
        if slot=="P0":
            last=False
        a.append(dict(slot_id=slot,episode_id=str(index),success=first,steps=15))
        b.append(dict(slot_id=slot,episode_id=str(index),success=last,steps=12))
    return body,stage2_body(body,a,b,weights,weights)


def test_hash_and_paired_schema_reject_tampering(tmp_path):
    first,last=fixture(2026121101,"Full","default")
    path=tmp_path/"stage1.json"
    assert write_seal(path,first)==digest(first)
    assert read_seal(path,digest(first))==first
    with pytest.raises(ValueError,match="SHA"):
        read_seal(path,"b"*64)
    corrupted={**last,"module_sha256_after":{"operation":"c"*64}}
    with pytest.raises(ValueError,match="weight SHA"):
        validate_stage2(first,corrupted)
    with pytest.raises(ValueError,match="slots"):
        validate_stage2(first,{**last,"pairs":last["pairs"][1:]})


def test_factorial_forgetting_and_transfer_export():
    seeds=tuple(range(2026121101,2026121111))
    result=summarize([fixture(seed,arm,order) for order in ("default","reverse")
                      for seed in seeds for arm in ARMS],seeds)
    d=result["factorial"]["default"]
    full=d["arms"]["Full"]
    assert full["physical"]["total"]==75+12*(15+12)
    assert full["protocol"]["total"]==95+12*(15+12)
    assert full["spt_source_gradient_updates"]==3
    assert full["slot_bwt"]["P0"]["forgetting"]==1
    assert full["slot_bwt"]["P0"]["lost_successes"]==1
    assert full["retention_mean_on_defined_seeds"]==pytest.approx(2/3)
    assert full["bwt_steps"]==3
    interaction=d["inference"]["terminal_success"]["interaction"]
    assert interaction["difference"]==pytest.approx(2/12)
    assert interaction["exact_p"]==2/1024
    assert interaction["holm_p"]<.05
    assert d["knowledge_fwt"]["Full_vs_S-only"]["terminal_success_gain"]["difference"]==pytest.approx(4/12)
    assert result["skill_fwt"]["status"]=="pending"
    table=tex(result)
    for marker in ("per-slot BWT","Qual. gain","Full","cost interactions"):
        assert marker in table


def test_s1_matches_cold_controls_by_evolved_prior_version():
    from experiments.alfworld_kecrl_v5_report import s1_linkage
    seeds=tuple(range(2026121101,2026121111))
    results=[]
    for seed in seeds:
        for feature in ("Round 2","词元"):
            for family in ("navigate","manipulate","transfer"):
                for evolved in (False,True):
                    rows=[]
                    for spi in range(4):
                        transfer=evolved and spi>0
                        for k in (0,1,2,4,8,12):
                            rows.append(dict(spi=str(spi),version=spi if evolved else 0,k=k,
                                             passed=transfer or k>=2,query=2 if transfer or k>=2 else 0))
                    results.append(dict(seed=seed,feature=feature,family=family,evolved=evolved,rows=rows))
    linked=s1_linkage(dict(seeds=list(seeds),profile_budget=None,results=results),seeds)
    assert linked["prior_version=0"]["Round 2"]["qualification_gain_k0"]["difference"]==0
    assert linked["prior_version>=1"]["词元"]["query_gain_k0"]["difference"]==1
    assert linked["prior_version>=1"]["词元"]["first_qualifying_updates_saved"]["difference"]==2
