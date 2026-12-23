"""Synthetic regression tests for the post-seal analysis. No rollouts."""
import json
import pytest


def test_root_units():
    pytest.importorskip("scipy")
    from experiments.icml_review_evidence_v1 import sensitivity,sign_flip,holm
    with pytest.raises(ValueError):
        sensitivity([0.,1.]*640,1)
    x=sensitivity([.5]*32+[0.]*8,1)
    assert x["mean"]==pytest.approx(.4)
    assert x["ci"]==pytest.approx([.3352220474512401,.4647779525487599])
    assert x["npos"]==32 and x["ties"]==8
    assert sign_flip([1]*10)==2/1024
    with pytest.raises(ValueError):
        holm([dict(paired_values=[1]*10,exact_p=2/1024,holm_p=0)])


def test_public_binding_competing_candidates():
    pytest.importorskip("torch")
    from experiments.icml_review_transfer_v1 import Binding,parse
    from experiments.alfworld_kecrl_v4_control import request
    class Detector:
        instances={"table 1":"fixed_surface"}
        def scope(self, name):
            return self.instances[name]
    req=request("move","table 1",obj="cup 1",detector=Detector())
    assert Binding().select(None,req,["look",req.command])==req.command
    with pytest.raises(ValueError):
        Binding().select(None,req,["look"])
    with pytest.raises(ValueError):
        parse(json.dumps({"op":"enter"}))


def test_clock_geometry():
    pytest.importorskip("crafter")
    from experiments.icml_review_clock_v1 import layout, m, p
    rows=[layout(2026122201,0,n,777777+n) for n in range(24)]
    m.check_coverage(rows,[2026122201],[p.COMPOSITION])
    for k in [0,12]:
        a,b,c=[rows[k+j] for j in (0,4,8)]
        assert len({str(t["layout_target_tiles"]) for t in (a,b,c)})==3
        assert all(t["rotation"]==a["rotation"] and t["facing"]==a["facing"] for t in (a,b,c))


def test_overlap_keeps_turn_and_call_boundaries():
    pytest.importorskip("crafter")
    from experiments.icml_review_overlap_v1 import compare
    source = [[((3,), 0), ((2,), 1)]]
    target = [[((3,), 1), ((2,), 1)], [((2,), 1)]]
    assert compare(source, target, False)["matching_sequence"] == 1
    assert compare(source, target, True)["matching_sequence"] == 0
    assert compare(source, target, False)["matching_steps"] == 3
    assert compare(source, target, False)["matching_start"] == 1


def test_plot_verification_rejects_drift(tmp_path):
    pytest.importorskip("scipy")
    pytest.importorskip("matplotlib")
    from pathlib import Path
    import shutil
    from experiments.icml_review_figures_v1 import verify
    base = Path(__file__).resolve().parents[1] / "paper/icml-cn-20261220/data"
    tables = json.loads((base/"tables.json").read_bytes())
    for name in ("A6.csv", "B4.csv"):
        shutil.copyfile(base/name, tmp_path/name)
    verify(tmp_path, tables)
    tables["B"]["success_D_C"]["mean"] += .01
    with pytest.raises(ValueError):
        verify(tmp_path, tables)
