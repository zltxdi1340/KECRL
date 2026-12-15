"""CPU-only coverage for the version-bound native witness adapter."""
import pytest

from experiments import crafter_knowledge_skill_bridge_v2_dev3_native_witness_v2 as run

p, kernel, witness = run.p, run.kernel, run.witness


def test_signed_witness_checks_the_exact_cpu_matrix():
    refs, _, fit = run.evidence(full=True)
    assert fit['handoff_profile'] == 'detour-sequence'
    assert fit['encoder'] == 248
    assert refs['clock']['path'].endswith('cpu_witness_budget_v2.json')


def test_native_worker_scope_installs_the_same_clock_and_profile_without_a_device():
    original = kernel.e.composition
    data = {'manifest': run.runner.synthetic.MANIFEST}
    with run.scope():
        with run.runner.worker_scope(data, {}, run.LOG, run.OUT, run.WEIGHTS, 'D', None):
            assert kernel.e.composition is witness.composition
            assert (kernel.ADAPT_LR, kernel.PRIOR_LR, kernel.TRANSFER_LR) == (.018, .018, .010)
            meter = kernel.e.Budget()
            meter.add(p.SUPPORT, 'update', 288)
            meter.add(p.SUPPORT, 'prior_update', 64)
            with pytest.raises(ValueError, match='optimizer cap'):
                meter.add(p.SUPPORT, 'update')
        with run.runner.worker_scope(data, {}, run.LOG, run.OUT, run.WEIGHTS, 'D', 'wood_refill'):
            assert kernel.e.composition is witness.composition
            with pytest.raises(ValueError, match='qualification worker'):
                kernel.e.Budget().add(p.SUPPORT, 'step')
    assert kernel.e.composition is original


def test_audit_replays_the_exact_profile_and_collects_separate_task_time(monkeypatch):
    def stub(*args):
        assert kernel.e.composition is witness.composition
        assert kernel.ADAPT_LR == .018
        return {'gate': {'passed': False}}

    monkeypatch.setattr(run, 'BASE_ASSESS', stub)
    row = dict(arm='C', trace=[None, None], task_time=3)
    report = run.assess([{'terminal': [row]}], {}, {}, None, None, {})
    assert report['task_time_totals']['C'] == {'task_time': 3, 'composition_steps': 2}
    assert report['gate']['passed'] is False
    assert report['formal_execution_authorized'] is False


def test_legacy_cost_namespace_blocks_new_native_authorization(tmp_path, monkeypatch):
    for name in ('OUT', 'LOG', 'WEIGHTS'):
        monkeypatch.setattr(run, name, tmp_path / name / run.NAMESPACE)
    run.reject_competing_namespace()
    run.LOG.with_name('development-v3').mkdir(parents=True)
    with pytest.raises(ValueError, match='cumulative-cost'):
        run.reject_competing_namespace()


def test_new_audit_adapter_replays_all_sealed_cpu_units():
    run.runner.synthetic.cpu()
    pinned = run.fixed_pins()
    seal = p.read_pin(pinned['seal'])
    units = [p.read_pin(ref) for ref in seal['units']]
    previous = p.read_pin(run.runner.REUSED_IDENTITY)
    manifest = p.read_pin(previous['manifest'])
    ground = kernel.e.public.Ground(run.runner.synthetic.ASSETS)
    first = run.runner.synthetic.first_frames(manifest['rows'], ground)
    with kernel.dev2.override(kernel.e.public, {'Native': run.runner.synthetic.deny_native}):
        result = run.assess(units, manifest, p.projections(), witness.base.weight_blob, ground, first)
    assert p.canonical(result['gate']) == p.canonical(p.read_pin(pinned['audit'])['gate'])
    assert result['units'] == 16 and result['episodes'] == 384
    assert sum(row['composition_steps'] for row in result['task_time_totals'].values()) == 3193
    assert sum(row['task_time'] for row in result['task_time_totals'].values()) == 3762
