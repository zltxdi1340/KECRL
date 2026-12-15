"""SSD-only synthetic candidate for public wood handoff and frozen reuse."""
from contextlib import contextmanager
from pathlib import Path

from experiments import crafter_knowledge_skill_bridge_v2_dev3_synthetic as synth
from experiments import crafter_knowledge_skill_bridge_v2_dev3_witness_v2 as witness

p, e, kernel, files = synth.p, synth.e, synth.kernel, synth.files
detour = synth.detour
handoff = detour.handoff
original_scope = synth.scope
original_run = synth.run
BASE = 'detour-sequence'
CANDIDATE = 'public-wood-action-geometry-v1'
RATES = detour.PROFILES[BASE]
OUTPUT = synth.ROOT.parent / 'development-v3-cpu-ssd-refill-v1'
GRANT = witness.base.AUTHORIZATION
CLOCK_SHA = '019715478644c7eeab2c0e79e64c56a6bf509059f257bc95977f1a73a8b0ebb8'
WOOD_SLICE = slice(20, 20 + 5 * handoff.LOCAL_WIDTH)


def encode(snapshot, goal):
    vector = detour.detour_features(snapshot, goal, context=True)
    if goal == 'wood':
        grid, heading, _ = kernel.orient_grid(e.tiles(snapshot), goal, snapshot['heading'])
        # Use reserved wood channels. Describe only immediate public geometry;
        # no action label, global location, route, or prior inventory signature.
        vector[WOOD_SLICE] = handoff.action_geometry(grid, heading, 'tree', [])
    return vector


@contextmanager
def scope(first, profile, *, support=False):
    if profile != CANDIDATE:
        with original_scope(first, profile, support=support):
            yield
        return
    base_demo = kernel.execution.demonstration

    def demonstration(episode, goal, *, support_labels):
        start = len(episode.steps)
        status, samples, captures = base_demo(episode, goal, support_labels=support_labels)
        if goal != 'wood' or status != 'success' or not support_labels:
            return status, samples, captures
        p.require(support and episode.row['role'] == p.SUPPORT, 'wood labels are support only')
        candidates = {}
        for snapshot in episode.observations[start:-1]:
            for sequence in detour.support_detour_sequences(snapshot):
                additions = {}
                for state, action in sequence:
                    vector = encode(state, 'wood')
                    label = kernel.DIRS.index(p.rotate(*kernel.DIRS[action], vector.turn)) if action < 4 else action
                    additions.setdefault((tuple(vector), label), (vector, action))
                if len(candidates.keys() | additions.keys()) <= detour.SAMPLE_CAP:
                    candidates.update(additions)
        augmented = list(candidates.values())
        return status, samples * max(1, len(augmented) // len(samples)) + augmented, captures

    rates = dict(zip(('ADAPT_LR', 'PRIOR_LR', 'TRANSFER_LR'), RATES, strict=True))
    with handoff.scope(first, 'occluded-support', support=support), kernel.dev2.override(kernel, rates), \
            kernel.dev2.override(e, {'features': encode, 'composition': witness.composition}), \
            kernel.dev2.override(kernel.execution, {'demonstration': demonstration}):
        yield


def install():
    # Each spawned worker also imports this entry point and installs this scope.
    synth.scope = scope
    synth.PROFILES = dict(synth.PROFILES, **{CANDIDATE: RATES})
    # The unchanged synthetic runner uses this table to describe dimensions and
    # source modules; the actual closure is independently pinned below.
    synth.detour.PROFILES = dict(synth.detour.PROFILES, **{CANDIDATE: RATES})


def main():
    p.require(p.ROOT == Path('/home/zl202621/kecrl_ssd/KECRL'), 'SSD checkout only')
    p.require(p.read_pin(GRANT)['admission']['formal_execution_authorized'] is False,
              'development grant only')
    witness.check_config(p.read(witness.CONFIG, CLOCK_SHA))
    install()
    closure = OUTPUT.with_name(OUTPUT.name + '-inputs-v2.json')
    files.commit(closure, dict(scope='synthetic_development_only', native_authorized=False,
        source=files.entry.pin(Path(__file__)), source_dependencies=[files.entry.pin(Path(module.__file__))
            for module in (synth, kernel, detour, handoff, witness, witness.base)],
        grant=GRANT, clock=files.entry.pin(witness.CONFIG), manifest=synth.MANIFEST,
        profile=CANDIDATE, rates=list(RATES), dimensions=handoff.LOCAL_FEATURES,
        max_virtual_trials=5280, max_cpu_updates=4480, max_virtual_steps=71808,
        native_trials=0, native_steps=0, gpu_updates=0))
    original_run(OUTPUT, CANDIDATE)


if __name__ == '__mp_main__':
    install()
elif __name__ == '__main__':
    main()
