"""Development-only support augmentation for observable refill contexts."""
from contextlib import contextmanager
from pathlib import Path

from experiments import crafter_knowledge_skill_bridge_v2_dev3_refill_v1 as first
from experiments import crafter_knowledge_skill_bridge_v2_dev3_refill_v2 as narrow

p, e, kernel = first.p, first.e, first.kernel
PROFILE = 'public-wood-refill-context-v4'
OUTPUT = first.OUTPUT.with_name('development-v3-cpu-ssd-refill-v4')
original_scope = first.scope


def encode(snapshot, goal):
    stock = snapshot['inventory']
    if goal == 'wood' and not stock['wood'] and stock['stone'] > 0 and stock['wood_pickaxe'] > 0:
        return narrow.encode(snapshot, goal)
    return first.detour.detour_features(snapshot, goal, context=False)


@contextmanager
def scope(frames, profile, *, support=False):
    if profile != PROFILE:
        with original_scope(frames, profile, support=support):
            yield
        return
    e0 = kernel.execution.demonstration

    def demonstration(episode, goal, *, support_labels):
        start = len(episode.steps)
        result, samples, captures = e0(episode, goal, support_labels=support_labels)
        if goal != 'wood' or result != 'success' or not support_labels:
            return result, samples, captures
        p.require(support and episode.row['role'] == p.SUPPORT, 'refill labels are support only')
        candidates, matched = {}, {}
        for snapshot in episode.observations[start:-1]:
            for sequence in first.detour.support_detour_sequences(snapshot):
                original, refill = {}, {}
                for state, action in sequence:
                    vector = encode(state, 'wood')
                    label = kernel.DIRS.index(p.rotate(*kernel.DIRS[action], vector.turn)) if action < 4 else action
                    # Counterfactual public stock is action-label invariant for
                    # collecting wood. It is used only in support supervision.
                    ref = dict(state, inventory=dict(state['inventory'], wood=0, stone=1, wood_pickaxe=1))
                    transformed = encode(ref, 'wood')
                    key = tuple(vector), label
                    original[key] = vector, action
                    if transformed != vector:
                        refill[key] = transformed, action
                if len(candidates.keys() | original.keys()) <= first.detour.SAMPLE_CAP:
                    candidates.update(original)
                    matched.update(refill)
        # Keep the earlier supervision and only add distinct refill contexts.
        return result, samples * max(1, len(candidates) // len(samples)) + list(candidates.values()) + list(matched.values()), captures

    rates = dict(zip(('ADAPT_LR','PRIOR_LR','TRANSFER_LR'), first.RATES, strict=True))
    with first.handoff.scope(frames, 'occluded-support', support=support), kernel.dev2.override(kernel, rates), \
            kernel.dev2.override(e, {'features': encode, 'composition': first.witness.composition}), \
            kernel.dev2.override(kernel.execution, {'demonstration': demonstration}):
        yield


def install():
    first.CANDIDATE, first.OUTPUT, first.scope = PROFILE, OUTPUT, scope
    first.install()


if __name__ in ('__main__', '__mp_main__'):
    install()
if __name__ == '__main__':
    first.files.commit(OUTPUT.with_name(OUTPUT.name + '-variant.json'),
                       dict(sources=[first.files.entry.pin(Path(p)) for p in (__file__, narrow.__file__)],
                            shared_clock_sha256=first.CLOCK_SHA,
                            changes='visible far-tree local features only in observable refill stock context',
                            formal_authorized=False))
    first.main()
