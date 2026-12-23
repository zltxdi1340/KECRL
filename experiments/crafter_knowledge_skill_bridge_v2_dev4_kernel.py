"""Dev4 policy stays neural; new labels describe already-facing support contacts."""
from contextlib import contextmanager

from experiments import crafter_knowledge_skill_bridge_v2_dev3_oscillation_v1 as detour
from experiments import crafter_knowledge_skill_bridge_v2_dev3_witness_v2 as witness

base,p,e=detour.base,detour.p,detour.e
RATE=.018


def contact_examples(snapshots):
    # Synthesize only the directional history on public known walkable cells
    # immediately next to a visible tree. Never query layout IDs or hidden tiles.
    examples={}
    for state in snapshots:
        grid=e.tiles(state)
        for tree,tile in sorted(grid.items()):
            if tile!='tree':
                continue
            for heading,(dx,dy) in enumerate(detour.DIRS):
                stand=tree[0]-dx,tree[1]-dy
                if stand!=(0,0) and grid.get(stand) not in ('grass','sand'):
                    continue
                overlap=detour.projected_view(grid,stand)
                if overlap.get((dx,dy))!='tree':
                    continue
                sample=dict(inventory=state['inventory'],heading=heading,
                            tiles=[[*cell,mat] for cell,mat in sorted(overlap.items())])
                features=e.features(sample,'wood')
                examples.setdefault(tuple(features),(features,4))
    return list(examples.values())[:8]


@contextmanager
def scope(first,*,support=False):
    override=base.dev2.override
    with detour.scope(first,'detour-sequence',support=support), override(e,{'composition':witness.composition}):
        prior_demo=base.execution.demonstration

        def demonstration(episode,goal,*,support_labels):
            start=len(episode.steps)
            result,samples,captures=prior_demo(episode,goal,support_labels=support_labels)
            if goal=='wood' and result=='success' and support_labels and episode.row['slot']=='wood_open':
                p.require(support and episode.row['role']==p.SUPPORT,'contact labels restricted to support')
                examples=contact_examples(episode.observations[start:-1])
                samples=samples+examples
            return result,samples,captures

        with override(base.execution,{'demonstration':demonstration}), override(base,dict(
                ADAPT_LR=RATE, PRIOR_LR=RATE, TRANSFER_LR=RATE)):
            yield
