"""Check public-only wood feature change and protected evaluation settings."""
from experiments import crafter_knowledge_skill_bridge_v2_dev3_refill_v1 as c


def test_public_adjacent_geometry_only():
    state = dict(tiles=[[0, 1, 'table'], [0, 3, 'tree'], [-1, 0, 'grass'], [1, 0, 'sand']],
                 heading=1, inventory={'wood': 0, 'stone': 1, 'wood_pickaxe': 1, 'stone_pickaxe': 0})
    values = c.encode(state, 'wood')
    assert len(values) == c.handoff.LOCAL_FEATURES == 248
    assert any(values[c.WOOD_SLICE])
    assert values == c.encode(dict(state, private_position=(71, 82), private_layout='ignored'), 'wood')
    assert values == c.encode(dict(state, inventory=dict(wood=0, stone=0, wood_pickaxe=0, stone_pickaxe=0)), 'wood')
    moved = dict(state, tiles=[x for x in state['tiles'] if x[:2] != [1, 0]] + [[1, 0, 'water']])
    assert c.encode(moved, 'wood')[c.WOOD_SLICE] != values[c.WOOD_SLICE]
    assert c.encode(state, 'stone') == c.detour.detour_features(state, 'stone', context=False)


def test_candidate_preserves_witness_and_native_denial():
    with c.scope({}, c.CANDIDATE):
        assert c.e.composition is c.witness.composition
        assert c.e.features is c.encode
        assert (c.kernel.ADAPT_LR, c.kernel.PRIOR_LR, c.kernel.TRANSFER_LR) == c.RATES


def test_v4_context_is_not_an_arm_or_room_switch():
    from experiments import crafter_knowledge_skill_bridge_v2_dev3_refill_v4 as c4
    state = dict(tiles=[[0, 3, 'tree'], [2, 1, 'table'], [0, 1, 'sand'], [0, 2, 'grass']],
                 heading=3, inventory={'wood': 0, 'stone': 1, 'wood_pickaxe': 1, 'stone_pickaxe': 0})
    changed = c4.encode(state, 'wood')
    assert changed != c.detour.detour_features(state, 'wood', context=False)
    assert changed == c4.encode(dict(state, root=1234, arm='A', layout='never read'), 'wood')
    ordinary = dict(state, inventory=dict(state['inventory'], stone=0))
    assert c4.encode(ordinary, 'wood') == c.detour.detour_features(ordinary, 'wood', context=False)
    assert c4.encode(state, 'stone') == c.detour.detour_features(state, 'stone', context=False)
