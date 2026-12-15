"""Rerun the paired CPU matrix with a public sand-turn clock for cross-material rooms."""
from contextlib import contextmanager
from pathlib import Path

from experiments import crafter_knowledge_skill_bridge_v2_dev3_witness_v1 as base

p, e, files, kernel = base.p, base.e, base.files, base.kernel
CONFIG = p.CONFIG / f'{p.NAME}_development_v3_cpu_witness_budget_v2.json'
OUTPUT = base.synthetic.ROOT.parent / 'development-v3-cpu-witness-budget-v2'
FIRST_AUDIT = dict(path='logs/crafter-knowledge-skill-bridge-v2/development-v3-cpu-witness-budget-v1/independent-audit.json',
                   sha256='728ed4572d4bc44949a9e020f3370042bd933f16957b4e386d5e1b14162b2db8')
COMPOSITION = base.composition
COST_RULE = base.cost_rule
AUDIT = base.audit_worker
INPUTS = base.pinned_inputs


def check_config(data):
    p.require(data == dict(schema='crafter_knowledge_skill_bridge_v2_dev3_cpu_witness_budget_v2',
              scope='synthetic_development_only', native_execution_authorized=False, manifest=base.synthetic.MANIFEST,
              frozen_baseline_seal_sha256=base.BASELINE_SEAL, witness=dict(time_units=10, grass_entry_time_surcharge=1),
              cross_material=dict(time_units=17, counterbalanced_offsets=[0, 1, 2, 3], sand_entry_turn_surcharge=1),
              cross_offset_index='(preset_heading - development_root_index - scene_number // 4) % 4',
              primitive_env_step_cap=24, request_env_step_cap=12, retrain_or_requalify=False),
              'fixed synthetic v2 witness configuration')


def cost_rule(row):
    limit, grass = COST_RULE(row)
    if row['kind'] == p.STRATA[0]:
        return limit, grass
    level = (row['facing'] - p.DEV_ROOTS.index(row['root']) - row['number'] // 4) % 4
    return 17 + level, 0


def sand_clock(state, action, _):
    turn = (type(action) is int and 0 <= action < 4 and state['heading'] >= 0
            and action != state['heading'] and e.tiles(state).get(kernel.DIRS[action]) == 'sand')
    return 1 + int(turn)


def composition(row, *args):
    cross = row['kind'] == p.STRATA[1]
    with kernel.dev2.override(base, {'cost_rule': cost_rule, 'action_time': sand_clock if cross else base.action_time}):
        result = COMPOSITION(row, *args)
    return dict(result, sand_entry_turn_surcharge=int(cross))


def pinned_inputs():
    # INPUTS reads CONFIG under the scoped override and pins the common engine.
    p.read_pin(FIRST_AUDIT)
    return dict(INPUTS(), versioned_source=files.entry.pin(Path(__file__)), prior_development_audit=FIRST_AUDIT)


@contextmanager
def scope():
    with kernel.dev2.override(base, dict(CONFIG=CONFIG, OUTPUT=OUTPUT, check_config=check_config,
                    pinned_inputs=pinned_inputs, composition=composition, audit_worker=audit_worker)):
        yield


def audit_worker(*args):
    with scope():
        AUDIT(*args)


if __name__ == '__main__':
    with scope():
        base.run()
