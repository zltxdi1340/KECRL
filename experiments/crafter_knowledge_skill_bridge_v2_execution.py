"""Development execution kernel. Frozen Policy is the only composition action source."""
from collections import Counter
from dataclasses import dataclass
from io import BytesIO
import base64
import math
import zlib

import numpy as np

from experiments import crafter_knowledge_skill_bridge_v2_protocol as p
from experiments import crafter_knowledge_skill_bridge_v1_formal_policy as public
from src.skills.contracts import ImplementationContract, InMemorySkillLibrary, TransitionRequest
from src.skills.models import InMemoryQualifiedSkillLibrary, QualificationConfig, SPI, SPT

ACTIONS = ('move_left', 'move_right', 'move_up', 'move_down', 'do', 'make_wood_pickaxe', 'make_stone_pickaxe')
ITEMS = ('wood', 'stone', 'wood_pickaxe', 'stone_pickaxe', 'health')
CRAFT = {'wood_pickaxe': 5, 'stone_pickaxe': 6}
MATERIAL = {'wood': 'tree', 'stone': 'stone', 'wood_pickaxe': 'table', 'stone_pickaxe': 'table'}
FAMILY = SPT(p.NAME, p.NAME, '2', {'actions': ACTIONS})
Z95 = 1.959963984540054


class Budget:
    def __init__(self, journal=None):
        self.counts = Counter()
        self.journal = journal
        self.sequence = 0

    def _limit(self, role, kind):
        trials, steps = p.CAPS[role]
        if kind in ('trial', 'construct', 'reset', 'rebuild'):
            return trials
        if kind == 'step':
            return steps
        if kind in ('update', 'prior_update') and role == p.SUPPORT:
            return 64 if kind == 'prior_update' else 384
        raise ValueError(f'unknown accounting operation {role}/{kind}')

    def add(self, role, kind, amount=1):
        p.require(type(amount) is int and amount >= 0, 'integer budget charge')
        p.require(self.counts[role, kind] + amount <= self._limit(role, kind), 'phase budget exceeded')
        if kind in ('update', 'prior_update'):
            p.require(sum(self.counts[p.SUPPORT, k] for k in ('update', 'prior_update')) + amount <= 384,
                      'unit optimizer budget exceeded')
        self.counts[role, kind] += amount

    def call(self, role, kind, scene, work=lambda: None, **details):
        self.add(role, kind)
        self.sequence += 1
        event = dict(sequence=self.sequence, role=role, kind=kind, scene=scene, **details)
        if self.journal:
            self.journal(dict(event,event='begin'))
        value = work()
        if self.journal:
            self.journal(dict(event,event='finish'))
        return value

    def rows(self):
        return [dict(role=role,kind=kind,count=value) for (role,kind),value in sorted(self.counts.items()) if value]


class FrozenPolicy:
    """Immutable float32 weights with matching Torch CUDA/CPU neural forwards."""
    def __init__(self, payload, device='cpu'):
        import torch

        self.data = bytes(payload)
        self.sha256 = p.digest(self.data)
        self.model = public.new_model(device)
        state = torch.load(BytesIO(self.data), weights_only=True, map_location='cpu')
        self.model.load_state_dict(state, strict=True)
        self.model.eval().requires_grad_(False)
        p.require(all(v.dtype == torch.float32 and bool(torch.isfinite(v).all())
                      for v in self.model.parameters()), 'invalid frozen weights')
        self.device = device
        self.parameter_sha256 = parameter_sha(self.model)

    def act(self, vector):
        import torch

        with torch.inference_mode():
            logits = self.model(torch.tensor(vector, dtype=torch.float32, device=self.device))
            p.require(bool(torch.isfinite(logits).all()), 'nonfinite neural output')
            return int(logits.argmax().item())

    def unchanged(self):
        return parameter_sha(self.model) == self.parameter_sha256


def parameter_sha(model):
    return p.digest(b''.join(v.detach().cpu().numpy().tobytes() for v in model.state_dict().values()))


def freeze(model):
    import torch

    data = BytesIO()
    torch.save({key: value.detach().cpu() for key,value in model.state_dict().items()},data)
    return data.getvalue()


def fit(samples, seed, budget, device, *, steps=48, prior=None, pooled=False):
    import torch

    p.require(samples and steps == (64 if pooled else 48), 'fixed optimizer allocation')
    model = public.initialize(seed, device, prior.model if prior else None)
    vectors, labels = zip(*samples, strict=True)
    x = torch.tensor(vectors, dtype=torch.float32, device=device)
    y = torch.tensor(labels, dtype=torch.long, device=device)
    optimizer = torch.optim.Adam(model.parameters(), lr=.02, fused=False)
    def update():
        optimizer.zero_grad(set_to_none=True)
        loss = torch.nn.functional.cross_entropy(model(x), y)
        p.require(bool(torch.isfinite(loss)), 'nonfinite optimizer loss')
        loss.backward()
        optimizer.step()
    for _ in range(steps):
        budget.call(p.SUPPORT, 'prior_update' if pooled else 'update', str(seed), update)
    return FrozenPolicy(freeze(model), device)


def packet(snapshot, ground, heading):
    rgb = snapshot.rgb
    p.require(rgb.shape == (64,64,3) and rgb.dtype == np.uint8, 'RGB64 public frame')
    tile = ground.grid(rgb)
    inv = dict(snapshot.inv)
    p.require(set(inv) == set(ITEMS) and all(type(v) is int and 0 <= v <= 9 for v in inv.values()),
              'public inventory shape')
    return dict(rgb_sha256=p.digest(rgb.tobytes()), rgb=base64.b64encode(zlib.compress(rgb.tobytes())).decode(),
                inventory=inv, heading=heading, tiles=[[*k,v] for k,v in sorted(tile.items())])


def tiles(packet):
    return {(x,y):material for x,y,material in packet['tiles']}


def features(snapshot, goal):
    return public.features(public.Public(None, snapshot['inventory']), tiles(snapshot), goal, snapshot['heading'])


def visible(snapshot, goal):
    return any(material == MATERIAL[goal] for _,_,material in snapshot['tiles'])


def hard_guard(snapshot, goal, action, rule=None):
    population = snapshot['inventory']
    if type(action) is not int or not 0 <= action < len(ACTIONS) or not public.allowed_action(action, goal):
        return 'action_contract'
    if population['health'] != 9:
        return 'health_contract'
    if action in CRAFT.values():
        near = public.near_table(tiles(snapshot))
        if population['wood'] < 1 or (action == 6 and population['stone'] < 1) or not near:
            return 'craft_start_contract'
        if rule and not all(public.p.holds(rule[field], population, near) for field in ('p_start','p_hold')):
            return 'knowledge_start_hold_contract'
    if action == 4 and goal == 'stone' and population['wood_pickaxe'] == 0:
        return 'stone_start_contract'
    return None


def inventory_cap(item, threshold):
    return dict(name='inventory_at_least', item=item, threshold=threshold)


def output_cap(goal):
    return dict(name='public_increment', item=goal)


def contract(slot):
    goal = p.GOALS[slot]
    inventory = {'health':9}
    if goal == 'stone':
        inventory['wood_pickaxe'] = 1
    if goal in CRAFT:
        inventory['wood'] = 1
        if goal == 'stone_pickaxe':
            inventory['stone'] = 1
    shape = tuple(inventory_cap(k,v) for k,v in inventory.items())
    return ImplementationContract(
        shape + (dict(name='visible_material', material=MATERIAL[goal]),),
        (inventory_cap('health',9),), (output_cap(goal),), {'env_step':12}, {'target_increment':1},
        {'actor':'frozen_neural_argmax'},
        {'name':'crafter_bridge_v2','family':'gather_wood' if goal == 'wood' else slot})


def transition(slot, snapshot, reserve):
    goal = p.GOALS[slot]
    capabilities = tuple(inventory_cap(k,v) for k,v in snapshot['inventory'].items())
    if visible(snapshot, goal):
        capabilities += (dict(name='visible_material', material=MATERIAL[goal]),)
    return TransitionRequest(capabilities, output_cap(goal), {'env_step':reserve},
                             contract(slot).applicability_scope, {'actor':'frozen_neural_argmax'})


def start_supported(slot, snapshot):
    if slot == 'chain':
        return snapshot['inventory']['health'] == 9
    return InMemorySkillLibrary._capabilities_satisfy(
        transition(slot,snapshot,12).input_capabilities,contract(slot).start_capabilities)


def verdict(trials):
    p.require(len(trials)==48 and len({x['scene_id'] for x in trials})==48, 'qualification roster')
    results = Counter(x['status'] for x in trials)
    p.require(set(results) <= {'success','failure','unresolved','contract_violation'}, 'qualification status')
    valid = results['success'] + results['failure']
    successes = results['success']
    lower = None
    if valid:
        rate = successes/valid
        lower = (rate + Z95**2/(2*valid) - Z95*math.sqrt(
            (rate*(1-rate) + Z95**2/(4*valid))/valid))/(1 + Z95**2/valid)
    coverage = {x['preset_heading'] for x in trials if x['status'] in ('success','failure')
                and x.get('handoff_observed') is True}
    if results['contract_violation']:
        status = 'failed'
    elif valid < 48 or coverage != set(range(4)):
        status = 'unresolved'
    else:
        status = 'passed' if lower >= .8 else 'failed'
    return dict(status=status, successes=successes, valid=valid, wilson_lower=lower,
                hard_violations=results['contract_violation'], headings=sorted(coverage))


class SkillBank:
    def __init__(self):
        self.library = InMemoryQualifiedSkillLibrary(FAMILY, QualificationConfig(48,.8,1.0))
        self.entries = {}
        self.extensions = set()

    def register(self, slot, actor, qualification, *, old_slot=None):
        compare = verdict(qualification['trials'])
        p.require(qualification['slot']==slot and compare==qualification['assessment']
                  and qualification['weights']==actor.sha256
                  and qualification['before']==qualification['after']==actor.parameter_sha256
                  and actor.unchanged(), 'qualification provenance')
        if compare['status'] != 'passed':
            return None
        if old_slot is not None:
            p.require((old_slot,slot)==('wood_open','wood_refill') and old_slot in self.entries
                      and self.entries[old_slot][1].sha256==actor.sha256, 'extension must pin original Module')
            self.extensions.add((old_slot,slot))
            return self.entries[old_slot][0]
        rule = contract(slot)
        spi = SPI(slot,p.NAME,FAMILY.spt_id,FAMILY.version,{'goal':p.GOALS[slot]},
                  TransitionRequest(rule.start_capabilities,output_cap(p.GOALS[slot]),{'env_step':12},
                                    rule.applicability_scope,rule.implementation_constraints),rule,{},{},{'updates':48})
        module = self.library.qualify(spi,actor.sha256,compare['successes'],48,48)
        p.require(module is not None, 'shared Skill Library gate')
        self.entries[slot] = (module,actor)
        return module

    def query(self, arm, slot, snapshot, reserve):
        candidates = [slot]
        if arm == 'D' and ('wood_open',slot) in self.extensions:
            candidates.insert(0,'wood_open')
        entries = [self.entries[s] for s in candidates if s in self.entries]
        if not entries or not 1 <= reserve <= 12:
            return None, None
        selected = InMemoryQualifiedSkillLibrary(FAMILY,self.library.qualification,
                                                 modules=[entry[0] for entry in entries])
        result = selected.request_implementation(transition(slot,snapshot,reserve))
        return next((entry for entry in entries if entry[0].module_id==result.module_id), (None,None))


@dataclass
class ActiveEpisode:
    environment: object
    ground: object
    budget: Budget
    row: dict
    steps: list
    observations: list

    @classmethod
    def open(cls, row, budget, factory, ground, limit):
        p.require(row['role'] in p.ROLES and row['root'] in p.DEV_ROOTS, 'development episode scope')
        budget.call(row['role'],'trial',row['scene_id'])
        env = factory(row,row['role'],budget,limit)
        return cls(env,ground,budget,row,[],[packet(env.public,ground,-1)])

    @property
    def state(self):
        return self.observations[-1]

    def advance(self, action, goal, weights, rule):
        before = self.state
        rejection = hard_guard(before,goal,action,rule)
        if rejection:
            return rejection
        updated, achievement, done = self.budget.call(self.row['role'],'step',self.row['scene_id'],
                                                      lambda: self.environment.step(action),action=action)
        heading = action if action < 4 else before['heading']
        self.steps.append(dict(action=action,goal=goal,weights=weights,achievement=achievement,done=done))
        self.observations.append(packet(updated,self.ground,heading))
        return 'health_contract' if self.state['inventory']['health'] != 9 else None

    def receipt(self):
        return dict(scene_id=self.row['scene_id'],role=self.row['role'],family=self.row['family'],
                    seed=self.row['seed'],preset_heading=self.row['facing'],
                    trace=self.steps, observations=self.observations)


def travel(episode, slot, actor, reserve, rule=None):
    goal = 'chain' if slot=='chain' else p.GOALS[slot]
    item = 'stone_pickaxe' if goal == 'chain' else goal
    start = len(episode.steps)
    held = episode.state['inventory'][item]
    achieved = episode.steps[-1]['achievement'][item] if episode.steps else 0
    result = dict(slot=slot,goal=goal,offset=start,reserve=reserve,weights=actor.sha256,gradient_updates=0)
    status = 'module_deadline'
    for _ in range(reserve):
        action = actor.act(features(episode.state,goal))
        rejected = episode.advance(action,goal,actor.sha256,rule)
        if rejected:
            status = rejected
            result['rejected_action'] = action
            break
        if episode.state['inventory'][item] > held:
            status = 'success' if episode.steps[-1]['achievement'][item] > achieved else 'public_native_disagreement'
            break
        if episode.steps[-1]['done']:
            status = 'episode_done'
            break
    return dict(result,steps=len(episode.steps)-start,status=status)


def proposal(view, snapshot):
    inv = snapshot['inventory']
    if inv['wood_pickaxe'] == 0:
        rule = view['wood_pickaxe']
        if inv['wood'] < p.wood_threshold(view):
            return ('wood_open' if inv['wood']==0 else 'wood_second'), rule
        return 'forge_wood',rule
    rule = view['stone_pickaxe']
    if inv['stone'] == 0:
        return 'stone_far',rule
    return ('wood_refill' if inv['wood']==0 else 'forge_stone'),rule


def composition(row, arm, view, bank, direct, budget, factory, ground):
    episode = ActiveEpisode.open(row,budget,factory,ground,24)
    requests = []
    status = 'unavailable'
    while len(episode.steps) < 24:
        if arm == 'A':
            slot,rule,module,actor,reserve = 'chain',None,None,direct,24
        else:
            slot,rule = proposal(view,episode.state)
            reserve = min(12,24-len(episode.steps))
            module,actor = bank.query(arm,slot,episode.state,reserve)
        metadata = dict(module_id=module.module_id if module else None,selected_spi=module.spi_id if module else None,
                        mechanism_id=rule['id'] if rule else None)
        if actor is None:
            requests.append(dict(metadata,slot=slot,goal='chain' if arm=='A' else p.GOALS[slot],
                                 offset=len(episode.steps),reserve=reserve,weights=None,gradient_updates=0,
                                 status='unavailable',steps=0))
            break
        segment = travel(episode,slot,actor,reserve,rule)
        requests.append(dict(segment,**metadata))
        status = segment['status']
        if status != 'success' or segment['goal'] in ('chain','stone_pickaxe'):
            break
        status = 'module_deadline'
    success = (status=='success' and episode.state['inventory']['stone_pickaxe']
               > episode.observations[0]['inventory']['stone_pickaxe'])
    return dict(episode.receipt(),root=row['root'],arm=arm,kind=row['kind'],requests=requests,
                success=success,reason=None if success else status,fallback_calls=0)
