"""Versioned v5 comparators over the same public predicate and command interface."""

from collections import Counter, defaultdict, deque
from hashlib import sha256
import re
from math import log1p
from copy import deepcopy
from dataclasses import dataclass

import torch
from torch import nn

from experiments.alfworld_kecrl_v4_control import APPLIANCES, atom, category
from experiments.alfworld_kecrl_v5_env import hand_empty
from src.environments.alfworld_kecrl_adapter_v1 import ENTITY
from experiments.alfworld_kecrl_v4_driver import BoundPolicy
from src.environments.alfworld_kecrl_adapter_v1 import PREDICATES, Truth


METHODS = ("Static", "K-only", "S-only", "Full", "Unverified-Rule-Update", "STRIPS-RL", "MTSGI",
           "Causal HRL", "ER-CRL", "Modular-Router")
SCOPES = {"microwave": "heat", "fridge": "cool", "countertop": "move", "sidetable": "move"}
RULE_SCOPES = {**SCOPES, "drawer": "move", "cabinet": "move"}
RULE_LEARNERS = {"STRIPS-RL", "MTSGI", "Unverified-Rule-Update"}
NEURAL = {"ER-CRL", "Modular-Router"}
OPEN = ("Open", ("r",), True)


def signature(req):
    return req.key.operation, category(req.receptacle)


def applies(req):
    operation, scope = signature(req)
    return RULE_SCOPES.get(scope) == operation


def bind(req, name, roles):
    values = {"r": req.receptacle, "o": req.obj, "l": req.lamp}
    return atom(name, *(values[role] for role in roles))


def literals(obs, req):
    roles = {value: role for role, value in (("r", req.receptacle), ("o", req.obj), ("l", req.lamp)) if value}
    values = {(a.name, tuple(roles[arg] for arg in a.args), value.value)
              for a, value in obs.facts if value is not Truth.UNKNOWN and all(arg in roles for arg in a.args)}
    if (empty := hand_empty(obs)) is not Truth.UNKNOWN:
        values.add(("HandEmpty", (), empty.value))
    return frozenset(values)


def permits(req, obs, rule):
    return all((hand_empty(obs) if name == "HandEmpty" else obs.detect(bind(req,name,roles))).value is value
               for name,roles,value in rule)


class FixedRules:
    def __init__(self):
        self.updates = Counter()

    def begin_task(self):
        pass

    def observe(self, req, before, after, reached):
        pass

    def rule(self, req):
        return (frozenset((OPEN,)),) if applies(req) else (frozenset(),)

    def eligible(self, req, obs):
        return any(permits(req,obs,clause) for clause in self.rule(req))

    def preference(self, req, context=None):
        return 0.


@dataclass(frozen=True)
class Operator:
    pre: frozenset
    add: frozenset
    delete: frozenset


class StripsRL(FixedRules):
    def __init__(self):
        super().__init__()
        self.operators = {}
        self.values = defaultdict(float)

    def observe(self, req, before, after, reached):
        current = signature(req)
        if reached is not None:
            self.values[current] += .15*(reached-self.values[current])
        if reached is not True:
            return
        left, right = literals(before,req), literals(after,req)
        adds = frozenset((p,r) for p,r,v in right if v and (p,r,False) in left)
        deletes = frozenset((p,r) for p,r,v in right if not v and (p,r,True) in left)
        learned = Operator(left, adds, deletes)
        if old := self.operators.get(current):
            learned = Operator(old.pre & left, old.add & adds, old.delete & deletes)
        self.operators[current] = learned
        if applies(req) and learned != old:
            self.updates[current[1]] += 1

    def rule(self, req):
        op = self.operators.get(signature(req))
        return (op.pre,) if op is not None else super().rule(req)

    def preference(self, req, context=None):
        key = signature(req)
        learned = self.operators.get(key)
        effect = int(learned is not None and any(p == req.target.name for p,_ in learned.add))
        return self.values[key] + effect


def minimal_dnf(positives, negatives, transferred=()):
    clauses = {clause for clause in transferred if all(not clause <= neg for neg in negatives)}
    for example in positives:
        if any(example <= neg for neg in negatives):
            continue
        # A clause is an AND of signed typed literals. Alternatives form an OR.
        clause = set(example)
        for item in sorted(example, key=repr):
            proposal = clause - {item}
            if all(not proposal <= negative for negative in negatives):
                clause = proposal
        clauses.add(frozenset(clause))
    return tuple(sorted((p for p in clauses if not any(q < p for q in clauses)), key=lambda x:repr(sorted(x))))


class MTSGI(FixedRules):
    def __init__(self):
        super().__init__()
        self.local = defaultdict(lambda: [set(),set()])
        self.priors = {}

    def begin_task(self):
        for key,(pos,neg) in self.local.items():
            self.priors[key] = minimal_dnf(pos,neg,self.priors.get(key,()))
        self.local.clear()

    def inferred(self, key):
        pos, neg = self.local.get(key, (set(),set()))
        return minimal_dnf(pos,neg,self.priors.get(key,()))

    def observe(self, req, before, after, reached):
        if reached is None:
            return
        key = signature(req)
        old = self.rule(req)
        self.local[key][int(not reached)].add(literals(before,req))
        if applies(req) and self.rule(req) != old:
            self.updates[key[1]] += 1

    def rule(self, req):
        key = signature(req)
        if key in self.local or key in self.priors:
            return self.inferred(key)
        return super().rule(req)


class UnverifiedRuleUpdate(FixedRules):
    def __init__(self):
        super().__init__()
        self.votes = defaultdict(Counter)

    def observe(self, req, before, after, reached):
        if not applies(req) or reached is None:
            return
        condition = before.detect(atom("Open",req.receptacle))
        if condition is Truth.UNKNOWN:
            return
        old = self.rule(req)
        self.votes[signature(req)][condition,reached] += 1
        if self.rule(req) != old:
            self.updates[signature(req)[1]] += 1

    def rule(self, req):
        if not applies(req):
            return super().rule(req)
        counts = self.votes.get(signature(req),Counter())
        yes = counts[Truth.TRUE,True]-counts[Truth.TRUE,False]
        no = counts[Truth.FALSE,True]-counts[Truth.FALSE,False]
        if no > 0:
            return (frozenset((("Open",("r",),False),)),) if yes < 0 else (frozenset(),)
        return super().rule(req)


class CausalHRL(FixedRules):
    """Own successful contrasts and option values. No KECRL bank."""
    def __init__(self):
        super().__init__()
        self.effects = defaultdict(Counter)
        self.q = defaultdict(float)

    def pair(self, scope, control, contrast, floor):
        if control is not True or contrast is None:
            return
        old = self.released(scope)
        self.effects[scope][contrast] += 1
        if old != self.released(scope):
            self.updates[scope] += 1

    def released(self, scope):
        return self.effects[scope][True] > self.effects[scope][False]

    def rule(self, req):
        op,scope=signature(req)
        intervention="closed_container" if op=="move" and scope in {"drawer","cabinet"} else scope
        return (frozenset(),) if applies(req) and self.released(intervention) else super().rule(req)

    def update_option(self, req, context, reward, progress, successors, next_context, terminal):
        key = context, signature(req)
        future = 0. if terminal else max((self.q.get((next_context,signature(option)),0.)
                                         for option in successors),default=0.)
        target = reward + .2 * bool(progress and req.key.operation != "go") + .95*future
        self.q[key] += .2*(target-self.q[key])

    def preference(self, req, context=None):
        return self.q.get((context,signature(req)),0.)


class SharedPolicy(BoundPolicy):
    @staticmethod
    def features(obs, req, family, actions):
        rows = BoundPolicy.features(obs, req, family, actions)
        counts = Counter((a.name,truth) for a,truth in obs.facts)
        for i,name in enumerate(PREDICATES):
            for j,truth in enumerate((Truth.FALSE,Truth.UNKNOWN,Truth.TRUE)):
                rows[:, 176 + 3*i+j] = min(counts[name,truth],20)/20
        # Keep the public task instruction in the state channel.
        instruction = obs.text.split("Public names:",1)[0]
        for word in instruction.lower().split():
            rows[:, 200+sha256(word.encode()).digest()[0]%56] = 1
        return rows


def goal_context(goal, obs):
    relevant = [a.args[0] for a,v in obs.facts if a.name=="Holding" and v is Truth.TRUE
                and category(a.args[0]) == goal.object_class]
    transformed = any(obs.detect(atom(goal.transform,obj)) is Truth.TRUE for obj in relevant) if goal.transform else True
    placed = sum(a.name=="In" and v is Truth.TRUE and category(a.args[0]) == goal.object_class
                 and category(a.args[1]) == goal.destination_class for a,v in obs.facts)
    return goal.transform or ("light" if goal.light else "place"), bool(relevant), transformed, min(placed,2)


class PublicHistory:
    """Episode-local action and location memory from public observations."""
    def __init__(self):
        self.visits=Counter()
        self.phase_actions=Counter()
        self.state_actions=Counter()
        self.recent=deque(maxlen=6)
        self.last_location=""
        self.highest_progress=0.

    def record(self, goal, obs, command, req, after):
        phase=goal_context(goal,obs)
        self.visits[phase,req.receptacle]+=command.startswith("go to ")
        self.phase_actions[phase,command]+=1
        self.state_actions[obs.facts,command]+=1
        self.recent.append(command)
        if command.startswith("go to "):
            self.last_location=next((a.args[0] for a,v in obs.facts if a.name=="At" and v is Truth.TRUE),"")
        self.highest_progress=max(self.highest_progress,progress_score(goal,after))

    def candidate(self, phase, obs, command, req):
        visits=self.visits[phase,req.receptacle]
        state=self.state_actions[obs.facts,command]
        action=self.phase_actions[phase,command]
        recent=self.recent.count(command)
        backtrack=command.startswith("go to ") and req.receptacle==self.last_location
        penalty=3.5*log1p(state)+1.7*log1p(action)+.4*recent
        return [visits==0,min(visits,6)/6,min(state,6)/6,min(action,6)/6,recent/6,backtrack,
                min(self.highest_progress,3)/3], penalty


def public_action_batch(obs, goal, options, visits=None, *, history=None):
    visits = visits or {}
    phase = goal_context(goal,obs)
    rows=[]
    for command,req in sorted(options.items()):
        row=SharedPolicy.features(obs,req,req.key.family,(command,))[0]
        r, obj = req.receptacle, req.obj
        parsed = re.findall(ENTITY, command)
        for position,entity in enumerate(parsed[:2]):
            # The instance hash is stable across the demonstration and interaction
            # views. Direct category relations keep it useful on unseen labels.
            digest=sha256(entity.encode()).digest()
            row[145+position*8:153+position*8]=torch.tensor([(b/127.5)-1 for b in digest[:8]])
        contents=[a.args[0] for a,v in obs.facts if a.name=="In" and a.args[1]==r and v is Truth.TRUE]
        source=any(category(x)==goal.object_class for x in contents)
        target=category(obj)==goal.object_class
        dest=category(r)==goal.destination_class
        appliance=APPLIANCES.get(category(r))
        transform=appliance=={"Heated":"heat","Cooled":"cool","Cleaned":"clean"}.get(goal.transform) and appliance is not None
        lamp=any(category(x)==goal.destination_class for x in contents) if goal.light else False
        row[161:176]=torch.tensor([source,target,dest,transform,lamp,phase[1],phase[2],phase[3]/2,
                                   hand_empty(obs) is Truth.TRUE, min(visits.get(r,0),5)/5,
                                   category(r) in ("cabinet","drawer","fridge","microwave","safe"),
                                   obs.detect(atom("At",r)) is Truth.TRUE,
                                   obs.detect(atom("Open",r)) is Truth.TRUE,
                                   bool(contents), command==req.command],dtype=torch.float32)
        if history is not None:
            memory, penalty=history.candidate(phase,obs,command,req)
            row[225:232]=torch.tensor(memory,dtype=torch.float32)
            row[255]=min(penalty,15)/15
        else:
            row[225:232]=0
            row[255]=0
        row[232:240]=torch.tensor([goal.light,goal.count==2,
            target and command.startswith("take "),bool(phase[1] and phase[2] and dest),
            bool(phase[1] and not phase[2] and transform),
            bool(phase[1] and goal.light and lamp),
            bool(source and not phase[1]), command.startswith("use ")],dtype=torch.float32)
        rows.append(row)
    return torch.stack(rows)


def progress_score(goal, obs):
    phase=goal_context(goal,obs)
    placed=sum(a.name=="In" and v is Truth.TRUE and category(a.args[0])==goal.object_class
               and category(a.args[1])==goal.destination_class
               and (not goal.transform or obs.detect(atom(goal.transform,a.args[0])) is Truth.TRUE)
               for a,v in obs.facts)
    carrying=.25*phase[1]+.25*(phase[1] and phase[2] and bool(goal.transform))
    return placed+carrying


@dataclass(frozen=True)
class Experience:
    rows: torch.Tensor
    choice: int
    reward: float
    behavior: torch.Tensor
    demonstration: bool = False
    action_type: str = ""


class ReplayAgent:
    """CLEAR-style policy replay with likelihood correction and policy cloning."""
    def __init__(self, seed):
        self.policy = SharedPolicy()
        self.opt = torch.optim.Adam(self.policy.parameters(),lr=.003)
        self.buffer = deque(maxlen=1024)
        self.demonstrations = deque(maxlen=512)
        self.update_limit = 768
        self.batch = 16
        self.rng = torch.Generator().manual_seed(seed)
        self.updates = 0

    def logits(self, rows):
        return self.policy.network(rows).squeeze(-1)

    def act(self, rows, explore):
        with torch.no_grad():
            probs = self.distribution_logits(rows).softmax(0)
            if explore:
                probs = .9*probs+.1/len(rows)
            choice = int(torch.multinomial(probs,1,generator=self.rng)) if explore else int(probs.argmax())
        return choice, probs

    def distribution_logits(self, rows):
        return self.logits(rows)-15*rows[:,255]

    def learn(self, experiences, updates=1):
        self.demonstrations.extend(x for x in experiences if x.demonstration)
        self.buffer.extend(x for x in experiences if not x.demonstration)
        demo=list(self.demonstrations)
        groups=defaultdict(list)
        for item in demo:
            groups[item.action_type].append(item)
        pools=list(groups.values())
        for _ in range(min(updates, self.update_limit-self.updates)):
            sampled=[]
            if pools:
                for i in range(self.batch*3//4):
                    source=pools[int(torch.randint(len(pools),(1,),generator=self.rng))] if i%3==0 else demo
                    sampled.append(source[int(torch.randint(len(source),(1,),generator=self.rng))])
            active=list(self.buffer)
            sampled.extend(active[idx] for idx in torch.randperm(len(active),generator=self.rng).tolist()
                           [:self.batch-len(sampled)])
            if not sampled:
                return
            loss=[]
            for item in sampled:
                logp=self.distribution_logits(item.rows).log_softmax(0)
                if item.demonstration:
                    loss.append(-logp[item.choice])
                else:
                    ratio=(logp[item.choice].detach().exp()/item.behavior[item.choice]).clamp(max=1.)
                    loss.append(.4*(-ratio*item.reward*logp[item.choice]-.1*(item.behavior*logp).sum()))
            self.opt.zero_grad()
            torch.stack(loss).mean().backward()
            self.opt.step()
            self.updates+=1

    def end_task(self, completed):
        pass


class ModularRouter(ReplayAgent):
    """A learned router over immutable completed networks and a learning slot."""
    def __init__(self, seed):
        super().__init__(seed)
        self.frozen = []
        self.qualifying = False
        self.router = nn.Linear(256,13)
        self.opt = torch.optim.Adam([*self.policy.parameters(),*self.router.parameters()],lr=.003)

    def logits(self, rows):
        if self.qualifying:
            return super().logits(rows)
        weights = self.router(rows.mean(dim=0))[:len(self.frozen)+1].log_softmax(0)
        options = [model(rows).squeeze(-1) for model in self.frozen]
        options.append(self.policy.network(rows).squeeze(-1))
        return (torch.stack([logits.log_softmax(0) for logits in options])+weights[:,None]).logsumexp(0)

    def end_task(self, completed):
        if completed and len(self.frozen) < 12:
            self.frozen.append(deepcopy(self.policy.network).eval().requires_grad_(False))

