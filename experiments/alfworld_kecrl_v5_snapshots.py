"""Versioned CPU inference snapshots for the two-stage v5 handoff."""

from collections import Counter
from dataclasses import asdict
from hashlib import sha256
from io import BytesIO

import torch

from experiments.alfworld_kecrl_v4_formal import decode_key
from experiments.alfworld_kecrl_v5 import KnowledgeRules, make_method
from experiments.alfworld_kecrl_v5_baselines import (
    CausalHRL, MTSGI, ModularRouter, Operator, SharedPolicy, StripsRL, UnverifiedRuleUpdate,
)
from src.environments.alfworld_kecrl_adapter_v1 import Truth


def torch_bytes(network):
    output=BytesIO()
    torch.save({k:v.detach().cpu() for k,v in network.state_dict().items()},output)
    return output.getvalue()


def weights_read(data):
    return torch.load(BytesIO(data),map_location="cpu",weights_only=True)


def frozen_rule(values):
    return frozenset((p,tuple(a),*v) for p,a,*v in values)


def rule_snapshot(rules):
    if isinstance(rules,KnowledgeRules):
        return dict(withdrawn=sorted(rules.withdrawn))
    if isinstance(rules,CausalHRL):
        return dict(effects=[[s,c[True],c[False]] for s,c in rules.effects.items()],
                    option_values=[[p,k,v] for (p,k),v in rules.q.items()])
    if isinstance(rules,StripsRL):
        return dict(values=list(rules.values.items()), operators=[
            [k,sorted(op.pre),sorted(op.add),sorted(op.delete)] for k,op in rules.operators.items()])
    if isinstance(rules,MTSGI):
        signatures=sorted(rules.priors.keys()|rules.local.keys())
        return dict(priors=[[k,[sorted(clause) for clause in rules.inferred(k)]] for k in signatures])
    if isinstance(rules,UnverifiedRuleUpdate):
        return dict(votes=[[k,[[condition.name,result,count] for (condition,result),count in votes.items()]]
                           for k,votes in rules.votes.items()])
    return {}


def restore_rules(rules,data):
    if isinstance(rules,KnowledgeRules):
        rules.withdrawn=set(data["withdrawn"])
    elif isinstance(rules,CausalHRL):
        for scope,p,n in data["effects"]:
            rules.effects[scope]=Counter({True:p,False:n})
        for context,signature,q in data["option_values"]:
            rules.q[tuple(context),tuple(signature)]=q
    elif isinstance(rules,StripsRL):
        rules.values.update((tuple(k),v) for k,v in data["values"])
        rules.operators.update((tuple(k),Operator(frozen_rule(pre),frozen_rule(add),frozen_rule(delete)))
                               for k,pre,add,delete in data["operators"])
    elif isinstance(rules,MTSGI):
        rules.priors.update((tuple(k),tuple(frozen_rule(clause) for clause in graph)) for k,graph in data["priors"])
    elif isinstance(rules,UnverifiedRuleUpdate):
        rules.votes.update((tuple(k),Counter({(Truth[cond],ok):count for cond,ok,count in votes}))
                           for k,votes in data["votes"])
    return rules


class SnapshotStore:
    def __init__(self, root):
        self.root=root

    def put(self,data):
        sha=sha256(data).hexdigest()
        path=self.root/f"{sha}.pt"
        if path.is_symlink():
            raise PermissionError("unexpected serialized-weight symlink")
        if not path.exists():
            with path.open("xb") as f:
                f.write(data)
            path.chmod(0o444)
        elif sha256(path.read_bytes()).hexdigest()!=sha:
            raise ValueError("snapshot blob changed")
        return sha

    def get(self,sha):
        from experiments.alfworld_kecrl_v5_seals import sha as is_sha
        if not is_sha(sha):
            raise ValueError("invalid snapshot digest")
        path=self.root/f"{sha}.pt"
        if path.is_symlink():
            raise PermissionError("unexpected serialized-weight symlink")
        data=path.read_bytes()
        if sha256(data).hexdigest()!=sha:
            raise ValueError("snapshot blob changed")
        return data

    def save(self,rules,actor,models):
        runtime=dict(rules=rule_snapshot(rules),
                     modules=[dict(key=asdict(k),weights=self.put(model.frozen())) for k,model in models.items()])
        if actor is not None:
            runtime["policy"]=self.put(actor.policy.frozen())
            if isinstance(actor,ModularRouter):
                runtime["router"]=self.put(torch_bytes(actor.router))
                runtime["frozen"]=[self.put(torch_bytes(module)) for module in actor.frozen]
        return runtime

    def restore(self,key,state):
        seed,arm,*_=key
        rules,actor=make_method(arm,seed)
        restore_rules(rules,state["rules"])
        models={decode_key(x["key"]):self.policy(x["weights"]) for x in state["modules"]}
        if actor is not None:
            actor.policy=self.policy(state["policy"])
            if isinstance(actor,ModularRouter):
                actor.router.load_state_dict(weights_read(self.get(state["router"])))
                actor.router.eval().requires_grad_(False)
                for sha in state["frozen"]:
                    model=SharedPolicy().network
                    model.load_state_dict(weights_read(self.get(sha)))
                    actor.frozen.append(model.eval().requires_grad_(False))
        return rules,actor,models

    def policy(self,sha):
        return SharedPolicy.from_frozen(self.get(sha),torch.device("cpu")).eval().requires_grad_(False)

    def module_receipts(self,catalogue):
        return {label:sha256(self.get(sha)).hexdigest() for label,sha in catalogue.items()}
