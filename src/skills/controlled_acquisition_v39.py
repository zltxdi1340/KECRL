"""Isolated SPT candidates, one-step policy gradients and independent module checks."""

from dataclasses import asdict
from hashlib import sha256
import json
import torch

from src.environments.controlled_acquisition_v39 import MINERALS
from src.knowledge.controlled_acquisition_v39 import target
from src.skills.context_fomaml import ContextConditionedPolicyFOMAML, ContextTaskBatch
from src.skills.context_policy import ContextConditionedPolicyInitializer
from src.skills.torch_fomaml import (
    TorchFOMAMLConfig,
    TorchPolicyFOMAML,
    PolicyEpisodeBatch,
)
from src.skills.torch_policy import PolicyConfig, CategoricalResourcePolicy
from src.skills.models import (
    SPT,
    SPI,
    InMemoryQualifiedSkillLibrary,
    QualificationConfig,
)
from src.skills.contracts import ImplementationContract, TransitionRequest

CFG = TorchFOMAMLConfig(inner_lr=0.15, meta_lr=0.03, inner_steps=1, entropy_coef=0.0)
POLICY = PolicyConfig(
    observation_dim=4, action_count=4, hidden_dim=12, learning_rate=0.03, gamma=0.0
)
GATE = QualificationConfig(min_samples=4, success_threshold=1.0, contract_threshold=1.0)
EYE = torch.eye(4)
ACTIONS = (0, 1, 2, 3)


def digest(net):
    return sha256(
        b"".join(
            key.encode() + v.detach().cpu().numpy().tobytes()
            for key, v in net.state_dict().items()
        )
    ).hexdigest()


def context(item):
    return EYE[MINERALS.index(item)]


def initialize(seed):
    torch.manual_seed(seed)
    return ContextConditionedPolicyInitializer(CategoricalResourcePolicy(POLICY), 4)


def specification(initializer, item, world, version, tag):
    spt = SPT(
        "acquisition-v39",
        "radius-two-gather",
        version,
        dict(observation="target bearing", actions=ACTIONS, items=MINERALS),
        dict(initializer=digest(initializer)),
    )
    scope = dict(world=world, setup="v39-isolated-ore")
    output = target(item)
    start = ({"name": "visible_patch", "tile": item, "range": 2},)
    request = TransitionRequest(start, output, {}, scope, {})
    contract = ImplementationContract(start, (), (output,), {}, {}, {}, scope)
    spi = SPI(
        f"{tag}/{item}",
        spt.skill_family,
        spt.spt_id,
        spt.version,
        dict(item=item),
        request,
        contract,
        spt.static_schema,
        spt.omega,
        asdict(CFG),
    )
    return spt, spi


def qualify(spt, spi, policy, tool, events):
    """This controller includes a frozen reset-loadout choice and a movement network."""
    assert len(events) == 4 and {r["ray"] for r in events} == set(ACTIONS)
    assert len({r["seed"] for r in events}) == 4
    item = spi.parameter_binding["item"]
    assert all(
        r["tool"] == tool and r["goal"] == item and r["before"][item] == 0
        for r in events
    )
    # An eligible controller must reproduce its own frozen action on all cases.
    assert all(int(policy.network(EYE[r["ray"]]).argmax()) == r["move"] for r in events)
    ref = sha256(json.dumps([digest(policy), tool]).encode()).hexdigest()
    library = InMemoryQualifiedSkillLibrary(spt, GATE)
    library.spis[spi.spi_id] = spi
    hits = sum(r["after"][item] for r in events)
    mod = library.qualify(spi, ref, hits, 4, 4)
    assert (mod is not None) == (hits == 4)
    if mod:
        assert (
            library.request_implementation(spi.transition_request).module_id
            == mod.module_id
        )
    return dict(hits=hits, policy=ref, module=mod.module_id if mod else None)


def feedback(events):
    assert len(events) == 4 and len({r["seed"] for r in events}) == 4
    return PolicyEpisodeBatch(
        EYE[[r["ray"] for r in events]],
        torch.tensor([r["move"] for r in events]),
        tuple(float(r["after"][r["goal"]]) for r in events),
        ACTIONS,
    )


def adapt(policy, support):
    return TorchPolicyFOMAML(policy, CFG).adapt(support)[0]


class Candidate:
    """No candidate is installed as a project-wide default or given a prior Module."""

    def __init__(self, seed, method):
        if method not in ("fixed", "fo", "pool"):
            raise ValueError(method)
        self.net = initialize(seed)
        self.method = method
        self.meta = ContextConditionedPolicyFOMAML(self.net, CFG)

    def update(self, item, support, query):
        if self.method == "fixed":
            return
        if self.method == "fo":
            self.meta.meta_update((ContextTaskBatch(context(item), support, query),))
            return
        # Matched-interaction joint REINFORCE. Both batches are on the same
        # unadapted policy. Only the outer Adam update is taken.
        a = self.net.template
        g = self.net.context_to_action_bias
        a.optimizer.zero_grad(set_to_none=True)
        self.meta.generator_optimizer.zero_grad(set_to_none=True)
        losses = []
        from src.skills.torch_policy import policy_loss

        for episode in (support, query):
            logits = a.network(episode.observations) + g(context(item))
            lp = logits.log_softmax(1).gather(1, episode.actions[:, None]).flatten()
            losses.append(policy_loss(list(lp), episode.rewards, 0.0))
        torch.stack(losses).mean().backward()
        a.optimizer.step()
        self.meta.generator_optimizer.step()
