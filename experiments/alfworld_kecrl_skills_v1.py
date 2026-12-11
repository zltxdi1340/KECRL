"""Shared discrete policy, on-policy adaptation and K=0 equal-source updates."""

from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
import os
import re

import torch
from torch import nn

from experiments.alfworld_kecrl_planner_v1 import OPENABLE, category, named_locations, names_in_text
from src.environments.alfworld_kecrl_adapter_v1 import Truth, native_command


FAMILIES = ("NavigateTo", "ManipulateContainer", "TransformObject", "TransferObject")
GPU1 = "GPU-d90bd7b2-16f6-c0fe-fbc1-7ed4060e95ff"


def compute_device(request):
    if request == "cpu":
        return torch.device("cpu")
    if request != "gpu1" or os.environ.get("CUDA_VISIBLE_DEVICES") != GPU1:
        raise RuntimeError("GPU runs must expose only the authorized GPU1 UUID")
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("authorized CUDA device unavailable")
    return torch.device("cuda:0")


def action_space(obs, family, goal):
    locations = named_locations(obs)
    entities = sorted({arg for atom, _ in obs.facts for arg in atom.args} | set(names_in_text(obs.text)) | set(goal.args))
    objects = set(entities) - set(locations)
    if family == "NavigateTo":
        candidates = [f"go to {location}" for location in locations]
    elif family == "ManipulateContainer":
        candidates = [f"{verb} {name}" for name in locations if category(name) in OPENABLE for verb in ("open", "close")]
        candidates += [f"use {name}" for name in objects if "lamp" in category(name)]
    elif family == "TransformObject":
        kinds = {"microwave": "heat", "fridge": "cool", "sink": "clean", "sinkbasin": "clean"}
        candidates = [f"{kinds[category(name)]} {goal.args[0]} with {name}" for name in locations if category(name) in kinds]
    elif family == "TransferObject":
        candidates = [f"{verb} {goal.args[0]} {prep} {name}" for name in locations
                      for verb, prep in (("take", "from"), ("move", "to"))]
    else:
        raise ValueError("unknown shared skill family")
    return tuple(sorted(set(map(native_command, (*candidates, "look", "inventory")))))


@dataclass(frozen=True)
class Decision:
    observation: object
    goal: object
    family: str
    actions: tuple[str, ...]
    chosen: int
    reward: float
    proposal: bool = False


class CommandPolicy(nn.Module):
    def __init__(self):
        super().__init__()
        self.network = nn.Sequential(nn.Linear(256, 128), nn.ReLU(), nn.Linear(128, 128), nn.ReLU(), nn.Linear(128, 1))

    @staticmethod
    def features(obs, goal, family, actions):
        shared = [f"word:{word}" for word in set(re.findall(r"[a-z]+", obs.text.lower()))]
        shared += [f"fact:{atom.name}:{','.join(atom.args)}:{value.name}" for atom, value in obs.facts]
        shared += [f"goal:{goal.name}:{family}"]

        def index(feature):
            return int.from_bytes(sha256(feature.encode()).digest()[:2], "big") % 256

        base = set(map(index, shared))
        rows = torch.zeros((len(actions), 256), dtype=torch.float32)
        for row, action in enumerate(actions):
            verb = action.split()[0]
            arguments = names_in_text(action)
            command = {index(f"command:{word}") for word in action.split()}
            command |= {index(f"{family}:{goal.name}:{verb}"), index(f"{goal.name}:{verb}:bound:{goal.args[0] in arguments}")}
            command |= {index(f"arg:{position}:{verb}:{arg in arguments}") for position, arg in enumerate(goal.args)}
            command |= {index(f"local:{verb}:{atom.name}:{value.name}") for atom, value in obs.facts if set(atom.args).intersection(arguments)}
            rows[row, sorted(base | command)] = 1
        return rows

    def logits(self, obs, goal, family, actions):
        features = self.features(obs, goal, family, actions).to(next(self.parameters()).device)
        return self.network(features).squeeze(-1)

    def act(self, obs, goal, family, *, sample=False):
        actions = action_space(obs, family, goal)
        with torch.no_grad():
            logits = self.logits(obs, goal, family, actions)
            choice = torch.distributions.Categorical(logits=logits).sample() if sample else logits.argmax()
        return actions, int(choice)

    def frozen(self):
        stream = BytesIO()
        torch.save({key: value.detach().cpu().clone() for key, value in self.state_dict().items()}, stream)
        return stream.getvalue()

    @classmethod
    def from_frozen(cls, data, device):
        model = cls().to(device)
        model.load_state_dict(torch.load(BytesIO(data), map_location=device, weights_only=True))
        return model


def policy_loss(model, records):
    losses = []
    for decision in records:
        logits = model.logits(decision.observation, decision.goal, decision.family, decision.actions)
        dist = torch.distributions.Categorical(logits=logits)
        weight = max(0., decision.reward) if decision.proposal else decision.reward
        losses.append(-dist.log_prob(logits.new_tensor(decision.chosen, dtype=torch.long)) * weight - .01 * dist.entropy())
    return torch.stack(losses).mean()


class SkillEvolution:
    def __init__(self, device, *, evolve, learning_rate=.003, sources=4):
        self.device, self.evolve, self.learning_rate, self.source_limit = device, evolve, learning_rate, sources
        self.priors = {family: CommandPolicy().to(device) for family in FAMILIES}
        self.history = {family: {} for family in FAMILIES}
        self.versions = dict.fromkeys(FAMILIES, 0)
        self.optimizer_steps = {"target": 0, "source": 0, "source_gradients": 0}

    def instantiate(self, family):
        return CommandPolicy.from_frozen(self.priors[family].frozen(), self.device)

    def adapt(self, model, records):
        if not records:
            return
        optimizer = torch.optim.Adam(model.parameters(), lr=self.learning_rate)
        optimizer.zero_grad()
        policy_loss(model, records).backward()
        optimizer.step()
        self.optimizer_steps["target"] += 1

    def commit_sources(self, position, by_family):
        for family, records in by_family.items():
            history = self.history[family]
            if position in history:
                raise ValueError("source position already committed")
            if not records:
                continue
            history[position] = tuple(records)
            if self.evolve and len(history) >= 2:
                sources = list(history.values())[-self.source_limit:]
                prior = self.priors[family]
                optimizer = torch.optim.Adam(prior.parameters(), lr=self.learning_rate)
                optimizer.zero_grad()
                torch.stack([policy_loss(prior, source) for source in sources]).mean().backward()
                optimizer.step()
                self.versions[family] += 1
                self.optimizer_steps["source"] += 1
                self.optimizer_steps["source_gradients"] += len(sources)
