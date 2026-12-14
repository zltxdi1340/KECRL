"""CPU development probes for low-sample K=0 transfer and zero-shot qualification."""

import argparse
from functools import partial
from hashlib import sha256
from pathlib import Path
import re

import torch

from experiments.alfworld_kecrl_v3_production import local_path
from experiments.alfworld_kecrl_v4_driver import BoundPolicy, development, run_arm


PAIRED_PLAN_SHA = "650b9ef8b0a5c21fedd57f27a57dec7c7a30356d81ffa8ece1a8eae0d2255156"


def lexical(text):
    tokens = tuple(re.findall(r"[a-z]+|\d+", text.lower()))
    words = tuple("number" if token.isdigit() else token for token in tokens)
    return (*words, *(f"{a} {b}" for a, b in zip(words, words[1:])))


def channel(tokens, offset, width):
    return sorted({offset + int.from_bytes(sha256(token.encode()).digest()[:4], "big") % width for token in tokens})


class NaturalTokenPolicy(BoundPolicy):
    @staticmethod
    def features(obs, goal, family, actions):
        # Field separation keeps the action channel independent of the request.
        # The learned layers, rather than a feature or mask, must align them.
        rows = torch.zeros((len(actions), 256), dtype=torch.float32)
        state = {f"{atom.name} {truth.name}" for atom, truth in obs.facts}
        request = lexical(f"{family} {goal.target.name} {goal.command}")
        context = channel(lexical(obs.text), 0, 48) + channel(state, 48, 32) + channel(request, 80, 64)
        rows[:, context] = 1
        for index, command in enumerate(actions):
            rows[index, channel(lexical(command), 144, 112)] = 1
        return rows


def protocol(mode):
    is_low_sample = mode == "3A"
    return dict(mode=mode, paired_plan_sha256=PAIRED_PLAN_SHA,
                encoder="independent_public_token_channels" if is_low_sample else "round2_role_bound_features",
                budget={"train_per_slot": 1, "adapt_updates": 4} if is_low_sample else {},
                admission=("adapt_then_qualify" if is_low_sample else
                           "one pre-adaptation attempt per new contract with an evolved source prior; same three floors; "
                           "on fail use the fixed training budget; qualification never supplies learning examples"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("3A", "3B"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    out = local_path(args.output, (Path("tmp"), Path("results/alfworld-kecrl-v1")))
    runner = (partial(run_arm, policy_type=NaturalTokenPolicy) if args.mode == "3A" else
              partial(run_arm, zero_shot=True))
    development(out, args.workers, probe=protocol(args.mode), arm_runner=runner)


if __name__ == "__main__":
    main()
