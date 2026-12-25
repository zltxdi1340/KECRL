"""Independent initialization of evidence and qualified Modules for new learners."""

import json
import random
from dataclasses import asdict
from src.algorithms.mars_icml_v25 import Selector
from src.skills.mars_open_v17 import Skills, policy_ref, GATE
from src.skills.models import Module


def normalized(x):
    return json.loads(json.dumps(x, allow_nan=False))


def export(a):
    e = a.evidence
    knowledge = dict(
        rows=[[*k, n, e.hits[k]] for k, n in e.count.items()],
        walk=a.walk,
        materials=sorted(a.materials),
        beyond={z: dict(h) for z, h in a.beyond.items() if h},
    )
    skills = [
        dict(tile=z, family=f, program=list(s.frozen), module=asdict(s.module))
        for (z, f), s in a.skills.trials.items()
        if s.module
    ]
    return normalized(dict(K=knowledge, S=skills))


def select(bank, arm, i):
    out = {}
    if arm in ("K", "KS", "KP"):
        out["K"] = bank["K"]
    if arm in ("S", "KS", "P", "KP"):
        family = ("contact", "propulsion")[i % 2]
        out["S"] = [x for x in bank["S"] if "P" not in arm or x["family"] == family]
    return normalized(out)


class Transfer(Selector):
    def __init__(self, seed, arm, rate, bank, craft=False):
        super().__init__(
            seed, arm if arm in ("reuse", "brier", "count_joint", "no_use") else "joint"
        )
        if craft:
            self.skills = Skills(seed, False)
            self.skills.scope["name"] = "crafter-v26"
        self.variant = arm
        self.prob = int(arm[1:]) if arm.startswith("r") and arm[1:].isdigit() else rate
        self.paid = self.eligible = 0
        assert set(bank) <= {"S", "K"}
        if "K" in bank:
            k = bank["K"]
            for op, z, f, n, h in k["rows"]:
                key = op, z, f
                assert 0 <= h <= n and n > 0 and key not in self.evidence.count
                self.evidence.count[key] = n
                self.evidence.hits[key] = h
            self.materials.update(k["materials"])
            self.walk.update(k["walk"])
            for z, hist in k["beyond"].items():
                self.beyond[z].update(hist)
        self.inherited = set()
        for x in bank.get("S", []):
            z, f = x["tile"], x["family"]
            s = self.skills.instantiate(z, f)
            lib = self.skills.libraries[f]
            m = x["module"]
            program = tuple(x["program"])
            assert not s.module and program in self.skills.orders[f]
            assert m["implementation_contract"] == normalized(
                asdict(s.spi.implementation_contract)
            )
            assert m["spi_id"] == s.spi.spi_id and m["policy_ref"] == policy_ref(
                program
            )
            assert m["metadata"] == dict(
                spt_id=s.spi.spt_id,
                spt_version=s.spi.spt_version,
                qualification=asdict(GATE),
            )
            assert m["experience_summary"] == dict(samples=2, successes=2) and m[
                "statistics"
            ] == dict(success_rate=1.0, contract_rate=1.0)
            module = Module(
                **{**m, "implementation_contract": s.spi.implementation_contract}
            )
            assert (
                module.module_id.startswith("module:" + s.spi.spi_id + ":")
                and module.module_id not in lib.modules
            )
            s.module = module
            s.frozen = program
            lib.modules[module.module_id] = module
            assert (
                lib.request_implementation(s.spi.transition_request).module_id
                == module.module_id
            )
            self.inherited.add((f, z))
        assert select(export(self), "KS", 0) == dict(
            K=bank.get("K", dict(rows=[], materials=[], walk={}, beyond={})),
            S=bank.get("S", []),
        )

    def rank(self, hard, left):
        a = self.variant
        if a == "dyn24":
            for x in hard:
                if x["kind"] == "reuse" and self.paid + len(x["actions"]) > 24:
                    x["score"] = 0.0
        if a not in ("rate", "period", "first24") and not (
            a.startswith("r") and a[1:].isdigit()
        ):
            return super().rank(hard, left)
        calls = [x for x in hard if x["kind"] == "reuse"]
        take = False
        if calls and not any(x["kind"] == "check" for x in hard):
            self.eligible += 1
            if a == "first24":
                take = True
            elif a == "period":
                p = round(1000 / self.prob)
                take = (self.eligible + self.coin_seed) % p == 0
            else:
                draw = random.Random(f"rate/{self.coin_seed}/{self.steps}").randrange(
                    1000
                )
                self.menu["draw"] = draw
                take = draw < self.prob
        for x in calls:
            allow = take and (a != "first24" or self.paid + len(x["actions"]) <= 24)
            x["score"] = (
                0.085 / (1 + self.visits[tuple(x["dst"][1:])]) if allow else 0.0
            )
        if any(x["score"] > 0 for x in calls):
            for x in hard:
                if x["kind"] != "reuse":
                    x["score"] = 0.0
        return super().rank(hard, left)

    def update(self, before, d, events):
        if d["kind"] == "reuse":
            self.paid += len(events)
        return super().update(before, d, events)
