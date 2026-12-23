"""One generic SPT. Discovery, prospective checks and reuse cannot share a life."""

from hashlib import sha256
from src.skills.models import (
    SPT,
    SPI,
    InMemoryQualifiedSkillLibrary,
    QualificationConfig,
)
from src.skills.contracts import TransitionRequest, ImplementationContract


class Effects:
    def __init__(self):
        self.library = InMemoryQualifiedSkillLibrary(
            SPT(
                "increase",
                "local_change",
                "21",
                {"context": "facing token or busy cycle", "goal": "positive delta"},
            ),
            QualificationConfig(min_samples=2),
        )
        self.live = {}
        self.history = []

    def discover(self, token, k, action, life, span=1):
        key = (token, k)
        if key in self.live:
            return
        lib = self.library
        start = ({"name": "context", "token": token},)
        target = {"name": "positive_delta_alive", "channel": k}
        scope = {"name": "anonymous-21"}
        req = TransitionRequest(start, target, {}, scope, {})
        contract = ImplementationContract(start, (), (target,), {}, {}, {}, scope)
        spi = SPI(
            f"change/{len(lib.spis)}",
            lib.spt.skill_family,
            lib.spt.spt_id,
            lib.spt.version,
            {"channel": k, "token": token},
            req,
            contract,
            {"span": span},
            {"observed": action},
            {"failed_check": "retire"},
        )
        lib.spis[spi.spi_id] = spi
        trial = dict(
            spi=spi.spi_id,
            token=token,
            k=k,
            action=action,
            span=span,
            born=life,
            checks=[],
            module=None,
        )
        self.live[key] = trial
        self.history.append(trial)

    def eligible(self, life):
        for s in self.live.values():
            if s["born"] < life and (not s["checks"] or s["checks"][-1][0] < life):
                yield s

    def execute(self, life, d, ok):
        key = (d["token"], d["k"])
        s = self.live[key]
        assert s["span"] == d["span"] and s["action"] == d["a"] and s["spi"] == d["spi"]
        assert s["born"] < life and all(i < life for i, _ in s["checks"])
        lib = self.library
        spi = lib.spis[s["spi"]]
        ref = sha256(str((d["a"], d["span"])).encode()).hexdigest()
        if d["mode"] == "reuse":
            assert s["module"] and lib.modules[s["module"]].policy_ref == ref
            assert (
                lib.request_implementation(spi.transition_request).module_id
                == s["module"]
            )
            return None
        assert d["mode"] == "check" and s["module"] is None
        s["checks"].append((life, ok))
        if not ok:
            del self.live[key]
        elif len(s["checks"]) == 2:
            m = lib.qualify(spi, ref, 2, 2, 2)
            assert m
            s["module"] = m.module_id
            return m.module_id
        return None
