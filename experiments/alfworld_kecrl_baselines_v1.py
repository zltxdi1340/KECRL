"""Interface-matched high-level adaptations, not original-code reproductions."""

from collections import Counter, defaultdict

from src.environments.alfworld_kecrl_adapter_v1 import PREDICATES, Truth


METHODS = {
    "Static": (False, False), "K-only": (True, False), "S-only": (False, True), "Full": (True, True),
    "STRIPS-RL": (False, False), "MTSGI": (False, False), "Causal HRL": (False, False),
    "Unverified-Rule-Update": (False, False),
}


def role_literals(obs, option):
    bindings = dict(zip(option.target.args, ("object", "destination")))
    for atom, _ in option.hold:
        if atom.name == "At":
            bindings.setdefault(atom.args[0], "receptacle")
    return {(atom.name, tuple(bindings[arg] for arg in atom.args), value.name) for atom, value in obs.facts
            if value is not Truth.UNKNOWN and all(arg in bindings for arg in atom.args)}


def signature(option):
    return (option.family, option.command.split()[0], option.target.name,
            tuple(sorted(option.knowledge.applicability_scope.items())))


class FrameworkArm:
    def __init__(self):
        self.updates = 0

    def begin_task(self):
        pass

    def observe(self, option, before, after):
        pass

    def proposal(self, options, obs):
        return options[0] if options else None


class StripsRL(FrameworkArm):
    def __init__(self):
        super().__init__()
        self.operators = {}

    def observe(self, option, before, after):
        if after.detect(option.target) is not Truth.TRUE or before.detect(option.target) is Truth.TRUE:
            return
        prev, following = role_literals(before, option), role_literals(after, option)
        key = signature(option)
        add, delete = set(), set()
        for name, args, value in following:
            opposite = "FALSE" if value == "TRUE" else "TRUE"
            if (name, args, opposite) in prev:
                (add if value == "TRUE" else delete).add((name, args))
        if key in self.operators:
            req, old_add, old_delete = self.operators[key]
            prev, add, delete = req & prev, old_add & add, old_delete & delete
        self.operators[key] = prev, add, delete
        self.updates += 1

    def proposal(self, options, obs):
        def score(option):
            req, add, delete = self.operators.get(signature(option), (set(), set(), set()))
            return bool(add) and req <= role_literals(obs, option), len(add) - len(delete)

        return max(options, key=score, default=None)


class MTSGI(FrameworkArm):
    def __init__(self):
        super().__init__()
        self.local = defaultdict(list)
        self.transfer = defaultdict(set)

    def begin_task(self):
        for key in self.local:
            self.transfer[key].update(self.dnf(key, transfer=False))
        self.local.clear()

    def dnf(self, key, *, transfer=True):
        samples = self.local.get(key, ())
        positives = {state for state, reached in samples if reached}
        negatives = {state for state, reached in samples if not reached}
        clauses = set(self.transfer.get(key, ())) if transfer else set()
        for positive in positives:
            if any(positive <= negative for negative in negatives):
                continue
            clause = set(positive)
            for literal in sorted(positive):
                reduced = clause - {literal}
                if reduced and not any(reduced <= negative for negative in negatives):
                    clause = reduced
            if clause:
                clauses.add(frozenset(clause))
        clauses = {clause for clause in clauses if not any(clause <= negative for negative in negatives)}
        return {clause for clause in clauses if not any(other < clause for other in clauses)}

    def observe(self, option, before, after):
        outcome = after.detect(option.target)
        if before.detect(option.target) is Truth.TRUE or outcome is Truth.UNKNOWN:
            return
        self.local[signature(option)].append((frozenset(role_literals(before, option)), outcome is Truth.TRUE))
        self.updates += 1

    def proposal(self, options, obs):
        return max(options, key=lambda option: any(clause <= role_literals(obs, option)
                                                  for clause in self.dnf(signature(option))), default=None)


class CausalHRL(FrameworkArm):
    def __init__(self):
        super().__init__()
        self.effects = defaultdict(Counter)
        self.option_values = defaultdict(float)

    def intervention(self, scope, *, control, contrast):
        if control and contrast:
            self.effects[scope]["Open_not_required_witness"] += 1
            self.updates += 1

    def absent_parent_witness(self, scope):
        return bool(self.effects[scope]["Open_not_required_witness"])

    def observe(self, option, before, after):
        key = signature(option)
        if after.detect(option.target) is not Truth.UNKNOWN:
            reward = float(after.detect(option.target) is Truth.TRUE)
            self.option_values[key] += .2 * (reward - self.option_values[key])
            self.updates += 1

    def proposal(self, options, obs):
        def score(option):
            scope = option.knowledge.applicability_scope.get("appliance_class")
            return self.option_values[signature(option)] + .2 * bool(self.effects[scope]["Open_not_required_witness"])

        return max(options, key=score, default=None)


class UnverifiedRuleUpdate(FrameworkArm):
    def __init__(self):
        super().__init__()
        self.rule_memory = Counter()
        self.unverified_guards = defaultdict(Counter)

    def observe(self, option, before, after):
        value = after.detect(option.target)
        if value is not Truth.UNKNOWN:
            key = signature(option)
            reached = value is Truth.TRUE
            self.rule_memory[key] += 1 if reached else -1
            for name, args, truth in role_literals(before, option):
                if truth == "FALSE":
                    self.unverified_guards[key][name, args, "TRUE"] += -1 if reached else 1
            self.updates += 1

    def proposal(self, options, obs):
        def score(option):
            key = signature(option)
            observed = role_literals(obs, option)
            unsupported = sum((name, args, truth) not in observed for (name, args, truth), weight
                              in self.unverified_guards[key].items() if weight > 0)
            return self.rule_memory[key] - unsupported

        return max(options, key=score, default=None)


def make_arm(name):
    if name not in METHODS:
        raise ValueError("unknown comparison arm")
    return {"STRIPS-RL": StripsRL, "MTSGI": MTSGI, "Causal HRL": CausalHRL,
            "Unverified-Rule-Update": UnverifiedRuleUpdate}.get(name, FrameworkArm)()


def interface_contract():
    from experiments.alfworld_kecrl_skills_v1 import CommandPolicy, action_space
    from src.environments.alfworld_kecrl_adapter_v1 import PublicDetector

    return PublicDetector, tuple(PREDICATES.items()), CommandPolicy, action_space, 48000
