"""External applicability check for qualified native stations, keyed by visible edges."""


def edges(o):
    return tuple(sorted(k for k, z in o["near"].items() if z == "edge"))


class ScopedTechnology:
    def __init__(self, skills, certified):
        self.native = skills.native
        self.rules = skills.rules
        self.skills = skills
        self.certified = frozenset(certified)

    @property
    def movement(self):
        return self.skills.movement

    @movement.setter
    def movement(self, value):
        self.skills.movement = value

    @property
    def libraries(self):
        return self.skills.libraries

    def resolve(self, key, o):
        e = edges(o)
        if self.rules[key].stations and e and (key, e) not in self.certified:
            return None
        return self.skills.resolve(key, o)

    def offers(self, o):
        return {
            k: r.action for k, r in self.rules.items() if self.resolve(k, o) is not None
        }


def certify(skills, rows):
    pairs = {}
    maps = {}
    for row in rows:
        key, side, rep = row["key"], row["side"], row["rep"]
        rule = skills.rules[key]
        if not rule.stations or rep not in (0, 1):
            raise ValueError("invalid edge test")
        tag = key, side, rep
        if tag in pairs or row["map_sha"] in maps:
            raise ValueError("duplicate eligibility case")
        maps[row["map_sha"]] = tag
        base, edge = row["center"], row["boundary"]
        a, b = base["before"], edge["before"]
        if (
            edges(a)
            or edges(b) != (side,)
            or dict(a, near={**a["near"], side: "edge"}) != b
        ):
            raise ValueError("unpaired observations")
        for sample in (base, edge):
            if (
                sample["action"] != rule.action
                or skills.resolve(key, sample["before"]).policy_ref != rule.ref
            ):
                raise ValueError("wrong module")
        if not rule.passes(a, base["after"]):
            raise ValueError("invalid center control")
        pairs[tag] = rule.passes(b, edge["after"])
    return {
        (k, (side,))
        for k, side, _ in pairs
        if all(pairs.get((k, side, j), False) for j in range(2))
    }
