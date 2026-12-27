"""Export empirical counts and matched one-step tests. No simulator state is exported."""

import itertools

from reproduce import ARMS, MINERALS, TOOLS

WORLDS = ("default", "world_npc_ach", "world_terr_ach", "world_terr_npc_ach", "crafter")
DIGESTS = {
    "mars-worlds-v37-20261226": (
        "c0a1e8c86fb61433d4a988cd3633110730535fa7acce94c7a3de22e0f43a099b",
        "93e2aa3f69e06e50d1d8fa2addcc13e19ebd65b89c2a0955cee5dfb9cdb8a58e",
    ),
    "crafter-native-v38-20261226": (
        "84cad39eed5c9d56bbb9e83aea2c7d41133f7ee437c75f33b81a0ffe4380c4df",
        "b88064a09a015d06cc696fb64f673bd877f071af4fec1882484380126e71ea4e",
    ),
}


def native_tables(results, bound):
    streams = []
    cells = []
    for batch, (audit_sha, panel_sha) in DIGESTS.items():
        wnames = WORLDS[:4] if batch.startswith("mars") else WORLDS[4:]
        folder = results / batch / "open"
        audit = bound(folder / "audit.json", audit_sha)
        panel = bound(folder / "panel.json", panel_sha)
        assert panel["audit"] == audit_sha
        gate = bound(folder / "gate.json", audit["gate"])
        cfg = bound(folder / "design.json", gate["design"])
        assert cfg["strokes"] is False and cfg["worlds"] == list(wnames) * 12
        assert (cfg["prefix"], cfg["continuation"]) == (1260, 3360)
        assert (
            len(audit["rows"])
            == len(panel["labels"])
            == len(panel["rows"])
            == cfg["n"]
            == len(wnames) * 12
        )
        assert tuple(cfg["arms"]) == ARMS["wood"]
        for i, row in enumerate(audit["rows"]):
            name = wnames[i % len(wnames)]
            stream = i // len(wnames)
            labels = panel["labels"][i]
            assert row["world"] == name and row["i"] == i and len(labels) == 64
            for arm in ARMS["wood"]:
                s = row["scores"][arm]
                stats = panel["rows"][i][arm]
                assert len(s["cells"]) == 16 and len(s["new"]) == stats["contrasts"]
                assert set(s["new"]) <= set(MINERALS)
                assert len(set(s["new"])) == len(s["new"])
                assert (
                    s["wood_calls"]
                    == stats["wood_calls"]
                    == s["keys"].get("acquire/wood", 0)
                )
                assert sum(s["keys"].values()) == s["metrics"].get("tech_use", 0)
                streams.append(
                    [
                        name,
                        stream,
                        arm,
                        *[int(z in s["new"]) for z in MINERALS],
                        s["covered"],
                        stats["held"],
                        s["wood_calls"],
                        sum(s["keys"].values()),
                        s["metrics"]["lives"],
                        s["metrics"]["deaths"],
                    ]
                )
                loss = []
                for j, (z, t) in enumerate(itertools.product(MINERALS, TOOLS)):
                    f, h = s["cells"][j]
                    tests = labels[4 * j : 4 * j + 4]
                    assert all(
                        (l["z"], l["t"]) == (z, t) and l["y"] in (0, 1) for l in tests
                    )
                    cells.append(
                        [name, stream, arm, z, t, f + h, h, sum(l["y"] for l in tests)]
                    )
                    loss.extend([((1 + h) / (2 + f + h) - l["y"]) ** 2 for l in tests])
                assert abs(sum(loss) / 64 - stats["brier"]) < 1e-12

    def order(row):
        return WORLDS.index(row[0]), row[1], ARMS["wood"].index(row[2])

    streams.sort(key=order)
    cells.sort(key=order)
    return [
        (
            "native_streams.csv",
            [
                "world",
                "stream",
                "arm",
                *MINERALS,
                "covered",
                "held",
                "wood_calls",
                "all_calls",
                "lives",
                "deaths",
            ],
            streams,
        ),
        (
            "native_cells.csv",
            ["world", "stream", "arm", "mineral", "tool", "n", "h", "positive_tests"],
            cells,
        ),
    ]
