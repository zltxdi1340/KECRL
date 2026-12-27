"""Post hoc: where did v37 advice cover v39 gains? No training or policy selection."""

import argparse
import csv
import io
from hashlib import sha256
from pathlib import Path

PACKAGE = Path("paper/icml-2027-acquisition-20261226")
DIGESTS = {
    "acquisition.csv": "5ea61a6de020eebfdb72415f0dc0360657ec176ee52df9df05ab7a1489a4ce8d",
    "native_cells.csv": "544054e31547254b55d9d7053507eca6cce4a2433844fbd3c446b3427aeb75bc",
}
TOOLS = ("none", "wood_pickaxe", "stone_pickaxe", "iron_pickaxe")
BRANCHES = ("full", "no_reuse", "wood", "other", "memory")


def read(directory, name):
    data = (directory / name).read_bytes()
    if sha256(data).hexdigest() != DIGESTS[name]:
        raise ValueError(f"Unexpected v39/v40 input: {name}")
    return csv.DictReader(io.StringIO(data.decode("utf-8")))


def outcome(row):
    q = row["qualification"]
    return (8 + 16 * (q.index("4") if "4" in q else 4), int("4" in q))


def audit(directory):
    records = {(int(r["root"]), r["arm"]): r for r in read(directory, "acquisition.csv")}
    # Suggestions use observations only. Test outcomes and opportunity strata are not inputs.
    eligible = {
        (r["world"], int(r["stream"]), r["arm"], r["mineral"], r["tool"])
        for r in read(directory, "native_cells.csv")
        if int(r["n"]) >= 2 and r["n"] == r["h"]
    }
    print("arm goal pairs advised faster_if_probed covered_faster faster "
          "saved_if_probed saved_if_advised saved pass_delta mismatches")
    for branch in BRANCHES:
        values = []
        for i in range(48):
            base = records[i, "mask"]
            world, goal = base["world"], base["goal"]
            for stream in range(12):
                tool = next(
                    (t for t in base["tool_order"]
                     if (world, stream, branch, goal, TOOLS[int(t)]) in eligible),
                    None,
                )
                chosen = base if tool is None else records[i, "tool" + tool]
                cost, passed = outcome(base)
                specific = outcome(records[i, "foK"])
                natural = outcome(chosen)
                gap = cost - specific[0]
                advised = tool is not None
                values.append((goal, 1, advised, gap > 0, advised and gap > 0,
                               natural[0] < cost, gap, gap if advised else 0,
                               cost - natural[0], natural[1] - passed,
                               advised and natural != specific))
        for name in ("all", "coal", "iron", "diamond"):
            subset = [v[1:] for v in values if name in ("all", v[0])]
            print(branch, name, *(sum(col) for col in zip(*subset)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, nargs="?", default=PACKAGE)
    audit(parser.parse_args().directory)
