"""Export de-identified study data and verify the paired analysis against both runs."""

from hashlib import sha256
from pathlib import Path
import csv
import json
import numpy as np
import analyze_acquisition as calc

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1] / "results"


def read(path, digest):
    data = path.read_bytes()
    assert sha256(data).hexdigest() == digest
    return json.loads(data)


def export():
    if not __debug__:
        raise RuntimeError("Enable assertions")
    base = ROOT / "acquisition-v39-20261226/open"
    audit = read(
        base / "audit.json",
        "5d13379c68b463fe6960a52a22cdabd67b951ffcb13a0761e20a535af5df132f",
    )
    run = read(base / "report.json", audit["report"])
    extra = read(
        ROOT / "advice-v40-20261226/report.json",
        "0643f48f211e0216a831dd42f52c5c11016cfc7d2e605d58b9879c356601ab40",
    )
    new = HERE / "acquisition.csv"
    with new.open("w", newline="") as f:
        out = csv.writer(f, lineterminator="\n")
        out.writerow(
            [
                "root",
                "world",
                "goal",
                "source_order",
                "tool_order",
                "arm",
                "conditions",
                "source_tools_changed",
                "weights_changed",
                "chosen_tools",
                "qualification",
                "test",
            ]
        )
        for i, (raw, table) in enumerate(zip(run["rows"], extra["rows"], strict=True)):
            r = raw["result"]
            p = r["plan"]
            assert p == table["plan"] and p["i"] == i
            assert r["eval"]["one"]["digest"] == r["eval"]["foK"]["digest"]
            assert r["eval"]["mask"]["digest"] == table["table"][0]["digest"]
            arms = {
                **r["eval"],
                **{f"tool{j}": b for j, b in enumerate(table["table"][1:])},
            }

            def seq(a):
                return [step[0] for src in r["train"][a] for step in src["batches"]]

            for a, b in arms.items():
                assert b["order"] == arms["mask"]["order"]
                known = (
                    len(r["banks"][b["source"]]["confirmed"]) if "source" in b else -1
                )
                q = b["checks"]
                assert len(q) == 5
                assert all(bool(c["module"]) == (c["hits"] == 4) for c in q)
                out.writerow(
                    [
                        i,
                        p["world"],
                        p["goal"],
                        "-".join(p["source"]),
                        "".join(map(str, b["order"])),
                        a,
                        known,
                        int(seq("fo0") != seq("foK")),
                        int(
                            arms["fo0_common"]["template"]
                            != arms["v3_common"]["template"]
                        ),
                        *[
                            "".join(str(c[key]) for c in q)
                            for key in ("tool", "hits", "test")
                        ],
                    ]
                )
    manifest = HERE / "SHA256SUMS"
    keep = [s for s in manifest.read_text().splitlines() if s.split()[1] != new.name]
    assert len(keep) == 6
    for line in keep:
        digest, name = line.split()
        assert sha256((HERE / name).read_bytes()).hexdigest() == digest
    manifest.write_text(
        "\n".join(keep + [sha256(new.read_bytes()).hexdigest() + "  " + new.name])
        + "\n"
    )
    rows, effects, arrays = calc.main()
    for i, metrics in enumerate(audit["rows"]):
        for a, arm in metrics.items():
            for key in ("cost", "passed", "known", "initial", "terminal"):
                assert rows[i][a][key] == arm[key]
    for key, values in effects.items():
        target = audit["effects"][key]
        np.testing.assert_allclose(
            values, [target[q] for q in ("mean", "lo", "hi")], atol=1e-12, rtol=0
        )
    for arm, array in arrays.items():
        np.testing.assert_array_equal(
            array.reshape(-1, 3), extra["stats"][arm]["cells"]
        )
    print("Export verified against both study reports.")


if __name__ == "__main__":
    export()
