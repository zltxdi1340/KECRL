"""Typeset the native rule comparison from the anonymous exported counts."""

from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import numpy as np
from reproduce import native, ci, read

HERE = Path(__file__).resolve().parent
WORLDS = ("Mars default", "Mars B", "Mars C", "Mars D", "Crafter")
ARMS = ("All", "Wood only", "Other", "Off", "Memory")


def estimate(x, d):
    a, b, c = ci(x)

    def f(v):
        v = 0 if abs(v) < 0.5 * 10**-d else v
        return f"{v:.{d}f}".replace("-0.", "-.").replace(
            "0.", "." if abs(v) < 1 else "0."
        )

    return f"${f(a)}\\ [{f(b)},{f(c)}]$"


def write(name, rows):
    (HERE / name).write_text("\n".join(rows) + "\n")


def main():
    with redirect_stdout(StringIO()):
        _, data = native()
    calls = np.array([int(r["all_calls"]) for r in read("native_streams.csv")]).reshape(
        5, 12, 5
    )
    short = []
    detail = []
    for w, world in enumerate(WORLDS):
        loss = data["brier"][w]
        cover = data["covered"][w]
        cols = [world]
        cols.extend(str(cover[:, a].sum()) for a in (3, 0, 4))
        cols.extend(f"{loss[:,a].mean():.4f}"[1:] for a in (3, 0, 4))
        cols.append(estimate(loss[:, 0] - loss[:, 3], 4))
        short.append(" & ".join(cols) + r" \\")
        if w:
            detail.append(r"\addlinespace[3pt]")
        for a in [3, 0, 1, 2, 4]:
            row = [
                world if a == 3 else "",
                ARMS[a],
                cover[:, a].sum(),
                data["held"][w, :, a].sum(),
                calls[w, :, a].sum(),
                data["wood_calls"][w, :, a].sum(),
                data["contrasts"][w, :, a].sum(),
                f"{loss[:,a].mean():.4f}"[1:],
                "---" if a == 3 else estimate(cover[:, a] - cover[:, 3], 2),
            ]
            detail.append(" & ".join(str(k) for k in row) + r" \\")
    # Counts are shared across branches. Collapse the branch dimension first.
    y = np.array([int(r["positive_tests"]) for r in read("native_cells.csv")]).reshape(
        5, 12, 5, 4, 4
    )
    assert (y == y[:, :, :1]).all()
    total = y[:, :, 0].sum(1)
    tests = [
        " & ".join(
            [world] + [" / ".join(str(t) for t in values) for values in total[i]]
        )
        + r" \\"
        for i, world in enumerate(WORLDS)
    ]
    gaps = []
    for i, world in enumerate(WORLDS):
        l = data["brier"][i]
        gaps.append(
            " & ".join(
                [world]
                + [estimate(l[:, a] - l[:, b], 4) for a, b in [(0, 2), (1, 3), (4, 0)]]
            )
            + r" \\"
        )
    write("native_yields.tex", tests)
    write("native_gaps.tex", gaps)
    lines = []
    for i, k in enumerate(("Mars 默认", "Mars B", "Mars C", "Mars D", "Crafter")):
        nums = [str(data["covered"][i, :, j].sum()) for j in (3, 0, 4)]
        means = [f"{data['brier'][i,:,j].mean():.4f}" for j in (3, 0, 4)]
        lines.append(" & ".join([k, *nums, *means]) + r" \\")
    write("story_table.tex", lines + [r"\bottomrule"])
    write("native_table.tex", short)
    write("native_detail.tex", detail)


if __name__ == "__main__":
    main()
