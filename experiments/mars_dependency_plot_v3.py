"""Draw observed paths for the same blocked sand tile on root 3211, example 69."""

from pathlib import Path
import sys, json
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.font_manager import FontProperties
from matplotlib.patches import FancyBboxPatch

FONT = FontProperties(fname="/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
INK = "#16334A"
GREEN = "#00766C"
RED = "#B55635"
MOVE = ((-1, 0), (1, 0), (0, -1), (0, 1))


def label(ax, x, y, s, c=INK, size=12):
    ax.text(
        x,
        y,
        s,
        fontproperties=FONT,
        color=c,
        fontsize=size,
        ha="center",
        va="center",
        zorder=5,
    )


def plot(folder, dest):
    it = json.loads((folder / "ids.json").read_text())["3211"]["test"][69]
    row = next(
        r
        for r in json.loads((folder / "test-2.json").read_text())
        if r["root"] == "3211" and r["i"] == 69
    )
    assert it["board"] == [[4, 0], [1, 1], [-1, 1]] and it["trees"] == [[3, 0]]
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2))
    for ax, k, title in zip(
        axes, "ABC", ["A   空手 · 正面", "B   制镐 · 复用 A", "C   制镐 · 侧面"]
    ):
        ax.axis("off")
        ax.set(xlim=(-1.65, 4.65), ylim=(3.3, -1.5), aspect="equal")
        label(ax, 1.5, -1.07, title, size=16)
        for x in range(-1, 5):
            for y in range(3):
                fc, txt = "#EEF4F4", ""
                if [x, y] in it["board"]:
                    i = it["board"].index([x, y])
                    fc, txt = [("#F9DE9A", "沙"), ("#D5E2EB", "台"), ("#D5E2EB", "炉")][
                        i
                    ]
                if [x, y] in it["trees"]:
                    fc, txt = "#C2DACA", "树"
                if (x, y) == (0, 0):
                    txt = "起"
                if (x, y) == (0, 1) and k != "A":
                    txt = "镐"
                ax.add_patch(
                    FancyBboxPatch(
                        (x - 0.46, y - 0.46),
                        0.92,
                        0.92,
                        boxstyle="round,pad=0,rounding_size=.09",
                        fc=fc,
                        ec="none",
                    )
                )
                label(ax, x, y, txt)
        p = np.zeros(2)
        f = 3
        r = row["runs"][k]
        for i, a in enumerate(r["actions"]):
            if a == 4:
                continue
            q = p + MOVE[f if a == 5 else a]
            c = GREEN if k == "C" else INK
            offset = np.zeros(2)
            if k == "B" and i in [0, 2]:
                offset[0] = -0.23 if i == 0 else 0.23
            if a == 5 and r["y"] is None:
                c = RED
            ax.annotate(
                "",
                xy=q + offset,
                xytext=p + offset,
                arrowprops=dict(
                    arrowstyle="-|>",
                    color=c,
                    lw=2.4,
                    shrinkA=10,
                    shrinkB=10,
                    mutation_scale=15,
                    linestyle="dashed" if a == 5 else "solid",
                ),
            )
            if a < 4:
                p, f = q, a
        label(
            ax,
            1.5,
            2.94,
            f"{len(r['actions'])} 步   "
            + ("未接触沙地" if r["y"] is None else "取得树苗"),
            RED if r["y"] is None else GREEN,
            14,
        )
    fig.subplots_adjust(left=0.01, right=0.99, top=0.99, bottom=0.01, wspace=0.055)
    fig.savefig(dest, dpi=200, bbox_inches="tight", pad_inches=0.03)


if __name__ == "__main__":
    plot(*map(Path, sys.argv[1:]))
