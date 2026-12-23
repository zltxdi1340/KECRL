"""Render one blind discovery history and a held-out comparison."""

import json
from pathlib import Path
import sys
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
import numpy as np

FONT = FontProperties(fname="/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
INK = "#19374F"
JADE = "#00796D"
BLUE = "#526E8D"


def draw(src, dest):
    data = json.loads((src / "summary.json").read_text())["summary"]
    history = json.loads((src / "frozen.json").read_text())["3211/variable/joint"][
        "final"
    ]["history"]
    fig, (left, right) = plt.subplots(
        1, 2, figsize=(12, 4), gridspec_kw={"width_ratios": [1, 1.45]}
    )
    for ax in (left, right):
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=6, labelsize=13, labelcolor=INK)
    left.set_title(
        "A    一条流学到的完成概率",
        loc="left",
        fontproperties=FONT,
        fontsize=16,
        color=INK,
        pad=17,
    )
    for x, hit, k, (n, h, cost) in history:
        row = 2 * x + int(not hit)
        col = int(k == "C")
        p = (h + 1) / (n + 2)
        left.add_patch(
            plt.Rectangle((col, row), 0.97, 0.93, fc=JADE if p > 0.65 else "#E7EFF3")
        )
        left.text(
            col + 0.485,
            row + 0.465,
            f"{100*p:.1f}%",
            ha="center",
            va="center",
            fontsize=14,
            color="white" if p > 0.65 else INK,
        )
    left.set(xlim=(0, 2), ylim=(4, 0))
    left.set_yticks(
        np.arange(4) + 0.46,
        ["横向 · A 到位", "横向 · A 未到", "纵向 · A 到位", "纵向 · A 未到"],
        fontproperties=FONT,
    )
    left.set_xticks([0.48, 1.48], ["B", "C"])
    right.set_title(
        "B    迁移时 A 未到位后的有效补证率",
        loc="left",
        fontproperties=FONT,
        fontsize=16,
        color=INK,
        pad=17,
    )
    for i, name in enumerate(("previous", "outcome", "axis", "joint", "oracle")):
        p = data[f"variable/{name}/0.005"]["miss_rate"]
        right.barh(
            i,
            p,
            color=JADE if name == "joint" else BLUE if name != "oracle" else "#9EB4BF",
            height=0.59,
        )
        right.text(
            p + 0.012,
            i,
            f"{100*p:.2f}%",
            ha="left",
            va="center",
            fontsize=13,
            color=INK,
        )
    right.set_xlim(0, 0.78)
    right.set_yticks(
        range(5),
        ["固定换 C", "只看 A 的结果", "只看方向", "同时看两者", "已知依赖关系"],
        fontproperties=FONT,
    )
    right.set_xticks([])
    right.invert_yaxis()
    fig.subplots_adjust(left=0.128, right=0.98, top=0.8, bottom=0.13, wspace=0.55)
    fig.savefig(dest, dpi=200)


if __name__ == "__main__":
    draw(*map(Path, sys.argv[1:]))
