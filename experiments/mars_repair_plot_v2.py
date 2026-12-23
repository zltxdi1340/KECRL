"""Plot the observed paired transitions and calibration from v2 records."""

import json
from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties


def plot(src, path):
    paired = json.loads((src / "audit.json").read_text())["paired"]
    brier = json.loads((src / "summary.json").read_text())["calibration"]
    ink = "#173650"
    red = "#BA5634"
    green = "#087769"
    font = FontProperties(
        fname="/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
    )
    fig, (left, right) = plt.subplots(
        1, 2, figsize=(11, 3.45), gridspec_kw={"width_ratios": [1, 1.35]}
    )
    for ax in (left, right):
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=6, labelsize=12, labelcolor=ink)
        ax.invert_yaxis()
        ax.set_xticks([])
    left.set_title(
        "A   对旧 B 的执行成功率预测误差",
        fontproperties=font,
        fontsize=15,
        color=ink,
        loc="left",
        pad=15,
    )
    left.set_xlim(0, 0.325)
    for i, key in enumerate(("legacy", "pooled", "grouped")):
        v = brier[key]
        left.barh(i, v, 0.50, color=[ink, "#597589", green][i])
        left.text(v + 0.007, i, f"{v:.4f}", va="center", fontsize=12, color=ink)
    left.set_yticks(range(3), ["旧资格", "合并探测", "分方向探测"], fontproperties=font)
    right.set_title(
        "B   旧 B 的成功案例变失败  /  失败案例变成功",
        fontproperties=font,
        fontsize=15,
        color=ink,
        loc="left",
        pad=15,
    )
    right.set_xlim(-413, 335)
    right.axvline(0, color="#aabcca", lw=1)
    for i, name in enumerate(("local", "full", "back")):
        a = -paired[name]["lost"]
        b = paired[name]["rescued"]
        right.barh(i, a, 0.5, color=red)
        right.barh(i, b, 0.5, color=green)
        right.text(a - 13, i, str(a), ha="right", va="center", color=red, fontsize=12)
        right.text(b + 13, i, f"+{b}", va="center", color=green, fontsize=12)
    right.set_yticks(
        range(3), ["局部练习", "整体练习", "原路返回"], fontproperties=font
    )
    fig.subplots_adjust(top=0.77, bottom=0.10, left=0.1, right=0.98, wspace=0.36)
    fig.savefig(path, dpi=210)


if __name__ == "__main__":
    plot(*map(Path, sys.argv[1:]))
