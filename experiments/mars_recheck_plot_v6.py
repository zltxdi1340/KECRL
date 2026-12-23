"""Plot charged costs and blockwise paired differences from immutable receipts."""

from pathlib import Path
import json, sys
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import fontManager, FontProperties


def plot(folder, path):
    given = json.loads((folder / "online.json").read_text())["aggregate"]
    paid = json.loads((folder / "paid/summary.json").read_text())
    font = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
    fontManager.addfont(font)
    navy, green, red, light = "#15394D", "#007A70", "#B34820", "#DFE8ED"
    plt.rcParams.update(
        {
            "font.family": FontProperties(fname=font).get_name(),
            "font.size": 12,
            "text.color": navy,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.spines.left": False,
            "axes.edgecolor": light,
            "xtick.color": navy,
            "ytick.color": navy,
            "axes.unicode_minus": False,
        }
    )
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4.2))
    fig.subplots_adjust(left=0.07, right=0.97, bottom=0.17, top=0.83, wspace=0.31)
    xs = list(range(8, 129, 8))
    old = given["online"]["curve"]
    supplied = [x - y for x, y in zip(old, given["pretest"]["curve"])]
    charged = [paid["savings"][str(i)] for i in xs]
    for ax in (a, b):
        ax.tick_params(length=0, pad=6)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color=light)
        ax.axhline(0, color=navy, lw=1)
    a.plot(xs, supplied, color=green, lw=2.6, label="检查时给木材")
    a.plot(xs, charged, color=red, lw=2.6, label="检查时自行取材")
    a.set_xlim(6, 151)
    a.set_ylim(-285, 285)
    a.set_xticks([8, 32, 64, 96, 128])
    a.set_xlabel("每条流累计任务数", color=navy)
    a.text(131, supplied[-1], "+230", va="center", color=green)
    a.text(131, charged[-1], "−43", va="center", color=red)
    a.text(29, 186, "给木材", color=green)
    a.text(31, -191, "自行取材", color=red)
    a.set_title("提前验证节省的总步数", loc="left", pad=16, color=navy, fontsize=15)
    values = [sum(paid["delta"][i : i + 2]) for i in range(0, 16, 2)]
    b.bar(range(8), values, color=[green if v > 0 else red for v in values], width=0.68)
    b.set_xticks(range(8), range(1, 9))
    b.set_ylim(-32, 25)
    b.set_xlabel("配对组编号", color=navy)
    b.set_title("自行取材后的组内步差", loc="left", pad=16, color=navy, fontsize=15)
    for i, v in enumerate(values):
        b.text(i, v + (2.5 if v >= 0 else -2.5), str(v), ha="center", va="center")
    with path.open("xb") as fp:
        fig.savefig(fp, format="png", dpi=215, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    plot(*map(Path, sys.argv[1:]))
