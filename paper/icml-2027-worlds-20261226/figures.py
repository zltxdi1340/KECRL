"""Result plots, with exactly the same paired units as reproduce.py."""

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import FormatStrFormatter
import numpy as np
import reproduce as rep

mpl.rcParams.update(
    {
        "font.size": 8.2,
        "font.family": "DejaVu Sans",
        "pdf.fonttype": 42,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.6,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "text.color": "#162538",
        "axes.labelcolor": "#162538",
        "xtick.color": "#162538",
        "ytick.color": "#162538",
    }
)
ink = "#17324D"
teal = "#00796E"
amber = "#A94719"


def save(fig, stem):
    fig.savefig(
        rep.HERE / (stem + ".pdf"),
        metadata={"Creator": "Matplotlib", "CreationDate": None},
    )
    plt.close(fig)


def forest():
    groups = rep.coverage()
    f, axes = plt.subplots(1, 2, figsize=(6.75, 2.33), gridspec_kw={"wspace": 1.02})
    f.subplots_adjust(left=0.20, right=0.97, top=0.80, bottom=0.235)
    for j, (ax, (key, (_, eff))) in enumerate(zip(axes, groups.items())):
        labels = [
            [
                "All vs off",
                "Gather vs off",
                "Prep vs off",
                "All vs prep",
                "All vs gather",
                "All vs retry",
            ],
            [
                "All vs off",
                "Wood vs off",
                "Other vs off",
                "All vs other",
                "All vs wood",
                "All vs memory",
            ],
        ][j]
        order = [0, 2, 1, 4, 3, 6] if not j else [0, 1, 2, 3, 4, 6]
        ax.set_title(
            ["a   Technology families", "b   Wood gathering"][j],
            fontweight="bold",
            loc="left",
            pad=11,
            fontsize=9,
        )
        ax.axvline(0, color="#6b7788", lw=0.8, ls="--")
        ax.grid(axis="y", color="#e6eaed", lw=0.7)
        for row, k in enumerate(order):
            est, lo, hi = rep.ci(list(eff.values())[k])
            assert -1.05 < lo <= est <= hi < 1.05
            color = teal if row in (1, 3) else ink if row != 5 else amber
            ax.plot([lo, hi], [row, row], color=color, lw=1.5, solid_capstyle="round")
            ax.plot(est, row, "o" if row != 5 else "D", ms=4, color=color)
        ax.set_xlim(-1.05, 1.05)
        ax.set_xticks([-1, -0.5, 0, 0.5, 1])
        ax.set_yticks(range(len(labels)), labels)
        ax.set_ylim(5.5, -0.5)
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y", length=0, pad=5)
    f.text(0.5, 0.025, "Additional repeatable contrasts per stream", ha="center")
    save(f, "effects")


def cells():
    n, loss, parts = rep.decode()
    f, (ax, bx) = plt.subplots(
        1,
        2,
        figsize=(6.75, 2.34),
        gridspec_kw={"width_ratios": [1, 1.22], "wspace": 0.57},
    )
    f.subplots_adjust(left=0.088, right=0.962, bottom=0.23, top=0.77)
    ax.set_title(
        "a   Streams with observations",
        loc="left",
        fontweight="bold",
        fontsize=9,
        pad=17,
    )
    m = (n[:, 0] > 0).sum(0)
    b = (n[:, 3] > 0).sum(0)
    ax.imshow(
        m - b,
        aspect="auto",
        cmap=LinearSegmentedColormap.from_list("gain", ["#eef1f4", "#00695f"]),
        vmin=0,
        vmax=12,
    )
    for i in range(4):
        for j in range(4):
            ax.text(
                j,
                i,
                f"{b[i,j]} / {m[i,j]}",
                ha="center",
                va="center",
                color="white" if m[i, j] - b[i, j] >= 7 else ink,
                fontsize=7.4,
            )
    ax.set_xticks(range(4), ["None", "Wood", "Stone", "Iron"])
    ax.set_yticks(range(4), ["Stone", "Coal", "Iron", "Diamond"])
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_xlabel("Pickaxe type")
    bx.set_title(
        "b   Reduction in prediction error",
        loc="left",
        fontweight="bold",
        fontsize=9,
        pad=17,
    )
    bx.axvline(0, color="#6b7788", lw=0.8, ls="--")
    bx.grid(axis="y", color="#e6eaed", lw=0.7)
    for j, (k, cond) in enumerate(
        [
            ("conditional", slice(None)),
            ("pooled", slice(None)),
            ("conditional", slice(1, None)),
            ("pooled", slice(1, None)),
            ("conditional", slice(1)),
            ("pooled", slice(1)),
        ]
    ):
        delta = loss[k][:, 3, :, cond] - loss[k][:, 0, :, cond]
        est, lo, hi = rep.ci(delta.mean((1, 2)))
        cc = teal if j % 2 == 0 else amber
        bx.plot([lo, hi], [j, j], color=cc, lw=1.5)
        bx.plot(est, j, "o" if j % 2 == 0 else "D", color=cc, ms=4)
    bx.set_yticks([0.5, 2.5, 4.5], ["All", "With tool", "No tool"])
    bx.set_ylim(5.5, -0.5)
    bx.set_xlim(-0.032, 0.026)
    bx.set_xticks([-0.03, -0.02, -0.01, 0, 0.01, 0.02])
    bx.xaxis.set_major_formatter(FormatStrFormatter("%.2f"))
    bx.spines["left"].set_visible(False)
    bx.tick_params(axis="y", length=0)
    bx.set_xlabel("Brier loss, off minus all")
    f.text(0.09, 0.806, "Off / all, out of 40", fontsize=8, color=ink)
    f.text(0.54, 0.806, "●  Tool recorded", color=teal, fontsize=8)
    f.text(0.76, 0.806, "◆  Tools pooled", color=amber, fontsize=8)
    save(f, "readout")


if __name__ == "__main__":
    forest()
    cells()
