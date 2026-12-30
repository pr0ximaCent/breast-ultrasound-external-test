"""Draw the README images: the cover and the method diagram.

    python assets/make_images.py
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch

sys.path.insert(0, str(Path(__file__).parents[1]))
from busdx.data import list_images, load

HERE = Path(__file__).parent
BLUE, INK, MUTED = "#257de0", "#191919", "#666666"


def flow(path, steps, note):
    """Draw the method as a row of boxes. `steps` is a list of (title, detail)."""
    fig, ax = plt.subplots(figsize=(12, 2.9))
    n = len(steps)
    for i, (title, detail) in enumerate(steps):
        box = FancyBboxPatch((i, 0), 0.8, 1, boxstyle="round,pad=0,rounding_size=0.04", fc="#f3f7fd", ec=BLUE, lw=1.4)
        ax.add_patch(box)
        ax.text(i + 0.4, 0.8, title, ha="center", va="center", fontsize=11.5, weight="bold", color=INK)
        ax.text(i + 0.4, 0.38, detail, ha="center", va="center", fontsize=9.5, color=MUTED, linespacing=1.45)
        if i < n - 1:
            arrow = {"arrowstyle": "-|>", "color": INK, "lw": 1.4}
            ax.annotate("", (i + 0.985, 0.5), (i + 0.815, 0.5), arrowprops=arrow)
    ax.text(0, -0.2, note, fontsize=10, color=MUTED, va="top")
    ax.set_xlim(-0.03, n - 0.17)
    ax.set_ylim(-0.38, 1.05)
    ax.axis("off")
    fig.savefig(path, dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def cover():
    """A benign and a malignant lesion from each hospital, with the outline that comes with the data."""
    first, second = list_images()
    rows = [(first, 0, "First hospital: benign"), (first, 1, "First hospital: malignant"),
            (second, 0, "Second hospital: benign"), (second, 1, "Second hospital: malignant")]  # fmt: skip
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.6), layout="constrained")
    for ax, (table, kind, title) in zip(axes, rows):
        row = table[table.malignant == kind].iloc[12]
        x, m = load(row.image, row["mask"])
        ax.imshow(x, cmap="gray", aspect="equal")
        ax.contour(m.astype(float), [0.5], colors="#e0503a" if kind else "#4fa3ff", linewidths=1.8)
        ax.set_title(title, fontsize=12)
        ax.axis("off")
    fig.savefig(HERE / "cover.png", dpi=140, facecolor="white")
    plt.close(fig)


def outlines():
    """Eight randomly picked outlines per group. Nothing but the drawn shape."""
    first, second = list_images()
    fig, axes = plt.subplots(2, 16, figsize=(13, 2.5), layout="constrained")
    for half, (table, title) in enumerate(((first, "First hospital"), (second, "Second hospital"))):
        for row, kind in enumerate(("Benign", "Malignant")):
            some = table[table.malignant == row].sample(8, random_state=0)
            for ax, image, mask in zip(axes[row, half * 8 :], some.image, some["mask"]):
                m = load(image, mask)[1]
                ys, xs = np.nonzero(m)
                r = max(np.ptp(ys), np.ptp(xs)) // 2 + 8
                cy, cx = (ys.min() + ys.max()) // 2, (xs.min() + xs.max()) // 2
                m = np.pad(m, r)[cy : cy + 2 * r, cx : cx + 2 * r]
                ax.imshow(np.where(m[..., None], [0.88, 0.31, 0.23] if row else [0.31, 0.64, 1.0], 1.0))
                ax.set(xticks=[], yticks=[])
                ax.spines[:].set_visible(False)
            if half == 0:
                axes[row, 0].set_ylabel(kind, fontsize=11)
        axes[0, half * 8 + 3].set_title(title, fontsize=12, x=1.1)
    fig.savefig(HERE / "outlines.png", dpi=140, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    cover()
    outlines()
    flow(
        HERE / "method.png",
        [
            ("First hospital", "1,875 images of\n1,064 patients\n(Brazil)"),
            ("Two views", "13 measurements\nof the outline, or\nthe picture itself"),
            ("Train", "5 rounds, each\npatient held out\nonce"),
            ("Second hospital", "623 images\n(Egypt), used only\nfor testing"),
            ("Judge", "cancers found,\nfalse alarms,\nhonest risk?"),
        ],
        "The alarm threshold and the risk scale are set in the first hospital and never changed for the second.",
    )
