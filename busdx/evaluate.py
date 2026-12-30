"""Turn the predictions into a table and figures.

    python -m busdx.evaluate
"""

import argparse
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve

from .metrics import (
    auc, calibration_error, interval, recalibrate, sensitivity_specificity, sigmoid, threshold_for_sensitivity,
)  # fmt: skip

matplotlib.use("Agg")
NAMES = {"logistic": "Drawn outline, logistic", "forest": "Drawn outline, forest", "forest_oval": "Oval, forest",
         "network": "Network", "average": "Oval forest and network"}  # fmt: skip
COLOURS = {"logistic": "#8a8a84", "forest": "#b3541e", "forest_oval": "#e0a83c", "network": "#2a6fbb",
           "average": "#1b7f5c"}  # fmt: skip


def summarise(first, second):
    """One row per model and hospital. The threshold and the risk scale come from the first hospital only."""
    rows = []
    for name in NAMES:
        z1, y1 = first[name], first.malignant
        threshold, to_risk = threshold_for_sensitivity(y1, z1), recalibrate(z1, y1)
        for hospital, t in (("first", first), ("second", second)):
            z, y = t[name], t.malignant
            low, high = interval(auc, y, z, t.group)
            sensitivity, specificity = sensitivity_specificity(y, z, threshold)
            rows.append({
                "model": name, "hospital": hospital, "auc": auc(y, z), "auc_low": low, "auc_high": high,
                "sensitivity": sensitivity, "specificity": specificity,
                "calibration_error_raw": calibration_error(y, sigmoid(z)),
                "calibration_error": calibration_error(y, to_risk(z)),
            })  # fmt: skip
    return pd.DataFrame(rows)


def by_device(first):
    rows = []
    for device, t in first.groupby("device"):
        if t.malignant.nunique() == 2:
            rows.append({"device": device, "images": len(t), "cancers": int(t.malignant.sum()),
                         **{n: auc(t.malignant, t[n]) for n in NAMES}})  # fmt: skip
    return pd.DataFrame(rows)


def draw(path, first, second, table):
    fig, ax = plt.subplots(1, 3, figsize=(13.5, 4.3))
    for a, t, title in ((ax[0], first, "First hospital, unseen patients"), (ax[1], second, "Second hospital")):
        for name, text in NAMES.items():
            fpr, tpr, _ = roc_curve(t.malignant, t[name])
            a.plot(fpr, tpr, color=COLOURS[name], lw=1.8, label=f"{text} ({auc(t.malignant, t[name]):.3f})")
        if "birads" in t:
            for level in (3, 4, 5):
                se, sp = sensitivity_specificity(t.malignant, t.birads, level)
                a.plot(1 - sp, se, "k^", ms=6)
                a.annotate(f"BI-RADS {level}+", (1 - sp, se), xytext=(9, -22), textcoords="offset points",
                           fontsize=8, arrowprops={"arrowstyle": "-", "lw": 0.5})  # fmt: skip
        a.plot([0, 1], [0, 1], color="#bbbbbb", lw=0.8, ls=":")
        a.set(xlabel="False alarms", ylabel="Cancers found", title=title)
        a.legend(frameon=False, fontsize=8, loc="lower right", title="AUC", title_fontsize=8)
    to_risk = recalibrate(first.average, first.malignant)
    for t, text, colour in ((first, "First hospital", "#1b7f5c"), (second, "Second hospital", "#b3541e")):
        risk, y = to_risk(t.average), t.malignant.to_numpy()
        parts = np.array_split(np.argsort(risk), 10)
        ax[2].plot([risk[p].mean() for p in parts], [y[p].mean() for p in parts], "o-", color=colour, label=text, ms=5)
    ax[2].plot([0, 1], [0, 1], color="#bbbbbb", lw=0.8, ls=":")
    ax[2].set(xlabel="Stated risk of cancer", ylabel="Actual share of cancers", title="Is the stated risk right?")
    ax[2].legend(frameon=False, fontsize=9)
    for a in ax:
        a.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def draw_weights(path, weights):
    order = weights.mean().abs().sort_values().index
    fig, a = plt.subplots(figsize=(7, 4.2))
    mean, spread = weights[order].mean(), weights[order].std()
    a.barh(order, mean, xerr=spread, color=np.where(mean > 0, "#b3541e", "#2a6fbb"), error_kw={"lw": 1})
    a.axvline(0, color="#333333", lw=0.8)
    a.set_xlabel("Pull towards benign (left) or malignant (right)")
    a.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", default="results")
    out = Path(p.parse_args().out)
    first, second = pd.read_csv(out / "first_hospital.csv"), pd.read_csv(out / "second_hospital.csv")
    table = summarise(first, second)
    table.to_csv(out / "summary.csv", index=False, float_format="%.4f")
    devices = by_device(first)
    devices.to_csv(out / "by_device.csv", index=False, float_format="%.4f")
    print(table.round(3).to_string(index=False), "\n\n", devices.round(3).to_string(index=False), sep="")
    for level in (3, 4, 5):
        se, sp = sensitivity_specificity(first.malignant, first.birads, level)
        print(f"radiologist, BI-RADS {level} or higher: sensitivity {se:.3f}, specificity {sp:.3f}")
    draw(out / "results.png", first, second, table)
    draw_weights(out / "measurements.png", pd.read_csv(out / "logistic_weights.csv"))


if __name__ == "__main__":
    main()
