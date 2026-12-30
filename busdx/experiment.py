"""Train on the first hospital, then predict its held-out patients and every patient of the second hospital.

    python -m busdx.experiment
    python -m busdx.experiment --quick
"""

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .data import download, list_images, load
from .features import NAMES, as_oval, describe
from .metrics import auc
from .network import cut_out, fit, predict


def prepare_images(table):
    """Return the 13 measurements, the same with ovals instead of drawn outlines, and the cut-out of every lesion."""
    measured, plain, crops = [], [], []
    for image, mask in zip(table.image, table["mask"]):
        x, m = load(image, mask)
        measured.append(describe(x, m))
        plain.append(describe(x, as_oval(m)))
        crops.append(cut_out(x, m))
    return np.array(measured), np.array(plain), torch.from_numpy(np.stack(crops))


def log_odds(model, x):
    p = np.clip(model.predict_proba(x)[:, 1], 0.005, 0.995)
    return np.log(p / (1 - p))


def classical_models(seed):
    """Name, model, and whether it uses the drawn outlines (0) or ovals (1)."""
    return [
        ("logistic", make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)), 0),
        ("forest", RandomForestClassifier(500, min_samples_leaf=5, n_jobs=4, random_state=seed), 0),
        ("forest_oval", RandomForestClassifier(500, min_samples_leaf=5, n_jobs=4, random_state=seed), 1),
    ]


def one_by_one(x1, y1, x2, y2):
    """How well does each measurement alone separate the two diagnoses? 0.5 is a coin toss, 1 is perfect.

    The direction (does more mean benign or malignant?) comes from the first hospital.
    """
    rows = []
    for i, name in enumerate(NAMES):
        sign = 1 if auc(y1, x1[:, i]) > 0.5 else -1
        rows.append({"measurement": name, "first": auc(y1, sign * x1[:, i]), "second": auc(y2, sign * x2[:, i])})
    return pd.DataFrame(rows)


def run(first, second, epochs=12, pretrained=True, log=print):
    """Five rounds. In each, one fifth of the first hospital's patients is held out.

    The second hospital is predicted by all five models of a kind, and the log-odds are averaged.
    """
    first, second = first.copy(), second.copy()
    (*x1, c1), (*x2, c2) = prepare_images(first), prepare_images(second)
    y, folds = first.malignant.to_numpy(), sorted(first.fold.unique())
    names = ["logistic", "forest", "forest_oval", "network"]
    inside, outside = {n: np.zeros(len(first)) for n in names}, {n: np.zeros(len(second)) for n in names}
    weights = []
    for fold in folds:
        start = time.time()
        held, used = (first.fold == fold).to_numpy(), (first.fold != fold).to_numpy()
        assert not set(first.group[held]) & set(first.group[used]), "a patient is on both sides"
        for name, model, kind in classical_models(int(fold)):
            model.fit(x1[kind][used], y[used])
            inside[name][held] = log_odds(model, x1[kind][held])
            outside[name] += log_odds(model, x2[kind]) / len(folds)
            if name == "logistic":
                weights.append(model[-1].coef_[0])
        net = fit(c1[used], y[used].copy(), epochs, seed=int(fold), pretrained=pretrained, log=lambda *_: None)
        inside["network"][held] = predict(net, c1[held])
        outside["network"] += predict(net, c2) / len(folds)
        log(f"round {fold} of {len(folds)}: {time.time() - start:.0f} s")
    for table, scores in ((first, inside), (second, outside)):
        for n in names:
            table[n] = scores[n]
        table["average"] = table[["forest_oval", "network"]].mean(axis=1)
    single = one_by_one(x1[0], y, x2[0], second.malignant.to_numpy())
    return first, second, pd.DataFrame(weights, columns=NAMES), single


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--epochs", type=int, default=12)
    p.add_argument("--data", default="data")
    p.add_argument("--out", default="results")
    p.add_argument("--quick", action="store_true", help="few patients, 1 epoch, to check the setup")
    args = p.parse_args()
    first, second = list_images(download(args.data))
    if args.quick:
        first, second, args.epochs = first[first.group <= 80], second[::10], 1
    first, second, weights, single = run(first, second, args.epochs)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    keep = ["image", "malignant", "group", "logistic", "forest", "forest_oval", "network", "average"]
    for table, name, extra in ((first, "first_hospital", ["device", "birads"]), (second, "second_hospital", [])):
        table = table[keep + extra].assign(image=[Path(i).name for i in table.image])
        table.to_csv(out / f"{name}.csv", index=False, float_format="%.4f")
    single.to_csv(out / "single_measurements.csv", index=False, float_format="%.4f")
    weights.to_csv(out / "logistic_weights.csv", index=False, float_format="%.4f")


if __name__ == "__main__":
    main()
