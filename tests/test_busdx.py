import numpy as np
import pandas as pd
import torch
from PIL import Image

from busdx.data import drop_contradictions, fingerprint, group_copies
from busdx.features import NAMES, as_oval, describe
from busdx.metrics import (
    auc, calibration_error, interval, recalibrate, sensitivity_specificity, sigmoid, threshold_for_sensitivity,
)  # fmt: skip
from busdx.network import augment, build, cut_out, fit, predict

Y, X = np.mgrid[:200, :240]


def lesion(ry=30, rx=45, wave=0.0, inside=0.2, behind=None):
    """A dark ellipse in grey tissue. `wave` makes the border jagged, `behind` sets the brightness below it."""
    rng = np.random.default_rng(0)
    angle = np.arctan2(Y - 80, X - 120)
    mask = np.hypot((Y - 80) / ry, (X - 120) / rx) < 1 + wave * np.sin(12 * angle)
    image = np.full(mask.shape, 0.5)
    if behind is not None:
        image[80 + ry :, 120 - rx : 120 + rx] = behind
    image[mask] = inside
    return np.clip(image + rng.normal(0, 0.03, mask.shape), 0, 1).astype(np.float32), mask


def value(name, **kwargs):
    return describe(*lesion(**kwargs))[NAMES.index(name)]


def test_measurements_react_to_what_they_are_named_after():
    assert value("taller than wide", ry=50, rx=30) > 0 > value("taller than wide", ry=30, rx=50)
    assert value("border roughness", wave=0.15) > 3 * value("border roughness", wave=0.0)
    assert value("roundness", ry=40, rx=40) > value("roundness", ry=40, rx=40, wave=0.15)
    assert value("shadow behind", behind=0.2) < -0.3 < value("shadow behind", behind=0.5) < 0.2
    assert value("brightness vs surroundings", inside=0.2) < value("brightness vs surroundings", inside=0.4) < 0


def test_measurements_do_not_depend_on_the_position_or_a_second_speck():
    image, mask = lesion()
    speck = mask.copy()
    speck[5:8, 5:8] = True
    assert np.allclose(describe(image, mask), describe(image, speck))
    assert np.isfinite(describe(image, mask)).all() and len(describe(image, mask)) == len(NAMES)


def test_oval_keeps_size_place_and_tilt_but_not_the_drawing_style():
    _, smooth = lesion()
    _, jagged = lesion(wave=0.2)
    assert (as_oval(smooth) == smooth).mean() > 0.99  # an oval stays as it is
    oval = as_oval(jagged)
    assert abs(oval.sum() / jagged.sum() - 1) < 0.03
    assert np.allclose([v.mean() for v in np.nonzero(oval)], [v.mean() for v in np.nonzero(jagged)], atol=1)
    image, _ = lesion()
    rough = NAMES.index("border roughness")
    assert describe(image, oval)[rough] < 0.2 * describe(image, jagged)[rough]
    tilted = (Y - 80 + X - 120) ** 2 / 2 / 60**2 + (Y - 80 - X + 120) ** 2 / 2 / 25**2 < 1
    assert (as_oval(tilted) == tilted).mean() > 0.99


def test_lesion_at_the_image_border_is_measured():
    image = np.random.default_rng(0).random((60, 60)).astype(np.float32)
    mask = np.zeros((60, 60), bool)
    mask[40:, :25] = True
    assert np.isfinite(describe(image, mask)).all()
    assert cut_out(image, mask).shape == (160, 160)


def test_copies_are_grouped_and_contradictions_removed():
    rng = np.random.default_rng(0)
    pictures = [Image.fromarray(np.kron(rng.integers(0, 255, (12, 12)), np.ones((20, 20))).astype(np.uint8)) for _ in range(3)]
    copy = pictures[0].resize((300, 260))
    group = group_copies([fingerprint(p) for p in (*pictures, copy)])
    assert group[0] == group[3] and len(set(group)) == 3
    table = pd.DataFrame({"group": group, "malignant": [0, 1, 0, 1]})
    assert drop_contradictions(table).malignant.tolist() == [1, 0]


def test_threshold_finds_the_wanted_share_of_cancers():
    y = np.r_[np.ones(100), np.zeros(100)]
    z = np.r_[np.arange(100), np.arange(100) - 50]
    threshold = threshold_for_sensitivity(y, z, 0.95)
    sensitivity, specificity = sensitivity_specificity(y, z, threshold)
    assert sensitivity == 0.95 and specificity == 0.55


def test_calibration_error_and_recalibration():
    rng = np.random.default_rng(0)
    z = rng.normal(0, 1.5, 20000)
    y = rng.random(20000) < sigmoid(z)
    assert calibration_error(y, sigmoid(z)) < 0.02
    assert calibration_error(y, sigmoid(3 * z)) > 0.08
    assert calibration_error(y, recalibrate(3 * z, y)(3 * z)) < 0.02


def test_repeated_images_do_not_shrink_the_interval():
    rng = np.random.default_rng(1)
    y = np.r_[np.ones(40), np.zeros(40)]
    z = rng.normal(y, 1)
    single = interval(auc, y, z, np.arange(80), 400)
    repeated = interval(auc, np.tile(y, 5), np.tile(z, 5), np.tile(np.arange(80), 5), 400)
    assert np.allclose(single, repeated, atol=0.03)


def test_network_learns_a_simple_difference():
    rng = np.random.default_rng(0)
    y = np.arange(48) % 2
    x = torch.from_numpy(np.stack([np.clip(rng.normal(60 + 120 * v, 20, (64, 64)), 0, 255) for v in y]).astype(np.uint8))
    net = fit(x, y, epochs=6, batch_size=8, pretrained=False, log=lambda *_: None)
    assert auc(y, predict(net, x)) > 0.9


def test_augmentation_keeps_the_shape_and_is_repeatable():
    x = torch.randn(4, 3, 64, 64)
    a, b = (augment(x, torch.Generator().manual_seed(3)) for _ in range(2))
    assert a.shape == x.shape and torch.equal(a, b)
    assert build(pretrained=False)(x).shape == (4, 1)
