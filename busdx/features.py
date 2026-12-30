"""Measurements a radiologist would recognise: shape, border, echo and shadow of the lesion.

None of them uses the size in pixels, because the two hospitals don't state the pixel size.
"""

import numpy as np
from scipy import ndimage as ndi
from skimage.feature import graycomatrix, graycoprops
from skimage.measure import find_contours, label, regionprops

NAMES = (
    "taller than wide", "roundness", "solidity", "elongation", "border roughness", "border sharpness",
    "brightness vs surroundings", "contrast inside", "contrast around", "shadow behind",
    "texture contrast", "texture evenness", "texture correlation",
)  # fmt: skip


def largest_part(mask):
    parts = label(mask)
    return parts == np.bincount(parts.ravel())[1:].argmax() + 1 if parts.max() > 1 else mask


def as_oval(mask):
    """Replace a drawn outline by an oval of the same area, place, proportions and tilt.

    What is lost is exactly the detail that depends on how a person draws.
    """
    mask = largest_part(mask)
    box = regionprops(mask.astype(np.uint8))[0]
    long, short = max(box.axis_major_length, 2) / 2, max(box.axis_minor_length, 2) / 2
    scale = np.sqrt(box.area / (np.pi * long * short))
    y, x = np.ogrid[: mask.shape[0], : mask.shape[1]]
    y, x = y - box.centroid[0], x - box.centroid[1]
    cos, sin = np.cos(box.orientation), np.sin(box.orientation)
    return ((y * cos + x * sin) / (long * scale)) ** 2 + ((x * cos - y * sin) / (short * scale)) ** 2 <= 1


def describe(image, mask):
    """Return the 13 measurements of one lesion."""
    mask = np.pad(largest_part(mask), 1)
    image = np.pad(image, 1, mode="edge")
    box = regionprops(mask.astype(np.uint8))[0]
    top, left, bottom, right = box.bbox
    height, width = bottom - top, right - left

    # Shape. The distance from the centre to a smooth outline changes slowly; what is left over is roughness.
    outline = max(find_contours(ndi.gaussian_filter(mask.astype(float), 1), 0.5), key=len)
    distance = np.hypot(*(outline - outline.mean(0)).T)
    distance = np.interp(np.linspace(0, 1, 256, endpoint=False), np.linspace(0, 1, len(distance)), distance)
    waves = np.abs(np.fft.rfft(distance / distance.mean())) / 256
    roughness = np.sqrt((waves[6:40] ** 2).sum())

    # Echo inside the lesion and in a ring around it.
    ring_width = max(3, round(0.15 * np.sqrt(mask.sum())))
    ring = ndi.binary_dilation(mask, iterations=ring_width) & ~mask
    inside, around = image[mask], image[ring]
    slope = ndi.gaussian_gradient_magnitude(image, 1.5)
    edge = mask & ~ndi.binary_erosion(mask)

    # The strip behind the lesion compared with the strips beside it at the same depth.
    behind = slice(bottom, min(bottom + max(height, 5), image.shape[0]))
    middle = image[behind, left:right]
    sides = np.concatenate([image[behind, max(left - width // 2, 0) : left].ravel(),
                            image[behind, right : right + width // 2].ravel()])  # fmt: skip
    shadow = np.log((middle.mean() + 0.02) / (sides.mean() + 0.02)) if middle.size and sides.size else 0.0

    patch = image[top:bottom, left:right]
    low, high = np.percentile(patch, (1, 99))
    levels = (np.clip((patch - low) / (high - low + 1e-6), 0, 1) * 15).astype(np.uint8)
    texture = graycomatrix(levels, [1, 3], [0, np.pi / 2], levels=16, symmetric=True, normed=True)
    prop = [graycoprops(texture, k).mean() for k in ("contrast", "homogeneity", "correlation")]

    return np.array([
        np.log(height / width),
        4 * np.pi * box.area / max(box.perimeter, 1) ** 2,
        box.solidity,
        box.eccentricity,
        roughness,
        slope[edge].mean() / (image[mask | ring].std() + 1e-3),
        np.log((inside.mean() + 0.02) / (around.mean() + 0.02)),
        inside.std(), around.std(), shadow, *prop,
    ])  # fmt: skip
