"""Download both datasets and list their images in one table.

    python -m busdx.data
"""

import argparse
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

SOURCES = {
    "BUSBRA": "https://zenodo.org/api/records/8231412/files/BUSBRA.zip/content",
    "BUSI": "https://zenodo.org/api/records/21128640/files/BUSI.zip/content",
}
SAME_IMAGE = 10  # fingerprints that differ in at most this many of 256 bits count as the same picture


def download(root="data"):
    """Fetch and unpack both archives (296 MB). Does nothing if they are already there."""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    for name, url in SOURCES.items():
        if (root / name).exists():
            continue
        archive = root / f"{name}.zip"
        if not archive.exists():
            urllib.request.urlretrieve(url, archive)
        with zipfile.ZipFile(archive) as z:
            z.extractall(root)
        archive.unlink()
    return root


def fingerprint(image):
    """256 bits that say where a tiny version of the picture gets brighter from left to right."""
    x = np.asarray(image.convert("L").resize((17, 16), Image.LANCZOS), dtype=int)
    return (x[:, 1:] > x[:, :-1]).ravel()


def group_copies(prints, limit=SAME_IMAGE):
    """Give images that are copies of each other, directly or through a third one, the same number."""
    prints = np.asarray(prints, dtype=np.int16)
    parent = list(range(len(prints)))

    def root(i):
        while parent[i] != i:
            i = parent[i]
        return i

    for i in range(len(prints)):
        for j in np.flatnonzero(np.abs(prints[i + 1 :] - prints[i]).sum(1) <= limit) + i + 1:
            parent[root(int(j))] = root(i)
    return np.array([root(i) for i in range(len(prints))])


def drop_contradictions(table):
    """Remove every group of copies that contains both diagnoses: nobody knows which one is right."""
    return table[table.groupby("group").malignant.transform("nunique") == 1].reset_index(drop=True)


def list_images(root="data"):
    """One row per image: files, diagnosis, group (patient, or set of copies), and what is known about the scan."""
    root = Path(root)
    bra = pd.read_csv(root / "BUSBRA" / "bus_data.csv").merge(
        pd.read_csv(root / "BUSBRA" / "5-fold-cv.csv")[["ID", "kFold"]], on="ID"
    )
    first = pd.DataFrame({
        "source": "BUSBRA",
        "image": [str(root / "BUSBRA" / "Images" / f"{i}.png") for i in bra.ID],
        "mask": [str(root / "BUSBRA" / "Masks" / f"{i.replace('bus_', 'mask_')}.png") for i in bra.ID],
        "malignant": (bra.Pathology == "malignant").astype(int),
        "group": bra.Case,
        "fold": bra.kFold,
        "device": bra.Device.str.split(" @").str[0],
        "birads": bra.BIRADS,
    })  # fmt: skip
    files = sorted((root / "BUSI" / "images").glob("*.png"))
    second = pd.DataFrame({
        "source": "BUSI",
        "image": [str(f) for f in files],
        "mask": [str(root / "BUSI" / "labels" / f.name) for f in files],
        "malignant": [int(f.name.startswith("malignant")) for f in files],
        "group": group_copies([fingerprint(Image.open(f)) for f in files]),
    })  # fmt: skip
    return first, drop_contradictions(second)


def load(image, mask):
    """Return the grey image from 0 to 1 and the lesion mask."""
    x = np.asarray(Image.open(image).convert("L"), dtype=np.float32) / 255
    m = np.asarray(Image.open(mask))
    return x, (m if m.ndim == 2 else m[..., 0]) > 0


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data")
    for t in list_images(download(p.parse_args().data)):
        print(f"{t.source[0]}: {len(t)} images, {t.malignant.sum()} malignant, {t.group.nunique()} groups")
