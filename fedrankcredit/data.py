import csv
from collections import defaultdict
from hashlib import sha256

import numpy as np
import torch
from PIL import Image, ImageOps
from torch.utils.data import DataLoader


def read_image(path):
    with Image.open(path) as file:
        rgb = ImageOps.exif_transpose(file).convert("RGB").resize((224, 224), Image.Resampling.BILINEAR)
        return torch.from_numpy(np.array(rgb)).permute(2, 0, 1)


def age_group(age):
    return -1 if age in (None, "") else int(float(age) >= 60)


def split_probes(rows):
    """Select one image per cluster and exclude its relatives from validation."""
    def cluster(r):
        for key in ("split_group_id", "patient_id", "sample_id"):
            if r.get(key):
                return r["source_id"], key, r[key]

    strata, seen = defaultdict(list), set()
    for row in sorted(rows, key=lambda r: sha256(r["sample_id"].encode()).digest()):
        if cluster(row) not in seen:
            strata[row["source_id"], row["label"]].append(row)
            seen.add(cluster(row))
    folds = [[], []]
    for _, items in sorted(strata.items()):
        n = min(16, len(items) // 3)
        folds[0].extend(items[:n])
        folds[1].extend(items[n:2 * n])
    probes = folds[0] + folds[1]
    held = {cluster(r) for r in probes}
    return probes, [r for r in rows if cluster(r) not in held]


class Images:
    def __init__(self, folder, rows):
        self.folder = folder
        self.rows = rows
        self.groups = torch.tensor([age_group(r.get("age_years")) for r in rows])
        self.observed = torch.tensor([(self.groups == i).any() for i in (0, 1)])
        _, codes = np.unique([r["source_id"] for r in rows], return_inverse=True)
        self.sources = torch.from_numpy(codes)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        sex = {"F": 0, "M": 1}.get(r.get("sex", "").strip().upper(), -1)
        return read_image(self.folder / r["image_path"]), int(r["label"]), self.groups[i], sex


def clients(root):
    train, probes, val = [], [], []
    for folder in sorted(root.glob("client_??")):
        with (folder / "manifest.csv").open(encoding="utf-8-sig", newline="") as f:
            rows = list(csv.DictReader(f))
        fit = [r for r in rows if r["split"] == "train"]
        probe, rest = split_probes([r for r in rows if r["split"] == "val"])
        train.append(DataLoader(Images(folder, fit), 32, shuffle=True, num_workers=2))
        probes.append(Images(folder, probe))
        val.append(DataLoader(Images(folder, rest), 64, num_workers=2))
    if not train:
        raise ValueError(f"No client_XX folders found in {root}")
    return train, probes, val
