"""CIFAR-10 readers. No network requests or filesystem writes on import."""
import csv
import hashlib
from pathlib import Path

import numpy as np
from PIL import Image
import torch

CLASSES = ("airplane", "automobile", "bird", "cat", "deer", "dog",
           "frog", "horse", "ship", "truck")


def read_training(root):
    """Read only labeled images. Return NCHW uint8 data and canonical labels."""
    root = Path(root)
    binary = root / "cifar-10-batches-bin"
    if binary.is_dir():
        root = binary
    if (root / "data_batch_1.bin").is_file():
        files = [root / f"data_batch_{i}.bin" for i in range(1, 6)]
        if any(f.stat().st_size != 10000 * 3073 for f in files):
            raise ValueError("Missing or incomplete CIFAR-10 training batch")
        raw = np.concatenate([np.fromfile(f, dtype=np.uint8).reshape(-1, 3073) for f in files])
        x, y = raw[:, 1:].reshape(-1, 3, 32, 32).copy(), raw[:, 0].astype(np.int64)
    else:
        with (root / "trainLabels.csv").open(encoding="utf-8-sig", newline="") as f:
            rows = sorted(csv.DictReader(f), key=lambda row: int(row["id"]))
        if [int(r["id"]) for r in rows] != list(range(1, 50001)):
            raise ValueError("trainLabels.csv must contain each ID from 1 to 50000 exactly once")
        y = np.array([CLASSES.index(r["label"]) for r in rows], dtype=np.int64)
        x = np.empty((len(y), 3, 32, 32), dtype=np.uint8)
        for idx in range(len(y)):
            x[idx] = read_image(root / "train" / f"{idx + 1}.png")
    if np.bincount(y).tolist() != [5000] * 10:
        raise ValueError("Expected 5000 labeled training examples per class")
    return torch.from_numpy(x), torch.from_numpy(y)


def read_image(path):
    with Image.open(path) as image:
        if image.size != (32, 32):
            raise ValueError(f"Expected 32x32 input: {path}")
        return np.array(image.convert("RGB"), dtype=np.uint8).transpose(2, 0, 1)


def split_indices(labels, seed, per_class=500):
    """Fixed class-stratified holdout independent of the training seed."""
    rng = torch.Generator().manual_seed(seed)
    train, valid = [], []
    for k in range(len(CLASSES)):
        ids = torch.where(labels == k)[0]
        if not 0 <= per_class < len(ids):
            raise ValueError("Invalid holdout size")
        ids = ids[torch.randperm(len(ids), generator=rng)]
        train.append(ids[per_class:])
        valid.append(ids[:per_class])
    return torch.cat(train), torch.cat(valid)


def normalize(x, device):
    x = x.to(device=device, dtype=torch.float32, memory_format=torch.channels_last)
    mean = x.new_tensor([0.4914, 0.4822, 0.4465])[None, :, None, None]
    std = x.new_tensor([0.2470, 0.2435, 0.2616])[None, :, None, None]
    return (x / 255 - mean) / std


def dataset_id(x, y):
    """Bind a validation run to the exact pixels, labels and sample order."""
    digest = hashlib.sha256(x.contiguous().numpy())
    digest.update(y.contiguous().numpy())
    return digest.hexdigest()
